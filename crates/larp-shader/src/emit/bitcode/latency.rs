//! GPU-RECOMPILE-2: dependent-read latency. The RTX 5080 runs the translated fog gathers
//! latency-bound (LARP-XLATE-COST-1: SM issue 18 %, warps 12 % busy; VOLFOG-REWRITE-1: the
//! uniform hoists were SLOWER, 0.91x / 0.84x, because they do not cut the per-step
//! dependent reads). A read the driver sees behind a branch, or in the next step of a loop,
//! is issued only when control gets there: the driver's compiler does not run a read before
//! a branch that guards it, nor a loop's next-step read during the current step (a read is
//! not marked speculatable in DXIL). These passes do, where it is provably harmless and the
//! value is the same bits.
//!
//! - [`Module::load_spec`] (`LARP_LOAD_SPEC=1`): a read in a block reached through a branch
//!   is also made at the end of the block that dominates it (with the pure instructions its
//!   address is made of), and its uses take that read. The original read is then unread.
//! - [`Module::loop_prefetch`] (`LARP_LOOP_PREFETCH=1`): in a loop with one latch, one way
//!   in and no write, a read whose address is made (by pure instructions) of values from
//!   outside the loop and of the loop header's phis is made for the NEXT step during the
//!   current one: its address with each header phi replaced by the value it takes round
//!   the latch, at the earliest block where those values exist; the first step's read is
//!   made before the loop. The read's components become header phis (software pipelining,
//!   distance one step).
//!   `LARP_LOOP_PREFETCH=2` adds two things. (a) The next-step address may take reads of
//!   read-only views of the heap (each view and sampler made outside the loop and read in a
//!   block every step passes): they are made again with it (the gather whose place comes
//!   from a table read in the step). (b) A loop whose only writes are stores through UAV
//!   views of the heap is let in. (b) rests on the views being apart: a store through a
//!   UAV view never changes what a read through a read-only view returns in the same
//!   dispatch. D3D12 gives no order between them anyway (a subresource is not in a read
//!   state and the UAV state at once, and a read through a texture view does not see the
//!   same dispatch's store), so the translation holds no such order to keep; a title that
//!   aliased its march's output with what it samples in the same dispatch would read other
//!   bits (U_Lim on the console side: not seen in the fog programs, whose stores write the
//!   froxel slice of the step). (c) In a loop whose every branch tests a value all its
//!   lanes share (a constant, a wave read that gives every running lane one value, the
//!   loop's phis of such values, their arithmetic), the lanes that enter run every step
//!   together and leave together, so a wave operation in a next-step address (the console's
//!   scalar loops over a bit mask: read-first-lane, find-first-bit, the item's read) is made
//!   again on the same lanes with the same values: the same bits. Every form refuses a loop whose way in is a branch that may
//!   pass it (the first step's read would run where the program reads nothing).
//!
//! Why the bits are the same: the read made earlier is the same read (same view, same
//! place), and no write of this program lies between it and where the original stood (a
//! write anywhere in the loop, or on any path between, refuses it); another thread's
//! unsynchronised store may fall between any two points, which the title's code cannot
//! tell apart (the reasoning of `opt.rs` LOADS / DOM_LOADS). The first step's read and each
//! next-step read are those the original makes in that step.
//!
//! Why the extra reads are harmless (a read made where the original would not run: the
//! branch not taken, the step after the last): only reads of READ-ONLY views from the
//! descriptor heap (`createHandleFromHeap`, whose index the translation clamps into the
//! host heap, past it the null slot: `shader.rs` `heap_handle`), which D3D12 bounds (an
//! out-of-range place reads 0, a texture address is clamped or wrapped by its sampler), and
//! only through a view (and sampler) the program reads on every path anyway: by a read in a
//! block dominating the new place (`load_spec`), or, for a loop, a view and sampler made
//! outside the loop and read in a block every step passes (it dominates the latch and each
//! block leaving the loop). No implicit-derivative sample is moved (they are not in the
//! list), so helper lanes and derivatives are untouched.
//!
//! Tests only (`xcost::SPEC_PLANT`): `load_spec` swaps the components a hoisted read's uses
//! take (0 <-> 1, 2 <-> 3); `loop_prefetch` makes the next-step read with the CURRENT
//! step's address (a stale value each step). The must-fail control of the device
//! differential.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Const, Inst, Module, Op, Term, V, for_each_operand};
use super::opt::{Effect, Tree};

static SPEC_SEEN: AtomicU64 = AtomicU64::new(0);
static SPEC_MOVED: AtomicU64 = AtomicU64::new(0);
static LOOP_SEEN: AtomicU64 = AtomicU64::new(0);
static LOOP_MADE: AtomicU64 = AtomicU64::new(0);

/// (reads behind a branch seen, issued above it, loop reads seen, next-step reads made) since
/// the start. A positive control: 0 seen = the pass did not run or met none, not "nothing
/// was latency-bound".
#[allow(dead_code)]
pub fn counts() -> (u64, u64, u64, u64) {
    (SPEC_SEEN.load(Relaxed), SPEC_MOVED.load(Relaxed), LOOP_SEEN.load(Relaxed), LOOP_MADE.load(Relaxed))
}

/// What one run did, with the reasons a candidate was refused (every refusal counted).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Moved {
    pub seen: u32,
    pub moved: u32,
    pub refused: HashMap<&'static str, u32>,
}

impl Moved {
    fn refuse(&mut self, why: &'static str) {
        *self.refused.entry(why).or_default() += 1;
        if let Ok(mut all) = REFUSED.lock() {
            *all.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
        }
    }
}

/// Every refusal of both passes since the start, by reason (the admission breakdown:
/// seen = moved + the refusals, per pass).
static REFUSED: std::sync::Mutex<Option<HashMap<&'static str, u64>>> = std::sync::Mutex::new(None);

/// The refusals since the start, by reason, sorted.
#[allow(dead_code)]
pub fn refusals() -> Vec<(&'static str, u64)> {
    let mut v: Vec<(&'static str, u64)> = REFUSED.lock().map(|m| m.as_ref().map(|m| m.iter().map(|(k, v)| (*k, *v)).collect()).unwrap_or_default()).unwrap_or_default();
    v.sort_unstable();
    v
}

// dx.op codes (DXIL) of the reads moved: none takes implicit derivatives.
const SAMPLE_LEVEL: i64 = 62;
const SAMPLE_GRAD: i64 = 63;
const SAMPLE_CMP_LEVEL_ZERO: i64 = 65;
const TEXTURE_LOAD: i64 = 66;
pub(super) const BUFFER_LOAD: i64 = 68;
const TEXTURE_GATHER: i64 = 73;
const TEXTURE_GATHER_CMP: i64 = 74;
pub(super) const RAW_BUFFER_LOAD: i64 = 139;
pub(super) const ANNOTATE_HANDLE: i64 = 216;
pub(super) const HANDLE_FROM_HEAP: i64 = 218;
// the stores `LARP_LOOP_PREFETCH=2` lets a loop make (through a UAV view of the heap)
pub(super) const TEXTURE_STORE: i64 = 67;
const BUFFER_STORE: i64 = 69;
const RAW_BUFFER_STORE: i64 = 140;
/// `annotateHandle` properties, first dword: the UAV bit.
pub(super) const PROPS_UAV: i64 = 1 << 12;

/// The pure dx operations whose result is the same in every lane when their operands are:
/// arithmetic, conversions, constant reads, handles, the group id (not thread ids, inputs).
const SAME_IN_LANES: &[&str] = &[
    "dx.op.unary.", "dx.op.binary.", "dx.op.tertiary.", "dx.op.quaternary.", "dx.op.unaryBits.", "dx.op.binaryWithCarryOrBorrow.",
    "dx.op.binaryWithTwoOuts.", "dx.op.dot2.", "dx.op.dot3.", "dx.op.dot4.", "dx.op.legacyF32ToF16", "dx.op.legacyF16ToF32",
    "dx.op.makeDouble.", "dx.op.splitDouble.", "dx.op.isSpecialFloat.", "dx.op.bitcast", "dx.op.cbufferLoad", "dx.op.createHandle",
    "dx.op.annotateHandle", "dx.op.groupId.", "dx.op.getDimensions",
];

/// The size of an address made again (pure instructions); past it the read stays.
const SLICE: usize = 48;

/// `LARP_LOOP_PREFETCH=3`: the most values (read components) a loop holds for the next step.
pub(super) const PREFETCH_BUDGET: u32 = 16;

impl Module {
    pub(super) fn lat_dx(&self, i: u32) -> Option<i64> {
        match &self.insts[i as usize].op {
            Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => args.first().and_then(|&a| self.int_value(a)),
            _ => None,
        }
    }

    /// For a read this pass moves: (its view, its sampler if it has one).
    pub(super) fn lat_read(&self, i: u32) -> Option<(V, Option<V>)> {
        let Op::Call(_, args) = &self.insts[i as usize].op else { return None };
        let sampler = match self.lat_dx(i)? {
            SAMPLE_LEVEL | SAMPLE_GRAD | SAMPLE_CMP_LEVEL_ZERO | TEXTURE_GATHER | TEXTURE_GATHER_CMP => Some(*args.get(2)?),
            TEXTURE_LOAD | BUFFER_LOAD | RAW_BUFFER_LOAD => None,
            _ => return None,
        };
        Some((*args.get(1)?, sampler))
    }

    /// Whether `h` is a read-only view (or a sampler) from the descriptor heap.
    pub(super) fn lat_heap_view(&self, h: V, sampler: bool) -> bool {
        let V::Inst(a) = h else { return false };
        if self.lat_dx(a) != Some(ANNOTATE_HANDLE) {
            return false;
        }
        let Op::Call(_, args) = &self.insts[a as usize].op else { return false };
        let Some(V::Inst(src)) = args.get(1).copied() else { return false };
        if self.lat_dx(src) != Some(HANDLE_FROM_HEAP) {
            return false;
        }
        if sampler {
            return true;
        }
        let Some(&V::Const(props)) = args.get(2) else { return false };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else { return false };
        let Some(&first) = fields.first() else { return false };
        matches!(self.int_value(V::Const(first)), Some(k) if k & PROPS_UAV == 0)
    }

    /// Whether `i` is a store (texture, typed or raw buffer) through a UAV view from the
    /// descriptor heap.
    fn lat_uav_store(&self, i: u32) -> bool {
        if !matches!(self.lat_dx(i), Some(TEXTURE_STORE | BUFFER_STORE | RAW_BUFFER_STORE)) {
            return false;
        }
        let Op::Call(_, args) = &self.insts[i as usize].op else { return false };
        let Some(V::Inst(a)) = args.get(1).copied() else { return false };
        if self.lat_dx(a) != Some(ANNOTATE_HANDLE) {
            return false;
        }
        let Op::Call(_, hargs) = &self.insts[a as usize].op else { return false };
        let Some(V::Inst(src)) = hargs.get(1).copied() else { return false };
        if self.lat_dx(src) != Some(HANDLE_FROM_HEAP) {
            return false;
        }
        let Some(&V::Const(props)) = hargs.get(2) else { return false };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else { return false };
        let Some(&first) = fields.first() else { return false };
        matches!(self.int_value(V::Const(first)), Some(k) if k & PROPS_UAV != 0)
    }

    /// Whether float value `v` reaches only float arithmetic (through selects' data, phis and
    /// float dx arithmetic) and stores, within a few steps: a planted change of it cannot
    /// steer control, an index or a count (past 4 steps: not known, no). Tests only (the plant).
    pub(super) fn lat_float_data(&self, v: u32, depth: usize) -> bool {
        if !matches!(self.types[self.insts[v as usize].ty.0 as usize], super::TypeDef::Float | super::TypeDef::Half) {
            return false;
        }
        if depth > 4 {
            return false;
        }
        let me = V::Inst(v);
        if self.blocks.iter().any(|b| matches!(b.term, Some(Term::CondBr(c, ..)) if c == me)) {
            return false;
        }
        // A value nothing reads is NOT float data: an unread extract (every component gets one)
        // passed vacuously and took the whole plant, which the dead pass then removed: the
        // planted DXIL equalled the switched one (12:56 confirm runs, 'nothing planted').
        let mut read = false;
        (0..self.insts.len()).all(|w| {
            let mut uses = false;
            for_each_operand(&self.insts[w].op, |x| uses |= x == me);
            if !uses {
                return true;
            }
            read = true;
            match &self.insts[w].op {
                Op::Bin(..) | Op::Phi(_) => self.lat_float_data(w as u32, depth + 1),
                Op::Select(c, ..) => *c != me && self.lat_float_data(w as u32, depth + 1),
                Op::Call(f, _) => {
                    let name = &self.funcs[*f as usize].name;
                    if name.contains("tore") {
                        true
                    } else if ["dx.op.unary.f", "dx.op.binary.f", "dx.op.tertiary.f", "dx.op.dot"].iter().any(|p| name.starts_with(*p)) {
                        self.lat_float_data(w as u32, depth + 1)
                    } else {
                        false
                    }
                }
                _ => false,
            }
        }) && read
    }

    /// The components of read `i` its uses take (each becomes a header phi when made ahead).
    fn lat_components(&self, i: u32) -> u32 {
        let mut ks: Vec<u32> = self
            .insts
            .iter()
            .filter_map(|x| match x.op {
                Op::Extract(V::Inst(r), k) if r == i => Some(k),
                _ => None,
            })
            .collect();
        ks.sort_unstable();
        ks.dedup();
        (ks.len() as u32).max(1)
    }

    /// Whether read `i`'s value reaches, through pure instructions (at most 8 steps), an
    /// operand of another read: a dependent-read root.
    fn lat_feeds_a_read(&self, effects: &[Effect], i: u32) -> bool {
        let mut frontier = vec![i];
        let mut seen: HashSet<u32> = HashSet::from([i]);
        for _ in 0..8 {
            let mut next = Vec::new();
            for (w, inst) in self.insts.iter().enumerate() {
                let w = w as u32;
                if seen.contains(&w) {
                    continue;
                }
                let mut reads_one = false;
                for_each_operand(&inst.op, |x| reads_one |= matches!(x, V::Inst(y) if frontier.contains(&y)));
                if !reads_one {
                    continue;
                }
                if self.lat_read(w).is_some() {
                    return true;
                }
                if self.class(effects, w) == Effect::Pure {
                    seen.insert(w);
                    next.push(w);
                }
            }
            if next.is_empty() {
                return false;
            }
            frontier = next;
        }
        false
    }

    /// Whether `i` is a wave / quad operation (no effect; its result depends on the lanes
    /// that run it).
    fn lat_lanes(&self, effects: &[Effect], i: u32) -> bool {
        matches!(&self.insts[i as usize].op, Op::Call(f, _) if effects[*f as usize] == Effect::Lanes)
    }

    /// Whether every branch of the loop `body` tests a value the same in all its lanes (then
    /// the lanes that enter it run every step together and leave together). The phis of the
    /// loop are taken as such values while all their incoming values are (the greatest such
    /// set: a phi only merges what one path, taken by all the lanes, brings).
    fn lat_uniform_loop(&self, effects: &[Effect], body: &HashSet<usize>, home: &[usize]) -> bool {
        let mut phis: HashSet<u32> = body.iter().flat_map(|&b| self.blocks[b].phis.iter().copied()).collect();
        loop {
            let mut memo = HashMap::new();
            let keep: HashSet<u32> = phis
                .iter()
                .copied()
                .filter(|&p| match &self.insts[p as usize].op {
                    Op::Phi(inc) => inc.iter().all(|&(v, _)| self.lat_uniform(effects, v, body, home, &phis, &mut memo)),
                    _ => false,
                })
                .collect();
            if keep.len() == phis.len() {
                break;
            }
            phis = keep;
        }
        let mut memo = HashMap::new();
        body.iter().all(|&b| match self.blocks[b].term {
            Some(Term::CondBr(c, ..)) => self.lat_uniform(effects, c, body, home, &phis, &mut memo),
            _ => true,
        })
    }

    /// Whether `v` is the same in every lane that makes it: a constant, the result of a wave
    /// operation that gives every running lane one value, a phi of the loop in `phis`, a read
    /// of such a view at such a place, or pure arithmetic of such values (any other phi may
    /// merge values made under other lanes).
    #[allow(clippy::too_many_arguments)]
    fn lat_uniform(&self, effects: &[Effect], v: V, body: &HashSet<usize>, home: &[usize], phis: &HashSet<u32>, memo: &mut HashMap<u32, bool>) -> bool {
        let V::Inst(i) = v else { return true };
        if let Some(&k) = memo.get(&i) {
            return k;
        }
        memo.insert(i, false);
        let k = match &self.insts[i as usize].op {
            Op::Call(f, _) if effects[*f as usize] == Effect::Lanes => {
                let name = &self.funcs[*f as usize].name;
                ["dx.op.waveReadLaneFirst.", "dx.op.waveActiveBit.", "dx.op.waveActiveOp.", "dx.op.waveActiveAllEqual.", "dx.op.waveActiveBallot", "dx.op.waveAnyTrue", "dx.op.waveAllTrue", "dx.op.waveAllOp", "dx.op.waveActiveCountBits"]
                    .iter()
                    .any(|p| name.starts_with(*p))
            }
            Op::Phi(_) => phis.contains(&i) && home.get(i as usize).is_some_and(|b| body.contains(b)),
            // a read whose view and place every lane shares: one instruction reads them for
            // all its lanes at once, so each gets the same value
            Op::Call(f, _) if effects[*f as usize] == Effect::Reads => {
                let mut operands = Vec::new();
                for_each_operand(&self.insts[i as usize].op, |x| operands.push(x));
                operands.into_iter().all(|x| self.lat_uniform(effects, x, body, home, phis, memo))
            }
            // a pure dx call only from a list of arithmetic and handle operations: thread ids,
            // inputs and the like are pure and differ per lane
            Op::Call(f, _) if !SAME_IN_LANES.iter().any(|p| self.funcs[*f as usize].name.starts_with(*p)) => false,
            _ if self.lat_pure(effects, i) => {
                let mut operands = Vec::new();
                for_each_operand(&self.insts[i as usize].op, |x| operands.push(x));
                operands.into_iter().all(|x| self.lat_uniform(effects, x, body, home, phis, memo))
            }
            _ => false,
        };
        memo.insert(i, k);
        k
    }

    /// Whether instruction `i` has no effect and its result depends on its operands alone.
    fn lat_pure(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::ExtractElement(..)
            | Op::Gep(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
            _ => false,
        }
    }

    /// Per block, the views and samplers its calls take (as a resource or a sampler).
    pub(super) fn lat_views_read(&self) -> Vec<HashSet<V>> {
        let mut out = vec![HashSet::new(); self.blocks.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in &blk.body {
                if let Some((h, s)) = self.lat_read(i) {
                    out[b].insert(h);
                    if let Some(s) = s {
                        out[b].insert(s);
                    }
                }
            }
        }
        out
    }

    /// `LARP_LOAD_SPEC`: see the module notes.
    pub(crate) fn load_spec(&mut self, plant: bool) -> Moved {
        let mut done = Moved::default();
        if self.blocks.is_empty() {
            return done;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut idom = vec![usize::MAX; n];
        for (b, kids) in tree.children.iter().enumerate() {
            for &k in kids {
                idom[k] = b;
            }
        }
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        let regions = self.memory_regions(&tree, &effects);
        let exit_region = |m: &Module, b: usize| {
            m.blocks[b].body.iter().rev().find(|&&i| m.class(&effects, i) == Effect::Writes).map_or(regions[b], |&i| n + i as usize)
        };
        let views = self.lat_views_read();
        let headers = self.lat_loop_headers(&tree);
        let mut moves: Vec<(usize, u32, usize)> = Vec::new(); // (block, read, target)
        for &b in &tree.order {
            if b == 0 || idom[b] == usize::MAX || headers.contains(&b) {
                continue;
            }
            let d = idom[b];
            // only out of a block the dominator branches to (a guarded read)
            if !matches!(self.blocks[d].term, Some(Term::CondBr(..))) || headers.contains(&d) {
                continue;
            }
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                let Some((h, s)) = self.lat_read(i) else { continue };
                done.seen += 1;
                if !self.lat_heap_view(h, false) || s.is_some_and(|s| !self.lat_heap_view(s, true)) {
                    done.refuse("not a read-only heap view");
                    continue;
                }
                let proven = |v: V| (0..n).any(|x| views[x].contains(&v) && x != b && dominates(x, d));
                if !proven(h) || s.is_some_and(|s| !proven(s)) {
                    done.refuse("view not read on every path");
                    continue;
                }
                // no write of this program between the end of `d` and the read
                let before = self.blocks[b].body[..pos].iter().any(|&j| self.class(&effects, j) == Effect::Writes);
                if before || regions[b] != exit_region(self, d) {
                    done.refuse("a write between");
                    continue;
                }
                moves.push((b, i, d));
            }
        }
        // the plant's sites: (extract, component, its value reaches only float data)
        let mut plant_sites: Vec<(usize, u32, bool)> = Vec::new();
        for (b, i, d) in moves {
            // where each value is made now (earlier moves added some)
            let home = self.lat_homes();
            // the address: pure instructions made in blocks below `d`, made again at its end
            let mut made: HashMap<u32, V> = HashMap::new();
            let mut list: Vec<Inst> = Vec::new();
            let base = self.insts.len() as u32;
            let ok = self.lat_copy(&effects, V::Inst(i), &|x: usize| dominates(x, d), &home, &HashMap::new(), &mut made, &mut list, base, true, false, false);
            let Some(V::Inst(new)) = ok else {
                done.refuse("address not made of values above the branch");
                continue;
            };
            let first = self.insts.len();
            self.insts.extend(list);
            let ids: Vec<u32> = (first as u32..self.insts.len() as u32).collect();
            self.blocks[d].body.extend(&ids);
            // the uses of the read take the new one (each component, by extract)
            for u in 0..first {
                if let Op::Extract(V::Inst(x), k) = self.insts[u].op
                    && x == i
                {
                    if plant && k < 4 {
                        plant_sites.push((u, k, self.lat_float_data(u as u32, 0)));
                    }
                    self.insts[u].op = Op::Extract(V::Inst(new), k);
                } else {
                    super::opt::map_operands(&mut self.insts[u].op, |v| if v == V::Inst(i) { V::Inst(new) } else { v });
                }
            }
            let _ = b;
            done.moved += 1;
        }
        // The plant swaps components (k ^ 1). Where some site's value reaches nothing but float
        // arithmetic and stores, only those are swapped: an integer, or a float turned into one
        // (a loop bound, an output count, an index), can hang the card instead of showing a
        // difference (run1: terrain's planted mesh draw removed the device). Where no such site
        // is known, every site is swapped as before (compute run1: caught, no device lost),
        // except in a mesh program (its output counts and indices), which then plants nothing.
        if plant {
            let any_float = plant_sites.iter().any(|s| s.2);
            let mesh = self.funcs.iter().any(|f| f.name.starts_with("dx.op.setMeshOutputCounts") || f.name.starts_with("dx.op.emitIndices"));
            for (u, k, float) in plant_sites {
                if float || (!any_float && !mesh) {
                    if let Op::Extract(x, _) = self.insts[u].op {
                        self.insts[u].op = Op::Extract(x, k ^ 1);
                    }
                }
            }
        }
        SPEC_SEEN.fetch_add(u64::from(done.seen), Relaxed);
        SPEC_MOVED.fetch_add(u64::from(done.moved), Relaxed);
        done
    }

    /// The block each instruction is made in (`usize::MAX`: none reached).
    pub(super) fn lat_homes(&self) -> Vec<usize> {
        let mut home = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = b;
            }
        }
        home
    }

    /// Blocks some latch branches back to (each a loop header).
    fn lat_loop_headers(&self, tree: &Tree) -> HashSet<usize> {
        let mut number = vec![usize::MAX; self.blocks.len()];
        for (k, &b) in tree.order.iter().enumerate() {
            number[b] = k;
        }
        let mut out = HashSet::new();
        for &b in &tree.order {
            for &s in super::successors(self.blocks[b].term).iter() {
                if number[s] <= number[b] {
                    out.insert(s);
                }
            }
        }
        out
    }

    /// Makes `v` again from values that `avail` (by home block) says exist at the new place,
    /// with `subst` replacing values: a pure instruction made below is copied (into `list`,
    /// ids from `base`), up to [`SLICE`] of them; `read` lets the top value be a read.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lat_copy(
        &self,
        effects: &[Effect],
        v: V,
        avail: &dyn Fn(usize) -> bool,
        home: &[usize],
        subst: &HashMap<u32, V>,
        made: &mut HashMap<u32, V>,
        list: &mut Vec<Inst>,
        base: u32,
        read: bool,
        inner_reads: bool,
        lanes: bool,
    ) -> Option<V> {
        let V::Inst(i) = v else { return Some(v) };
        if let Some(&s) = subst.get(&i) {
            return Some(s);
        }
        if let Some(&m) = made.get(&i) {
            return Some(m);
        }
        let h = home.get(i as usize).copied().unwrap_or(usize::MAX);
        if h == usize::MAX {
            return None;
        }
        if avail(h) {
            return Some(v);
        }
        let ok_kind = ((read || inner_reads) && self.lat_read(i).is_some()) || self.lat_pure(effects, i) || (lanes && self.lat_lanes(effects, i));
        if !ok_kind || matches!(self.insts[i as usize].op, Op::Phi(_)) || list.len() >= SLICE {
            return None;
        }
        let mut operands = Vec::new();
        for_each_operand(&self.insts[i as usize].op, |x| operands.push(x));
        let mut mapped = Vec::with_capacity(operands.len());
        for x in operands {
            mapped.push(self.lat_copy(effects, x, avail, home, subst, made, list, base, false, inner_reads, lanes)?);
        }
        let mut op = self.insts[i as usize].op.clone();
        let mut it = mapped.into_iter();
        super::opt::map_operands(&mut op, |_| it.next().expect("one value an operand"));
        let id = base + list.len() as u32;
        list.push(Inst { ty: self.insts[i as usize].ty, op });
        made.insert(i, V::Inst(id));
        Some(V::Inst(id))
    }

    /// `LARP_LOOP_PREFETCH`: see the module notes.
    pub(crate) fn loop_prefetch(&mut self, plant: bool, form: u32) -> Moved {
        let mut done = Moved::default();
        if self.blocks.is_empty() {
            return done;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut idom = vec![usize::MAX; n];
        for (b, kids) in tree.children.iter().enumerate() {
            for &k in kids {
                idom[k] = b;
            }
        }
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        let mut number = vec![usize::MAX; n];
        for (k, &b) in tree.order.iter().enumerate() {
            number[b] = k;
        }
        // Loops: header -> latches.
        let mut latches: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &tree.order {
            for &s in super::successors(self.blocks[b].term).iter() {
                if number[s] <= number[b] && dominates(s, b) {
                    latches.entry(s).or_default().push(b);
                }
            }
        }
        let mut headers: Vec<usize> = latches.keys().copied().collect();
        headers.sort_unstable();
        for h in headers {
            let ls = &latches[&h];
            if ls.len() != 1 {
                done.refuse("loop with several latches");
                continue;
            }
            let l = ls[0];
            // the loop's blocks: those that reach the latch without passing the header
            let mut body: HashSet<usize> = HashSet::from([h]);
            let mut stack = vec![l];
            while let Some(b) = stack.pop() {
                if body.insert(b) {
                    for &p in &tree.preds[b] {
                        stack.push(p);
                    }
                }
            }
            let outside: Vec<usize> = tree.preds[h].iter().copied().filter(|p| !body.contains(p)).collect();
            if outside.len() != 1 || tree.preds[h].len() != 2 {
                done.refuse("loop without one way in");
                continue;
            }
            let pre = outside[0];
            // the first step's read goes at the end of `pre`: only where `pre` always enters
            // the loop (else it would read where the program reads nothing)
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == h) {
                done.refuse("loop entered by a branch that may pass it");
                continue;
            }
            // form 2: stores through UAV views of the heap are let in (see the module notes)
            let bad_write = |m: &Module, i: u32| m.class(&effects, i) == Effect::Writes && !(form >= 2 && m.lat_uav_store(i));
            if body.iter().any(|&b| self.blocks[b].body.iter().any(|&i| bad_write(self, i))) {
                done.refuse(if form >= 2 { "loop that writes (not only stores through UAV views)" } else { "loop that writes" });
                continue;
            }
            // blocks leaving the loop
            let exits: Vec<usize> = body.iter().copied().filter(|&b| super::successors(self.blocks[b].term).iter().any(|s| !body.contains(s))).collect();
            let home = self.lat_homes();
            // form 2: the views and samplers read in a block every step passes; a read of one
            // of them (made outside the loop) may be part of a next-step address
            let all_views = self.lat_views_read();
            let steady: HashSet<V> = if form >= 2 {
                body.iter()
                    .filter(|&&b| dominates(b, l) && exits.iter().all(|&e| dominates(b, e)))
                    .flat_map(|&b| all_views[b].iter().copied())
                    .filter(|v| match v {
                        V::Inst(x) => home[*x as usize] != usize::MAX && !body.contains(&home[*x as usize]),
                        _ => true,
                    })
                    .collect()
            } else {
                HashSet::new()
            };
            // form 2: a loop every branch of which tests a value the same in all lanes running
            // it keeps the lanes that entered it until it ends, so a wave operation made at
            // another place of the step (or before the loop) runs on the same lanes and gives
            // the same bits; only then may an address go through one
            let uniform = form >= 2 && self.lat_uniform_loop(&effects, &body, &home);
            if uniform {
                done.refuse("loop (not a read): its lanes stay together, wave operations let in");
            }
            // header phis: value round the latch, value from before
            let mut next: HashMap<u32, V> = HashMap::new();
            let mut first: HashMap<u32, V> = HashMap::new();
            for &p in &self.blocks[h].phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, from) in inc {
                        if from == l {
                            next.insert(p, v);
                        } else if from == pre {
                            first.insert(p, v);
                        }
                    }
                }
            }
            let mut blocks: Vec<usize> = body.iter().copied().collect();
            blocks.sort_by_key(|&b| number[b]);
            let mut plans: Vec<(u32, usize)> = Vec::new(); // (read, block of the next-step read)
            for &b in &blocks {
                if !dominates(b, l) || !exits.iter().all(|&e| dominates(b, e)) {
                    continue;
                }
                // reads of an inner loop's body are that loop's (its header is not `h`)
                for &i in &self.blocks[b].body {
                    let Some((hv, s)) = self.lat_read(i) else { continue };
                    done.seen += 1;
                    if !self.lat_heap_view(hv, false) || s.is_some_and(|s| !self.lat_heap_view(s, true)) {
                        done.refuse("not a read-only heap view");
                        continue;
                    }
                    let outside_loop = |v: V| match v {
                        V::Inst(x) => home[x as usize] != usize::MAX && !body.contains(&home[x as usize]),
                        _ => true,
                    };
                    if !outside_loop(hv) || s.is_some_and(|s| !outside_loop(s)) {
                        done.refuse("view made in the loop");
                        continue;
                    }
                    // every use a component taken apart (the components become phis)
                    if (0..self.insts.len()).any(|u| {
                        let mut uses = false;
                        for_each_operand(&self.insts[u].op, |x| uses |= x == V::Inst(i));
                        uses && !matches!(self.insts[u].op, Op::Extract(..))
                    }) {
                        done.refuse("a use not a component");
                        continue;
                    }
                    // where the next step's values exist: the deepest of their blocks
                    let mut deps: Vec<usize> = vec![h];
                    let mut slice_ok = true;
                    let mut phis_used: HashSet<u32> = HashSet::new();
                    let mut why = "address not made of the header's phis and outside values";
                    self.lat_phis_of(&effects, V::Inst(i), &home, &body, h, &steady, uniform, &mut phis_used, &mut slice_ok, 0, &mut why);
                    if !slice_ok {
                        done.refuse(why);
                        continue;
                    }
                    for p in &phis_used {
                        match next.get(p) {
                            Some(V::Inst(x)) if home[*x as usize] != usize::MAX && body.contains(&home[*x as usize]) => deps.push(home[*x as usize]),
                            Some(_) => {}
                            None => slice_ok = false,
                        }
                    }
                    if !slice_ok {
                        done.refuse("a phi without its latch value");
                        continue;
                    }
                    // form 2: a read at the same place every step has nothing to fetch ahead (its
                    // value would only be held round the loop); the reads that take it into
                    // their address make it again, or take this step's where it is made
                    if form >= 2 && phis_used.is_empty() {
                        done.refuse("a read at the same place every step (nothing to fetch ahead)");
                        continue;
                    }
                    deps.sort_by_key(|&b| number[b]);
                    let q = *deps.last().expect("the header");
                    if !deps.iter().all(|&x| dominates(x, q)) || !dominates(q, l) {
                        done.refuse("next-step values not on one path");
                        continue;
                    }
                    plans.push((i, q));
                }
            }
            // form 3: the reads made a step ahead are held round the loop as header phis (form 2
            // MEASURED 0.61-0.67x on the fog: +62 live values on 915e); keep only those that fit
            // PREFETCH_BUDGET values a loop, dependent-read roots first (their value is the
            // place of another read: the latency chain), then the fewest components
            if form >= 3 && !plans.is_empty() {
                let mut ranked: Vec<(bool, u32, (u32, usize))> =
                    plans.iter().map(|&(i, q)| (self.lat_feeds_a_read(&effects, i), self.lat_components(i), (i, q))).collect();
                ranked.sort_by_key(|&(root, comps, (i, _))| (!root, comps, i));
                let mut used = 0u32;
                plans.clear();
                for (_, comps, plan) in ranked {
                    if used + comps > PREFETCH_BUDGET {
                        done.refuse("over the register budget of form 3");
                        continue;
                    }
                    used += comps;
                    plans.push(plan);
                }
            }
            let home = self.lat_homes();
            for (i, q) in plans {
                // the next-step read at the end of `q`, the first step's at the end of `pre`
                // (the plant: the current step's values, so each step reads the last one's place)
                let mut subst_next: HashMap<u32, V> = if plant { next.keys().map(|&p| (p, V::Inst(p))).collect() } else { next.clone() };
                // form 2: a value of the loop the same every step (made of outside values, by pure
                // instructions and reads of views every step reads) is taken as this step's
                // where it is made in a block dominating `q`
                if form >= 2 {
                    let mut memo = HashMap::new();
                    for &b in &blocks {
                        if !dominates(b, q) {
                            continue;
                        }
                        for &x in &self.blocks[b].body {
                            if self.lat_invariant(&effects, x, &home, &body, &steady, uniform, &mut memo) {
                                subst_next.insert(x, V::Inst(x));
                            }
                        }
                    }
                }
                let mut made = HashMap::new();
                let mut list = Vec::new();
                let base = self.insts.len() as u32;
                // only values from outside the loop are taken as they are: a value of the loop
                // is this step's, so it is made again from the next step's phis
                let avail_q = |x: usize| !body.contains(&x);
                let Some(V::Inst(rn)) = self.lat_copy(&effects, V::Inst(i), &avail_q, &home, &subst_next, &mut made, &mut list, base, true, form >= 2, uniform) else {
                    done.refuse("address not made again at the next-step block");
                    continue;
                };
                let mut made0 = HashMap::new();
                let mut list0 = Vec::new();
                let base0 = base + list.len() as u32;
                let avail_pre = |x: usize| !body.contains(&x);
                let Some(V::Inst(r0)) = self.lat_copy(&effects, V::Inst(i), &avail_pre, &home, &first, &mut made0, &mut list0, base0, true, form >= 2, uniform) else {
                    done.refuse("address not made again before the loop");
                    continue;
                };
                let ids_q: Vec<u32> = (base..base0).collect();
                let ids_pre: Vec<u32> = (base0..base0 + list0.len() as u32).collect();
                self.insts.extend(list);
                self.insts.extend(list0);
                self.blocks[q].body.extend(&ids_q);
                self.blocks[pre].body.extend(&ids_pre);
                // each component: extract in both places, a phi in the header
                let ty_of = |m: &Module, u: usize| m.insts[u].ty;
                let uses: Vec<usize> = (0..base as usize)
                    .filter(|&u| matches!(self.insts[u].op, Op::Extract(V::Inst(x), _) if x == i))
                    .collect();
                let mut phi_of: HashMap<u32, u32> = HashMap::new();
                for u in uses {
                    let Op::Extract(_, k) = self.insts[u].op else { continue };
                    let phi = match phi_of.get(&k) {
                        Some(&p) => p,
                        None => {
                            let ty = ty_of(self, u);
                            let en = self.insts.len() as u32;
                            self.insts.push(Inst { ty, op: Op::Extract(V::Inst(rn), k) });
                            self.blocks[q].body.push(en);
                            let e0 = self.insts.len() as u32;
                            self.insts.push(Inst { ty, op: Op::Extract(V::Inst(r0), k) });
                            self.blocks[pre].body.push(e0);
                            let p = self.insts.len() as u32;
                            self.insts.push(Inst { ty, op: Op::Phi(vec![(V::Inst(e0), pre), (V::Inst(en), l)]) });
                            self.blocks[h].phis.push(p);
                            phi_of.insert(k, p);
                            p
                        }
                    };
                    // the old extract becomes the phi's value: a select of it with itself
                    // would be folded; replace its uses instead
                    let old = u as u32;
                    for w in 0..self.insts.len() {
                        if w as u32 == phi {
                            continue;
                        }
                        super::opt::map_operands(&mut self.insts[w].op, |v| if v == V::Inst(old) { V::Inst(phi) } else { v });
                    }
                    for blk in &mut self.blocks {
                        if let Some(Term::CondBr(V::Inst(x), t, f)) = blk.term
                            && x == old
                        {
                            blk.term = Some(Term::CondBr(V::Inst(phi), t, f));
                        }
                    }
                }
                done.moved += 1;
            }
        }
        LOOP_SEEN.fetch_add(u64::from(done.seen), Relaxed);
        LOOP_MADE.fetch_add(u64::from(done.moved), Relaxed);
        done
    }

    /// Whether `x`, made in the loop `body`, has the same value every step: made of values
    /// from outside by pure instructions and reads of the read-only views of `steady`.
    #[allow(clippy::too_many_arguments)]
    fn lat_invariant(&self, effects: &[Effect], x: u32, home: &[usize], body: &HashSet<usize>, steady: &HashSet<V>, lanes: bool, memo: &mut HashMap<u32, bool>) -> bool {
        let b = home.get(x as usize).copied().unwrap_or(usize::MAX);
        if b == usize::MAX {
            return false;
        }
        if !body.contains(&b) {
            return true;
        }
        if let Some(&k) = memo.get(&x) {
            return k;
        }
        memo.insert(x, false);
        let read_ok = self.lat_read(x).is_some_and(|(hv, s)| {
            steady.contains(&hv) && self.lat_heap_view(hv, false) && s.is_none_or(|s| steady.contains(&s) && self.lat_heap_view(s, true))
        });
        let kind_ok = !matches!(self.insts[x as usize].op, Op::Phi(_)) && (read_ok || self.lat_pure(effects, x) || (lanes && self.lat_lanes(effects, x)));
        let mut ok = kind_ok;
        if ok {
            let mut operands = Vec::new();
            for_each_operand(&self.insts[x as usize].op, |v| operands.push(v));
            ok = operands.into_iter().all(|v| match v {
                V::Inst(y) => self.lat_invariant(effects, y, home, body, steady, lanes, memo),
                _ => true,
            });
        }
        memo.insert(x, ok);
        ok
    }

    /// The header phis (of `h`) the address of `v` is made of, through pure instructions of
    /// the loop; `ok` false if it takes another value of the loop (a phi of another block, a
    /// read, an effect).
    #[allow(clippy::too_many_arguments)]
    fn lat_phis_of(
        &self,
        effects: &[Effect],
        v: V,
        home: &[usize],
        body: &HashSet<usize>,
        h: usize,
        steady: &HashSet<V>,
        lanes: bool,
        out: &mut HashSet<u32>,
        ok: &mut bool,
        depth: usize,
        why: &mut &'static str,
    ) {
        let V::Inst(i) = v else { return };
        let b = home.get(i as usize).copied().unwrap_or(usize::MAX);
        if b == usize::MAX {
            *ok = false;
            *why = "address: a value made nowhere";
            return;
        }
        if !body.contains(&b) {
            return;
        }
        if depth > SLICE {
            *ok = false;
            *why = "address: slice deeper than the limit";
            return;
        }
        if let Op::Phi(_) = self.insts[i as usize].op {
            if b == h {
                out.insert(i);
            } else {
                *ok = false;
                *why = "address: a phi of an inner block (a branch merge or an inner loop)";
            }
            return;
        }
        let top = depth == 0 && self.lat_read(i).is_some();
        // form 2 (`steady` not empty): a read of a read-only view every step reads
        let inner = !top
            && self.lat_read(i).is_some_and(|(hv, s)| {
                steady.contains(&hv) && self.lat_heap_view(hv, false) && s.is_none_or(|s| steady.contains(&s) && self.lat_heap_view(s, true))
            });
        if !top && !inner && !self.lat_pure(effects, i) && !(lanes && self.lat_lanes(effects, i)) {
            *ok = false;
            *why = if self.lat_read(i).is_some() || matches!(self.insts[i as usize].op, Op::Load(..)) {
                "address: a read made in the loop (a dependent read)"
            } else {
                match self.lat_dx(i) {
                    Some(59) => "address: a constant read in the loop (cbufferLoadLegacy)",
                    Some(_) => "address: another dx call with an effect",
                    None if matches!(self.insts[i as usize].op, Op::Call(..)) => "address: a call (not dx) with an effect",
                    None => "address: a store / atomic in the slice",
                }
            };
            return;
        }
        let mut operands = Vec::new();
        for_each_operand(&self.insts[i as usize].op, |x| operands.push(x));
        for x in operands {
            self.lat_phis_of(effects, x, home, body, h, steady, lanes, out, ok, depth + 1, why);
            if !*ok {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Module, Term, pred};
    use super::*;

    /// What the loop of [`module`] holds.
    #[derive(Clone, Copy, Default)]
    struct Shape {
        /// a store through a UAV view of the heap in the loop
        uav_store: bool,
        /// the same store through a bound view (not the heap)
        bound_store: bool,
        /// the gather's place comes from a table read in the loop
        dependent: bool,
        /// the way in is a branch that may pass the loop
        branch_in: bool,
        /// the gather's place takes a wave read of the step counter
        wave: bool,
        /// the step counter starts at each lane's thread id, not at a read every lane shares
        lane_init: bool,
        /// more reads in the loop at place i + k, each taking all four components
        extra: u32,
    }

    /// entry: views; br loop. loop: i = phi(0, i + 1); r = read(srv, i [+ table read]);
    /// acc += r; [store]; br (i + 1 < 8) loop, exit. exit: ret.
    fn module(shape: Shape) -> Module {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(f_heap_ty);
        let f_heap = m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);
        let f_tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_tid_ty);
        let f_tid = m.function("dx.op.threadId.i32", f_tid_ty, Some(Attr::ReadNone), false);

        let entry = m.new_block();
        let body = m.new_block();
        let exit = m.new_block();
        let c = |m: &mut Module, v: u32| m.i32(v);
        let srv_props = {
            let k = c(&mut m, 11);
            let z = c(&mut m, 0);
            m.aggregate(props_ty, &[k, z])
        };
        let uav_props = {
            let k = c(&mut m, 11 | PROPS_UAV as u32);
            let z = c(&mut m, 0);
            m.aggregate(props_ty, &[k, z])
        };
        let no = m.bool(false);
        let op_heap = c(&mut m, HANDLE_FROM_HEAP as u32);
        let op_ann = c(&mut m, ANNOTATE_HANDLE as u32);
        let heap = |m: &mut Module, slot: u32, props: V| {
            let s = m.i32(slot);
            let raw = m.call(entry, f_heap, vec![op_heap, s, no, no]);
            m.call(entry, f_ann, vec![op_ann, raw, props])
        };
        let srv = heap(&mut m, 1, srv_props);
        let table = heap(&mut m, 2, srv_props);
        let uav = heap(&mut m, 3, uav_props);
        let bound = {
            let z = c(&mut m, 0);
            let one = c(&mut m, 1);
            let k = c(&mut m, 1);
            let k8 = m.i8(1);
            let rb = m.aggregate(bind_ty, &[z, z, z, k8]);
            let op_bind = c(&mut m, 217);
            let raw = m.call(entry, f_bind, vec![op_bind, rb, one, no]);
            let _ = k;
            m.call(entry, f_ann, vec![op_ann, raw, uav_props])
        };
        // a read of `srv` outside the loop: the view is read on every path
        let op_load = c(&mut m, RAW_BUFFER_LOAD as u32);
        let undef = m.undef(i32t);
        let mask = m.i8(1);
        let align = c(&mut m, 4);
        let zero = c(&mut m, 0);
        let r_pre = m.call(entry, f_load, vec![op_load, srv, zero, undef, mask, align]);
        let x_pre = m.extract(entry, r_pre, 0);
        let go = m.cmp(entry, pred::SLT, x_pre, x_pre);
        let tid = {
            let op = c(&mut m, 93);
            let z = c(&mut m, 0);
            m.call(entry, f_tid, vec![op, z])
        };
        m.terminate(entry, if shape.branch_in { Term::CondBr(go, exit, body) } else { Term::Br(body) });

        let i = m.phi(body, i32t);
        let acc = m.phi(body, i32t);
        let place = if shape.dependent {
            let sixteen = c(&mut m, 16);
            let t = m.call(body, f_load, vec![op_load, table, sixteen, undef, mask, align]);
            let tv = m.extract(body, t, 0);
            m.bin(body, Bin::Add, i, tv)
        } else if shape.wave {
            let op_wave = c(&mut m, 118);
            let w = m.call(body, f_wave, vec![op_wave, i]);
            m.bin(body, Bin::Add, i, w)
        } else {
            m.bin(body, Bin::Add, i, i)
        };
        let r = m.call(body, f_load, vec![op_load, srv, place, undef, mask, align]);
        let x = m.extract(body, r, 0);
        let mut acc2 = m.bin(body, Bin::Add, acc, x);
        for k in 0..shape.extra {
            let kk = c(&mut m, 100 + k);
            let at = m.bin(body, Bin::Add, i, kk);
            let rk = m.call(body, f_load, vec![op_load, srv, at, undef, mask, align]);
            for comp in 0..4 {
                let xk = m.extract(body, rk, comp);
                acc2 = m.bin(body, Bin::Add, acc2, xk);
            }
        }
        if shape.uav_store || shape.bound_store {
            let op_store = c(&mut m, RAW_BUFFER_STORE as u32);
            let h = if shape.bound_store { bound } else { uav };
            let f = c(&mut m, 15);
            m.call(body, f_store, vec![op_store, h, i, undef, acc2, acc2, acc2, acc2, f, align]);
        }
        let one = c(&mut m, 1);
        let next = m.bin(body, Bin::Add, i, one);
        let eight = c(&mut m, 8);
        let more = m.cmp(body, pred::SLT, next, eight);
        m.terminate(body, Term::CondBr(more, body, exit));
        m.set_phi(i, vec![(if shape.lane_init { tid } else { x_pre }, entry), (next, body)]);
        m.set_phi(acc, vec![(zero, entry), (acc2, body)]);
        let _keep = m.bin(exit, Bin::Add, acc2, acc2);
        m.terminate(exit, Term::Ret);
        m
    }

    fn reads_in_loop(m: &Module) -> usize {
        m.blocks[1].body.iter().filter(|&&i| m.lat_read(i).is_some()).count()
    }

    #[test]
    fn form_1_makes_the_next_step_read_of_a_plain_loop() {
        let mut m = module(Shape::default());
        let before = m.insts.len();
        let r = m.loop_prefetch(false, 1);
        assert_eq!((r.seen, r.moved), (1, 1), "{r:?}");
        assert!(m.insts.len() > before);
        // the next-step read sits in the loop, the first step's in the entry, the old read is
        // left unread (the dead pass takes it)
        assert_eq!(reads_in_loop(&m), 2);
        assert!(m.blocks[1].phis.len() == 3, "a phi carries the read's component");
    }

    #[test]
    fn form_1_refuses_a_loop_that_stores_and_form_2_takes_a_uav_store() {
        let shape = Shape { uav_store: true, ..Shape::default() };
        let mut m = module(shape);
        let r = m.loop_prefetch(false, 1);
        assert_eq!(r.moved, 0);
        assert_eq!(r.refused.get("loop that writes"), Some(&1), "{r:?}");
        let mut m = module(shape);
        let r = m.loop_prefetch(false, 2);
        assert_eq!(r.moved, 1, "{r:?}");
    }

    /// Must refuse: a store through a bound view is not known to be apart from the reads.
    #[test]
    fn form_2_refuses_a_store_not_through_a_heap_uav_view() {
        let mut m = module(Shape { bound_store: true, ..Shape::default() });
        let r = m.loop_prefetch(false, 2);
        assert_eq!(r.moved, 0);
        assert_eq!(r.refused.get("loop that writes (not only stores through UAV views)"), Some(&1), "{r:?}");
    }

    #[test]
    fn form_2_takes_a_table_read_into_the_next_step_address_and_form_1_does_not() {
        let shape = Shape { dependent: true, ..Shape::default() };
        let mut m = module(shape);
        let r = m.loop_prefetch(false, 1);
        // form 1 (one round): the table read (same place every step) is made ahead, held round
        // the loop; the gather, whose place takes it, is refused
        assert_eq!(r.seen, 2);
        assert_eq!(r.moved, 1, "{r:?}");
        assert_eq!(r.refused.get("address: a read made in the loop (a dependent read)"), Some(&1), "{r:?}");
        // form 2: the gather is made ahead with this step's table value (it dominates the
        // next-step block); the table read is not held round the loop
        let mut m2 = module(shape);
        let phis = m2.blocks[1].phis.len();
        let r2 = m2.loop_prefetch(false, 2);
        assert_eq!(r2.seen, 2);
        assert_eq!(r2.moved, 1, "{r2:?}");
        assert_eq!(r2.refused.get("a read at the same place every step (nothing to fetch ahead)"), Some(&1), "{r2:?}");
        assert_eq!(m2.blocks[1].phis.len(), phis + 1, "one phi: the gather's component");
        // the first step's gather (in the entry) makes the table read again there
        let reads_in_entry = |m: &Module| m.blocks[0].body.iter().filter(|&&i| m.lat_read(i).is_some()).count();
        assert_eq!(reads_in_entry(&m2), 1 + 2, "the entry's own read, the table read and the first gather");
    }

    /// Must refuse (every form): the first step's read would run when the loop does not.
    #[test]
    fn a_loop_entered_by_a_branch_that_may_pass_it_is_refused() {
        for form in [1, 2] {
            let mut m = module(Shape { branch_in: true, ..Shape::default() });
            let r = m.loop_prefetch(false, form);
            assert_eq!(r.moved, 0);
            assert_eq!(r.refused.get("loop entered by a branch that may pass it"), Some(&1), "form {form}: {r:?}");
        }
    }

    /// A wave read in the address is made again for the next step only in a loop whose lanes
    /// stay together (every branch tests a value all its lanes share).
    #[test]
    fn form_2_takes_a_wave_read_in_a_loop_of_lanes_that_stay_together() {
        let mut m = module(Shape { wave: true, ..Shape::default() });
        let r = m.loop_prefetch(false, 2);
        assert_eq!(r.moved, 1, "{r:?}");
        assert_eq!(r.refused.get("loop (not a read): its lanes stay together, wave operations let in"), Some(&1), "{r:?}");
        // form 1 never takes one
        let mut m = module(Shape { wave: true, ..Shape::default() });
        let r = m.loop_prefetch(false, 1);
        assert_eq!(r.moved, 0, "{r:?}");
        assert_eq!(r.refused.get("address: another dx call with an effect"), Some(&1), "{r:?}");
    }

    /// Must refuse: the counter starts at each lane's own value, so lanes may leave the loop
    /// at different steps and a wave read made a step early may see other lanes.
    #[test]
    fn form_2_refuses_a_wave_read_where_lanes_may_part() {
        let mut m = module(Shape { wave: true, lane_init: true, ..Shape::default() });
        let r = m.loop_prefetch(false, 2);
        assert_eq!(r.moved, 0, "{r:?}");
        assert_eq!(r.refused.get("loop (not a read): its lanes stay together, wave operations let in"), None, "{r:?}");
        assert_eq!(r.refused.get("address: another dx call with an effect"), Some(&1), "{r:?}");
    }

    /// Form 3 keeps the next-step reads within the budget (must fail past it): 1 + 5 x 4
    /// components = 21 > 16, so two of the four-component reads stay; form 2 makes all six.
    #[test]
    fn form_3_keeps_to_its_register_budget() {
        let shape = Shape { extra: 5, ..Shape::default() };
        let mut m = module(shape);
        let r2 = m.loop_prefetch(false, 2);
        assert_eq!(r2.moved, 6, "{r2:?}");
        let mut m = module(shape);
        let r3 = m.loop_prefetch(false, 3);
        assert_eq!(r3.moved, 4, "{r3:?}");
        assert_eq!(r3.refused.get("over the register budget of form 3"), Some(&2), "{r3:?}");
        // under the budget, form 3 is form 2
        let shape = Shape { dependent: true, ..Shape::default() };
        let (mut a, mut b) = (module(shape), module(shape));
        assert_eq!(a.loop_prefetch(false, 2).moved, b.loop_prefetch(false, 3).moved);
        assert_eq!(a.write(), b.write());
    }

    /// The plant: the next-step read takes the CURRENT step's place.
    #[test]
    fn the_plant_reads_the_current_step_again() {
        let mut m = module(Shape::default());
        let r = m.loop_prefetch(true, 1);
        assert_eq!(r.moved, 1);
        // the next-step read's place is made of `i` (the header phi), not of `i + 1`
        let phi_i = m.blocks[1].phis[0];
        let made: Vec<u32> = m.blocks[1].body.iter().copied().filter(|&i| m.lat_read(i).is_some()).collect();
        let next_read = *made.last().expect("the next-step read");
        let Op::Call(_, args) = &m.insts[next_read as usize].op else { panic!() };
        let V::Inst(a) = args[2] else { panic!("an address made") };
        let mut ops = Vec::new();
        for_each_operand(&m.insts[a as usize].op, |v| ops.push(v));
        assert!(ops.iter().all(|&v| v == V::Inst(phi_i)), "planted address {ops:?}");
    }
}
