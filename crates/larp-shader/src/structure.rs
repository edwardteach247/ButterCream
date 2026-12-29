//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and what they compute is only read
//! through derivatives and quad reads.
//!
//! A pixel program's kill is the exception to "each lane can decide alone"
//! ([`live_quad_sources`]): the console clears the killed lanes from its live
//! mask, leaves when no lane of the wave is live, and otherwise goes on in
//! whole-quad mode (`s_wqm` of the live mask into EXEC), so a killed lane of a
//! quad that still has a live lane runs on and its quad reads its values. The
//! lane's condition for leaving is that no lane of its quad is live
//! ([`Atom::QuadLive`]), not that its own bit is clear.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// Some lane of the quad has its bit of this mask value set: a pixel program's live
    /// mask after a kill, which `s_wqm` widens into EXEC ([`live_quad_sources`]). The
    /// branch that leaves where SCC of the kill says no lane is live is taken by the
    /// lanes of the quads without a live lane.
    QuadLive(Value),
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the register pair
    /// as it is read where the mask is used, (low dword, high dword); in
    /// wave32 both are the one dword. Lanes 32-63 take theirs from the high
    /// dword, whichever instruction wrote it: the halves of a mask moved
    /// apart (two `s_mov_b32`, a parked pair restored as two scalars) are
    /// still the pair the use reads.
    Opaque(Value, Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
    /// Of a register (low dword, high dword; one dword twice in wave32) that holds a number on
    /// some ways to it and a lane mask on others ([`Structured::mixed`]): where a number came,
    /// whether it is equal to this word, which is one answer for the wave. Where a mask came it
    /// holds: nothing is said there beyond the lane's own bit (`S-22`, `02-larpcity 31c028ed8`).
    Same(Value, Value, Word),
    /// Pixel-shader helper lane predicate derived from subtracting an unmodified entry `EXEC`
    /// from a `s_wqm`-widened mask (`[CLEAN-ROOM]` `S-25`). Lowered strictly to
    /// `dx.op.isHelperLane.i1` (op `221`) on `Stage::Ps`, and `false` elsewhere.
    Helper,
}

/// What [`Atom::Same`] compares a register with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Word {
    /// (In wave32 the low dword alone.)
    Constant(u64),
    /// A number in a register: low dword, high dword.
    Register(Value, Value),
}

impl Atom {
    /// The values the atom's lane bit is read from: one, both dwords of an
    /// opaque mask or of each register compared, none for a constant or helper predicate.
    pub fn values(self) -> impl Iterator<Item = Value> {
        let pair = |lo: Value, hi: Value| [Some(lo), (hi != lo).then_some(hi)];
        let none = [None, None];
        let (a, b) = match self {
            Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::QuadLive(v) => {
                ([Some(v), None], none)
            }
            Atom::Opaque(lo, hi) | Atom::Same(lo, hi, Word::Constant(_)) => (pair(lo, hi), none),
            Atom::Same(lo, hi, Word::Register(l, h)) => (pair(lo, hi), pair(l, h)),
            Atom::Constant(_) | Atom::Helper => (none, none),
        };
        a.into_iter().chain(b).flatten()
    }
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    /// Intrusive hash-chain next pointer per node (`u32::MAX` = end).
    next: Vec<u32>,
    /// Power-of-two bucket heads into [`Self::nodes`] (`u32::MAX` = empty).
    buckets: Vec<u32>,
    /// Direct-mapped CUDD-style `ite(f, g, h) -> r` cache (power-of-two length).
    ite_cache: Vec<(Bool, Bool, Bool, Bool)>,
    /// Pairs [`Self::disjoint`] lately proved disjoint, by the hash of the pair
    /// ([`disjoint_key`]; `u64::MAX`: empty), a later one overwriting: a lost one is proved
    /// again. The nodes never change, so neither does a pair's answer.
    apart: Vec<u64>,
    /// Pairs stored in `apart` since it last grew.
    apart_stored: usize,
    /// Memoized results of [`Self::compose`] keyed by `(b, var, f)` (`72-kittygasm` `e1b4195f2`,
    /// GPL-3.0-or-later): nodes are immutable so results are pure functions of `(b, var, f)`.
    composed: Map<(Bool, Bool, Bool), Bool>,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    overflow: bool,
    /// Per-table node limit (`MAX_NODES` ordinarily; up to `MAX_RT_NODES` for `structure_rt_sites`).
    node_limit: usize,
    /// An atom's number xor this is its variable, and a smaller variable is nearer the root:
    /// 0 for the earliest atom at the root, [`NEWEST_FIRST`] for the latest.
    flip: u32,
}

/// Persistent memo for [`Bools::assume_true`] and [`Bools::forget_where_cached`]
/// (`72-kittygasm` `e1b4195f2`, GPL-3.0-or-later).
#[derive(Default)]
#[allow(dead_code)]
pub(crate) struct Forgotten(Map<Bool, Bool>);

/// [`Bools::flip`] for a later atom nearer the root (`09-darner 6b94e895`, `W12D-8`).
/// A branch tests an atom made after those of the conditions it is nested in: `reach and test`
/// is then a node or two on top of `reach`, whereas the earliest-first order copies all of
/// `reach` to put the test below it for every block.
const NEWEST_FIRST: u32 = u32::MAX >> 1;

/// The tables below have small integer keys; SipHash dominated run time.
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
type Set<K> = HashSet<K, BuildHasherDefault<Fx>>;

/// FxHash's multiply-rotate step.
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
const MAX_RT_NODES: usize = 1 << 25;
const RT_NODES_PER_BLOCK_PAIR: usize = 8;
/// Case splits [`Bools::meet`] makes before it gives up.
const MAX_MEET: usize = 1 << 16;
/// Conditions [`Meets`] keeps; past that, they are searched anew.
const MAX_MEETS: usize = 1 << 18;

/// What [`Bools::meet`] found out about one [`Bools`], for its later calls:
/// the conditions no lane satisfies.
#[derive(Debug, Default)]
pub struct Meets {
    /// (only looked up in and added to, never walked: its hash orders nothing)
    none: HashSet<Box<[u32]>, BuildHasherDefault<FxWords>>,
}

/// [`Fx`] eight bytes a step: a condition set of [`Meets`] is hashed as one slice, which
/// [`Fx`] takes a byte at a time.
#[derive(Default)]
struct FxWords(Fx);

impl Hasher for FxWords {
    fn finish(&self) -> u64 {
        self.0.finish()
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for w in &mut words {
            self.0
                .write_u64(u64::from_le_bytes(w.try_into().expect("eight bytes")));
        }
        let rest = words.remainder();
        if !rest.is_empty() {
            let mut last = [0; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.0.write_u64(u64::from_le_bytes(last));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.0.write_u32(n);
    }

    fn write_u64(&mut self, n: u64) {
        self.0.write_u64(n);
    }

    fn write_usize(&mut self, n: usize) {
        self.0.write_usize(n);
    }
}

const ITE_EMPTY: (Bool, Bool, Bool, Bool) = (Bool(u32::MAX), Bool(0), Bool(0), Bool(0));
const ITE_INIT_LEN: usize = 1 << 11; // 2048 slots (32 KiB)
/// Cap on the lossy `ite` cache (16 bytes a slot, so 4 MiB at most): keeps
/// multi-thread L3 footprint bounded without changing node numbering.
const ITE_MAX_LEN: usize = 1 << 18; // 262144 slots (4 MiB)

/// Slots in a fresh [`Bools::apart`]; it grows 4x when an eighth full, up to `APART_MAX`.
const APART_MIN: usize = 1 << 8;
/// Cap on the lossy [`Bools::apart`] (8 bytes a slot, so 2 MiB at most).
const APART_MAX: usize = 1 << 18;

/// The key of the pair (`a`, `b` negated where `neg`) in [`Bools::apart`]: node numbers are
/// below `MAX_NODES`, so it is never `u64::MAX`.
#[inline]
fn disjoint_key(a: Bool, b: Bool, neg: bool) -> u64 {
    u64::from(a.0) | u64::from(b.0) << 32 | u64::from(neg) << 31
}

/// The slot of `key` in a [`Bools::apart`] of `len` slots.
#[inline]
fn apart_slot(key: u64, len: usize) -> usize {
    let x = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((x ^ x >> 29) as usize) & (len - 1)
}

#[inline]
fn hash_node(v: u32, lo: Bool, hi: Bool) -> usize {
    let mut h = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (lo.0 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (hi.0 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (h ^ (h >> 31)) as usize
}

#[inline]
fn hash_ite(f: Bool, g: Bool, h: Bool) -> usize {
    let mut x = (f.0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= (g.0 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= (h.0 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)) as usize
}

impl Bools {
    fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Pre-sized BDD table (`50-larp-nerr 54ea8fa`, W9D-13): avoids repeated vector
    /// reallocations and rehashes across widening/retry passes on the same shader.
    fn with_capacity(hint: usize) -> Self {
        let cap = hint.clamp(2, MAX_NODES);
        let buckets_len = (cap * 2).next_power_of_two().clamp(256, MAX_NODES * 2);
        let ite_len = (cap * 2).next_power_of_two().clamp(ITE_INIT_LEN, ITE_MAX_LEN);
        let mut nodes = Vec::with_capacity(cap);
        nodes.push((TERMINAL, Bool::FALSE, Bool::FALSE));
        nodes.push((TERMINAL, Bool::TRUE, Bool::TRUE));
        let mut next = Vec::with_capacity(cap);
        next.push(u32::MAX);
        next.push(u32::MAX);
        Bools {
            nodes,
            next,
            buckets: vec![u32::MAX; buckets_len],
            ite_cache: vec![ITE_EMPTY; ite_len],
            apart: vec![u64::MAX; APART_MIN],
            apart_stored: 0,
            composed: Map::default(),
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            overflow: false,
            node_limit: MAX_NODES,
            flip: 0,
        }
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.push((TERMINAL, Bool::FALSE, Bool::FALSE));
        self.nodes.push((TERMINAL, Bool::TRUE, Bool::TRUE));
        self.next.clear();
        self.next.push(u32::MAX);
        self.next.push(u32::MAX);
        self.buckets.fill(u32::MAX);
        self.ite_cache.fill(ITE_EMPTY);
        self.apart.fill(u64::MAX);
        self.apart_stored = 0;
        self.composed.clear();
        self.atoms.clear();
        self.born.clear();
        self.ids.clear();
        self.overflow = false;
    }

    /// An empty table of each order.
    #[cfg(test)]
    pub(crate) fn in_both_orders() -> [Self; 2] {
        [0, NEWEST_FIRST].map(|flip| Bools {
            flip,
            ..Bools::new()
        })
    }

    /// An empty table that has a variable for each atom of `self`, a later atom nearer
    /// the root.
    fn newest_first(&self) -> Self {
        let mut b = Bools::new();
        if self.flip == NEWEST_FIRST {
            b.atoms = self.atoms.clone();
            b.born = self.born.clone();
            b.ids = self.ids.clone();
            b.flip = self.flip;
            return b;
        }
        b.atoms = self.atoms.iter().rev().copied().collect();
        b.born = self.born.iter().rev().copied().collect();
        b.ids = b.atoms.iter().enumerate().map(|(v, &a)| (a, v as u32)).collect();
        b
    }

    /// A table with the nodes and variables of `self`, without its memo of results.
    pub(crate) fn same_nodes(&self) -> Self {
        Bools {
            nodes: self.nodes.clone(),
            next: self.next.clone(),
            buckets: self.buckets.clone(),
            ite_cache: vec![ITE_EMPTY; ITE_INIT_LEN],
            apart: vec![u64::MAX; APART_MIN],
            apart_stored: 0,
            composed: Map::default(),
            atoms: self.atoms.clone(),
            born: self.born.clone(),
            ids: self.ids.clone(),
            overflow: self.overflow,
            node_limit: self.node_limit,
            flip: self.flip,
        }
    }

    /// `x`, a node of `other`, as a node here: its Shannon expansion rebuilt in this
    /// table's order, so the same function. `memo` holds the nodes of `other` this
    /// made before. Every atom of `other` has a variable here.
    fn import(&mut self, other: &Bools, x: Bool, memo: &mut Map<Bool, Bool>) -> Bool {
        if x == Bool::TRUE || x == Bool::FALSE {
            return x;
        }
        if let Some(&r) = memo.get(&x) {
            return r;
        }
        let (v, lo, hi) = other.nodes[x.0 as usize];
        let lo = self.import(other, lo, memo);
        let hi = self.import(other, hi, memo);
        let var = self.ids[&other.atoms[(v ^ other.flip) as usize]] ^ self.flip;
        let var = self.mk(var, Bool::FALSE, Bool::TRUE);
        let r = self.ite(var, hi, lo);
        memo.insert(x, r);
        r
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[(v ^ self.flip) as usize], lo, hi))
    }

    /// The atoms `b` depends on, the earliest first.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        let mut atoms: Vec<u32> = self.vars(b).into_iter().map(|v| v ^ self.flip).collect();
        atoms.sort_unstable();
        atoms.into_iter().map(|a| self.atoms[a as usize]).collect()
    }

    fn vars(&self, b: Bool) -> Vec<u32> {
        let mut seen: Set<Bool> = Set::default();
        let mut have: Set<u32> = Set::default();
        let (mut vars, mut stack) = (Vec::new(), vec![b]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            if have.insert(v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    pub(crate) fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = *self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.born.push(born);
            (self.atoms.len() - 1) as u32
        });
        self.mk(v ^ self.flip, Bool::FALSE, Bool::TRUE)
    }

    fn grow_buckets(&mut self) {
        let new_len = self.buckets.len() * 2;
        self.buckets.clear();
        self.buckets.resize(new_len, u32::MAX);
        let mask = new_len - 1;
        for idx in 2..self.nodes.len() {
            let (v, lo, hi) = self.nodes[idx];
            let b = hash_node(v, lo, hi) & mask;
            self.next[idx] = self.buckets[b];
            self.buckets[b] = idx as u32;
        }
        if self.ite_cache.len() < ITE_MAX_LEN && self.nodes.len() > self.ite_cache.len() / 2 {
            let new_ite = (self.ite_cache.len() * 2).min(ITE_MAX_LEN);
            self.ite_cache.clear();
            self.ite_cache.resize(new_ite, ITE_EMPTY);
        }
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        if lo == hi {
            return lo;
        }
        let h = hash_node(v, lo, hi);
        let mask = self.buckets.len() - 1;
        let mut cur = self.buckets[h & mask];
        while cur != u32::MAX {
            let entry = self.nodes[cur as usize];
            if entry.0 == v && entry.1 == lo && entry.2 == hi {
                return Bool(cur);
            }
            cur = self.next[cur as usize];
        }
        if self.nodes.len() >= self.node_limit {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return Bool::FALSE;
        }
        if self.nodes.len() > self.buckets.len() {
            self.grow_buckets();
        }
        let idx = self.nodes.len() as u32;
        let b = h & (self.buckets.len() - 1);
        self.nodes.push((v, lo, hi));
        self.next.push(self.buckets[b]);
        self.buckets[b] = idx;
        Bool(idx)
    }

    /// Looks up `(v, lo, hi)` in `buckets` without allocating a new node (`51-larp-battlemage` WD-4).
    fn lookup_mk(&self, v: u32, lo: Bool, hi: Bool) -> Option<Bool> {
        if lo == hi {
            return Some(lo);
        }
        let h = hash_node(v, lo, hi);
        let mask = self.buckets.len() - 1;
        let mut cur = self.buckets[h & mask];
        while cur != u32::MAX {
            let entry = self.nodes[cur as usize];
            if entry.0 == v && entry.1 == lo && entry.2 == hi {
                return Some(Bool(cur));
            }
            cur = self.next[cur as usize];
        }
        None
    }

    /// Returns the existing node for `!b` if already present in this table, without mutating it.
    pub(crate) fn lookup_not(&self, b: Bool) -> Option<Bool> {
        fn go(
            s: &Bools,
            b: Bool,
            memo: &mut Map<Bool, Bool>,
            budget: &mut usize,
        ) -> Option<Bool> {
            if b == Bool::FALSE {
                return Some(Bool::TRUE);
            }
            if b == Bool::TRUE {
                return Some(Bool::FALSE);
            }
            if let Some(&r) = memo.get(&b) {
                return Some(r);
            }
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            let (v, lo, hi) = s.nodes[b.0 as usize];
            let nlo = go(s, lo, memo, budget)?;
            let nhi = go(s, hi, memo, budget)?;
            let r = s.lookup_mk(v, nlo, nhi)?;
            memo.insert(b, r);
            Some(r)
        }
        let mut budget = 256usize;
        go(self, b, &mut Map::default(), &mut budget)
    }

    /// Cofactors of `b` for `v`, which is `b`'s top variable or above it.
    fn split(&self, b: Bool, v: u32) -> (Bool, Bool) {
        match self.nodes[b.0 as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        }
    }

    fn ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        if f == Bool::TRUE || g == h {
            return g;
        }
        if f == Bool::FALSE {
            return h;
        }
        if (g, h) == (Bool::TRUE, Bool::FALSE) {
            return f;
        }
        let slot_idx = hash_ite(f, g, h) & (self.ite_cache.len() - 1);
        let cached = self.ite_cache[slot_idx];
        if cached.0 == f && cached.1 == g && cached.2 == h {
            return cached.3;
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let ((f0, f1), (g0, g1), (h0, h1)) = (self.split(f, v), self.split(g, v), self.split(h, v));
        let lo = self.ite(f0, g0, h0);
        let hi = self.ite(f1, g1, h1);
        let r = self.mk(v, lo, hi);
        let idx = hash_ite(f, g, h) & (self.ite_cache.len() - 1);
        self.ite_cache[idx] = (f, g, h, r);
        r
    }

    pub(crate) fn and(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, b, Bool::FALSE)
    }

    pub(crate) fn or(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, Bool::TRUE, b)
    }

    pub(crate) fn not(&mut self, a: Bool) -> Bool {
        self.ite(a, Bool::FALSE, Bool::TRUE)
    }

    pub(crate) fn xor(&mut self, a: Bool, b: Bool) -> Bool {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }

    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        self.meet_seen(all, &mut Meets::default())
    }

    /// [`Self::meet`], which looks up in `seen` what earlier calls on these
    /// `Bools` found out and adds what it finds. Where `meet` answers that no
    /// lane satisfies them, so does this; it can also answer so where `meet`
    /// gives up.
    pub fn meet_seen(&self, all: &[(Bool, bool)], seen: &mut Meets) -> bool {
        self.meet_within(all, MAX_MEET, seen)
    }

    /// [`Self::meet_seen`] with `budget` case splits.
    fn meet_within(&self, all: &[(Bool, bool)], mut budget: usize, seen: &mut Meets) -> bool {
        let mut work = all
            .iter()
            .map(|&(b, holds)| b.0 << 1 | u32::from(holds))
            .collect();
        self.meet_in(0, &mut work, &mut budget, seen)
    }

    /// The search of [`Self::meet`] for the conditions `work[at..]` (a node
    /// doubled, plus one where it must hold), which it takes off `work`.
    ///
    /// The search is a case split on the top variable, and the cofactors of
    /// a few large functions come down to the same conditions over and over
    /// (a block's reach under a mask and under its negation share most of
    /// their nodes), so splitting each anew is exponential where the
    /// distinct conditions are few. `seen` keeps the conditions that no lane
    /// satisfies, and meeting one of them again costs nothing: the budget
    /// counts the splits this search makes, and it gives up only when the
    /// distinct conditions are that many. A search that splitting everything
    /// anew gives up for the paths through one large condition (a block's
    /// reach beside two small masks that exclude each other) finishes; and
    /// where splitting anew finds that no lane satisfies the conditions,
    /// this one finds the same.
    fn meet_in(
        &self,
        at: usize,
        work: &mut Vec<u32>,
        budget: &mut usize,
        seen: &mut Meets,
    ) -> bool {
        // Constants either fail or say nothing.
        let mut kept = at;
        for i in at..work.len() {
            let (b, holds) = (work[i] >> 1, work[i] & 1 != 0);
            if b > Bool::TRUE.0 {
                work[kept] = work[i];
                kept += 1;
            } else if (b == Bool::TRUE.0) != holds {
                work.truncate(at);
                return false;
            }
        }
        work.truncate(kept);
        if kept == at || *budget == 0 {
            work.truncate(at);
            return true;
        }
        // As a set: neither order nor repeats change the search.
        work[at..].sort_unstable();
        let mut end = at + 1;
        for i in at + 1..kept {
            if work[i] != work[end - 1] {
                work[end] = work[i];
                end += 1;
            }
        }
        work.truncate(end);
        if seen.none.contains(&work[at..]) {
            work.truncate(at);
            return false;
        }
        *budget -= 1;
        let top = |code: u32| self.nodes[(code >> 1) as usize].0;
        let v = work[at..].iter().map(|&c| top(c)).min().expect("not empty");
        let mut found = false;
        for value in [false, true] {
            for i in at..end {
                let (lo, hi) = self.split(Bool(work[i] >> 1), v);
                work.push((if value { hi } else { lo }).0 << 1 | work[i] & 1);
            }
            if self.meet_in(end, work, budget, seen) {
                found = true;
                break;
            }
        }
        if !found && seen.none.len() < MAX_MEETS {
            seen.none.insert(work[at..end].into());
        }
        work.truncate(at);
        found
    }

    /// Whether every lane that satisfies `a` satisfies `b`: whether `a` and the negation of
    /// `b` are [`Self::disjoint`], read off the nodes without making `a ∧ ¬b`.
    pub(crate) fn implies(&mut self, a: Bool, b: Bool) -> bool {
        self.disjoint(a, b, true)
    }

    /// Whether no lane satisfies both `a` and `b` (`b` negated where `neg`): whether
    /// `a ∧ b` (`a ∧ ¬b`) is the constant false. The same Shannon expansion [`Self::ite`]
    /// makes that node by, walked without making a node.
    fn disjoint(&mut self, a: Bool, b: Bool, neg: bool) -> bool {
        if a == Bool::FALSE {
            return true;
        }
        if b == Bool::TRUE || b == Bool::FALSE {
            return (b == Bool::TRUE) == neg;
        }
        if a == Bool::TRUE {
            return false;
        }
        if a == b {
            return neg;
        }
        let key = disjoint_key(a, b, neg);
        let slot = apart_slot(key, self.apart.len());
        if self.apart[slot] == key {
            return true;
        }
        let top = |x: Bool| self.nodes[x.0 as usize].0;
        let v = top(a).min(top(b));
        let ((a0, a1), (b0, b1)) = (self.split(a, v), self.split(b, v));
        if !(self.disjoint(a0, b0, neg) && self.disjoint(a1, b1, neg)) {
            return false;
        }
        self.apart_stored += 1;
        if self.apart_stored * 8 > self.apart.len() && self.apart.len() < APART_MAX {
            let grown = (self.apart.len() * 4).min(APART_MAX);
            let old = std::mem::replace(&mut self.apart, vec![u64::MAX; grown]);
            for k in old.into_iter().filter(|&k| k != u64::MAX) {
                let at = apart_slot(k, self.apart.len());
                self.apart[at] = k;
            }
            self.apart_stored = 0;
        }
        let slot = apart_slot(key, self.apart.len());
        self.apart[slot] = key;
        true
    }

    /// `b` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified: what still holds once those are redefined.
    fn forget(&mut self, b: Bool, from: usize, memo: &mut Map<Bool, Bool>) -> Bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.forget(lo, from, memo);
        let hi = self.forget(hi, from, memo);
        let r = if self.born[(v ^ self.flip) as usize] >= from {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        memo.insert(b, r);
        r
    }

    fn restrict(&mut self, b: Bool, v: u32, value: bool, memo: &mut Map<Bool, Bool>) -> Bool {
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL || bv > v {
            return b;
        }
        if bv == v {
            return if value { hi } else { lo };
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let l = self.restrict(lo, v, value, memo);
        let h = self.restrict(hi, v, value, memo);
        let r = self.mk(bv, l, h);
        memo.insert(b, r);
        r
    }

    /// Whether more nodes were asked for than the table holds: every result since is wrong.
    pub(crate) fn overflowed(&self) -> bool {
        self.overflow
    }

    /// The variable of `atom` as a boolean, if any function so far depends on it.
    pub(crate) fn var(&mut self, atom: Atom) -> Option<Bool> {
        let v = *self.ids.get(&atom)?;
        Some(self.mk(v ^ self.flip, Bool::FALSE, Bool::TRUE))
    }

    /// `b` where `atom`, which it depends on, is `value`.
    pub(crate) fn with(&mut self, b: Bool, atom: Atom, value: bool) -> Bool {
        let v = self.ids[&atom] ^ self.flip;
        self.restrict(b, v, value, &mut Map::default())
    }

    /// `b` with the variable `var` (a [`Self::var`]) replaced by the function `f`.
    pub(crate) fn compose(&mut self, b: Bool, var: Bool, f: Bool) -> Bool {
        let v = self.nodes[var.0 as usize].0;
        if v == TERMINAL {
            return b;
        }
        if f == Bool::TRUE {
            return self.restrict(b, v, true, &mut Map::default());
        }
        if f == Bool::FALSE {
            return self.restrict(b, v, false, &mut Map::default());
        }
        if let Some(&r) = self.composed.get(&(b, var, f)) {
            return r;
        }
        let hi = self.restrict(b, v, true, &mut Map::default());
        let lo = self.restrict(b, v, false, &mut Map::default());
        let r = self.ite(f, hi, lo);
        self.composed.insert((b, var, f), r);
        r
    }

    /// `b` with each variable in `vars` (each a [`Self::var`]) assumed true, equivalent to
    /// folding [`Self::compose`] with [`Bool::TRUE`] across `vars` using a caller-owned
    /// persistent memo (`72-kittygasm` `e1b4195f2`, GPL-3.0-or-later; respects `self.flip`).
    #[allow(dead_code)]
    pub(crate) fn assume_true(&mut self, b: Bool, vars: &[Bool], memo: &mut Forgotten) -> Bool {
        fn go(
            s: &mut Bools,
            b: Bool,
            vars: &Set<u32>,
            last: u32,
            memo: &mut Map<Bool, Bool>,
        ) -> Bool {
            let (v, lo, hi) = s.nodes[b.0 as usize];
            if v > last {
                return b;
            }
            if let Some(&r) = memo.get(&b) {
                return r;
            }
            let r = if vars.contains(&v) {
                go(s, hi, vars, last, memo)
            } else {
                let lo_r = go(s, lo, vars, last, memo);
                let hi_r = go(s, hi, vars, last, memo);
                if lo_r == lo && hi_r == hi {
                    b
                } else {
                    s.mk(v, lo_r, hi_r)
                }
            };
            memo.insert(b, r);
            r
        }
        let vars: Set<u32> = vars
            .iter()
            .map(|&x| self.nodes[x.0 as usize].0)
            .filter(|&v| v != TERMINAL)
            .collect();
        match vars.iter().copied().max() {
            Some(last) => go(self, b, &vars, last, &mut memo.0),
            None => b,
        }
    }

    /// Canonical (unflipped) atom index of a [`Self::var`] node, if non-terminal.
    /// Always un-XORs [`Self::flip`] so callers indexing dense bitsets never see
    /// `NEWEST_FIRST` (`u32::MAX ^ idx`) under reversed variable orderings!
    pub(crate) fn var_index(&self, var: Bool) -> Option<usize> {
        let v = self.nodes[var.0 as usize].0;
        (v != TERMINAL).then_some((v ^ self.flip) as usize)
    }

    /// Simultaneously restricts every variable with `vars[v ^ flip] == true` to `Bool::TRUE`
    /// in a single memoized ROBDD pass (replacing `O(|vars|)` sequential `compose(..., TRUE)` folds).
    pub(crate) fn restrict_vars_true_cached(
        &mut self,
        b: Bool,
        vars: &[bool],
        memo: &mut crate::det::HashMap<Bool, Bool>,
    ) -> Bool {
        fn go(
            s: &mut Bools,
            b: Bool,
            vars: &[bool],
            memo: &mut crate::det::HashMap<Bool, Bool>,
        ) -> Bool {
            let (v, lo, hi) = s.nodes[b.0 as usize];
            if v == TERMINAL {
                return b;
            }
            if let Some(&r) = memo.get(&b) {
                return r;
            }
            let r = if vars.get((v ^ s.flip) as usize).copied().unwrap_or(false) {
                go(s, hi, vars, memo)
            } else {
                let lo_r = go(s, lo, vars, memo);
                let hi_r = go(s, hi, vars, memo);
                if lo_r == lo && hi_r == hi {
                    b
                } else {
                    s.mk(v, lo_r, hi_r)
                }
            };
            memo.insert(b, r);
            r
        }
        go(self, b, vars, memo)
    }

    /// `b` with every atom born at a reverse-postorder index for which `gone` holds
    /// existentially quantified: what still holds for some value of those atoms.
    /// Current BDD node count (for profiling / diagnostics).
    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// [`Bools::forget_where`] against a precomputed RPO-indexed bitset with a caller-owned
    /// persistent memo (BDD nodes are immutable, so entries remain valid across calls).
    pub(crate) fn forget_where_cached(
        &mut self,
        b: Bool,
        gone: &[bool],
        memo: &mut crate::det::HashMap<Bool, Bool>,
    ) -> Bool {
        fn go(
            s: &mut Bools,
            b: Bool,
            gone: &[bool],
            memo: &mut crate::det::HashMap<Bool, Bool>,
        ) -> Bool {
            let (v, lo, hi) = s.nodes[b.0 as usize];
            if v == TERMINAL {
                return b;
            }
            if let Some(&r) = memo.get(&b) {
                return r;
            }
            let lo_r = go(s, lo, gone, memo);
            let hi_r = go(s, hi, gone, memo);
            let r = if gone
                .get(s.born[(v ^ s.flip) as usize])
                .copied()
                .unwrap_or(false)
            {
                s.or(lo_r, hi_r)
            } else if lo_r == lo && hi_r == hi {
                b
            } else {
                s.mk(v, lo_r, hi_r)
            };
            memo.insert(b, r);
            r
        }
        go(self, b, gone, memo)
    }

    /// `b` with each atom that `known` decides replaced by its value, in a single
    /// antichain frontier walk over `known` + one memoized restriction pass over `b`
    /// (replacing O(V * |b|) repeated `implies` + `restrict` traversals).
    fn given(&mut self, b: Bool, known: Bool) -> Bool {
        if b == Bool::FALSE || b == Bool::TRUE || known == Bool::TRUE {
            return b;
        }
        if known == Bool::FALSE {
            // Vacuously implies every atom true (matches `implies(FALSE, x) == true`).
            let mut memo: Map<Bool, Bool> = Map::default();
            return self.restrict_all_true(b, &mut memo);
        }
        // Extract all atoms forced to a constant by `known` in one antichain sweep:
        // `frontier` holds the active non-FALSE ROBDD nodes ordered by variable id.
        let mut forced: Map<u32, bool> = Map::default();
        let mut frontier: Vec<(u32, Bool)> = vec![(self.nodes[known.0 as usize].0, known)];
        let mut next: Vec<(u32, Bool)> = Vec::new();
        while !frontier.is_empty() {
            let min_v = frontier.iter().map(|&(v, _)| v).min().unwrap();
            if min_v == TERMINAL {
                break;
            }
            let all_at_min = frontier.iter().all(|&(v, _)| v == min_v);
            let mut all_lo_false = all_at_min;
            let mut all_hi_false = all_at_min;
            next.clear();
            for &(v, node) in &frontier {
                if v == min_v {
                    let (_, lo, hi) = self.nodes[node.0 as usize];
                    if lo != Bool::FALSE {
                        all_lo_false = false;
                        next.push((self.nodes[lo.0 as usize].0, lo));
                    }
                    if hi != Bool::FALSE {
                        all_hi_false = false;
                        next.push((self.nodes[hi.0 as usize].0, hi));
                    }
                } else {
                    next.push((v, node));
                }
            }
            if all_lo_false {
                forced.insert(min_v, true);
            } else if all_hi_false {
                forced.insert(min_v, false);
            }
            next.sort_unstable();
            next.dedup();
            std::mem::swap(&mut frontier, &mut next);
            if frontier.iter().any(|&(_, n)| n == Bool::TRUE) {
                // Once Bool::TRUE is reachable, every larger variable can be skipped.
                break;
            }
        }
        if forced.is_empty() {
            return b;
        }
        let mut memo: Map<Bool, Bool> = Map::default();
        self.restrict_many(b, &forced, &mut memo)
    }

    fn restrict_all_true(&mut self, b: Bool, memo: &mut Map<Bool, Bool>) -> Bool {
        let (bv, _, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let r = self.restrict_all_true(hi, memo);
        memo.insert(b, r);
        r
    }

    /// `b` with the variables `gone` taken either way: what it says of the
    /// others alone (`59-vine-xmem 23c7a6df`, `W12D-8`).
    fn exists(&mut self, b: Bool, gone: &Set<u32>, memo: &mut Map<Bool, Bool>) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.exists(lo, gone, memo);
        let hi = self.exists(hi, gone, memo);
        let r = if gone.contains(&v) {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        if !self.overflow {
            memo.insert(b, r);
        }
        r
    }

    /// Number of distinct non-terminal nodes in the ROBDD rooted at `b`.
    fn dag_size(&self, b: Bool) -> usize {
        if b == Bool::FALSE || b == Bool::TRUE {
            return 0;
        }
        let mut seen: Set<Bool> = Set::default();
        let mut stack = vec![b];
        while let Some(n) = stack.pop() {
            let (v, lo, hi) = self.nodes[n.0 as usize];
            if v == TERMINAL || !seen.insert(n) {
                continue;
            }
            stack.extend([lo, hi]);
        }
        seen.len()
    }

    /// True if `b` is a single non-terminal ROBDD node (`x` or `!x`).
    #[inline]
    fn is_single_node(&self, b: Bool) -> bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        v != TERMINAL
            && (lo == Bool::FALSE || lo == Bool::TRUE)
            && (hi == Bool::FALSE || hi == Bool::TRUE)
    }

    /// Existentially quantifies every variable of `c` outside `keep`, returning
    /// `exists_{v not in keep} c`. Returns `None` if the budget or node headroom is hit.
    fn project_to(
        &mut self,
        c: Bool,
        keep: &Set<u32>,
        memo: &mut Map<Bool, Bool>,
        budget: &mut usize,
        headroom: usize,
    ) -> Option<Bool> {
        if c == Bool::FALSE || c == Bool::TRUE {
            return Some(c);
        }
        if let Some(&r) = memo.get(&c) {
            return Some(r);
        }
        if *budget == 0 || self.overflow || self.nodes.len() >= headroom {
            return None;
        }
        *budget -= 1;
        let (v, lo, hi) = self.nodes[c.0 as usize];
        let lo = self.project_to(lo, keep, memo, budget, headroom)?;
        let r = if !keep.contains(&v) {
            if lo == Bool::TRUE {
                Bool::TRUE
            } else {
                let hi = self.project_to(hi, keep, memo, budget, headroom)?;
                self.or(lo, hi)
            }
        } else {
            let hi = self.project_to(hi, keep, memo, budget, headroom)?;
            self.mk(v, lo, hi)
        };
        if self.overflow {
            return None;
        }
        memo.insert(c, r);
        Some(r)
    }

    /// Coudert-Madre generalized cofactor (`restrict`): returns a reduced ROBDD `g` with
    /// `support(g) <= support(f)` and `g & c == f & c`. Returns `None` if budget/headroom
    /// is exhausted.
    fn cofactor_restrict(
        &mut self,
        f: Bool,
        c: Bool,
        memo: &mut Map<(Bool, Bool), Bool>,
        budget: &mut usize,
        headroom: usize,
    ) -> Option<Bool> {
        if f == Bool::FALSE || f == Bool::TRUE || c == Bool::TRUE {
            return Some(f);
        }
        if c == Bool::FALSE {
            return Some(Bool::FALSE);
        }
        if self.implies(c, f) {
            return Some(Bool::TRUE);
        }
        if self.disjoint(c, f, false) {
            return Some(Bool::FALSE);
        }
        if let Some(&r) = memo.get(&(f, c)) {
            return Some(r);
        }
        if *budget == 0 || self.overflow || self.nodes.len() >= headroom {
            return None;
        }
        *budget -= 1;
        let (vf, f0, f1) = self.nodes[f.0 as usize];
        let (vc, c0, c1) = self.nodes[c.0 as usize];
        let r = match vc.cmp(&vf) {
            std::cmp::Ordering::Less => {
                // `vc` does not appear in `f`; existentially project it out of `c` so no
                // variable outside `support(f)` is ever introduced.
                let c_or = self.or(c0, c1);
                if self.overflow {
                    return None;
                }
                self.cofactor_restrict(f, c_or, memo, budget, headroom)?
            }
            std::cmp::Ordering::Greater => {
                let g0 = self.cofactor_restrict(f0, c, memo, budget, headroom)?;
                let g1 = self.cofactor_restrict(f1, c, memo, budget, headroom)?;
                self.mk(vf, g0, g1)
            }
            std::cmp::Ordering::Equal => {
                if c0 == Bool::FALSE {
                    self.cofactor_restrict(f1, c1, memo, budget, headroom)?
                } else if c1 == Bool::FALSE {
                    self.cofactor_restrict(f0, c0, memo, budget, headroom)?
                } else {
                    let g0 = self.cofactor_restrict(f0, c0, memo, budget, headroom)?;
                    let g1 = self.cofactor_restrict(f1, c1, memo, budget, headroom)?;
                    self.mk(vf, g0, g1)
                }
            }
        };
        if self.overflow {
            return None;
        }
        memo.insert((f, c), r);
        Some(r)
    }

    /// Simplifies `f` under care set `care` via generalized cofactor (`restrict`), returning
    /// `g` with `g & care == f & care`, `support(g) <= support(f)`, and
    /// `dag_size(g) <= dag_size(given(f, care)) <= dag_size(f)`.
    ///
    /// Eliminates redundant disjunctive reachability / enclosing `EXEC` conjuncts that
    /// single-variable restriction ([`Self::given`]) cannot see (for example, `x & c` where
    /// `c = (a & b) | (!a & d)` simplifies to `x` under care set `c`).
    pub(crate) fn simplify_under(&mut self, f: Bool, care: Bool) -> Bool {
        if care == Bool::FALSE {
            return Bool::FALSE;
        }
        if f == Bool::FALSE || f == Bool::TRUE || care == Bool::TRUE {
            return f;
        }
        if self.implies(care, f) {
            return Bool::TRUE;
        }
        if self.disjoint(care, f, false) {
            return Bool::FALSE;
        }
        // Single-variable forced-atom restriction first: O(|care| + |f|), never grows DAG.
        let base = self.given(f, care);
        if base == Bool::FALSE || base == Bool::TRUE || self.is_single_node(base) {
            return base;
        }
        let cofactor_headroom = self.node_limit * 3 / 4;
        const PROJECT_BUDGET: usize = 8192;
        const COFACTOR_BUDGET: usize = 8192;
        if self.overflow || self.nodes.len() >= cofactor_headroom {
            return base;
        }
        // By existential projection, for any `g` with `support(g) <= support(base)`:
        //   g & care == base & care  <==>  g & (exists_{v not in supp(base)} care) == base & ...
        let keep: Set<u32> = self.vars(base).into_iter().collect();
        let mut proj_budget = PROJECT_BUDGET;
        let Some(c_proj) = self.project_to(
            care,
            &keep,
            &mut Map::default(),
            &mut proj_budget,
            cofactor_headroom,
        ) else {
            return base;
        };
        if c_proj == Bool::TRUE {
            return base;
        }
        if c_proj == Bool::FALSE {
            return Bool::FALSE;
        }
        let mut cof_budget = COFACTOR_BUDGET;
        let Some(cand) = self.cofactor_restrict(
            base,
            c_proj,
            &mut Map::default(),
            &mut cof_budget,
            cofactor_headroom,
        ) else {
            return base;
        };
        if cand == base {
            return base;
        }
        // Strictly monotonic acceptance: reject cofactor DAG-splitting cases where |cand| > |base|.
        let cand_key = (self.dag_size(cand), self.vars(cand).len());
        let base_key = (self.dag_size(base), keep.len());
        if cand_key < base_key { cand } else { base }
    }

    fn restrict_many(&mut self, b: Bool, forced: &Map<u32, bool>, memo: &mut Map<Bool, Bool>) -> Bool {
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let r = if let Some(&val) = forced.get(&bv) {
            self.restrict_many(if val { hi } else { lo }, forced, memo)
        } else {
            let l = self.restrict_many(lo, forced, memo);
            let h = self.restrict_many(hi, forced, memo);
            self.mk(bv, l, h)
        };
        memo.insert(b, r);
        r
    }
}

/// The lane booleans of a [`Bools`] with the latest atom at the root: the form they are lowered to code from.
///
/// The structurisation creates a branch's condition after the conditions it is nested
/// in. With a later atom further from the root, a nested guard (its parent's and one atom
/// more) tests that atom at the bottom of every path: it shares no node with its parent's
/// guard, and code made node by node repeats the whole parent for each nested guard and
/// each test of one. In this order the nested guard is a node on the new atom whose other
/// branch is the parent's guard itself, and its code is the parent's and one instruction.
/// (The structurisation's own table has this order too, except for the rare programs it is
/// too large in: [`structure_wide`].) A reduced ordered decision diagram is the
/// function under any variable order, so a guard imported here holds in the same lanes
/// (in diagnostics builds, [`Self::import`] imports each result back and checks that it
/// is the node it came from).
pub(crate) struct Reordered {
    b: Bools,
    /// The nodes of the structurisation's table imported so far, and theirs here.
    from: Map<Bool, Bool>,
    /// Diagnostics builds: a table with the structurisation's nodes, and the nodes of
    /// this one imported back into it.
    back: Option<(Bools, Map<Bool, Bool>)>,
}

impl Reordered {
    /// An empty table over the atoms of `of`.
    pub(crate) fn new(of: &Bools) -> Self {
        Reordered {
            b: of.newest_first(),
            from: Map::default(),
            back: None,
        }
    }

    /// `x`, a node of `of` (the table this was made for), as a node here; `None` once
    /// this table is full.
    pub(crate) fn import(&mut self, of: &Bools, x: Bool) -> Option<Bool> {
        let r = self.b.import(of, x, &mut self.from);
        if self.b.overflowed() {
            return None;
        }
        if cfg!(feature = "diagnostics") {
            let (back, memo) = self.back.get_or_insert_with(|| (of.same_nodes(), Map::default()));
            let again = back.import(&self.b, r, memo);
            // (a copy too full to finish proves nothing either way)
            assert!(
                back.overflowed() || again == x,
                "a lane boolean reordered for lowering is another function"
            );
        }
        Some(r)
    }

    /// [`Bools::node`] of a node of this table.
    pub(crate) fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        self.b.node(b)
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions.
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: HashMap<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: HashMap<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data. No split low dword, as in
    /// `masks`.
    pub active: HashSet<Value>,
    /// Incoming lane boolean per predecessor edge (in block predecessor order)
    /// for each [`Atom::Phi`] id.
    pub phi_masks: HashMap<Value, Vec<Bool>>,
    /// The dwords of registers that hold a number on some ways to them and a lane mask on
    /// others, where a branch goes by what they hold ([`Atom::Same`]): joins, and what moves and
    /// mask operations make of them on the way to that branch (`S-22`, `02-larpcity 31c028ed8`).
    pub mixed: HashSet<Value>,
    /// Blocks whose closing branch the whole wave takes together ([`structure_wide`]): its
    /// `when` is still the lane's own bit; the wave goes by all of them.
    pub wide: HashSet<usize>,
    /// Per block closed by a branch on a lane mask: whether the console takes it when some
    /// lane's `when` holds (`true`) or when every lane's does (`false`).
    pub wave_any: Vec<Option<bool>>,
    /// SCC values a mask operation sets when some lane's bit of its result is set, with that
    /// lane bit: as data such an SCC is "some lane of the wave has it".
    pub scc_some: HashMap<Value, Bool>,
    /// Per block closed by an `s_cbranch_execz` a stripped form left out
    /// ([`crate::ir::left`]): the lane's own condition for it (its EXEC bit is clear there).
    /// The console's wave takes the branch when that holds in every lane.
    pub left: HashMap<usize, Bool>,
    /// Instructions (block, index) inside the region of such a branch whose EXEC is not
    /// known to hold only lanes that were in EXEC at the branch: a wave the console takes
    /// past the region must be kept from them by more than their guard.
    pub revived: HashSet<(usize, usize)>,
    /// Such branches (by block) whose region may hand on an EXEC with lanes that were not
    /// in EXEC at the branch: after the region a wave the console took past it would have
    /// lanes it does not have on the console.
    pub leaks: HashSet<usize>,
}

impl Structured {
    pub(crate) fn mask_bits(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self.paired_masks.get(&(low, high)),
            None => self.masks.get(&low),
        }
        .copied()
    }
}

/// The mask values an `s_wqm` reads (low and high dwords): a pixel program's live mask,
/// whose quads go on in whole-quad mode. SCC of the mask operation that writes such a value
/// (`s_andn2 live, live, exec`, the kill) is "some lane is live", and the branch on it that
/// leaves when none is ([`Atom::QuadLive`]) is not the lane's own bit's to take: past it
/// the console's EXEC is `wqm(live)`, which holds the killed lanes of every quad with a
/// live lane. The quad reads (`ds_swizzle` and DPP quad permutations, derivatives) after
/// it take those lanes' values.
pub fn live_quad_sources(program: &Program) -> HashSet<Value> {
    let mut sources = HashSet::new();
    for inst in program.blocks.iter().flat_map(|b| &b.insts) {
        if inst.name().starts_with("s_wqm_b") {
            sources.extend(inst.reads.iter().filter(|r| matches!(r.0, Reg::S(_))).map(|r| r.1));
        }
    }
    sources
}

thread_local! {
    /// Off inside [`without_live_quads`].
    static LIVE_QUADS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// `f` with a pixel program's killed lanes leaving at the kill on their own bit, as every
/// lane-mask branch is taken ([`Atom::QuadLive`] not made): for a program whose form with
/// them going on with their quad does not translate.
pub fn without_live_quads<T>(f: impl FnOnce() -> T) -> T {
    let was = LIVE_QUADS.replace(false);
    let r = f();
    LIVE_QUADS.set(was);
    r
}

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    structure_wide(program, &HashSet::new())
}

/// [`structure`], with the branches that close the blocks of `wide` kept as the console has
/// them: one decision for the whole wave (`s_cbranch_execz` and `vccz`: taken when no lane's
/// bit is set; `execnz` and `vccnz`: when some lane's is; SCC of a mask operation likewise,
/// [`Structured::wave_any`]), which every lane follows. A lane
/// then learns nothing about its own bit from the way it went, so past such a branch EXEC
/// stays a guard on every vector instruction, as it is on the console. For a console wave
/// run as two host waves, which exchange that decision and can then meet (a group barrier)
/// inside the branch.
pub fn structure_wide(program: &Program, wide: &HashSet<usize>) -> Result<Structured, ShaderError> {
    let _zone = larp_tracy::zone!("shader: structurise");
    // A later atom nearer the root makes far smaller tables, with fallback to
    // earliest-first for the rare programs where newest-first overflows.
    match structure_in(program, wide, NEWEST_FIRST) {
        Err(e) if e == TOO_LARGE => structure_in(program, wide, 0),
        r => r,
    }
}

/// Structures the original walks for the RT site proof, with capacity sized for the
/// combined lane-liveness checks across all the walks. Lowering retains the ordinary budget.
pub(crate) fn structure_rt_sites(program: &Program) -> Result<Structured, ShaderError> {
    let _zone = larp_tracy::zone!("shader: structurise RT sites");
    let blocks = program.blocks.len();
    let limit = blocks
        .saturating_mul(blocks)
        .saturating_mul(RT_NODES_PER_BLOCK_PAIR)
        .clamp(MAX_NODES, MAX_RT_NODES);
    let empty = HashSet::new();
    match structure_in_limit(program, &empty, NEWEST_FIRST, limit) {
        Err(e) if e == TOO_LARGE => structure_in_limit(program, &empty, 0, limit),
        r => r,
    }
}

/// [`structure_wide`] with its table in the order `flip` ([`Bools::flip`]).
fn structure_in(
    program: &Program,
    wide: &HashSet<usize>,
    flip: u32,
) -> Result<Structured, ShaderError> {
    structure_in_limit(program, wide, flip, MAX_NODES)
}

fn structure_in_limit(
    program: &Program,
    wide: &HashSet<usize>,
    flip: u32,
    node_limit: usize,
) -> Result<Structured, ShaderError> {
    let mut l = Lanes::new(program)?;
    l.b.node_limit = node_limit;
    l.b.flip = flip;
    l.wide = wide.clone();
    for &b in wide {
        if let Some(slot) = l.wide_bits.get_mut(b) {
            *slot = true;
        }
    }
    loop {
        let execs = l.masks_in_order();
        let cond = l.paths()?;
        let (wrong, new_derived) = l.check_joins(&cond);
        if l.b.overflow {
            return Err(TOO_LARGE);
        }
        if wrong.is_empty() && new_derived.is_empty() {
            size_hint(program, Some(l.b.nodes.len()));
            return l.finish(&execs, &cond);
        }
        l.unresolved.extend(wrong);
        l.derived_phis.extend(new_derived);
        l.reset();
    }
}

thread_local! {
    /// The last program structurised on this thread (its block and instruction counts) and
    /// the nodes its table came to ([`size_hint`], `50-larp-nerr 54ea8fa`, W9D-13).
    static LAST_SIZE: std::cell::Cell<((usize, usize), usize)> =
        const { std::cell::Cell::new(((0, 0), 0)) };
}

/// The nodes the last structurisation of a program with the same `(blocks, insts)` shape made
/// on this thread, for the next widening/retry pass to pre-size its BDD table at once.
fn size_hint(program: &Program, made: Option<usize>) -> usize {
    let shape = (
        program.blocks.len(),
        program.blocks.iter().map(|b| b.insts.len()).sum(),
    );
    match made {
        Some(n) => {
            LAST_SIZE.set((shape, n));
            n
        }
        None => match LAST_SIZE.get() {
            (s, n) if s == shape => n,
            _ => 0,
        },
    }
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
type Key = (Value, Value);

struct Lanes<'a> {
    p: &'a Program,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    phis: Map<Value, (usize, usize)>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: HashSet<Value>,
    /// Phi ids whose joins depend on EXEC or VALU results (including along
    /// back edges), carried across resets so their joins stay in `masks`.
    derived_phis: HashSet<Value>,
    b: Bools,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// Pairs read as masks that `mask` does not see: carry-ins, and pairs
    /// joins take over back edges.
    seen: Vec<Key>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// [`Atom::Phi`] joins created in the current pass, resolved in
    /// `check_joins` and exported in `finish`.
    phi_joins: Vec<PhiJoin>,
    phi_join_ids: HashSet<Value>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    active: HashSet<Value>,
    /// See [`Structured::wide`].
    wide: HashSet<usize>,
    /// Dense O(1) lookup mirror of [`Self::wide`] for [`Self::edge`].
    wide_bits: Vec<bool>,
    /// SCC values of [`Self::scc_lane`] that are set when EVERY lane's bit is (`s_cmp_eq` of
    /// two masks: "no lane differs"); the others are set when some lane's is.
    scc_every: HashSet<Value>,
    /// See [`Structured::wave_any`].
    wave_any: Vec<Option<bool>>,
    /// See [`Structured::left`].
    left: Vec<Option<Bool>>,
    /// [`live_quad_sources`]; empty inside [`without_live_quads`].
    quad_sources: HashSet<Value>,
    /// For branches: SCC of a kill ([`Atom::QuadLive`]), in place of [`Self::scc_lane`]'s.
    scc_quad: Map<Value, Bool>,
    /// Answers of [`Self::origin`]; they follow from the program alone, so no pass clears them.
    origins: Map<Key, Origin>,
    /// See [`Structured::mixed`].
    mixed: HashSet<Value>,
    /// Unmodified copies of entry `EXEC` for clean-room post-WQM helper-lane detection (`S-25`).
    entry_exec_vals: Set<Key>,
    /// Unmodified `s_wqm` widenings of `entry_exec_vals` (and copies thereof) (`S-25`).
    wqm_exec_vals: Set<Key>,
    /// True once `s_wqm` has widened `EXEC` itself in the current pass (`S-25`).
    saw_wqm: bool,
}

/// The scalar operations on two masks (`s_<op>_b32`, `s_<op>_b64`).
pub(crate) const MASK_OPERATIONS: [&str; 8] =
    ["and", "or", "xor", "andn2", "orn2", "nand", "nor", "xnor"];

/// An integer constant operand as a lane-wide word: 64 bits (an inline one sign-extended, a
/// literal zero-extended), in wave32 the low 32 of them.
pub(crate) fn constant(op: &Operand, wave64: bool) -> Option<u64> {
    let v = match *op {
        Operand::Const(c @ 128..=192) => u64::from(c) - 128,
        Operand::Const(c @ 193..=208) => (192 - i64::from(c)) as u64,
        Operand::Literal(x) => u64::from(x),
        _ => return None,
    };
    Some(if wave64 { v } else { v & 0xFFFF_FFFF })
}

/// What a register holds, over all the ways to it ([`Lanes::origin`]). No lane and every lane (0
/// and -1) are a mask as much as a number, so they count as neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Origin {
    /// A lane mask: EXEC, the lanes of a compare or a carry, or what mask operations make of them.
    mask: bool,
    /// A number: loaded, computed, read from one lane, or a constant.
    number: bool,
}

impl Origin {
    const MASK: Origin = Origin { mask: true, number: false };
    const NUMBER: Origin = Origin { mask: false, number: true };

    fn both(self) -> bool {
        self.mask && self.number
    }

    fn or(self, other: Origin) -> Origin {
        Origin { mask: self.mask | other.mask, number: self.number | other.number }
    }
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: bool,
    derived: bool,
    args: Vec<Key>,
}

/// A mask join represented as [`Atom::Phi`], whose incoming edge masks are
/// resolved once every block (including loop back edges) has been visited.
struct PhiJoin {
    block: usize,
    id: Value,
    derived: bool,
    args: Vec<Key>,
    forward: Vec<(Bool, Bool)>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

impl<'a> Lanes<'a> {
    fn new(p: &'a Program) -> Result<Self, ShaderError> {
        let blocks = &p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        check_reducible(p, &order, &index)?;
        let mut incoming = vec![Vec::new(); blocks.len()];
        let (mut defs, mut phis) = (Map::default(), Map::default());
        for (b, block) in blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((b, k == 0));
            }
            for (i, phi) in block.phis.iter().enumerate() {
                phis.insert(phi.value, (b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        Ok(Lanes {
            p,
            order,
            index,
            incoming,
            defs,
            phis,
            unresolved: HashSet::new(),
            derived_phis: HashSet::new(),
            b: Bools::with_capacity(size_hint(p, None)),
            masks: Map::default(),
            other: Map::default(),
            seen: Vec::new(),
            scc_lane: Map::default(),
            joins: Vec::new(),
            phi_joins: Vec::new(),
            phi_join_ids: HashSet::new(),
            first: vec![Bool::FALSE; blocks.len()],
            when: vec![None; blocks.len()],
            active: HashSet::new(),
            wide: HashSet::new(),
            wide_bits: vec![false; blocks.len()],
            scc_every: HashSet::new(),
            wave_any: vec![None; blocks.len()],
            left: vec![None; blocks.len()],
            quad_sources: if LIVE_QUADS.get() { live_quad_sources(p) } else { HashSet::new() },
            scc_quad: Map::default(),
            origins: Map::default(),
            mixed: HashSet::new(),
            entry_exec_vals: Set::default(),
            wqm_exec_vals: Set::default(),
            saw_wqm: false,
        })
    }

    fn reset(&mut self) {
        self.b.clear();
        self.masks.clear();
        self.other.clear();
        self.seen.clear();
        self.scc_lane.clear();
        self.scc_quad.clear();
        self.scc_every.clear();
        self.wave_any.fill(None);
        self.joins.clear();
        self.phi_joins.clear();
        self.phi_join_ids.clear();
        self.first.fill(Bool::FALSE);
        self.when.fill(None);
        self.left.fill(None);
        self.active.clear();
        self.mixed.clear();
        self.entry_exec_vals.clear();
        self.wqm_exec_vals.clear();
        self.saw_wqm = false;
    }

    /// Lane masks, branch conditions and forward-edge knowledge, block by
    /// block in reverse postorder; returns EXEC at each instruction reading it.
    fn masks_in_order(&mut self) -> Vec<Vec<Option<Bool>>> {
        let p = self.p;
        let input = |reg| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
        if let Some(lo) = input(Reg::S(EXEC)) {
            let hi = if p.wave64 {
                input(Reg::S(EXEC + 1)).unwrap_or(lo)
            } else {
                lo
            };
            self.masks.insert((lo, hi), Bool::TRUE);
            self.active.insert(lo);
            self.entry_exec_vals.insert((lo, hi));
        }
        let mut execs: Vec<Vec<Option<Bool>>> =
            p.blocks.iter().map(|b| vec![None; b.insts.len()]).collect();
        let mut exit_exec: Vec<Option<Bool>> = vec![None; p.blocks.len()];
        for n in 0..self.order.len() {
            let b = self.order[n];
            let mut c = if n == 0 { Bool::TRUE } else { Bool::FALSE };
            for k in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][k];
                if self.index[q] < n {
                    let e = self.edge(self.first[q], q, taken);
                    c = self.b.or(c, e);
                }
            }
            self.first[b] = c;
            // EXEC joined at the block's entry holds the lanes that arrive.
            let mut has_exec_phi = false;
            for phi in &p.blocks[b].phis {
                if phi.reg == Reg::S(EXEC) {
                    self.active.insert(phi.value);
                    has_exec_phi = true;
                } else if p.wave64 && phi.reg == Reg::S(EXEC + 1) {
                    has_exec_phi = true;
                }
            }
            // EXEC where known in this block: propagate across blocks without an EXEC phi
            // when every predecessor was already visited and exited with the same EXEC mask
            // (e.g. straight-line code split by an unconditional jump trampoline from `tiles.rs`).
            let mut now = if n == 0 {
                Some(Bool::TRUE)
            } else if !has_exec_phi
                && !p.blocks[b].preds.is_empty()
                && p.blocks[b].preds.iter().all(|&q| self.index[q] < n)
            {
                let first = exit_exec[p.blocks[b].preds[0]];
                first.filter(|&e| {
                    p.blocks[b].preds[1..]
                        .iter()
                        .all(|&q| exit_exec[q] == Some(e))
                })
            } else {
                None
            };
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.read(Reg::S(EXEC)).is_some() {
                    let e = self.exec(inst);
                    execs[b][i] = Some(e);
                    now = Some(e);
                }
                self.step(inst, now);
                if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                    now = self.masks.get(&k).or(self.other.get(&k)).copied();
                }
            }
            exit_exec[b] = now;
            if let Exit::Branch { taken, not_taken } = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
            {
                let own = self.branch(last);
                let ahead =
                    self.index[taken] > self.index[b] && self.index[not_taken] > self.index[b];
                let wave = now
                    .filter(|_| ahead)
                    .and_then(|e| self.alike_branch(last, e));
                self.when[b] = Some(wave.unwrap_or(own));
                self.wave_any[b] = self.wave_kind(last);
            }
            // A branch a stripped form left out: the block only goes on, and the lane's
            // condition for it is kept beside the path conditions (it narrows no edge).
            if let Exit::Jump(_) = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
                && last.name() == "s_cbranch_execz"
            {
                self.left[b] = Some(self.branch(last));
            }
        }
        execs
    }

    /// `c` narrowed by the branch at the end of `q` towards one successor.
    fn edge(&mut self, c: Bool, q: usize, taken: bool) -> Bool {
        if self.wide_bits.get(q).copied().unwrap_or(false) {
            // the wave's decision: it says nothing about this lane's own bit
            return c;
        }
        match self.when[q] {
            Some(w) if taken => self.b.and(c, w),
            Some(w) => {
                let nw = self.b.not(w);
                self.b.and(c, nw)
            }
            None => c,
        }
    }

    /// Joins whose constant fails on some edge, and joins that need another
    /// pass because a later edge turned out to derive from EXEC or VALU.
    fn check_joins(&mut self, cond: &[Bool]) -> (Vec<Value>, Vec<Value>) {
        let mut wrong = Vec::new();
        let mut new_derived = Vec::new();
        let mut seen_derived = HashSet::new();
        let mut j = 0;
        let mut p = 0;
        // Checking an argument can resolve another join; it is checked too.
        while j < self.joins.len() || p < self.phi_joins.len() {
            while j < self.joins.len() {
                let (block, id, value, was_derived) = (
                    self.joins[j].block,
                    self.joins[j].id,
                    self.joins[j].value,
                    self.joins[j].derived,
                );
                let mut failed = false;
                for (n, a) in self.joins[j].args.clone().into_iter().enumerate() {
                    let (q, taken) = self.incoming[block][n];
                    let e = self.edge(cond[q], q, taken);
                    let (mut m, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                    if !value {
                        m = self.b.not(m);
                    }
                    if !failed && !self.b.implies(e, m) {
                        wrong.push(id);
                        failed = true;
                    }
                }
                j += 1;
            }
            while p < self.phi_joins.len() {
                let (id, was_derived) = (self.phi_joins[p].id, self.phi_joins[p].derived);
                for a in self.phi_joins[p].args.clone() {
                    let (_, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                }
                p += 1;
            }
        }
        (wrong, new_derived)
    }

    fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        cond: &[Bool],
    ) -> Result<Structured, ShaderError> {
        let phi_joins = std::mem::take(&mut self.phi_joins);
        let mut phi_masks = HashMap::with_capacity(phi_joins.len());
        // (per joined mask: its block, and what each edge brings where the edge is taken;
        // only where a stripped form left a branch out)
        let sites = crate::ir::left(self.p);
        let mut joined: Vec<(Value, usize, Vec<Bool>)> = Vec::new();
        for pj in phi_joins {
            let mut brought = Vec::new();
            let incoming: Vec<Bool> = pj
                .args
                .into_iter()
                .enumerate()
                .map(|(n, a)| {
                    let (q, taken) = self.incoming[pj.block][n];
                    let e = self.edge(cond[q], q, taken);
                    let m = self.mask(a).0;
                    if !sites.is_empty() {
                        brought.push(self.b.and(m, e));
                    }
                    self.b.simplify_under(m, e)
                })
                .collect();
            if !sites.is_empty() {
                joined.push((pj.id, pj.block, brought));
            }
            phi_masks.insert(pj.id, incoming);
        }
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let mut gcache: Map<(Bool, Bool), Option<Bool>> = Map::default();
        let guards = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                let cn = cond[n];
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _)
                        | (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) => {
                            None
                        }
                        (&Some(e), _) => *gcache.entry((e, cn)).or_insert_with(|| {
                            if b.implies(cn, e) {
                                None
                            } else {
                                Some(b.simplify_under(e, cn))
                            }
                        }),
                    })
                    .collect()
            })
            .collect();
        let mut when_cache: Map<(Bool, Bool), Bool> = Map::default();
        let exits = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => {
                    let w = self.when[n].unwrap_or(Bool::FALSE);
                    let cn = cond[n];
                    let when = *when_cache
                        .entry((w, cn))
                        .or_insert_with(|| b.simplify_under(w, cn));
                    LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    }
                }
            })
            .collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        // Exports go by low dword. A low dword read with two high dwords
        // (one rewritten alone) names no one mask: it is left out, so
        // lowering refuses what reads it instead of taking the other
        // pair's lanes 32-63. Not where the low dword holds a number: see
        // the shortcut in `mask`.
        let (mut high, mut split) = (Map::default(), HashSet::new());
        let keys = self.masks.keys().chain(self.other.keys());
        for &(lo, hi) in keys.chain(&self.seen) {
            if *high.entry(lo).or_insert(hi) != hi {
                split.insert(lo);
            }
        }
        self.masks.retain(|k, _| !split.contains(&k.0));
        self.active.retain(|lo| !split.contains(lo));
        let mut left = HashMap::new();
        let mut revived = HashSet::new();
        let mut leaks = HashSet::new();
        for site in &sites {
            let Some(gone) = self.left[site.block] else { continue };
            let stayed = self.b.not(gone);
            // Masks joined inside the region (the lanes still in a loop, the lanes of
            // either arm of a branch) hold only lanes that stayed if every edge brings
            // only such lanes, taking the same of the other joins: the largest set of
            // joins for which that holds, found by dropping the ones that fail.
            let mut tame: Vec<usize> =
                (0..joined.len()).filter(|&j| site.region[joined[j].1]).collect();
            let mut known;
            loop {
                known = Bool::TRUE;
                for &j in &tame {
                    let born = self.index[joined[j].1];
                    let phi = self.b.atom(Atom::Phi(joined[j].0), born);
                    let not = self.b.not(phi);
                    let within = self.b.or(not, stayed);
                    known = self.b.and(known, within);
                }
                let before = tame.len();
                tame.retain(|&j| {
                    joined[j].2.iter().all(|&m| {
                        let m = self.b.and(m, known);
                        self.b.implies(m, stayed)
                    })
                });
                if tame.len() == before {
                    break;
                }
            }
            for x in (0..blocks.len()).filter(|&x| site.region[x]) {
                for (i, e) in execs[x].iter().enumerate() {
                    let &Some(e) = e else { continue };
                    let e = self.b.and(e, cond[x]);
                    let e = self.b.and(e, known);
                    if !self.b.implies(e, stayed) {
                        revived.insert((x, i));
                    }
                }
            }
            // EXEC as the region leaves it: joined after the region from one of its blocks, or
            // written in it and read after it. (A pair no instruction reads as a mask is no
            // one's EXEC.)
            let wave64 = self.p.wave64;
            let mut handed: Vec<(Key, Bool)> = Vec::new();
            for (t, block) in blocks.iter().enumerate().filter(|(t, _)| !site.region[*t]) {
                let arg = |reg: Reg, n: usize| block.phis.iter().find(|f| f.reg == reg).map(|f| f.args[n]);
                for n in 0..self.incoming[t].len() {
                    let (q, taken) = self.incoming[t][n];
                    if !site.region[q] {
                        continue;
                    }
                    let Some(lo) = arg(Reg::S(EXEC), n) else { continue };
                    let hi = if wave64 { arg(Reg::S(EXEC + 1), n).unwrap_or(lo) } else { lo };
                    let e = self.edge(cond[q], q, taken);
                    handed.push(((lo, hi), e));
                }
                for inst in &block.insts {
                    let Some(k) = self.key(|r| inst.read(r), EXEC) else { continue };
                    let made = self.defs.get(&k.0).or(self.phis.get(&k.0)).map(|d| d.0);
                    if made.is_some_and(|x| site.region[x]) {
                        handed.push((k, Bool::TRUE));
                    }
                }
            }
            for (k, e) in handed {
                let Some(&m) = self.masks.get(&k).or(self.other.get(&k)) else { continue };
                let m = self.b.and(m, e);
                let m = self.b.and(m, known);
                if !self.b.implies(m, stayed) {
                    leaks.insert(site.block);
                }
            }
            left.insert(site.block, self.b.simplify_under(gone, cond[site.block]));
        }
        if !sites.is_empty() && self.b.overflow {
            return Err(TOO_LARGE);
        }
        Ok(Structured {
            masks: self.masks.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 { self.masks } else { Map::default() },
            active: self.active,
            wide: self.wide,
            wave_any: self.wave_any,
            scc_some: self
                .scc_lane
                .iter()
                .filter(|(scc, _)| !self.scc_every.contains(scc))
                .map(|(&scc, &m)| (scc, m))
                .collect(),
            phi_masks,
            mixed: self.mixed,
            left,
            revived,
            leaks,
            bools: self.b,
            exits,
            guards,
            reach: cond.to_vec(),
        })
    }

    fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    fn born(&self, v: Value) -> usize {
        match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, _)), _) | (_, Some(&(b, _))) => self.index[b],
            _ => 0,
        }
    }

    fn exec(&mut self, inst: &Inst) -> Bool {
        match self.key(|r| inst.read(r), EXEC) {
            Some(k) => self.mask(k).0,
            None => Bool::TRUE,
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let (m, derived) = match self.join(k) {
            Some(join) => join,
            None => {
                let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
                let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
                let m = match (lo, hi) {
                    (Some(at), Some(hi)) if at == hi => def(lo)
                        .and_then(|i| self.sop(i))
                        .and_then(|r| r.dst)
                        .map(|d| d.1),
                    _ => None,
                };
                // What an EXEC write the pass does not follow leaves there.
                let exec_write = |d: Option<(usize, usize)>, v: Value| {
                    def(d).is_some_and(|i| {
                        i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
                    })
                };
                let derived = exec_write(lo, k.0) || exec_write(hi, k.1);
                // The atom holds both dwords as read here, so each lane
                // tests its own half however the two were written.
                let m = m.unwrap_or_else(|| {
                    let born = self.born(k.0).max(self.born(k.1));
                    self.b.atom(Atom::Opaque(k.0, k.1), born)
                });
                (m, derived)
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// The block that joins the pair `k`, and what each of its predecessors brings; none for a
    /// pair no block joins.
    fn ways(&self, k: Key) -> Option<(usize, Vec<Key>)> {
        let (lo, hi) = (self.phis.get(&k.0).copied(), self.phis.get(&k.1).copied());
        let block = match (lo, hi) {
            (Some((a, _)), Some((b, _))) if a != b => return None,
            (Some((b, _)), _) | (_, Some((b, _))) => b,
            _ => return None,
        };
        let target = &self.p.blocks[block];
        let arg = |phi: Option<(usize, usize)>, own: Value, n: usize| {
            phi.map_or(own, |(_, i)| target.phis[i].args[n])
        };
        let args = (0..target.preds.len()).map(|n| (arg(lo, k.0, n), arg(hi, k.1, n)));
        Some((block, args.collect()))
    }

    /// A mask joined by phis at a block entry, and whether a mask coming in
    /// on a forward edge derives from EXEC or a VALU result. Where every
    /// lane arriving so far has the incoming mask set (or clear), the join
    /// is that constant, for a lane can only read it after arriving.
    fn join(&mut self, k: Key) -> Option<(Bool, bool)> {
        let p = self.p;
        let (block, args) = self.ways(k)?;
        let id = if self.phis.contains_key(&k.0) { k.0 } else { k.1 };
        let mut derived = self.derived_phis.contains(&id);
        // (edge condition, mask) per forward edge; back edges come later.
        let mut forward = Vec::new();
        for (n, &a) in args.iter().enumerate() {
            let (q, taken) = self.incoming[block][n];
            if self.index[q] < self.index[block] {
                let (m, d) = self.mask(a);
                derived |= d;
                let e = self.edge(self.first[q], q, taken);
                forward.push((e, m));
            } else {
                self.seen.push(a);
            }
        }
        if forward.len() == args.len()
            && let Some(&(_, m)) = forward.first()
            && forward.iter().all(|f| f.1 == m)
        {
            return Some((m, derived));
        }
        if !self.unresolved.contains(&id) {
            for value in [true, false] {
                let b = &mut self.b;
                let holds = forward.iter().all(|&(e, m)| {
                    let m = if value { m } else { b.not(m) };
                    b.implies(e, m)
                });
                if holds {
                    self.joins.push(Join {
                        block,
                        id,
                        value,
                        derived,
                        args,
                    });
                    let m = if value { Bool::TRUE } else { Bool::FALSE };
                    return Some((m, derived));
                }
            }
        }
        let born = self.index[block];
        let same_back = |a: Key, o: Key| -> bool {
            if a == o {
                return true;
            }
            let Some(&site) = self.defs.get(&a.0) else {
                return false;
            };
            if self.defs.get(&o.0) != Some(&site) {
                return false;
            }
            if p.wave64
                && (self.defs.get(&a.1) != Some(&site) || self.defs.get(&o.1) != Some(&site))
            {
                return false;
            }
            let inst = &p.blocks[site.0].insts[site.1];
            if !inst.name().contains("_wrexec_") {
                return false;
            }
            let Fields::Sop {
                dst: Some(Operand::Scalar { code, .. }),
                ..
            } = &inst.fields
            else {
                return false;
            };
            let is_pair = |key: Key, reg: u8| {
                inst.write(Reg::S(reg)) == Some(key.0)
                    && (!p.wave64 || inst.write(Reg::S(reg + 1)) == Some(key.1))
            };
            (is_pair(a, *code) && is_pair(o, EXEC)) || (is_pair(a, EXEC) && is_pair(o, *code))
        };
        let mut back_indices = Vec::new();
        for n in 0..args.len() {
            let (q, _) = self.incoming[block][n];
            if self.index[q] >= self.index[block] {
                back_indices.push(n);
            }
        }
        if let Some(pj) = self.phi_joins.iter_mut().find(|pj| {
            pj.block == block
                && pj.forward == forward
                && pj.args.len() == args.len()
                && back_indices
                    .iter()
                    .all(|&n| same_back(args[n], pj.args[n]))
        }) {
            pj.derived |= derived;
            let atom = self.b.atom(Atom::Phi(pj.id), born);
            return Some((atom, pj.derived));
        }
        if self.phi_join_ids.insert(id) {
            self.phi_joins.push(PhiJoin {
                block,
                id,
                derived,
                args,
                forward,
            });
        }
        Some((self.b.atom(Atom::Phi(id), born), derived))
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<(Bool, bool)> {
        if let Operand::Scalar { code, .. } = *op
            && code != NULL
        {
            let k = self.key(|r| inst.read(r), code)?;
            return Some(self.mask(k));
        }
        let m = match constant(op, self.p.wave64)? {
            0 => Bool::FALSE,
            v if v == self.every_lane() => Bool::TRUE,
            v => self.b.atom(Atom::Constant(v), 0),
        };
        Some((m, false))
    }

    /// The mask of every lane.
    fn every_lane(&self) -> u64 {
        u64::MAX >> (32 * u8::from(!self.p.wave64))
    }

    /// What `k` holds, followed back through joins, moves and the operations masks and numbers
    /// both go through. What an operation makes of a register that is a mask on every way to it
    /// is a mask too: the lanes the other operand picks.
    fn origin(&mut self, k: Key) -> Origin {
        if let Some(&known) = self.origins.get(&k) {
            return known;
        }
        let mut found = self.follow(k, false, &mut Vec::new());
        if found.both() {
            found = self.follow(k, true, &mut Vec::new());
        }
        self.origins.insert(k, found);
        found
    }

    /// The walk of [`Self::origin`]; the registers it comes through go to `through`. `ends`:
    /// whether it ends at an operation with a mask, else both operands count.
    fn follow(&self, k: Key, ends: bool, through: &mut Vec<Key>) -> Origin {
        let mut found = Origin::default();
        let mut seen: Set<Key> = Set::default();
        let mut open = vec![k];
        while let Some(k) = open.pop() {
            if !seen.insert(k) {
                continue;
            }
            if let Some(&known) = self.origins.get(&k)
                && !known.both()
            {
                found = found.or(known);
                continue;
            }
            through.push(k);
            let from = open.len();
            let (direct, operation) = self.sources(k, &mut open);
            let mask = |&s: &Key| self.follow(s, false, &mut Vec::new()) == Origin::MASK;
            if ends && operation && open[from..].iter().any(mask) {
                open.truncate(from);
                found.mask = true;
            } else {
                found = found.or(direct);
            }
        }
        found
    }

    /// One step of [`Self::follow`]: the registers `k` is made of go to `open`; what else it is
    /// made of comes back, with whether an operation on two masks made it.
    fn sources(&self, k: Key, open: &mut Vec<Key>) -> (Origin, bool) {
        let p = self.p;
        let neither = Origin::default();
        if let Some((block, args)) = self.ways(k) {
            if p.blocks[block].phis.iter().any(|f| f.reg == Reg::S(EXEC) && f.value == k.0) {
                return (Origin::MASK, false);
            }
            open.extend(args);
            return (neither, false);
        }
        let inst = match (self.defs.get(&k.0), self.defs.get(&k.1)) {
            (Some(&lo), Some(&hi)) if lo == hi => &p.blocks[lo.0].insts[lo.1],
            (None, None) if p.inputs.contains(&(Reg::S(EXEC), k.0)) => return (Origin::MASK, false),
            // (halves written apart are read as they are: [`Atom::Opaque`])
            _ => return (Origin::NUMBER, false),
        };
        if inst.write(Reg::S(EXEC)) == Some(k.0) {
            return (Origin::MASK, false);
        }
        let src = match &inst.fields {
            Fields::Valu(_) => {
                let one_lane = matches!(inst.name(), "v_readfirstlane_b32" | "v_readlane_b32");
                return (if one_lane { Origin::NUMBER } else { Origin::MASK }, false);
            }
            Fields::Sop { src, .. } => src,
            _ => return (Origin::NUMBER, false),
        };
        let width = if p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_").and_then(|n| n.strip_suffix(width)).unwrap_or_default();
        if op == "wqm" || op.ends_with("_saveexec") || op.ends_with("_wrexec") {
            return (Origin::MASK, false);
        }
        let operation = MASK_OPERATIONS.contains(&op);
        if !operation && !matches!(op, "mov" | "not" | "cselect") {
            return (Origin::NUMBER, false);
        }
        let mut found = neither;
        for op in src {
            let register = match *op {
                Operand::Scalar { code, .. } if code != NULL => self.key(|r| inst.read(r), code),
                _ => None,
            };
            match (register, constant(op, p.wave64)) {
                (Some(k), _) => open.push(k),
                (_, Some(v)) if v == 0 || v == self.every_lane() => {}
                _ => found.number = true,
            }
        }
        (found, operation)
    }

    /// [`Atom::Same`] of the register `k` and `word`, where `k` holds a number on some ways to it
    /// and a lane mask on others; none where it holds the one or the other however the wave
    /// came, and none where `word` holds a mask: two masks are compared lane by lane.
    fn same(&mut self, k: Key, word: Word) -> Option<Bool> {
        if !self.origin(k).both() {
            return None;
        }
        let mut born = self.born(k.0).max(self.born(k.1));
        if let Word::Register(lo, hi) = word {
            if self.origin((lo, hi)).mask {
                return None;
            }
            born = born.max(self.born(lo)).max(self.born(hi));
        }
        if !self.mixed.contains(&k.0) || !self.mixed.contains(&k.1) {
            let mut through = Vec::new();
            self.follow(k, true, &mut through);
            for k in through {
                if self.origin(k).both() {
                    self.mixed.extend([k.0, k.1]);
                }
            }
        }
        Some(self.b.atom(Atom::Same(k.0, k.1, word), born))
    }

    /// [`Self::same`] of the two operands of a comparison, whichever of them is the register.
    fn same_operands(&mut self, inst: &Inst, a: &Operand, c: &Operand) -> Option<Bool> {
        for (x, y) in [(a, c), (c, a)] {
            let register = |op: &Operand| match *op {
                Operand::Scalar { code, .. } if code != NULL => self.key(|r| inst.read(r), code),
                _ => None,
            };
            let Some(k) = register(x) else { continue };
            let word = match register(y) {
                Some((lo, hi)) => Word::Register(lo, hi),
                None => Word::Constant(constant(y, self.p.wave64)?),
            };
            if let Some(same) = self.same(k, word) {
                return Some(same);
            }
        }
        None
    }

    /// "Some lane is set" of what the register `k` holds, as the lane's own answer `m`: a number
    /// that came there is asked whether it is zero ([`Atom::Same`]).
    fn not_zero(&mut self, k: Key, m: Bool) -> Bool {
        match self.same(k, Word::Constant(0)) {
            Some(zero) => {
                let some = self.b.not(zero);
                self.b.or(m, some)
            }
            None => m,
        }
    }

    /// Lane-mask meaning of a lane-width scalar operation.
    fn sop(&mut self, inst: &Inst) -> Option<SopMasks> {
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            return None;
        };
        let width = if self.p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_")?.strip_suffix(width)?;
        let dst = match dst {
            Some(Operand::Scalar { code, .. }) if *code != NULL => {
                self.key(|r| inst.write(r), *code)
            }
            _ => None,
        };
        let exec_out = self.key(|r| inst.write(r), EXEC);
        let (save, f) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
            (Some(f), _) => (Some(true), f),
            (_, Some(f)) => (Some(false), f),
            _ => (None, op),
        };
        let src_key = |n: usize| match src.get(n) {
            Some(&Operand::Scalar { code, .. }) if code != NULL => self.key(|r| inst.read(r), code),
            _ => None,
        };
        let src0_key = src_key(0);
        let src1_key = src_key(1);
        let mut derived = exec_out.is_some() || save.is_some();
        let mut arg = |n: usize, l: &mut Self| {
            let (m, d) = l.operand(inst, src.get(n)?)?;
            derived |= d;
            Some(m)
        };
        if let Some(saveexec) = save {
            let s = arg(0, self)?;
            let exec = self.exec(inst);
            let new = self.combine(f, s, exec)?;
            let saved = if saveexec { exec } else { new };
            return Some(SopMasks {
                dst: dst.map(|d| (d, saved)),
                exec: exec_out.map(|e| (e, new)),
                derived,
                scc: Some(new),
            });
        }
        let (result, scc) = match op {
            "mov" => {
                if let Some(sk) = src0_key {
                    let from_entry = self.entry_exec_vals.contains(&sk);
                    let from_wqm = self.wqm_exec_vals.contains(&sk);
                    for out in dst.into_iter().chain(exec_out) {
                        if from_entry {
                            self.entry_exec_vals.insert(out);
                        }
                        if from_wqm {
                            self.wqm_exec_vals.insert(out);
                        }
                    }
                }
                (arg(0, self)?, None)
            }
            "not" => {
                let a = arg(0, self)?;
                let r = self.b.not(a);
                (r, Some(r))
            }
            "wqm" => {
                if let Some(sk) = src0_key
                    && (self.entry_exec_vals.contains(&sk) || self.wqm_exec_vals.contains(&sk))
                {
                    for out in dst.into_iter().chain(exec_out) {
                        self.wqm_exec_vals.insert(out);
                    }
                    if exec_out.is_some() {
                        self.saw_wqm = true;
                    }
                }
                let a = arg(0, self)?;
                let lo = dst.or(exec_out)?.0;
                let born = self.born(lo);
                let q = self.b.atom(Atom::Quad(lo), born);
                let r = self.b.or(a, q);
                (r, Some(r))
            }
            "andn2"
                if let (Some(a_k), Some(c_k)) = (src0_key, src1_key)
                    && self.wqm_exec_vals.contains(&a_k)
                    && self.entry_exec_vals.contains(&c_k) =>
            {
                let lo = dst.or(exec_out)?.0;
                let born = self.born(lo);
                let h = self.b.atom(Atom::Helper, born);
                derived = true;
                (h, Some(h))
            }
            "cselect" => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let scc = inst.read(Reg::Scc)?;
                if self.clear_after_loop(scc) {
                    (c, None)
                } else {
                    let born = self.born(scc);
                    let u = self.b.atom(Atom::Uniform(scc), born);
                    (self.b.ite(u, a, c), None)
                }
            }
            _ => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let r = self.combine(op, a, c)?;
                (r, Some(r))
            }
        };
        Some(SopMasks {
            dst: dst.map(|d| (d, result)),
            exec: exec_out.map(|e| (e, result)),
            derived,
            scc,
        })
    }

    /// Whether SCC value `scc` is clear wherever it is read: the instruction before an
    /// `s_cbranch_execnz` that closes a loop wrote it as "the EXEC it leaves is not
    /// empty" (`s_andn2_wrexec`, say), and the wave leaves `do { .. } while (EXEC)`
    /// with EXEC empty. A read inside the loop or behind another way out of it sees a
    /// join of this value, not the value itself.
    fn clear_after_loop(&self, scc: Value) -> bool {
        let Some(&(b, i)) = self.defs.get(&scc) else {
            return false;
        };
        let block = &self.p.blocks[b];
        let (Some(writer), Some(last)) = (block.insts.get(i), block.insts.last()) else {
            return false;
        };
        let exec = writer.write(Reg::S(EXEC));
        let back = match block.exit {
            Exit::Branch { taken, .. } => self.index[taken] <= self.index[b],
            _ => false,
        };
        back && i + 2 == block.insts.len()
            && exec.is_some()
            && last.name() == "s_cbranch_execnz"
            && last.read(Reg::S(EXEC)) == exec
            && (!self.p.wave64 || last.read(Reg::S(EXEC + 1)) == writer.write(Reg::S(EXEC + 1)))
    }

    fn combine(&mut self, f: &str, a: Bool, c: Bool) -> Option<Bool> {
        let b = &mut self.b;
        Some(match f {
            "and" => b.and(a, c),
            "or" => b.or(a, c),
            "xor" => b.xor(a, c),
            "andn2" => {
                let nc = b.not(c);
                b.and(a, nc)
            }
            "orn2" => {
                let nc = b.not(c);
                b.or(a, nc)
            }
            "andn1" => {
                let na = b.not(a);
                b.and(na, c)
            }
            "orn1" => {
                let na = b.not(a);
                b.or(na, c)
            }
            "nand" => {
                let r = b.and(a, c);
                b.not(r)
            }
            "nor" => {
                let r = b.or(a, c);
                b.not(r)
            }
            "xnor" => {
                let r = b.xor(a, c);
                b.not(r)
            }
            _ => return None,
        })
    }

    /// Records the masks `inst` defines; `exec` is EXEC there, if known.
    fn step(&mut self, inst: &Inst, exec: Option<Bool>) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } => {
                let mut takes_mask = false;
                for s in src {
                    if let Operand::Scalar { code, .. } = *s
                        && code != NULL
                        && let Some(k) = self.key(|r| inst.read(r), code)
                    {
                        let phi = self.phis.contains_key(&k.0) || self.phis.contains_key(&k.1);
                        takes_mask |= self.masks.contains_key(&k) || phi && self.mask(k).1;
                    }
                }
                let touches_exec =
                    inst.write(Reg::S(EXEC)).is_some() || inst.read(Reg::S(EXEC)).is_some();
                if (takes_mask || touches_exec)
                    && let Some(r) = self.sop(inst).filter(|r| r.derived)
                {
                    for (k, m) in r.dst.into_iter().chain(r.exec) {
                        self.masks.insert(k, m);
                        // EXEC itself holds the lanes that run here.
                        if r.exec.is_some_and(|e| e.0 == k)
                            || exec.is_some_and(|e| self.b.implies(m, e))
                        {
                            self.active.insert(k.0);
                        }
                    }
                    if let (Some(scc), Some(m)) = (inst.write(Reg::Scc), r.scc) {
                        let some = match (r.dst, r.exec) {
                            (Some((k, _)), None) if !self.quad_sources.contains(&k.0) => self.not_zero(k, m),
                            _ => m,
                        };
                        self.scc_lane.insert(scc, some);
                        // A kill: SCC is "the result is not zero", and `s_wqm` widens the
                        // result into EXEC past the branch on it.
                        if let (Some((k, d)), None) = (r.dst, r.exec)
                            && d == m
                            && self.quad_sources.contains(&k.0)
                        {
                            let born = self.born(k.0);
                            let q = self.b.atom(Atom::QuadLive(k.0), born);
                            self.scc_quad.insert(scc, q);
                        }
                    }
                }
                // `s_cmp_eq/lg` of a mask: "no lane differs" per lane. A register that holds a
                // number where the wave came another way is compared there as the number it is
                // ([`Atom::Same`]): a lane's bit of a flag 0x80 is set in lane 7 alone.
                let width = if self.p.wave64 { "64" } else { "32" };
                if takes_mask
                    && let (Some(rest), Some(scc)) =
                        (name.strip_prefix("s_cmp_"), inst.write(Reg::Scc))
                    && rest
                        .strip_suffix(width)
                        .is_some_and(|r| r == "eq_u" || r == "lg_u")
                    && let [a, c] = &src[..]
                    && let (Some((a, _)), Some((c, _))) =
                        (self.operand(inst, a), self.operand(inst, c))
                {
                    let mut ne = self.b.xor(a, c);
                    if let Some(same) = self.same_operands(inst, &src[0], &src[1]) {
                        let other = self.b.not(same);
                        ne = self.b.or(ne, other);
                    }
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                    if rest.starts_with("eq") {
                        self.scc_every.insert(scc);
                    }
                }
                // `s_bcnt1` of a mask every running lane sees alike (EXEC under a scalar
                // condition, or EXEC itself): its SCC, "some lane is set", is each lane's own
                // bit. A branch on it then reads no ballot.
                if takes_mask
                    && name.starts_with("s_bcnt1_i32_b")
                    && let Some(scc) = inst.write(Reg::Scc)
                    && let [a] = &src[..]
                    && let Some((m, true)) = self.operand(inst, a)
                {
                    let e = exec.unwrap_or(Bool::TRUE);
                    let own = self.b.simplify_under(m, e);
                    if self.b.implies(m, e)
                        && self.b.support(own).iter().all(|a| matches!(a, Atom::Uniform(_)))
                    {
                        self.scc_lane.insert(scc, own);
                    }
                }
            }
            Fields::Valu(v) => {
                let exec = self.exec(inst);
                let lane = |l: &mut Self, k: Key| {
                    let born = l.born(k.0);
                    let a = l.b.atom(Atom::Lane(k.0), born);
                    let m = l.b.and(exec, a);
                    l.masks.insert(k, m);
                    l.active.insert(k.0);
                };
                // A select reads a mask nothing else may: a join of compare
                // results is resolved here, as for EXEC. A carry-in is only
                // recorded for `finish`: resolving its join would turn a
                // refusal into a per-lane phi, wrong after a divergent branch.
                if (name == "v_cndmask_b32" || name.contains("_co_ci_"))
                    && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
                    && code != NULL
                    && let Some(k) = self.key(|r| inst.read(r), code)
                {
                    if name == "v_cndmask_b32" {
                        self.mask(k);
                    } else {
                        self.seen.push(k);
                    }
                }
                if matches!(name, "v_div_fmas_f32" | "v_div_fmas_f64")
                    && let Some(k) = self.key(|r| inst.read(r), VCC)
                {
                    self.mask(k);
                }
                if name.starts_with("v_cmpx") {
                    if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                        lane(self, k);
                    }
                } else {
                    let compare = v.dst.filter(|_| name.starts_with("v_cmp"));
                    for op in compare.iter().chain(&v.carry) {
                        if let Operand::Scalar { code, .. } = *op
                            && let Some(k) = self.key(|r| inst.write(r), code)
                        {
                            lane(self, k);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// The per-lane condition under which a block's closing branch is taken.
    /// How the console decides the branch `inst` on a lane mask, in terms of the lanes' own
    /// `when` ([`Self::branch`]): taken when some lane's holds (`true`) or when every lane's
    /// does (`false`). `execnz`/`vccnz` ask for some set bit, `execz`/`vccz` for none; SCC
    /// of a mask operation is "some lane's bit is set", SCC of `s_cmp_eq` of two masks is
    /// "every lane's is" ([`Self::scc_every`]), and `scc0` branches on the opposite. None
    /// for a branch on a scalar condition.
    fn wave_kind(&self, inst: &Inst) -> Option<bool> {
        match inst.name() {
            "s_cbranch_execnz" | "s_cbranch_vccnz" => Some(true),
            "s_cbranch_execz" | "s_cbranch_vccz" => Some(false),
            n @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                let scc = inst.read(Reg::Scc)?;
                self.scc_lane.get(&scc)?;
                // set: SCC is 1 when some lane's bit is set (every lane's, for a compare)
                let every = self.scc_every.contains(&scc);
                Some((n == "s_cbranch_scc1") != every)
            }
            _ => None,
        }
    }

    fn branch(&mut self, inst: &Inst) -> Bool {
        let exec = self.exec(inst);
        match inst.name() {
            "s_cbranch_execz" => self.b.not(exec),
            "s_cbranch_execnz" => exec,
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let any = match self.key(|r| inst.read(r), VCC) {
                    Some(k) => {
                        let vcc = self.mask(k).0;
                        let any = self.b.and(vcc, exec);
                        self.not_zero(k, any)
                    }
                    None => Bool::FALSE,
                };
                if n.ends_with("nz") {
                    any
                } else {
                    self.b.not(any)
                }
            }
            n => {
                let Some(scc) = inst.read(Reg::Scc) else {
                    return Bool::FALSE;
                };
                let set = match self.scc_quad.get(&scc).or(self.scc_lane.get(&scc)) {
                    Some(&m) => m,
                    None => {
                        let born = self.born(scc);
                        self.b.atom(Atom::Uniform(scc), born)
                    }
                };
                if n == "s_cbranch_scc1" {
                    set
                } else {
                    self.b.not(set)
                }
            }
        }
    }

    /// The branch closing a block on a lane mask that is EXEC (`exec`, where the branch
    /// stands) under one condition every lane holds alike: a compare of scalars, or SCC
    /// (`59-vine-xmem 23c7a6df`, `W12D-8`). Forward branches only: on a loop's back edge
    /// lanes outside EXEC still leave the loop, and a mask that is EXEC alone stays per-lane.
    fn alike_branch(&mut self, inst: &Inst, exec: Bool) -> Option<Bool> {
        let (m, set) = match inst.name() {
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let k = self.key(|r| inst.read(r), VCC)?;
                (self.mask(k).0, n.ends_with("nz"))
            }
            n @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                let scc = inst.read(Reg::Scc)?;
                if self.scc_every.contains(&scc) {
                    return None;
                }
                (*self.scc_lane.get(&scc)?, n == "s_cbranch_scc1")
            }
            _ => return None,
        };
        let gone: Set<u32> = self
            .b
            .vars(m)
            .into_iter()
            .filter(|&v| !self.alike(self.b.atoms[(v ^ self.b.flip) as usize]))
            .collect();
        if gone.is_empty() {
            return None;
        }
        let alike = self.b.exists(m, &gone, &mut Map::default());
        if self.b.overflow
            || alike == Bool::TRUE
            || alike == Bool::FALSE
            || self.b.and(exec, alike) != m
        {
            return None;
        }
        Some(if set { alike } else { self.b.not(alike) })
    }

    /// Whether every lane holds `a` alike, running or not: SCC, or the result of a
    /// compare of scalars and constants.
    fn alike(&self, a: Atom) -> bool {
        match a {
            Atom::Uniform(_) => true,
            Atom::Lane(v) => self
                .defs
                .get(&v)
                .copied()
                .is_some_and(|(b, i)| scalar_compare(&self.p.blocks[b].insts[i])),
            _ => false,
        }
    }

    /// What a lane knows on entering each block, to a fixpoint. A loop
    /// header forgets what the back edge says about atoms the loop redefines.
    fn paths(&mut self) -> Result<Vec<Bool>, ShaderError> {
        let n = self.p.blocks.len();
        let mut cond = vec![Bool::FALSE; n];
        let mut changed_at = vec![0u32; n];
        let mut done_at = vec![0u32; n];
        let mut stamp = 1u32;
        if let Some(&entry) = self.order.first() {
            cond[entry] = Bool::TRUE;
            changed_at[entry] = stamp;
        }
        let mut forget_cache: Map<(Bool, usize), Bool> = Map::default();
        let mut forget_memo: Map<Bool, Bool> = Map::default();
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for i in 1..self.order.len() {
                let s = self.order[i];
                let d = done_at[s];
                if d != 0 && self.incoming[s].iter().all(|&(q, _)| changed_at[q] < d) {
                    continue;
                }
                let mut c = Bool::FALSE;
                for k in 0..self.incoming[s].len() {
                    let (q, taken) = self.incoming[s][k];
                    let mut e = self.edge(cond[q], q, taken);
                    if i <= self.index[q] {
                        e = *forget_cache.entry((e, i)).or_insert_with(|| {
                            forget_memo.clear();
                            self.b.forget(e, i, &mut forget_memo)
                        });
                    }
                    c = self.b.or(c, e);
                }
                stamp = stamp.wrapping_add(1);
                done_at[s] = stamp;
                if c != cond[s] {
                    cond[s] = c;
                    changed = true;
                    stamp = stamp.wrapping_add(1);
                    changed_at[s] = stamp;
                }
            }
            if self.b.overflow {
                return Err(TOO_LARGE);
            }
            if !changed {
                return Ok(cond);
            }
        }
        Err(ShaderError::Isa {
            offset: 0,
            reason: "lane conditions do not settle",
        })
    }
}

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

/// A compare of scalars and constants: every lane compares the same values. Not of a
/// lane mask read as a number (EXEC, VCC), nor of what a lane reads by its own place
/// (VGPRs, `lds_direct`, attributes).
fn scalar_compare(inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    let mask = |c: u8| matches!(c, VCC | EXEC) || c == VCC + 1 || c == EXEC + 1;
    inst.name().starts_with("v_cmp_")
        && v.dpp.is_none()
        && v.sdwa.is_none()
        && v.src.iter().all(|op| match *op {
            Operand::Scalar { code, dwords } => (0..dwords).all(|i| !mask(code.wrapping_add(i))),
            Operand::Const(c) => !(251..=254).contains(&c),
            Operand::Literal(_) => true,
            Operand::Vector { .. } | Operand::Attr { .. } => false,
        })
}

/// `ir::build` splits irreducible loops; checked again because everything
/// here assumes a reducible graph.
fn check_reducible(p: &Program, order: &[usize], index: &[usize]) -> Result<(), ShaderError> {
    match crate::ir::irreducible_edge(&p.blocks, order, index) {
        Some((from, _)) => Err(ShaderError::Unsupported {
            offset: p.blocks[from].offset,
            what: "irreducible control flow",
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod given_tests {
    use super::*;

    fn given_reference(bools: &mut Bools, mut b: Bool, known: Bool) -> Bool {
        let mut memo: Map<Bool, Bool> = Map::default();
        for v in bools.vars(b) {
            let x = bools.mk(v, Bool::FALSE, Bool::TRUE);
            let nx = bools.not(x);
            if bools.implies(known, x) {
                memo.clear();
                b = bools.restrict(b, v, true, &mut memo);
            } else if bools.implies(known, nx) {
                memo.clear();
                b = bools.restrict(b, v, false, &mut memo);
            }
        }
        b
    }

    #[test]
    fn single_pass_given_matches_reference_exhaustively() {
        let mut bools = Bools::new();
        let vars: Vec<Bool> = (0..6u32)
            .map(|i| bools.atom(Atom::Lane(Value(i)), i as usize))
            .collect();
        // Build a rich pool of non-trivial BDDs (including non-spine cut-vertex cases).
        let mut pool = vec![Bool::FALSE, Bool::TRUE];
        for &v in &vars {
            pool.push(v);
            pool.push(bools.not(v));
        }
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..80 {
            let a = pool[(next_u64() as usize) % pool.len()];
            let b = pool[(next_u64() as usize) % pool.len()];
            let combined = match next_u64() % 4 {
                0 => bools.and(a, b),
                1 => bools.or(a, b),
                2 => bools.not(a),
                _ => {
                    let c = pool[(next_u64() as usize) % pool.len()];
                    bools.ite(a, b, c)
                }
            };
            pool.push(combined);
        }
        // Specific non-spine diamond: (a & b & c) | (!a & d & c) forces c=true while skipping b/d.
        let t1 = bools.and(vars[0], vars[1]);
        let t1 = bools.and(t1, vars[4]);
        let na = bools.not(vars[0]);
        let t2 = bools.and(na, vars[2]);
        let t2 = bools.and(t2, vars[4]);
        let diamond = bools.or(t1, t2);
        pool.push(diamond);

        for _ in 0..1000 {
            let b = pool[(next_u64() as usize) % pool.len()];
            let known = pool[(next_u64() as usize) % pool.len()];
            let got = bools.given(b, known);
            let want = given_reference(&mut bools, b, known);
            assert_eq!(got, want, "given mismatch for b={b:?} known={known:?}");
        }
        // Explicitly test the diamond with every target in pool.
        for &b in &pool {
            assert_eq!(bools.given(b, diamond), given_reference(&mut bools, b, diamond));
        }
    }

    #[test]
    fn implication_read_off_the_nodes_is_the_made_nodes() {
        let mut state = 0x6A09_E667_F3BC_C908_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut b = Bools::new();
        let mut pool: Vec<Bool> = vec![Bool::FALSE, Bool::TRUE];
        for a in 0..9 {
            pool.push(b.atom(Atom::Lane(Value(a)), a as usize));
        }
        for _ in 0..600 {
            let f = pool[next() as usize % pool.len()];
            let g = pool[next() as usize % pool.len()];
            let r = match next() % 3 {
                0 => b.and(f, g),
                1 => b.or(f, g),
                _ => b.xor(f, g),
            };
            pool.push(r);
        }
        let nots: Vec<Bool> = pool.iter().map(|&y| b.not(y)).collect();
        let mut made = b.same_nodes();
        let nodes = b.nodes.len();
        let mut checked = 0;
        for i in 0..pool.len() {
            for j in (0..pool.len()).step_by(7) {
                let k = (i + j) % pool.len();
                let (x, y, ny) = (pool[i], pool[k], nots[k]);
                let want_implies = made.and(x, ny) == Bool::FALSE;
                let want_apart = made.and(x, y) == Bool::FALSE;
                assert_eq!(b.implies(x, y), want_implies, "{x:?} => {y:?}");
                assert_eq!(b.disjoint(x, y, false), want_apart, "{x:?} and {y:?}");
                assert_eq!(b.disjoint(x, y, true), want_implies);
                assert!(b.implies(x, x) && b.disjoint(x, nots[i], false));
                assert_eq!(b.implies(x, Bool::FALSE), x == Bool::FALSE);
                assert!(b.implies(x, Bool::TRUE) && b.implies(Bool::FALSE, y));
                assert_eq!(b.implies(Bool::TRUE, y), y == Bool::TRUE);
                assert_eq!(b.nodes.len(), nodes, "a node made");
                checked += 1;
            }
        }
        assert!(checked > 5_000, "{checked}");
    }

    #[test]
    fn fx_words_hashes_a_boxed_condition_set_as_its_slice() {
        use std::hash::BuildHasher;
        let words = BuildHasherDefault::<FxWords>::default();
        let work: Vec<u32> = (0..9).map(|n| 0x9E37_79B9u32.wrapping_mul(n + 1)).collect();
        let mut seen = Meets::default();
        for len in 0..=6 {
            let cut = &work[3..3 + len];
            let boxed: Box<[u32]> = cut.into();
            assert_eq!(words.hash_one(&boxed), words.hash_one(cut), "length {len}");
            assert!(!seen.none.contains(cut), "length {len}");
            seen.none.insert(boxed);
            assert!(seen.none.contains(cut), "length {len}");
        }
        assert_eq!(seen.none.len(), 7);
        for len in 0..=6 {
            let padded: Vec<u32> = work[3..3 + len].iter().copied().chain([0]).collect();
            assert!(!seen.none.contains(&padded[..]), "length {len} and a zero");
        }
    }

    #[test]
    fn exec_propagates_across_unconditional_trampoline_blocks() {
        // Mirrors a `tiles.rs` trampoline splitting a block between `v_cmp_eq_u32` (writes VCC)
        // and `s_and_b32 s10, vcc, s14` (runs before the split block's next EXEC-reading inst):
        //   0x00: v_cmp_eq_u32 vcc_lo, s0, v0        (0x7D84_0000)
        //   0x04: s_and_b32 s14, s1, exec_lo         (0x870E_7E01)
        //   0x08: s_branch +2 (-> 0x14 trampoline)   (0xBF82_0002)
        //   0x0c: s_and_b32 s10, vcc_lo, s14         (0x870A_0E6A)
        //   0x10: s_endpgm                           (0xBF81_0000)
        //   0x14: s_nop 0                            (0xBF80_0000)
        //   0x18: s_branch -4 (-> 0x0c return)       (0xBF82_FFFC)
        let words: &[u32] = &[
            0x7D84_0000,
            0x870E_7E01,
            0xBF82_0002,
            0x870A_0E6A,
            0xBF81_0000,
            0xBF80_0000,
            0xBF82_FFFC,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let p = crate::ir::build(&code, false, 4).expect("build ir");
        let st = structure(&p).expect("structure");
        let and_val = p
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find(|i| i.machine.offset == 0x0c)
            .and_then(|i| i.write(Reg::S(10)))
            .expect("s_and_b32 at 0x0c writes s10");
        assert!(
            st.active.contains(&and_val),
            "s10 from s_and_b32 after trampoline jump must stay in st.active"
        );
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn build_words(words: &[u32], wave64: bool) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, wave64, 16).expect("ir::build")
    }

    /// Evaluates `x` in `b` where atom `Atom::Lane(Value(a))` takes bit `a` of `lanes`.
    fn holds(b: &Bools, mut x: Bool, lanes: u32) -> bool {
        while let Some((atom, lo, hi)) = b.node(x) {
            let Atom::Lane(Value(a)) = atom else {
                panic!("{atom:?}");
            };
            x = if lanes >> a & 1 != 0 { hi } else { lo };
        }
        x == Bool::TRUE
    }

    /// Whether the lowering's reordered tables make the exact same tree for `x` and `y`.
    fn alike_reordered(a: &Reordered, x: Bool, b: &Reordered, y: Bool) -> bool {
        match (a.node(x), b.node(y)) {
            (None, None) => x == y,
            (Some((p, l, h)), Some((q, m, i))) => {
                p == q && alike_reordered(a, l, b, m) && alike_reordered(a, h, b, i)
            }
            _ => false,
        }
    }

    #[test]
    fn either_order_gives_the_same_functions() {
        const ATOMS: u32 = 7;
        let [mut old, mut new] = Bools::in_both_orders();
        let mut pool = vec![(Bool::FALSE, Bool::FALSE), (Bool::TRUE, Bool::TRUE)];
        for a in 0..ATOMS {
            let atom = Atom::Lane(Value(a));
            pool.push((old.atom(atom, a as usize), new.atom(atom, a as usize)));
        }
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for step in 0..600 {
            let f = pool[next() as usize % pool.len()];
            let g = pool[next() as usize % pool.len()];
            let h = pool[next() as usize % pool.len()];
            let a = next() as u32 % ATOMS;
            let on = |b: &mut Bools, f: Bool, g: Bool, h: Bool| match step % 6 {
                0 => b.and(f, g),
                1 => b.xor(f, g),
                2 => b.ite(f, g, h),
                3 => b.given(f, g),
                4 => b.forget(f, a as usize, &mut Map::default()),
                _ => b.with(f, Atom::Lane(Value(a)), step % 12 == 5),
            };
            let (x, y) = (on(&mut old, f.0, g.0, h.0), on(&mut new, f.1, g.1, h.1));
            for lanes in 0..1u32 << ATOMS {
                assert_eq!(holds(&old, x, lanes), holds(&new, y, lanes), "step {step}");
            }
            assert_eq!(old.support(x), new.support(y));
            assert_eq!(old.implies(f.0, g.0), new.implies(f.1, g.1));
            pool.push((x, y));
        }
        let (mut a, mut b) = (Reordered::new(&old), Reordered::new(&new));
        for &(x, y) in &pool {
            let (x, y) = (a.import(&old, x).unwrap(), b.import(&new, y).unwrap());
            assert!(alike_reordered(&a, x, &b, y));
        }
    }

    #[test]
    fn a_later_test_shares_the_condition_it_is_under() {
        let grown = Bools::in_both_orders().map(|mut b| {
            let mut reach = Bool::FALSE;
            for n in 0..64 {
                let [x, y] =
                    [2 * n, 2 * n + 1].map(|v| b.atom(Atom::Lane(Value(v)), v as usize));
                let odd = b.xor(x, y);
                reach = b.xor(reach, odd);
            }
            let test = b.atom(Atom::Lane(Value(128)), 128);
            let before = b.nodes.len();
            b.and(reach, test);
            b.nodes.len() - before
        });
        assert!(grown[0] > 200 && grown[1] <= 2, "{grown:?}");
    }

    #[test]
    fn a_branch_on_a_compare_of_scalars_goes_with_the_wave() {
        let p = build_words(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0xD4C2_006A, // v_cmp_eq_u32 vcc, s0, 0
                0x0001_0000,
                0xBF87_0001, // s_cbranch_vccnz -> 20
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,    // 20
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch {
            when,
            taken: 2,
            not_taken: 1,
        } = s.exits[0]
        else {
            panic!("{:?}", s.exits);
        };
        let cmp = p.blocks[0].insts[1].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::FALSE, Bool::TRUE))
        );
        assert!(s.guards[1][0].is_some(), "lanes outside EXEC get there too");
    }

    #[test]
    fn a_branch_on_a_compare_of_lanes_stays_the_lanes() {
        let p = build_words(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
                0xBF87_0001, // s_cbranch_vccnz -> 16
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,    // 16
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        assert_eq!(s.bools.support(when).len(), 2, "the lane's bit under EXEC");
    }

    #[test]
    fn a_loop_closing_on_a_compare_of_scalars_lets_lanes_outside_exec_out() {
        let p = build_words(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x8000_8100, // 4: s_add_u32 s0, s0, 1
                0xD4C1_006A, // v_cmp_lt_u32 vcc, s0, s1
                0x0000_0200,
                0xBF87_FFFC, // s_cbranch_vccnz -> 4
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch {
            when,
            taken: 1,
            not_taken: 2,
        } = s.exits[1]
        else {
            panic!("{:?}", s.exits);
        };
        assert_eq!(s.bools.support(when).len(), 2, "the lane's bit under EXEC");
    }

    #[test]
    fn a_branch_on_exec_alone_stays_the_lanes() {
        let p = build_words(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x8780_7E7E, // s_and_b64 s[0:1], exec, exec
                0xBF84_0001, // s_cbranch_scc0 -> 16
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,    // 16
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch {
            when,
            taken: 2,
            not_taken: 1,
        } = s.exits[0]
        else {
            panic!("{:?}", s.exits);
        };
        assert_eq!(s.bools.support(when).len(), 1, "the lane's EXEC bit");
    }

    #[test]
    fn simplify_under_proves_exact_equivalence_exhaustively_in_both_orders() {
        const ATOMS: u32 = 6;
        for mut b in Bools::in_both_orders() {
            let vars: Vec<Bool> = (0..ATOMS)
                .map(|a| b.atom(Atom::Lane(Value(a)), a as usize))
                .collect();
            let mut pool = vec![Bool::FALSE, Bool::TRUE];
            for &v in &vars {
                pool.push(v);
                pool.push(b.not(v));
            }
            let mut state = 0xD1B5_4A32_D192_ED03_u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            for _ in 0..120 {
                let x = pool[next() as usize % pool.len()];
                let y = pool[next() as usize % pool.len()];
                let r = match next() % 5 {
                    0 => b.and(x, y),
                    1 => b.or(x, y),
                    2 => b.xor(x, y),
                    3 => b.not(x),
                    _ => {
                        let z = pool[next() as usize % pool.len()];
                        b.ite(x, y, z)
                    }
                };
                pool.push(r);
            }
            // Add disjunctive reachability patterns:
            //   c1 = (a & b) | (!a & d)
            //   c2 = (a & b) | (!a & !b)  (equivalence a <-> b)
            //   c3 = a | b
            let na = b.not(vars[0]);
            let nb = b.not(vars[1]);
            let ab = b.and(vars[0], vars[1]);
            let nad = b.and(na, vars[2]);
            let c1 = b.or(ab, nad);
            let nanb = b.and(na, nb);
            let c2 = b.or(ab, nanb);
            let c3 = b.or(vars[0], vars[1]);
            let x_c1 = b.and(vars[3], c1);
            let x_c3 = b.and(vars[3], c3);
            pool.extend([c1, c2, c3, x_c1, x_c3]);

            // Direct structural win checks: `given` leaves all three untouched, while
            // `simplify_under` collapses them to single-atom tests!
            assert_eq!(b.given(x_c1, c1), x_c1);
            assert_eq!(b.simplify_under(x_c1, c1), vars[3]);
            assert_eq!(b.given(x_c3, c3), x_c3);
            assert_eq!(b.simplify_under(x_c3, c3), vars[3]);
            assert_eq!(b.given(ab, c2), ab);
            let ab_under_c2 = b.simplify_under(ab, c2);
            assert_eq!(b.dag_size(ab_under_c2), 1);
            assert_eq!(b.support(ab_under_c2).len(), 1);
            for env in 0..1u32 << ATOMS {
                if holds(&b, c2, env) {
                    assert_eq!(holds(&b, ab_under_c2, env), holds(&b, ab, env));
                }
            }

            // Randomized multi-variable exhaustive truth-table verification (2,000 pairs x 64 envs = 128,000 checks per order).
            let mut strict_wins = 0usize;
            for _ in 0..2000 {
                let f = pool[next() as usize % pool.len()];
                let care = pool[next() as usize % pool.len()];
                let base = b.given(f, care);
                let g = b.simplify_under(f, care);
                let f_supp = b.support(f);
                let g_supp = b.support(g);
                assert!(
                    g_supp.iter().all(|a| f_supp.contains(a)),
                    "simplify_under introduced an atom outside support(f): {g_supp:?} not in {f_supp:?}"
                );
                if care != Bool::FALSE {
                    assert!(
                        (b.dag_size(g), g_supp.len()) <= (b.dag_size(base), b.support(base).len()),
                        "simplify_under inflated BDD beyond given()"
                    );
                    if (b.dag_size(g), g_supp.len()) < (b.dag_size(base), b.support(base).len()) {
                        strict_wins += 1;
                    }
                }
                for env in 0..1u32 << ATOMS {
                    if holds(&b, care, env) {
                        assert_eq!(
                            holds(&b, g, env),
                            holds(&b, f, env),
                            "equivalence violated at env={env:#b} for f={f:?} care={care:?} g={g:?}"
                        );
                    }
                }
            }
            assert!(
                strict_wins > 50,
                "expected simplify_under to strictly shrink many disjunctive BDDs, got {strict_wins}"
            );
        }
    }

    #[test]
    fn simplify_under_eliminates_disjunctive_reachability_in_structured_cfg() {
        // Two-arm join whose reachability is `reach = (a & b) | (!a & c)` (neither `a`, `b`,
        // nor `c` individually forced at the join). A lane mask saved across the join holds
        // `reach & x`; at the join `simplify_under` must collapse the guard to `x` alone
        // (1 atom), whereas `given` leaves all 4 atoms.
        let mut b = Bools::in_both_orders()[1].clone();
        let [a, p, q, x] = [0, 1, 2, 3].map(|n| b.atom(Atom::Lane(Value(n)), n as usize));
        let na = b.not(a);
        let arm1 = b.and(a, p);
        let arm2 = b.and(na, q);
        let reach = b.or(arm1, arm2);
        let guard = b.and(reach, x);
        // `given` cannot eliminate any variable because none is individually forced by `reach`.
        let g_given = b.given(guard, reach);
        assert_eq!(b.support(g_given).len(), 4);
        // `simplify_under` collapses the 4-atom disjunctive guard down to the 1-atom test `x`.
        let simplified = b.simplify_under(guard, reach);
        assert_eq!(simplified, x);
        assert_eq!(b.support(simplified), vec![Atom::Lane(Value(3))]);
        assert_eq!(b.dag_size(simplified), 1);
    }

    #[test]
    fn simplify_under_handles_10_variable_randomized_bdds_with_exact_truth_table() {
        const ATOMS: u32 = 10;
        for mut b in Bools::in_both_orders() {
            let vars: Vec<Bool> = (0..ATOMS)
                .map(|a| b.atom(Atom::Lane(Value(a)), a as usize))
                .collect();
            let mut pool = vec![Bool::FALSE, Bool::TRUE];
            for &v in &vars {
                pool.push(v);
                pool.push(b.not(v));
            }
            let mut state = 0x517C_C1B7_2722_0A95_u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            for _ in 0..80 {
                let x = pool[next() as usize % pool.len()];
                let y = pool[next() as usize % pool.len()];
                let r = match next() % 4 {
                    0 => b.and(x, y),
                    1 => b.or(x, y),
                    2 => b.xor(x, y),
                    _ => {
                        let z = pool[next() as usize % pool.len()];
                        b.ite(x, y, z)
                    }
                };
                pool.push(r);
            }
            for _ in 0..250 {
                let f = pool[next() as usize % pool.len()];
                let care = pool[next() as usize % pool.len()];
                let base = b.given(f, care);
                let g = b.simplify_under(f, care);
                let f_supp = b.support(f);
                let g_supp = b.support(g);
                assert!(g_supp.iter().all(|a| f_supp.contains(a)));
                if care != Bool::FALSE {
                    assert!(
                        (b.dag_size(g), g_supp.len()) <= (b.dag_size(base), b.support(base).len())
                    );
                }
                for env in 0..1u32 << ATOMS {
                    if holds(&b, care, env) {
                        assert_eq!(holds(&b, g, env), holds(&b, f, env));
                    }
                }
            }
        }
    }

    #[test]
    fn restrict_vars_true_cached_and_forget_where_cached_match_reference() {
        for flip in [0u32, NEWEST_FIRST] {
            let mut b = Bools::new();
            b.flip = flip;
            let a = b.mk(0 ^ flip, Bool::FALSE, Bool::TRUE);
            let c = b.mk(1 ^ flip, Bool::FALSE, Bool::TRUE);
            let d = b.mk(2 ^ flip, Bool::FALSE, Bool::TRUE);
            b.born = vec![0, 1, 2];
            assert_eq!(b.var_index(a), Some(0));
            assert_eq!(b.var_index(c), Some(1));
            assert_eq!(b.var_index(d), Some(2));
            let nc = b.not(c);
            let ac = b.and(a, c);
            let ncd = b.and(nc, d);
            let expr = b.or(ac, ncd);
            let folded = [a, d].iter().fold(expr, |x, &v| b.compose(x, v, Bool::TRUE));
            let mut vars = vec![false; 3];
            vars[b.var_index(a).unwrap()] = true;
            vars[b.var_index(d).unwrap()] = true;
            let mut memo = crate::det::HashMap::default();
            assert_eq!(b.restrict_vars_true_cached(expr, &vars, &mut memo), folded);
            assert_eq!(b.restrict_vars_true_cached(expr, &vars, &mut memo), folded);
            let c_or_d = b.or(c, d);
            assert_eq!(b.compose(expr, a, Bool::TRUE), c_or_d);
            assert_eq!(b.compose(expr, a, Bool::FALSE), ncd);
            let mut gone = vec![false; 3];
            gone[0] = true;
            let mut fmemo = crate::det::HashMap::default();
            let fg = b.forget_where_cached(expr, &gone, &mut fmemo);
            assert_eq!(fg, c_or_d);
        }
    }

    #[test]
    fn compose_memo_and_assume_true_match_unmemoized_both_orders() {
        for flip in [0, NEWEST_FIRST] {
            let mut b = Bools::new();
            b.flip = flip;
            let a = b.mk(0 ^ flip, Bool::FALSE, Bool::TRUE);
            let c = b.mk(1 ^ flip, Bool::FALSE, Bool::TRUE);
            let d = b.mk(2 ^ flip, Bool::FALSE, Bool::TRUE);
            let e = b.mk(3 ^ flip, Bool::FALSE, Bool::TRUE);
            b.born = vec![0, 1, 2, 3];
            let ac = b.and(a, c);
            let de = b.and(d, e);
            let expr = b.or(ac, de);
            let g = b.or(c, e);

            let first = b.compose(expr, a, g);
            let nodes_after_first = b.node_count();
            let second = b.compose(expr, a, g);
            assert_eq!(second, first);
            assert_eq!(b.node_count(), nodes_after_first, "memo hit creates no nodes");
            assert!(b.composed.contains_key(&(expr, a, g)));

            let expected = [a, d]
                .iter()
                .fold(expr, |acc, &v| b.compose(acc, v, Bool::TRUE));
            let mut memo = Forgotten::default();
            assert_eq!(b.assume_true(expr, &[a, d], &mut memo), expected);
            assert_eq!(b.assume_true(expr, &[a, d], &mut memo), expected);
        }
    }

    #[test]
    fn mixed_number_and_mask_join_emits_atom_same() {
        // s_cmp_eq_u32 s0, 0; s_cbranch_scc1 +3 -> b1: s_mov_b32 s2, 0x80; s_branch +2
        // -> b2: v_cmp_eq_u32 vcc, 0, v0; s_mov_b32 s2, vcc_lo
        // -> b3: s_cmp_eq_u32 s2, 0x80; s_cbranch_scc0 +1 -> b4: s_endpgm | b5: s_endpgm
        let words: [u32; 13] = [
            0xBF06_8000, // 0:  s_cmp_eq_u32 s0, 0
            0xBF85_0003, // 4:  s_cbranch_scc1 -> 20
            0x7D84_0080, // 8:  v_cmp_eq_u32 vcc, 0, v0
            0xBE82_036A, // 12: s_mov_b32 s2, vcc_lo
            0xBF82_0002, // 16: s_branch -> 28
            0xBE82_03FF, // 20: s_mov_b32 s2, 0x80
            0x0000_0080, // 24: literal 0x80
            0xBF06_FF02, // 28: s_cmp_eq_u32 s2, 0x80
            0x0000_0080, // 32: literal 0x80
            0xBF84_0001, // 36: s_cbranch_scc0 -> 44
            0xBF81_0000, // 40: s_endpgm
            0xBF81_0000, // 44: s_endpgm
            0xBF81_0000, // 48: padding s_endpgm
        ];
        let code: Vec<u8> = words[..12].iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, false, 8).expect("ir::build");
        let st = structure(&p).expect("structure");
        assert!(
            !st.mixed.is_empty(),
            "joined number+mask register must be recorded in Structured::mixed"
        );
        let has_same = st.exits.iter().any(|e| match *e {
            LaneExit::Branch { when, .. } => st
                .bools
                .support(when)
                .iter()
                .any(|a| matches!(a, Atom::Same(_, _, Word::Constant(0x80)))),
            _ => false,
        });
        assert!(has_same, "comparison against 0x80 must include Atom::Same");
    }

    #[test]
    fn post_wqm_andn2_entry_exec_emits_atom_helper_only_after_wqm() {
        // s_mov_b64 s[2:3], exec; s_wqm_b64 exec, exec; s_andn2_b64 s[4:5], exec, s[2:3]; s_endpgm
        let words: [u32; 4] = [
            0xBE82_047E, // s_mov_b64 s[2:3], exec
            0xBEFE_0A7E, // s_wqm_b64 exec, exec
            0x8A84_027E, // s_andn2_b64 s[4:5], exec, s[2:3]
            0xBF81_0000, // s_endpgm
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, true, 8).expect("ir::build");
        let st = structure(&p).expect("structure");
        let s4 = p.blocks[0].insts[2]
            .write(Reg::S(4))
            .expect("s_andn2_b64 dst s4");
        let mask = st.masks.get(&s4).copied().expect("tracked helper mask");
        assert_ne!(mask, Bool::FALSE, "post-WQM helper mask must not fold to FALSE");
        assert!(
            st.bools.support(mask).contains(&Atom::Helper),
            "post-WQM exec & ~entry_exec must produce Atom::Helper"
        );

        // Negative control: s_andn2_b64 without prior s_wqm must NOT emit Atom::Helper.
        let neg_words: [u32; 3] = [
            0xBE82_047E, // s_mov_b64 s[2:3], exec
            0x8A84_027E, // s_andn2_b64 s[4:5], exec, s[2:3]
            0xBF81_0000, // s_endpgm
        ];
        let neg_code: Vec<u8> = neg_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let np = crate::ir::build(&neg_code, true, 8).expect("neg ir::build");
        let nst = structure(&np).expect("neg structure");
        let ns4 = np.blocks[0].insts[1]
            .write(Reg::S(4))
            .expect("neg s_andn2_b64 dst s4");
        let nmask = nst.masks.get(&ns4).copied().expect("neg tracked mask");
        assert_eq!(nmask, Bool::FALSE, "without WQM, exec & ~entry_exec must remain FALSE");
        assert!(!nst.bools.support(nmask).contains(&Atom::Helper));
    }
}
