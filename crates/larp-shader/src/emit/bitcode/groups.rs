//! One raw load of two to four dwords in place of as many one-dword raw loads of adjacent dwords
//! (`LARP_LOAD_GROUPS`, default ON; ported from `26-mandy` `d62e7b76a..151243160` by `underlight3d`,
//! GPL-3.0-or-later), where it reads the same bits:
//!
//! - The loads read one dword each (component mask 1, a 32-bit overload, alignment 4, no element
//!   offset), lie in one block with no store, atomic, barrier or other call with an effect between
//!   them, go through the same handle value, and nothing reads their results but their first
//!   component.
//! - Their byte offsets are sums of the same terms and of constants `c, c + 4, ...`, modulo 2^32
//!   ([`Module::linear`]). At most four make a group; a longer run groups from its first dword.
//! - The code bounds the first dword's offset so that no dword's wraps (`Module::u32_bound` of it
//!   plus the group's bytes at most 2^32): each dword's offset is then the first one's plus its own
//!   bytes, exactly. The maximum of a shifted view (`lower.rs` `shifted`: `UMax(off + shift,
//!   off)`, `off + shift` or `off` where that wraps) is read through for dwords of the same shift:
//!   the bound is the sum's, so no dword's sum wraps either, and each maximum is its sum. A dword
//!   at a shifted view's byte 0 is read at the shift itself (`shifted` of the offset 0, or the
//!   clean-up's `UMax(x, 0) = x`), which is `0 + shift`: it joins that shift's dwords.
//! - The code puts the first dword's offset on four bytes (its low two bits known zero).
//!
//! The group's load is put where its first load was. Past a view's end, each dword of a wider raw
//! load reads zero as the one-dword load did.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::opt::Effect;
use super::{Bin, Const, Inst, Module, Op, V, for_each_operand};

/// A term of an offset's sum ([`Module::linear`]).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Part {
    Val(V),
    /// The sum of these parts with its low `.1` bits cleared.
    Masked(Vec<Part>, u8),
}

/// What the loads of a group share.
#[derive(PartialEq, Eq, Hash)]
struct Key {
    handle: V,
    func: u32,
    /// The shift of a shifted view's maximum, read through ([`Module::through_shift`]), or of a
    /// dword at its byte 0.
    shift: Option<V>,
    parts: Vec<Part>,
}

/// A one-dword load that may join a group.
#[derive(Clone, Copy)]
struct Word {
    /// Its place in its block's body, and its instruction.
    at: usize,
    inst: u32,
    /// The constant of its offset's sum.
    c: u32,
    /// Its offset, through a shifted view's maximum.
    offset: V,
}

/// A group to make: its block, the place of its first load there, its loads by dword, and the
/// offset its load reads at.
struct Group {
    block: usize,
    at: usize,
    words: Vec<u32>,
    offset: V,
}

impl Module {
    /// Merges groups of adjacent one-dword raw loads (see the module); the loads it removed.
    pub(crate) fn group_raw_loads(&mut self) -> u32 {
        let loads = self.one_dword_loads();
        if loads.is_empty() {
            return 0;
        }
        let effects = self.effects();
        let mut groups = Vec::new();
        for b in 0..self.blocks.len() {
            self.groups_in(b, &loads, &effects, &mut groups);
        }
        self.make_groups(groups, &loads)
    }

    /// The one-dword raw loads whose results nothing reads but their first component: by load,
    /// the instructions that read it.
    fn one_dword_loads(&self) -> HashMap<u32, Vec<u32>> {
        let mut loads: HashMap<u32, Vec<u32>> = self
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| self.one_dword_load(i))
            .map(|&i| (i, Vec::new()))
            .collect();
        if loads.is_empty() {
            return loads;
        }
        let mut read_otherwise = Vec::new();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[i as usize].op;
                let first = matches!(op, Op::Extract(_, 0));
                for_each_operand(op, |v| {
                    if let V::Inst(l) = v
                        && let Some(readers) = loads.get_mut(&l)
                    {
                        if first {
                            readers.push(i);
                        } else {
                            read_otherwise.push(l);
                        }
                    }
                });
            }
        }
        for l in read_otherwise {
            loads.remove(&l);
        }
        loads
    }

    /// Whether `i` is a raw load of one 32-bit dword at alignment 4, at a byte offset alone (its
    /// element offset undef, as a raw buffer's is; a structured buffer's names an element too).
    fn one_dword_load(&self, i: u32) -> bool {
        let Op::Call(f, a) = &self.insts[i as usize].op else { return false };
        let name = self.funcs[*f as usize].name.as_str();
        matches!(name, "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32")
            && a.len() == 6
            && matches!(a[3], V::Const(k) if self.consts[k as usize].1 == Const::Undef)
            && self.int_value(a[4]) == Some(1)
            && self.int_value(a[5]) == Some(4)
    }

    /// The groups of block `b`, into `out`.
    fn groups_in(&self, b: usize, loads: &HashMap<u32, Vec<u32>>, effects: &[Effect], out: &mut Vec<Group>) {
        let body = &self.blocks[b].body;
        let place: HashMap<u32, usize> = body.iter().enumerate().map(|(at, &i)| (i, at)).collect();
        // Each load's offset through a shifted view's maximum, and the shifts read through: a load
        // at the shift itself is at byte 0 of that view, `0 + shift`, and joins its dwords. (Exact
        // for any value `v` read so: as a group's first dword, the group's bound is `v`'s, and the
        // others' `UMax(4k + v, 4k)` are `4k + v`, below 2^32.)
        let through: HashMap<u32, (V, Option<V>)> = body
            .iter()
            .filter(|i| loads.contains_key(i))
            .filter_map(|&i| match &self.insts[i as usize].op {
                Op::Call(_, a) => Some((i, self.through_shift(a[2]))),
                _ => None,
            })
            .collect();
        let shifts: HashSet<V> = through.values().filter_map(|&(_, shift)| shift).collect();
        let mut window: HashMap<Key, Vec<Word>> = HashMap::new();
        for (at, &i) in body.iter().enumerate() {
            let op = &self.insts[i as usize].op;
            let writes = match op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                _ => false,
            };
            if writes {
                self.close_window(b, &place, &mut window, out);
                continue;
            }
            let Op::Call(func, a) = op else { continue };
            if !loads.contains_key(&i) {
                continue;
            }
            let (offset, shift) = match through[&i] {
                (v, None) if shifts.contains(&v) => (v, Some(v)),
                t => t,
            };
            let mut parts = Vec::new();
            let c = self.linear(offset, 12, &mut parts);
            parts.sort();
            // (The overload is in the key: an f32 and an i32 load would make two results of
            // different types.)
            let key = Key { handle: a[1], func: *func, shift, parts };
            window.entry(key).or_default().push(Word { at, inst: i, c, offset });
        }
        self.close_window(b, &place, &mut window, out);
    }

    /// The groups of the loads gathered in `window` (of block `b`, its body's places `place`),
    /// into `out`; the window emptied.
    fn close_window(&self, b: usize, place: &HashMap<u32, usize>, window: &mut HashMap<Key, Vec<Word>>, out: &mut Vec<Group>) {
        for (_, mut words) in window.drain() {
            // (Of two loads of one dword, the first in the block joins a group.)
            words.sort_by_key(|w| w.c);
            words.dedup_by_key(|w| w.c);
            let mut i = 0;
            while i < words.len() {
                let mut j = i + 1;
                while j < words.len() && words[j - 1].c.checked_add(4) == Some(words[j].c) {
                    j += 1;
                }
                let mut k = i;
                while j - k >= 2 {
                    let n = (j - k).min(4);
                    out.extend(self.group(b, place, &words[k..k + n]));
                    k += n;
                }
                i = j;
            }
        }
    }

    /// The group of the loads `run` (adjacent dwords, the first first) of block `b`, if their
    /// first offset is proven on four bytes and below 2^32 by the group's bytes, and is there
    /// where the group's load goes.
    fn group(&self, b: usize, place: &HashMap<u32, usize>, run: &[Word]) -> Option<Group> {
        let first = run[0];
        let bytes = 4 * run.len() as u64;
        if u64::from(self.u32_bound(first.offset)) + bytes > 1 << 32 || self.low_zeros(first.offset, 8) < 2 {
            return None;
        }
        let at = run.iter().map(|w| w.at).min()?;
        if let V::Inst(i) = first.offset
            && place.get(&i).is_some_and(|&p| p >= at)
        {
            return None;
        }
        Some(Group { block: b, at, words: run.iter().map(|w| w.inst).collect(), offset: first.offset })
    }

    /// Puts each group's load where its first load was, gives its dwords to what read the loads
    /// it replaces, and takes those loads out: the loads removed.
    fn make_groups(&mut self, mut groups: Vec<Group>, loads: &HashMap<u32, Vec<u32>>) -> u32 {
        groups.sort_by_key(|g| (g.block, g.at));
        let mut gone = HashSet::new();
        let mut before: HashMap<(usize, usize), u32> = HashMap::new();
        let mut removed = 0;
        for g in groups {
            let Inst { ty, op: Op::Call(func, mut args) } = self.insts[g.words[0] as usize].clone() else {
                unreachable!("a group of loads")
            };
            args[2] = g.offset;
            args[4] = self.i8((1 << g.words.len()) - 1);
            let load = self.insts.len() as u32;
            self.insts.push(Inst { ty, op: Op::Call(func, args) });
            for (k, w) in g.words.iter().enumerate() {
                for &r in &loads[w] {
                    self.insts[r as usize].op = Op::Extract(V::Inst(load), k as u32);
                }
                gone.insert(*w);
            }
            before.insert((g.block, g.at), load);
            removed += g.words.len() as u32 - 1;
        }
        let blocks: BTreeSet<usize> = before.keys().map(|k| k.0).collect();
        for b in blocks {
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut body = Vec::with_capacity(old.len());
            for (at, i) in old.into_iter().enumerate() {
                body.extend(before.get(&(b, at)));
                if !gone.contains(&i) {
                    body.push(i);
                }
            }
            self.blocks[b].body = body;
        }
        removed
    }

    /// `v` through the maximum of a shifted view (`lower.rs` `shifted`: `UMax(sum, off)`,
    /// `sum = off + shift`, `dx.op.binary.i32` 39; either order of each): the sum and the shift;
    /// `v` and none for anything else. (The maximum is the sum where the sum does not wrap, which
    /// the group's bound shows: [`Module::group`].)
    fn through_shift(&self, v: V) -> (V, Option<V>) {
        let op = |v: V| match v {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        };
        if let Some(Op::Call(f, a)) = op(v)
            && a.len() == 3
            && self.int_value(a[0]) == Some(39)
            && self.funcs[*f as usize].name == "dx.op.binary.i32"
        {
            for (sum, off) in [(a[1], a[2]), (a[2], a[1])] {
                if let Some(&Op::Bin(Bin::Add, x, y)) = op(sum) {
                    if x == off {
                        return (sum, Some(y));
                    }
                    if y == off {
                        return (sum, Some(x));
                    }
                }
            }
        }
        (v, None)
    }

    /// `v` as a sum of parts (pushed to `parts`) and the constant returned, modulo 2^32: through
    /// `add`, `sub` of a constant, `or` of a constant below the lowest bit `v` can have, and `and`
    /// with a mask that clears low bits (`(t + c) & !m` is `(t & !m) + c` where `c & m` is 0).
    fn linear(&self, v: V, depth: u32, parts: &mut Vec<Part>) -> u32 {
        if let Some(x) = self.int_value(v) {
            return x as u32;
        }
        let V::Inst(i) = v else {
            parts.push(Part::Val(v));
            return 0;
        };
        let k = |x: V| self.int_value(x).map(|k| k as u32);
        match self.insts[i as usize].op {
            _ if depth == 0 => {}
            Op::Bin(Bin::Add, x, y) => {
                let c = self.linear(x, depth - 1, parts);
                return c.wrapping_add(self.linear(y, depth - 1, parts));
            }
            Op::Bin(Bin::Sub, x, y) if k(y).is_some() => {
                return self.linear(x, depth - 1, parts).wrapping_sub(k(y).unwrap_or(0));
            }
            Op::Bin(Bin::Or, x, y) | Op::Bin(Bin::Or, y, x)
                if k(y).is_some_and(|c| u64::from(c) < 1u64 << self.low_zeros(x, 8)) =>
            {
                return self.linear(x, depth - 1, parts).wrapping_add(k(y).unwrap_or(0));
            }
            Op::Bin(Bin::And, x, y) if k(y).is_some_and(|c| !c != 0 && (!c & (!c).wrapping_add(1)) == 0) => {
                let low = !k(y).unwrap_or(0);
                let mut inner = Vec::new();
                let c = self.linear(x, depth - 1, &mut inner);
                if c & low == 0 && !inner.is_empty() {
                    inner.sort();
                    parts.push(Part::Masked(inner, low.count_ones() as u8));
                    return c;
                }
            }
            _ => {}
        }
        parts.push(Part::Val(v));
        0
    }

    /// The low bits of the `i32` value `v` known to be zero (32 for zero).
    fn low_zeros(&self, v: V, depth: u32) -> u32 {
        if let Some(x) = self.int_value(v) {
            return (x as u32).trailing_zeros();
        }
        let V::Inst(i) = v else { return 0 };
        if depth == 0 {
            return 0;
        }
        let z = |x: V| self.low_zeros(x, depth - 1);
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, x, s) => self.int_value(s).filter(|s| (0..32).contains(s)).map_or(0, |s| (z(x) + s as u32).min(32)),
            Op::Bin(Bin::Mul, x, y) => (z(x) + z(y)).min(32),
            Op::Bin(Bin::And, x, y) => z(x).max(z(y)),
            Op::Bin(Bin::Add, x, y) | Op::Bin(Bin::Or, x, y) | Op::Select(_, x, y) => z(x).min(z(y)),
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Module, Op, Term, V};

    struct Reads {
        m: Module,
        b: usize,
        h: [V; 2],
        load: V,
        store: V,
        binary: V,
        barrier: V,
        firsts: Vec<V>,
    }

    impl Reads {
        fn new() -> Self {
            let mut m = Module::default();
            let (i32t, f32t, i8t) = (m.int(32), m.float(), m.int(8));
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let load_ty = m.func_ty(ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
            let void = m.void();
            let store_ty = m.func_ty(void, vec![i32t, handle, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t]);
            let store = m.function("dx.op.rawBufferStore.f32", store_ty, Some(Attr::NoUnwind), false);
            let binary_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let binary = m.function("dx.op.binary.i32", binary_ty, Some(Attr::ReadNone), false);
            let barrier_ty = m.func_ty(void, vec![i32t, i32t]);
            let barrier = m.function("dx.op.barrier", barrier_ty, Some(Attr::NoDuplicate), false);
            let b = m.new_block();
            let pick_ty = m.func_ty(handle, vec![i32t]);
            let pick = m.function("dx.op.testHandle", pick_ty, Some(Attr::ReadNone), false);
            let (zero, one) = (m.i32(0), m.i32(1));
            let h = [m.call(b, pick, vec![zero]), m.call(b, pick, vec![one])];
            Self { m, b, h, load, store, binary, barrier, firsts: Vec::new() }
        }

        fn read(&mut self, h: usize, off: V) {
            self.read_as(h, off, 1, 4);
        }

        fn read_as(&mut self, h: usize, off: V, mask: u8, align: u32) {
            let m = &mut self.m;
            let (op, i32t) = (m.i32(139), m.int(32));
            let (iu, mask, align) = (m.undef(i32t), m.i8(mask), m.i32(align));
            let r = m.call(self.b, self.load, vec![op, self.h[h], off, iu, mask, align]);
            let x = m.extract(self.b, r, 0);
            self.firsts.push(x);
        }

        fn binary(&mut self, op: u32, a: V, b: V) -> V {
            let op = self.m.i32(op);
            self.m.call(self.b, self.binary, vec![op, a, b])
        }

        fn barrier(&mut self, mode: u32) {
            let (op, mode) = (self.m.i32(80), self.m.i32(mode));
            self.m.call(self.b, self.barrier, vec![op, mode]);
        }

        fn read_at(&mut self, h: usize, off: u32) {
            let off = self.m.i32(off);
            self.read(h, off);
        }

        fn store(&mut self) {
            let m = &mut self.m;
            let (op, i32t) = (m.i32(140), m.int(32));
            let (iu, zero, mask, align) = (m.undef(i32t), m.i32(0), m.i8(1), m.i32(4));
            let x = self.firsts[0];
            m.call(self.b, self.store, vec![op, self.h[1], zero, iu, x, x, x, x, mask, align]);
        }

        fn merge(&mut self) -> u32 {
            self.store();
            self.m.terminate(self.b, Term::Ret);
            let n = self.m.group_raw_loads();
            self.m.verify().expect("valid SSA after group_raw_loads");
            n
        }

        fn loads(&self) -> Vec<(i64, V, i64)> {
            let m = &self.m;
            m.blocks[self.b]
                .body
                .iter()
                .filter_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(f, a) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                        Some((m.int_value(a[4]).unwrap_or(-1), a[2], m.int_value(a[5]).unwrap_or(-1)))
                    }
                    _ => None,
                })
                .collect()
        }

        fn sources(&self) -> Vec<(V, u32)> {
            self.firsts
                .iter()
                .map(|&x| match (x, &self.m.insts) {
                    (V::Inst(i), insts) => match insts[i as usize].op {
                        Op::Extract(r, k) => (r, k),
                        ref o => panic!("not an extract: {o:?}"),
                    },
                    _ => panic!("not an instruction"),
                })
                .collect()
        }

        fn k(&mut self, x: u32) -> V {
            self.m.i32(x)
        }
    }

    #[test]
    fn four_adjacent_dwords_are_one_load_of_four() {
        let mut r = Reads::new();
        (0..4).for_each(|k| r.read_at(0, 16 + 4 * k));
        assert_eq!(r.merge(), 3);
        let at = r.k(16);
        assert_eq!(r.loads(), [(15, at, 4)]);
        let s = r.sources();
        assert!(s.iter().all(|&(load, _)| load == s[0].0), "one load serves every word: {s:?}");
        assert_eq!(s.iter().map(|&(_, k)| k).collect::<Vec<_>>(), [0, 1, 2, 3]);
    }

    #[test]
    fn words_read_out_of_order_take_their_own_components() {
        let mut r = Reads::new();
        [8, 0, 4].into_iter().for_each(|off| r.read_at(0, off));
        assert_eq!(r.merge(), 2);
        let at = r.k(0);
        assert_eq!(r.loads(), [(7, at, 4)]);
        assert_eq!(r.sources().iter().map(|&(_, k)| k).collect::<Vec<_>>(), [2, 0, 1]);
    }

    #[test]
    fn a_gap_leaves_a_pair_and_a_single() {
        let mut r = Reads::new();
        [0, 4, 12].into_iter().for_each(|off| r.read_at(0, off));
        assert_eq!(r.merge(), 1);
        let (a, b) = (r.k(0), r.k(12));
        assert_eq!(r.loads(), [(3, a, 4), (1, b, 4)]);
    }

    #[test]
    fn five_adjacent_dwords_are_four_and_one() {
        let mut r = Reads::new();
        (0..5).for_each(|k| r.read_at(0, 4 * k));
        assert_eq!(r.merge(), 3);
        let (a, b) = (r.k(0), r.k(16));
        assert_eq!(r.loads(), [(15, a, 4), (1, b, 4)]);
    }

    #[test]
    fn a_store_between_keeps_the_loads_apart() {
        let mut r = Reads::new();
        r.read_at(0, 0);
        r.store();
        r.read_at(0, 4);
        assert_eq!(r.merge(), 0);
        assert_eq!(r.loads().len(), 2);
    }

    #[test]
    fn loads_through_different_handles_stay_apart() {
        let mut r = Reads::new();
        r.read_at(0, 0);
        r.read_at(1, 4);
        assert_eq!(r.merge(), 0);
        assert_eq!(r.loads().len(), 2);
    }

    #[test]
    fn a_base_not_on_four_bytes_is_not_merged() {
        let mut r = Reads::new();
        (0..4).for_each(|k| r.read_at(0, 2 + 4 * k));
        assert_eq!(r.merge(), 0);
        let mut r = Reads::new();
        let (i32t, b) = (r.m.int(32), r.b);
        let x = r.m.undef(i32t);
        let twenty = r.k(20);
        let base = r.m.bin(b, Bin::LShr, x, twenty);
        for k in 0..4 {
            let c = r.k(4 * k);
            let off = r.m.bin(b, Bin::Add, base, c);
            r.read(0, off);
        }
        assert_eq!(r.merge(), 0);
    }

    #[test]
    fn an_unbounded_base_is_not_merged() {
        let mut r = Reads::new();
        let (i32t, b) = (r.m.int(32), r.b);
        let x = r.m.undef(i32t);
        let four = r.k(4);
        let base = r.m.bin(b, Bin::Shl, x, four);
        for k in 0..4 {
            let c = r.k(4 * k);
            let off = r.m.bin(b, Bin::Add, base, c);
            r.read(0, off);
        }
        assert_eq!(r.merge(), 0, "the base may lie within 16 bytes of 2^32");
    }

    #[test]
    fn a_group_s_load_never_reads_an_offset_made_after_its_place() {
        let mut r = Reads::new();
        let (i32t, b) = (r.m.int(32), r.b);
        let x = r.m.undef(i32t);
        let mask = r.k(0xfff0);
        let base = r.m.bin(b, Bin::And, x, mask);
        for c in [12, 8, 4, 0] {
            let c = r.k(c);
            let off = r.m.bin(b, Bin::Add, base, c);
            r.read(0, off);
        }
        r.merge();
    }

    #[test]
    fn a_barrier_between_keeps_the_loads_apart() {
        for mode in [1 | 8, 1 | 2 | 8] {
            let mut r = Reads::new();
            r.read_at(0, 0);
            r.barrier(mode);
            r.read_at(0, 4);
            assert_eq!(r.merge(), 0, "mode {mode}");
            assert_eq!(r.loads().len(), 2);
        }
    }

    #[test]
    fn a_structured_load_is_not_merged() {
        let mut r = Reads::new();
        for k in 0..2 {
            let m = &mut r.m;
            let (op, element, mask, align) = (m.i32(139), m.i32(k), m.i8(1), m.i32(4));
            let off = m.i32(4 * k);
            let l = m.call(r.b, r.load, vec![op, r.h[0], off, element, mask, align]);
            let x = m.extract(r.b, l, 0);
            r.firsts.push(x);
        }
        assert_eq!(r.merge(), 0);
    }

    fn read_shifted(r: &mut Reads, offs: &[u32], shift: V) {
        let b = r.b;
        for &o in offs {
            let at = if o == 0 {
                shift
            } else {
                let off = r.k(o);
                let biased = r.m.bin(b, Bin::Add, off, shift);
                r.binary(39, biased, off)
            };
            r.read(0, at);
        }
    }

    #[test]
    fn a_load_at_a_shifted_view_s_byte_0_joins_its_dwords() {
        let mut r = Reads::new();
        let (i32t, b) = (r.m.int(32), r.b);
        let raw = r.m.undef(i32t);
        let mask = r.k(0xfc);
        let shift = r.m.bin(b, Bin::And, raw, mask);
        read_shifted(&mut r, &[0, 4, 8, 12], shift);
        assert_eq!(r.merge(), 3);
        assert_eq!(r.loads(), [(15, shift, 4)]);
        assert_eq!(r.sources().iter().map(|&(_, k)| k).collect::<Vec<_>>(), [0, 1, 2, 3]);
    }

    #[test]
    fn dwords_through_a_bounded_shift_are_one_load_at_the_shifted_byte() {
        let mut r = Reads::new();
        let (i32t, b) = (r.m.int(32), r.b);
        let raw = r.m.undef(i32t);
        let mask = r.k(0xfc);
        let shift = r.m.bin(b, Bin::And, raw, mask);
        read_shifted(&mut r, &[0x20, 0x24, 0x28, 0x2c], shift);
        assert_eq!(r.merge(), 3);
        let loads = r.loads();
        assert_eq!(loads.len(), 1);
        let V::Inst(at) = loads[0].1 else { panic!("a computed offset") };
        let k = r.k(0x20);
        assert!(
            matches!(r.m.insts[at as usize].op, Op::Bin(Bin::Add, x, s) if (x, s) == (k, shift) || (s, x) == (k, shift)),
            "read at the first dword's shifted byte"
        );
    }

    #[test]
    fn a_group_whose_last_dword_may_pass_2_32_is_not_merged() {
        for (from, merged) in [(0, 3), (4, 0)] {
            let mut r = Reads::new();
            let (i32t, b) = (r.m.int(32), r.b);
            let x = r.m.undef(i32t);
            let mask = r.k(0xffff_fff0);
            let base = r.m.bin(b, Bin::And, x, mask);
            for k in 0..4 {
                let c = r.k(from + 4 * k);
                let off = r.m.bin(b, Bin::Add, base, c);
                r.read(0, off);
            }
            assert_eq!(r.merge(), merged, "from {from}");
        }
    }
}
