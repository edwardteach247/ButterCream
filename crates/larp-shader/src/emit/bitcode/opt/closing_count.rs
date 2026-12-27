//! One more meeting for the programs of `by_hash::FENCED_MEETINGS`, on a host whose waves are
//! half a console wave.
//!
//! The thread group that finds itself the last of a batch closes the batch's lists, behind the
//! last meeting: every lane reads the count of a list and puts an end mark behind what the list
//! holds, and then one lane for each list replaces that count by the number of draws it makes,
//! one for sixteen entries. The console's lanes run in step, so all have read before one
//! writes, and the title has no wait there. Of two host waves the one ahead replaces a count
//! the other has yet to read, whose marks then lie on entries that should be drawn.
//!
//! Between the two steps the wave reads the number of turns of the second from its first lane:
//! the one such read behind the last meeting. The group meets once more before it.

use super::*;

/// The mode bit of `dx.op.barrier` by which the group waits, and the mode put in: it also fences
/// views and group memory.
const WAIT: u32 = 1;
const MEET: u32 = 1 | 2 | 8;

/// A place in a program: a block and one of its instructions.
type Place = (usize, usize);

/// Mode of a `dx.op.barrier` call (constant operand 1, else `u32::MAX` conservatively).
fn barrier_mode_of(m: &Module, id: u32, barrier: u32) -> Option<u32> {
    match &m.insts[id as usize].op {
        Op::Call(f, args) if *f == barrier => Some(
            args.get(1)
                .and_then(|&mode| m.int_k(mode))
                .map_or(u32::MAX, |(_, mode)| mode as u32),
        ),
        _ => None,
    }
}

/// Whether `from` is a thread-group shared memory pointer (`address space 3`).
fn is_tgsm_ptr(m: &Module, v: V) -> bool {
    match v {
        V::Global(g) => m.globals.get(g as usize).is_some_and(|g| g.space == 3),
        V::Inst(id) => match &m.insts[id as usize].op {
            Op::Gep(_, base, _) => is_tgsm_ptr(m, *base),
            _ => false,
        },
        _ => false,
    }
}

impl Module {
    /// Puts the meeting described above in; whether the program has the place for it.
    pub(in crate::emit) fn meet_before_the_closing_count(&mut self) -> bool {
        let Some((block, at)) = self.closing_count() else { return false };
        let barrier = V::Func(self.func_ids["dx.op.barrier"]);
        let (code, mode) = (self.i32(80), self.i32(MEET));
        self.call(block, barrier, vec![code, mode]);
        // (to its place, from the block's end)
        self.blocks[block].body[at..].rotate_right(1);
        true
    }

    /// The one first-lane read behind the last wait of the group, if every thread comes by it:
    /// a wait some thread never reaches is undefined.
    fn closing_count(&self) -> Option<Place> {
        let barrier = *self.func_ids.get("dx.op.barrier")?;
        let first = *self.func_ids.get("dx.op.waveReadLaneFirst.i32")?;
        let reached = self.reached();
        let (mut waits, mut reads): (Vec<Place>, Vec<Place>) = (Vec::new(), Vec::new());
        for (b, block) in self.blocks.iter().enumerate().filter(|&(b, _)| reached[b]) {
            for (at, &id) in block.body.iter().enumerate() {
                if barrier_mode_of(self, id, barrier).is_some_and(|mode| mode & WAIT != 0) {
                    waits.push((b, at));
                } else if matches!(self.insts[id as usize].op, Op::Call(f, _) if f == first) {
                    reads.push((b, at));
                }
            }
        }
        let after = |a: Place, b: Place| a.0 == b.0 && a.1 < b.1 || self.leads_to(a.0, b.0);
        let ends = |a: Place| !waits.iter().any(|&w| after(a, w));
        let one = |places: &[Place], behind: bool| {
            let mut found = places.iter().filter(|&&p| ends(p) && (!behind || waits.iter().any(|&w| after(w, p))));
            found.next().copied().filter(|_| found.next().is_none())
        };
        let (last, read) = (one(&waits, false)?, one(&reads, true)?);
        (!self.leads_to(read.0, read.0) && self.the_group_goes(last, read.0)).then_some(read)
    }

    /// Whether every thread goes from the wait at `from` to block `to`, or none does: each
    /// branch on the way with a side that passes `to` by is taken by what the group memory held
    /// at the wait.
    fn the_group_goes(&self, from: Place, to: usize) -> bool {
        let body = &self.blocks[from.0].body[from.1 + 1..];
        let writes = |id: &u32| matches!(self.insts[*id as usize].op, Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..));
        let settled = &body[..body.iter().position(writes).unwrap_or(body.len())];
        let mut b = from.0;
        for _ in 0..self.blocks.len() {
            if self.always_leads_to(b, to) {
                return true;
            }
            b = match self.blocks[b].term {
                Some(Term::Br(next)) => next,
                Some(Term::CondBr(by, x, y)) if self.one_for_the_group(by, settled) => {
                    match [x, y].map(|side| side == to || self.leads_to(side, to)) {
                        [true, false] => x,
                        [false, true] => y,
                        _ => return false,
                    }
                }
                _ => return false,
            };
        }
        false
    }

    /// Whether `v` is made of constants and of the dwords of group memory at fixed places that
    /// `settled` reads.
    fn one_for_the_group(&self, v: V, settled: &[u32]) -> bool {
        let V::Inst(id) = v else { return matches!(v, V::Const(_)) };
        match &self.insts[id as usize].op {
            Op::Cmp(_, a, b) | Op::Bin(_, a, b) => {
                self.one_for_the_group(*a, settled) && self.one_for_the_group(*b, settled)
            }
            Op::Load(from) if settled.contains(&id) && is_tgsm_ptr(self, *from) => match from {
                V::Inst(from) => matches!(&self.insts[*from as usize].op,
                    Op::Gep(_, V::Global(_), at) if at.iter().all(|&i| self.int_k(i).is_some())),
                _ => true,
            },
            _ => false,
        }
    }

    /// Whether a way leads from the end of block `from` to block `to`.
    fn leads_to(&self, from: usize, to: usize) -> bool {
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            for &next in successors(self.blocks[b].term).iter() {
                if next == to {
                    return true;
                }
                if !std::mem::replace(&mut seen[next], true) {
                    stack.push(next);
                }
            }
        }
        false
    }

    /// Whether every way from block `from` to the program's end leads through block `to`.
    fn always_leads_to(&self, from: usize, to: usize) -> bool {
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            if b == to || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            let next = successors(self.blocks[b].term);
            if next.iter().next().is_none() {
                return false;
            }
            stack.extend(next.iter().copied());
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    /// What the branch behind the last meeting is taken by.
    #[derive(Clone, Copy, PartialEq)]
    enum By {
        /// The dword of group memory at a fixed place.
        Word,
        /// The dword at the thread's place.
        OwnWord,
        /// The fixed dword, written once more after the meeting.
        WordWritten,
    }

    /// The meetings of a program that meets, reads group memory and, if it says so (`by`), lets
    /// some lanes store marks before `reads` first-lane reads: each block's calls of barriers and
    /// first-lane reads, in order, before and after the pass.
    fn calls(by: By, reads: usize) -> [Vec<Vec<&'static str>>; 2] {
        let mut s = Shader::new(false);
        s.lds_dwords = 16;
        let lds = s.lds();
        let (entry, void, i32t) = (s.entry, s.t.void, s.t.i32);
        let first = |s: &mut Shader, b: usize, v: V| s.op(b, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[v]);
        let (zero, one, mode) = (s.m.i32(0), s.m.i32(1), s.m.i32(11));
        let lane = s.op(entry, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        first(&mut s, entry, lane);
        s.op(entry, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        let fixed = s.m.element(entry, lds, zero);
        if by == By::WordWritten {
            s.m.store(entry, fixed, lane);
        }
        let at = if by == By::OwnWord { s.m.element(entry, lds, lane) } else { fixed };
        let word = s.m.load(entry, at);
        let last = s.m.cmp(entry, pred::EQ, word, one);
        let [closes, marks, count, end] = [(); 4].map(|()| s.m.new_block());
        s.m.terminate(entry, Term::CondBr(last, closes, end));
        let has = s.m.cmp(closes, pred::EQ, lane, one);
        s.m.terminate(closes, Term::CondBr(has, marks, count));
        let view = s.root_uav_handle(0);
        let (undef, mask, align) = (s.m.undef(i32t), s.m.i8(1), s.m.i32(4));
        let store = [view, lane, undef, one, undef, undef, undef, mask, align];
        s.op(marks, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &store);
        s.m.terminate(marks, Term::Br(count));
        for _ in 0..reads {
            first(&mut s, count, word);
        }
        s.m.terminate(count, Term::Br(end));
        s.m.terminate(end, Term::Ret);
        let calls = |m: &Module| -> Vec<Vec<&'static str>> {
            let name = |&id: &u32| match &m.insts[id as usize].op {
                Op::Call(f, _) => match m.funcs[*f as usize].name.as_str() {
                    "dx.op.barrier" => Some("meet"),
                    "dx.op.waveReadLaneFirst.i32" => Some("first"),
                    _ => None,
                },
                _ => None,
            };
            [entry, closes, marks, count, end].iter().map(|&b| m.blocks[b].body.iter().filter_map(name).collect()).collect()
        };
        let before = calls(&s.m);
        let put_in = s.m.meet_before_the_closing_count();
        let after = calls(&s.m);
        assert_eq!(put_in, before != after);
        [before, after]
    }

    #[test]
    fn the_group_meets_before_the_one_first_lane_read_behind_its_last_meeting() {
        let [before, after] = calls(By::Word, 1);
        assert_eq!(before, [&["first", "meet"][..], &[], &[], &["first"], &[]]);
        assert_eq!(after, [&["first", "meet"][..], &[], &[], &["meet", "first"], &[]]);
    }

    /// Two such reads or none: which one is meant is not known.
    #[test]
    fn no_meeting_is_put_in_without_the_one_place() {
        for reads in [0, 2] {
            let [before, after] = calls(By::Word, reads);
            assert_eq!(before, after, "{reads} reads");
        }
    }

    /// Where the threads of a group may part before the place, one half could wait alone.
    #[test]
    fn no_meeting_is_put_in_where_threads_may_part() {
        for by in [By::OwnWord, By::WordWritten] {
            let [before, after] = calls(by, 1);
            assert_eq!(before, after);
        }
    }
}
