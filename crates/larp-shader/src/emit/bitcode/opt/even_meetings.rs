//! The group waits of a branch that the waves of a thread group can take apart.
//!
//! A console wave of 64 lanes run as two host waves of 32 meets in group memory wherever its
//! halves share a lane mask, and such a meeting is a wait of the whole group. A group of more
//! than 64 threads holds several console waves, and each may take a branch by itself. The two
//! halves of one always go the same way, so what they hand each other stays right. The waits
//! of the title's own barriers do not: a wave that jumps over two meetings is at the barrier
//! behind them while the others are still inside, the waits pair up one after another whichever
//! they are, and it reads group memory the others have not written yet. D3D12 asks for more
//! than as many waits in every thread: all of a group's threads must reach the same one, and
//! says nothing of threads that wait in the two ways of a branch.
//!
//! The pass looks for a branch whose condition can differ between the waves of a group, whose
//! ways join again, and behind whose join there is another wait. One way holds no wait, the
//! other a fixed number of them, each at one place that every path of the way goes through.
//! These places are taken out of the way: every wave goes to each of them, and between two of
//! them only the waves that took the way run what it holds there.
//!
//! ```text
//! if c { a; wait; b; wait; d }      if c { a }  wait  if c { b }  wait  if c { d }
//! ```
//!
//! What a later part reads of an earlier one goes through a phi at the wait between them (a
//! wave that ran neither has a zero there, which it never reads); a handle or an address is
//! made again. Left alone are:
//!
//! - a way without a fixed number of waits, such as a loop with a wait in it that each wave
//!   turns as often as it needs, and a branch with waits in both ways;
//! - a branch no wait follows: what is left over pairs with nothing;
//! - a branch with a way that ends the program;
//! - a way with a value that can neither go through a phi nor be made again.

use super::*;

/// A branch and the way of it that holds waits ([`Module::way_with_waits`]).
struct Way {
    branch: usize,
    cond: V,
    /// The first block of the way with waits, and where the other way starts.
    from: usize,
    other: usize,
    join: usize,
    /// The way's blocks in reverse postorder, each with the waits before its start.
    blocks: Vec<(usize, usize)>,
    /// Its waits in the order they are reached.
    waits: Vec<u32>,
    /// The part of the way each of its instructions is in: how many waits come before it.
    part: FxHashMap<u32, usize>,
    /// Extracts from what an earlier part made: they go to that part's end.
    early: Vec<u32>,
}

/// Post-dominators are computed backwards from exits. They do not prove
/// that a reachable non-returning region can reach the chosen join.
/// Before splitting either way, every block visited by waits_before must
/// also be able to reach that join without leaving the way.
fn all_reach_join(before: &[Option<usize>], join: usize, preds: &[Vec<usize>]) -> bool {
    let mut reaches = vec![false; before.len()];
    let mut stack = vec![join];
    while let Some(b) = stack.pop() {
        if before[b].is_some() && !std::mem::replace(&mut reaches[b], true) {
            stack.extend(preds[b].iter().copied());
        }
    }
    before.iter().enumerate().all(|(b, n)| n.is_none() || reaches[b])
}

impl Module {
    fn barrier_mode_em(&self, id: u32, barrier: u32) -> Option<u32> {
        match &self.insts[id as usize].op {
            Op::Call(f, args) if *f == barrier => Some(
                args.get(1)
                    .and_then(|&mode| self.int_k(mode))
                    .map_or(u32::MAX, |(_, mode)| mode as u32),
            ),
            _ => None,
        }
    }

    fn is_tgsm_em(&self, v: V) -> bool {
        match v {
            V::Global(g) => self.globals.get(g as usize).is_some_and(|g| g.space == 3),
            V::Inst(id) => match &self.insts[id as usize].op {
                Op::Gep(_, base, _) => self.is_tgsm_em(*base),
                _ => false,
            },
            _ => false,
        }
    }

    fn post_dominators_em(&self, reached: &[bool]) -> Vec<usize> {
        let n = self.blocks.len();
        let exit = n;
        // The reversed graph: each block's predecessors; the exit's, the blocks that end it.
        let mut back: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for b in (0..n).filter(|&b| reached[b]) {
            let succs = successors(self.blocks[b].term);
            if succs.is_empty() {
                back[exit].push(b);
            }
            for &s in succs.iter() {
                back[s].push(b);
            }
        }
        let mut seen = vec![false; n + 1];
        let mut post = Vec::new();
        let mut stack = vec![(exit, 0usize)];
        seen[exit] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match back[b].get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut order = vec![usize::MAX; n + 1];
        for (k, &b) in post.iter().enumerate() {
            order[b] = k;
        }
        let mut idom = vec![usize::MAX; n + 1];
        idom[exit] = exit;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in post.iter().skip(1) {
                // Its predecessors in the reversed graph: its successors, or the exit.
                let succs = successors(self.blocks[b].term);
                let ends = succs.is_empty().then_some(exit);
                let mut new = usize::MAX;
                for p in succs.iter().copied().chain(ends) {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        (0..n).map(|b| if idom[b] == exit { usize::MAX } else { idom[b] }).collect()
    }

    fn read_only_handle_em(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        match &self.insts[id as usize].op {
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.annotateHandle" => {
                args.get(2).is_some_and(|&props| {
                    matches!(
                        props,
                        V::Const(ci) if matches!(
                            &self.consts[ci as usize].1,
                            Const::Aggregate(elems) if elems.first().and_then(|&e| self.int_k(V::Const(e))).is_some_and(|(_, k)| k != 4096 && k < 4096)
                        )
                    )
                })
            }
            _ => false,
        }
    }

    fn class_em(&self, effects: &[Effect], id: u32) -> Effect {
        match &self.insts[id as usize].op {
            Op::Call(f, _) => effects.get(*f as usize).copied().unwrap_or(Effect::Writes),
            Op::Load(_) => Effect::Reads,
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            _ => Effect::Pure,
        }
    }

    /// Takes the waits of every branch described above out of its way; how many.
    pub(in crate::emit) fn even_meetings(&mut self) -> usize {
        let Some(&barrier) = self.func_ids.get("dx.op.barrier") else {
            return 0;
        };
        let mut taken = 0;
        loop {
            let waits = self.waits_of_blocks(barrier);
            if waits.iter().all(|&n| n == 0) {
                return taken;
            }
            let (rpo, preds, _) = self.analyze();
            let joins = self.post_dominators_em(&self.reached());
            let apart = self.branches_apart(&rpo, &joins);
            // (from the last to the first: a branch inside another one's way comes before it)
            let found = rpo.iter().rev().filter(|&&b| apart[b] && joins[b] != usize::MAX).find_map(|&b| {
                let Some(Term::CondBr(cond, x, y)) = self.blocks[b].term else { return None };
                if !self.wait_from(&waits, joins[b]) {
                    return None;
                }
                [(x, y), (y, x)].into_iter().find_map(|(from, other)| {
                    let way = Way {
                        branch: b,
                        cond,
                        from,
                        other,
                        join: joins[b],
                        blocks: Vec::new(),
                        waits: Vec::new(),
                        part: FxHashMap::default(),
                        early: Vec::new(),
                    };
                    self.way_with_waits(way, &waits, barrier, &rpo, &preds)
                })
            });
            let Some(way) = found else { return taken };
            taken += way.waits.len();
            self.take_waits_out(way);
        }
    }

    /// The group waits of each block.
    fn waits_of_blocks(&self, barrier: u32) -> Vec<usize> {
        self.blocks.iter().map(|b| b.body.iter().filter(|&&i| self.is_wait(i, barrier)).count()).collect()
    }

    fn is_wait(&self, i: u32, barrier: u32) -> bool {
        self.barrier_mode_em(i, barrier).is_some_and(|mode| mode & 1 != 0)
    }

    /// `way` filled in, if its waits can be taken out of it.
    fn way_with_waits(
        &self,
        mut way: Way,
        waits: &[usize],
        barrier: u32,
        rpo: &[usize],
        preds: &[Vec<usize>],
    ) -> Option<Way> {
        let (branch, join) = (way.branch, way.join);
        let before = self.waits_before(waits, way.from, join)?;
        let count = before[join].filter(|&n| n != 0)?;
        let other_before = self.waits_before(waits, way.other, join)?;
        if other_before[join] != Some(0)
            || !all_reach_join(&before, join, preds)
            || !all_reach_join(&other_before, join, preds)
        {
            return None;
        }
        let inside = |b: usize| b != join && before[b].is_some();
        if inside(branch) || inside(way.other) {
            return None;
        }
        let mut places = vec![None; count];
        for &b in rpo.iter().filter(|&&b| inside(b)) {
            // Entered from the branch alone, or a value of it could come from elsewhere.
            if !preds[b].iter().all(|&p| inside(p) || p == branch && b == way.from) {
                return None;
            }
            let mut part = before[b]?;
            way.blocks.push((b, part));
            way.part.extend(self.blocks[b].phis.iter().map(|&i| (i, part)));
            for &i in &self.blocks[b].body {
                if self.is_wait(i, barrier) {
                    // (two places of one number: two ways inside this one, each with its own)
                    if places.get_mut(part)?.replace(i).is_some() {
                        return None;
                    }
                    part += 1;
                    continue;
                }
                // A result with several fields goes through no phi, its fields do.
                let made = match self.insts[i as usize].op {
                    Op::Extract(V::Inst(of), _) => way.part.get(&of).copied(),
                    _ => None,
                };
                if made.is_some_and(|made| made < part) {
                    way.early.push(i);
                }
                way.part.insert(i, made.unwrap_or(part));
            }
        }
        way.waits = places.into_iter().collect::<Option<_>>()?;
        let mut fits = true;
        for &(b, part) in &way.blocks {
            let end = part + waits[b];
            for &i in &self.blocks[b].body {
                let at = way.part.get(&i).copied().unwrap_or(0);
                for_each_operand(&self.insts[i as usize].op, |v| fits &= self.reaches(&way, v, at, true));
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                fits &= self.reaches(&way, c, end, true);
            }
            for &to in successors(self.blocks[b].term).iter() {
                for &phi in &self.blocks[to].phis {
                    let Op::Phi(values) = &self.insts[phi as usize].op else { continue };
                    fits &= values.iter().filter(|v| v.1 == b).all(|v| self.reaches(&way, v.0, end, false));
                }
            }
        }
        fits.then_some(way)
    }

    /// Whether part `at` of the way can have `v`: from no earlier part, through a phi or, where
    /// it may be `made` again, by the same instructions.
    fn reaches(&self, way: &Way, v: V, at: usize, made: bool) -> bool {
        let V::Inst(i) = v else { return true };
        if way.part.get(&i).is_none_or(|&part| part >= at) || self.nothing(self.insts[i as usize].ty).is_some() {
            return true;
        }
        let op = &self.insts[i as usize].op;
        let mut again = made
            && match op {
                Op::Gep(..) => true,
                Op::Call(f, _) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    name.starts_with("dx.op.createHandle") || name == "dx.op.annotateHandle"
                }
                _ => false,
            };
        if again {
            for_each_operand(op, |v| again &= self.reaches(way, v, at, true));
        }
        again
    }

    /// The type of the zero that stands in a phi for a wave without the value: none for a type
    /// no phi can have.
    fn nothing(&self, ty: Ty) -> Option<Const> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(_) => Some(Const::Int(0)),
            TypeDef::Half => Some(Const::Half(0)),
            TypeDef::Float => Some(Const::Float(0)),
            _ => None,
        }
    }

    /// Every wave goes to each wait of `way`, and runs the parts between them if it took it.
    fn take_waits_out(&mut self, way: Way) {
        let count = way.waits.len();
        let places: Vec<usize> = (0..count).map(|_| self.new_block()).collect();
        // The block each part ends in before its wait, the one the next part starts in, and all
        // blocks of the way with the part they are in.
        let (mut ends, mut starts, mut all) = (vec![0; count], vec![0; count], Vec::new());
        for &(b, mut part) in &way.blocks {
            let (body, term) = (std::mem::take(&mut self.blocks[b].body), self.blocks[b].term);
            let mut at = b;
            all.push((at, part));
            for i in body {
                if way.waits.get(part) == Some(&i) {
                    self.blocks[places[part]].body.push(i);
                    self.terminate(at, Term::Br(places[part]));
                    ends[part] = at;
                    at = self.new_block();
                    starts[part] = at;
                    part += 1;
                    all.push((at, part));
                } else if !way.early.contains(&i) {
                    self.blocks[at].body.push(i);
                }
            }
            if at != b {
                self.blocks[at].term = term;
                for &to in successors(term).iter() {
                    self.came_from(to, b, at);
                }
            }
        }
        for &i in &way.early {
            self.blocks[ends[way.part[&i]]].body.push(i);
        }
        let first = matches!(self.blocks[way.branch].term, Some(Term::CondBr(_, x, _)) if x == way.from);
        let fork = |yes: usize, no: usize| Term::CondBr(way.cond, if first { yes } else { no }, if first { no } else { yes });
        self.terminate(way.branch, fork(way.from, places[0]));
        for part in 0..count {
            let next = places.get(part + 1).copied().unwrap_or(way.other);
            self.terminate(places[part], fork(starts[part], next));
        }
        self.came_from(way.other, way.branch, places[count - 1]);

        // What a part has of an earlier one.
        let mut carried = FxHashMap::default();
        let around = |part: usize| if part == 0 { way.branch } else { places[part - 1] };
        for &(b, at) in &all {
            let mut made = FxHashMap::default();
            for i in std::mem::take(&mut self.blocks[b].body) {
                let mut op = self.insts[i as usize].op.clone();
                let own = way.part[&i];
                map_operands(&mut op, |v| self.carry(&way, v, own, b, &places, &ends, &around, &mut carried, &mut made));
                self.insts[i as usize].op = op;
                self.blocks[b].body.push(i);
            }
            if let Some(Term::CondBr(c, x, y)) = self.blocks[b].term {
                let c = self.carry(&way, c, at, b, &places, &ends, &around, &mut carried, &mut made);
                self.terminate(b, Term::CondBr(c, x, y));
            }
            for &to in successors(self.blocks[b].term).iter() {
                for phi in self.blocks[to].phis.clone() {
                    let Op::Phi(mut values) = self.insts[phi as usize].op.clone() else { continue };
                    for v in values.iter_mut().filter(|v| v.1 == b) {
                        v.0 = self.carry(&way, v.0, at, b, &places, &ends, &around, &mut carried, &mut made);
                    }
                    self.insts[phi as usize].op = Op::Phi(values);
                }
            }
        }
    }

    /// The phis of `to` have from block `now` what they had from `was`.
    fn came_from(&mut self, to: usize, was: usize, now: usize) {
        for phi in self.blocks[to].phis.clone() {
            if let Op::Phi(values) = &mut self.insts[phi as usize].op {
                values.iter_mut().filter(|v| v.1 == was).for_each(|v| v.1 = now);
            }
        }
    }

    /// `v` for part `at` of the way, in block `b` ([`Module::reaches`]): itself, its phi at the
    /// first wait behind it (`carried`), or made again in this block (`made`).
    #[allow(clippy::too_many_arguments)]
    fn carry(
        &mut self,
        way: &Way,
        v: V,
        at: usize,
        b: usize,
        places: &[usize],
        ends: &[usize],
        around: &impl Fn(usize) -> usize,
        carried: &mut FxHashMap<V, V>,
        made: &mut FxHashMap<V, V>,
    ) -> V {
        let V::Inst(i) = v else { return v };
        let Some(part) = way.part.get(&i).copied().filter(|&part| part < at) else { return v };
        let Inst { ty, mut op } = self.insts[i as usize].clone();
        if let Some(zero) = self.nothing(ty) {
            return *carried.entry(v).or_insert_with(|| {
                let zero = self.constant(ty, zero);
                let phi = self.phi(places[part], ty);
                self.set_phi(phi, vec![(v, ends[part]), (zero, around(part))]);
                phi
            });
        }
        if let Some(&again) = made.get(&v) {
            return again;
        }
        map_operands(&mut op, |v| self.carry(way, v, at, b, places, ends, around, carried, made));
        let again = self.push(b, ty, op);
        made.insert(v, again);
        again
    }

    /// For tests: the group waits that a wave can miss because it went another way than others
    /// at a branch.
    #[cfg(test)]
    pub(in crate::emit) fn waits_apart(&self) -> usize {
        let Some(&barrier) = self.func_ids.get("dx.op.barrier") else { return 0 };
        let waits = self.waits_of_blocks(barrier);
        let (rpo, ..) = self.analyze();
        let joins = self.post_dominators_em(&self.reached());
        let apart = self.branches_apart(&rpo, &joins);
        let mut some = vec![false; self.blocks.len()];
        for &b in rpo.iter().filter(|&&b| apart[b]) {
            let mut seen = vec![false; self.blocks.len()];
            let mut stack = successors(self.blocks[b].term).to_vec();
            while let Some(x) = stack.pop() {
                if x != joins[b] && !std::mem::replace(&mut seen[x], true) {
                    some[x] = true;
                    stack.extend(successors(self.blocks[x].term).iter().copied());
                }
            }
        }
        (0..some.len()).filter(|&b| some[b]).map(|b| waits[b]).sum()
    }

    /// The branches whose condition can differ between the host waves of a group, by block.
    /// `joins`: where each block's ways meet ([`Module::post_dominators`]).
    fn branches_apart(&self, rpo: &[usize], joins: &[usize]) -> Vec<bool> {
        let effects = self.effects();
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); self.insts.len()];
        let mut tests: Vec<Vec<usize>> = vec![Vec::new(); self.insts.len()];
        let mut differs = vec![false; self.insts.len()];
        let mut work = Vec::new();
        for &b in rpo {
            let block = &self.blocks[b];
            let mut stored = None;
            for &i in block.phis.iter().chain(&block.body) {
                let op = &self.insts[i as usize].op;
                let mut reads = |v: V| {
                    if let V::Inst(x) = v {
                        users[x as usize].push(i);
                    }
                };
                match *op {
                    Op::Store(to, value) if self.is_tgsm_em(to) => stored = Some((to, value)),
                    Op::Load(from) if self.is_tgsm_em(from) => {
                        // What a console wave's halves hand each other is as alike as what
                        // they stored, wherever it lies.
                        if let Some((_, value)) = stored.filter(|&(to, _)| self.halves_place(to, from)) {
                            reads(value);
                            continue;
                        }
                    }
                    _ => {}
                }
                for_each_operand(op, reads);
                if self.of_one_wave(i, &effects) {
                    differs[i as usize] = true;
                    work.push(i);
                }
            }
            if let Some(Term::CondBr(V::Inst(c), x, y)) = block.term
                && x != y
            {
                tests[c as usize].push(b);
            }
        }
        let mut apart = vec![false; self.blocks.len()];
        while let Some(i) = work.pop() {
            let mut next = std::mem::take(&mut users[i as usize]);
            for b in std::mem::take(&mut tests[i as usize]) {
                if !std::mem::replace(&mut apart[b], true) {
                    next.extend(self.joined_behind(b, joins[b]));
                }
            }
            for x in next {
                if !std::mem::replace(&mut differs[x as usize], true) {
                    work.push(x);
                }
            }
        }
        apart
    }

    /// Whether `i`'s result can differ between the host waves of a group whatever its operands
    /// are: a thread's or a lane's number, a value counted over lanes, a read of memory a
    /// program may write, and every call with an effect.
    fn of_one_wave(&self, i: u32, effects: &[Effect]) -> bool {
        match &self.insts[i as usize].op {
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.strip_prefix("dx.op.").unwrap_or("");
                name.starts_with("threadId")
                    || name.starts_with("flattenedThreadId")
                    || name.starts_with("wavePrefix")
                    || matches!(name, "waveGetLaneIndex" | "waveIsFirstLane")
                    || match effects[*f as usize] {
                        Effect::Pure | Effect::Lanes => false,
                        Effect::Reads => !args.get(1).is_some_and(|&h| self.read_only_handle_em(h)),
                        Effect::Writes => true,
                    }
            }
            Op::Load(p) => !self.is_tgsm_em(*p) && self.class_em(effects, i) != Effect::Pure,
            Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            _ => false,
        }
    }

    /// Whether a store to `to` puts each half of a console wave's value beside the other's (at
    /// `own + ((lane & 63) >> 5)`), and `from` is one of the two places.
    fn halves_place(&self, to: V, from: V) -> bool {
        let place = |p: V| match p {
            V::Inst(i) => match &self.insts[i as usize].op {
                Op::Gep(_, _, at) => at.last().copied(),
                _ => None,
            },
            _ => None,
        };
        let parts = |v: V, op: Bin| match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Bin(is, a, b) if is == op => Some((a, b)),
                _ => None,
            },
            _ => None,
        };
        let is = |v: V, k: u64| self.int_k(v).is_some_and(|(_, x)| x == k);
        let (Some(to), Some(from)) = (place(to), place(from)) else { return false };
        let Some((own, half)) = parts(to, Bin::Add) else { return false };
        let of_a_half = parts(half, Bin::LShr)
            .is_some_and(|(lane, by)| is(by, 5) && parts(lane, Bin::And).is_some_and(|(_, mask)| is(mask, 63)));
        of_a_half && (from == own || parts(from, Bin::Add).is_some_and(|(a, one)| a == own && is(one, 1)))
    }

    /// The phis whose value can differ between waves because the waves part at `b`, whose ways
    /// meet at `join`: those with different values from its ways, and every one of a loop `b`
    /// leaves.
    fn joined_behind(&self, b: usize, join: usize) -> Vec<u32> {
        let mut region = vec![false; self.blocks.len()];
        let mut stack = successors(self.blocks[b].term).to_vec();
        let mut blocks = Vec::new();
        while let Some(x) = stack.pop() {
            if x != join && !std::mem::replace(&mut region[x], true) {
                blocks.push(x);
                stack.extend(successors(self.blocks[x].term).iter().copied());
            }
        }
        let turns = region[b];
        region[b] = true;
        let blocks = blocks.into_iter().chain((join != usize::MAX).then_some(join));
        let mut found = Vec::new();
        for x in blocks {
            found.extend(self.blocks[x].phis.iter().copied().filter(|&phi| {
                let Op::Phi(from) = &self.insts[phi as usize].op else { return false };
                let mut values = from.iter().filter(|&&(_, p)| turns || region[p]).map(|&(v, _)| v);
                let first = values.next();
                values.any(|v| Some(v) != first)
            }));
        }
        found
    }

    /// The group waits from the start of `from` to the start of each block before `join` and of
    /// `join` itself, where every path to a block has as many. `waits`: those of each block.
    fn waits_before(&self, waits: &[usize], from: usize, join: usize) -> Option<Vec<Option<usize>>> {
        let mut before = vec![None; self.blocks.len()];
        before[from] = Some(0);
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            if b == join {
                continue;
            }
            let after = before[b]? + waits[b];
            for &t in successors(self.blocks[b].term).iter() {
                match before[t] {
                    None => {
                        before[t] = Some(after);
                        stack.push(t);
                    }
                    Some(n) if n != after => return None,
                    Some(_) => {}
                }
            }
        }
        Some(before)
    }

    /// Whether a group wait can follow from the start of block `b` on.
    fn wait_from(&self, waits: &[usize], b: usize) -> bool {
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![b];
        while let Some(b) = stack.pop() {
            if waits[b] != 0 {
                return true;
            }
            if !std::mem::replace(&mut seen[b], true) {
                stack.extend(successors(self.blocks[b].term).iter().copied());
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    /// What the branch of a test program is taken by.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum By {
        /// The thread's number.
        Thread,
        /// The group's number.
        Group,
        /// A lane mask the halves of each console wave hand each other: of threads, of the group.
        ThreadMask,
        GroupMask,
        /// A value joined behind a branch by the thread's number.
        Joined,
    }

    struct Made {
        s: Shader,
        /// The branch, its two ways and where they join.
        blocks: [usize; 4],
    }

    fn waits(s: &mut Shader, b: usize, n: usize) {
        for _ in 0..n {
            let mode = s.m.i32(9);
            s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[mode]);
        }
    }

    /// A program with a branch by `by`, `ways` waits on its two ways and `then` behind them. The
    /// join takes a value from each way and stores it to group memory.
    fn made(by: By, ways: [usize; 2], then: usize) -> Made {
        let mut s = Shader::new(false);
        s.lds_dwords = 16;
        let lds = s.lds();
        let mut at = s.entry;
        let (i32t, zero) = (s.t.i32, s.m.i32(0));
        let thread = s.op(at, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let group = s.op(at, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero]);
        let is_zero = |s: &mut Shader, b: usize, v: V| s.m.cmp(b, pred::EQ, v, zero);
        let cond = match by {
            By::Thread => is_zero(&mut s, at, thread),
            By::Group => is_zero(&mut s, at, group),
            By::ThreadMask | By::GroupMask => {
                let of = is_zero(&mut s, at, if by == By::ThreadMask { thread } else { group });
                let mask = s.m.cast(at, Cast::ZExt, of, i32t);
                let [k1, k5, k6, k8, k63] = [1, 5, 6, 8, 63].map(|k| s.m.i32(k));
                let wave = s.m.bin(at, Bin::LShr, thread, k6);
                let pair = s.m.bin(at, Bin::Shl, wave, k1);
                let own = s.m.bin(at, Bin::Add, k8, pair);
                let lane = s.m.bin(at, Bin::And, thread, k63);
                let half = s.m.bin(at, Bin::LShr, lane, k5);
                let mine = s.m.bin(at, Bin::Add, own, half);
                let mine = s.m.element(at, lds, mine);
                s.m.store(at, mine, mask);
                waits(&mut s, at, 1);
                let other = s.m.bin(at, Bin::Add, own, k1);
                let [low, high] = [own, other].map(|place| {
                    let place = s.m.element(at, lds, place);
                    s.m.load(at, place)
                });
                let both = s.m.bin(at, Bin::Or, low, high);
                is_zero(&mut s, at, both)
            }
            By::Joined => {
                let first = is_zero(&mut s, at, thread);
                let (side, join) = (s.m.new_block(), s.m.new_block());
                s.m.terminate(at, Term::CondBr(first, side, join));
                s.m.terminate(side, Term::Br(join));
                let one = s.m.i32(1);
                let value = s.m.phi(join, i32t);
                s.m.set_phi(value, vec![(zero, at), (one, side)]);
                at = join;
                is_zero(&mut s, at, value)
            }
        };
        let [x, y, join] = [0; 3].map(|_| s.m.new_block());
        s.m.terminate(at, Term::CondBr(cond, x, y));
        for (b, n) in [x, y].into_iter().zip(ways) {
            waits(&mut s, b, n);
            s.m.terminate(b, Term::Br(join));
        }
        let value = s.m.phi(join, i32t);
        s.m.set_phi(value, vec![(thread, x), (group, y)]);
        waits(&mut s, join, then);
        let place = s.m.element(join, lds, zero);
        s.m.store(join, place, value);
        s.m.terminate(join, Term::Ret);
        Made { s, blocks: [at, x, y, join] }
    }

    /// The most and the fewest waits a wave can meet from the program's start to its end, and
    /// those [`Module::even_meetings`] took out of a way.
    fn evened(s: &mut Shader) -> ([usize; 2], usize) {
        let taken = s.m.even_meetings();
        let waits = s.m.waits_of_blocks(s.m.func_ids["dx.op.barrier"]);
        let (rpo, ..) = s.m.analyze();
        let mut from = vec![[0; 2]; s.m.blocks.len()];
        for &b in rpo.iter().rev() {
            let next: Vec<[usize; 2]> = s.m.successors(b).iter().map(|&t| from[t]).collect();
            let most = next.iter().map(|n| n[0]).max().unwrap_or(0);
            let fewest = next.iter().map(|n| n[1]).min().unwrap_or(0);
            from[b] = [most + waits[b], fewest + waits[b]];
        }
        (from[0], taken)
    }

    #[test]
    fn every_wave_goes_to_the_waits_of_the_one_way_that_has_them() {
        for by in [By::Thread, By::ThreadMask, By::Joined] {
            for ways in [[0, 2], [4, 0], [0, 1]] {
                let Made { mut s, blocks: [b, x, y, join] } = made(by, ways, 1);
                let first = usize::from(by == By::ThreadMask);
                let n = ways[0] + ways[1];
                assert_eq!(s.m.waits_apart(), n, "{by:?} {ways:?}");
                assert_eq!(evened(&mut s), ([first + n + 1; 2], n), "{by:?} {ways:?}");
                assert_eq!(s.m.waits_apart(), 0, "{by:?} {ways:?}");
                // The way with the waits starts where it did, and the join has each value from
                // the end of its own way: the other way is taken behind the last wait.
                let (long, short) = if ways[0] == 0 { (y, x) } else { (x, y) };
                let Some(Term::CondBr(cond, to, not)) = s.m.blocks[b].term else { panic!("a branch") };
                assert_eq!(if ways[0] == 0 { not } else { to }, long);
                let Op::Phi(values) = &s.m.insts[s.m.blocks[join].phis[0] as usize].op else { panic!() };
                let end = values[usize::from(ways[0] == 0)].1;
                assert_eq!(values[usize::from(ways[0] != 0)].1, short);
                let (_, preds, _) = s.m.analyze();
                assert!(matches!(s.m.blocks[preds[end][0]].term, Some(Term::CondBr(c, _, _)) if c == cond));
                assert_eq!(preds[end], preds[short], "both ways go on from the last wait");
            }
        }
    }

    /// Nothing says which of two ways' waits belong together.
    #[test]
    fn two_ways_with_waits_are_left_alone() {
        for ways in [[4, 1], [2, 2]] {
            let mut s = made(By::Thread, ways, 1).s;
            assert_eq!(evened(&mut s).1, 0, "{ways:?}");
        }
    }

    #[test]
    fn a_branch_the_whole_group_takes_alike_is_left_alone() {
        for by in [By::Group, By::GroupMask] {
            let mut s = made(by, [0, 2], 1).s;
            let first = usize::from(by == By::GroupMask);
            assert_eq!(evened(&mut s), ([first + 3, first + 1], 0), "{by:?}");
        }
    }

    #[test]
    fn waits_nothing_can_pair_with_are_left_alone() {
        let mut s = made(By::Thread, [0, 2], 0).s;
        assert_eq!(evened(&mut s), ([2, 0], 0));
    }

    /// A way straight to the join (no block of its own), and a branch around it: the inner
    /// one's waits are taken out of it, then out of the way it stands in.
    #[test]
    fn a_way_straight_to_the_join_and_a_branch_around_it() {
        let Made { mut s, blocks: [_, x, y, join] } = made(By::Thread, [0, 0], 1);
        // the way `y`: a branch of its own, over a block of three waits
        let (over, meet) = (s.m.new_block(), s.m.new_block());
        let zero = s.m.i32(0);
        let thread = V::Inst(s.m.blocks[s.entry].body[0]);
        let cond = s.m.cmp(y, pred::NE, thread, zero);
        s.m.terminate(y, Term::CondBr(cond, meet, over));
        waits(&mut s, over, 3);
        s.m.terminate(over, Term::Br(meet));
        let (ty, one) = (s.t.i32, s.m.i32(1));
        let value = s.m.phi(meet, ty);
        s.m.set_phi(value, vec![(zero, y), (one, over)]);
        s.m.terminate(meet, Term::Br(join));
        let phi = s.m.blocks[join].phis[0];
        s.m.insts[phi as usize].op = Op::Phi(vec![(zero, x), (value, meet)]);
        assert_eq!(evened(&mut s), ([4; 2], 6), "three waits, taken out of both ways");
        assert_eq!(s.m.waits_apart(), 0);
        let V::Inst(value) = value else { unreachable!() };
        let Op::Phi(values) = &s.m.insts[value as usize].op else { panic!() };
        assert_eq!([values[0].0, values[1].0], [zero, one]);
    }

    /// A loop with a wait in it that each wave turns by its own count has no number to even.
    #[test]
    fn a_loop_each_wave_turns_by_itself_is_left_alone() {
        let Made { mut s, blocks: [_, x, _, join] } = made(By::Thread, [1, 0], 1);
        let zero = s.m.i32(0);
        let lane = s.op(x, "waveGetLaneIndex", Attr::ReadOnly, s.t.i32, 111, &[]);
        let again = s.m.cmp(x, pred::EQ, lane, zero);
        s.m.terminate(x, Term::CondBr(again, x, join));
        assert_eq!(s.m.even_meetings(), 0);
    }

    /// A static non-returning region is ignored by post-dominators. The
    /// chosen join can consequently have fewer waits than a path that
    /// cannot reach it, or one way may never meet the other.
    #[test]
    fn either_way_with_a_nonreturning_region_is_left_alone() {
        for in_long_way in [true, false] {
            let Made { mut s, blocks: [branch, long, short, join] } = made(By::Thread, [1, 0], 1);
            let arm = if in_long_way { long } else { short };
            let (tail, forever) = (s.m.new_block(), s.m.new_block());
            let thread = V::Inst(s.m.blocks[s.entry].body[0]);
            let zero = s.m.i32(0);
            let cond = s.m.cmp(arm, pred::NE, thread, zero);
            s.m.terminate(arm, Term::CondBr(cond, join, tail));
            if in_long_way {
                // One more wait than the joined path can account for.
                waits(&mut s, tail, 1);
            }
            s.m.terminate(tail, Term::Br(forever));
            s.m.terminate(forever, Term::Br(forever));
            let (rpo, preds, _) = s.m.analyze();
            let joins = s.m.post_dominators_em(&s.m.reached());
            assert_eq!(joins[branch], join, "dead SCC is absent from the reversed exit graph");
            assert!(rpo.contains(&forever));
            let barrier = s.m.func_ids["dx.op.barrier"];
            let count = s.m.waits_of_blocks(barrier);
            let before = s.m.waits_before(&count, arm, join).unwrap();
            assert_eq!(before[join], Some(usize::from(in_long_way)));
            assert_eq!(before[tail], before[join]);
            assert_eq!(before[forever], Some(2 * usize::from(in_long_way)));
            assert!(!all_reach_join(&before, join, &preds));
            let blocks = s.m.blocks.len();
            assert_eq!(s.m.even_meetings(), 0, "nonreturning region must not be split");
            assert_eq!(s.m.blocks.len(), blocks);
            assert_eq!(s.m.waits_of_blocks(barrier), count);
        }
    }

    /// A later part reads what an earlier one made: a number and a truth through a phi at the
    /// wait between them, a field of a result with several where the result is, a view's handle
    /// and an address made again.
    #[test]
    fn a_part_behind_a_wait_has_what_the_parts_before_it_made() {
        use crate::emit::validator::Validator;
        let mut s = Shader::new(false);
        s.threads = Some([256, 1, 1]);
        s.wave_size = Some(32);
        s.lds_dwords = 256;
        let lds = s.lds();
        let e = s.entry;
        let [zero, one, four, k6] = [0, 1, 4, 6].map(|k| s.m.i32(k));
        let thread = s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let wave = s.m.bin(e, Bin::LShr, thread, k6);
        let cond = s.m.cmp(e, pred::EQ, wave, zero);
        let [way, join, yes] = [0; 3].map(|_| s.m.new_block());
        s.m.terminate(e, Term::CondBr(cond, way, join));
        // before the first wait
        let view = s.heap_handle(way, one, false, false, (0x100b, 0));
        let undef_i = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let align4 = s.m.i32(4);
        let rr_i32 = s.m.named_struct(
            "dx.types.ResRet.i32",
            vec![s.t.i32, s.t.i32, s.t.i32, s.t.i32, s.t.i32],
        );
        let read = s.op(
            way,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            rr_i32,
            139,
            &[view, zero, undef_i, mask1, align4],
        );
        let sum = s.m.bin(way, Bin::Add, thread, one);
        let odd = s.m.cmp(way, pred::IUGT, sum, four);
        let place = s.m.element(way, lds, thread);
        s.m.store(way, place, sum);
        waits(&mut s, way, 1);
        // between the two
        let field = s.m.extract(way, read, 0);
        let sum2 = s.m.bin(way, Bin::Add, field, sum);
        s.m.store(way, place, sum2);
        waits(&mut s, way, 1);
        // behind the second, and in a branch there
        let last = s.m.bin(way, Bin::Add, sum, sum2);
        s.m.terminate(way, Term::CondBr(odd, yes, join));
        s.m.store(yes, place, last);
        let offset = s.m.bin(yes, Bin::Shl, thread, four);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let args = [view, offset, undef, sum2, undef, undef, undef, mask, four];
        s.op(yes, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &args);
        s.m.terminate(yes, Term::Br(join));
        let value = s.m.phi(join, s.t.i32);
        s.m.set_phi(value, vec![(zero, e), (sum, way), (sum2, yes)]);
        waits(&mut s, join, 1);
        let place = s.m.element(join, lds, thread);
        s.m.store(join, place, value);
        s.m.terminate(join, Term::Ret);

        assert_eq!(evened(&mut s), ([3; 2], 2));
        assert_eq!(s.m.waits_apart(), 0);
        // Everything read is made on every way to where it is read.
        let (rpo, _, idom) = s.m.analyze();
        let mut home = vec![usize::MAX; s.m.insts.len()];
        for &b in &rpo {
            s.m.blocks[b].phis.iter().chain(&s.m.blocks[b].body).for_each(|&i| home[i as usize] = b);
        }
        let ready = |v: V, b: usize| match v {
            V::Inst(i) => home[i as usize] != usize::MAX && dominates(&idom, home[i as usize], b),
            _ => true,
        };
        for &b in &rpo {
            for &i in &s.m.blocks[b].phis {
                let Op::Phi(values) = &s.m.insts[i as usize].op else { unreachable!() };
                assert!(values.iter().all(|&(v, from)| ready(v, from)), "{values:?}");
            }
            for &i in &s.m.blocks[b].body {
                for_each_operand(&s.m.insts[i as usize].op, |v| assert!(ready(v, b), "{v:?} in {b}"));
            }
        }
        // `sum`, `odd` and the loaded field at the first wait, `sum2` at the second.
        let phis = |i: u32| {
            let at = rpo.iter().find(|&&b| s.m.blocks[b].body.contains(&i)).unwrap();
            s.m.blocks[*at].phis.len()
        };
        let barrier = s.m.func_ids["dx.op.barrier"];
        let all: Vec<u32> = rpo.iter().flat_map(|&b| &s.m.blocks[b].body).copied().filter(|&i| s.m.is_wait(i, barrier)).collect();
        assert_eq!([phis(all[0]), phis(all[1])], [3, 1]);
        match Validator::default_path() {
            Some(path) => Validator::load(Some(&path)).unwrap().validate(&mut s.finish()).unwrap(),
            None => eprintln!("skipped: no DXIL validator installed"),
        }
    }
}
