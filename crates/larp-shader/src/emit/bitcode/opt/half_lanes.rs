use super::{Bin, Cast, Const, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand};

const LANE_DEPTH: u8 = 8;
const LANE_USE_DEPTH: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Half(V),
    Bits(u16),
    Undef,
    Join(u32, u8),
}

struct LaneSink {
    trunc: u32,
    join: u32,
    lane: u8,
}

struct LanePair {
    join: u32,
    lane: u8,
    inputs: Vec<Option<Lane>>,
    blocked: bool,
}

impl Module {
    fn lane_of(&self, v: V, lane: u8, is_join: &[bool], depth: u8) -> Option<Lane> {
        if let V::Const(c) = v {
            if matches!(self.consts[c as usize].1, Const::Undef) {
                return Some(Lane::Undef);
            }
            let Some((32, k)) = self.int_k(v) else {
                return None;
            };
            return Some(Lane::Bits((k >> (16 * u32::from(lane))) as u16));
        }
        let V::Inst(i) = v else { return None };
        if self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return None;
        }
        if is_join[i as usize] {
            return Some(Lane::Join(i, lane));
        }
        let depth = depth.checked_sub(1)?;
        match self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) if self.int_bits(self.type_of(x)) == Some(16) => {
                if lane == 1 {
                    Some(Lane::Bits(0))
                } else {
                    self.word_of(x, is_join, depth)
                }
            }
            Op::Bin(Bin::And, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (_, Some((32, k))) => (a, k),
                    (Some((32, k)), _) => (b, k),
                    _ => return None,
                };
                match (k >> (16 * u32::from(lane))) & 0xFFFF {
                    0 => Some(Lane::Bits(0)),
                    0xFFFF => self.lane_of(x, lane, is_join, depth),
                    _ => None,
                }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                self.lane_beside_zero(a, b, lane, is_join, depth)
            }
            Op::Bin(Bin::Add, a, b) => {
                let carry_free = lane == 0
                    || [a, b]
                        .into_iter()
                        .any(|x| self.lane_of(x, 0, is_join, depth) == Some(Lane::Bits(0)));
                if carry_free {
                    self.lane_beside_zero(a, b, lane, is_join, depth)
                } else {
                    None
                }
            }
            Op::Bin(Bin::Shl, x, s) if self.int_k(s) == Some((32, 16)) => {
                if lane == 0 {
                    Some(Lane::Bits(0))
                } else {
                    self.lane_of(x, 0, is_join, depth)
                }
            }
            Op::Bin(Bin::LShr, x, s) if self.int_k(s) == Some((32, 16)) => {
                if lane == 1 {
                    Some(Lane::Bits(0))
                } else {
                    self.lane_of(x, 1, is_join, depth)
                }
            }
            _ => None,
        }
    }

    fn word_of(&self, x: V, is_join: &[bool], depth: u8) -> Option<Lane> {
        if let Some((16, k)) = self.int_k(x) {
            return Some(Lane::Bits(k as u16));
        }
        let V::Inst(i) = x else { return None };
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, h)
                if matches!(self.types[self.type_of(h).0 as usize], TypeDef::Half) =>
            {
                Some(Lane::Half(h))
            }
            Op::Cast(Cast::Trunc, y) => self.lane_of(y, 0, is_join, depth),
            _ => None,
        }
    }

    fn lane_beside_zero(&self, a: V, b: V, lane: u8, is_join: &[bool], depth: u8) -> Option<Lane> {
        let zero = Some(Lane::Bits(0));
        let la = self.lane_of(a, lane, is_join, depth);
        if la == zero {
            return self.lane_of(b, lane, is_join, depth);
        }
        if self.lane_of(b, lane, is_join, depth) == zero {
            la
        } else {
            None
        }
    }

    fn join_inputs(&self, join: u32) -> Vec<V> {
        match &self.insts[join as usize].op {
            Op::Phi(incoming) => incoming.iter().map(|&(v, _)| v).collect(),
            &Op::Select(_, t, f) => vec![t, f],
            _ => unreachable!(),
        }
    }

    fn is_lane_plumbing(&self, i: u32) -> bool {
        let inst = &self.insts[i as usize];
        self.int_bits(inst.ty) == Some(32)
            && matches!(
                inst.op,
                Op::Bin(
                    Bin::And | Bin::Or | Bin::Xor | Bin::Add | Bin::Shl | Bin::LShr,
                    ..
                )
            )
    }

    fn is_word_trunc(&self, i: u32, i16t: Ty) -> bool {
        let inst = &self.insts[i as usize];
        inst.ty == i16t && matches!(inst.op, Op::Cast(Cast::Trunc, _))
    }

    fn join_dies(&self, join: u32, users: &[Vec<u32>], folded: &[bool], i16t: Ty) -> bool {
        users[join as usize].iter().all(|&u| {
            if folded[u as usize] || self.is_word_trunc(u, i16t) {
                return true;
            }
            if let Op::Bin(Bin::LShr, V::Inst(x), s) = self.insts[u as usize].op
                && x == join
                && self.int_k(s) == Some((32, 16))
                && users[u as usize]
                    .iter()
                    .all(|&t| self.is_word_trunc(t, i16t))
            {
                return true;
            }
            self.plumbing_dies(u, users, folded, LANE_USE_DEPTH)
        })
    }

    fn plumbing_dies(&self, i: u32, users: &[Vec<u32>], folded: &[bool], depth: u8) -> bool {
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        self.is_lane_plumbing(i)
            && users[i as usize]
                .iter()
                .all(|&u| folded[u as usize] || self.plumbing_dies(u, users, folded, depth))
    }

    fn feeds_half(&self, trunc: u32, users: &[Vec<u32>], half: Ty) -> bool {
        users[trunc as usize].iter().any(|&u| {
            let inst = &self.insts[u as usize];
            inst.ty == half && matches!(inst.op, Op::Cast(Cast::Bitcast, _))
        })
    }

    pub(super) fn split_f16x2_joins(&mut self) -> bool {
        let find = |t: TypeDef| {
            self.types
                .iter()
                .position(|x| *x == t)
                .map(|i| Ty(i as u32))
        };
        let (Some(half), Some(i16t), Some(i32t)) = (
            find(TypeDef::Half),
            find(TypeDef::Int(16)),
            find(TypeDef::Int(32)),
        ) else {
            return false;
        };
        let n = self.insts.len();
        let mut home = vec![None; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = Some(b);
            }
        }
        if !(0..n).any(|i| home[i].is_some() && self.insts[i].ty == half) {
            return false;
        }
        let is_join: Vec<bool> = (0..n)
            .map(|i| {
                home[i].is_some()
                    && self.insts[i].ty == i32t
                    && matches!(self.insts[i].op, Op::Phi(_) | Op::Select(..))
            })
            .collect();
        let mut users = vec![Vec::new(); n];
        for blk in &self.blocks {
            for &u in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[u as usize].op, |v| {
                    if let V::Inst(d) = v {
                        users[d as usize].push(u);
                    }
                });
            }
        }
        let mut extracts = Vec::new();
        for blk in &self.blocks {
            for &t in &blk.body {
                if !self.is_word_trunc(t, i16t) {
                    continue;
                }
                let Op::Cast(Cast::Trunc, V::Inst(x)) = self.insts[t as usize].op else {
                    continue;
                };
                if is_join[x as usize] {
                    extracts.push(LaneSink {
                        trunc: t,
                        join: x,
                        lane: 0,
                    });
                } else if let Op::Bin(Bin::LShr, V::Inst(j), s) = self.insts[x as usize].op
                    && self.int_k(s) == Some((32, 16))
                    && is_join[j as usize]
                {
                    extracts.push(LaneSink {
                        trunc: t,
                        join: j,
                        lane: 1,
                    });
                }
            }
        }
        let mut slot = vec![[None::<usize>; 2]; n];
        let mut pairs: Vec<LanePair> = Vec::new();
        let mut stack: Vec<(u32, u8)> = extracts
            .iter()
            .filter(|s| self.feeds_half(s.trunc, &users, half))
            .map(|s| (s.join, s.lane))
            .collect();
        while !stack.is_empty() {
            while let Some((join, lane)) = stack.pop() {
                if slot[join as usize][usize::from(lane)].is_some() {
                    continue;
                }
                let inputs: Vec<Option<Lane>> = self
                    .join_inputs(join)
                    .into_iter()
                    .map(|v| self.lane_of(v, lane, &is_join, LANE_DEPTH))
                    .collect();
                for l in inputs.iter().flatten() {
                    if let Lane::Join(q, ql) = *l
                        && slot[q as usize][usize::from(ql)].is_none()
                    {
                        stack.push((q, ql));
                    }
                }
                let blocked = inputs.iter().any(Option::is_none);
                slot[join as usize][usize::from(lane)] = Some(pairs.len());
                pairs.push(LanePair {
                    join,
                    lane,
                    inputs,
                    blocked,
                });
            }
            stack = extracts
                .iter()
                .filter(|s| {
                    let lanes = slot[s.join as usize];
                    lanes.iter().any(Option::is_some) && lanes[usize::from(s.lane)].is_none()
                })
                .map(|s| (s.join, s.lane))
                .collect();
        }
        if pairs.is_empty() {
            return false;
        }
        let mut folded = vec![false; n];
        loop {
            let mut changed = false;
            for p in 0..pairs.len() {
                if pairs[p].blocked {
                    continue;
                }
                let needs_blocked = pairs[p].inputs.iter().flatten().any(|l| match *l {
                    Lane::Join(q, ql) => {
                        slot[q as usize][usize::from(ql)].is_some_and(|d| pairs[d].blocked)
                    }
                    _ => false,
                });
                let sibling_blocked = slot[pairs[p].join as usize]
                    .iter()
                    .flatten()
                    .any(|&s| pairs[s].blocked);
                if needs_blocked || sibling_blocked {
                    pairs[p].blocked = true;
                    changed = true;
                }
            }
            for (j, f) in folded.iter_mut().enumerate() {
                *f = slot[j].iter().any(Option::is_some)
                    && slot[j].iter().flatten().all(|&p| !pairs[p].blocked);
            }
            for j in 0..n {
                if folded[j] && !self.join_dies(j as u32, &users, &folded, i16t) {
                    for p in slot[j].into_iter().flatten() {
                        pairs[p].blocked = true;
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if !extracts.iter().any(|s| folded[s.join as usize]) {
            return false;
        }
        let mut twin = vec![[None::<u32>; 2]; n];
        for p in pairs.iter().filter(|p| folded[p.join as usize]) {
            let id = self.insts.len() as u32;
            let b = home[p.join as usize].expect("a placed join");
            let (op, list) = match self.insts[p.join as usize].op {
                Op::Phi(_) => (Op::Phi(Vec::new()), &mut self.blocks[b].phis),
                Op::Select(c, ..) => (
                    Op::Select(c, V::Inst(id), V::Inst(id)),
                    &mut self.blocks[b].body,
                ),
                _ => unreachable!(),
            };
            let at = list
                .iter()
                .position(|&x| x == p.join)
                .expect("a join in its block");
            list.insert(at + 1, id);
            self.insts.push(Inst { ty: half, op });
            twin[p.join as usize][usize::from(p.lane)] = Some(id);
        }
        for p in pairs.iter().filter(|p| folded[p.join as usize]) {
            let lanes: Vec<V> = p
                .inputs
                .iter()
                .map(|l| match l.expect("an unblocked lane") {
                    Lane::Half(h) => h,
                    Lane::Bits(bits) => self.f16(bits),
                    Lane::Undef => self.undef(half),
                    Lane::Join(q, ql) => {
                        V::Inst(twin[q as usize][usize::from(ql)].expect("a folded twin"))
                    }
                })
                .collect();
            let op = match &self.insts[p.join as usize].op {
                Op::Phi(incoming) => Op::Phi(
                    incoming
                        .iter()
                        .zip(&lanes)
                        .map(|(&(_, b), &v)| (v, b))
                        .collect(),
                ),
                &Op::Select(c, ..) => Op::Select(c, lanes[0], lanes[1]),
                _ => unreachable!(),
            };
            let id = twin[p.join as usize][usize::from(p.lane)].expect("a folded twin");
            self.insts[id as usize].op = op;
        }
        for s in extracts.iter().filter(|s| folded[s.join as usize]) {
            let id = twin[s.join as usize][usize::from(s.lane)].expect("a folded twin");
            self.insts[s.trunc as usize].op = Op::Cast(Cast::Bitcast, V::Inst(id));
        }
        true
    }

    /// Epoch-3 Lever #4 (`57-larp-more-better` `W9D+-2`): Retypes connected components of
    /// `i32` `Op::Phi` and `Op::Select` whose inputs are low-16-bit half patterns
    /// (`zext(bitcast(h: half to i16) to i32)` or `u16` constants/undef) and whose external
    /// uses unpack back to `half` via `trunc(v to i16)` (optionally after `and(v, 0xFFFF)`).
    pub(super) fn retype_half_joins(&mut self) -> bool {
        let Some(half_ty) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Half)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(i16t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(16))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let joins: Vec<u32> = self
            .blocks
            .iter()
            .flat_map(|b| b.phis.iter().chain(&b.body).copied())
            .filter(|&i| {
                let inst = &self.insts[i as usize];
                inst.ty == i32t && matches!(inst.op, Op::Phi(_) | Op::Select(..))
            })
            .collect();
        if joins.is_empty() {
            return false;
        }
        let mut index = vec![None; self.insts.len()];
        for (n, &i) in joins.iter().enumerate() {
            index[i as usize] = Some(n);
        }
        let join_index = |v: V| match v {
            V::Inst(i) => index[i as usize],
            _ => None,
        };
        let extract_half_in = |v: V| -> Option<V> {
            let V::Inst(zi) = v else { return None };
            let Op::Cast(Cast::ZExt, bits_v) = self.insts[zi as usize].op else {
                return None;
            };
            let V::Inst(bi) = bits_v else { return None };
            let Op::Cast(Cast::Bitcast, h_v) = self.insts[bi as usize].op else {
                return None;
            };
            (self.type_of(h_v) == half_ty).then_some(h_v)
        };
        let mut neighbors = vec![Vec::new(); joins.len()];
        let mut blocked = vec![false; joins.len()];
        for (n, &i) in joins.iter().enumerate() {
            let mut input = |v: V| {
                if let Some(m) = join_index(v) {
                    if n != m {
                        neighbors[n].push(m);
                        neighbors[m].push(n);
                    }
                } else if matches!(
                    v,
                    V::Const(ci)
                        if matches!(self.consts[ci as usize].1, Const::Undef)
                            || matches!(self.consts[ci as usize].1, Const::Int(k) if (k & !0xFFFF) == 0)
                ) {
                    // Constant u16 bits or undef convert losslessly to half.
                } else if extract_half_in(v).is_some() {
                    // Already `zext(bitcast(h: half -> i16) -> i32)`.
                } else {
                    blocked[n] = true;
                }
            };
            match &self.insts[i as usize].op {
                Op::Phi(incoming) => incoming.iter().for_each(|&(v, _)| input(v)),
                &Op::Select(_, a, b) => {
                    input(a);
                    input(b);
                }
                _ => unreachable!(),
            }
        }
        let mut trunc_casts: Vec<(u32, usize)> = Vec::new();
        let mut and_set = vec![None; self.insts.len()];
        for b in &self.blocks {
            for &i in &b.body {
                let inst = &self.insts[i as usize];
                if let Op::Bin(Bin::And, a, b_op) = inst.op
                    && inst.ty == i32t
                {
                    if self.int_k(b_op) == Some((32, 0xFFFF))
                        && let Some(n) = join_index(a)
                    {
                        and_set[i as usize] = Some(n);
                    } else if self.int_k(a) == Some((32, 0xFFFF))
                        && let Some(n) = join_index(b_op)
                    {
                        and_set[i as usize] = Some(n);
                    }
                }
            }
        }
        let mut block_use = |v: V| {
            if let Some(n) = join_index(v) {
                blocked[n] = true;
            }
            if let V::Inst(ai) = v
                && let Some(n) = and_set[ai as usize]
            {
                blocked[n] = true;
            }
        };
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                let inst = &self.insts[i as usize];
                if let Op::Cast(Cast::Trunc, v) = inst.op
                    && inst.ty == i16t
                {
                    if let Some(n) = join_index(v) {
                        trunc_casts.push((i, n));
                        continue;
                    }
                    if let V::Inst(ai) = v
                        && let Some(n) = and_set[ai as usize]
                    {
                        trunc_casts.push((i, n));
                        continue;
                    }
                }
                if and_set[i as usize].is_some() {
                    continue;
                }
                if index[i as usize].is_none() {
                    for_each_operand(&inst.op, &mut block_use);
                } else {
                    for_each_operand(&inst.op, |v| {
                        if let V::Inst(ai) = v
                            && and_set[ai as usize].is_some()
                        {
                            block_use(v);
                        }
                    });
                    if let Op::Select(c, _, _) = inst.op {
                        block_use(c);
                    }
                }
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                block_use(c);
            }
        }
        let mut seen = vec![false; joins.len()];
        let mut retype = vec![false; joins.len()];
        let mut any = false;
        for start in 0..joins.len() {
            if seen[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut stack = vec![start];
            seen[start] = true;
            let mut ok = true;
            while let Some(u) = stack.pop() {
                comp.push(u);
                if blocked[u] {
                    ok = false;
                }
                for &w in &neighbors[u] {
                    if !seen[w] {
                        seen[w] = true;
                        stack.push(w);
                    }
                }
            }
            if ok && comp.iter().any(|&u| trunc_casts.iter().any(|&(_, n)| n == u)) {
                for u in comp {
                    retype[u] = true;
                    any = true;
                }
            }
        }
        if !any {
            return false;
        }
        let convert_in = |m: &mut Self, v: V| -> V {
            if let Some(m_idx) = match v {
                V::Inst(id) => index[id as usize],
                _ => None,
            } && retype[m_idx]
            {
                return v;
            }
            if let V::Const(ci) = v {
                return match m.consts[ci as usize].1 {
                    Const::Undef => m.undef(half_ty),
                    Const::Int(k) => m.f16((k & 0xFFFF) as u16),
                    _ => unreachable!(),
                };
            }
            let V::Inst(zi) = v else { unreachable!() };
            let Op::Cast(Cast::ZExt, V::Inst(bi)) = m.insts[zi as usize].op else {
                unreachable!()
            };
            let Op::Cast(Cast::Bitcast, h_v) = m.insts[bi as usize].op else {
                unreachable!()
            };
            h_v
        };
        for (n, &i) in joins.iter().enumerate() {
            if !retype[n] {
                continue;
            }
            self.insts[i as usize].ty = half_ty;
            match self.insts[i as usize].op.clone() {
                Op::Phi(inc) => {
                    let new_inc: Vec<(V, usize)> = inc
                        .into_iter()
                        .map(|(v, b)| (convert_in(self, v), b))
                        .collect();
                    self.insts[i as usize].op = Op::Phi(new_inc);
                }
                Op::Select(c, a, b) => {
                    let na = convert_in(self, a);
                    let nb = convert_in(self, b);
                    self.insts[i as usize].op = Op::Select(c, na, nb);
                }
                _ => unreachable!(),
            }
        }
        for (ti, n) in trunc_casts {
            if retype[n] {
                let join_v = V::Inst(joins[n]);
                self.insts[ti as usize].op = Op::Cast(Cast::Bitcast, join_v);
            }
        }
        for block in &mut self.blocks {
            block
                .body
                .retain(|&i| !and_set[i as usize].is_some_and(|n| retype[n]));
        }
        true
    }
}
