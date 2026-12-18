//! `LARP_WIDEN_32_GROUPS=1` (strictly OFF by default): a compute program of
//! one-wave (32-thread) groups runs as host groups of two console groups along
//! the highest axis `> 1` (never `x`), only where the module proves every
//! write and id-dependent read is dominated by a uniform `X(d) < B` guard
//! (`20-tequila` `960efe5`, W11D-9a).

use super::{Attr, Bin, Effect, FxHashMap, Module, Op, Term, V, env_switch_opt_in, pred};

/// `LARP_WIDEN_32_GROUPS=1` (default OFF).
pub(crate) fn widen_32_groups() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_switch_opt_in("LARP_WIDEN_32_GROUPS"))
}

thread_local! {
    /// The host group of this thread's last translation, where it widened one.
    pub(crate) static WIDENED: std::cell::Cell<Option<[u32; 3]>> = const { std::cell::Cell::new(None) };
}

const THREAD_ID: u32 = 93;
const GROUP_ID: u32 = 94;
const THREAD_ID_IN_GROUP: u32 = 95;
const FLAT_THREAD_ID: u32 = 96;
const IMAD: u64 = 48;
const UMAD: u64 = 49;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Other,
    Id(u32),
    Shared,
}

fn kind(name: &str) -> Kind {
    let Some(short) = name.strip_prefix("dx.op.") else {
        return Kind::Shared;
    };
    let base = short.split('.').next().unwrap_or("");
    match base {
        "threadId" => Kind::Id(THREAD_ID),
        "groupId" => Kind::Id(GROUP_ID),
        "threadIdInGroup" => Kind::Id(THREAD_ID_IN_GROUP),
        "flattenedThreadIdInGroup" => Kind::Id(FLAT_THREAD_ID),
        _ if base.starts_with("wave") || base.starts_with("quad") || base.starts_with("deriv") => {
            Kind::Shared
        }
        "barrier" | "calculateLOD" | "sample" | "sampleBias" | "sampleCmp" | "sampleCmpBias" => {
            Kind::Shared
        }
        _ => Kind::Other,
    }
}

impl Module {
    fn id_call(&self, kinds: &[Kind], v: V) -> Option<(u32, u64)> {
        let Some(Op::Call(f, args)) = self.op_of(v) else {
            return None;
        };
        let Kind::Id(code) = kinds[*f as usize] else {
            return None;
        };
        let axis = match code {
            FLAT_THREAD_ID => 0,
            _ => self.int_k(*args.get(1)?)?.1,
        };
        Some((code, axis))
    }

    fn is_dispatch_coord(&self, kinds: &[Kind], v: V, d: u64, t: u32) -> bool {
        let group = |v: V| {
            let shift = t.trailing_zeros();
            match self.op_of(v) {
                Some(&Op::Bin(Bin::Shl, g, k)) => {
                    self.int_k(k).is_some_and(|(_, k)| k == u64::from(shift))
                        && self.id_call(kinds, g) == Some((GROUP_ID, d))
                }
                Some(&Op::Bin(Bin::Mul, a, b)) => {
                    let (g, k) = if self.int_k(a).is_some() {
                        (b, a)
                    } else {
                        (a, b)
                    };
                    self.int_k(k).is_some_and(|(_, k)| k == u64::from(t))
                        && self.id_call(kinds, g) == Some((GROUP_ID, d))
                }
                _ => false,
            }
        };
        let local = |v: V| self.id_call(kinds, v) == Some((THREAD_ID_IN_GROUP, d));
        match self.op_of(v) {
            Some(&Op::Bin(Bin::Add | Bin::Or, a, b)) => {
                (group(a) && local(b)) || (group(b) && local(a))
            }
            Some(Op::Call(f, args)) if matches!(kinds[*f as usize], Kind::Other) => {
                if self.funcs[*f as usize].name != "dx.op.tertiary.i32" {
                    return false;
                }
                let &[code, a, b, c] = args.as_slice() else {
                    return false;
                };
                let code = self.int_k(code).map(|(_, k)| k);
                if !matches!(code, Some(IMAD | UMAD)) || !local(c) {
                    return false;
                }
                let (g, k) = if self.int_k(a).is_some() {
                    (b, a)
                } else {
                    (a, b)
                };
                self.int_k(k).is_some_and(|(_, k)| k == u64::from(t))
                    && self.id_call(kinds, g) == Some((GROUP_ID, d))
            }
            _ => self.id_call(kinds, v) == Some((THREAD_ID, d)),
        }
    }

    fn dispatch_uniform(&self, kinds: &[Kind], v: V, depth: u32) -> bool {
        if depth > 24 {
            return false;
        }
        match v {
            V::Const(_) => true,
            V::Inst(i) => match &self.insts[i as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                    self.dispatch_uniform(kinds, *a, depth + 1)
                        && self.dispatch_uniform(kinds, *b, depth + 1)
                }
                Op::Cast(_, a) => self.dispatch_uniform(kinds, *a, depth + 1),
                Op::Select(c, a, b) => [*c, *a, *b]
                    .iter()
                    .all(|&x| self.dispatch_uniform(kinds, x, depth + 1)),
                Op::Extract(agg, _) => match self.op_of(*agg) {
                    Some(Op::Call(f, _)) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        name.starts_with("dx.op.cbufferLoadLegacy.")
                            || name.starts_with("dx.op.getDimensions")
                    }
                    _ => false,
                },
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    self.funcs[*f as usize].attr == Some(Attr::ReadNone)
                        && kinds[*f as usize] == Kind::Other
                        && !name.starts_with("dx.op.createHandle")
                        && !name.starts_with("dx.op.annotateHandle")
                        && args
                            .iter()
                            .all(|&a| self.dispatch_uniform(kinds, a, depth + 1))
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn says_inside(
        &self,
        kinds: &[Kind],
        cond: V,
        taken: bool,
        d: u64,
        t: u32,
        depth: u32,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        let coord = |v: V| self.is_dispatch_coord(kinds, v, d, t);
        let bound = |v: V| self.dispatch_uniform(kinds, v, 0);
        match self.op_of(cond) {
            Some(&Op::Cmp(p, a, b)) => match (p, taken) {
                (pred::IULT | pred::SLT, true) | (pred::IUGE | pred::SGE, false) => {
                    coord(a) && bound(b)
                }
                (pred::IUGT | pred::SGT, true) | (pred::IULE | pred::SLE, false) => {
                    coord(b) && bound(a)
                }
                _ => false,
            },
            Some(&Op::Bin(Bin::And, a, b)) if taken => {
                self.says_inside(kinds, a, true, d, t, depth + 1)
                    || self.says_inside(kinds, b, true, d, t, depth + 1)
            }
            Some(&Op::Bin(Bin::Or, a, b)) if !taken => {
                self.says_inside(kinds, a, false, d, t, depth + 1)
                    || self.says_inside(kinds, b, false, d, t, depth + 1)
            }
            Some(&Op::Bin(Bin::Xor, a, b)) => {
                let one = |v: V| self.int_k(v) == Some((1, 1));
                if one(b) {
                    self.says_inside(kinds, a, !taken, d, t, depth + 1)
                } else if one(a) {
                    self.says_inside(kinds, b, !taken, d, t, depth + 1)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn reads_ids(&self, kinds: &[Kind], v: V, memo: &mut FxHashMap<u32, bool>) -> bool {
        let V::Inst(root) = v else { return false };
        if let Some(&r) = memo.get(&root) {
            return r;
        }
        let mut stack = vec![root];
        let mut seen = vec![root];
        let mut found = false;
        while let Some(i) = stack.pop() {
            if let Some(&r) = memo.get(&i) {
                if r {
                    found = true;
                    break;
                }
                continue;
            }
            let op = &self.insts[i as usize].op;
            if let Op::Call(f, _) = op
                && matches!(kinds[*f as usize], Kind::Id(_))
            {
                found = true;
                break;
            }
            let mut push = |x: V| {
                if let V::Inst(j) = x
                    && !seen.contains(&j)
                {
                    seen.push(j);
                    stack.push(j);
                }
            };
            match op {
                Op::Phi(incoming) => incoming.iter().for_each(|&(x, _)| push(x)),
                _ => super::for_each_operand(op, &mut push),
            }
        }
        if !found {
            for i in seen {
                memo.insert(i, false);
            }
        }
        memo.insert(root, found);
        found
    }

    pub(crate) fn widen_thread_groups(
        &mut self,
        threads: [u32; 3],
        group_base: bool,
    ) -> Option<[u32; 3]> {
        WIDENED.with(|w| w.set(None));
        if threads.iter().product::<u32>() != 32 || group_base || self.blocks.is_empty() {
            return None;
        }
        if self.globals.iter().any(|g| g.space == 3) {
            return None;
        }
        let kinds: Vec<Kind> = self
            .funcs
            .iter()
            .map(|f| if f.body { Kind::Other } else { kind(&f.name) })
            .collect();
        let reached = self.reached();
        let mut ids = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Op::Call(f, _) = &self.insts[i as usize].op {
                    match kinds[*f as usize] {
                        Kind::Shared => return None,
                        Kind::Id(_) => ids.push(i),
                        Kind::Other => {}
                    }
                }
                if let Op::Load(p) | Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) =
                    &self.insts[i as usize].op
                    && self.pointer_space(*p) == Some(3)
                {
                    return None;
                }
            }
        }
        let d = (0..3).rev().find(|&a| threads[a] > 1)?;
        if d == 0 {
            return None;
        }
        let t = threads[d];
        let tree = self.dominator_tree();
        let mut inside = vec![false; self.blocks.len()];
        for &b in &tree.order {
            let Some(Term::CondBr(c, yes, no)) = self.blocks[b].term else {
                continue;
            };
            if yes == no {
                continue;
            }
            for (side, taken) in [(yes, true), (no, false)] {
                if tree.preds[side].len() == 1
                    && tree.preds[side][0] == b
                    && self.says_inside(&kinds, c, taken, d as u64, t, 0)
                {
                    inside[side] = true;
                }
            }
        }
        for &b in &tree.order[1..] {
            if inside[tree.idom[b]] {
                inside[b] = true;
            }
        }
        if !inside.iter().any(|&x| x) {
            return None;
        }
        let effects = self.effects();
        let mut memo = FxHashMap::default();
        for &b in &tree.order {
            if inside[b] {
                continue;
            }
            for &i in &self.blocks[b].body {
                if self.has_effect(&effects, i) {
                    return None;
                }
                let reads = match &self.insts[i as usize].op {
                    Op::Load(_) => true,
                    Op::Call(f, _) => effects[*f as usize] != Effect::Pure,
                    _ => false,
                };
                if reads && self.reads_ids(&kinds, V::Inst(i), &mut memo) {
                    return None;
                }
            }
        }
        let mut host = threads;
        host[d] = 2 * t;
        self.remap_ids(&kinds, &ids, threads, d);
        WIDENED.with(|w| w.set(Some(host)));
        Some(host)
    }

    fn pointer_space(&self, p: V) -> Option<u32> {
        match p {
            V::Global(g) => Some(self.globals[g as usize].space),
            V::Inst(i) => match &self.insts[i as usize].op {
                Op::Gep(_, base, _) => self.pointer_space(*base),
                _ => None,
            },
            _ => None,
        }
    }

    fn remap_ids(&mut self, kinds: &[Kind], ids: &[u32], threads: [u32; 3], d: usize) {
        let e = 0usize;
        let first_new = self.insts.len();
        let i32t = self.int(32);
        let t = threads[d];
        let reads = |code: u32, axis: Option<usize>| {
            ids.iter().any(|&i| {
                self.id_call(kinds, V::Inst(i))
                    .is_some_and(|(c, a)| c == code && axis.is_none_or(|axis| a as usize == axis))
            })
        };
        let (wants_group, wants_local, wants_flat) = (
            reads(GROUP_ID, Some(d)),
            reads(THREAD_ID_IN_GROUP, Some(d)),
            reads(FLAT_THREAD_ID, None),
        );
        let axis_k = |m: &mut Self, a: usize| m.i32(a as u32);
        let console_local = |m: &mut Self, a: usize| {
            let k = axis_k(m, a);
            let host =
                m.emit_dx_op(e, "threadIdInGroup.i32", Attr::ReadNone, i32t, THREAD_ID_IN_GROUP, &[k]);
            if a == d {
                let mask = m.i32(t - 1);
                m.bin(e, Bin::And, host, mask)
            } else {
                host
            }
        };
        let local = (wants_local || wants_flat).then(|| console_local(self, d));
        let group = wants_group.then(|| {
            let k = axis_k(self, d);
            let host_group =
                self.emit_dx_op(e, "groupId.i32", Attr::ReadNone, i32t, GROUP_ID, &[k]);
            let host_local = self.emit_dx_op(
                e,
                "threadIdInGroup.i32",
                Attr::ReadNone,
                i32t,
                THREAD_ID_IN_GROUP,
                &[k],
            );
            let shift = self.i32(t.trailing_zeros());
            let half = self.bin(e, Bin::LShr, host_local, shift);
            let one = self.i32(1);
            let twice = self.bin(e, Bin::Shl, host_group, one);
            self.bin(e, Bin::Or, twice, half)
        });
        let flat = wants_flat.then(|| {
            let cids: Vec<V> = (0..3)
                .map(|a| {
                    if a == d {
                        local.expect("made")
                    } else {
                        console_local(self, a)
                    }
                })
                .collect();
            let (tx, ty) = (self.i32(threads[0]), self.i32(threads[1]));
            let zy = self.bin(e, Bin::Mul, cids[2], ty);
            let row = self.bin(e, Bin::Add, zy, cids[1]);
            let rows = self.bin(e, Bin::Mul, row, tx);
            self.bin(e, Bin::Add, rows, cids[0])
        });
        let body = &mut self.blocks[e].body;
        let new: Vec<u32> = body
            .iter()
            .copied()
            .filter(|&i| i as usize >= first_new)
            .collect();
        body.retain(|&i| (i as usize) < first_new);
        body.splice(0..0, new);
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &i in ids {
            let Some((code, axis)) = self.id_call(kinds, V::Inst(i)) else {
                continue;
            };
            repl[i as usize] = match code {
                GROUP_ID if axis as usize == d => group,
                THREAD_ID_IN_GROUP if axis as usize == d => local,
                FLAT_THREAD_ID => flat,
                _ => None,
            };
        }
        self.rewrite_values(&repl);
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        self.drop_dead();
    }
}
