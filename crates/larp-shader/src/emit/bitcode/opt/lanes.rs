//! Opt-in cross-lane quad/wave read deduplication (strictly OFF by default):
//! - `LARP_DEDUP_QUAD_LANES=1`: dominator-tree scoped reuse of fixed-lane reads
//!   (`quadReadLaneAt`, `quadOp`, `waveReadLaneAt`) when every natural loop holding
//!   the earlier read also holds the later read (`20-tequila` `960efe5`, W11D-9a).
//! - `LARP_DEDUP_WAVE_READS=1`: strictly intra-block reuse of identical quad/wave
//!   reads including `waveReadLaneFirst` (`41-allan` `1a7f3cc`, W11D-9a).
//!
//! Both passes use a fixed-size inline key (no `Vec<V>` heap clones) and reset
//! active tables at `dx.op.discard` and `dx.op.barrier` boundaries.

use super::{FxHashMap, Module, Op, Term, V, env_switch_opt_in, map_operands, resolve};

/// `LARP_DEDUP_QUAD_LANES=1` (default OFF).
pub(crate) fn dedup_quad_lanes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_switch_opt_in("LARP_DEDUP_QUAD_LANES"))
}

/// `LARP_DEDUP_WAVE_READS=1` (default OFF).
pub(crate) fn dedup_wave_reads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_switch_opt_in("LARP_DEDUP_WAVE_READS"))
}

thread_local! {
    /// Reads removed in this thread's last translation (`crate::emit::lane_reads_deduped`).
    pub(crate) static DEDUPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Inline call key (all quad/wave lane-read intrinsics take `<= 4` operands).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct LaneKey {
    func: u32,
    len: u8,
    args: [V; 4],
}

impl LaneKey {
    fn from_args(func: u32, args: &[V], repl: &[Option<V>]) -> Option<Self> {
        if args.len() > 4 {
            return None;
        }
        let mut buf = [V::Const(0); 4];
        for (dst, &src) in buf.iter_mut().zip(args) {
            *dst = resolve(repl, src);
        }
        Some(Self {
            func,
            len: args.len() as u8,
            args: buf,
        })
    }
}

fn fixed_lane_read(name: &str) -> bool {
    let Some(short) = name.strip_prefix("dx.op.") else {
        return false;
    };
    let base = short.split('.').next().unwrap_or("");
    matches!(base, "quadReadLaneAt" | "quadOp" | "waveReadLaneAt")
}

fn local_lane_read(name: &str) -> bool {
    let Some(short) = name.strip_prefix("dx.op.") else {
        return false;
    };
    let base = short.split('.').next().unwrap_or("");
    matches!(
        base,
        "quadReadLaneAt" | "quadOp" | "waveReadLaneAt" | "waveReadLaneFirst"
    )
}

fn is_segment_cut(name: &str) -> bool {
    matches!(name, "dx.op.discard" | "dx.op.barrier")
}

impl Module {
    /// Each natural loop's header, for each block it holds.
    fn loops_of(&self, tree: &super::Tree) -> Vec<Vec<usize>> {
        let n = self.blocks.len();
        let mut loops = vec![Vec::new(); n];
        let mut seen = vec![usize::MAX; n];
        for &header in &tree.order {
            let tails: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| tree.dominates(header, p))
                .collect();
            if tails.is_empty() {
                continue;
            }
            let mut work = vec![header];
            seen[header] = header;
            for t in tails {
                if seen[t] != header {
                    seen[t] = header;
                    work.push(t);
                }
            }
            while let Some(b) = work.pop() {
                loops[b].push(header);
                if b == header {
                    continue;
                }
                for &p in &tree.preds[b] {
                    if seen[p] != header {
                        seen[p] = header;
                        work.push(p);
                    }
                }
            }
        }
        loops
    }

    /// Dominator-scoped reuse of fixed-lane reads, reset at `discard`/`barrier`.
    pub(super) fn dedup_lane_reads(&mut self) -> u32 {
        if self.blocks.is_empty() {
            return 0;
        }
        let reads: Vec<bool> = self.funcs.iter().map(|f| fixed_lane_read(&f.name)).collect();
        if !reads.iter().any(|&r| r) {
            return 0;
        }
        let cuts: Vec<bool> = self.funcs.iter().map(|f| is_segment_cut(&f.name)).collect();
        let tree = self.dominator_tree();
        let loops = self.loops_of(&tree);
        let within = |d: usize, u: usize| loops[d].iter().all(|h| loops[u].contains(h));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut table: FxHashMap<LaneKey, (u32, usize)> = FxHashMap::default();
        let mut undo: Vec<(LaneKey, Option<(u32, usize)>)> = Vec::new();
        let mut stack: Vec<(usize, usize, bool)> = vec![(0, 0, false)];
        let mut removed = 0u32;
        while let Some(top) = stack.last_mut() {
            let (b, _, walked) = *top;
            if walked {
                let (_, mark, _) = stack.pop().expect("top");
                while undo.len() > mark {
                    let (key, old) = undo.pop().expect("above the mark");
                    match old {
                        Some(o) => table.insert(key, o),
                        None => table.remove(&key),
                    };
                }
                continue;
            }
            top.2 = true;
            top.1 = undo.len();
            for &i in &self.blocks[b].body {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                if cuts[*f as usize] {
                    if !table.is_empty() {
                        for (k, v) in table.drain() {
                            undo.push((k, Some(v)));
                        }
                    }
                    continue;
                }
                if !reads[*f as usize] {
                    continue;
                }
                let Some(key) = LaneKey::from_args(*f, args, &repl) else {
                    continue;
                };
                match table.get(&key) {
                    Some(&(d, db)) if within(db, b) => {
                        repl[i as usize] = Some(V::Inst(d));
                        removed += 1;
                    }
                    old => {
                        let old = old.copied();
                        table.insert(key, (i, b));
                        undo.push((key, old));
                    }
                }
            }
            for &c in tree.children[b].iter().rev() {
                stack.push((c, 0, false));
            }
        }
        if removed > 0 {
            self.rewrite_values(&repl);
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
            }
        }
        DEDUPED.with(|n| n.set(n.get() + removed));
        removed
    }

    /// Intra-block deduplication of identical quad/wave reads (including `waveReadLaneFirst`),
    /// reset at `discard` and `barrier` (`41-allan` `1a7f3cc`, W11D-9a).
    pub(super) fn dedup_quad_and_wave_reads(&mut self) -> bool {
        let lane_read_func: Vec<bool> =
            self.funcs.iter().map(|f| local_lane_read(&f.name)).collect();
        if !lane_read_func.iter().any(|&b| b) {
            return false;
        }
        let segment_cut_func: Vec<bool> =
            self.funcs.iter().map(|f| is_segment_cut(&f.name)).collect();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut removed = 0u32;
        let mut seen: FxHashMap<LaneKey, V> = FxHashMap::default();
        for b in 0..self.blocks.len() {
            seen.clear();
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = Vec::with_capacity(body.len());
            for id in body {
                map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                if let Op::Call(f, args) = &self.insts[id as usize].op {
                    let fi = *f as usize;
                    if segment_cut_func.get(fi).copied().unwrap_or(false) {
                        seen.clear();
                        keep.push(id);
                        continue;
                    }
                    if lane_read_func.get(fi).copied().unwrap_or(false)
                        && let Some(key) = LaneKey::from_args(*f, args, &repl)
                    {
                        if let Some(&prev) = seen.get(&key) {
                            repl[id as usize] = Some(prev);
                            removed += 1;
                            continue;
                        }
                        seen.insert(key, V::Inst(id));
                    }
                }
                keep.push(id);
            }
            self.blocks[b].body = keep;
        }
        if removed > 0 {
            let (blocks, insts) = (&mut self.blocks, &mut self.insts);
            for blk in blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            DEDUPED.with(|n| n.set(n.get() + removed));
            true
        } else {
            false
        }
    }
}
