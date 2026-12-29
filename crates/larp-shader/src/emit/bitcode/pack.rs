//! Multi-group compute wave packing (`WL3-D1.1` / `NS3-7.3`, `LARP_PACK_COMPUTE_GROUPS`).
//!
//! Reference design: pure-Rust `emit/bitcode/pack.rs` (GPL-3.0-or-later,
//! `115-larp-even-better`; strictly zero `eb-shaders/`, zero `.hlsl`, zero
//! `dxc.exe`, zero SM6 `isfinite()`, zero allocas).
//!
//! Packs `K` (`2` or `4`) single-wave (`<= 32` threads, `K * threads % 32 == 0`)
//! title compute groups along `axis` into one host threadgroup (`K * threads`
//! threads) so GPUs limited to 16 concurrent threadgroups per SM can occupy all
//! 32 wave slots. Each packed title group gets its own disjoint LDS slice, and
//! any LDS index not provably `< elements` is clamped to [`NOWHERE`] so OOB
//! accesses never corrupt a neighbor group's shared memory.
//!
//! Runs as the final IR pass before `rust_dxil_finalize` / `Module::write()`.
//! Opt-in via `LARP_PACK_COMPUTE_GROUPS=2|4` (default OFF / `0`) and strictly
//! skipped on AMD Wave64 hosts.
//!
//! Safety invariant (fail-closed): when `fences == false` (the default), any
//! shader containing a threadgroup-sync barrier (`dx.op.barrier(80, mode)` with
//! `mode & 1 != 0`) is refused — both barriers that some threads skip/repeat
//! and top-level sync barriers that inactive tail title groups would skip via
//! the prologue early return.

use std::collections::HashSet;

use super::{Bin, Cast, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred, successors};

pub(crate) type Why = &'static str;

/// Low bits of the [`USER_PACKED_GROUPS`] dword holding the title's group count
/// along the packed axis; bits above carry `log2(groups_per_host_group)`.
pub(crate) const COUNT_BITS: u32 = 28;
/// Maximum group-shared memory of a packed host group, in dwords (32 KiB).
const MOST_SHARED: u32 = 8192;
/// Maximum reachable IR instructions (`phis + body`) allowed for compute wave packing.
/// Keeps small single-wave CS eligible while refusing mega-loop / high-VGPR shaders such as
/// `CS_ShadowRenderTiledCascadesAlphaCB` (`922e1d0ee1e19a85`, ~38 KiB console ISA, 2.66x
/// regression under `LARP_PACK_COMPUTE_GROUPS=2`).
const MAX_PACK_INSTS: usize = 2048;
/// Maximum DFS loop back-edges allowed for compute wave packing.
const MAX_PACK_LOOP_BACKEDGES: usize = 4;
/// Wave size targeted for packed title groups.
const WAVE: u32 = 32;
/// Out-of-bounds LDS element index sentinel (`NOWHERE * 4 = 0xFFFF_FFFC`).
/// Past any host group's shared memory so writes drop cleanly and cannot wrap
/// back into a neighbor group's slice.
pub(crate) const NOWHERE: u32 = 0x3FFF_FFFF;

/// Packing geometry for [`Module::pack_plan`] / [`Module::pack_apply`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Packing {
    /// Title groups packed into one host group (`2` or `4`, power of two).
    pub groups: u32,
    /// Dispatch axis along which packed title groups are adjacent (`0..=2`).
    pub axis: u32,
    /// `log2` stride between packed neighbor groups (`0` = contiguous).
    pub apart: u32,
    /// Original title thread-group dimensions `[x, y, z]`.
    pub threads: [u32; 3],
    /// Opt-in: convert sync barriers on single-wave title groups to non-syncing
    /// memory fences (`mode & !1`, or `8` for `mode == 1`). Default `false`
    /// keeps the pass strictly fail-closed on every `SYNC` barrier.
    pub fences: bool,
}

/// Verified rewrite plan produced by [`Module::pack_plan`] before mutating IR.
#[derive(Debug)]
pub(crate) struct Plan {
    /// Calls returning a thread/group coordinate: `(inst_id, dx_op_code, component)`.
    ids: Vec<(u32, i64, u32)>,
    /// Single-wave barriers converted to non-syncing fences when `p.fences == true`.
    fences: Vec<(u32, u32)>,
    /// Group-shared dword arrays: `(global_id, elements)`.
    shared: Vec<(u32, u32)>,
    /// Title thread count per group (`threads.iter().product()`).
    threads: u32,
    /// Whether `groupId.x` must be loaded separately because `axis != 0` and
    /// the module calls `dx.op.threadId(93, 0)`.
    pub across: bool,
    /// Whether the module contains wave ops requiring explicit `WaveSize(32)`.
    pub waves: bool,
}

impl Plan {
    /// Number of group-shared dword arrays sliced across packed title groups.
    #[allow(dead_code)]
    pub fn shared_arrays(&self) -> usize {
        self.shared.len()
    }
}

/// Compact description of a shader's packing shape exported to the host via
/// `UserData { root: RootType::Other(USER_PACKED_GROUPS), dword: shape.code() }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedShape {
    /// `log2(groups_per_host_group)` (`1` for `2x`, `2` for `4x`).
    pub by: u32,
    /// Dispatch axis packed (`0..=2`).
    pub axis: u32,
    /// `log2` partner spacing (`0` = contiguous).
    pub apart: u32,
}

impl PackedShape {
    pub const fn code(self) -> u32 {
        (self.by & 0xF) | ((self.axis & 0x3) << 4) | ((self.apart & 0xF) << 6)
    }

    pub const fn of(code: u32) -> Option<Self> {
        let by = code & 0xF;
        let axis = (code >> 4) & 0x3;
        let apart = (code >> 6) & 0xF;
        if by == 0 || by > 2 || axis > 2 {
            None
        } else {
            Some(Self { by, axis, apart })
        }
    }

    /// Maximum title groups fitting in one host dispatch capped at `host_max`.
    pub const fn most(self, host_max: u32) -> u32 {
        let groups = 1u32 << self.by;
        let block = 1u32 << self.apart;
        (host_max / (groups * block)) * (groups * block)
    }

    /// Host groups needed for `title_groups` title groups along `axis`.
    pub const fn host_groups(self, title_groups: u32) -> u32 {
        let groups = 1u32 << self.by;
        let block = 1u32 << self.apart;
        let chunk = groups * block;
        let full = title_groups / chunk;
        let rem = title_groups % chunk;
        full * block + if rem > block { block } else { rem }
    }

    /// Encodes `USER_PACKED_GROUPS` word for a dispatch of `groups` title groups.
    pub fn word(self, groups: u32) -> u32 {
        debug_assert!(groups <= PACKED_ONE);
        (self.by << COUNT_BITS) | (groups & PACKED_ONE)
    }
}

/// [`USER_PACKED_GROUPS`] word for running one title group per host group.
pub const PACKED_ONE: u32 = (1 << COUNT_BITS) - 1;

impl Module {
    fn pack_reachable_blocks(&self, start: usize) -> Vec<usize> {
        if start >= self.blocks.len() {
            return Vec::new();
        }
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![start];
        let mut out = Vec::new();
        while let Some(b) = stack.pop() {
            if b >= self.blocks.len() || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            out.push(b);
            for &s in successors(self.blocks[b].term).iter() {
                if s < self.blocks.len() && !seen[s] {
                    stack.push(s);
                }
            }
        }
        out
    }

    fn pack_count_loop_backedges(&self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        // 0 = unvisited, 1 = active DFS stack, 2 = finished.
        let mut state = vec![0u8; self.blocks.len()];
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        state[0] = 1;
        let mut backedges = 0usize;
        while let Some((b, next_idx)) = stack.last_mut() {
            let succs = successors(self.blocks[*b].term);
            if *next_idx >= succs.len() {
                state[*b] = 2;
                stack.pop();
                continue;
            }
            let s = succs[*next_idx];
            *next_idx += 1;
            if s >= self.blocks.len() {
                continue;
            }
            match state[s] {
                1 => backedges += 1,
                0 => {
                    state[s] = 1;
                    stack.push((s, 0));
                }
                _ => {}
            }
        }
        backedges
    }

    fn pack_split_entry(&mut self) -> usize {
        debug_assert!(self.blocks[0].phis.is_empty(), "entry block must have no phis");
        let rest = self.new_block();
        self.blocks[rest].body = std::mem::take(&mut self.blocks[0].body);
        self.blocks[rest].term = self.blocks[0].term.take();
        for blk in &mut self.blocks {
            for &id in &blk.phis {
                if let Op::Phi(inc) = &mut self.insts[id as usize].op {
                    for (_, pred_b) in inc {
                        if *pred_b == 0 {
                            *pred_b = rest;
                        }
                    }
                }
            }
        }
        rest
    }

    /// Checks whether `p` can safely pack this module and builds its [`Plan`].
    pub(crate) fn pack_plan(&self, p: &Packing) -> Result<Plan, Why> {
        let threads: u32 = p
            .threads
            .iter()
            .try_fold(1u32, |acc, &d| acc.checked_mul(d))
            .ok_or("has overflowing thread-group size")?;
        if p.axis > 2 {
            return Err("packs along an invalid axis");
        }
        if !threads.is_power_of_two()
            || threads == 0
            || threads > WAVE
            || !p.groups.is_power_of_two()
            || p.groups < 2
        {
            return Err("has groups of more than a wave");
        }
        if !(threads * p.groups).is_multiple_of(WAVE) {
            return Err("would not fill the waves of a host group");
        }
        if self.blocks.is_empty() || !self.blocks[0].phis.is_empty() {
            return Err("has a malformed entry block");
        }
        if self
            .blocks
            .iter()
            .any(|b| successors(b.term).iter().any(|&s| s == 0))
        {
            return Err("has predecessors to the entry block");
        }

        let one_wave = threads == WAVE;
        let mut waves = false;
        let one_row = p.threads[1] == 1 && p.threads[2] == 1;
        let (mut ids, mut barriers) = (Vec::new(), Vec::new());
        let mut live_insts = 0usize;
        let blocks = self.pack_reachable_blocks(0);
        for &b in &blocks {
            live_insts = live_insts
                .saturating_add(self.blocks[b].phis.len())
                .saturating_add(self.blocks[b].body.len());
            if live_insts > MAX_PACK_INSTS {
                return Err("has too many instructions to pack safely");
            }
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let op = &self.insts[i as usize].op;
                let Op::Call(f, args) = op else { continue };
                let name = self.func_name(*f);
                if !name.starts_with("dx.op.") {
                    return Err("calls a function");
                }
                let k = |n: usize| args.get(n).and_then(|&a| self.int_value(a));
                let code = k(0).ok_or("has an operation without a code")?;
                // Refuse ray-tracing / inline ray-query / BVH intrinsics: packing them blows
                // VGPR occupancy and triggers severe regressions.
                if matches!(code, 157 | 178..=215 | 320)
                    || name.starts_with("dx.op.rayQuery_")
                    || name == "dx.op.allocateRayQuery"
                    || name == "dx.op.traceRay"
                    || name.contains("bvh")
                    || name.contains("Bvh")
                {
                    return Err("uses ray-tracing operations");
                }
                match code {
                    code @ 93..=95 => match k(1) {
                        Some(c @ 0..=2) => ids.push((i, code, c as u32)),
                        _ => return Err("asks for a thread's place by a computed component"),
                    },
                    96 => ids.push((i, 96, 0)),
                    80 => barriers.push((
                        b,
                        i,
                        k(1).ok_or("has a barrier of a computed mode")? as u32,
                    )),
                    // Wave intrinsics (including quad ops): require one title group = one Wave32.
                    110..=121 | 135 | 136 | 165..=167 => {
                        waves = true;
                        if !one_wave {
                            return Err("has wave operations in a group that is not one wave");
                        }
                    }
                    // Quad/derivative ops require 4-thread-wide single-row layout.
                    60 | 61 | 64 | 81 | 83..=86 | 122 | 123 | 222
                        if !(one_row && (one_wave || threads.is_multiple_of(4))) =>
                    {
                        return Err("has quads in a group of several rows");
                    }
                    _ => {}
                }
            }
        }
        if self.pack_count_loop_backedges() > MAX_PACK_LOOP_BACKEDGES {
            return Err("has too many loops to pack safely");
        }
        if !ids
            .iter()
            .any(|id| matches!(id.1, 93 | 94) && id.2 == p.axis)
        {
            return Err("does not read its group's number along the axis");
        }
        let across = p.axis != 0 && ids.iter().any(|id| id.1 == 93 && id.2 == 0);

        let mut fences = Vec::new();
        for (b, i, mode) in barriers {
            if mode & 1 == 0 {
                // Pure memory fence (no threadgroup sync bit): safe across packed groups.
                continue;
            }
            let uniform_once = self.pack_passed_once(&blocks, b);
            if !p.fences {
                return Err(if uniform_once {
                    "has a group-sync barrier that inactive tail groups would skip"
                } else {
                    "has a barrier some groups skip or repeat"
                });
            }
            if !one_wave {
                return Err("has a barrier some groups skip or repeat, and groups that are not one wave");
            }
            fences.push((i, if mode & !1 == 0 { 8 } else { mode & !1 }));
        }

        let mut shared = Vec::new();
        for (g, global) in self.globals.iter().enumerate().filter(|(_, g)| g.space == 3) {
            let TypeDef::Array(elements, of) = self.types[global.ty.0 as usize] else {
                return Err("has group-shared memory of another shape");
            };
            if self.types[of.0 as usize] != TypeDef::Int(32) || global.init.is_some() {
                return Err("has group-shared memory of another shape");
            }
            shared.push((g as u32, elements));
        }
        if shared
            .iter()
            .map(|s| u64::from(s.1))
            .sum::<u64>()
            .saturating_mul(u64::from(p.groups))
            > u64::from(MOST_SHARED)
        {
            return Err("has too much group-shared memory");
        }

        let is_shared = |v: V| matches!(v, V::Global(g) if shared.iter().any(|s| s.0 == g));
        // Scan all blocks (not just reachable) so no dead block keeps a stale GEP array type.
        for blk in &self.blocks {
            for &inst in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[inst as usize].op;
                let invalid = match op {
                    Op::Gep(ty, V::Global(g), at) if is_shared(V::Global(*g)) => {
                        *ty != self.globals[*g as usize].ty
                            || at.len() != 2
                            || self.int_value(at[0]) != Some(0)
                            || self.types[self.type_of(at[1]).0 as usize] != TypeDef::Int(32)
                    }
                    _ => {
                        let mut names = false;
                        for_each_operand(op, |v| names |= is_shared(v));
                        names
                    }
                };
                if invalid {
                    return Err("reaches group-shared memory in another way");
                }
            }
        }

        Ok(Plan {
            ids,
            fences,
            shared,
            threads,
            across,
            waves,
        })
    }

    /// True iff every execution path from entry `0` to `Ret`/unterminated passes
    /// block `b` exactly once (no loop back-edge to `b` and no bypass around `b`).
    fn pack_passed_once(&self, blocks: &[usize], b: usize) -> bool {
        let reach = |from: &[usize], avoid: Option<usize>| {
            let mut seen = vec![false; self.blocks.len()];
            let mut stack: Vec<usize> = from
                .iter()
                .copied()
                .filter(|&n| n < self.blocks.len() && Some(n) != avoid)
                .collect();
            while let Some(at) = stack.pop() {
                if !std::mem::replace(&mut seen[at], true) {
                    for &s in successors(self.blocks[at].term).iter() {
                        if s < self.blocks.len() && Some(s) != avoid && !seen[s] {
                            stack.push(s);
                        }
                    }
                }
            }
            seen
        };
        let again = reach(&successors(self.blocks[b].term), None)[b];
        let bypass = reach(&[0], Some(b));
        !again
            && !blocks.iter().any(|&end| {
                bypass[end] && matches!(self.blocks[end].term, Some(Term::Ret) | None)
            })
    }

    fn pack_unsigned_max(&self, v: V, bits: u32, depth: u32) -> u64 {
        let full = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        if let Some(k) = self.int_value(v) {
            return (k as u64) & full;
        }
        let V::Inst(i) = v else { return full };
        if depth == 0 {
            return full;
        }
        let bound = |x| self.pack_unsigned_max(x, bits, depth - 1);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => {
                let am = bound(*a);
                if am == 0 { 0 } else { am.min(bound(*b)) }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                let possible = |x| match self.int_value(x) {
                    Some(k) => (k as u64) & full,
                    None => u64::MAX.checked_shr(bound(x).leading_zeros()).unwrap_or(0),
                };
                let am = possible(*a);
                if am == full { full } else { am | possible(*b) }
            }
            Op::Bin(Bin::Add, a, b) => bound(*a).saturating_add(bound(*b)).min(full),
            Op::Bin(Bin::Mul, a, b) => bound(*a).saturating_mul(bound(*b)).min(full),
            Op::Bin(Bin::LShr, a, b) => match self.int_value(*b) {
                Some(n) if n >= 0 && (n as u32) < bits => bound(*a) >> (n as u32),
                _ => full,
            },
            Op::Bin(Bin::Shl, a, b) => match self.int_value(*b) {
                Some(n) if n >= 0 && (n as u32) < bits => {
                    let s = n as u32;
                    let am = bound(*a);
                    if am <= full >> s {
                        am << s
                    } else {
                        full & (full << s)
                    }
                }
                _ => full,
            },
            Op::Cast(Cast::ZExt, x) => {
                let from = match self.types[self.type_of(*x).0 as usize] {
                    TypeDef::Int(w) => w,
                    _ => bits,
                };
                self.pack_unsigned_max(*x, from, depth - 1)
            }
            Op::Select(_, a, b) => {
                let am = bound(*a);
                if am == full { full } else { am.max(bound(*b)) }
            }
            Op::Call(f, args)
                if args.len() >= 3
                    && self.int_value(args[0]) == Some(40)
                    && self.func_name(*f).starts_with("dx.op.binary.") =>
            {
                bound(args[1]).min(bound(args[2]))
            }
            Op::Phi(inc) if !inc.is_empty() => inc
                .iter()
                .fold(0u64, |acc, &(x, _)| acc.max(bound(x)))
                .min(full),
            _ => full,
        }
    }

    fn pack_lies_below(&self, v: V, end: u32) -> bool {
        if self.pack_unsigned_max(v, 32, 14) < u64::from(end) {
            return true;
        }
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Select(V::Inst(c), a, b) => {
                let checked = match &self.insts[*c as usize].op {
                    Op::Cmp(pred::IULT, x, most) if *x == *a => self
                        .int_value(*most)
                        .is_some_and(|m| (0..=i64::from(end)).contains(&m)),
                    Op::Cmp(pred::IULE, x, most) if *x == *a => self
                        .int_value(*most)
                        .is_some_and(|m| (0..i64::from(end)).contains(&m)),
                    _ => false,
                };
                (checked || self.pack_lies_below(*a, end)) && self.pack_lies_below(*b, end)
            }
            _ => false,
        }
    }

    fn pack_places_astray(&mut self, shared: &[(u32, u32)], any: V, lane: V) -> HashSet<u32> {
        // Inside a packed 32-lane title group, waveGetLaneIndex is strictly `< 32`.
        let mut lanes = Vec::new();
        for i in 0..self.insts.len() {
            if let Op::Call(f, _) = self.insts[i].op
                && self.func_name(f) == "dx.op.waveGetLaneIndex"
            {
                lanes.push((
                    i,
                    std::mem::replace(&mut self.insts[i].op, Op::Bin(Bin::And, any, lane)),
                ));
            }
        }
        let astray = self
            .insts
            .iter()
            .enumerate()
            .filter_map(|(i, inst)| {
                let Op::Gep(_, V::Global(g), at) = &inst.op else {
                    return None;
                };
                let elements = shared.iter().find(|s| s.0 == *g)?.1;
                (!self.pack_lies_below(at[1], elements)).then_some(i as u32)
            })
            .collect();
        for (i, op) in lanes {
            self.insts[i].op = op;
        }
        astray
    }

    /// Rewrites this module to execute `p.groups` title groups per host group.
    ///
    /// `prologue` must be an unused block whose body defines `[word, flat, host, across]`:
    /// - `word`: `USER_PACKED_GROUPS` root constant
    /// - `flat`: `dx.op.flattenedThreadIdInGroup.i32(96)`
    /// - `host`: `dx.op.groupId.i32(94, p.axis)`
    /// - `across`: `dx.op.groupId.i32(94, 0)` (only used when `plan.across`)
    pub(crate) fn pack_apply(
        &mut self,
        p: &Packing,
        plan: &Plan,
        prologue: usize,
        [word, flat, host, across]: [V; 4],
    ) {
        let out = self.new_block();
        self.blocks[out].term = Some(Term::Ret);
        let rest = self.pack_split_entry();
        self.blocks[0].body = std::mem::take(&mut self.blocks[prologue].body);

        let (each, inside) = (
            self.i32(plan.threads.trailing_zeros()),
            self.i32(plan.threads - 1),
        );
        let sub = self.bin(0, Bin::LShr, flat, each);
        let thread = self.bin(0, Bin::And, flat, inside);
        let (at, count_mask) = (self.i32(COUNT_BITS), self.i32((1 << COUNT_BITS) - 1));
        let shift = self.bin(0, Bin::LShr, word, at);
        let count = self.bin(0, Bin::And, word, count_mask);

        // Compute original title group ID along `p.axis`.
        let group = if p.apart == 0 {
            let first = self.bin(0, Bin::Shl, host, shift);
            self.bin(0, Bin::Add, first, sub)
        } else {
            let (apart, low_mask) = (self.i32(p.apart), self.i32((1 << p.apart) - 1));
            let low = self.bin(0, Bin::And, host, low_mask);
            let high = self.bin(0, Bin::Sub, host, low);
            let first = self.bin(0, Bin::Shl, high, shift);
            let place = self.bin(0, Bin::Shl, sub, apart);
            let first = self.bin(0, Bin::Or, first, low);
            self.bin(0, Bin::Add, first, place)
        };

        // Inactive sub-groups (when `shift == 0` or tail past `count`) exit immediately.
        let past = self.bin(0, Bin::LShr, sub, shift);
        let zero = self.i32(0);
        let place = self.cmp(0, pred::EQ, past, zero);
        let there = self.cmp(0, pred::IULT, group, count);
        let runs = self.bin(0, Bin::And, place, there);

        let [x, y, _] = p.threads;
        let by = |m: &mut Self, v: V, op: Bin, n: u32| match (op, n) {
            (Bin::UDiv, 1) => v,
            (Bin::URem, 1) => m.i32(0),
            (Bin::UDiv, n) if n.is_power_of_two() => {
                let s = m.i32(n.trailing_zeros());
                m.bin(0, Bin::LShr, v, s)
            }
            (_, n) => {
                let mask = m.i32(n - 1);
                m.bin(0, Bin::And, v, mask)
            }
        };
        let in_group = |m: &mut Self, c: u32| match c {
            0 if x == plan.threads => thread,
            0 => by(m, thread, Bin::URem, x),
            1 => {
                let rows = by(m, thread, Bin::UDiv, x);
                if x * y == plan.threads {
                    rows
                } else {
                    by(m, rows, Bin::URem, y)
                }
            }
            _ => by(m, thread, Bin::UDiv, x * y),
        };

        for &(i, code, c) in &plan.ids {
            let new = match (code, c) {
                (94, c) if c == p.axis => group,
                (94, _) => continue,
                (95, _) => in_group(self, c),
                (96, _) => thread,
                // Dispatch-wide threadId(c): host group dimension is 1 along non-packed axes.
                _ => {
                    let first = if c == p.axis {
                        group
                    } else if c == 0 {
                        across
                    } else {
                        let Inst { ty, op } = self.insts[i as usize].clone();
                        self.push(0, ty, op)
                    };
                    let size = self.i32(p.threads[c as usize]);
                    let first = self.bin(0, Bin::Mul, first, size);
                    let own = in_group(self, c);
                    self.bin(0, Bin::Add, first, own)
                }
            };
            self.replace_uses(V::Inst(i), new);
            for blk in &mut self.blocks {
                blk.body.retain(|&at_id| at_id != i);
            }
        }

        for &(i, mode) in &plan.fences {
            let mode_v = self.i32(mode);
            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                args[1] = mode_v;
            }
        }

        let astray = self.pack_places_astray(&plan.shared, flat, inside);
        for &(g, elements) in &plan.shared {
            let n = self.i32(elements);
            let part = self.bin(0, Bin::Mul, sub, n);
            let old = self.globals[g as usize].ty;
            let TypeDef::Array(_, of) = self.types[old.0 as usize] else {
                unreachable!("pack_plan validated LDS array type")
            };
            let ty = self.array(elements * p.groups, of);
            let ptr = self.ptr_in(ty, 3);
            self.globals[g as usize].ty = ty;
            self.globals[g as usize].ptr = ptr;
            for b in 0..self.blocks.len() {
                let mut at = 0;
                while at < self.blocks[b].body.len() {
                    let i = self.blocks[b].body[at] as usize;
                    if let Op::Gep(_, V::Global(of_g), index) = &self.insts[i].op
                        && *of_g == g
                    {
                        let own = index[1];
                        let (int_ty, bit_ty) = (self.type_of(own), self.int(1));
                        let mut before = |m: &mut Self, ty: Ty, op: Op| {
                            let new = m.insts.len() as u32;
                            m.insts.push(Inst { ty, op });
                            m.blocks[b].body.insert(at, new);
                            at += 1;
                            V::Inst(new)
                        };
                        let mut moved = before(self, int_ty, Op::Bin(Bin::Add, own, part));
                        if astray.contains(&(i as u32)) {
                            let in_bounds = before(self, bit_ty, Op::Cmp(pred::IULT, own, n));
                            let nowhere = self.i32(NOWHERE);
                            moved = before(self, int_ty, Op::Select(in_bounds, moved, nowhere));
                        }
                        let Op::Gep(whole, _, index) = &mut self.insts[i].op else {
                            unreachable!()
                        };
                        *whole = ty;
                        index[1] = moved;
                    }
                    at += 1;
                }
            }
        }

        self.blocks[0].term = Some(Term::CondBr(runs, rest, out));
        self.drop_unused_functions();
        self.uniform_solutions = Default::default();
    }

    /// Replaces any existing `createHandleFromBinding` targeting `user_data_reg` in
    /// `USER_DATA_SPACE` (`b0`) with `new_handle` (and drops the duplicate call).
    pub(crate) fn pack_dedup_user_data_handle(&mut self, bind_agg: V, new_handle: V) {
        let mut old_handles = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.func_name(*f) == "dx.op.createHandleFromBinding"
                    && args.get(1) == Some(&bind_agg)
                    && V::Inst(id) != new_handle
                {
                    old_handles.push(id);
                }
            }
        }
        for old in old_handles {
            self.replace_uses(V::Inst(old), new_handle);
            for blk in &mut self.blocks {
                blk.body.retain(|&id| id != old);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Rmw};
    use super::*;

    const PACKING: Packing = Packing {
        groups: 2,
        axis: 0,
        apart: 0,
        threads: [32, 1, 1],
        fences: false,
    };

    fn call(m: &mut Module, block: usize, name: &str, attr: Attr, ret: Ty, args: &[u32]) -> V {
        let i32t = m.int(32);
        let of = m.func_ty(ret, vec![i32t; args.len()]);
        let f = m.function(&format!("dx.op.{name}"), of, Some(attr), false);
        let args = args.iter().map(|&a| m.i32(a)).collect();
        m.call(block, f, args)
    }

    fn dx(m: &mut Module, block: usize, name: &str, args: &[u32]) -> V {
        let i32t = m.int(32);
        call(m, block, name, Attr::ReadNone, i32t, args)
    }

    fn sync(m: &mut Module, block: usize, mode: u32) {
        let void = m.void();
        call(m, block, "barrier", Attr::NoUnwind, void, &[80, mode]);
    }

    fn program(axis: u32) -> (Module, V) {
        let mut m = Module::default();
        let entry = m.new_block();
        let i32t = m.int(32);
        let shared = m.array(64, i32t);
        let shared = m.global("lds", shared, 3);
        let group = dx(&mut m, entry, "groupId.i32", &[94, axis]);
        let place = dx(&mut m, entry, "threadIdInGroup.i32", &[95, 0]);
        let at = m.element(entry, shared, place);
        m.atomic(entry, Rmw::Add, at, group);
        m.terminate(entry, Term::Ret);
        (m, shared)
    }

    fn pack(m: &mut Module, p: &Packing) -> Result<usize, Why> {
        let plan = m.pack_plan(p)?;
        let prologue = m.new_block();
        let word = dx(m, prologue, "waveGetLaneIndex", &[111]);
        let flat = dx(m, prologue, "flattenedThreadIdInGroup.i32", &[96]);
        let host = dx(m, prologue, "groupId.i32", &[94, p.axis]);
        let across = if plan.across {
            dx(m, prologue, "groupId.i32", &[94, 0])
        } else {
            m.i32(0)
        };
        m.pack_apply(p, &plan, prologue, [word, flat, host, across]);
        assert!(m.verify().is_ok(), "{:?}\n{}", m.verify(), m.print_ir());
        Ok(plan.fences.len())
    }

    fn ops(m: &Module) -> Vec<Op> {
        let blocks = m.pack_reachable_blocks(0);
        blocks
            .iter()
            .flat_map(|&b| &m.blocks[b].body)
            .map(|&i| m.insts[i as usize].op.clone())
            .collect()
    }

    #[test]
    fn packed_groups_remap_ids_and_slice_lds() {
        for (axis, apart) in [(0, 0), (0, 1), (1, 0)] {
            let (mut m, shared) = program(axis);
            assert_eq!(pack(&mut m, &Packing { axis, apart, ..PACKING }), Ok(0));
            let V::Global(g) = shared else { unreachable!() };
            assert!(matches!(
                m.types[m.globals[g as usize].ty.0 as usize],
                TypeDef::Array(128, _)
            ));
            let codes: Vec<i64> = ops(&m)
                .iter()
                .filter_map(|op| {
                    if let Op::Call(_, args) = op {
                        m.int_value(args[0])
                    } else {
                        None
                    }
                })
                .collect();
            assert_eq!(codes, [111, 96, 94]);
            assert!(!m.funcs.iter().any(|f| f.name.contains("threadIdInGroup")));
            let Some(Term::CondBr(_, runs, out)) = m.blocks[0].term else {
                panic!("{:?}", m.blocks[0].term);
            };
            assert!(m.blocks[out].body.is_empty() && matches!(m.blocks[out].term, Some(Term::Ret)));
            assert!(
                m.blocks[runs]
                    .body
                    .iter()
                    .any(|&i| matches!(m.insts[i as usize].op, Op::AtomicRmw(..)))
            );
        }
    }

    #[test]
    fn oob_lds_clamps_to_nowhere() {
        let selects = |code: u32, end: Option<u32>| {
            let (mut m, shared) = program(0);
            let mut at = if code == 111 {
                dx(&mut m, 0, "waveGetLaneIndex", &[code])
            } else {
                dx(&mut m, 0, "any", &[code, 0])
            };
            if let Some(end) = end {
                let (end_v, zero) = (m.i32(end), m.i32(0));
                let below = m.cmp(0, pred::IULT, at, end_v);
                at = m.select(0, below, at, zero);
            }
            let at = m.element(0, shared, at);
            let one = m.i32(1);
            m.atomic(0, Rmw::Add, at, one);
            assert_eq!(pack(&mut m, &PACKING), Ok(0));
            ops(&m)
                .iter()
                .filter(|op| {
                    matches!(
                        op,
                        Op::Select(_, moved, nowhere)
                            if m.int_value(*nowhere) == Some(i64::from(NOWHERE))
                                && matches!(moved, V::Inst(_))
                    )
                })
                .count()
        };
        assert_eq!((selects(95, None), selects(111, None), selects(94, None)), (0, 0, 1));
        assert_eq!((selects(94, Some(64)), selects(94, Some(65))), (0, 1));
    }

    #[test]
    fn barrier_nonuniform_and_sync_fail_closed() {
        // Divergent sync barrier + straight-line sync barrier.
        let build = || {
            let (mut m, _) = program(0);
            let (some, join) = (m.new_block(), m.new_block());
            sync(&mut m, 0, 9);
            let place = dx(&mut m, 0, "threadIdInGroup.i32", &[95, 0]);
            let four = m.i32(4);
            let few = m.cmp(0, pred::IULT, place, four);
            m.terminate(0, Term::CondBr(few, some, join));
            sync(&mut m, some, 9);
            m.terminate(some, Term::Br(join));
            m.terminate(join, Term::Ret);
            m
        };
        assert!(pack(&mut build(), &PACKING).is_err());

        // Straight-line sync barrier also fails closed when `fences == false` (tail group safety).
        let (mut straight, _) = program(0);
        sync(&mut straight, 0, 9);
        assert_eq!(
            pack(&mut straight, &PACKING),
            Err("has a group-sync barrier that inactive tail groups would skip")
        );

        // Pure TGSM fence (mode 8, no SYNC bit) is allowed with `fences == false`.
        let (mut pure_fence, _) = program(0);
        sync(&mut pure_fence, 0, 8);
        assert_eq!(pack(&mut pure_fence, &PACKING), Ok(0));

        // Loop barrier fails closed when `fences == false`.
        let (mut looped, _) = program(0);
        let (round, end) = (looped.new_block(), looped.new_block());
        looped.terminate(0, Term::Br(round));
        sync(&mut looped, round, 9);
        let place = dx(&mut looped, round, "threadIdInGroup.i32", &[95, 0]);
        let four = looped.i32(4);
        let again = looped.cmp(round, pred::IULT, place, four);
        looped.terminate(round, Term::CondBr(again, round, end));
        looped.terminate(end, Term::Ret);
        assert_eq!(
            pack(&mut looped, &PACKING),
            Err("has a barrier some groups skip or repeat")
        );

        // Opt-in `fences == true` downgrades single-wave sync barriers to non-syncing fences.
        let mut fenced = build();
        assert_eq!(pack(&mut fenced, &Packing { fences: true, ..PACKING }), Ok(2));
        let modes: Vec<i64> = ops(&fenced)
            .iter()
            .filter_map(|op| match op {
                Op::Call(_, args) if fenced.int_value(args[0]) == Some(80) => fenced.int_value(args[1]),
                _ => None,
            })
            .collect();
        assert_eq!(modes, [8, 8]);
    }

    #[test]
    fn pack_shape_and_refusals() {
        let refused = |change: &dyn Fn(&mut Module), p: Packing| {
            let (mut m, _) = program(0);
            change(&mut m);
            pack(&mut m, &p).is_err()
        };
        let nothing = |_: &mut Module| ();
        assert!(!refused(&nothing, PACKING));
        assert!(!refused(
            &nothing,
            Packing {
                groups: 4,
                threads: [16, 1, 1],
                ..PACKING
            }
        ));
        assert!(refused(
            &nothing,
            Packing {
                threads: [64, 1, 1],
                ..PACKING
            }
        ));
        assert!(refused(
            &nothing,
            Packing {
                groups: 2,
                threads: [8, 1, 1],
                ..PACKING
            }
        ));
        assert!(refused(
            &nothing,
            Packing {
                axis: 1,
                ..PACKING
            }
        ));
        let lane = |m: &mut Module| {
            dx(m, 0, "waveGetLaneIndex", &[111]);
        };
        assert!(!refused(&lane, PACKING));
        assert!(refused(
            &lane,
            Packing {
                groups: 4,
                threads: [16, 1, 1],
                ..PACKING
            }
        ));
        let much = |m: &mut Module| {
            let i32t = m.int(32);
            let array = m.array(MOST_SHARED / 2, i32t);
            m.global("more", array, 3);
        };
        assert!(refused(&much, PACKING));

        let group_of = |word: u32, apart: u32, host: u32, sub: u32| -> Option<u32> {
            let (shift, count) = (word >> COUNT_BITS, word & ((1 << COUNT_BITS) - 1));
            let low = host & ((1 << apart) - 1);
            let group = ((host - low) << shift | low) + (sub << apart);
            (sub >> shift == 0 && group < count).then_some(group)
        };
        for shape in [(1, 0), (1, 1), (2, 0), (2, 1)].map(|(by, apart)| PackedShape {
            by,
            axis: 0,
            apart,
        }) {
            assert_eq!(PackedShape::of(shape.code()), Some(shape));
            for most in [8, 65_535] {
                let most = shape.most(most);
                assert!(most > 0, "{shape:?}");
                for groups in (0..60).chain([57_600, 115_200]) {
                    let mut ran = vec![0u8; groups as usize];
                    let mut base = 0;
                    while base < groups {
                        let part = (groups - base).min(most);
                        for host in 0..shape.host_groups(part) {
                            for sub in 0..1 << shape.by {
                                if let Some(g) = group_of(shape.word(part), shape.apart, host, sub) {
                                    ran[(base + g) as usize] += 1;
                                }
                            }
                        }
                        base += part;
                    }
                    assert!(ran.iter().all(|&n| n == 1), "{shape:?} {groups}");
                }
            }
            for host in 0..50 {
                let ran: Vec<_> = (0..1 << shape.by)
                    .filter_map(|sub| group_of(PACKED_ONE, shape.apart, host, sub))
                    .collect();
                assert_eq!(ran, [host]);
            }
        }
        assert_eq!(PackedShape::of(0), None);
    }

    #[test]
    fn ray_query_and_bvh_ops_refused() {
        for (name, code) in [
            ("traceRay", 157),
            ("allocateRayQuery", 178),
            ("rayQuery_TraceRayInline", 179),
            ("rayQuery_StateScalar.i32", 184),
            ("rayQuery_StateScalar.i32", 208),
            ("rayQuery_StateScalar.i32", 215),
            ("rayQuery_CommittedTriangleObjectPosition.f32", 320),
            ("bvhIntersect", 500),
        ] {
            let (mut m, _) = program(0);
            dx(&mut m, 0, name, &[code]);
            assert_eq!(
                m.pack_plan(&PACKING).err(),
                Some("uses ray-tracing operations"),
                "expected refusal for dx.op.{name} ({code})"
            );
        }
        // Resource handle ops adjacent to the RT opcode range remain eligible.
        for (name, code) in [("annotateHandle", 216), ("createHandleFromBinding", 217)] {
            let (mut m, _) = program(0);
            dx(&mut m, 0, name, &[code]);
            assert!(
                m.pack_plan(&PACKING).is_ok(),
                "unexpected refusal for dx.op.{name} ({code})"
            );
        }
    }

    #[test]
    fn excessive_inst_count_and_loop_heavy_refused() {
        // Clean small 32-thread single-wave CS stays eligible.
        let (mut small, _) = program(0);
        assert_eq!(pack(&mut small, &PACKING), Ok(0));

        // Shader exceeding MAX_PACK_INSTS is refused fail-closed.
        let (mut heavy, _) = program(0);
        let one = heavy.i32(1);
        let mut acc = one;
        while heavy.blocks[0].body.len() <= MAX_PACK_INSTS {
            acc = heavy.bin(0, Bin::Add, acc, one);
        }
        assert_eq!(
            heavy.pack_plan(&PACKING).err(),
            Some("has too many instructions to pack safely")
        );

        // A single small loop remains eligible.
        let (mut one_loop, _) = program(0);
        let lp = one_loop.new_block();
        let exit = one_loop.new_block();
        let cond = one_loop.bool(false);
        one_loop.terminate(0, Term::Br(lp));
        one_loop.terminate(lp, Term::CondBr(cond, lp, exit));
        one_loop.terminate(exit, Term::Ret);
        assert_eq!(pack(&mut one_loop, &PACKING), Ok(0));

        // Shaders exceeding MAX_PACK_LOOP_BACKEDGES are refused fail-closed.
        let (mut many_loops, _) = program(0);
        let cond = many_loops.bool(false);
        let mut cur = 0;
        for _ in 0..=MAX_PACK_LOOP_BACKEDGES {
            let lp = many_loops.new_block();
            let next = many_loops.new_block();
            many_loops.terminate(cur, Term::Br(lp));
            many_loops.terminate(lp, Term::CondBr(cond, lp, next));
            cur = next;
        }
        many_loops.terminate(cur, Term::Ret);
        assert_eq!(
            many_loops.pack_plan(&PACKING).err(),
            Some("has too many loops to pack safely")
        );
    }
}
