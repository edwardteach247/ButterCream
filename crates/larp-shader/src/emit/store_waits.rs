//! The console's waits for stores that stand alone (`LARP_STORE_WAITS`).
//!
//! `s_waitcnt_vscnt null, 0` holds a console wave until the memory has all it stored. The IR
//! leaves waits out ([`crate::ir::DROPPED`]), and beside an `s_barrier` nothing is lost: the
//! group's barrier orders the views too ([`super::Fixed`]'s `uav_regions`). But a group that is one console
//! wave needs no barrier on the console, whose lanes run in step, and there this wait is all
//! that stands between a store and another lane's read of it. Without it a host may read
//! before the store or keep the store in a cache, and where the console wave runs as two host
//! waves one half can be steps ahead of the other. A program that adds up the slices of a
//! histogram in five steps, each from what other lanes stored in the step before, is made so.
//!
//! Such a wait becomes a barrier: the whole group's, with its views ordered, where every
//! thread passes, and a fence of the views alone elsewhere (a barrier some thread never
//! reaches is undefined). Only between a store to a view and a later access of one.

use super::{Parts, branch_regions};
use crate::gfx10::{self, Fields, Instruction};
use crate::ir::{Inst, Program};
use crate::native::{HwStage, StageIo};
use crate::structure::{LaneExit, Structured};
use std::collections::HashMap;

/// Scheduling hints, performance counters and tracing ignored by `crate::ir`
/// (mirrored locally so `ir.rs` stays untouched outside our allowlist).
const DROPPED: &[&str] = &[
    "s_nop",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_depctr",
    "s_wait_idle",
    "s_inst_prefetch",
    "s_clause",
    "s_setprio",
    "s_sleep",
    "s_ttracedata",
    "s_ttracedata_imm",
    "s_incperflevel",
    "s_decperflevel",
    "v_nop",
    "v_pipeflush",
    "v_clrexcp",
];

/// `dx.op.barrier` modes: a fence for writes to views, and the group's wait with the fences
/// of views and of group memory.
pub(super) const VIEWS: u32 = 2;
pub(super) const GROUP: u32 = 1 | 2 | 8;

/// `s_waitcnt_vscnt null, 0`.
const STORES_DONE: u32 = 0xBBFD_0000;

#[cfg(test)]
thread_local! {
    /// For tests on this thread: whether the waits are kept, whatever the variable says.
    pub(in crate::emit) static TEST_STORE_WAITS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_STORE_WAITS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::emit::switch_word(std::env::var("LARP_STORE_WAITS").ok().as_deref()) != Some(false)
    })
}

/// The byte offsets of the waits for stores in `code` with no `s_barrier` beside them, other
/// waits and hints aside.
fn alone(code: &[u8]) -> Vec<usize> {
    if !code.chunks_exact(4).any(|word| word == STORES_DONE.to_le_bytes()) {
        return Vec::new();
    }
    let Ok(list) = gfx10::decode(code) else { return Vec::new() };
    let counts = |i: &&Instruction| i.name().is_some_and(|name| !DROPPED.contains(&name));
    let barrier = |i: Option<&Instruction>| i.and_then(Instruction::name) == Some("s_barrier");
    list.iter()
        .enumerate()
        .filter(|(_, i)| i.words[0] == STORES_DONE)
        .filter(|&(n, _)| !barrier(list[..n].iter().rfind(counts)) && !barrier(list[n + 1..].iter().find(counts)))
        .map(|(_, i)| i.offset)
        .collect()
}

fn writes_a_view(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. })
        && (inst.name().contains("store") || inst.name().contains("atomic"))
}

fn uses_a_view(inst: &Inst) -> bool {
    writes_a_view(inst)
        || matches!(inst.fields, Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. })
            && inst.name().contains("load")
}

/// The blocks met from `from` on by `step`, `from` itself where a way leads back to it.
fn met(from: usize, count: usize, step: impl Fn(usize) -> Vec<usize>) -> Vec<bool> {
    let mut met = vec![false; count];
    let mut work = step(from);
    while let Some(b) = work.pop() {
        if !std::mem::replace(&mut met[b], true) {
            work.extend(step(b));
        }
    }
    met
}

/// Every path from entry reaches the wait, with no cycle before it or path back to it.
fn reached_once(count: usize, at: usize, step: impl Fn(usize) -> Vec<usize>) -> bool {
    if at >= count {
        return false;
    }
    // An iterative depth-first traversal; a grey node is a cycle that could instead keep a
    // wave from reaching the wait. Treat the wait itself as a successful terminal.
    let mut seen = vec![0u8; count];
    let mut work = vec![(0, false)];
    while let Some((b, leaving)) = work.pop() {
        if b == at {
            continue;
        }
        if leaving {
            seen[b] = 2;
            continue;
        }
        match seen[b] {
            1 => return false,
            2 => continue,
            _ => {}
        }
        let next = step(b);
        if next.is_empty() {
            return false;
        }
        seen[b] = 1;
        work.push((b, true));
        work.extend(next.into_iter().map(|n| (n, false)));
    }
    !met(at, count, step)[at]
}

#[cfg(test)]
#[test]
fn a_group_wait_must_be_reached_once_on_all_paths() {
    let safe = |graph: &[&[usize]], at| reached_once(graph.len(), at, |b| graph[b].to_vec());
    assert!(safe(&[&[1], &[]], 1), "straight line");
    assert!(safe(&[&[1, 2], &[3], &[3], &[]], 3), "converged branch");
    assert!(!safe(&[&[1, 2], &[], &[]], 1), "scalar branch can skip the wait");
    assert!(!safe(&[&[1], &[1, 2], &[]], 2), "loop can keep a wave before the wait");
    assert!(!safe(&[&[1], &[2], &[1, 3], &[]], 1), "the wait can run again");
    assert!(!safe(&[&[], &[]], 1), "unreachable wait");
}

/// The waits of `code`, whose IR `p` is, that become a barrier: by block and by the instruction
/// each stands before (one past the last at the block's end), with the barrier's mode.
/// `one_wave`: the group is one console wave.
fn kept(p: &Program, st: &Structured, code: &[u8], one_wave: bool) -> HashMap<(usize, usize), u32> {
    let mut found = HashMap::new();
    let waits = alone(code);
    if waits.is_empty() {
        return found;
    }
    let count = p.blocks.len();
    let mut starts: Vec<usize> = p.blocks.iter().map(|b| b.offset).collect();
    starts.sort_unstable();
    let any = |blocks: Vec<bool>, what: fn(&Inst) -> bool| {
        p.blocks.iter().zip(blocks).any(|(block, met)| met && block.insts.iter().any(what))
    };
    // A scalar or wave-wide condition can still differ between two host waves of the
    // one console wave. Include every branch, not just per-lane ones.
    let every = one_wave.then(|| branch_regions(st, true)).flatten();
    let next = |b| match st.exits[b] {
        LaneExit::Jump(t) => vec![t],
        LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
        LaneExit::End | LaneExit::Indirect => Vec::new(),
    };
    for (b, block) in p.blocks.iter().enumerate() {
        let end = starts.iter().copied().find(|&at| at > block.offset).unwrap_or(usize::MAX);
        for &at in waits.iter().filter(|&&at| (block.offset..end).contains(&at)) {
            let i = block.insts.iter().position(|x| x.machine.offset > at).unwrap_or(block.insts.len());
            let (before, after) = block.insts.split_at(i);
            let written = before.iter().any(writes_a_view)
                || any(met(b, count, |b| p.blocks[b].preds.clone()), writes_a_view);
            let used = after.iter().any(uses_a_view)
                || any(met(b, count, |b| p.blocks[b].exit.successors().to_vec()), uses_a_view);
            if written && used {
                let all = every.as_ref().is_some_and(|regions| {
                    regions.iter().all(|(_, region)| !region.get(b).copied().unwrap_or(true))
                        && reached_once(st.exits.len(), b, &next)
                });
                found.insert((b, i), if all { GROUP } else { VIEWS });
            }
        }
    }
    found
}

/// [`kept`] of the program being lowered: none but for a compute program, and with
/// `LARP_STORE_WAITS=0`.
pub(super) fn of(x: &Parts) -> HashMap<(usize, usize), u32> {
    let (HwStage::Cs, StageIo::Cs(cs), true) = (x.native.stage, &x.native.io, on()) else {
        return HashMap::new();
    };
    let wave = if x.native.wave64 { 64 } else { 32 };
    kept(x.p, x.st, &x.native.patched_code(), cs.threads.iter().product::<u32>() <= wave)
}

#[cfg(test)]
mod tests {
    use super::{GROUP, STORES_DONE, VIEWS, kept};

    const STORE: [u32; 2] = [0xE070_2000, 0x8000_0100]; // buffer_store_dword v1, v0, s[0:3], idxen
    const LOAD: [u32; 2] = [0xE030_2000, 0x8000_0203]; // buffer_load_dword v2, v3, s[0:3], idxen
    const S_BARRIER: u32 = 0xBF8A_0000;
    const S_WAITCNT: u32 = 0xBF8C_0000;
    const S_NOP: u32 = 0xBF80_0000;
    const S_ENDPGM: u32 = 0xBF81_0000;

    /// The barriers of the program `parts` put together, in order.
    fn barriers(parts: &[&[u32]], one_wave: bool) -> Vec<((usize, usize), u32)> {
        let code: Vec<u8> = parts.concat().iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, true, 8).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let mut found: Vec<_> = kept(&p, &st, &code, one_wave).into_iter().collect();
        found.sort_unstable();
        found
    }

    #[test]
    fn a_lone_wait_between_a_store_and_a_use_is_kept() {
        for after in [&LOAD, &STORE] {
            let program: &[&[u32]] = &[&STORE, &[S_WAITCNT, STORES_DONE, S_NOP], after, &[S_ENDPGM]];
            assert_eq!(barriers(program, true), [((0, 1), GROUP)]);
            // other console waves of the group need not come by
            assert_eq!(barriers(program, false), [((0, 1), VIEWS)]);
        }
        // Nothing stored before it, or nothing used after it.
        assert_eq!(barriers(&[&LOAD, &[STORES_DONE], &LOAD, &[S_ENDPGM]], true), []);
        assert_eq!(barriers(&[&LOAD, &STORE, &[STORES_DONE, S_ENDPGM]], true), []);
        // Another counter's wait.
        assert_eq!(barriers(&[&STORE, &[S_WAITCNT], &LOAD, &[S_ENDPGM]], true), []);
    }

    #[test]
    fn a_wait_beside_the_groups_barrier_is_left_to_it() {
        for middle in [[STORES_DONE, S_NOP, S_BARRIER], [S_BARRIER, S_WAITCNT, STORES_DONE]] {
            assert_eq!(barriers(&[&STORE, &middle, &LOAD, &[S_ENDPGM]], true), []);
        }
    }

    /// Behind a branch by lanes only some threads come by: the views are fenced, nobody waits.
    #[test]
    fn a_wait_only_some_lanes_pass_holds_nobody_up() {
        let some = [
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
            0xBF88_0005, // s_cbranch_execz past the load
        ];
        let program: &[&[u32]] = &[&some, &STORE, &[STORES_DONE], &LOAD, &[0xBEFE_0402, S_ENDPGM]];
        assert_eq!(barriers(program, true), [((1, 1), VIEWS)]);
    }

    /// The scalar branch uses a value from the first host lane. The two halves of one
    /// console wave need not agree, so the guarded wait is never a group rendezvous.
    #[test]
    fn a_scalar_branch_cannot_prove_a_group_wait() {
        let some = [
            0x7E00_0000 | 22 << 17 | 0x02 << 9 | 256, // v_readfirstlane_b32 s22, v0
            0xBF06_8016, // s_cmp_eq_u32 s22, 0
            0xBF84_0005, // s_cbranch_scc0 past the store, wait and load
        ];
        let program: &[&[u32]] = &[&some, &STORE, &[STORES_DONE], &LOAD, &[S_ENDPGM]];
        assert_eq!(barriers(program, true), [((1, 1), VIEWS)]);
    }

    /// In a loop the store of one turn stands before the next wait, but host waves may take
    /// different numbers of turns: keep that wait as a view fence only.
    #[test]
    fn a_store_further_down_a_loop_counts() {
        let head = [0xBE82_0380]; // s_mov_b32 s2, 0
        let back = [0xBF06_8002, 0xBF84_FFF9, S_ENDPGM]; // s_cmp_eq_u32 s2, 0; s_cbranch_scc0 to the wait
        let program: &[&[u32]] = &[&head, &[STORES_DONE], &LOAD, &STORE, &back];
        assert_eq!(barriers(program, true), [((1, 0), VIEWS)]);
    }
}
