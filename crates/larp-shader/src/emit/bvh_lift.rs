//! Clean-room automatic structural discovery of RDNA2 BVH4 inline ray-traversal loops
//! (`image_bvh64_intersect_ray` / `image_bvh_intersect_ray`) and lifting into DXR 1.1/1.2
//! `RayQuery` [`sites::Site`] descriptors (`V7-D1`).
//!
//! # Clean-Room Provenance
//! Derived 100% clean-room from:
//! - our own [`crate::bvh`] (node formats, pointer kinds, box/triangle descriptors),
//! - our own [`super::sites`] (soundness verifier invariants, `Site`/`Body`/`Field`/`Meaning`),
//! - our own [`super::intersect`] and [`super::rayquery`] (operand ordering & DXIL lowering),
//! - public AMD RDNA2 ISA (`image_bvh64_intersect_ray` / `image_bvh_intersect_ray`),
//! - public Microsoft DXR 1.1/1.2 `RayQuery` specification.
//!
//! # Fail-Closed Contract
//! Every candidate [`Site`] returned by [`discover_sites`] is fed directly through
//! [`sites::plan`]'s full soundness verifier (`check_site`, `meanings_check`, `check_body`,
//! `commit_check`, `vcc_keeper`, `exec_kept`, `lane_checks`, `memory_check`, `pointer_uses`,
//! `unknown_bits`). Any unrecognized or ambiguous traversal loop is rejected cleanly and
//! falls back to software [`super::intersect`].
//!
//! # `WL-D1` (`+Inf` `TMax` Guard)
//! All discovered sites lower through [`super::rayquery`], which clamps `+Inf` (`0x7F80_0000`)
//! `TMax` to `f32::MAX` (`0x7F7F_FFFF`) with a bitwise IEEE-754 check before every
//! `dx.op.rayQuery_TraceRayInline` call (never SM6 `isfinite()`). [`clamp_tmax_inf_bits`]
//! enforces the same rule for constant `TMax` checks during lifting.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Mutex, OnceLock};

use super::sites::{
    self, ACCEPT_FIRST_HIT_AND_END_SEARCH, Body, CULL_BACK_FACING_TRIANGLES,
    CULL_FRONT_FACING_TRIANGLES, Commit, FORCE_NON_OPAQUE, FORCE_OPAQUE, Field, Meaning, Site,
    Tmin,
};
use crate::gfx10::{Fields, Operand};
use crate::ir::{self, EXEC, Inst, Program, Reg, VCC, Value};
use crate::resource::{CODE, MEMORY, Resources};
use crate::structure::Structured;

/// Bitwise `+Inf` (`0x7F80_0000`) -> `f32::MAX` (`0x7F7F_FFFF`) clamp (`WL-D1`,
/// `66-native-runtime-amd` `8752678a` `NR2`, GPL-3.0-or-later). Never uses SM6 `isfinite()`;
/// preserves NaN, `-Inf`, `-0.0`, and all finite IEEE-754 encodings.
#[inline]
pub(crate) const fn clamp_tmax_inf_bits(bits: u32) -> u32 {
    if bits == 0x7F80_0000 {
        0x7F7F_FFFF
    } else {
        bits
    }
}

/// Operating mode of `LARP_AUTO_BVH_LIFT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiftMode {
    /// Disabled (`LARP_AUTO_BVH_LIFT=0`).
    Off,
    /// Default (`1` / `auto` / unset): try verified `sites/table.rs` first, then run
    /// [`discover_sites`] on any remaining unmapped shader containing `image_bvh*`.
    Auto,
    /// A/B parity mode (`LARP_AUTO_BVH_LIFT=all`): run [`discover_sites`] even on hashes
    /// listed in `sites/table.rs` and log parity/coverage stats.
    All,
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_AUTO_BVH_LIFT: std::cell::Cell<Option<LiftMode>> = const { std::cell::Cell::new(None) };
}

/// Current `LARP_AUTO_BVH_LIFT` mode (default: [`LiftMode::Auto`]).
pub(crate) fn auto_lift_mode() -> LiftMode {
    #[cfg(test)]
    if let Some(m) = TEST_AUTO_BVH_LIFT.get() {
        return m;
    }
    static MODE: OnceLock<LiftMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("LARP_AUTO_BVH_LIFT")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("0" | "off" | "false" | "no") => LiftMode::Off,
            Some("all" | "parity") => LiftMode::All,
            _ => LiftMode::Auto,
        }
    })
}

/// Fast pre-scan: whether `p` contains any `image_bvh*_intersect_ray` instruction.
pub(crate) fn has_bvh_test(p: &Program) -> bool {
    p.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .any(is_bvh_test)
}

#[inline]
fn is_bvh_test(inst: &Inst) -> bool {
    matches!(
        inst.name(),
        "image_bvh64_intersect_ray" | "image_bvh_intersect_ray"
    )
}

/// Parity/coverage summary comparing hand-coded `sites/table.rs` entries against
/// automatically discovered `bvh_lift` sites (`LARP_AUTO_BVH_LIFT=all`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ParityReport {
    pub table_sites: usize,
    pub lifted_sites: usize,
    pub region_matches: usize,
    pub exact_matches: usize,
    pub ray_mismatches: usize,
    pub view_mismatches: usize,
    pub flags_mismatches: usize,
    pub mask_mismatches: usize,
    pub tmin_mismatches: usize,
    pub output_mismatches: usize,
    pub body_mismatches: usize,
}

impl fmt::Display for ParityReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "table={} lifted={} region_match={} exact={} diff(ray={} view={} flags={} mask={} tmin={} out={} body={})",
            self.table_sites,
            self.lifted_sites,
            self.region_matches,
            self.exact_matches,
            self.ray_mismatches,
            self.view_mismatches,
            self.flags_mismatches,
            self.mask_mismatches,
            self.tmin_mismatches,
            self.output_mismatches,
            self.body_mismatches,
        )
    }
}

fn tmin_eq(a: Tmin, b: Tmin) -> bool {
    match (a, b) {
        (Tmin::Const(x), Tmin::Const(y)) => x.to_bits() == y.to_bits(),
        (
            Tmin::Reg {
                reg: r0,
                test: t0,
            },
            Tmin::Reg {
                reg: r1,
                test: t1,
            },
        ) => r0 == r1 && t0 == t1,
        _ => false,
    }
}

fn sorted_outputs(outs: &[(u8, Meaning)]) -> Vec<(u8, u8)> {
    let mut v: Vec<(u8, u8)> = outs.iter().map(|&(r, m)| (r, m as u8)).collect();
    v.sort_unstable();
    v
}

/// Computes field-by-field parity between `table` and `lifted` sites matched by `(entry, exit, test)`.
pub(crate) fn parity_report(table: &[Site], lifted: &[Site]) -> ParityReport {
    let mut rep = ParityReport {
        table_sites: table.len(),
        lifted_sites: lifted.len(),
        ..Default::default()
    };
    for t in table {
        let Some(l) = lifted
            .iter()
            .find(|l| l.entry == t.entry && l.exit == t.exit && l.test == t.test)
        else {
            continue;
        };
        rep.region_matches += 1;
        let ray_ok = l.ray == t.ray;
        let view_ok = l.view == t.view && l.roots == t.roots;
        let flags_ok = l.flags == t.flags;
        let mask_ok = l.mask == t.mask;
        let tmin_ok = tmin_eq(l.tmin, t.tmin);
        let out_ok = sorted_outputs(l.outputs) == sorted_outputs(t.outputs);
        let body_ok = match (&t.body, &l.body) {
            (None, None) => true,
            (Some(tb), Some(lb)) => {
                tb.c == lb.c && tb.j == lb.j && tb.decision == lb.decision && tb.commit == lb.commit
            }
            _ => false,
        };
        if !ray_ok {
            rep.ray_mismatches += 1;
        }
        if !view_ok {
            rep.view_mismatches += 1;
        }
        if !flags_ok {
            rep.flags_mismatches += 1;
        }
        if !mask_ok {
            rep.mask_mismatches += 1;
        }
        if !tmin_ok {
            rep.tmin_mismatches += 1;
        }
        if !out_ok {
            rep.output_mismatches += 1;
        }
        if !body_ok {
            rep.body_mismatches += 1;
        }
        if ray_ok && view_ok && flags_ok && mask_ok && tmin_ok && out_ok && body_ok {
            rep.exact_matches += 1;
        }
    }
    rep
}

/// Deduplicated slice interner so discovered [`Site`]s satisfy `'static` slice fields
/// without leaking duplicate allocations across repeated compilations.
#[derive(Default)]
struct Interner {
    usize_slices: HashMap<Vec<usize>, &'static [usize]>,
    meaning_slices: HashMap<Vec<(u8, u8)>, &'static [(u8, Meaning)]>,
    field_slices: HashMap<Vec<(usize, u8)>, &'static [(usize, Field)]>,
}

fn interner() -> &'static Mutex<Interner> {
    static INTERN: OnceLock<Mutex<Interner>> = OnceLock::new();
    INTERN.get_or_init(Default::default)
}

fn intern_usizes(mut items: Vec<usize>) -> &'static [usize] {
    items.sort_unstable();
    items.dedup();
    let mut g = interner().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&s) = g.usize_slices.get(&items) {
        return s;
    }
    let leaked: &'static [usize] = Box::leak(items.clone().into_boxed_slice());
    g.usize_slices.insert(items, leaked);
    leaked
}

fn meaning_key(m: Meaning) -> u8 {
    match m {
        Meaning::Hit => 0,
        Meaning::Instance => 1,
        Meaning::Zero => 2,
        Meaning::CommittedTOrEntry => 3,
        Meaning::T => 4,
        Meaning::HitKind => 5,
        Meaning::BaryI => 6,
        Meaning::BaryJ => 7,
    }
}

fn field_key(f: Field) -> u8 {
    match f {
        Field::InstanceId => 0,
        Field::Contribution => 1,
        Field::Base => 2,
        Field::InstanceIndex => 3,
        Field::Geometry => 4,
        Field::Primitive => 5,
    }
}

fn intern_meanings(items: Vec<(u8, Meaning)>) -> &'static [(u8, Meaning)] {
    let key: Vec<(u8, u8)> = items.iter().map(|&(r, m)| (r, meaning_key(m))).collect();
    let mut g = interner().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&s) = g.meaning_slices.get(&key) {
        return s;
    }
    let leaked: &'static [(u8, Meaning)] = Box::leak(items.into_boxed_slice());
    g.meaning_slices.insert(key, leaked);
    leaked
}

fn intern_fields(mut items: Vec<(usize, Field)>) -> &'static [(usize, Field)] {
    items.sort_unstable_by_key(|&(off, _)| off);
    let key: Vec<(usize, u8)> = items.iter().map(|&(o, f)| (o, field_key(f))).collect();
    let mut g = interner().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&s) = g.field_slices.get(&key) {
        return s;
    }
    let leaked: &'static [(usize, Field)] = Box::leak(items.into_boxed_slice());
    g.field_slices.insert(key, leaked);
    leaked
}

/// Automatically discovers RDNA2 BVH4 inline ray-traversal loops inside `p` and returns
/// candidate [`Site`]s ready to be verified by [`sites::plan`]'s full soundness checker.
///
/// Any loop whose control flow, ray inputs, structure view, root loads, ray flags,
/// instance mask, `tmin`, candidate body, or live-out hit fields cannot be uniquely and
/// soundly recovered is silently skipped (strictly fail-closed).
pub(crate) fn discover_sites(p: &Program, _st: &Structured, res: &Resources) -> Vec<Site> {
    if p.wave64 || !has_bvh_test(p) {
        return Vec::new();
    }
    let cfg = Cfg::build(p);
    let defs = DefMap::build(p);
    let mut found: Vec<(Site, Vec<bool>)> = Vec::new();
    let mut seen_tests: HashSet<(usize, usize)> = HashSet::new();

    for &tb in &cfg.rpo {
        for (ti, inst) in p.blocks[tb].insts.iter().enumerate() {
            if !is_bvh_test(inst) || seen_tests.contains(&(tb, ti)) {
                continue;
            }
            let Some((site, walk, covered)) = lift_one_test(p, res, &cfg, &defs, (tb, ti)) else {
                continue;
            };
            // Avoid emitting overlapping candidate walks.
            if found
                .iter()
                .any(|(_, w)| w.iter().zip(&walk).any(|(a, b)| *a && *b))
            {
                continue;
            }
            seen_tests.extend(covered);
            found.push((site, walk));
        }
    }
    found.into_iter().map(|(s, _)| s).collect()
}

/// Reachable CFG metadata: RPO order, immediate dominators, and natural loops.
struct Cfg {
    rpo: Vec<usize>,
    rpo_idx: Vec<usize>,
    idom: Vec<usize>,
    /// Natural loops keyed by header block -> membership bitmap over `p.blocks`.
    loops: Vec<(usize, Vec<bool>)>,
}

impl Cfg {
    fn build(p: &Program) -> Self {
        let n = p.blocks.len();
        let rpo = ir::reverse_postorder(&p.blocks);
        let mut rpo_idx = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_idx[b] = i;
        }
        // Cooper-Harvey-Kennedy iterative dominator algorithm on reachable CFG.
        let mut idom = vec![usize::MAX; n];
        if let Some(&entry) = rpo.first() {
            idom[entry] = entry;
            let intersect = |idom: &[usize], mut a: usize, mut b: usize| -> usize {
                while a != b {
                    while rpo_idx[a] > rpo_idx[b] {
                        a = idom[a];
                    }
                    while rpo_idx[b] > rpo_idx[a] {
                        b = idom[b];
                    }
                }
                a
            };
            let mut changed = true;
            while changed {
                changed = false;
                for &b in rpo.iter().skip(1) {
                    let mut new_idom = usize::MAX;
                    for &pred in &p.blocks[b].preds {
                        if rpo_idx[pred] == usize::MAX || idom[pred] == usize::MAX {
                            continue;
                        }
                        new_idom = if new_idom == usize::MAX {
                            pred
                        } else {
                            intersect(&idom, pred, new_idom)
                        };
                    }
                    if new_idom != usize::MAX && idom[b] != new_idom {
                        idom[b] = new_idom;
                        changed = true;
                    }
                }
            }
        }
        // Collect natural loops for every back edge `q -> h` where `h` dominates `q`.
        let mut by_header: HashMap<usize, Vec<bool>> = HashMap::new();
        for &q in &rpo {
            for s in p.blocks[q].exit.successors() {
                if !dominates_with(&idom, s, q) {
                    continue;
                }
                let set = by_header.entry(s).or_insert_with(|| vec![false; n]);
                set[s] = true;
                let mut work = vec![q];
                while let Some(x) = work.pop() {
                    if std::mem::replace(&mut set[x], true) {
                        continue;
                    }
                    for &pred in &p.blocks[x].preds {
                        if rpo_idx[pred] != usize::MAX && !set[pred] {
                            work.push(pred);
                        }
                    }
                }
            }
        }
        let mut loops: Vec<(usize, Vec<bool>)> = by_header.into_iter().collect();
        loops.sort_by_key(|(_, set)| set.iter().filter(|&&b| b).count());
        Cfg {
            rpo,
            rpo_idx,
            idom,
            loops,
        }
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        dominates_with(&self.idom, a, b)
    }

    fn reachable(&self, b: usize) -> bool {
        self.rpo_idx.get(b).is_some_and(|&i| i != usize::MAX)
    }
}

fn dominates_with(idom: &[usize], a: usize, mut b: usize) -> bool {
    if idom.get(b).copied().unwrap_or(usize::MAX) == usize::MAX {
        return false;
    }
    loop {
        if a == b {
            return true;
        }
        let next = idom[b];
        if next == b || next == usize::MAX {
            return false;
        }
        b = next;
    }
}

/// SSA value definition lookup table.
struct DefMap {
    inst: HashMap<Value, (usize, usize)>,
    phi: HashMap<Value, (usize, usize)>,
}

impl DefMap {
    fn build(p: &Program) -> Self {
        let mut inst = HashMap::new();
        let mut phi = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (k, ph) in block.phis.iter().enumerate() {
                phi.insert(ph.value, (b, k));
            }
            for (i, ins) in block.insts.iter().enumerate() {
                for &(_, v) in &ins.writes {
                    inst.insert(v, (b, i));
                }
            }
        }
        DefMap { inst, phi }
    }
}

struct Region {
    e: usize,
    x: usize,
    w: Vec<bool>,
    test: (usize, usize),
    bottom: Option<(usize, usize)>,
}

/// Checks the side-effect constraint matching `sites::check_site`: no stores, atomics, exports,
/// `s_sendmsg`, GDS, or LDS atomics other than `ds_wrxchg_rtn_b32`.
fn walk_side_effect_free(p: &Program, w: &[bool]) -> bool {
    for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for inst in &block.insts {
            let name = inst.name();
            let memory = matches!(
                inst.fields,
                Fields::Smem { .. }
                    | Fields::Flat { .. }
                    | Fields::Buffer { .. }
                    | Fields::Image { .. }
            );
            if matches!(inst.fields, Fields::Exp { .. })
                || memory && (name.contains("store") || name.contains("atomic"))
                || name == "s_sendmsg"
            {
                return false;
            }
            if let Fields::Ds { gds, .. } = inst.fields {
                let plain = [
                    "ds_read",
                    "ds_write",
                    "ds_swizzle",
                    "ds_permute",
                    "ds_bpermute",
                ]
                .iter()
                .any(|pfx| name.starts_with(pfx));
                if gds || !(plain || name == "ds_wrxchg_rtn_b32") {
                    return false;
                }
            }
        }
    }
    true
}

/// Attempts to discover a valid single-entry, single-exit traversal region `(E, X, W)`
/// containing `test_site`. Handles both direct-header loops (`E = H`) and EXEC-restore
/// latch-header loops (`H` entered only by back edges, `E` entered from outside).
fn discover_region(
    p: &Program,
    cfg: &Cfg,
    test_site: (usize, usize),
) -> Option<Region> {
    let test_name = p.blocks[test_site.0].insts[test_site.1].name();
    let is_32bit = test_name == "image_bvh_intersect_ray";
    let want_tests = if is_32bit { 2 } else { 1 };

    // Loops sorted smallest-first so sequential loops inside an outer shader loop pick their own walk.
    for &(header, ref loop_set) in &cfg.loops {
        if !loop_set[test_site.0] {
            continue;
        }
        // Identify candidate entries: blocks inside `loop_set` with reachable predecessors outside it.
        let outside_entries: Vec<usize> = p
            .blocks
            .iter()
            .enumerate()
            .filter(|&(b, block)| {
                loop_set[b]
                    && block
                        .preds
                        .iter()
                        .any(|&q| cfg.reachable(q) && !loop_set[q])
            })
            .map(|(b, _)| b)
            .collect();
        let e = match outside_entries.as_slice() {
            &[single] => single,
            _ if loop_set[header]
                && p.blocks[header]
                    .preds
                    .iter()
                    .any(|&q| cfg.reachable(q) && !loop_set[q]) =>
            {
                header
            }
            _ => continue,
        };

        // Collect immediate exits outside `loop_set`.
        let mut exits: Vec<usize> = Vec::new();
        for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| loop_set[*b]) {
            for s in block.exit.successors() {
                if !loop_set[s] && !exits.contains(&s) {
                    exits.push(s);
                }
            }
        }
        if exits.is_empty() {
            continue;
        }

        // Expand through trivial single-successor cleanup/commit blocks (e.g. commit-and-exit
        // before an EXEC-restore exit block `X`) when exits converge onto one block `x`.
        let mut w_cand = loop_set.clone();
        let x = if exits.len() == 1 {
            let ex = exits[0];
            let succs = p.blocks[ex].exit.successors();
            let ex_is_commit_before_exec_restore = succs.len() == 1
                && p.blocks[ex].preds.iter().all(|&q| loop_set[q])
                && p.blocks[ex].insts.iter().all(|i| !is_bvh_test(i))
                && p.blocks[succs[0]].insts.first().is_some_and(|i| {
                    i.name() == "s_mov_b32"
                        && i.write(Reg::S(EXEC)).is_some()
                        && i.read(Reg::S(EXEC)).is_none()
                });
            if ex_is_commit_before_exec_restore {
                let mut ex_only = vec![false; p.blocks.len()];
                ex_only[ex] = true;
                if walk_side_effect_free(p, &ex_only) {
                    w_cand[ex] = true;
                    succs[0]
                } else {
                    ex
                }
            } else {
                ex
            }
        } else {
            let mut targets = Vec::new();
            let mut ok = true;
            for &ex in &exits {
                let succs = p.blocks[ex].exit.successors();
                if succs.len() == 1 && p.blocks[ex].insts.iter().all(|i| !is_bvh_test(i)) {
                    let next = succs[0];
                    if !targets.contains(&next) {
                        targets.push(next);
                    }
                    w_cand[ex] = true;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || targets.len() != 1 {
                continue;
            }
            targets[0]
        };

        // Recompute W exactly as `sites::check_site` defines it: reachable from E without X.
        let mut w = vec![false; p.blocks.len()];
        let mut work = vec![e];
        w[e] = true;
        let mut reaches_x = false;
        while let Some(b) = work.pop() {
            for s in p.blocks[b].exit.successors() {
                if s == x {
                    reaches_x = true;
                    continue;
                }
                if !w[s] {
                    w[s] = true;
                    work.push(s);
                }
            }
        }
        if !reaches_x || !cfg.reachable(e) {
            continue;
        }
        // Check `sites::check_site` unique block offset and single-entry / single-exit invariants.
        if sites::block_at(p, p.blocks[e].offset) != Some(e)
            || sites::block_at(p, p.blocks[x].offset) != Some(x)
        {
            continue;
        }
        let one_entry = p.blocks.iter().enumerate().all(|(b, block)| {
            !w[b]
                || b == e
                || !block
                    .preds
                    .iter()
                    .any(|&q| !w[q] && cfg.reachable(q))
        });
        let one_exit = p.blocks.iter().enumerate().all(|(b, block)| {
            !w[b]
                || block
                    .exit
                    .successors()
                    .iter()
                    .all(|&s| w[s] || s == x)
        });
        let has_outside_pred = p.blocks[e]
            .preds
            .iter()
            .any(|&q| !w[q] && cfg.reachable(q));
        if !one_entry || !one_exit || !has_outside_pred || !cfg.dominates(e, test_site.0) {
            continue;
        }
        if !walk_side_effect_free(p, &w) {
            continue;
        }
        let _ = w_cand;

        // Collect BVH tests in W in RPO order.
        let mut tests: Vec<(usize, usize)> = Vec::new();
        for &b in &cfg.rpo {
            if !w[b] {
                continue;
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if is_bvh_test(inst) {
                    tests.push((b, i));
                }
            }
        }
        if tests.len() != want_tests {
            continue;
        }
        if tests.iter().any(|&(b, i)| p.blocks[b].insts[i].name() != test_name) {
            continue;
        }
        // For 32-bit two-level walks, the first test (dominating / earlier in RPO) is TLAS.
        let (test, bottom) = if is_32bit {
            (tests[0], Some(tests[1]))
        } else {
            (tests[0], None)
        };
        return Some(Region {
            e,
            x,
            w,
            test,
            bottom,
        });
    }
    None
}

/// Extracts `ray: [tmax, ox, oy, oz, dx, dy, dz]` VGPRs from `image_bvh*_intersect_ray`.
fn extract_ray(inst: &Inst, bottom: Option<(usize, usize)>) -> Option<[u8; 7]> {
    let Fields::Image {
        addr,
        a16,
        d16,
        tfe,
        lwe,
        dmask,
        ..
    } = &inst.fields
    else {
        return None;
    };
    if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
        return None;
    }
    let node_dwords = if bottom.is_some() { 1 } else { 2 };
    let regs: Vec<u8> = addr
        .iter()
        .flat_map(sites::regs_of)
        .filter_map(|r| match r {
            Reg::V(v) => Some(v),
            _ => None,
        })
        .collect();
    if regs.len() != node_dwords + 10 {
        return None;
    }
    Some([
        regs[node_dwords],
        regs[node_dwords + 1],
        regs[node_dwords + 2],
        regs[node_dwords + 3],
        regs[node_dwords + 4],
        regs[node_dwords + 5],
        regs[node_dwords + 6],
    ])
}

/// Extracts the destination VGPRs of `image_bvh*_intersect_ray` (`[t_num, t_denom, bary_i, bary_j]`).
fn extract_bvh_dst(inst: &Inst) -> Option<[u8; 4]> {
    let Fields::Image {
        data: Operand::Vector { reg, dwords },
        ..
    } = &inst.fields
    else {
        return None;
    };
    if *dwords < 4 {
        return None;
    }
    Some([*reg, *reg + 1, *reg + 2, *reg + 3])
}

/// Walks backward from `seeds` through phis and ALU data sources to find unique `s_load_dwordx4`
/// structure view loads outside `W`, then forward-checks via `sites::follow` that it feeds `test`.
fn discover_view(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    res: &Resources,
    region: &Region,
) -> Option<(usize, HashSet<Value>)> {
    let test_inst = &p.blocks[region.test.0].insts[region.test.1];
    let mut seeds = Vec::new();
    match (&test_inst.fields, region.bottom) {
        (Fields::Image { addr, .. }, None) => {
            for r in addr.iter().flat_map(sites::regs_of).take(2) {
                if let Some(v) = test_inst.read(r) {
                    seeds.push(v);
                }
            }
        }
        (Fields::Image { rsrc, .. }, Some(_)) => {
            if let Some(r) = sites::regs_of(rsrc).into_iter().next()
                && let Some(v) = test_inst.read(r)
            {
                seeds.push(v);
            }
        }
        _ => return None,
    }
    if seeds.is_empty() {
        return None;
    }

    let mut visited: HashSet<Value> = HashSet::new();
    let mut work = seeds;
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    const MAX_BACK: usize = 512;
    while let Some(v) = work.pop() {
        if visited.len() >= MAX_BACK || !visited.insert(v) {
            continue;
        }
        if let Some(&(b, k)) = defs.phi.get(&v) {
            work.extend(p.blocks[b].phis[k].args.iter().copied());
            continue;
        }
        let Some(&(b, i)) = defs.inst.get(&v) else {
            continue;
        };
        let inst = &p.blocks[b].insts[i];
        if !region.w[b] && inst.name() == "s_load_dwordx4" {
            let site = (b, i);
            if !candidates.contains(&site) {
                candidates.push(site);
            }
            continue;
        }
        if let Some(srcs) = sites::data_sources(inst) {
            for r in srcs {
                if let Some(sv) = inst.read(r) {
                    work.push(sv);
                }
            }
        }
    }

    // Prefer fixed-offset table-compatible `s_load_dwordx4` entries tracked by `res.scalar`.
    let table_ok = |site: (usize, usize)| -> bool {
        if res.scalar.is_empty() {
            return true;
        }
        res.scalar.iter().any(|&(s, addr)| {
            s == site
                && addr.param != CODE
                && addr.param != MEMORY
                && addr.dynamic.is_none()
                && addr.offset % 32 == 0
        })
    };
    candidates.retain(|&s| table_ok(s));
    if candidates.len() != 1 {
        return None;
    }
    let (vb, vi) = candidates[0];
    let view_off = p.blocks[vb].insts[vi].machine.offset;
    // Must be a unique instruction offset.
    if p.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| i.machine.offset == view_off)
        .count()
        != 1
    {
        return None;
    }
    let words = sites::view_words(p, view_off).ok()?;
    let mut from = words.clone();
    while cfg
        .rpo
        .iter()
        .fold(false, |c, &b| sites::follow(&p.blocks[b], &mut from) | c)
    {}
    let feeds = match (&test_inst.fields, region.bottom) {
        (Fields::Image { addr, .. }, None) => addr
            .iter()
            .flat_map(sites::regs_of)
            .take(2)
            .any(|r| test_inst.read(r).is_some_and(|v| from.contains(&v))),
        (Fields::Image { rsrc, .. }, Some(_)) => sites::regs_of(rsrc)
            .first()
            .is_some_and(|&r| test_inst.read(r).is_some_and(|v| from.contains(&v))),
        _ => false,
    };
    if !feeds {
        return None;
    }
    Some((view_off, words))
}

/// Immediate byte offset of a `global_load_*` or `s_load_*` instruction.
fn load_imm_offset(inst: &Inst) -> Option<i64> {
    match &inst.fields {
        Fields::Flat { offset, .. } => Some(i64::from(*offset)),
        Fields::Smem { offset, .. } => Some(i64::from(*offset)),
        _ => None,
    }
}

/// Constant integer byte offset added along the address chain from `base_vals` to `inst`'s
/// address operands, plus `load_imm_offset(inst)`. Returns `None` if not constant or not derived
/// from `base_vals`.
fn const_offset_from(
    p: &Program,
    defs: &DefMap,
    inst: &Inst,
    base_vals: &HashSet<Value>,
) -> Option<i64> {
    let imm = load_imm_offset(inst)?;
    let addr_regs: Vec<Reg> = match &inst.fields {
        Fields::Flat { addr, saddr, .. } => {
            let mut v = Vec::new();
            if let Some(a) = addr {
                v.extend(sites::regs_of(a));
            }
            if let Some(s) = saddr {
                v.extend(sites::regs_of(s));
            }
            v
        }
        Fields::Smem { base, offset, .. } => {
            let _ = offset;
            sites::regs_of(base)
        }
        _ => return None,
    };
    for r in addr_regs {
        let Some(start) = inst.read(r) else { continue };
        if let Some(delta) = find_add_delta(p, defs, start, base_vals, 0, 16) {
            return Some(imm + delta);
        }
    }
    None
}

fn find_add_delta(
    p: &Program,
    defs: &DefMap,
    v: Value,
    base_vals: &HashSet<Value>,
    acc: i64,
    depth: u32,
) -> Option<i64> {
    if base_vals.contains(&v) {
        return Some(acc);
    }
    if depth == 0 {
        return None;
    }
    let &(b, i) = defs.inst.get(&v)?;
    let inst = &p.blocks[b].insts[i];
    let name = inst.name();
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(val) => &val.src,
        Fields::Sop { src, .. } => src,
        _ => return None,
    };
    match name {
        "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
            let r = sites::regs_of(src.first()?).into_iter().next()?;
            find_add_delta(p, defs, inst.read(r)?, base_vals, acc, depth - 1)
        }
        "v_add_u32" | "v_add_co_u32" | "v_add_nc_u32" | "s_add_u32" | "s_add_i32" => {
            if src.len() < 2 {
                return None;
            }
            if let Some(k) = sites::constant(&src[0]) {
                let r = sites::regs_of(&src[1]).into_iter().next()?;
                find_add_delta(p, defs, inst.read(r)?, base_vals, acc + i64::from(k), depth - 1)
            } else if let Some(k) = sites::constant(&src[1]) {
                let r = sites::regs_of(&src[0]).into_iter().next()?;
                find_add_delta(p, defs, inst.read(r)?, base_vals, acc + i64::from(k), depth - 1)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Discovers structure header root-pointer loads (`global_load_dword` / `s_load_dword` at `+48`)
/// outside `W` whose address derives from `view_words` (and not from any node pointer).
fn discover_roots(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    view_words: &HashSet<Value>,
) -> Option<Vec<usize>> {
    let mut from = view_words.clone();
    while cfg
        .rpo
        .iter()
        .filter(|&&b| !region.w[b])
        .fold(false, |c, &b| sites::follow(&p.blocks[b], &mut from) | c)
    {}
    let mut roots = Vec::new();
    for &b in &cfg.rpo {
        if region.w[b] {
            continue;
        }
        for inst in &p.blocks[b].insts {
            if !matches!(inst.name(), "global_load_dword" | "s_load_dword") {
                continue;
            }
            let addr_reads = ir::operand_reads(p, inst);
            if !inst
                .reads
                .iter()
                .any(|&(r, v)| addr_reads.contains(&r) && from.contains(&v))
            {
                continue;
            }
            // Header root pointer lives at +48 bytes from structure base (accept immediate +48
            // or constant addend +48 along address chain).
            let is_root = load_imm_offset(inst) == Some(48)
                || const_offset_from(p, defs, inst, view_words) == Some(48);
            if is_root {
                roots.push(inst.machine.offset);
            }
        }
    }
    roots.sort_unstable();
    roots.dedup();
    Some(roots)
}

/// Tracks derived values from `image_bvh*_intersect_ray`'s `[t_num, t_denom, bary_i, bary_j]`
/// outputs inside `W`.
struct TriValues {
    t_num: HashSet<Value>,
    denom: HashSet<Value>,
    bary_i_num: HashSet<Value>,
    bary_j_num: HashSet<Value>,
    rcp_denom: HashSet<Value>,
    t: HashSet<Value>,
    bary_i: HashSet<Value>,
    bary_j: HashSet<Value>,
    hit_kind: HashSet<Value>,
}

fn plain_valu(v: &crate::gfx10::Valu) -> bool {
    v.abs == 0
        && v.neg == 0
        && v.opsel == 0
        && !v.clamp
        && v.omod == 0
        && v.sdwa.is_none()
        && v.dpp.is_none()
}

fn operand_float(op: &Operand) -> Option<f32> {
    match *op {
        Operand::Const(128) => Some(0.0),
        Operand::Const(240) => Some(0.5),
        Operand::Const(241) => Some(-0.5),
        Operand::Const(242) => Some(1.0),
        Operand::Const(243) => Some(-1.0),
        Operand::Const(244) => Some(2.0),
        Operand::Const(245) => Some(-2.0),
        Operand::Const(246) => Some(4.0),
        Operand::Const(247) => Some(-4.0),
        Operand::Literal(bits) => {
            let f = f32::from_bits(clamp_tmax_inf_bits(bits));
            f.is_finite().then_some(f)
        }
        _ => None,
    }
}

fn propagate_copy(inst: &Inst, set: &mut HashSet<Value>) -> bool {
    if inst.name() == "v_mov_b32"
        && let Fields::Valu(v) = &inst.fields
        && plain_valu(v)
        && let Some(r) = sites::regs_of(&v.src[0]).into_iter().next()
        && inst.read(r).is_some_and(|val| set.contains(&val))
    {
        return inst.writes.iter().fold(false, |c, w| set.insert(w.1) | c);
    }
    false
}

fn analyze_tri_values(p: &Program, cfg: &Cfg, region: &Region, dst: [u8; 4]) -> TriValues {
    let bvh_inst = &p.blocks[region.test.0].insts[region.test.1];
    let mut tv = TriValues {
        t_num: bvh_inst.write(Reg::V(dst[0])).into_iter().collect(),
        denom: bvh_inst.write(Reg::V(dst[1])).into_iter().collect(),
        bary_i_num: bvh_inst.write(Reg::V(dst[2])).into_iter().collect(),
        bary_j_num: bvh_inst.write(Reg::V(dst[3])).into_iter().collect(),
        rcp_denom: HashSet::new(),
        t: HashSet::new(),
        bary_i: HashSet::new(),
        bary_j: HashSet::new(),
        hit_kind: HashSet::new(),
    };
    if let Some((bb, bi)) = region.bottom {
        let b_inst = &p.blocks[bb].insts[bi];
        if let Some(bdst) = extract_bvh_dst(b_inst) {
            tv.t_num.extend(b_inst.write(Reg::V(bdst[0])));
            tv.denom.extend(b_inst.write(Reg::V(bdst[1])));
            tv.bary_i_num.extend(b_inst.write(Reg::V(bdst[2])));
            tv.bary_j_num.extend(b_inst.write(Reg::V(bdst[3])));
        }
    }

    let reads_set = |inst: &Inst, op: &Operand, set: &HashSet<Value>| {
        sites::regs_of(op)
            .into_iter()
            .next()
            .and_then(|r| inst.read(r))
            .is_some_and(|v| set.contains(&v))
    };

    let mut denom_sign_masks: HashSet<Value> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            if !region.w[b] {
                continue;
            }
            for ph in &p.blocks[b].phis {
                if ph.args.iter().any(|a| tv.t_num.contains(a)) {
                    changed |= tv.t_num.insert(ph.value);
                }
                if ph.args.iter().any(|a| tv.denom.contains(a)) {
                    changed |= tv.denom.insert(ph.value);
                }
                if ph.args.iter().any(|a| tv.bary_i_num.contains(a)) {
                    changed |= tv.bary_i_num.insert(ph.value);
                }
                if ph.args.iter().any(|a| tv.bary_j_num.contains(a)) {
                    changed |= tv.bary_j_num.insert(ph.value);
                }
                if ph.args.iter().any(|a| tv.t.contains(a)) {
                    changed |= tv.t.insert(ph.value);
                }
                if ph.args.iter().any(|a| tv.bary_i.contains(a)) {
                    changed |= tv.bary_i.insert(ph.value);
                }
                if ph.args.iter().any(|a| tv.bary_j.contains(a)) {
                    changed |= tv.bary_j.insert(ph.value);
                }
            }
            for inst in &p.blocks[b].insts {
                changed |= propagate_copy(inst, &mut tv.t_num);
                changed |= propagate_copy(inst, &mut tv.denom);
                changed |= propagate_copy(inst, &mut tv.bary_i_num);
                changed |= propagate_copy(inst, &mut tv.bary_j_num);
                changed |= propagate_copy(inst, &mut tv.rcp_denom);
                changed |= propagate_copy(inst, &mut tv.t);
                changed |= propagate_copy(inst, &mut tv.bary_i);
                changed |= propagate_copy(inst, &mut tv.bary_j);
                changed |= propagate_copy(inst, &mut tv.hit_kind);

                let name = inst.name();
                let Fields::Valu(v) = &inst.fields else {
                    continue;
                };
                if matches!(name, "v_rcp_f32" | "v_rcp_iflag_f32")
                    && v.src.first().is_some_and(|op| reads_set(inst, op, &tv.denom))
                {
                    changed |= inst.writes.iter().fold(false, |c, w| tv.rcp_denom.insert(w.1) | c);
                }
                if matches!(name, "v_mul_f32" | "v_mul_legacy_f32") && v.src.len() >= 2 {
                    let (a, c) = (&v.src[0], &v.src[1]);
                    let check_pair = |num: &HashSet<Value>, out: &mut HashSet<Value>| -> bool {
                        if (reads_set(inst, a, num) && reads_set(inst, c, &tv.rcp_denom))
                            || (reads_set(inst, c, num) && reads_set(inst, a, &tv.rcp_denom))
                        {
                            inst.writes.iter().fold(false, |ch, w| out.insert(w.1) | ch)
                        } else {
                            false
                        }
                    };
                    changed |= check_pair(&tv.t_num, &mut tv.t);
                    changed |= check_pair(&tv.bary_i_num, &mut tv.bary_i);
                    changed |= check_pair(&tv.bary_j_num, &mut tv.bary_j);
                }
                if name.starts_with("v_cmp_") && name.ends_with("_f32") && v.src.len() >= 2 {
                    let is_zero = |op: &Operand| operand_float(op).is_some_and(|f| f == 0.0);
                    if (reads_set(inst, &v.src[0], &tv.denom) && is_zero(&v.src[1]))
                        || (reads_set(inst, &v.src[1], &tv.denom) && is_zero(&v.src[0]))
                    {
                        for w in &inst.writes {
                            if matches!(w.0, Reg::S(_)) {
                                changed |= denom_sign_masks.insert(w.1);
                            }
                        }
                    }
                }
                if name == "v_cndmask_b32" && v.src.len() >= 2 {
                    let (k0, k1) = (sites::constant(&v.src[0]), sites::constant(&v.src[1]));
                    let is_hit_kind_pair = matches!((k0, k1), (Some(0xFE), Some(0xFF)) | (Some(0xFF), Some(0xFE)));
                    let mask_reg = match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                        _ => Reg::S(VCC),
                    };
                    if is_hit_kind_pair
                        && inst.read(mask_reg).is_some_and(|mv| denom_sign_masks.contains(&mv))
                    {
                        changed |= inst.writes.iter().fold(false, |c, w| tv.hit_kind.insert(w.1) | c);
                    }
                }
            }
        }
    }
    tv
}

/// Discovers `Tmin` by scanning float comparisons against computed hit distance `t` inside `W`.
fn discover_tmin(
    p: &Program,
    cfg: &Cfg,
    region: &Region,
    ray: [u8; 7],
    tv: &TriValues,
) -> Option<Tmin> {
    let mut found: Option<Tmin> = None;
    for &b in &cfg.rpo {
        if !region.w[b] {
            continue;
        }
        for inst in &p.blocks[b].insts {
            let name = inst.name();
            if !name.starts_with("v_cmp_") || !name.ends_with("_f32") {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            if v.src.len() < 2 {
                continue;
            }
            let reads_t = |op: &Operand| {
                sites::regs_of(op)
                    .into_iter()
                    .next()
                    .and_then(|r| inst.read(r))
                    .is_some_and(|val| tv.t.contains(&val))
            };
            let other = if reads_t(&v.src[0]) {
                &v.src[1]
            } else if reads_t(&v.src[1]) {
                &v.src[0]
            } else {
                continue;
            };
            // Skip `t < tmax` upper-bound comparisons.
            if *other == (Operand::Vector { reg: ray[0], dwords: 1 }) {
                continue;
            }
            // Skip `t == t` / `t != t` NaN checks.
            if reads_t(other) {
                continue;
            }
            let cand = if let Some(f) = operand_float(other) {
                if f == 0.0 {
                    Tmin::Const(0.0)
                } else if f > 0.0 && f.is_finite() {
                    Tmin::Const(f)
                } else {
                    return None;
                }
            } else if let Operand::Vector { reg, dwords: 1 } = *other {
                let written_in_w = p
                    .blocks
                    .iter()
                    .enumerate()
                    .filter(|(wb, _)| region.w[*wb])
                    .flat_map(|(_, blk)| blk.insts.iter())
                    .any(|i| i.write(Reg::V(reg)).is_some());
                if written_in_w {
                    // Could be `tmax` copied into another register or a dynamic bound.
                    continue;
                }
                Tmin::Reg {
                    reg,
                    test: inst.machine.offset,
                }
            } else {
                return None;
            };
            match (found, cand) {
                (None, c) => found = Some(c),
                (Some(prev), c) if tmin_eq(prev, c) => {}
                (Some(Tmin::Const(0.0)), Tmin::Reg { .. }) => found = Some(cand),
                (Some(Tmin::Reg { .. }), Tmin::Const(0.0)) => {}
                _ => return None,
            }
        }
    }
    found
}

/// Discovers the 8-bit instance mask tested against instance header `+48` bits `24..31`.
fn discover_mask(
    p: &Program,
    cfg: &Cfg,
    region: &Region,
    body: Option<&BodyRange>,
) -> Option<u32> {
    let in_body = |b: usize, i: usize| body.is_some_and(|r| r.contains(b, i));
    let mut inst48_vals: HashSet<Value> = HashSet::new();
    for &b in &cfg.rpo {
        if !region.w[b] {
            continue;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if in_body(b, i) {
                continue;
            }
            if inst.name() == "global_load_dword" && load_imm_offset(inst) == Some(48) {
                inst48_vals.extend(inst.writes.iter().map(|w| w.1));
            }
        }
    }
    if inst48_vals.is_empty() {
        return None;
    }

    let mut top_byte_vals: HashSet<Value> = HashSet::new();
    let mut found: Option<u32> = None;
    let mut record = |m: u32| -> bool {
        if m == 0 || m > 0xFF {
            return false;
        }
        match found {
            None => {
                found = Some(m);
                true
            }
            Some(prev) => prev == m,
        }
    };

    for &b in &cfg.rpo {
        if !region.w[b] {
            continue;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if in_body(b, i) {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            if !plain_valu(v) {
                continue;
            }
            let reads_from = |op: &Operand, set: &HashSet<Value>| {
                sites::regs_of(op)
                    .into_iter()
                    .next()
                    .and_then(|r| inst.read(r))
                    .is_some_and(|val| set.contains(&val))
            };
            match inst.name() {
                "v_and_b32" if v.src.len() >= 2 => {
                    let (src_op, k_op) = if reads_from(&v.src[0], &inst48_vals) {
                        (&v.src[0], &v.src[1])
                    } else if reads_from(&v.src[1], &inst48_vals) {
                        (&v.src[1], &v.src[0])
                    } else if reads_from(&v.src[0], &top_byte_vals) {
                        let Some(m) = sites::constant(&v.src[1]) else {
                            return None;
                        };
                        if !record(m) {
                            return None;
                        }
                        continue;
                    } else if reads_from(&v.src[1], &top_byte_vals) {
                        let Some(m) = sites::constant(&v.src[0]) else {
                            return None;
                        };
                        if !record(m) {
                            return None;
                        }
                        continue;
                    } else {
                        continue;
                    };
                    let _ = src_op;
                    let Some(k) = sites::constant(k_op) else {
                        // Dynamic non-constant instance mask -> fail closed.
                        return None;
                    };
                    if k & 0x00FF_FFFF == 0 && k >> 24 != 0 && !record(k >> 24) {
                        return None;
                    }
                }
                "v_lshrrev_b32" if v.src.len() >= 2 => {
                    if sites::constant(&v.src[0]) == Some(24)
                        && reads_from(&v.src[1], &inst48_vals)
                    {
                        top_byte_vals.extend(inst.writes.iter().map(|w| w.1));
                    }
                }
                "v_bfe_u32" if v.src.len() >= 3 => {
                    if reads_from(&v.src[0], &inst48_vals)
                        && let (Some(off), Some(width)) =
                            (sites::constant(&v.src[1]), sites::constant(&v.src[2]))
                    {
                        if off == 24 && width == 8 {
                            top_byte_vals.extend(inst.writes.iter().map(|w| w.1));
                        } else if off >= 24 && off < 32 && width == 1 {
                            if !record(1u32 << (off - 24)) {
                                return None;
                            }
                        }
                    }
                }
                "v_cmp_ne_u32" | "v_cmp_eq_u32" if v.src.len() >= 2 => {
                    if (reads_from(&v.src[0], &top_byte_vals) && sites::constant(&v.src[1]) == Some(0))
                        || (reads_from(&v.src[1], &top_byte_vals)
                            && sites::constant(&v.src[0]) == Some(0))
                    {
                        if !record(0xFF) {
                            return None;
                        }
                    }
                }
                "v_cmp_ge_u32" | "v_cmp_lt_u32" if v.src.len() >= 2 => {
                    if (reads_from(&v.src[0], &inst48_vals)
                        && sites::constant(&v.src[1]) == Some(0x0100_0000))
                        || (reads_from(&v.src[1], &inst48_vals)
                            && sites::constant(&v.src[0]) == Some(0x0100_0000))
                    {
                        if !record(0xFF) {
                            return None;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    found
}

/// Discovers D3D12 ray flags (`FORCE_OPAQUE`, `FORCE_NON_OPAQUE`,
/// `ACCEPT_FIRST_HIT_AND_END_SEARCH`, `CULL_BACK_FACING_TRIANGLES`, `CULL_FRONT_FACING_TRIANGLES`).
fn discover_flags(
    p: &Program,
    cfg: &Cfg,
    region: &Region,
    ray: [u8; 7],
    tv: &TriValues,
    body: Option<&DiscoveredBody>,
    hit_reg: u8,
) -> Option<u32> {
    let in_body = |b: usize, i: usize| body.is_some_and(|bd| bd.range.contains(b, i));
    let mut flags = 0u32;

    // 1. Face culling: inspect constant cull multiplier on `t_denom`.
    let mut saw_cull_mul = false;
    let mut cull_flag: Option<u32> = None;
    for &b in &cfg.rpo {
        if !region.w[b] {
            continue;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if in_body(b, i) {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            if !matches!(inst.name(), "v_mul_f32" | "v_mul_legacy_f32") || v.src.len() < 2 {
                continue;
            }
            let reads_denom = |op: &Operand| {
                sites::regs_of(op)
                    .into_iter()
                    .next()
                    .and_then(|r| inst.read(r))
                    .is_some_and(|val| tv.denom.contains(&val))
            };
            let k_op = if reads_denom(&v.src[0]) {
                &v.src[1]
            } else if reads_denom(&v.src[1]) {
                &v.src[0]
            } else {
                continue;
            };
            let Some(k) = operand_float(k_op) else {
                // Non-constant cull multiplier (dynamic ray flags) -> fail closed.
                return None;
            };
            let f = if k == 0.0 {
                0
            } else if k == 1.0 {
                CULL_BACK_FACING_TRIANGLES
            } else if k == -1.0 {
                CULL_FRONT_FACING_TRIANGLES
            } else {
                continue;
            };
            saw_cull_mul = true;
            if let Some(prev) = cull_flag {
                if prev != f {
                    return None;
                }
            } else {
                cull_flag = Some(f);
            }
        }
    }
    if saw_cull_mul {
        flags |= cull_flag.unwrap_or(0);
    }

    // 2. Opacity: opaque walk without body -> FORCE_OPAQUE; walk with body -> check bypass.
    match body {
        None => {
            // Confirm no triangle opaque-bit (+48) or instance flag (+52) test inside W gates commit.
            let has_opacity_load = p
                .blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| region.w[*b])
                .flat_map(|(_, blk)| blk.insts.iter())
                .any(|inst| {
                    inst.name() == "global_load_dword" && load_imm_offset(inst) == Some(52)
                });
            if has_opacity_load {
                return None;
            }
            flags |= FORCE_OPAQUE;
        }
        Some(bd) => {
            // If `body` has no opaque bypass branch jumping around C, force non-opaque.
            let c_block = bd.range.c.0;
            let j_block = bd.range.j.0;
            let has_bypass_to_commit = p.blocks.iter().enumerate().any(|(b, blk)| {
                region.w[b]
                    && !bd.range.blocks[b]
                    && b != c_block
                    && blk.exit.successors().iter().any(|&s| s == j_block)
            });
            if !has_bypass_to_commit {
                flags |= FORCE_NON_OPAQUE;
            }
        }
    }

    // 3. Accept-first-hit vs closest-hit:
    //    If commit writes `hit_reg` and directly jumps to X (or exits without shortening `tmax`),
    //    set `ACCEPT_FIRST_HIT_AND_END_SEARCH`. If it updates `ray[0]` (`tmax`) from `t`, it is
    //    closest-hit.
    let updates_tmax_from_t = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| region.w[*b])
        .flat_map(|(b, blk)| blk.insts.iter().enumerate().map(move |(i, ins)| (b, i, ins)))
        .any(|(b, i, inst)| {
            !in_body(b, i)
                && inst.write(Reg::V(ray[0])).is_some()
                && inst.reads.iter().any(|&(_, val)| tv.t.contains(&val))
        });
    let commit_jumps_to_exit = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| region.w[*b])
        .any(|(b, blk)| {
            let writes_hit = blk
                .insts
                .iter()
                .enumerate()
                .any(|(i, inst)| !in_body(b, i) && inst.write(Reg::V(hit_reg)).is_some());
            writes_hit && blk.exit.successors().iter().any(|&s| s == region.x)
        });
    if commit_jumps_to_exit && !updates_tmax_from_t {
        flags |= ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Some(flags)
}

#[derive(Clone)]
struct BodyRange {
    c: (usize, usize),
    j: (usize, usize),
    blocks: Vec<bool>,
}

impl BodyRange {
    fn contains(&self, b: usize, i: usize) -> bool {
        self.blocks[b] && (b != self.c.0 || i >= self.c.1) && (b != self.j.0 || i < self.j.1)
    }
}

struct DiscoveredBody {
    range: BodyRange,
    c_off: usize,
    j_off: usize,
    decision: u8,
    commit: Commit,
    commit_dst: u8,
    candidates: Vec<(u8, Meaning)>,
    loads: Vec<(usize, Field)>,
}

/// Checks if an instruction is forbidden inside a candidate body (matching `sites::check_body`).
fn forbidden_in_body(inst: &Inst) -> bool {
    is_bvh_test(inst)
        || matches!(inst.fields, Fields::Ds { .. } | Fields::Smem { .. })
        || sites::across_lanes(inst)
}

/// Discovers a candidate body `(C, J)` inside `W` anchored at a commit `v_cndmask_b32`.
fn discover_body(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    tv: &TriValues,
) -> Option<DiscoveredBody> {
    // Search for `v_cndmask_b32` whose mask comes from `v_cmp_{eq,ne}_{u32,i32}` of `decision` vs const.
    let mut best: Option<DiscoveredBody> = None;
    for &jb in &cfg.rpo {
        if !region.w[jb] || jb == region.e {
            continue;
        }
        let insts = &p.blocks[jb].insts;
        for (sel_i, sel) in insts.iter().enumerate() {
            if sel.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(sv) = &sel.fields else {
                continue;
            };
            if !plain_valu(sv) || sv.src[0] == sv.src[1] {
                continue;
            }
            let mask_reg = match sv.src.get(2) {
                Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                _ => Reg::S(VCC),
            };
            let Some(mask_val) = sel.read(mask_reg) else {
                continue;
            };
            let Some(&(cb, ci)) = defs.inst.get(&mask_val) else {
                continue;
            };
            if cb != jb || ci > sel_i {
                continue;
            }
            let cmp = &p.blocks[cb].insts[ci];
            let eq = match cmp.name() {
                "v_cmp_eq_u32" | "v_cmp_eq_i32" => true,
                "v_cmp_ne_u32" | "v_cmp_ne_i32" => false,
                _ => continue,
            };
            let Fields::Valu(cv) = &cmp.fields else {
                continue;
            };
            if !plain_valu(cv) || cv.src.len() < 2 {
                continue;
            }
            let (decision, val) = match (&cv.src[0], &cv.src[1]) {
                (&Operand::Vector { reg, dwords: 1 }, c) => match sites::constant(c) {
                    Some(k) => (reg, k),
                    None => continue,
                },
                (c, &Operand::Vector { reg, dwords: 1 }) => match sites::constant(c) {
                    Some(k) => (reg, k),
                    None => continue,
                },
                _ => continue,
            };
            // Determine which side is candidate vs committed register.
            let Some(Reg::V(dst_reg)) = sel.writes.first().map(|w| w.0) else {
                continue;
            };
            let (on_set, cand_reg) = match (&sv.src[0], &sv.src[1]) {
                (&Operand::Vector { reg: r0, dwords: 1 }, &Operand::Vector { reg: r1, dwords: 1 }) => {
                    if r0 == dst_reg && r1 != dst_reg {
                        (true, r1)
                    } else if r1 == dst_reg && r0 != dst_reg {
                        (false, r0)
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            let commit = if eq == on_set {
                Commit::Eq(val)
            } else {
                Commit::Ne(val)
            };
            let ji = sel_i;
            // Walk backward inside `jb` to find body start `c` (same block or preceding blocks inside W).
            let mut c_pos = (jb, 0);
            for k in (0..ji).rev() {
                if forbidden_in_body(&insts[k]) {
                    c_pos = (jb, k + 1);
                    break;
                }
            }
            // Also check single-block body writing decision register.
            if c_pos.1 >= ji {
                continue;
            }
            let mut blocks = vec![false; p.blocks.len()];
            blocks[jb] = true;
            let range = BodyRange {
                c: c_pos,
                j: (jb, ji),
                blocks,
            };
            if !insts[range.c.1..range.j.1]
                .iter()
                .any(|i| i.write(Reg::V(decision)).is_some())
            {
                continue;
            }
            if insts[range.c.1..range.j.1]
                .iter()
                .any(|i| i.write(Reg::V(cand_reg)).is_some())
            {
                continue;
            }
            // Classify candidate inputs read by body from outside body.
            let walk_defs_before = collect_defs_outside_body(p, &region.w, &range);
            let mut body_reads: Vec<Reg> = Vec::new();
            for ins in &insts[range.c.1..range.j.1] {
                for r in ir::operand_reads(p, ins) {
                    if r != Reg::S(EXEC) && !body_reads.contains(&r) {
                        body_reads.push(r);
                    }
                }
            }
            let mut candidates: Vec<(u8, Meaning)> = Vec::new();
            let mut cand_loads: Vec<(usize, Field)> = Vec::new();
            let mut ok = true;
            for r in body_reads {
                if !walk_defs_before.contains(&r) {
                    continue;
                }
                let Reg::V(v) = r else {
                    ok = false;
                    break;
                };
                if v == cand_reg {
                    candidates.push((v, Meaning::Hit));
                } else if is_reg_in_value_set(p, &region.w, &range, v, &tv.t) {
                    candidates.push((v, Meaning::T));
                } else if is_reg_in_value_set(p, &region.w, &range, v, &tv.hit_kind) {
                    candidates.push((v, Meaning::HitKind));
                } else if is_reg_in_value_set(p, &region.w, &range, v, &tv.bary_i) {
                    candidates.push((v, Meaning::BaryI));
                } else if is_reg_in_value_set(p, &region.w, &range, v, &tv.bary_j) {
                    candidates.push((v, Meaning::BaryJ));
                } else if is_instance_ptr_in_body(p, defs, &insts[range.c.1..range.j.1], v) {
                    candidates.push((v, Meaning::Instance));
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || !candidates.iter().any(|c| c.1 == Meaning::Hit) {
                continue;
            }
            // Classify field loads inside `[C, J)`.
            let cand_ptrs: HashSet<Value> = collect_body_ptr_values(
                p,
                &region.w,
                &range,
                &candidates,
            );
            let mut base_vals = HashSet::new();
            for ins in &insts[range.c.1..range.j.1] {
                if ins.name() != "global_load_dword" {
                    continue;
                }
                let Some(off) = const_offset_from(p, defs, ins, &cand_ptrs)
                    .or_else(|| const_offset_from(p, defs, ins, &base_vals))
                else {
                    continue;
                };
                let is_base_derived = const_offset_from(p, defs, ins, &base_vals).is_some();
                let field = match (off, is_base_derived) {
                    (48, false) if is_tri_ptr_load(p, defs, ins, cand_reg) => Field::Geometry,
                    (48, false) => Field::InstanceId,
                    (52, false) if is_tri_ptr_load(p, defs, ins, cand_reg) => Field::Primitive,
                    (56, false) if is_tri_ptr_load(p, defs, ins, cand_reg) => Field::Primitive,
                    (52, false) => Field::Contribution,
                    (56 | 60, false) => {
                        base_vals.extend(ins.writes.iter().map(|w| w.1));
                        Field::Base
                    }
                    (112, false) => Field::InstanceIndex,
                    _ => {
                        ok = false;
                        break;
                    }
                };
                cand_loads.push((ins.machine.offset, field));
            }
            if !ok {
                continue;
            }
            if best.is_some() {
                // Ambiguous multiple commit selects inside one walk -> fail closed.
                return None;
            }
            best = Some(DiscoveredBody {
                c_off: insts[range.c.1].machine.offset,
                j_off: insts[range.j.1].machine.offset,
                range,
                decision,
                commit,
                commit_dst: dst_reg,
                candidates,
                loads: cand_loads,
            });
        }
    }
    best
}

fn collect_defs_outside_body(p: &Program, w: &[bool], body: &BodyRange) -> HashSet<Reg> {
    let mut set = HashSet::new();
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for (i, inst) in blk.insts.iter().enumerate() {
            if !body.contains(b, i) {
                for &(r, _) in &inst.writes {
                    set.insert(r);
                }
            }
        }
    }
    set
}

fn is_reg_in_value_set(
    p: &Program,
    w: &[bool],
    body: &BodyRange,
    reg: u8,
    set: &HashSet<Value>,
) -> bool {
    p.blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| w[*b])
        .flat_map(|(b, blk)| blk.insts.iter().enumerate().map(move |(i, ins)| (b, i, ins)))
        .any(|(b, i, ins)| !body.contains(b, i) && ins.write(Reg::V(reg)).is_some_and(|v| set.contains(&v)))
}

fn is_instance_ptr_in_body(p: &Program, defs: &DefMap, body_insts: &[Inst], reg: u8) -> bool {
    let _ = (p, defs);
    body_insts.iter().any(|ins| {
        ins.name() == "global_load_dword"
            && matches!(load_imm_offset(ins), Some(48 | 52 | 56 | 60 | 112))
            && ins.read(Reg::V(reg)).is_some()
    })
}

fn is_tri_ptr_load(p: &Program, defs: &DefMap, ins: &Inst, tri_reg: u8) -> bool {
    let _ = (p, defs);
    ins.read(Reg::V(tri_reg)).is_some()
}

fn collect_body_ptr_values(
    p: &Program,
    w: &[bool],
    body: &BodyRange,
    candidates: &[(u8, Meaning)],
) -> HashSet<Value> {
    let mut vals = HashSet::new();
    let ptr_regs: Vec<u8> = candidates
        .iter()
        .filter(|&&(_, m)| matches!(m, Meaning::Hit | Meaning::Instance))
        .map(|&(r, _)| r)
        .collect();
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for (i, ins) in blk.insts.iter().enumerate() {
            if !body.contains(b, i) {
                for &r in &ptr_regs {
                    vals.extend(ins.write(Reg::V(r)));
                }
            }
        }
    }
    vals
}

/// Computes registers defined in `W` (outside `body`) that are live at exit `X`.
fn live_out_of_walk(
    p: &Program,
    region: &Region,
    body: Option<&BodyRange>,
) -> HashSet<Reg> {
    let n = p.blocks.len();
    let mut live_in: Vec<HashSet<Reg>> = vec![HashSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if region.w[b] {
                continue;
            }
            let mut now = HashSet::new();
            for s in p.blocks[b].exit.successors() {
                if !region.w[s] {
                    now.extend(live_in[s].iter().copied());
                }
            }
            for inst in p.blocks[b].insts.iter().rev() {
                for &(r, _) in &inst.writes {
                    now.remove(&r);
                }
                for r in ir::operand_reads(p, inst) {
                    now.insert(r);
                }
            }
            if now != live_in[b] {
                live_in[b] = now;
                changed = true;
            }
        }
    }
    let mut walk_defs = HashSet::new();
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| region.w[*b]) {
        if body.is_none() {
            walk_defs.extend(blk.phis.iter().map(|ph| ph.reg));
        }
        for (i, ins) in blk.insts.iter().enumerate() {
            if body.is_none_or(|r| !r.contains(b, i)) {
                walk_defs.extend(ins.writes.iter().map(|w| w.0));
            }
        }
    }
    live_in[region.x]
        .iter()
        .copied()
        .filter(|r| *r != Reg::S(EXEC) && *r != Reg::S(VCC) && walk_defs.contains(r))
        .collect()
}

/// Checks whether register `v` is initialized to literal 0 in the block immediately entering `E`
/// (or inside `E` before the loop uses it) and updated by `v_add_u32` +1 inside `W`.
fn is_iter_counter(p: &Program, region: &Region, v: u8) -> bool {
    let reg = Reg::V(v);
    let init_zero = p.blocks[region.e]
        .insts
        .iter()
        .find_map(|i| {
            if i.write(reg).is_some() {
                match &i.fields {
                    Fields::Valu(val) if i.name() == "v_mov_b32" => {
                        Some(sites::constant(&val.src[0]) == Some(0))
                    }
                    _ => Some(false),
                }
            } else {
                None
            }
        })
        .unwrap_or_else(|| {
            p.blocks[region.e]
                .preds
                .iter()
                .filter(|&&q| !region.w[q])
                .all(|&q| {
                    p.blocks[q].insts.iter().rev().find_map(|i| {
                        if i.write(reg).is_some() {
                            match &i.fields {
                                Fields::Valu(val) if i.name() == "v_mov_b32" => {
                                    Some(sites::constant(&val.src[0]) == Some(0))
                                }
                                _ => Some(false),
                            }
                        } else {
                            None
                        }
                    }) == Some(true)
                })
        });
    let inc = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| region.w[*b])
        .flat_map(|(_, blk)| blk.insts.iter())
        .any(|i| {
            i.write(reg).is_some()
                && matches!(i.name(), "v_add_u32" | "v_add_co_u32" | "v_add_nc_u32")
                && matches!(&i.fields, Fields::Valu(val) if val.src.len() >= 2 && (sites::constant(&val.src[0]) == Some(1) || sites::constant(&val.src[1]) == Some(1)))
        });
    init_zero && inc
}

/// Checks whether every read of VGPR `v` after `X` (outside `W`) is a committed-status test
/// (`== 0`, `!= 0`, `& 4`).
fn used_only_as_status_test(p: &Program, region: &Region, v: u8) -> bool {
    let reg = Reg::V(v);
    let mut seen_read = false;
    let mut seen_other = false;
    let mut work = vec![region.x];
    let mut visited = vec![false; p.blocks.len()];
    while let Some(b) = work.pop() {
        if region.w[b] || std::mem::replace(&mut visited[b], true) {
            continue;
        }
        let mut killed = false;
        for inst in &p.blocks[b].insts {
            if ir::operand_reads(p, inst).contains(&reg) {
                seen_read = true;
                if !sites::status_test(inst, reg) {
                    seen_other = true;
                }
            }
            if inst.write(reg).is_some() {
                killed = true;
                break;
            }
        }
        if !killed {
            work.extend(p.blocks[b].exit.successors());
        }
    }
    seen_read && !seen_other
}

/// Classifies live-out registers and (for candidate-body walks) post-`X` committed field loads.
fn classify_outputs_and_loads(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    ray: [u8; 7],
    tv: &TriValues,
    body: Option<&DiscoveredBody>,
) -> Option<(Vec<(u8, Meaning)>, Vec<(usize, Field)>, u8)> {
    let body_range = body.map(|b| &b.range);
    let live = live_out_of_walk(p, region, body_range);
    let mut outputs: Vec<(u8, Meaning)> = Vec::new();
    let mut hit_reg: Option<u8> = body.map(|b| b.commit_dst);

    let mut live_sorted: Vec<Reg> = live.into_iter().collect();
    live_sorted.sort_unstable();

    for r in live_sorted {
        let Reg::V(v) = r else {
            // Live-out SGPR defined inside walk -> fail closed unless sites::exec_kept handles EXEC.
            return None;
        };
        if hit_reg == Some(v) {
            outputs.push((v, Meaning::Hit));
            continue;
        }
        if v == ray[0] {
            let writes_t = p
                .blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| region.w[*b])
                .flat_map(|(_, blk)| blk.insts.iter())
                .any(|i| i.write(Reg::V(v)).is_some() && i.reads.iter().any(|&(_, val)| tv.t.contains(&val)));
            if writes_t {
                outputs.push((v, Meaning::CommittedTOrEntry));
                continue;
            }
        }
        if is_iter_counter(p, region, v) {
            outputs.push((v, Meaning::Zero));
            continue;
        }
        if body.is_none() && hit_reg.is_none() && used_only_as_status_test(p, region, v) {
            hit_reg = Some(v);
            outputs.push((v, Meaning::Hit));
            continue;
        }
        if body.is_some() {
            let dummy_range = BodyRange {
                c: (usize::MAX, 0),
                j: (usize::MAX, 0),
                blocks: vec![false; p.blocks.len()],
            };
            let check_range = body_range.unwrap_or(&dummy_range);
            if is_reg_in_value_set(p, &region.w, check_range, v, &tv.hit_kind) {
                outputs.push((v, Meaning::HitKind));
                continue;
            }
            if is_reg_in_value_set(p, &region.w, check_range, v, &tv.bary_i) {
                outputs.push((v, Meaning::BaryI));
                continue;
            }
            if is_reg_in_value_set(p, &region.w, check_range, v, &tv.bary_j) {
                outputs.push((v, Meaning::BaryJ));
                continue;
            }
        }
        return None;
    }

    // Require exactly one `Meaning::Hit` output.
    let hit_reg = hit_reg?;
    if !outputs.iter().any(|&(r, m)| r == hit_reg && m == Meaning::Hit) {
        if outputs.iter().any(|&(r, _)| r == hit_reg) {
            return None;
        }
        outputs.push((hit_reg, Meaning::Hit));
    }
    if outputs.iter().filter(|o| o.1 == Meaning::Hit).count() != 1 {
        return None;
    }

    // Discover post-X committed field loads (only allowed when a candidate body is present).
    let mut loads = Vec::new();
    if body.is_some() {
        let mut ptr_vals = HashSet::new();
        for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| region.w[*b]) {
            for (i, ins) in blk.insts.iter().enumerate() {
                if body_range.is_some_and(|r| r.contains(b, i)) {
                    continue;
                }
                for &(r, m) in &outputs {
                    if matches!(m, Meaning::Hit | Meaning::Instance) {
                        ptr_vals.extend(ins.write(Reg::V(r)));
                    }
                }
            }
        }
        let mut base_vals = HashSet::new();
        for &b in &cfg.rpo {
            if region.w[b] {
                continue;
            }
            for ins in &p.blocks[b].insts {
                if ins.name() != "global_load_dword" {
                    continue;
                }
                let Some(off) = const_offset_from(p, defs, ins, &ptr_vals)
                    .or_else(|| const_offset_from(p, defs, ins, &base_vals))
                else {
                    continue;
                };
                let field = match off {
                    48 if is_tri_ptr_load(p, defs, ins, hit_reg) => Field::Geometry,
                    48 => Field::InstanceId,
                    52 | 56 if is_tri_ptr_load(p, defs, ins, hit_reg) => Field::Primitive,
                    52 => Field::Contribution,
                    56 | 60 => {
                        base_vals.extend(ins.writes.iter().map(|w| w.1));
                        Field::Base
                    }
                    112 => Field::InstanceIndex,
                    _ => return None,
                };
                loads.push((ins.machine.offset, field));
            }
        }
    }

    Some((outputs, loads, hit_reg))
}

fn lift_one_test(
    p: &Program,
    res: &Resources,
    cfg: &Cfg,
    defs: &DefMap,
    test_site: (usize, usize),
) -> Option<(Site, Vec<bool>, Vec<(usize, usize)>)> {
    let region = discover_region(p, cfg, test_site)?;
    let test_inst = &p.blocks[region.test.0].insts[region.test.1];
    let ray = extract_ray(test_inst, region.bottom)?;
    let dst = extract_bvh_dst(test_inst)?;
    let (view_off, view_words) = discover_view(p, cfg, defs, res, &region)?;
    let roots = discover_roots(p, cfg, defs, &region, &view_words)?;
    let tv = analyze_tri_values(p, cfg, &region, dst);
    let body = discover_body(p, cfg, defs, &region, &tv);
    let tmin = discover_tmin(p, cfg, &region, ray, &tv)?;
    let mask = discover_mask(p, cfg, &region, body.as_ref().map(|b| &b.range))?;
    let (outputs, loads, hit_reg) =
        classify_outputs_and_loads(p, cfg, defs, &region, ray, &tv, body.as_ref())?;
    let flags = discover_flags(p, cfg, &region, ray, &tv, body.as_ref(), hit_reg)?;

    let body_site = body.map(|b| Body {
        c: b.c_off,
        j: b.j_off,
        decision: b.decision,
        commit: b.commit,
        candidates: intern_meanings(b.candidates),
        loads: intern_fields(b.loads),
    });
    let site = Site {
        entry: p.blocks[region.e].offset,
        exit: p.blocks[region.x].offset,
        test: p.blocks[region.test.0].insts[region.test.1].machine.offset,
        bottom: region
            .bottom
            .map(|(bb, bi)| p.blocks[bb].insts[bi].machine.offset),
        ray,
        view: view_off,
        roots: intern_usizes(roots),
        flags,
        mask,
        tmin,
        outputs: intern_meanings(outputs),
        loads: intern_fields(loads),
        body: body_site,
        pair: None,
    };
    let mut covered = vec![region.test];
    if let Some(b) = region.bottom {
        covered.push(b);
    }
    Some((site, region.w, covered))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, resource, structure};

    // ---- Minimal GFX10/RDNA2 machine-word encoders for synthetic unit tests ----
    const S_ENDPGM: u32 = 0xBF81_0000;
    const EXEC_LO: u32 = 126;
    const VCC_LO: u32 = 106;

    const fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
    }
    const fn s_add_u32(sdst: u32, src0: u32, src1: u32) -> u32 {
        0x8000_0000 | 0x00 << 23 | sdst << 16 | src1 << 8 | src0
    }
    const fn s_load_dwordx4(dst: u32, base: u32) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | dst << 6 | (base >> 1), 125 << 25]
    }
    const fn s_load_dword_off(dst: u32, base: u32, off: u32) -> [u32; 2] {
        [
            0x3D << 26 | dst << 6 | (base >> 1),
            125 << 25 | (off & 0x1F_FFFF),
        ]
    }
    const fn s_branch(simm16: i16) -> u32 {
        0xBF82_0000 | (simm16 as u16 as u32)
    }
    const fn s_cbranch_execz(simm16: i16) -> u32 {
        0xBF88_0000 | (simm16 as u16 as u32)
    }
    const fn s_cbranch_vccnz(simm16: i16) -> u32 {
        0xBF87_0000 | (simm16 as u16 as u32)
    }
    const fn v_mov_b32(vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | 0x01 << 9 | src0
    }
    const fn v_rcp_f32(vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | 0x2A << 9 | src0
    }
    const fn v_add_co_u32_imm(vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        // VOP2 v_add_nc_u32_e32 = op 0x25
        0x0000_0000 | 0x25 << 25 | vdst << 17 | vsrc1 << 9 | src0
    }
    const fn v_mul_f32(vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        0x0000_0000 | 0x08 << 25 | vdst << 17 | vsrc1 << 9 | src0
    }
    const fn v_and_b32(vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        0x0000_0000 | 0x1B << 25 | vdst << 17 | vsrc1 << 9 | src0
    }
    const fn v_cndmask_b32(vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        0x0000_0000 | 0x01 << 25 | vdst << 17 | vsrc1 << 9 | src0
    }
    const fn v_cmp_eq_u32_vcc(src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | 0xC2 << 17 | vsrc1 << 9 | src0
    }
    const fn v_cmp_ne_u32_vcc(src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | 0xC5 << 17 | vsrc1 << 9 | src0
    }
    const fn v_cmp_le_f32_vcc(src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | 0x03 << 17 | vsrc1 << 9 | src0
    }
    const fn v_cmp_lt_f32_vcc(src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | 0x01 << 17 | vsrc1 << 9 | src0
    }
    const fn global_load_dword(vdst: u32, vaddr: u32, off: u32) -> [u32; 2] {
        // FLAT/GLOBAL (0xDC = 0x37 << 2), seg=2 (global), op=0x0C (load_dword), saddr=NULL(0x7D)
        [
            0xDC00_0000 | 2 << 14 | 0x0C << 18 | (off & 0x0FFF),
            vdst << 24 | 0x7D << 16 | vaddr,
        ]
    }
    const fn image_bvh64_intersect_ray(dst: u32, rsrc: u32, addr_regs: [u32; 12]) -> [u32; 5] {
        // MIMG (0xF0 = 0x3C << 2), op=0xE7 => bit 0 = 1, bits 24:18 = 0x67,
        // r128 (bit 15) = 1 (4-SGPR descriptor), dmask=0xF (bits 11:8),
        // nsaddr (bits 2:1) = 3 => 5 dwords (w0..w4).
        [
            0xF000_0000 | 0x67 << 18 | 1 << 15 | 0xF << 8 | 3 << 1 | 1,
            addr_regs[0] | dst << 8 | (rsrc >> 2) << 16,
            addr_regs[1] | addr_regs[2] << 8 | addr_regs[3] << 16 | addr_regs[4] << 24,
            addr_regs[5] | addr_regs[6] << 8 | addr_regs[7] << 16 | addr_regs[8] << 24,
            addr_regs[9] | addr_regs[10] << 8 | addr_regs[11] << 16,
        ]
    }
    const fn buffer_store_dword(vdata: u32, srsrc: u32) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18,
            (vdata << 8) | 0x80 << 24 | (srsrc >> 2) << 16,
        ]
    }

    struct LiftGuard(Option<LiftMode>);
    impl Drop for LiftGuard {
        fn drop(&mut self) {
            TEST_AUTO_BVH_LIFT.set(self.0);
        }
    }
    fn with_lift_mode<R>(mode: LiftMode, f: impl FnOnce() -> R) -> R {
        let _g = LiftGuard(TEST_AUTO_BVH_LIFT.replace(Some(mode)));
        f()
    }

    /// Builds a minimal synthetic wave32 compute shader with a single RDNA2 BVH4 traversal
    /// loop (`image_bvh64_intersect_ray`), root pointer load at +48, instance mask check
    /// (`+48 & 0x4000_0000`), cull multiplier (`0.0`, `1.0`, or `-1.0`), `tmin` check (`0.0`),
    /// and status test after exit.
    ///
    /// - `malformed_store`: if true, inserts a `global_store` inside the loop (must fail closed!).
    /// - `dynamic_mask`: if true, uses a VGPR mask instead of literal `0x4000_0000` (must fail closed!).
    /// - `with_t_out`: if true, also exports committed `t` (`v8`) after X so `CommittedRayT` is emitted!
    /// - `with_inf_tmax`: if true, loads `+Inf` (`0x7F80_0000`) into `tmax` (`v8`).
    fn build_synthetic_bvh64(
        malformed_store: bool,
        dynamic_mask: bool,
        cull_mult_bits: u32,
        with_t_out: bool,
        with_inf_tmax: bool,
    ) -> (NativeProgram, Program) {
        let mut w: Vec<u32> = Vec::new();
        // High half of table base s[4:5] is 0 (matching real RDNA2 table descriptor loads).
        w.push(s_mov_b32(5, 0x80));
        // Prologue:
        // s[8:11] = structure view loaded from table s4 (+0)
        w.extend(s_load_dwordx4(8, 4));
        // s12 = root pointer at view + 48
        w.extend(s_load_dword_off(12, 8, 48));
        // v0 = node_ptr.lo from s8, v1 = node_ptr.hi from s9
        w.push(v_mov_b32(0, 8));
        w.push(v_mov_b32(1, 9));
        // Ray inputs: tmax=v8, orig=(v9,v10,v11), dir=(v12,v13,v14), inv=(v15,v16,v17)
        w.push(v_mov_b32(8, 255)); // literal
        w.push(if with_inf_tmax {
            0x7F80_0000
        } else {
            100.0_f32.to_bits()
        });
        for r in 9..=11u32 {
            w.push(v_mov_b32(r, 128)); // 0.0
        }
        w.push(v_mov_b32(12, 128));
        w.push(v_mov_b32(13, 128));
        w.push(v_mov_b32(14, 242)); // 1.0
        w.push(v_mov_b32(15, 242));
        w.push(v_mov_b32(16, 242));
        w.push(v_mov_b32(17, 242));
        // v7 = committed hit pointer = 0
        w.push(v_mov_b32(7, 128));
        // v24 = dynamic mask if requested
        if dynamic_mask {
            w.push(v_mov_b32(24, 129));
        }
        // Save EXEC before entering the walk (matching real RDNA2 compiled inline RT loops).
        w.push(s_mov_b32(13, EXEC_LO));

        // Loop header (E):
        let e_idx = w.len();
        // image_bvh64_intersect_ray v[18:21], v[0,1,8..17], s[8:11]
        w.extend(image_bvh64_intersect_ray(
            18,
            8,
            [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ));
        // v22 = rcp(v19) (denom), v23 = v18 * v22 (t = t_num / t_denom)
        w.push(v_rcp_f32(22, 256 + 19));
        w.push(v_mul_f32(23, 22, 256 + 18));
        // cull test: v25 = v19 * cull_mult (literal)
        w.push(v_mul_f32(25, 19, 255));
        w.push(cull_mult_bits);
        // tmin test: v_cmp_le_f32 vcc, 0.0, v23
        w.push(v_cmp_le_f32_vcc(128, 23));
        // instance +48 load & mask check (v26 = global_load_dword v[0:1] + 48)
        w.extend(global_load_dword(26, 0, 48));
        if dynamic_mask {
            w.push(v_and_b32(27, 26, 256 + 24));
        } else {
            w.push(v_and_b32(27, 26, 255));
            w.push(0x4000_0000);
        }
        w.push(v_cmp_ne_u32_vcc(128, 27));
        if malformed_store {
            // Forbidden store inside walk!
            w.extend(buffer_store_dword(7, 8));
        }
        // Conditional commit (branch to commit block or continue backedge)
        if with_t_out {
            // Closest-hit: update v8 (tmax) = v23 (t) and v7 = v0, then backedge or exit
            let br_exit_idx = w.len();
            w.push(0); // patched s_cbranch_vccnz -> exit
            w.push(v_mov_b32(7, 256 + 0));
            w.push(v_mov_b32(8, 256 + 23));
            let back_idx = w.len();
            let back_rel = (e_idx as i32) - (back_idx as i32 + 1);
            w.push(s_branch(back_rel as i16));
            let x_idx = w.len();
            let exit_rel = (x_idx as i32) - (br_exit_idx as i32 + 1);
            w[br_exit_idx] = s_cbranch_vccnz(exit_rel as i16);
        } else {
            // Accept-first-hit: if miss, loop back; if hit, commit v7 = v0 and exit directly to X!
            let br_loop_idx = w.len();
            w.push(0); // patched s_cbranch_execz -> loop back
            w.push(v_mov_b32(7, 256 + 0));
            let br_x_idx = w.len();
            w.push(0); // patched s_branch -> X
            let back_idx = w.len();
            let loop_rel = (back_idx as i32) - (br_loop_idx as i32 + 1);
            w[br_loop_idx] = s_cbranch_execz(loop_rel as i16);
            // Restore EXEC at latch and branch to E
            w.push(s_mov_b32(EXEC_LO, 13));
            let latch_br_idx = w.len();
            let back_rel = (e_idx as i32) - (latch_br_idx as i32 + 1);
            w.push(s_branch(back_rel as i16));
            let x_idx = w.len();
            let x_rel = (x_idx as i32) - (br_x_idx as i32 + 1);
            w[br_x_idx] = s_branch(x_rel as i16);
        }

        // Exit block (X): restore EXEC, test v7 == 0 (status_test!), store output via s[16:19] UAV.
        w.push(s_mov_b32(EXEC_LO, 13));
        w.push(v_cmp_ne_u32_vcc(128, 7));
        w.push(v_mov_b32(28, 129));
        w.push(v_cndmask_b32(28, 28, 128));
        // Load separate output UAV descriptor from table s4 + 0x20 into s[16:19]
        w.extend(s_load_dwordx4(16, 4));
        // Replace offset to +32 so it's distinct from view load s[8:11]
        let last_idx = w.len() - 1;
        w[last_idx] = 125 << 25 | 32;
        if with_t_out {
            w.extend(buffer_store_dword(8, 16));
        } else {
            w.extend(buffer_store_dword(28, 16));
        }
        w.push(S_ENDPGM);

        // Keep helper references used (avoids dead_code warnings in test encoders).
        let _ = (s_add_u32(0, 0, 0), v_add_co_u32_imm(0, 0, 129), v_cmp_eq_u32_vcc(128, 0), v_cmp_lt_f32_vcc(128, 0), VCC_LO);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [64, 1, 1],
            }),
            code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        (native, p)
    }

    #[test]
    fn clamp_tmax_inf_bits_preserves_nan_and_negatives() {
        assert_eq!(clamp_tmax_inf_bits(0x7F80_0000), 0x7F7F_FFFF);
        assert_eq!(clamp_tmax_inf_bits(0x7F7F_FFFF), 0x7F7F_FFFF);
        assert_eq!(clamp_tmax_inf_bits(0x7FC0_0000), 0x7FC0_0000); // qNaN
        assert_eq!(clamp_tmax_inf_bits(0x7F80_0001), 0x7F80_0001); // sNaN
        assert_eq!(clamp_tmax_inf_bits(0xFFFF_FFFF), 0xFFFF_FFFF); // -NaN
        assert_eq!(clamp_tmax_inf_bits(0xFF80_0000), 0xFF80_0000); // -Inf
        assert_eq!(clamp_tmax_inf_bits(0x8000_0000), 0x8000_0000); // -0.0
        assert_eq!(clamp_tmax_inf_bits(0x0000_0000), 0x0000_0000); // +0.0
        assert_eq!(
            clamp_tmax_inf_bits(42.5_f32.to_bits()),
            42.5_f32.to_bits()
        );
    }

    #[test]
    fn discovers_verifies_and_lowers_synthetic_bvh64_to_valid_dxil() {
        let (native, p) = build_synthetic_bvh64(false, false, 0.0_f32.to_bits(), false, false);
        assert!(has_bvh_test(&p));
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap_or_default();
        let found = discover_sites(&p, &st, &res);
        assert_eq!(found.len(), 1, "expected 1 discovered BVH4 site");
        let s = &found[0];
        assert_eq!(s.ray, [8, 9, 10, 11, 12, 13, 14]);
        assert_eq!(s.mask, 0x40);
        assert_eq!(s.flags, FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH);
        assert_eq!(s.roots.len(), 1);
        assert!(matches!(s.tmin, Tmin::Const(t) if t == 0.0));
        assert_eq!(s.outputs, &[(7, Meaning::Hit)]);

        with_lift_mode(LiftMode::Auto, || {
            let hash = 0xDEAD_BEEF_CAFE_0001u64;
            let plan = sites::plan(hash, &native, &p)
                .expect("auto bvh lift must return Some")
                .expect("sites::plan verifier must accept discovered site");
            assert_eq!(plan.len(), 1);
            let q = sites::apply(&plan, &p).expect("sites::apply");
            let q_st = structure::structure(&q).expect("q structure");
            let q_res =
                resource::track(&q, &native.layout, native.stage, Some(&q_st)).expect("q track");
            let q_io = io::raise(&q, &native).expect("q io");
            let c = crate::dxbc::Container {
                digest: [0; 16],
                version: (0, 0),
                size: 0,
                parts: Vec::new(),
                raw: &[],
            };
            let shader = crate::emit::emit(&c, &native, &q, &q_st, &q_io, &q_res)
                .expect("emit lifted RayQuery shader");
            assert!(
                shader.root_srvs.contains(&sites::SLOT_RTAS),
                "lifted shader must declare TLAS root SRV"
            );
            if let Ok(mut v) =
                crate::emit::validator::Validator::load(crate::emit::validator::Validator::default_path().as_deref())
            {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy)
                    .expect("lifted BVH4->RayQuery DXIL failed dxil.dll validation");
            }
        });
    }

    #[test]
    fn discovers_closest_hit_with_tmax_inf_and_cull_back_and_validates() {
        let (native, p) = build_synthetic_bvh64(false, false, 1.0_f32.to_bits(), true, true);
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap_or_default();
        let found = discover_sites(&p, &st, &res);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].flags, FORCE_OPAQUE | CULL_BACK_FACING_TRIANGLES);
        assert!(found[0].outputs.iter().any(|&o| o == (8, Meaning::CommittedTOrEntry)));

        with_lift_mode(LiftMode::Auto, || {
            let hash = 0xDEAD_BEEF_CAFE_0002u64;
            let plan = sites::plan(hash, &native, &p)
                .expect("Some")
                .expect("verified closest-hit site");
            let q = sites::apply(&plan, &p).expect("sites::apply");
            let q_st = structure::structure(&q).expect("q structure");
            let q_res =
                resource::track(&q, &native.layout, native.stage, Some(&q_st)).expect("q track");
            let q_io = io::raise(&q, &native).expect("q io");
            let c = crate::dxbc::Container {
                digest: [0; 16],
                version: (0, 0),
                size: 0,
                parts: Vec::new(),
                raw: &[],
            };
            let shader = crate::emit::emit(&c, &native, &q, &q_st, &q_io, &q_res)
                .expect("emit closest-hit RayQuery shader");
            if let Ok(mut v) =
                crate::emit::validator::Validator::load(crate::emit::validator::Validator::default_path().as_deref())
            {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy)
                    .expect("closest-hit DXIL failed dxil.dll validation");
            }
        });
    }

    #[test]
    fn fails_closed_on_malformed_store_dynamic_mask_and_off_mode() {
        // 1. Forbidden store inside traversal loop -> rejected cleanly.
        let (native_bad, p_bad) = build_synthetic_bvh64(true, false, 0.0_f32.to_bits(), false, false);
        let st_bad = structure::structure(&p_bad).expect("structure");
        let res_bad =
            resource::track(&p_bad, &native_bad.layout, native_bad.stage, Some(&st_bad))
                .unwrap_or_default();
        assert!(discover_sites(&p_bad, &st_bad, &res_bad).is_empty());
        with_lift_mode(LiftMode::Auto, || {
            assert!(sites::plan(0xDEAD_BEEF_CAFE_0003u64, &native_bad, &p_bad).is_none());
        });

        // 2. Dynamic non-constant instance mask -> rejected cleanly.
        let (native_dyn, p_dyn) = build_synthetic_bvh64(false, true, 0.0_f32.to_bits(), false, false);
        let st_dyn = structure::structure(&p_dyn).expect("structure");
        let res_dyn =
            resource::track(&p_dyn, &native_dyn.layout, native_dyn.stage, Some(&st_dyn))
                .unwrap_or_default();
        assert!(discover_sites(&p_dyn, &st_dyn, &res_dyn).is_empty());

        // 3. LARP_AUTO_BVH_LIFT=0 disables auto-discovery on unmapped hashes.
        let (native_ok, p_ok) = build_synthetic_bvh64(false, false, 0.0_f32.to_bits(), false, false);
        with_lift_mode(LiftMode::Off, || {
            assert!(sites::plan(0xDEAD_BEEF_CAFE_0004u64, &native_ok, &p_ok).is_none());
        });

        // 4. Parity report compares exact vs mismatched sites cleanly.
        let st_ok = structure::structure(&p_ok).expect("structure");
        let res_ok =
            resource::track(&p_ok, &native_ok.layout, native_ok.stage, Some(&st_ok))
                .unwrap_or_default();
        let lifted = discover_sites(&p_ok, &st_ok, &res_ok);
        assert_eq!(lifted.len(), 1);
        let exact = parity_report(&lifted, &lifted);
        assert_eq!(exact.region_matches, 1);
        assert_eq!(exact.exact_matches, 1);
        let mut modified = lifted[0].clone();
        modified.mask = 0xFF;
        let diff = parity_report(&[modified], &lifted);
        assert_eq!(diff.region_matches, 1);
        assert_eq!(diff.exact_matches, 0);
        assert_eq!(diff.mask_mismatches, 1);
    }
}
