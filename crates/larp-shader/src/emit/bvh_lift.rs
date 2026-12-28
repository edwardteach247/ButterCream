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

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::sites::{
    self, ACCEPT_FIRST_HIT_AND_END_SEARCH, Body, CULL_BACK_FACING_TRIANGLES,
    CULL_FRONT_FACING_TRIANGLES, Commit, DynamicSsa, FORCE_NON_OPAQUE, FORCE_OPAQUE, Field,
    HEAP_VIEW, MASK_SGPR, Meaning, RAY_SGPR, Site, SsaU32, Tmin,
};
use crate::gfx10::{Fields, Operand};
use crate::ir::{self, EXEC, Inst, Program, Reg, VCC, Value};
use crate::resource::{CODE, MEMORY, Resources};
use crate::structure::Structured;

/// `D3D12_RAY_FLAG_CULL_NON_OPAQUE` (`0x80`, matches `sites.rs`).
const CULL_NON_OPAQUE: u32 = 0x80;
/// `D3D12_RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`, matches `sites.rs`).
const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

/// Bitwise IEEE-754 finite test (`(bits & 0x7F80_0000) != 0x7F80_0000`).
/// Never uses SM6 `isfinite()`.
#[inline]
pub(crate) const fn is_finite_bits(bits: u32) -> bool {
    (bits & 0x7F80_0000) != 0x7F80_0000
}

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
        Meaning::Facing => 8,
        Meaning::Offset => 9,
        Meaning::Stack => 10,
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
        Field::TriangleOrder => 6,
        Field::Scale => 7,
        Field::ObjectToWorld(k) => 0x40 | k,
        Field::TriangleVertex(k) => 0x80 | k,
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

/// Stage 0 atomic telemetry counters for automatic BVH4 -> `RayQuery` lifting (`V7-D1` / `FN2-SHD.2`).
static STAT_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_REJECTED: AtomicU64 = AtomicU64::new(0);
static STAT_WAVE64_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_MULTIBLOCK_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_DYNAMIC_SSA_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_PAIR_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_BVH32_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_HEAP_VIEW_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_LANE_FLAGS_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_RAY_SGPR_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_MASK_SGPR_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_EXTENDED_FIELDS_LIFTED: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_REGION: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_RAY: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_VIEW: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_ROOTS: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_TMIN: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_MASK: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_OUTPUTS: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_FLAGS: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_HEAP_VIEW_ONLY: AtomicU64 = AtomicU64::new(0);
static STAT_REJECT_VERIFY: AtomicU64 = AtomicU64::new(0);

/// Records a post-discovery verifier rejection (`sites::check_all_dynamic`).
pub(crate) fn note_reject_verify() {
    STAT_REJECTED.fetch_add(1, Ordering::Relaxed);
    STAT_REJECT_VERIFY.fetch_add(1, Ordering::Relaxed);
}

/// Returns cumulative BVH4/BVH32 sites successfully lifted (`bvh_lifted_count`).
#[allow(dead_code)]
pub fn bvh_lifted_count() -> u64 {
    STAT_LIFTED.load(Ordering::Relaxed)
}

/// Returns cumulative candidate BVH test sites rejected fail-closed (`bvh_lift_rejected_count`).
#[allow(dead_code)]
pub fn bvh_lift_rejected_count() -> u64 {
    STAT_REJECTED.load(Ordering::Relaxed)
}

/// Snapshot of [`bvh_lift`] Stage 0 outcome counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LiftStatsSnapshot {
    pub lifted: u64,
    pub rejected: u64,
    pub wave64_lifted: u64,
    pub multiblock_lifted: u64,
    pub dynamic_ssa_lifted: u64,
    pub pair_lifted: u64,
    pub bvh32_lifted: u64,
    pub heap_view_lifted: u64,
    pub lane_flags_lifted: u64,
    pub ray_sgpr_lifted: u64,
    pub mask_sgpr_lifted: u64,
    pub extended_fields_lifted: u64,
    pub reject_region: u64,
    pub reject_ray: u64,
    pub reject_view: u64,
    pub reject_roots: u64,
    pub reject_tmin: u64,
    pub reject_mask: u64,
    pub reject_outputs: u64,
    pub reject_flags: u64,
    pub reject_heap_view_only: u64,
    pub reject_verify: u64,
}

/// Returns the cumulative Stage 0 lift counters across all compilations in this process.
#[allow(dead_code)]
pub fn lift_stats() -> LiftStatsSnapshot {
    LiftStatsSnapshot {
        lifted: STAT_LIFTED.load(Ordering::Relaxed),
        rejected: STAT_REJECTED.load(Ordering::Relaxed),
        wave64_lifted: STAT_WAVE64_LIFTED.load(Ordering::Relaxed),
        multiblock_lifted: STAT_MULTIBLOCK_LIFTED.load(Ordering::Relaxed),
        dynamic_ssa_lifted: STAT_DYNAMIC_SSA_LIFTED.load(Ordering::Relaxed),
        pair_lifted: STAT_PAIR_LIFTED.load(Ordering::Relaxed),
        bvh32_lifted: STAT_BVH32_LIFTED.load(Ordering::Relaxed),
        heap_view_lifted: STAT_HEAP_VIEW_LIFTED.load(Ordering::Relaxed),
        lane_flags_lifted: STAT_LANE_FLAGS_LIFTED.load(Ordering::Relaxed),
        ray_sgpr_lifted: STAT_RAY_SGPR_LIFTED.load(Ordering::Relaxed),
        mask_sgpr_lifted: STAT_MASK_SGPR_LIFTED.load(Ordering::Relaxed),
        extended_fields_lifted: STAT_EXTENDED_FIELDS_LIFTED.load(Ordering::Relaxed),
        reject_region: STAT_REJECT_REGION.load(Ordering::Relaxed),
        reject_ray: STAT_REJECT_RAY.load(Ordering::Relaxed),
        reject_view: STAT_REJECT_VIEW.load(Ordering::Relaxed),
        reject_roots: STAT_REJECT_ROOTS.load(Ordering::Relaxed),
        reject_tmin: STAT_REJECT_TMIN.load(Ordering::Relaxed),
        reject_mask: STAT_REJECT_MASK.load(Ordering::Relaxed),
        reject_outputs: STAT_REJECT_OUTPUTS.load(Ordering::Relaxed),
        reject_flags: STAT_REJECT_FLAGS.load(Ordering::Relaxed),
        reject_heap_view_only: STAT_REJECT_HEAP_VIEW_ONLY.load(Ordering::Relaxed),
        reject_verify: STAT_REJECT_VERIFY.load(Ordering::Relaxed),
    }
}

/// A lifted BVH4 site annotated with first-class dynamic SSA operands and structural tags.
#[derive(Debug, Clone)]
pub(crate) struct LiftedSite {
    pub site: Site,
    pub ssa: DynamicSsa,
    pub wave64: bool,
    pub multiblock_body: bool,
    pub paired: bool,
}

#[inline]
fn is_exec(r: Reg, wave64: bool) -> bool {
    r == Reg::S(EXEC) || (wave64 && r == Reg::S(EXEC + 1))
}

#[inline]
fn is_exec_or_vcc(r: Reg, wave64: bool) -> bool {
    is_exec(r, wave64) || r == Reg::S(VCC) || (wave64 && r == Reg::S(VCC + 1))
}

#[inline]
fn is_exec_restore_mov(inst: &Inst, wave64: bool) -> bool {
    matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
        && inst.write(Reg::S(EXEC)).is_some()
        && (!wave64 || inst.write(Reg::S(EXEC + 1)).is_some())
        && inst.read(Reg::S(EXEC)).is_none()
        && (!wave64 || inst.read(Reg::S(EXEC + 1)).is_none())
}

/// Preserves proven opaque-safe `FORCE_NON_OPAQUE` stripping overrides (`FN2-SHD.1` on
/// `36f04a4ed0ad1d9b` `mask=0x48` sites 1..3 and `FN2-SHD.2` on `3592426e3e9142d8` `mask=0x58`
/// sites 1..6 & 8) so autonomous `bvh_lift` keeps hardware BLAS `GEOMETRY_FLAG_OPAQUE` skipping
/// when `sites/table/*.rs` is gated behind `#[cfg(test)]`.
pub(crate) fn apply_opaque_safe_flag_overrides(hash: u64, lifted: &mut [LiftedSite]) {
    let target_mask = match hash {
        0x36f0_4a4e_d0ad_1d9b => 0x48,
        0x3592_426e_3e91_42d8 => 0x58,
        _ => return,
    };
    for ls in lifted {
        if ls.site.flags == FORCE_NON_OPAQUE && ls.site.mask == target_mask {
            ls.site.flags = 0;
            ls.ssa.flags = SsaU32::Const(0);
            ls.ssa.flags_static = 0;
        }
    }
}

/// Automatically discovers RDNA2 BVH4 inline ray-traversal loops inside `p` (wave32 and
/// wave64) and returns full [`LiftedSite`] records including dynamic SSA `flags`/`mask`/`tmin`
/// descriptors, multi-block candidate bodies, and paired-site provenance links.
pub(crate) fn discover_lifted_sites(
    p: &Program,
    st: &Structured,
    res: &Resources,
) -> Vec<LiftedSite> {
    if !has_bvh_test(p) {
        return Vec::new();
    }
    let cfg = Cfg::build(p);
    let defs = DefMap::build(p);

    let mut all_regions: Vec<((usize, usize), Region)> = Vec::new();
    let mut reg_seen: HashSet<(usize, usize)> = HashSet::new();
    for &tb in &cfg.rpo {
        for (ti, inst) in p.blocks[tb].insts.iter().enumerate() {
            if !is_bvh_test(inst) || reg_seen.contains(&(tb, ti)) {
                continue;
            }
            let Some(region) = discover_region(p, &cfg, (tb, ti)) else {
                STAT_REJECTED.fetch_add(1, Ordering::Relaxed);
                STAT_REJECT_REGION.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            if all_regions
                .iter()
                .any(|(_, prev)| prev.w.iter().zip(&region.w).any(|(a, b)| *a && *b))
            {
                continue;
            }
            reg_seen.insert(region.test);
            if let Some(b) = region.bottom {
                reg_seen.insert(b);
            }
            all_regions.push(((tb, ti), region));
        }
    }
    if all_regions.is_empty() {
        return Vec::new();
    }

    // Auto-detect fixed-trip post-X scalar loops (`0e64f14f`, `96ccb14e`) so exact BDD
    // liveness runs on the same unrolled program that `sites::verify_dynamic_plan` verifies.
    let all_walks: Vec<Vec<bool>> = all_regions.iter().map(|(_, r)| r.w.clone()).collect();
    let unroll_heads = sites::discover_unrolled_loops(p, &all_walks);
    let unrolled_prog = if unroll_heads.is_empty() {
        None
    } else {
        sites::unroll_program(p, &unroll_heads).ok().flatten()
    };
    let unrolled_st = unrolled_prog.as_ref().and_then(|q| {
        crate::structure::structure_rt_sites(q)
            .or_else(|_| crate::structure::structure(q))
            .ok()
    });
    let (bdd_p, bdd_st, bdd_res): (&Program, &Structured, Option<&Resources>) =
        match (&unrolled_prog, &unrolled_st) {
            (Some(q), Some(qst)) => (q, qst, None),
            _ => (p, st, Some(res)),
        };

    // Phase 1: per-region local extraction (ray, view, roots, tri values, body, lane_flags, tmin, mask).
    let mut pre: Vec<PreLift> = Vec::new();
    let mut seen_tests: HashSet<(usize, usize)> = HashSet::new();
    for (test_pos, region) in all_regions {
        if seen_tests.contains(&test_pos) {
            continue;
        }
        let Some(pl) = pre_lift_region(p, res, &cfg, &defs, region) else {
            STAT_REJECTED.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        if pre
            .iter()
            .any(|c| c.region.w.iter().zip(&pl.region.w).any(|(a, b)| *a && *b))
        {
            STAT_REJECTED.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        seen_tests.insert(pl.region.test);
        if let Some(b) = pl.region.bottom {
            seen_tests.insert(b);
        }
        pre.push(pl);
    }
    if pre.is_empty() {
        return Vec::new();
    }

    // Phase 2: exact whole-program BDD liveness via `sites::bdd_live_sets` across all
    // Phase-1 walks simultaneously (multi-pass seed propagation populates sibling outputs
    // and candidate registers so `head(k)` kills them cleanly before finalizing any site;
    // falls back to `live_out_of_walk` only if BDD overflows).
    let pad_vec = |v: &[bool]| -> Vec<bool> {
        let mut out = v.to_vec();
        if out.len() < bdd_p.blocks.len() {
            out.resize(bdd_p.blocks.len(), false);
        }
        out
    };
    let mut all_walks_union = vec![false; p.blocks.len()];
    for pl in &pre {
        for (b, &w) in pl.region.w.iter().enumerate() {
            all_walks_union[b] |= w;
        }
    }
    let initial_walks_padded: Vec<Vec<bool>> = pre.iter().map(|pl| pad_vec(&pl.region.w)).collect();
    let mut seed_outputs: Vec<Vec<(u8, Meaning)>> = pre
        .iter()
        .map(|pl| seed_outputs_for_pre(p, &cfg, &defs, pl, &all_walks_union))
        .collect();
    let mut initial_bdd: Option<Vec<(Vec<Reg>, Vec<Reg>)>> = None;
    for _pass in 0..6 {
        let placeholders: Vec<Site> = pre
            .iter()
            .enumerate()
            .map(|(k, pl)| pl.placeholder_site_with_outputs(p, &seed_outputs[k]))
            .collect();
        let specs: Vec<sites::BddSiteInput<'_>> = pre
            .iter()
            .enumerate()
            .map(|(k, pl)| sites::BddSiteInput {
                site: &placeholders[k],
                walk: &initial_walks_padded[k],
                body: pl
                    .body
                    .as_ref()
                    .map(|b| (b.range.c, b.range.j, pad_vec(&b.range.blocks))),
            })
            .collect();
        let own = sites::discover_own_lanes(bdd_p, &placeholders, &initial_walks_padded, bdd_res);
        let Ok(sets) = sites::bdd_live_sets(bdd_p, bdd_st, bdd_res, &specs, &own) else {
            initial_bdd = None;
            break;
        };
        let mut changed = false;
        for k in 0..pre.len() {
            if complete_body_from_bdd_live(p, &cfg, &defs, &mut pre[k], &sets[k].1) {
                changed = true;
            }
            let live_set: HashSet<Reg> = sets[k].0.iter().copied().collect();
            let refined = refine_seed_outputs(p, &cfg, &defs, &pre[k], &live_set, &all_walks_union);
            if refined != seed_outputs[k] {
                seed_outputs[k] = refined;
                changed = true;
            }
        }
        initial_bdd = Some(sets);
        if !changed {
            break;
        }
    }

    #[cfg(test)]
    let diag_bdd = std::env::var_os("LARP_DIAG_BDD").is_some();

    let mut found_pairs: Vec<(usize, CandidateLift, HashSet<Reg>, Vec<Reg>)> = Vec::new();
    for k in 0..pre.len() {
        let (live, into): (HashSet<Reg>, Vec<Reg>) = if let Some(ref sets) = initial_bdd {
            (sets[k].0.iter().copied().collect(), sets[k].1.clone())
        } else {
            let mut ow = vec![false; p.blocks.len()];
            for (j, other) in pre.iter().enumerate() {
                if j != k {
                    for (b, &w) in other.region.w.iter().enumerate() {
                        ow[b] |= w;
                    }
                }
            }
            let ow_opt = (pre.len() > 1).then_some(ow.as_slice());
            (
                live_out_of_walk(
                    p,
                    &pre[k].region,
                    pre[k].body.as_ref().map(|b| &b.range),
                    ow_opt,
                ),
                Vec::new(),
            )
        };
        if let Some(cand) =
            finalize_pre_lift(p, &cfg, &defs, &pre[k], live.clone(), Some(&all_walks_union))
        {
            found_pairs.push((k, cand, live, into));
        } else {
            #[cfg(test)]
            if diag_bdd {
                let mut ls: Vec<Reg> = live.iter().copied().collect();
                ls.sort_unstable();
                eprintln!(
                    "  BDD_REJ k={k} E={:#x} body={} out={ls:?} into={into:?} extra_entry={:?}",
                    p.blocks[pre[k].region.e].offset,
                    pre[k].body.is_some(),
                    pre[k].extra_entry_outputs,
                );
            }
            STAT_REJECTED.fetch_add(1, Ordering::Relaxed);
        }
    }

    // Phase 3: exact BDD convergence & fail-closed batch-shrink loop.
    // Re-runs `sites::bdd_live_sets` with populated outputs/candidates/flags/own_lanes on only
    // the surviving sites so:
    //  - any output killed by a following unguarded site shrinks to the exact table set,
    //  - any newly exposed body candidate register is added, and
    //  - no surviving site ever relies on skipping an unlifted sibling walk.
    if !found_pairs.is_empty() {
        let max_iters = found_pairs.len() + 4;
        for _ in 0..max_iters {
            let mut cur_all_walks = vec![false; p.blocks.len()];
            for (_, c, _, _) in &found_pairs {
                for (b, &w) in c.walk.iter().enumerate() {
                    cur_all_walks[b] |= w;
                }
            }
            let cur_sites: Vec<Site> = found_pairs.iter().map(|(_, c, _, _)| c.site.clone()).collect();
            let cur_walks: Vec<Vec<bool>> =
                found_pairs.iter().map(|(_, c, _, _)| pad_vec(&c.walk)).collect();
            let cur_specs: Vec<sites::BddSiteInput<'_>> = found_pairs
                .iter()
                .enumerate()
                .map(|(i, (_, c, _, _))| sites::BddSiteInput {
                    site: &cur_sites[i],
                    walk: &cur_walks[i],
                    body: c
                        .body_range
                        .as_ref()
                        .map(|br| (br.c, br.j, pad_vec(&br.blocks))),
                })
                .collect();
            let cur_own = sites::discover_own_lanes(bdd_p, &cur_sites, &cur_walks, bdd_res);
            let Ok(exact_sets) = sites::bdd_live_sets(bdd_p, bdd_st, bdd_res, &cur_specs, &cur_own)
            else {
                break;
            };
            let mut changed = false;
            let mut keep = vec![true; found_pairs.len()];
            let mut any_dropped = false;
            for i in 0..found_pairs.len() {
                let exact_live: HashSet<Reg> = exact_sets[i].0.iter().copied().collect();
                let pk = found_pairs[i].0;
                let body_changed =
                    complete_body_from_bdd_live(p, &cfg, &defs, &mut pre[pk], &exact_sets[i].1);
                if exact_live != found_pairs[i].2
                    || exact_sets[i].1 != found_pairs[i].3
                    || body_changed
                {
                    if let Some(updated) = finalize_pre_lift(
                        p,
                        &cfg,
                        &defs,
                        &pre[pk],
                        exact_live.clone(),
                        Some(&cur_all_walks),
                    ) {
                        found_pairs[i].1 = updated;
                        found_pairs[i].2 = exact_live;
                        found_pairs[i].3 = exact_sets[i].1.clone();
                        changed = true;
                    } else {
                        #[cfg(test)]
                        if diag_bdd {
                            let mut ls: Vec<Reg> = exact_live.iter().copied().collect();
                            ls.sort_unstable();
                            eprintln!(
                                "  BDD_DROP k={pk} E={:#x} out={ls:?} into={:?}",
                                p.blocks[pre[pk].region.e].offset, exact_sets[i].1
                            );
                        }
                        keep[i] = false;
                        any_dropped = true;
                    }
                }
            }
            if any_dropped {
                let mut ki = 0;
                let before_len = found_pairs.len();
                found_pairs.retain(|_| {
                    let k = keep[ki];
                    ki += 1;
                    k
                });
                let dropped = (before_len - found_pairs.len()) as u64;
                STAT_REJECTED.fetch_add(dropped, Ordering::Relaxed);
                STAT_REJECT_OUTPUTS.fetch_add(dropped, Ordering::Relaxed);
                if found_pairs.is_empty() {
                    break;
                }
                continue;
            }
            if !changed {
                break;
            }
        }
    }

    let mut found: Vec<CandidateLift> = found_pairs.into_iter().map(|(_, c, _, _)| c).collect();

    // Fail closed if every discovered view reads from the view heap (`sites::check_all_inner`
    // requires at least one table-bound structure view slot).
    if !found.is_empty() && found.iter().all(|c| c.site.heap_view()) {
        STAT_REJECTED.fetch_add(found.len() as u64, Ordering::Relaxed);
        STAT_REJECT_HEAP_VIEW_ONLY.fetch_add(found.len() as u64, Ordering::Relaxed);
        return Vec::new();
    }

    // Strip any root-pointer offset captured by `discover_roots` that actually resides inside
    // another discovered walk's blocks (matching `sites::memory_check`'s `!inside(b)` rule).
    if found.len() > 1 {
        let mut in_any_walk = vec![false; p.blocks.len()];
        for c in &found {
            for (b, &w) in c.walk.iter().enumerate() {
                in_any_walk[b] |= w;
            }
        }
        let walk_inst_offsets: HashSet<usize> = p
            .blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| in_any_walk[*b])
            .flat_map(|(_, blk)| blk.insts.iter().map(|i| i.machine.offset))
            .collect();
        for c in &mut found {
            if c.site.roots.iter().any(|o| walk_inst_offsets.contains(o)) {
                let kept: Vec<usize> = c
                    .site
                    .roots
                    .iter()
                    .copied()
                    .filter(|o| !walk_inst_offsets.contains(o))
                    .collect();
                c.site.roots = intern_usizes(kept);
            }
            if c.loads_vec.iter().any(|&(o, _)| walk_inst_offsets.contains(&o)) {
                c.loads_vec.retain(|&(o, _)| !walk_inst_offsets.contains(&o));
                c.site.loads = intern_fields(c.loads_vec.clone());
            }
        }
    }

    // Resolve symbolic `HitOrigin` + `CommittedHitSentinel` provenance across phi/join blocks
    // to detect 2-site pairs and 3-site triples sharing post-join committed field loads (`group`).
    let grouped_count = resolve_grouped_sites(p, &cfg, &defs, &mut found);

    // A committed or candidate field load whose address flows from a node pointer initialized
    // from the view descriptor is never a structure-header root-pointer load (`sites::memory_check`
    // rejects any offset listed in both `roots` and `loads` or claimed by two sites sharing a view).
    // When multiple sites share a view (`51ada146:s1,s2`), assign each root load to the site(s)
    // whose `entry` is reachable from the root load without crossing another site's walk.
    let field_load_offsets: HashSet<usize> = found
        .iter()
        .flat_map(|c| {
            c.site
                .loads
                .iter()
                .map(|&(o, _)| o)
                .chain(c.site.body.iter().flat_map(|b| b.loads.iter().map(|&(o, _)| o)))
        })
        .collect();
    let entry_blocks: Vec<usize> = found
        .iter()
        .filter_map(|c| sites::block_at(p, c.site.entry))
        .collect();
    let offset_block: HashMap<usize, usize> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, blk)| blk.insts.iter().map(move |i| (i.machine.offset, b)))
        .collect();
    let root_reaches_entry_directly = |root_off: usize, target_entry: usize, k_self: usize| -> bool {
        let Some(&rb) = offset_block.get(&root_off) else {
            return false;
        };
        let mut vis = vec![false; p.blocks.len()];
        let mut stack = vec![rb];
        while let Some(b) = stack.pop() {
            if b == target_entry {
                return true;
            }
            if std::mem::replace(&mut vis[b], true) {
                continue;
            }
            if entry_blocks
                .iter()
                .enumerate()
                .any(|(j, &eb)| j != k_self && eb == b)
            {
                continue;
            }
            stack.extend(p.blocks[b].exit.successors());
        }
        false
    };
    let mut claimed_roots: HashSet<usize> = HashSet::new();
    for k in 0..found.len() {
        let target_entry = sites::block_at(p, found[k].site.entry).unwrap_or(usize::MAX);
        let mut changed_roots = false;
        let mut kept: Vec<usize> = Vec::with_capacity(found[k].site.roots.len());
        let roots_copy: Vec<usize> = found[k].site.roots.to_vec();
        for o in roots_copy {
            if field_load_offsets.contains(&o) {
                changed_roots = true;
                continue;
            }
            if found.len() > 1
                && target_entry != usize::MAX
                && !root_reaches_entry_directly(o, target_entry, k)
            {
                changed_roots = true;
                continue;
            }
            if !claimed_roots.insert(o) {
                changed_roots = true;
                continue;
            }
            kept.push(o);
        }
        if changed_roots {
            found[k].site.roots = intern_usizes(kept);
        }
    }

    // Fail closed on any post-grouping duplicate field-load offset across `found` (`e9c39e7e`
    // `"the load at 0x9e80 is listed twice"`): remove any colliding ungrouped site (or group).
    {
        let mut load_owners: HashMap<usize, Vec<usize>> = HashMap::new();
        for (k, c) in found.iter().enumerate() {
            for &(o, _) in c
                .site
                .loads
                .iter()
                .chain(c.site.body.iter().flat_map(|b| b.loads.iter()))
            {
                let owners = load_owners.entry(o).or_default();
                if !owners.contains(&k) {
                    owners.push(k);
                }
            }
        }
        let mut bad: HashSet<usize> = HashSet::new();
        for owners in load_owners.values() {
            if owners.len() > 1 {
                for &k in owners.iter().skip(1) {
                    bad.insert(k);
                }
            }
        }
        if !bad.is_empty() {
            let mut expand = true;
            while expand {
                expand = false;
                for k in 0..found.len() {
                    if !bad.contains(&k)
                        && found[k].site.group.iter().any(|peer| bad.contains(peer))
                    {
                        bad.insert(k);
                        expand = true;
                    }
                }
            }
            let mut old_to_new: Vec<Option<usize>> = vec![None; found.len()];
            let mut kept_found: Vec<CandidateLift> = Vec::with_capacity(found.len() - bad.len());
            for (k, c) in found.into_iter().enumerate() {
                if !bad.contains(&k) {
                    old_to_new[k] = Some(kept_found.len());
                    kept_found.push(c);
                } else {
                    STAT_REJECTED.fetch_add(1, Ordering::Relaxed);
                }
            }
            for c in &mut kept_found {
                if !c.site.group.is_empty() {
                    let remapped: Vec<usize> = c
                        .site
                        .group
                        .iter()
                        .filter_map(|&p| old_to_new[p])
                        .collect();
                    c.site.group = intern_usizes(remapped);
                }
            }
            found = kept_found;
        }
    }

    let site_snapshot: Vec<Site> = found.iter().map(|c| c.site.clone()).collect();
    let mut out = Vec::with_capacity(found.len());
    for (idx, cand) in found.into_iter().enumerate() {
        let is_dynamic_ssa = matches!(cand.ssa.flags, SsaU32::Reg(_))
            || matches!(cand.ssa.mask, SsaU32::Reg(_))
            || matches!(cand.ssa.tmin, Tmin::Reg { .. });
        let paired = !cand.site.group.is_empty();
        STAT_LIFTED.fetch_add(1, Ordering::Relaxed);
        if p.wave64 {
            STAT_WAVE64_LIFTED.fetch_add(1, Ordering::Relaxed);
        }
        if cand.multiblock_body {
            STAT_MULTIBLOCK_LIFTED.fetch_add(1, Ordering::Relaxed);
        }
        if is_dynamic_ssa {
            STAT_DYNAMIC_SSA_LIFTED.fetch_add(1, Ordering::Relaxed);
        }
        if cand.site.bottom.is_some() {
            STAT_BVH32_LIFTED.fetch_add(1, Ordering::Relaxed);
        }
        if cand.site.heap_view() {
            STAT_HEAP_VIEW_LIFTED.fetch_add(1, Ordering::Relaxed);
        }
        if cand.site.lane_flags.is_some() {
            STAT_LANE_FLAGS_LIFTED.fetch_add(1, Ordering::Relaxed);
        }
        if cand.site.ray.iter().any(|&r| r & RAY_SGPR != 0) {
            STAT_RAY_SGPR_LIFTED.fetch_add(1, Ordering::Relaxed);
        }
        if cand.site.mask & MASK_SGPR != 0 {
            STAT_MASK_SGPR_LIFTED.fetch_add(1, Ordering::Relaxed);
        }
        if site_snapshot[idx].extended_fields_in(&site_snapshot) {
            STAT_EXTENDED_FIELDS_LIFTED.fetch_add(1, Ordering::Relaxed);
        }
        out.push(LiftedSite {
            site: cand.site,
            ssa: cand.ssa,
            wave64: p.wave64,
            multiblock_body: cand.multiblock_body,
            paired,
        });
    }
    if grouped_count > 0 {
        STAT_PAIR_LIFTED.fetch_add(grouped_count as u64, Ordering::Relaxed);
    }
    out
}

/// Automatically discovers RDNA2 BVH4 inline ray-traversal loops whose `flags` and `mask`
/// are static constants (runtime `Tmin::Reg` IS permitted as `rayquery.rs` lowers it
/// natively), ready to be verified by [`sites::plan`]'s full soundness checker.
///
/// For full runtime SSA `flags`/`mask` lifting, use [`discover_lifted_sites`].
#[allow(dead_code)]
pub(crate) fn discover_sites(p: &Program, st: &Structured, res: &Resources) -> Vec<Site> {
    discover_lifted_sites(p, st, res)
        .into_iter()
        .filter(|l| matches!(l.ssa.flags, SsaU32::Const(_)) && matches!(l.ssa.mask, SsaU32::Const(_)))
        .map(|l| l.site)
        .collect()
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

        // Build candidate single-exit blocks `x`:
        // - Single immediate exit `ex`, optionally stepping through one side-effect-free
        //   commit/cleanup block before an EXEC-restore exit block `X`.
        // - Multi-exit loops (e.g. `exits = [commit1, commit2, X]` where `commit1/2 -> X`,
        //   as in `17829ac71aab4e8d`, `afeea48bbb9913ad`, `51ada146938b49a2`): test each
        //   immediate exit `ex` itself as the convergence block `X`, plus any single block
        //   reached immediately after all non-BVH single-successor exits.
        let mut x_cands: Vec<usize> = Vec::new();
        let mut push_x = |cand: usize| {
            if !x_cands.contains(&cand) {
                x_cands.push(cand);
            }
        };
        if exits.len() == 1 {
            let ex = exits[0];
            let succs = p.blocks[ex].exit.successors();
            let ex_is_commit_before_merge = succs.len() == 1
                && p.blocks[ex].preds.iter().all(|&q| loop_set[q])
                && p.blocks[ex].insts.iter().all(|i| !is_bvh_test(i))
                && !p.blocks[ex]
                    .insts
                    .first()
                    .is_some_and(|i| is_exec_restore_mov(i, p.wave64))
                && (p.blocks[succs[0]]
                    .insts
                    .first()
                    .is_some_and(|i| is_exec_restore_mov(i, p.wave64))
                    || p.blocks[succs[0]]
                        .preds
                        .iter()
                        .any(|&q| q != ex && !loop_set[q] && cfg.reachable(q)));
            if ex_is_commit_before_merge {
                let mut ex_only = vec![false; p.blocks.len()];
                ex_only[ex] = true;
                if walk_side_effect_free(p, &ex_only) {
                    push_x(succs[0]);
                }
            }
            push_x(ex);
        } else {
            // Try each immediate exit block directly (covers `[C1, C2, X]` where `C1/C2 -> X`),
            // and compute any common immediate successor `targets[0]` reached by every single-
            // successor non-BVH exit. Prefer exits with incoming exit/outside preds first, then
            // `targets[0]`, then remaining direct exits (`c2d3fdef`, `1250dc06`, `fb515ca9`).
            let mut targets = Vec::new();
            let mut ok = true;
            for &ex in &exits {
                let succs = p.blocks[ex].exit.successors();
                if succs.len() == 1 && p.blocks[ex].insts.iter().all(|i| !is_bvh_test(i)) {
                    let next = succs[0];
                    if !targets.contains(&next) {
                        targets.push(next);
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            let common_target = if ok && targets.len() == 1 {
                Some(targets[0])
            } else {
                None
            };
            let mut direct: Vec<usize> = exits
                .iter()
                .copied()
                .filter(|&ex| {
                    exits.iter().all(|&other| {
                        other == ex
                            || (p.blocks[other].insts.iter().all(|i| !is_bvh_test(i))
                                && !p.blocks[other].exit.successors().is_empty())
                    })
                })
                .collect();
            let is_merge = |ex: usize| {
                p.blocks[ex].preds.iter().any(|q| exits.contains(q))
                    || p.blocks[ex]
                        .preds
                        .iter()
                        .any(|&q| !loop_set[q] && cfg.reachable(q))
            };
            direct.sort_by_key(|&ex| (!is_merge(ex), ex));
            for &ex in &direct {
                if is_merge(ex) {
                    push_x(ex);
                }
            }
            if let Some(t) = common_target {
                push_x(t);
            }
            for ex in direct {
                push_x(ex);
            }
        }

        for x in x_cands {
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
    }
    None
}

/// Extracts `ray: [tmax, ox, oy, oz, dx, dy, dz]` from `image_bvh*_intersect_ray`, promoting
/// any ray VGPR that was copied from a walk-invariant SGPR via `v_mov_b32 v, sK` before the test
/// to [`RAY_SGPR`] `| K` (matching `afeea48bbb9913ad` / `e8c962358d862e3f`).
fn extract_ray_with_sgpr(p: &Program, region: &Region, defs: &DefMap) -> Option<[u16; 7]> {
    let inst = &p.blocks[region.test.0].insts[region.test.1];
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
    let node_dwords = if region.bottom.is_some() { 1 } else { 2 };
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
    let raw: [u8; 7] = [
        regs[node_dwords],
        regs[node_dwords + 1],
        regs[node_dwords + 2],
        regs[node_dwords + 3],
        regs[node_dwords + 4],
        regs[node_dwords + 5],
        regs[node_dwords + 6],
    ];
    let out = raw.map(|v| {
        if let Some(val) = inst.read(Reg::V(v))
            && let Some(&(db, di)) = defs.inst.get(&val)
            && db == region.test.0
            && di < region.test.1
        {
            let copy = &p.blocks[db].insts[di];
            if copy.name() == "v_mov_b32"
                && let Fields::Valu(cv) = &copy.fields
                && plain_valu(cv)
                && let Some(&Operand::Scalar { code, dwords: 1 }) = cv.src.first()
                && code < 106
                && !reg_written_in_walk(p, &region.w, None, Reg::S(code))
            {
                return RAY_SGPR | u16::from(code);
            }
        }
        u16::from(v)
    });
    Some(out)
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
    let mut work: std::collections::VecDeque<(Value, u32)> =
        seeds.into_iter().map(|v| (v, 0)).collect();
    let mut candidates: Vec<((usize, usize), u32)> = Vec::new();
    const MAX_BACK: usize = 4096;
    while let Some((v, depth)) = work.pop_front() {
        if visited.len() >= MAX_BACK || !visited.insert(v) {
            continue;
        }
        if let Some(&(b, k)) = defs.phi.get(&v) {
            for &arg in &p.blocks[b].phis[k].args {
                work.push_back((arg, depth + 1));
            }
            continue;
        }
        let Some(&(b, i)) = defs.inst.get(&v) else {
            continue;
        };
        let inst = &p.blocks[b].insts[i];
        if !region.w[b] && inst.name() == "s_load_dwordx4" {
            let site = (b, i);
            if !candidates.iter().any(|&(s, _)| s == site) {
                candidates.push((site, depth));
            }
            continue;
        }
        if let Some(srcs) = sites::data_sources(inst) {
            for r in srcs {
                if let Some(sv) = inst.read(r) {
                    work.push_back((sv, depth + 1));
                }
            }
        }
    }

    // Prefer fixed-offset table `s_load_dwordx4` descriptors; also accept dynamic heap-view
    // descriptor loads (`sites::HEAP_VIEW`, checked against `RootType::ResourceHeap` by
    // `sites::plan` and requiring at least one table-bound view in the program).
    let classify_view_site = |site: (usize, usize)| -> Option<bool> {
        if res.scalar.is_empty() {
            return Some(false);
        }
        res.scalar.iter().find_map(|&(s, addr)| {
            if s != site || addr.param == CODE || addr.param == MEMORY {
                return None;
            }
            if addr.dynamic.is_none() && addr.offset % 32 == 0 {
                Some(false)
            } else if addr.dynamic.is_some() {
                Some(true)
            } else {
                None
            }
        })
    };
    let mut filtered: Vec<((usize, usize), bool, u32)> = candidates
        .into_iter()
        .filter_map(|(s, d)| classify_view_site(s).map(|heap| (s, heap, d)))
        .collect();
    if filtered.len() > 1 {
        // Multi-`s_load` phi (e.g. `3592426e`, `36f04a4e`, `b58eb3ca`, `ca91c139`, `d5f6125b`,
        // `f22a76fc`): accept ONLY when one candidate has a strictly smaller BFS distance from
        // `test`'s node-address operand (fail closed on ties).
        let min_d = filtered.iter().map(|&(_, _, d)| d).min()?;
        filtered.retain(|&(_, _, d)| d == min_d);
    }
    if filtered.len() != 1 {
        return None;
    }
    let ((vb, vi), is_heap_view, _) = filtered.pop()?;
    let raw_off = p.blocks[vb].insts[vi].machine.offset;
    // Must be a unique instruction offset.
    if p.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| i.machine.offset == raw_off)
        .count()
        != 1
    {
        return None;
    }
    let words = sites::view_words(p, raw_off).ok()?;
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
    let view_off = if is_heap_view {
        HEAP_VIEW | raw_off
    } else {
        raw_off
    };
    Some((view_off, words.into_iter().collect()))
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
/// address operands, plus `load_imm_offset(inst)`. Follows copies, phis, BVH node-pointer tag
/// bit masks (`& !7` / `& !3`), and constant addends. Returns `None` if not constant or not
/// derived from `base_vals`.
fn const_offset_from(
    p: &Program,
    defs: &DefMap,
    inst: &Inst,
    base_vals: &HashSet<Value>,
) -> Option<i64> {
    if base_vals.is_empty() {
        return None;
    }
    let imm = load_imm_offset(inst)?;
    let addr_regs: Vec<Reg> = match &inst.fields {
        Fields::Flat { addr, saddr, .. } => {
            // Only trace the LOW 32-bit address dword (where struct byte offsets `+0..+112`
            // are added/ORed). Tracing the HIGH 32-bit dword of a 64-bit pointer (`v_add_co_ci_u32`)
            // falsely reports `delta = 0` (`ObjectToWorld(0)`) whenever the low dword is missed.
            let mut v = Vec::new();
            if let Some(a) = addr
                && let Some(lo) = sites::regs_of(a).into_iter().next()
            {
                v.push(lo);
            }
            if let Some(s) = saddr
                && let Some(lo) = sites::regs_of(s).into_iter().next()
            {
                v.push(lo);
            }
            v
        }
        Fields::Smem { base, .. } => sites::regs_of(base).into_iter().take(1).collect(),
        _ => return None,
    };
    for r in addr_regs {
        let Some(start) = inst.read(r) else { continue };
        let mut vis = HashSet::new();
        if let Some(delta) = find_add_delta(p, defs, start, base_vals, 0, 16, &mut vis) {
            return Some(imm + delta);
        }
    }
    None
}

/// Returns `true` when instruction `i` in `blk` precedes an `s_andn2_b32`/`s_andn2_b64`
/// `EXEC` flip in the same basic block (`if`-arm writes before switching to the complementary
/// `else` lanes, where inactive lanes retain prior VGPR pointer values via the implicit old-value
/// `dst` read).
fn inst_before_exec_flip(blk: &ir::Block, i: usize) -> bool {
    blk.insts[i + 1..].iter().any(|ins| {
        matches!(ins.name(), "s_andn2_b32" | "s_andn2_b64")
            && ins.write(Reg::S(EXEC)).is_some()
    })
}

fn find_add_delta(
    p: &Program,
    defs: &DefMap,
    v: Value,
    base_vals: &HashSet<Value>,
    acc: i64,
    depth: u32,
    vis: &mut HashSet<Value>,
) -> Option<i64> {
    if base_vals.contains(&v) {
        return Some(acc);
    }
    if depth == 0 || !vis.insert(v) {
        return None;
    }
    if let Some(&(pb, pk)) = defs.phi.get(&v) {
        let mut found: Option<i64> = None;
        for &arg in &p.blocks[pb].phis[pk].args {
            if let Some(d) = find_add_delta(p, defs, arg, base_vals, acc, depth - 1, vis) {
                match found {
                    None => found = Some(d),
                    Some(prev) if prev == d => {}
                    Some(_) => return None,
                }
            }
        }
        return found;
    }
    let &(b, i) = defs.inst.get(&v)?;
    let inst = &p.blocks[b].insts[i];
    let name = inst.name();
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(val) => &val.src,
        Fields::Sop { src, .. } => src,
        _ => return None,
    };
    let operand_const = |op: &Operand| -> Option<u32> {
        sites::constant(op).or_else(|| {
            let r = sites::regs_of(op).into_iter().next()?;
            let sv = inst.read(r)?;
            resolve_const_u32(p, defs, sv, 8)
        })
    };
    match name {
        "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
            if let Some(r) = src.first().and_then(|o| sites::regs_of(o).into_iter().next())
                && let Some(sv) = inst.read(r)
                && let Some(d) = find_add_delta(p, defs, sv, base_vals, acc, depth - 1, vis)
            {
                return Some(d);
            }
            // In guarded-VGPR SSA (`s_and_saveexec_b32` / `s_andn2_b32` if/else), a sentinel
            // clear (`v_mov_b32 v_ptr, 0 / -1`) on the `if` lanes preserves the prior pointer
            // value for the complementary `else` lanes via the implicit old-value read on `dst`.
            if name == "v_mov_b32"
                && inst_before_exec_flip(&p.blocks[b], i)
                && src.first().and_then(sites::constant).is_some()
                && let Some(&(dst_r @ Reg::V(_), _)) = inst.writes.first()
                && let Some(old_v) = inst.read(dst_r)
            {
                return find_add_delta(p, defs, old_v, base_vals, acc, depth - 1, vis);
            }
            None
        }
        "v_and_b32" | "s_and_b32" if src.len() >= 2 => {
            // Allow clearing BVH node-pointer type-tag bits (`& !7` or `& !3`).
            let is_tag_clear = |k: u32| matches!(k, 0xFFFF_FFF8 | 0xFFFF_FFFC | 0xFFFF_FFF0);
            if operand_const(&src[0]).is_some_and(is_tag_clear) {
                let r = sites::regs_of(&src[1]).into_iter().next()?;
                find_add_delta(p, defs, inst.read(r)?, base_vals, acc, depth - 1, vis)
            } else if operand_const(&src[1]).is_some_and(is_tag_clear) {
                let r = sites::regs_of(&src[0]).into_iter().next()?;
                find_add_delta(p, defs, inst.read(r)?, base_vals, acc, depth - 1, vis)
            } else {
                None
            }
        }
        "v_or_b32" | "s_or_b32" if src.len() >= 2 => {
            // RDNA2 encodes aligned struct field offsets via `or` (e.g. `ptr | 48/52/56/60/112`,
            // `64 | 48 = 112` for `InstanceIndex`, or `ObjectToWorld` `0..=44`).
            let is_field_off =
                |k: u32| k <= 112 && k % 4 == 0 && (acc >= 0 && ((acc as u32) & k) == 0);
            if let Some(k) = operand_const(&src[0]).filter(|&k| is_field_off(k)) {
                let r = sites::regs_of(&src[1]).into_iter().next()?;
                find_add_delta(
                    p,
                    defs,
                    inst.read(r)?,
                    base_vals,
                    acc + i64::from(k),
                    depth - 1,
                    vis,
                )
            } else if let Some(k) = operand_const(&src[1]).filter(|&k| is_field_off(k)) {
                let r = sites::regs_of(&src[0]).into_iter().next()?;
                find_add_delta(
                    p,
                    defs,
                    inst.read(r)?,
                    base_vals,
                    acc + i64::from(k),
                    depth - 1,
                    vis,
                )
            } else {
                None
            }
        }
        "s_addk_i32" => {
            let Fields::Sop { imm: Some(k), dst: Some(d), .. } = &inst.fields else {
                return None;
            };
            let r = sites::regs_of(d).into_iter().next()?;
            find_add_delta(
                p,
                defs,
                inst.read(r)?,
                base_vals,
                acc + i64::from(*k as i16),
                depth - 1,
                vis,
            )
        }
        "v_lshl_or_b32" | "v_lshl_add_u32" if src.len() >= 3 => {
            let sh = operand_const(&src[1])?;
            if matches!(sh, 3 | 6 | 8) {
                let r = sites::regs_of(&src[0]).into_iter().next()?;
                let inner = inst.read(r)?;
                let extra = operand_const(&src[2])
                    .map(|k| i64::from(k as i32))
                    .or_else(|| {
                        let r2 = sites::regs_of(&src[2]).into_iter().next()?;
                        side_field_offset(p, defs, inst.read(r2)?, 8)
                    })
                    .unwrap_or(0);
                if sh == 6
                    && let Some(&(ib, ii)) = defs.inst.get(&inner)
                    && p.blocks[ib].insts[ii].name() == "v_lshrrev_b32"
                    && let Fields::Valu(iv) = &p.blocks[ib].insts[ii].fields
                    && iv.src.len() >= 2
                    && sites::constant(&iv.src[0]) == Some(3)
                    && let Some(nr) = sites::regs_of(&iv.src[1]).into_iter().next()
                    && let Some(nv) = p.blocks[ib].insts[ii].read(nr)
                {
                    find_add_delta(p, defs, nv, base_vals, acc + extra, depth - 1, vis)
                } else {
                    find_add_delta(p, defs, inner, base_vals, acc + extra, depth - 1, vis)
                }
            } else {
                None
            }
        }
        "v_lshlrev_b64" | "v_lshlrev_b32" if src.len() >= 2 => {
            // BVH32/64 node-pointer -> byte-address conversion: `((node >> 3) << 6)`, or
            // BLAS `Field::Base << 8` (256-byte BLAS node base in 64-bit bodies like `f22a76fc`).
            let sh = operand_const(&src[0])?;
            let r = sites::regs_of(&src[1]).into_iter().next()?;
            let inner = inst.read(r)?;
            if sh == 8 {
                find_add_delta(p, defs, inner, base_vals, acc, depth - 1, vis)
            } else if sh == 6
                && let Some(&(ib, ii)) = defs.inst.get(&inner)
                && p.blocks[ib].insts[ii].name() == "v_lshrrev_b32"
                && let Fields::Valu(iv) = &p.blocks[ib].insts[ii].fields
                && iv.src.len() >= 2
                && sites::constant(&iv.src[0]) == Some(3)
                && let Some(nr) = sites::regs_of(&iv.src[1]).into_iter().next()
                && let Some(nv) = p.blocks[ib].insts[ii].read(nr)
            {
                find_add_delta(p, defs, nv, base_vals, acc, depth - 1, vis)
            } else {
                None
            }
        }
        "v_add_u32" | "v_add_co_u32" | "v_add_nc_u32" | "s_add_u32" | "s_add_i32"
        | "s_addc_u32" | "v_add_co_ci_u32"
            if src.len() >= 2 =>
        {
            // Try immediate / constant-resolved addends FIRST, but do NOT fail closed when
            // `operand_const` resolved a guarded VGPR sentinel (`v_mov_b32 v_ptr, 0 / -1`
            // from the `if` branch of an `s_andn2_b32` if/else): fall through to the general
            // two-operand search so the `else` lanes' old pointer value is still reached!
            if let Some(k) = operand_const(&src[0])
                && let Some(r) = sites::regs_of(&src[1]).into_iter().next()
                && let Some(rv) = inst.read(r)
                && let Some(d) =
                    find_add_delta(p, defs, rv, base_vals, acc + i64::from(k as i32), depth - 1, vis)
            {
                return Some(d);
            }
            if let Some(k) = operand_const(&src[1])
                && let Some(r) = sites::regs_of(&src[0]).into_iter().next()
                && let Some(rv) = inst.read(r)
                && let Some(d) =
                    find_add_delta(p, defs, rv, base_vals, acc + i64::from(k as i32), depth - 1, vis)
            {
                return Some(d);
            }
            // Recognize `Field::Primitive` dynamic `+52` / `+56` offset select (e.g.
            // `002e93a6`/`07c93bfb`/`0e64f14f`/`96ccb14e`/`dbdbf362`:
            // `v_lshl_add_u32 v65, v_kind, 2, 52; v_cndmask_b32 v64, 52, v65, vcc` or
            // `v_cndmask_b32 v_off, 52, 56, vcc`) before falling back to `acc = 0`.
            if acc == 0 {
                for (off_op, ptr_op) in [(&src[0], &src[1]), (&src[1], &src[0])] {
                    if let Some(or) = sites::regs_of(off_op).into_iter().next()
                        && let Some(ov) = inst.read(or)
                        && let Some(poff) = primitive_offset_const(p, defs, ov)
                        && let Some(pr) = sites::regs_of(ptr_op).into_iter().next()
                        && let Some(pv) = inst.read(pr)
                        && let Some(d) =
                            find_add_delta(p, defs, pv, base_vals, poff, depth - 1, vis)
                    {
                        return Some(d);
                    }
                }
            }
            // Handle `base_offset + node_ptr` (e.g., view/table base added to a BVH node ptr),
            // preserving any constant field offset (`0..=60 | 112`) folded onto the sibling
            // base operand (e.g. `base + 112` for `Field::InstanceIndex` in `645f9200` /
            // `c44697c4` / `be1e7049` / `306e8053` instead of misclassifying as `ObjectToWorld(0)`).
            for (a, c) in [(&src[0], &src[1]), (&src[1], &src[0])] {
                if let Some(r) = sites::regs_of(a).into_iter().next()
                    && let Some(av) = inst.read(r)
                {
                    let side_off = if acc == 0 {
                        sites::regs_of(c)
                            .into_iter()
                            .next()
                            .and_then(|cr| inst.read(cr))
                            .and_then(|cv| side_field_offset(p, defs, cv, 8))
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    if let Some(d) =
                        find_add_delta(p, defs, av, base_vals, acc + side_off, depth - 1, vis)
                    {
                        return Some(d);
                    }
                }
            }
            None
        }
        _ if inst_before_exec_flip(&p.blocks[b], i)
            && (name.ends_with("_f32") || name.ends_with("_f16") || name.ends_with("_f64")) =>
        {
            // A guarded float VALU (e.g. `v_min_f32` / `v_add_f32` in the `if` branch before
            // `s_andn2_b32` in `3592426e` / `b58eb3ca`) never computes a memory address on its
            // active lanes, so any pointer consumer in the `else` lanes observes the preserved
            // inactive-lane value `(dst, old_v)`.
            if let Some(&(dst_r @ Reg::V(_), _)) = inst.writes.first()
                && let Some(old_v) = inst.read(dst_r)
            {
                find_add_delta(p, defs, old_v, base_vals, acc, depth - 1, vis)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Extracts a single constant struct field offset (`0..=60 | 112`, 4-byte aligned) added or
/// ORed onto the non-node-pointer operand of a `base + node_ptr` address addition.
fn side_field_offset(p: &Program, defs: &DefMap, v: Value, depth: u32) -> Option<i64> {
    if depth == 0 {
        return None;
    }
    let &(b, i) = defs.inst.get(&v)?;
    let inst = &p.blocks[b].insts[i];
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(val) if plain_valu(val) => &val.src,
        Fields::Sop { src, .. } => src,
        _ => return None,
    };
    let is_field_k = |k: u32| (4..=112).contains(&k) && k % 4 == 0;
    let op_k = |op: &Operand| -> Option<u32> {
        sites::constant(op).or_else(|| {
            let r = sites::regs_of(op).into_iter().next()?;
            resolve_const_u32(p, defs, inst.read(r)?, 4)
        })
    };
    match inst.name() {
        "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" if !src.is_empty() => {
            let r = sites::regs_of(&src[0]).into_iter().next()?;
            side_field_offset(p, defs, inst.read(r)?, depth - 1)
        }
        "s_addk_i32" => {
            let Fields::Sop { imm: Some(k), dst: Some(d), .. } = &inst.fields else {
                return None;
            };
            let kv = u32::from(*k);
            let prev = sites::regs_of(d)
                .into_iter()
                .next()
                .and_then(|r| inst.read(r))
                .and_then(|rv| side_field_offset(p, defs, rv, depth - 1))
                .unwrap_or(0);
            if is_field_k(kv) {
                Some(prev + i64::from(kv))
            } else if prev != 0 {
                Some(prev)
            } else {
                None
            }
        }
        "v_or_b32" | "s_or_b32" | "v_add_u32" | "v_add_co_u32" | "v_add_nc_u32"
        | "s_add_u32" | "s_add_i32"
            if src.len() >= 2 =>
        {
            if let Some(k) = op_k(&src[0]).filter(|&k| is_field_k(k)) {
                let prev = sites::regs_of(&src[1])
                    .into_iter()
                    .next()
                    .and_then(|r| inst.read(r))
                    .and_then(|rv| side_field_offset(p, defs, rv, depth - 1))
                    .unwrap_or(0);
                Some(prev + i64::from(k))
            } else if let Some(k) = op_k(&src[1]).filter(|&k| is_field_k(k)) {
                let prev = sites::regs_of(&src[0])
                    .into_iter()
                    .next()
                    .and_then(|r| inst.read(r))
                    .and_then(|rv| side_field_offset(p, defs, rv, depth - 1))
                    .unwrap_or(0);
                Some(prev + i64::from(k))
            } else {
                let r0 = sites::regs_of(&src[0]).into_iter().next();
                let r1 = sites::regs_of(&src[1]).into_iter().next();
                r0.and_then(|r| inst.read(r))
                    .and_then(|rv| side_field_offset(p, defs, rv, depth - 1))
                    .or_else(|| {
                        r1.and_then(|r| inst.read(r))
                            .and_then(|rv| side_field_offset(p, defs, rv, depth - 1))
                    })
            }
        }
        _ => None,
    }
}

/// Recognizes RDNA2's triangle `Field::Primitive` offset select (`+52` or `+56` chosen by
/// node-pointer kind `& 7`) so `const_offset_from` returns `Some(52)` instead of `Some(0)`.
fn primitive_offset_const(p: &Program, defs: &DefMap, v: Value) -> Option<i64> {
    let &(b, i) = defs.inst.get(&v)?;
    let inst = &p.blocks[b].insts[i];
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(val) if plain_valu(val) => &val.src,
        Fields::Sop { src, .. } => src,
        _ => return None,
    };
    let is_prim_k = |k: u32| matches!(k, 52 | 56);
    let is_prim_expr = |op: &Operand| -> bool {
        if sites::constant(op).is_some_and(is_prim_k) {
            return true;
        }
        let Some(r) = sites::regs_of(op).into_iter().next() else {
            return false;
        };
        let Some(rv) = inst.read(r) else {
            return false;
        };
        let Some(&(eb, ei)) = defs.inst.get(&rv) else {
            return false;
        };
        let eins = &p.blocks[eb].insts[ei];
        match (eins.name(), &eins.fields) {
            ("v_lshl_add_u32", Fields::Valu(ev)) if plain_valu(ev) && ev.src.len() >= 3 => {
                sites::constant(&ev.src[1]) == Some(2)
                    && sites::constant(&ev.src[2]) == Some(52)
            }
            ("v_add_nc_u32" | "v_add_u32", Fields::Valu(ev)) if plain_valu(ev) && ev.src.len() >= 2 => {
                sites::constant(&ev.src[0]) == Some(52) || sites::constant(&ev.src[1]) == Some(52)
            }
            _ => false,
        }
    };
    match inst.name() {
        "v_cndmask_b32" | "s_cselect_b32" if src.len() >= 2 => {
            if is_prim_expr(&src[0]) && is_prim_expr(&src[1]) {
                Some(52)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Resolves an SSA `Value` to a compile-time `u32` constant across copies, shifts, bitwise
/// ops, and constant-equal phis.
fn resolve_const_u32(p: &Program, defs: &DefMap, v: Value, depth: u32) -> Option<u32> {
    if depth == 0 {
        return None;
    }
    if let Some(&(pb, pk)) = defs.phi.get(&v) {
        let mut val: Option<u32> = None;
        for &arg in &p.blocks[pb].phis[pk].args {
            let k = resolve_const_u32(p, defs, arg, depth - 1)?;
            match val {
                None => val = Some(k),
                Some(prev) if prev == k => {}
                Some(_) => return None,
            }
        }
        return val;
    }
    let &(b, i) = defs.inst.get(&v)?;
    let inst = &p.blocks[b].insts[i];
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(val) if plain_valu(val) => &val.src,
        Fields::Sop { src, .. } => src,
        _ => return None,
    };
    let op_k = |op: &Operand| -> Option<u32> {
        sites::constant(op).or_else(|| {
            let r = sites::regs_of(op).into_iter().next()?;
            resolve_const_u32(p, defs, inst.read(r)?, depth - 1)
        })
    };
    match inst.name() {
        "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => op_k(src.first()?),
        "s_brev_b32" => Some(op_k(src.first()?)?.reverse_bits()),
        "v_lshlrev_b32" if src.len() >= 2 => {
            let sh = op_k(&src[0])?;
            let x = op_k(&src[1])?;
            (sh < 32).then(|| x.wrapping_shl(sh))
        }
        "s_lshl_b32" if src.len() >= 2 => {
            let x = op_k(&src[0])?;
            let sh = op_k(&src[1])?;
            (sh < 32).then(|| x.wrapping_shl(sh))
        }
        "v_lshrrev_b32" if src.len() >= 2 => {
            let sh = op_k(&src[0])?;
            let x = op_k(&src[1])?;
            (sh < 32).then(|| x.wrapping_shr(sh))
        }
        "s_lshr_b32" if src.len() >= 2 => {
            let x = op_k(&src[0])?;
            let sh = op_k(&src[1])?;
            (sh < 32).then(|| x.wrapping_shr(sh))
        }
        "v_or_b32" | "s_or_b32" if src.len() >= 2 => Some(op_k(&src[0])? | op_k(&src[1])?),
        "v_and_b32" | "s_and_b32" if src.len() >= 2 => Some(op_k(&src[0])? & op_k(&src[1])?),
        "v_add_u32" | "v_add_nc_u32" | "s_add_u32" | "s_add_i32" if src.len() >= 2 => {
            Some(op_k(&src[0])?.wrapping_add(op_k(&src[1])?))
        }
        _ => None,
    }
}

/// Resolves an operand to a finite `f32` constant, following copies/SGPRs when non-immediate.
fn resolve_const_f32(p: &Program, defs: &DefMap, inst: &Inst, op: &Operand) -> Option<f32> {
    if let Some(f) = operand_float(op) {
        return Some(f);
    }
    let r = sites::regs_of(op).into_iter().next()?;
    let v = inst.read(r)?;
    let bits = clamp_tmax_inf_bits(resolve_const_u32(p, defs, v, 8)?);
    is_finite_bits(bits).then(|| f32::from_bits(bits))
}

/// Checks whether register `r` is written by any instruction inside walk `w` (outside `body`).
fn reg_written_in_walk(p: &Program, w: &[bool], body: Option<&BodyRange>, r: Reg) -> bool {
    p.blocks.iter().enumerate().filter(|(b, _)| w[*b]).any(|(b, blk)| {
        blk.insts
            .iter()
            .enumerate()
            .any(|(i, ins)| body.is_none_or(|br| !br.contains(b, i)) && ins.write(r).is_some())
    })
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
    let mut from: crate::det::HashSet<Value> = view_words.iter().copied().collect();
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
            // Header root pointer lives at +48 bytes from structure base (accept immediate +48,
            // constant addend +48 along address chain, or `offset: 0` with a `+48` add).
            let is_root = load_imm_offset(inst) == Some(48)
                || const_offset_from(p, defs, inst, view_words) == Some(48)
                || (load_imm_offset(inst) == Some(0) && addr_chain_has_const_add(p, defs, inst, 48));
            if is_root {
                roots.push((b, inst.machine.offset));
            }
        }
    }
    // When multiple header +48 loads exist outside `W` (e.g. `0873f80d:s1` `0xec0` vs `s2` `0xe30`,
    // `51ada146:s1` `0x1250` vs `s2` `0x1efc`), keep only those dominating `region.e` when at
    // least one dominates `region.e`.
    let dom_roots: Vec<usize> = roots
        .iter()
        .filter(|&&(b, _)| cfg.dominates(b, region.e))
        .map(|&(_, off)| off)
        .collect();
    let mut out = if !dom_roots.is_empty() {
        dom_roots
    } else {
        roots.into_iter().map(|(_, off)| off).collect()
    };
    out.sort_unstable();
    out.dedup();
    Some(out)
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
            let clamped = clamp_tmax_inf_bits(bits);
            is_finite_bits(clamped).then(|| f32::from_bits(clamped))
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

fn analyze_tri_values(p: &Program, cfg: &Cfg, defs: &DefMap, region: &Region, dst: [u8; 4]) -> TriValues {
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
    let mut denom_sign_bits: HashSet<Value> = HashSet::new();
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
                if ph.args.iter().any(|a| tv.hit_kind.contains(a)) {
                    changed |= tv.hit_kind.insert(ph.value);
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
                    let is_denom_or_rcp = |op: &Operand| {
                        reads_set(inst, op, &tv.denom) || reads_set(inst, op, &tv.rcp_denom)
                    };
                    if (is_denom_or_rcp(&v.src[0]) && is_zero(&v.src[1]))
                        || (is_denom_or_rcp(&v.src[1]) && is_zero(&v.src[0]))
                    {
                        for w in &inst.writes {
                            if matches!(w.0, Reg::S(_)) {
                                changed |= denom_sign_masks.insert(w.1);
                            }
                        }
                    }
                }
                // Detect `denom` sign-bit extraction (`v_lshrrev_b32(31, denom)` or `v_bfe_u32(denom, 31, 1)`).
                if name == "v_lshrrev_b32"
                    && v.src.len() >= 2
                    && sites::constant(&v.src[0]) == Some(31)
                    && reads_set(inst, &v.src[1], &tv.denom)
                {
                    changed |= inst
                        .writes
                        .iter()
                        .fold(false, |c, w| denom_sign_bits.insert(w.1) | c);
                }
                if name == "v_bfe_u32"
                    && v.src.len() >= 3
                    && reads_set(inst, &v.src[0], &tv.denom)
                    && sites::constant(&v.src[1]) == Some(31)
                    && sites::constant(&v.src[2]) == Some(1)
                {
                    changed |= inst
                        .writes
                        .iter()
                        .fold(false, |c, w| denom_sign_bits.insert(w.1) | c);
                }
                // Detect `HitKind = 0xFE | sign_bit` or `0xFE + sign_bit`.
                if matches!(name, "v_or_b32" | "v_add_u32" | "v_add_nc_u32" | "v_add_co_u32")
                    && v.src.len() >= 2
                    && ((reads_set(inst, &v.src[0], &denom_sign_bits)
                        && sites::constant(&v.src[1]) == Some(0xFE))
                        || (reads_set(inst, &v.src[1], &denom_sign_bits)
                            && sites::constant(&v.src[0]) == Some(0xFE)))
                {
                    changed |= inst.writes.iter().fold(false, |c, w| tv.hit_kind.insert(w.1) | c);
                }
                // Detect `HitKind` XORed with instance front-CCW bit (or constant 1).
                if name == "v_xor_b32"
                    && v.src.len() >= 2
                    && (reads_set(inst, &v.src[0], &tv.hit_kind)
                        || reads_set(inst, &v.src[1], &tv.hit_kind))
                {
                    changed |= inst.writes.iter().fold(false, |c, w| tv.hit_kind.insert(w.1) | c);
                }
                if name == "v_cndmask_b32" && v.src.len() >= 2 {
                    let const_op = |op: &Operand| -> Option<u32> {
                        sites::constant(op).or_else(|| {
                            let r = sites::regs_of(op).into_iter().next()?;
                            resolve_const_u32(p, defs, inst.read(r)?, 4)
                        })
                    };
                    let (k0, k1) = (const_op(&v.src[0]), const_op(&v.src[1]));
                    let is_hit_kind_pair = matches!((k0, k1), (Some(0xFE), Some(0xFF)) | (Some(0xFF), Some(0xFE)));
                    let mask_reg = match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                        _ => Reg::S(VCC),
                    };
                    let dst_op = inst
                        .writes
                        .first()
                        .and_then(|&(r, _)| match r {
                            Reg::V(reg) => Some(Operand::Vector { reg, dwords: 1 }),
                            _ => None,
                        });
                    let other_is_v = |op: &Operand| matches!(op, Operand::Vector { dwords: 1, .. });
                    let propagates_cnd = |set: &HashSet<Value>| -> bool {
                        let a_in = reads_set(inst, &v.src[0], set);
                        let b_in = reads_set(inst, &v.src[1], set);
                        (a_in && b_in)
                            || (a_in
                                && dst_op.is_some_and(|d| {
                                    v.src[1] == d || (v.src[0] == d && other_is_v(&v.src[1]))
                                }))
                            || (b_in
                                && dst_op.is_some_and(|d| {
                                    v.src[0] == d || (v.src[1] == d && other_is_v(&v.src[0]))
                                }))
                    };
                    if is_hit_kind_pair
                        && inst.read(mask_reg).is_some_and(|mv| denom_sign_masks.contains(&mv))
                    {
                        changed |= inst.writes.iter().fold(false, |c, w| tv.hit_kind.insert(w.1) | c);
                    } else if propagates_cnd(&tv.t) {
                        changed |= inst.writes.iter().fold(false, |c, w| tv.t.insert(w.1) | c);
                    } else if propagates_cnd(&tv.bary_i) {
                        changed |= inst.writes.iter().fold(false, |c, w| tv.bary_i.insert(w.1) | c);
                    } else if propagates_cnd(&tv.bary_j) {
                        changed |= inst.writes.iter().fold(false, |c, w| tv.bary_j.insert(w.1) | c);
                    } else if propagates_cnd(&tv.hit_kind) {
                        changed |= inst.writes.iter().fold(false, |c, w| tv.hit_kind.insert(w.1) | c);
                    }
                }
            }
        }
    }
    tv
}

/// Discovers `Tmin` by scanning float comparisons against computed hit distance `t` inside `W`
/// (outside any candidate `body` so body-internal alpha/shading thresholds do not collide).
fn discover_tmin(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    ray: [u16; 7],
    tv: &TriValues,
    body: Option<&BodyRange>,
) -> Option<Tmin> {
    let in_body = |b: usize, i: usize| body.is_some_and(|r| r.contains(b, i));
    let mut found: Option<Tmin> = None;
    for &b in &cfg.rpo {
        if !region.w[b] {
            continue;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if in_body(b, i) {
                continue;
            }
            let name = inst.name();
            let is_cmp = name.starts_with("v_cmp_") || name.starts_with("v_cmpx_");
            if !is_cmp || !name.ends_with("_f32") || name.contains("class") {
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
            if ray[0] & RAY_SGPR == 0 && *other == (Operand::Vector { reg: ray[0] as u8, dwords: 1 })
            {
                continue;
            }
            // Skip `t == t` / `t != t` NaN checks.
            if reads_t(other) {
                continue;
            }
            let cand = if let Some(f) = resolve_const_f32(p, defs, inst, other) {
                if f == 0.0 {
                    Tmin::Const(0.0)
                } else if f > 0.0 && is_finite_bits(f.to_bits()) {
                    Tmin::Const(f)
                } else {
                    return None;
                }
            } else if let Operand::Vector { reg, dwords: 1 } = *other {
                if reg_written_in_walk(p, &region.w, None, Reg::V(reg)) {
                    // Could be `tmax` copied into another register or a loop-carried upper bound.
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
/// Handles both immediate `+48` loads (`global_load_dword`) and RDNA2's common `x2`/`x4`
/// instance-header loads at `+48` (or `+0` when `+48` is folded into the address), scalarised
/// 32-bit TLAS masks (`s_load_dword*` + `s_and_b32`/`s_cmp_*_u32`/`s_brev_b32`), shifted SGPR
/// masks (`s_lshl_b32 sK, 24`), phi/copy propagation inside `W`, and runtime SSA `u32` registers
/// from outside `W` as [`SsaU32::Reg`].
fn discover_mask_ssa(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    body: Option<&BodyRange>,
) -> Option<(SsaU32, bool)> {
    let in_body = |b: usize, i: usize| body.is_some_and(|r| r.contains(b, i));
    let mut tier1_inst48: HashSet<Value> = HashSet::new();
    let mut tier2_inst48: HashSet<Value> = HashSet::new();
    let mut tier3_any_hdr: HashSet<Value> = HashSet::new();
    for &b in &cfg.rpo {
        if !region.w[b] {
            continue;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if in_body(b, i) {
                continue;
            }
            let is_scalar_hdr = matches!(
                inst.name(),
                "s_load_dword" | "s_load_dwordx2" | "s_load_dwordx4"
            );
            let is_vec_hdr = matches!(
                inst.name(),
                "global_load_dword" | "global_load_dwordx2" | "global_load_dwordx4"
            );
            if !is_scalar_hdr && !is_vec_hdr {
                continue;
            }
            let Some(&(_, w0)) = inst.writes.first() else {
                continue;
            };
            match load_imm_offset(inst) {
                Some(48) => {
                    tier1_inst48.insert(w0);
                }
                Some(0) => {
                    if addr_chain_has_const_add(p, defs, inst, 48) {
                        if is_scalar_hdr {
                            tier1_inst48.insert(w0);
                        } else {
                            tier2_inst48.insert(w0);
                        }
                    } else {
                        tier3_any_hdr.insert(w0);
                    }
                }
                _ => {}
            }
        }
    }
    let tiers: Vec<HashSet<Value>> = [tier1_inst48, tier2_inst48, tier3_any_hdr]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    for initial in tiers {
        if let Some(res) = discover_mask_from_seeds(p, cfg, defs, region, body, initial) {
            return Some(res);
        }
    }
    None
}

fn discover_mask_from_seeds(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    body: Option<&BodyRange>,
    mut inst48_vals: HashSet<Value>,
) -> Option<(SsaU32, bool)> {
    let in_body = |b: usize, i: usize| body.is_some_and(|r| r.contains(b, i));

    // Propagate instance header dword +48 through phis and plain copies inside `W \ body`
    // (real RDNA2 code loads in one block, merges at a phi, and tests mask in a later block).
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            if !region.w[b] {
                continue;
            }
            for ph in &p.blocks[b].phis {
                if !inst48_vals.contains(&ph.value)
                    && ph.args.iter().any(|a| inst48_vals.contains(a))
                {
                    // Avoid polluting across unrelated loops once mask is derived from dword 0.
                    changed |= inst48_vals.insert(ph.value);
                }
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if in_body(b, i) {
                    continue;
                }
                if matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
                    let src0 = match &inst.fields {
                        Fields::Valu(v) if plain_valu(v) => v.src.first(),
                        Fields::Sop { src, .. } => src.first(),
                        _ => None,
                    };
                    if let Some(op) = src0
                        && let Some(r) = sites::regs_of(op).into_iter().next()
                        && inst.read(r).is_some_and(|sv| inst48_vals.contains(&sv))
                    {
                        for &(_, wv) in &inst.writes {
                            changed |= inst48_vals.insert(wv);
                        }
                    }
                }
            }
        }
    }

    let mut top_byte_vals: HashSet<Value> = HashSet::new();
    // Values holding a single right-shifted mask bit from `inst48 >> sh` (`sh in 25..32`),
    // mapping `Value -> 1u32 << (sh - 24)` (`5f13c955`, `0873f80d`, `51ada146`, `f607780a`,
    // `afeea48b:s0`, `e8c96235:s0`). Tracked as a fallback so an unrelated bit-test on a
    // co-loaded `x4` dword never conflicts with an explicit mask byte compare (`32ed072b`,
    // `47c46db3`, `559d9f01`).
    let mut single_bit_vals: HashMap<Value, u32> = HashMap::new();
    let mut bool_01_vals: HashSet<Value> = HashSet::new();
    let mut found: Option<(SsaU32, bool)> = None;
    let mut fallback_bit: Option<u32> = None;
    let mut fallback_bit_conflict = false;
    let mut record_bit = |mb: u32| {
        if mb == 0 || mb > 0xFF {
            fallback_bit_conflict = true;
            return;
        }
        match fallback_bit {
            None => fallback_bit = Some(mb),
            Some(prev) if prev == mb => {}
            Some(_) => fallback_bit_conflict = true,
        }
    };
    let mut record = |m: SsaU32, shifted_24: bool| -> bool {
        if let SsaU32::Const(c) = m
            && (c == 0 || c > 0xFF)
        {
            return false;
        }
        let norm_shift = matches!(m, SsaU32::Reg(_)) && shifted_24;
        match found {
            None => {
                found = Some((m, norm_shift));
                true
            }
            Some((prev, prev_shift)) => prev == m && prev_shift == norm_shift,
        }
    };
    let resolve_mask_op = |inst: &Inst, op: &Operand, shifted_24: bool| -> Option<(SsaU32, bool)> {
        if let Some(k) = sites::constant(op).or_else(|| {
            let r = sites::regs_of(op).into_iter().next()?;
            resolve_const_u32(p, defs, inst.read(r)?, 8)
        }) {
            if shifted_24 {
                if k & 0x00FF_FFFF != 0 || k >> 24 == 0 {
                    return None;
                }
                return Some((SsaU32::Const(k >> 24), false));
            }
            return Some((SsaU32::Const(k), false));
        }
        let r = sites::regs_of(op).into_iter().next()?;
        let rv = inst.read(r)?;
        // Recognize `s_lshl_b32 sK, sM, 24` / `v_lshlrev_b32 vK, 24, sM` -> unshifted `MASK_SGPR | M`.
        if shifted_24 && let Some(&(db, di)) = defs.inst.get(&rv) {
            let di_inst = &p.blocks[db].insts[di];
            let sh_src: Option<(&Operand, bool)> = match (di_inst.name(), &di_inst.fields) {
                ("s_lshl_b32", Fields::Sop { src, .. }) if src.len() >= 2 => {
                    (sites::constant(&src[1]) == Some(24)).then_some((&src[0], true))
                }
                ("v_lshlrev_b32", Fields::Valu(v)) if plain_valu(v) && v.src.len() >= 2 => {
                    (sites::constant(&v.src[0]) == Some(24)).then_some((&v.src[1], true))
                }
                _ => None,
            };
            if let Some((base_op, _)) = sh_src
                && let Some(br) = sites::regs_of(base_op).into_iter().next()
                && !reg_written_in_walk(p, &region.w, body, br)
            {
                return Some((SsaU32::Reg(br), false));
            }
        }
        if reg_written_in_walk(p, &region.w, body, r) {
            return None;
        }
        Some((SsaU32::Reg(r), shifted_24))
    };
    let resolve_op_const = |inst: &Inst, op: &Operand| -> Option<u32> {
        sites::constant(op).or_else(|| {
            let r = sites::regs_of(op).into_iter().next()?;
            resolve_const_u32(p, defs, inst.read(r)?, 8)
        })
    };

    for &b in &cfg.rpo {
        if !region.w[b] {
            continue;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if in_body(b, i) {
                continue;
            }
            let src: &[Operand] = match &inst.fields {
                Fields::Valu(v) if plain_valu(v) => &v.src,
                Fields::Sop { src, .. } => src,
                _ => continue,
            };
            let reads_from = |op: &Operand, set: &HashSet<Value>| {
                sites::regs_of(op)
                    .into_iter()
                    .next()
                    .and_then(|r| inst.read(r))
                    .is_some_and(|val| set.contains(&val))
            };
            let reads_bit = |op: &Operand, map: &HashMap<Value, u32>| -> Option<u32> {
                let r = sites::regs_of(op).into_iter().next()?;
                let val = inst.read(r)?;
                map.get(&val).copied()
            };
            if inst.name() == "v_cndmask_b32"
                && src.len() >= 2
                && matches!(
                    (sites::constant(&src[0]), sites::constant(&src[1])),
                    (Some(0), Some(1)) | (Some(1), Some(0))
                )
            {
                bool_01_vals.extend(inst.writes.iter().map(|w| w.1));
            }
            match inst.name() {
                "v_mov_b32" | "s_mov_b32" if !src.is_empty() => {
                    if let Some(mb) = reads_bit(&src[0], &single_bit_vals) {
                        for &(_, wv) in &inst.writes {
                            single_bit_vals.insert(wv, mb);
                        }
                    }
                    if reads_from(&src[0], &top_byte_vals) {
                        top_byte_vals.extend(inst.writes.iter().map(|w| w.1));
                    }
                }
                "v_and_b32" | "s_and_b32" if src.len() >= 2 => {
                    if let Some((mb, other)) = reads_bit(&src[0], &single_bit_vals)
                        .map(|m| (m, &src[1]))
                        .or_else(|| reads_bit(&src[1], &single_bit_vals).map(|m| (m, &src[0])))
                    {
                        let tests_lsb = sites::constant(other) == Some(1)
                            || resolve_op_const(inst, other) == Some(1)
                            || reads_from(other, &bool_01_vals);
                        if tests_lsb {
                            record_bit(mb);
                            continue;
                        }
                    }
                    let (k_op, shifted_24) = if reads_from(&src[0], &inst48_vals) {
                        (&src[1], true)
                    } else if reads_from(&src[1], &inst48_vals) {
                        (&src[0], true)
                    } else if reads_from(&src[0], &top_byte_vals) {
                        (&src[1], false)
                    } else if reads_from(&src[1], &top_byte_vals) {
                        (&src[0], false)
                    } else {
                        continue;
                    };
                    let Some((m, s24)) = resolve_mask_op(inst, k_op, shifted_24) else {
                        // Ignore non-mask bitfield extraction on inst48 (e.g. `inst48 & 0x00FFFFFF`
                        // reading InstanceID low 24 bits).
                        if shifted_24
                            && let Some(k) = resolve_op_const(inst, k_op)
                            && (k >> 24) == 0
                        {
                            continue;
                        }
                        return None;
                    };
                    if !record(m, s24) {
                        return None;
                    }
                }
                "v_lshrrev_b32" if src.len() >= 2 => {
                    if reads_from(&src[1], &inst48_vals)
                        && let Some(sh) = sites::constant(&src[0])
                    {
                        if sh == 24 {
                            top_byte_vals.extend(inst.writes.iter().map(|w| w.1));
                        } else if (25..32).contains(&sh) {
                            let bit = 1u32 << (sh - 24);
                            for &(_, wv) in &inst.writes {
                                single_bit_vals.insert(wv, bit);
                            }
                        }
                    }
                }
                "s_lshr_b32" if src.len() >= 2 => {
                    if reads_from(&src[0], &inst48_vals)
                        && let Some(sh) = sites::constant(&src[1])
                    {
                        if sh == 24 {
                            top_byte_vals.extend(inst.writes.iter().map(|w| w.1));
                        } else if (25..32).contains(&sh) {
                            let bit = 1u32 << (sh - 24);
                            for &(_, wv) in &inst.writes {
                                single_bit_vals.insert(wv, bit);
                            }
                        }
                    }
                }
                "v_bfe_u32" | "s_bfe_u32" if src.len() >= 3 => {
                    if reads_from(&src[0], &inst48_vals)
                        && let (Some(off), Some(width)) =
                            (sites::constant(&src[1]), sites::constant(&src[2]))
                    {
                        if off == 24 && width == 8 {
                            top_byte_vals.extend(inst.writes.iter().map(|w| w.1));
                        } else if off >= 24 && off < 32 && width == 1 {
                            if !record(SsaU32::Const(1u32 << (off - 24)), false) {
                                return None;
                            }
                        }
                    }
                }
                "v_cmp_ne_u32" | "v_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u32"
                    if src.len() >= 2 =>
                {
                    if (reads_from(&src[0], &top_byte_vals)
                        && sites::constant(&src[1]) == Some(0))
                        || (reads_from(&src[1], &top_byte_vals)
                            && sites::constant(&src[0]) == Some(0))
                    {
                        if !record(SsaU32::Const(0xFF), false) {
                            return None;
                        }
                    } else if let Some(mb) = reads_bit(&src[0], &single_bit_vals)
                        .filter(|_| sites::constant(&src[1]) == Some(0))
                        .or_else(|| {
                            reads_bit(&src[1], &single_bit_vals)
                                .filter(|_| sites::constant(&src[0]) == Some(0))
                        })
                    {
                        record_bit(mb);
                    }
                }
                "v_cmp_lt_i32" | "s_cmp_lt_i32" | "v_cmp_ge_i32" | "s_cmp_ge_i32"
                | "v_cmp_gt_i32" | "s_cmp_gt_i32" | "v_cmp_le_i32" | "s_cmp_le_i32"
                    if src.len() >= 2 =>
                {
                    // Signed sign-bit test on instance header `+48` (`s_cmp_lt_i32 s0, 0` in
                    // `51ada146:s0` tests bit 31 -> mask `0x80`).
                    let is_sign_test = matches!(
                        inst.name(),
                        "v_cmp_lt_i32" | "s_cmp_lt_i32" | "v_cmp_ge_i32" | "s_cmp_ge_i32"
                    ) && reads_from(&src[0], &inst48_vals)
                        && sites::constant(&src[1]) == Some(0)
                        || matches!(
                            inst.name(),
                            "v_cmp_gt_i32" | "s_cmp_gt_i32" | "v_cmp_le_i32" | "s_cmp_le_i32"
                        ) && sites::constant(&src[0]) == Some(0)
                            && reads_from(&src[1], &inst48_vals);
                    if is_sign_test && !record(SsaU32::Const(0x80), false) {
                        return None;
                    }
                }
                "v_cmp_ge_u32" | "v_cmp_lt_u32" | "v_cmp_gt_u32" | "v_cmp_le_u32"
                | "s_cmp_ge_u32" | "s_cmp_lt_u32" | "s_cmp_gt_u32" | "s_cmp_le_u32"
                    if src.len() >= 2 =>
                {
                    let k_op = if reads_from(&src[0], &inst48_vals) {
                        &src[1]
                    } else if reads_from(&src[1], &inst48_vals) {
                        &src[0]
                    } else {
                        continue;
                    };
                    let Some(k) = resolve_op_const(inst, k_op) else {
                        continue;
                    };
                    // Match both inclusive-low-mask bounds (`k = (1 << n) - 1`, e.g.
                    // `s_cmp_lt_u32(s_brev_b32(-4), inst48)` -> `0x3FFF_FFFF < inst48` -> `0xC0`)
                    // and aligned power-of-two high-bit thresholds (`k = 1 << n`, e.g.
                    // `inst48 >= 0x0100_0000` or inverted `inst48 < 0x0100_0000` -> `0xFF`).
                    let mask_bits = if k
                        .checked_add(1)
                        .is_some_and(|p2| p2.is_power_of_two() && p2 >= 0x0100_0000)
                    {
                        Some(((!k) >> 24) & 0xFF)
                    } else if k >= 0x0100_0000 && (k & 0x00FF_FFFF) == 0 && k.is_power_of_two() {
                        Some(((!k.wrapping_sub(1)) >> 24) & 0xFF)
                    } else {
                        None
                    };
                    if let Some(mb) = mask_bits
                        && !record(SsaU32::Const(mb), false)
                    {
                        return None;
                    }
                }
                _ => {}
            }
        }
    }
    if found.is_some() {
        return found;
    }
    if !fallback_bit_conflict && let Some(mb) = fallback_bit {
        return Some((SsaU32::Const(mb), false));
    }
    None
}

/// Returns `true` if `inst`'s address operands add constant byte offset `want` along copies/adds.
fn addr_chain_has_const_add(p: &Program, defs: &DefMap, inst: &Inst, want: i64) -> bool {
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
        Fields::Smem { base, .. } => sites::regs_of(base),
        _ => return false,
    };
    let mut vis = HashSet::new();
    let mut work: Vec<(Value, u32)> = addr_regs
        .into_iter()
        .filter_map(|r| inst.read(r).map(|v| (v, 0)))
        .collect();
    while let Some((v, depth)) = work.pop() {
        if depth > 6 || !vis.insert(v) {
            continue;
        }
        let Some(&(b, i)) = defs.inst.get(&v) else {
            continue;
        };
        let di = &p.blocks[b].insts[i];
        let src: &[Operand] = match &di.fields {
            Fields::Valu(val) => &val.src,
            Fields::Sop { src, .. } => src,
            _ => continue,
        };
        if matches!(
            di.name(),
            "v_add_u32" | "v_add_co_u32" | "v_add_nc_u32" | "s_add_u32" | "s_add_i32"
        ) && src.len() >= 2
        {
            if sites::constant(&src[0]).is_some_and(|k| i64::from(k as i32) == want)
                || sites::constant(&src[1]).is_some_and(|k| i64::from(k as i32) == want)
            {
                return true;
            }
        }
        // RDNA2 compilers emit `v_or_b32 addr_lo, addr_lo, 48` directly after `s_lshl_b64 ..., 8`
        // (or `v_lshlrev_b64 ..., 6` + `v_add_co_u32`). Wait: restrict `want == 48 | 52` checks
        // strictly to `s_or_b32`/`v_or_b32` directly masking a shifted node/header pointer.
        if want >= 0
            && matches!(di.name(), "s_or_b32" | "v_or_b32")
            && src.len() >= 2
        {
            let other = if sites::constant(&src[0]).is_some_and(|k| i64::from(k) == want) {
                Some(&src[1])
            } else if sites::constant(&src[1]).is_some_and(|k| i64::from(k) == want) {
                Some(&src[0])
            } else {
                None
            };
            if let Some(op) = other
                && let Some(r) = sites::regs_of(op).into_iter().next()
                && let Some(ov) = di.read(r)
            {
                let mut svis = HashSet::new();
                let mut swork = vec![(ov, 0u32)];
                while let Some((sv, sd)) = swork.pop() {
                    if sd > 4 || !svis.insert(sv) {
                        continue;
                    }
                    let Some(&(sb, si)) = defs.inst.get(&sv) else {
                        continue;
                    };
                    let sh_inst = &p.blocks[sb].insts[si];
                    let shift_amt = match (sh_inst.name(), &sh_inst.fields) {
                        ("s_lshl_b64" | "s_lshl_b32", Fields::Sop { src: ss, .. }) if ss.len() >= 2 => {
                            sites::constant(&ss[1])
                        }
                        ("v_lshlrev_b64" | "v_lshlrev_b32", Fields::Valu(sv)) if sv.src.len() >= 2 => {
                            sites::constant(&sv.src[0])
                        }
                        _ => None,
                    };
                    if shift_amt.is_some_and(|sh| sh < 32 && (1u64 << sh) > want as u64) {
                        return true;
                    }
                    // Also recognize alignment-clearing masks (`s_and_b32 s6, s4, 0xFFFF_FF00`
                    // before `s_or_b32 s0, s6, 48`, as in `5f13c955` `0x144`, `0873f80d` `0xe90`,
                    // `f607780a`).
                    if matches!(sh_inst.name(), "s_and_b32" | "v_and_b32") {
                        let asrc: &[Operand] = match &sh_inst.fields {
                            Fields::Sop { src, .. } => src,
                            Fields::Valu(sv) => &sv.src,
                            _ => &[],
                        };
                        let align_ok = asrc.iter().any(|aop| {
                            sites::constant(aop).is_some_and(|k| {
                                k != 0 && k.trailing_zeros() < 32 && (1u64 << k.trailing_zeros()) > want as u64
                            })
                        });
                        if align_ok {
                            return true;
                        }
                    }
                    if matches!(
                        sh_inst.name(),
                        "v_add_co_u32" | "v_add_nc_u32" | "v_add_u32" | "s_add_u32" | "s_add_i32"
                            | "v_mov_b32" | "s_mov_b32"
                    ) {
                        for &(_, rv) in &sh_inst.reads {
                            swork.push((rv, sd + 1));
                        }
                    }
                }
            }
        }
        if matches!(
            di.name(),
            "v_mov_b32"
                | "s_mov_b32"
                | "v_add_u32"
                | "v_add_co_u32"
                | "v_add_nc_u32"
                | "s_add_u32"
                | "s_add_i32"
                | "v_or_b32"
                | "s_or_b32"
                | "v_and_b32"
                | "s_and_b32"
        ) {
            for &(_, rv) in &di.reads {
                work.push((rv, depth + 1));
            }
        }
    }
    false
}

/// Discovers an optional per-lane D3D12 ray-flags VGPR (`Site::lane_flags`, 21/64 root RT
/// shaders such as `1250dc0656b3c091` and `b0f711280e298008`): a VGPR invariant across `W`
/// tested with `v_bfe_u32` (cull bits `4..6` or `CULL_NON_OPAQUE` bit `7`) or `v_and_b32`
/// against `0x10` / `0x20` / `0x30` / `0x80` / `0x200` (`SKIP_PROCEDURAL_PRIMITIVES`).
fn discover_lane_flags(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    body: Option<&BodyRange>,
) -> Option<u8> {
    let in_body = |b: usize, i: usize| body.is_some_and(|r| r.contains(b, i));
    // Track `(reg, seen_cull, seen_non_opaque, seen_skip_proc)` per walk-invariant VGPR so an
    // unrelated VGPR masked with `0x10`/`0x20`/`0x30`/`0x80`/`0x200` (e.g. `1250dc06:s11`,
    // `a96bb7e1:s0,s1,s3`) does not abort discovery of the true `lane_flags` VGPR.
    let mut cands: Vec<(u8, bool, bool, bool)> = Vec::new();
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
            let mut note_reg = |reg: u8, is_cull: bool, is_non_opaque: bool, is_skip_proc: bool| {
                if reg_written_in_walk(p, &region.w, None, Reg::V(reg)) {
                    return;
                }
                if let Some(entry) = cands.iter_mut().find(|c| c.0 == reg) {
                    entry.1 |= is_cull;
                    entry.2 |= is_non_opaque;
                    entry.3 |= is_skip_proc;
                } else {
                    cands.push((reg, is_cull, is_non_opaque, is_skip_proc));
                }
            };
            match inst.name() {
                "v_bfe_u32" | "v_bfe_i32" if v.src.len() >= 3 => {
                    if let (Operand::Vector { reg, dwords: 1 }, Some(off), Some(width)) = (
                        v.src[0],
                        sites::constant(&v.src[1]),
                        sites::constant(&v.src[2]),
                    ) {
                        let is_cull = off == 4 && matches!(width, 1 | 2);
                        let is_non_opaque = off == 7 && width == 1;
                        let is_skip_proc = off == 9 && width == 1;
                        if is_cull || is_non_opaque || is_skip_proc {
                            note_reg(reg, is_cull, is_non_opaque, is_skip_proc);
                        }
                    }
                }
                "v_and_b32" if v.src.len() >= 2 => {
                    let pair = match (v.src[0], v.src[1]) {
                        (Operand::Vector { reg, dwords: 1 }, c) => {
                            sites::constant(&c).map(|k| (reg, k))
                        }
                        (c, Operand::Vector { reg, dwords: 1 }) => {
                            sites::constant(&c).map(|k| (reg, k))
                        }
                        _ => None,
                    };
                    if let Some((reg, k)) = pair {
                        let is_cull = matches!(k, 0x10 | 0x20 | 0x30);
                        let is_non_opaque = k == CULL_NON_OPAQUE;
                        let is_skip_proc = k == SKIP_PROCEDURAL_PRIMITIVES;
                        if is_cull || is_non_opaque || is_skip_proc {
                            note_reg(reg, is_cull, is_non_opaque, is_skip_proc);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let qualified: Vec<(u8, bool, bool, bool)> =
        cands.into_iter().filter(|c| c.1 || c.2).collect();
    if qualified.len() == 1 {
        return Some(qualified[0].0);
    }
    if qualified.len() > 1 {
        let must = ACCEPT_FIRST_HIT_AND_END_SEARCH | SKIP_PROCEDURAL_PRIMITIVES;
        let const_0x204: Vec<u8> = qualified
            .iter()
            .filter(|c| (lane_flags_uncond_const_bits(p, defs, region, c.0) & must) == must)
            .map(|c| c.0)
            .collect();
        if const_0x204.len() == 1 {
            return Some(const_0x204[0]);
        }
        let all3: Vec<u8> = qualified
            .iter()
            .filter(|c| c.1 && c.2 && c.3)
            .map(|c| c.0)
            .collect();
        if all3.len() == 1 {
            return Some(all3[0]);
        }
        let both: Vec<u8> = qualified
            .iter()
            .filter(|c| c.1 && c.2)
            .map(|c| c.0)
            .collect();
        if both.len() == 1 {
            return Some(both[0]);
        }
    }
    None
}

/// Returns constant ray-flag bits proven unconditionally set (`1`) on every lane in the
/// `lane_flags` VGPR `lf_reg` at entry/reads inside `region` (follows copies, `v_or_b32`,
/// `s_or_b32`, `v_and_or_b32`, and intersects phi arms).
fn lane_flags_uncond_const_bits(
    p: &Program,
    defs: &DefMap,
    region: &Region,
    lf_reg: u8,
) -> u32 {
    fn bits_of(
        p: &Program,
        defs: &DefMap,
        v: Value,
        depth: u32,
        vis: &mut HashSet<Value>,
    ) -> u32 {
        if depth == 0 || !vis.insert(v) {
            return 0;
        }
        if let Some(&(pb, pk)) = defs.phi.get(&v) {
            let mut acc = u32::MAX;
            for &arg in &p.blocks[pb].phis[pk].args {
                acc &= bits_of(p, defs, arg, depth - 1, vis);
                if acc == 0 {
                    return 0;
                }
            }
            return if acc == u32::MAX { 0 } else { acc };
        }
        let Some(&(b, i)) = defs.inst.get(&v) else {
            return 0;
        };
        let inst = &p.blocks[b].insts[i];
        let op_bits = |op: &Operand, vis: &mut HashSet<Value>| -> u32 {
            if let Some(k) = sites::constant(op) {
                return k;
            }
            let Some(r) = sites::regs_of(op).into_iter().next() else {
                return 0;
            };
            let Some(rv) = inst.read(r) else {
                return 0;
            };
            if let Some(k) = resolve_const_u32(p, defs, rv, depth - 1) {
                k
            } else {
                bits_of(p, defs, rv, depth - 1, vis)
            }
        };
        let src: &[Operand] = match &inst.fields {
            Fields::Valu(val) if plain_valu(val) => &val.src,
            Fields::Sop { src, .. } => src,
            _ => return 0,
        };
        match inst.name() {
            "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" if !src.is_empty() => {
                op_bits(&src[0], vis)
            }
            "v_or_b32" | "s_or_b32" if src.len() >= 2 => {
                op_bits(&src[0], vis) | op_bits(&src[1], vis)
            }
            "v_and_or_b32" if src.len() >= 3 => {
                (op_bits(&src[0], vis) & op_bits(&src[1], vis)) | op_bits(&src[2], vis)
            }
            "v_cndmask_b32" if src.len() >= 2 => {
                op_bits(&src[0], vis) & op_bits(&src[1], vis)
            }
            _ => 0,
        }
    }

    let reg = Reg::V(lf_reg);
    let mut acc = u32::MAX;
    let mut saw_read = false;
    for (_b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| region.w[*b]) {
        for ins in &blk.insts {
            if let Some(v) = ins.read(reg) {
                saw_read = true;
                let mut vis = HashSet::new();
                acc &= bits_of(p, defs, v, 8, &mut vis);
                if acc == 0 {
                    return 0;
                }
            }
        }
    }
    if saw_read && acc != u32::MAX {
        acc
    } else {
        0
    }
}

/// Discovers D3D12 ray flags (`FORCE_OPAQUE`, `FORCE_NON_OPAQUE`, `CULL_NON_OPAQUE`,
/// `ACCEPT_FIRST_HIT_AND_END_SEARCH`, `CULL_BACK_FACING_TRIANGLES`, `CULL_FRONT_FACING_TRIANGLES`).
/// Returns `(flags_ssa, static_flags_bits)` so dynamic runtime cull-multiplier registers are
/// represented as first-class [`SsaU32::Reg`] operands while preserving proven static bits.
/// Per `W18D-5` (`L1-pengvin` `stenvro 4c3fc095`/`7f1493f1`), general dynamic ray-flag words
/// (`lane_flags`) clear `ACCEPT_FIRST_HIT_AND_END_SEARCH` unless statically proven unconditional.
fn discover_flags_ssa(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    ray: [u16; 7],
    tv: &TriValues,
    body: Option<&DiscoveredBody>,
    hit_reg: u8,
    lane_flags: Option<u8>,
) -> Option<(SsaU32, u32)> {
    let body_range = body.map(|bd| &bd.range);
    let in_body = |b: usize, i: usize| body_range.is_some_and(|r| r.contains(b, i));
    let mut flags = 0u32;

    // 1. Face culling: inspect cull multiplier on `t_denom` (constant-fold or runtime SSA reg).
    let mut saw_cull_mul = false;
    let mut cull_flag: Option<u32> = None;
    let mut dynamic_flag_reg: Option<Reg> = None;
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
            if let Some(k) = resolve_const_f32(p, defs, inst, k_op) {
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
            } else if let Some(r) = sites::regs_of(k_op).into_iter().next() {
                if reg_written_in_walk(p, &region.w, body_range, r) {
                    return None;
                }
                if let Some(prev) = dynamic_flag_reg
                    && prev != r
                {
                    return None;
                }
                dynamic_flag_reg = Some(r);
            } else {
                return None;
            }
        }
    }
    if saw_cull_mul && dynamic_flag_reg.is_none() {
        flags |= cull_flag.unwrap_or(0);
    } else if !saw_cull_mul && dynamic_flag_reg.is_none() {
        // Decode RAGE's integer cull flag packing (`32ed072b`, `559d9f01`, `02737aba`,
        // `17829ac7:s1`, `afeea48b:s2`, `a1b20bc4:s1,s3`, `e8c96235:s2,s4`, `693d1d78`):
        //   v_mul_i32_i24 v_inst, s_cull, s_bit
        //   v_mul_i32_i24 v_cull, k, v_inst          ; k in {0=none, 1=BACK, -1=FRONT}
        //   v_and_b32 v_cull, 3, v_cull
        //   v_or_b32 v_cull, opq_or_flags, v_cull    ; opq==4 => FORCE_OPAQUE
        //   v_lshlrev_b32 v_cull, 2, v_cull
        //   v_bfi_b32 v_out, 0x3c, v_cull, v_base
        // Fail closed on any unrecognized/dynamic `k` or `v_cmp_lt_i32(-1, v_mul_i32_i24)`.
        let mut mul_k_map: HashMap<Value, Option<u32>> = HashMap::new();
        let mut and3_k_map: HashMap<Value, Option<u32>> = HashMap::new();
        let mut shl2_k_map: HashMap<Value, Option<u32>> = HashMap::new();
        let reads_map = |inst: &Inst, op: &Operand, map: &HashMap<Value, Option<u32>>| {
            sites::regs_of(op)
                .into_iter()
                .next()
                .and_then(|r| inst.read(r))
                .and_then(|val| map.get(&val).copied())
        };
        let resolve_k = |inst: &Inst, op: &Operand| -> Option<u32> {
            sites::constant(op).or_else(|| {
                let r = sites::regs_of(op).into_iter().next()?;
                resolve_const_u32(p, defs, inst.read(r)?, 4)
            })
        };
        let mut decoded_int_cull: Option<u32> = None;
        let mut int_cull_ambiguous = false;
        let mut saw_force_opaque_or4 = false;
        let mut saw_bfi_cull = false;
        let mut saw_unmatched_cmp_neg1 = false;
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
                match inst.name() {
                    "v_mul_i32_i24" if v.src.len() >= 2 => {
                        let k0 = reads_map(inst, &v.src[1], &mul_k_map)
                            .and_then(|_| resolve_k(inst, &v.src[0]));
                        let k1 = reads_map(inst, &v.src[0], &mul_k_map)
                            .and_then(|_| resolve_k(inst, &v.src[1]));
                        let packed_k = k0.or(k1);
                        for &(_, val) in &inst.writes {
                            mul_k_map.insert(val, packed_k);
                        }
                    }
                    "v_and_b32" if v.src.len() >= 2 => {
                        let (a, c) = (&v.src[0], &v.src[1]);
                        let entry = if sites::constant(a) == Some(3) {
                            reads_map(inst, c, &mul_k_map)
                        } else if sites::constant(c) == Some(3) {
                            reads_map(inst, a, &mul_k_map)
                        } else {
                            None
                        };
                        if let Some(mk) = entry {
                            for &(_, val) in &inst.writes {
                                and3_k_map.insert(val, mk);
                            }
                        }
                    }
                    "v_or_b32" if v.src.len() >= 2 => {
                        let entry = reads_map(inst, &v.src[0], &and3_k_map)
                            .map(|mk| (mk, resolve_k(inst, &v.src[1])))
                            .or_else(|| {
                                reads_map(inst, &v.src[1], &and3_k_map)
                                    .map(|mk| (mk, resolve_k(inst, &v.src[0])))
                            });
                        if let Some((mk, opq_k)) = entry {
                            if opq_k == Some(4) {
                                saw_force_opaque_or4 = true;
                            }
                            for &(_, val) in &inst.writes {
                                and3_k_map.insert(val, mk);
                            }
                        }
                    }
                    "v_lshlrev_b32" if v.src.len() >= 2 => {
                        if sites::constant(&v.src[0]) == Some(2)
                            && let Some(mk) = reads_map(inst, &v.src[1], &and3_k_map)
                        {
                            for &(_, val) in &inst.writes {
                                shl2_k_map.insert(val, mk);
                            }
                        }
                    }
                    "v_and_or_b32" if v.src.len() >= 3 => {
                        // BVH64 inline cull packing (`5f13c955` `0x08dc`, `0873f80d` `0x143c`,
                        // `f607780a` `0x114c`): `v_and_or_b32 dst, v_cull, 3, v_opq`.
                        let mk = if sites::constant(&v.src[1]) == Some(3) {
                            reads_map(inst, &v.src[0], &mul_k_map)
                        } else if sites::constant(&v.src[0]) == Some(3) {
                            reads_map(inst, &v.src[1], &mul_k_map)
                        } else {
                            None
                        };
                        if let Some(mk) = mk {
                            saw_bfi_cull = true;
                            if resolve_k(inst, &v.src[2]) == Some(4) {
                                saw_force_opaque_or4 = true;
                            }
                            match mk {
                                Some(0) => {
                                    if let Some(prev) = decoded_int_cull && prev != 0 {
                                        int_cull_ambiguous = true;
                                    } else {
                                        decoded_int_cull = Some(0);
                                    }
                                }
                                Some(1) => {
                                    if let Some(prev) = decoded_int_cull
                                        && prev != CULL_BACK_FACING_TRIANGLES
                                    {
                                        int_cull_ambiguous = true;
                                    } else {
                                        decoded_int_cull = Some(CULL_BACK_FACING_TRIANGLES);
                                    }
                                }
                                Some(u32::MAX) => {
                                    if let Some(prev) = decoded_int_cull
                                        && prev != CULL_FRONT_FACING_TRIANGLES
                                    {
                                        int_cull_ambiguous = true;
                                    } else {
                                        decoded_int_cull = Some(CULL_FRONT_FACING_TRIANGLES);
                                    }
                                }
                                _ => {
                                    if lane_flags.is_none() {
                                        int_cull_ambiguous = true;
                                    }
                                }
                            }
                            for &(_, val) in &inst.writes {
                                and3_k_map.insert(val, mk);
                            }
                        }
                    }
                    "v_bfi_b32" if v.src.len() >= 3 => {
                        if sites::constant(&v.src[0]) == Some(0x3c)
                            && let Some(mk) = reads_map(inst, &v.src[1], &shl2_k_map)
                        {
                            saw_bfi_cull = true;
                            match mk {
                                Some(0) => {
                                    if let Some(prev) = decoded_int_cull
                                        && prev != 0
                                    {
                                        int_cull_ambiguous = true;
                                    } else {
                                        decoded_int_cull = Some(0);
                                    }
                                }
                                Some(1) => {
                                    if let Some(prev) = decoded_int_cull
                                        && prev != CULL_BACK_FACING_TRIANGLES
                                    {
                                        int_cull_ambiguous = true;
                                    } else {
                                        decoded_int_cull = Some(CULL_BACK_FACING_TRIANGLES);
                                    }
                                }
                                Some(u32::MAX) => {
                                    if let Some(prev) = decoded_int_cull
                                        && prev != CULL_FRONT_FACING_TRIANGLES
                                    {
                                        int_cull_ambiguous = true;
                                    } else {
                                        decoded_int_cull = Some(CULL_FRONT_FACING_TRIANGLES);
                                    }
                                }
                                _ => {
                                    if lane_flags.is_none() {
                                        int_cull_ambiguous = true;
                                    }
                                }
                            }
                        }
                    }
                    "v_cmp_lt_i32" | "v_cmp_gt_i32" | "v_cmp_le_i32" | "v_cmp_ge_i32"
                        if v.src.len() >= 2 =>
                    {
                        let (a, c) = (&v.src[0], &v.src[1]);
                        let mul_op = if sites::constant(a) == Some(u32::MAX) {
                            sites::regs_of(c)
                                .into_iter()
                                .next()
                                .and_then(|r| inst.read(r))
                                .filter(|val| mul_k_map.contains_key(val))
                        } else if sites::constant(c) == Some(u32::MAX) {
                            sites::regs_of(a)
                                .into_iter()
                                .next()
                                .and_then(|r| inst.read(r))
                                .filter(|val| mul_k_map.contains_key(val))
                        } else {
                            None
                        };
                        if mul_op.is_some() {
                            saw_unmatched_cmp_neg1 = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if saw_bfi_cull {
            if int_cull_ambiguous {
                return None;
            }
            if let Some(cf) = decoded_int_cull {
                flags |= cf;
            }
            if saw_force_opaque_or4 && body.is_none() {
                flags |= FORCE_OPAQUE;
            }
        } else if saw_unmatched_cmp_neg1 {
            return None;
        }
    }

    // 2. Opacity:
    //    - Body-less walk with an opacity load (`+52` instance flags or triangle `+48` bit 0)
    //      that skips non-opaque candidates emits `CULL_NON_OPAQUE` (24/64 root RT shaders).
    //    - Body-less walk with no opacity filter emits `FORCE_OPAQUE`.
    //    - Walk with a candidate body emits `FORCE_NON_OPAQUE` when no opaque bypass branch
    //      jumps directly to commit `J`.
    match body {
        None => {
            // Never silently emit `FORCE_OPAQUE` / `CULL_NON_OPAQUE` when `W` contains an
            // undiscovered candidate body (image sample/load/gather OR `buffer_load*` material
            // record lookup as in `be59cd59:s0` / `3592426e` / `36f04a4e`!).
            let has_body_op = p
                .blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| region.w[*b])
                .flat_map(|(_, blk)| blk.insts.iter())
                .any(|inst| {
                    let n = inst.name();
                    n.starts_with("image_sample")
                        || n.starts_with("image_load")
                        || n.starts_with("image_gather")
                        || n.starts_with("buffer_load")
                        || n.starts_with("s_buffer_load")
                });
            if has_body_op {
                return None;
            }
            let has_opacity_load = p
                .blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| region.w[*b])
                .flat_map(|(_, blk)| blk.insts.iter())
                .any(|inst| {
                    matches!(inst.name(), "global_load_dword" | "s_load_dword")
                        && (load_imm_offset(inst) == Some(52)
                            || (load_imm_offset(inst) == Some(0)
                                && addr_chain_has_const_add(p, defs, inst, 52)))
                });
            if has_opacity_load {
                if lane_flags.is_none() {
                    // Require an actual triangle-opaque-bit test (`v_and_or_b32 .., 1, ..` or
                    // `v_and_b32 .., 1` derived from a triangle `+48` load / `v_lshrrev_b32(8, ..)`),
                    // NOT merely an instance `+52` load read for face culling (`5f13c955`,
                    // `0873f80d`, `f607780a`).
                    let mut tri_opq_vals: HashSet<Value> = HashSet::new();
                    let mut skips_non_opaque = false;
                    for &b in &cfg.rpo {
                        if !region.w[b] {
                            continue;
                        }
                        for inst in &p.blocks[b].insts {
                            let Fields::Valu(v) = &inst.fields else {
                                continue;
                            };
                            if inst.name() == "v_and_or_b32"
                                && v.src.len() >= 3
                                && sites::constant(&v.src[1]) == Some(1)
                            {
                                tri_opq_vals.extend(inst.writes.iter().map(|w| w.1));
                                skips_non_opaque = true;
                            } else if inst.name() == "v_bfe_u32"
                                && v.src.len() >= 3
                                && sites::constant(&v.src[1]) == Some(0)
                                && sites::constant(&v.src[2]) == Some(1)
                            {
                                tri_opq_vals.extend(inst.writes.iter().map(|w| w.1));
                            } else if matches!(inst.name(), "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmpx_ne_u32")
                                && v.src.len() >= 2
                                && (sites::constant(&v.src[0]) == Some(1)
                                    || sites::constant(&v.src[1]) == Some(1))
                                && inst.reads.iter().any(|&(_, val)| tri_opq_vals.contains(&val))
                            {
                                skips_non_opaque = true;
                            }
                        }
                    }
                    if skips_non_opaque {
                        flags |= CULL_NON_OPAQUE;
                    } else {
                        flags |= FORCE_OPAQUE;
                    }
                }
            } else {
                flags |= FORCE_OPAQUE;
            }
        }
        Some(bd) => {
            // If `body` has no opaque bypass branch jumping around C, force non-opaque.
            // Single-block `Commit::Ne(0xfe)` bodies (`c_block == j_block`, e.g. `f22a76fc:s3,s4`,
            // `3adb6fc8:s1,s2`, `08e50a38:s2`) never bypass C; multi-block walks whose opacity
            // bits are hardcoded to constant `2`/`8` (`a74a0746`, `aeb93e08`, `b58eb3ca`,
            // `3d121c93:s0`) likewise force every triangle non-opaque.
            let c_block = bd.range.c.0;
            let j_block = bd.range.j.0;
            let j_merge = match p.blocks[j_block].exit {
                ir::Exit::Jump(next) if region.w[next] => Some(next),
                _ => None,
            };
            let const_force_non_opaque = p
                .blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| region.w[*b])
                .flat_map(|(b, blk)| blk.insts.iter().enumerate().map(move |(i, ins)| (b, i, ins)))
                .any(|(b, i, inst)| {
                    if in_body(b, i) || inst.name() != "v_and_or_b32" {
                        return false;
                    }
                    let Fields::Valu(v) = &inst.fields else {
                        return false;
                    };
                    if v.src.len() < 3 || !matches!(sites::constant(&v.src[1]), Some(1 | 3)) {
                        return false;
                    }
                    let opq = sites::constant(&v.src[2]).or_else(|| {
                        let r = sites::regs_of(&v.src[2]).into_iter().next()?;
                        resolve_const_u32(p, defs, inst.read(r)?, 6)
                    });
                    matches!(opq, Some(2 | 8))
                });
            let has_bypass_to_commit = c_block != j_block
                && !const_force_non_opaque
                && p.blocks.iter().enumerate().any(|(b, blk)| {
                    region.w[b]
                        && !bd.range.blocks[b]
                        && b != c_block
                        && blk.exit.successors().iter().any(|&s| {
                            s == j_block || j_merge.is_some_and(|m| s == m && b != j_block)
                        })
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
    //    `W18D-5` (`L1-pengvin` `stenvro 4c3fc095`/`7f1493f1`): when general dynamic ray flags
    //    (`lane_flags`) are present, clear `ACCEPT_FIRST_HIT_AND_END_SEARCH` unless traversal
    //    unconditionally commits-and-exits without `tmax` shortening (a dynamic cull multiplier
    //    only controls face culling `0x10`/`0x20`, never bit `0x4`).
    let updates_tmax_from_t = ray[0] & RAY_SGPR == 0
        && p.blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| region.w[*b])
            .flat_map(|(b, blk)| blk.insts.iter().enumerate().map(move |(i, ins)| (b, i, ins)))
            .any(|(b, i, inst)| {
                !in_body(b, i)
                    && inst.write(Reg::V(ray[0] as u8)).is_some()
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
    // Also recognize RAGE's accept-first-hit commit-exit pattern (`559d9f01`, `5f13c955`,
    // `0873f80d`, `f607780a`, `17829ac7`, `afeea48b`, `a1b20bc4`, `e8c96235`, `693d1d78`,
    // `1250dc06`): commit sets traversal state to `3` (`v_cndmask_b32`/`v_mov_b32 v_st, 3`),
    // then `v_cmp(x)_ne_u32(_, 3, v_st)` (+ optional `s_or_b32`/`s_and_saveexec_b32`) feeds
    // `s_andn2_b32` to retire the lane from the loop mask on commit even when `tmax` updates.
    let mut state3_vals: HashSet<Value> = HashSet::new();
    let mut state3_cmp_vals: HashSet<Value> = HashSet::new();
    let mut clears_loop_on_state3 = false;
    for &b in &cfg.rpo {
        if !region.w[b] {
            continue;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if in_body(b, i) {
                continue;
            }
            match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(v)) if plain_valu(v) && v.src.len() == 1 => {
                    if sites::constant(&v.src[0]) == Some(3) {
                        for &(_, val) in &inst.writes {
                            state3_vals.insert(val);
                        }
                    }
                }
                ("v_cndmask_b32", Fields::Valu(v)) if v.src.len() >= 2 => {
                    if sites::constant(&v.src[0]) == Some(3)
                        || sites::constant(&v.src[1]) == Some(3)
                    {
                        for &(_, val) in &inst.writes {
                            state3_vals.insert(val);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut s3_changed = true;
    while s3_changed {
        s3_changed = false;
        for &b in &cfg.rpo {
            if !region.w[b] {
                continue;
            }
            for ph in &p.blocks[b].phis {
                if ph.args.iter().any(|a| state3_vals.contains(a)) {
                    s3_changed |= state3_vals.insert(ph.value);
                }
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if in_body(b, i) {
                    continue;
                }
            if let Fields::Valu(v) = &inst.fields
                && plain_valu(v)
            {
                match inst.name() {
                    "v_mov_b32" if !v.src.is_empty() => {
                        if let Some(r) = sites::regs_of(&v.src[0]).into_iter().next()
                            && inst.read(r).is_some_and(|val| state3_vals.contains(&val))
                        {
                            for &(_, val) in &inst.writes {
                                s3_changed |= state3_vals.insert(val);
                            }
                        }
                    }
                    "v_cndmask_b32" if v.src.len() >= 2 => {
                        let a_in = sites::regs_of(&v.src[0])
                            .into_iter()
                            .next()
                            .and_then(|r| inst.read(r))
                            .is_some_and(|val| state3_vals.contains(&val));
                        let b_in = sites::regs_of(&v.src[1])
                            .into_iter()
                            .next()
                            .and_then(|r| inst.read(r))
                            .is_some_and(|val| state3_vals.contains(&val));
                        if a_in || b_in {
                            for &(_, val) in &inst.writes {
                                s3_changed |= state3_vals.insert(val);
                            }
                        }
                    }
                    _ => {}
                }
            }
            }
        }
    }
    for &b in &cfg.rpo {
        if !region.w[b] {
            continue;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if in_body(b, i) {
                continue;
            }
            match (inst.name(), &inst.fields) {
                ("v_cmp_ne_u32" | "v_cmp_eq_u32" | "v_cmpx_ne_u32" | "v_cmpx_eq_u32", Fields::Valu(v))
                    if v.src.len() >= 2 =>
                {
                    let hit = |op: &Operand| {
                        sites::regs_of(op)
                            .into_iter()
                            .next()
                            .and_then(|r| inst.read(r))
                            .is_some_and(|val| state3_vals.contains(&val))
                    };
                    if (sites::constant(&v.src[0]) == Some(3) && hit(&v.src[1]))
                        || (sites::constant(&v.src[1]) == Some(3) && hit(&v.src[0]))
                    {
                        for &(_, val) in &inst.writes {
                            state3_cmp_vals.insert(val);
                        }
                    }
                }
                ("s_or_b32" | "s_or_b64", Fields::Sop { src, .. }) if src.len() >= 2 => {
                    if inst.reads.iter().any(|&(_, val)| state3_cmp_vals.contains(&val)) {
                        for &(_, val) in &inst.writes {
                            state3_cmp_vals.insert(val);
                        }
                    }
                }
                ("s_and_saveexec_b32" | "s_and_saveexec_b64", Fields::Sop { .. }) => {
                    if inst.reads.iter().any(|&(_, val)| state3_cmp_vals.contains(&val)) {
                        for &(_, val) in &inst.writes {
                            state3_cmp_vals.insert(val);
                        }
                    }
                }
                ("s_andn2_b32" | "s_andn2_b64", Fields::Sop { .. }) => {
                    if inst.reads.iter().any(|&(_, val)| state3_cmp_vals.contains(&val)) {
                        clears_loop_on_state3 = true;
                    }
                }
                _ => {}
            }
        }
    }
    // RAGE's `state == 3` loop-retirement check applies to BVH32 state-machine walks
    // (`region.bottom.is_some()`), body-less accept-first-hit walks (`4e816e1e`), and
    // wave64 accept-first-hit candidate-body walks where commit block `J` itself sets state
    // to `3`/`0` via `v_cndmask_b32` (`07c93bfb`); on closest-hit candidate-body walks
    // (`be59cd59:s0`, `36f04a4e:s3`, `3d121c93:s1`), `3` is unrelated to commit exit.
    let commit_sets_state3 = body.is_some_and(|bd| {
        p.blocks[bd.range.j.0].insts[bd.range.j.1..].iter().any(|ins| {
            ins.name() == "v_cndmask_b32"
                && matches!(
                    &ins.fields,
                    Fields::Valu(v) if v.src.len() >= 2
                        && (sites::constant(&v.src[0]) == Some(3)
                            || sites::constant(&v.src[1]) == Some(3))
                )
        })
    });
    let state3_exit =
        clears_loop_on_state3 && (region.bottom.is_some() || body.is_none() || commit_sets_state3);
    if (commit_jumps_to_exit && !updates_tmax_from_t || state3_exit)
        && lane_flags.is_none()
    {
        flags |= ACCEPT_FIRST_HIT_AND_END_SEARCH;
    } else if let Some(lf_reg) = lane_flags {
        // Check whether `lf_reg` is unconditionally ORed with constant D3D12 ray-flag bits
        // (e.g. `1250dc06`/`fb515ca9`/`ffd9788b`: `v_or_b32 v48, 0x204, v37` sets
        // `ACCEPT_FIRST_HIT_AND_END_SEARCH | SKIP_PROCEDURAL_PRIMITIVES` on every lane).
        // Otherwise clear `ACCEPT_FIRST_HIT_AND_END_SEARCH` per `W18D-5`.
        let static_lf = lane_flags_uncond_const_bits(p, defs, region, lf_reg);
        let kept = static_lf
            & (ACCEPT_FIRST_HIT_AND_END_SEARCH
                | SKIP_PROCEDURAL_PRIMITIVES
                | CULL_BACK_FACING_TRIANGLES
                | CULL_FRONT_FACING_TRIANGLES);
        flags &= !ACCEPT_FIRST_HIT_AND_END_SEARCH;
        flags |= kept;
    }

    let ssa = match dynamic_flag_reg {
        Some(r) => SsaU32::Reg(r),
        None => SsaU32::Const(flags),
    };
    Some((ssa, flags))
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
    scalars: Vec<(u8, Meaning)>,
    loads: Vec<(usize, Field)>,
    multiblock: bool,
}

/// Checks if an instruction is forbidden inside a candidate body (matching `sites::check_body`:
/// allows `Smem` loads for BVH32 waterfall bodies and `v_readfirstlane_b32` for waterfall loops).
fn forbidden_in_body(inst: &Inst) -> bool {
    is_bvh_test(inst)
        || matches!(inst.fields, Fields::Ds { .. })
        || (matches!(inst.fields, Fields::Smem { .. }) && inst.name().contains("store"))
        || (sites::across_lanes(inst) && inst.name() != "v_readfirstlane_b32")
}

/// Slices a structured single-entry multi-block candidate body `[c_block, jb]` strictly inside `w`.
/// Returns `None` if any block leaves `w`, has a back edge to `c_block`, or is entered other than
/// at `c_block`.
fn slice_multiblock_body(
    p: &Program,
    cfg: &Cfg,
    w: &[bool],
    c_block: usize,
    jb: usize,
) -> Option<Vec<bool>> {
    if !w[c_block] || !w[jb] || c_block == jb {
        return None;
    }
    let mut blocks = vec![false; p.blocks.len()];
    blocks[c_block] = true;
    let mut work: Vec<usize> = p.blocks[c_block].exit.successors().to_vec();
    while let Some(b) = work.pop() {
        if b == c_block {
            return None;
        }
        if !blocks[b] {
            if !w[b] {
                return None;
            }
            blocks[b] = true;
            if b != jb {
                work.extend(p.blocks[b].exit.successors());
            }
        }
    }
    if !blocks[jb] {
        return None;
    }
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| blocks[*b]) {
        if b != c_block
            && blk
                .preds
                .iter()
                .any(|&q| cfg.reachable(q) && !blocks[q])
        {
            return None;
        }
    }
    Some(blocks)
}

/// Computes registers read inside `range` before being definitely overwritten on all paths from `C`
/// (upward-exposed body inputs, excluding `EXEC`).
fn upward_exposed_reads(p: &Program, cfg: &Cfg, range: &BodyRange) -> Vec<Reg> {
    let n = p.blocks.len();
    let mut must_out: Vec<Option<HashSet<Reg>>> = vec![None; n];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            if !range.blocks[b] {
                continue;
            }
            let mut held: HashSet<Reg> = if b == range.c.0 {
                HashSet::new()
            } else {
                let mut acc: Option<HashSet<Reg>> = None;
                for &q in &p.blocks[b].preds {
                    if !range.blocks[q] {
                        continue;
                    }
                    if let Some(o) = &must_out[q] {
                        acc = Some(match acc {
                            None => o.clone(),
                            Some(cur) => cur.intersection(o).copied().collect(),
                        });
                    }
                }
                acc.unwrap_or_default()
            };
            if b != range.c.0 {
                for ph in &p.blocks[b].phis {
                    held.insert(ph.reg);
                }
            }
            let from = if b == range.c.0 { range.c.1 } else { 0 };
            let to = if b == range.j.0 {
                range.j.1
            } else {
                p.blocks[b].insts.len()
            };
            for ins in &p.blocks[b].insts[from..to.max(from)] {
                for &(r, _) in &ins.writes {
                    held.insert(r);
                }
            }
            if must_out[b].as_ref() != Some(&held) {
                must_out[b] = Some(held);
                changed = true;
            }
        }
    }

    let mut exposed: Vec<Reg> = Vec::new();
    for &b in &cfg.rpo {
        if !range.blocks[b] {
            continue;
        }
        let mut held: HashSet<Reg> = if b == range.c.0 {
            HashSet::new()
        } else {
            let mut acc: Option<HashSet<Reg>> = None;
            for &q in &p.blocks[b].preds {
                if !range.blocks[q] {
                    continue;
                }
                if let Some(o) = &must_out[q] {
                    acc = Some(match acc {
                        None => o.clone(),
                        Some(cur) => cur.intersection(o).copied().collect(),
                    });
                }
            }
            acc.unwrap_or_default()
        };
        if b != range.c.0 {
            for ph in &p.blocks[b].phis {
                held.insert(ph.reg);
            }
        }
        let from = if b == range.c.0 { range.c.1 } else { 0 };
        let to = if b == range.j.0 {
            range.j.1
        } else {
            p.blocks[b].insts.len()
        };
        for ins in &p.blocks[b].insts[from..to.max(from)] {
            for r in ir::operand_reads(p, ins) {
                if !is_exec(r, p.wave64) && !held.contains(&r) && !exposed.contains(&r) {
                    exposed.push(r);
                }
            }
            for &(r, _) in &ins.writes {
                held.insert(r);
            }
        }
    }
    exposed
}

/// Validates and classifies a candidate body `range` (single-block or multi-block).
#[allow(clippy::too_many_arguments)]
fn try_build_body(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    tv: &TriValues,
    range: BodyRange,
    cmp_at: (usize, usize),
    decision: u8,
    commit: Commit,
    cand_reg: u8,
    dst_reg: u8,
) -> Option<DiscoveredBody> {
    let (cb, ci) = range.c;
    let (jb, ji) = range.j;
    let c_off = if ci == 0 {
        p.blocks[cb].offset
    } else {
        p.blocks[cb].insts.get(ci)?.machine.offset
    };
    let j_off = p.blocks[jb].insts.get(ji)?.machine.offset;
    // Match `sites::check_body`'s unique instruction / block-start lookup invariant.
    let resolvable = |off: usize| {
        p.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| i.machine.offset == off)
            .count()
            == 1
            || sites::block_at(p, off).is_some()
    };
    if !resolvable(c_off) || !resolvable(j_off) {
        return None;
    }

    let mut writes_decision = false;
    for &b in &cfg.rpo {
        if !range.blocks[b] {
            continue;
        }
        if b != cb && p.blocks[b].phis.iter().any(|ph| ph.reg == Reg::V(decision)) {
            writes_decision = true;
        }
        let from = if b == cb { ci } else { 0 };
        let to = if b == jb { ji } else { p.blocks[b].insts.len() };
        if from > to {
            return None;
        }
        for ins in &p.blocks[b].insts[from..to] {
            if forbidden_in_body(ins) {
                return None;
            }
            if ins.write(Reg::V(cand_reg)).is_some() {
                return None;
            }
            if ins.write(Reg::V(decision)).is_some() {
                writes_decision = true;
            }
        }
    }
    if !writes_decision {
        return None;
    }

    let walk_defs_before = collect_defs_outside_body(p, &region.w, &range);
    let body_reads = upward_exposed_reads(p, cfg, &range);
    let body_insts: Vec<&Inst> = cfg
        .rpo
        .iter()
        .filter(|&&b| range.blocks[b])
        .flat_map(|&b| {
            let from = if b == cb { ci } else { 0 };
            let to = if b == jb { ji } else { p.blocks[b].insts.len() };
            p.blocks[b].insts[from..to].iter()
        })
        .collect();
    let is_defined_inside_body = |v: Value| -> bool {
        defs.inst
            .get(&v)
            .is_some_and(|&(db, di)| range.contains(db, di))
            || defs
                .phi
                .get(&v)
                .is_some_and(|&(pb, _)| range.blocks[pb] && pb != range.c.0)
    };
    let incoming_v_in_set = |v: u8, set: &HashSet<Value>| -> bool {
        let reg = Reg::V(v);
        let mut seen_incoming = false;
        let mut vis = HashSet::new();
        let mut work: Vec<Value> = Vec::new();
        for &ins in &body_insts {
            if let Some(rv) = ins.read(reg)
                && ir::operand_reads(p, ins).contains(&reg)
            {
                work.push(rv);
            }
        }
        while let Some(cur) = work.pop() {
            if !vis.insert(cur) {
                continue;
            }
            if let Some(&(pb, pk)) = defs.phi.get(&cur)
                && range.blocks[pb]
                && pb != range.c.0
            {
                for &arg in &p.blocks[pb].phis[pk].args {
                    work.push(arg);
                }
                continue;
            }
            if is_defined_inside_body(cur) {
                continue;
            }
            seen_incoming = true;
            if set.contains(&cur) {
                return true;
            }
        }
        !seen_incoming && is_reg_in_value_set(p, &region.w, &range, v, set)
    };
    let mut candidates: Vec<(u8, Meaning)> = Vec::new();
    let mut scalars: Vec<(u8, Meaning)> = Vec::new();
    for r in body_reads {
        if !walk_defs_before.contains(&r) {
            continue;
        }
        match r {
            Reg::V(v) => {
                if v == cand_reg {
                    candidates.push((v, Meaning::Hit));
                } else if is_entry_in_body_output(p, region, &range, cmp_at, v) {
                    // Accept-first-hit committed output read at its entry-at-E value
                    // (`Site::entry_in_body`, e.g. `002e93a6:v39`, `dbdbf362:v14`): not a
                    // candidate register.
                    continue;
                } else if incoming_v_in_set(v, &tv.t) {
                    candidates.push((v, Meaning::T));
                } else if incoming_v_in_set(v, &tv.hit_kind) {
                    candidates.push((v, Meaning::HitKind));
                } else if incoming_v_in_set(v, &tv.bary_i) {
                    candidates.push((v, Meaning::BaryI));
                } else if incoming_v_in_set(v, &tv.bary_j) {
                    candidates.push((v, Meaning::BaryJ));
                } else if incoming_v_in_set(v, &tv.rcp_denom)
                    && used_only_as_facing_in_body(p, &body_insts, v, &tv.rcp_denom)
                {
                    candidates.push((v, Meaning::Facing));
                } else if is_instance_ptr_in_body_range(p, cfg, defs, &region.w, &range, v) {
                    candidates.push((v, Meaning::Instance));
                } else if is_candidate_winding_in_body(
                    p,
                    defs,
                    &region.w,
                    &range,
                    &body_insts,
                    v,
                    &tv.hit_kind,
                ) {
                    candidates.push((v, Meaning::Zero));
                } else {
                    return None;
                }
            }
            Reg::S(sreg) if sreg < VCC => {
                // Classify BVH32 scalar candidate registers (`Body::scalars`, 34/64 root RT shaders).
                if is_scalar_winding_in_body(p, defs, &body_insts, sreg, &tv.hit_kind) {
                    scalars.push((sreg, Meaning::Zero));
                } else if is_scalar_instance_in_body(defs, &range, &body_insts, sreg) {
                    scalars.push((sreg, Meaning::Instance));
                } else if is_scalar_offset_in_body(p, cfg, &range, &body_insts, sreg) {
                    scalars.push((sreg, Meaning::Offset));
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    // Even when a candidate body has `loads: &[]` (e.g. `f22a76fc:s3,s4` `Commit::Ne(0xfe)`
    // back-face commit keeping nearest front-face `t`), `cand_reg` is still required as a
    // `Meaning::Hit` candidate because `J` commits it into `commit_dst`.
    if !candidates.iter().any(|&(r, _)| r == cand_reg) {
        candidates.push((cand_reg, Meaning::Hit));
    }
    if !candidates.iter().any(|c| c.1 == Meaning::Hit) {
        return None;
    }

    // Classify field loads across all blocks in `range` with fixpoint `Base` propagation.
    let mut tri_vals = collect_body_ptr_values_for(p, &region.w, Some(&range), &candidates, Meaning::Hit);
    let mut inst_vals =
        collect_body_ptr_values_for(p, &region.w, Some(&range), &candidates, Meaning::Instance);
    let mut offset_vals = HashSet::new();
    for &(sreg, m) in &scalars {
        for &ins in &body_insts {
            if let Some(v) = ins.read(Reg::S(sreg))
                && !is_defined_inside_body(v)
            {
                match m {
                    Meaning::Instance => {
                        inst_vals.insert(v);
                    }
                    Meaning::Offset => {
                        offset_vals.insert(v);
                    }
                    _ => {}
                }
            }
        }
    }
    // Keep candidate loads strictly scoped inside the body range (fixpoint propagates copies/phis).
    let mut base_vals = HashSet::new();
    let cand_loads = classify_field_loads_in(
        p,
        defs,
        &body_insts,
        &mut tri_vals,
        &mut inst_vals,
        &mut base_vals,
        Some(&offset_vals),
        true,
        false,
    )?;

    let multiblock = range.blocks.iter().filter(|&&b| b).count() > 1;
    Some(DiscoveredBody {
        range,
        c_off,
        j_off,
        decision,
        commit,
        commit_dst: dst_reg,
        candidates,
        scalars,
        loads: cand_loads,
        multiblock,
    })
}

/// Discovers a single-block or multi-block structured candidate body `(C, J)` inside `W`
/// anchored at a commit `v_cndmask_b32`.
fn discover_body(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    ray: [u16; 7],
    tv: &TriValues,
) -> Option<DiscoveredBody> {
    let mut best: Option<((usize, usize), DiscoveredBody)> = None;
    let mut seen_cmp: HashSet<(usize, usize)> = HashSet::new();
    for &jb in &cfg.rpo {
        if !region.w[jb] || jb == region.e {
            continue;
        }
        let insts = &p.blocks[jb].insts;
        // Group candidate commit selects by their `(cb, ci)` compare so we can prefer the true
        // triangle-pointer (`Hit`) select over a sibling `Instance`-pointer select under the
        // same compare (`be59cd59:s0` `v16 <- v17` vs `v18 <- v19`).
        let mut by_cmp: Vec<((usize, usize), Vec<(usize, u8, Commit, u8, u8)>)> = Vec::new();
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
            if cb != jb || ci > sel_i || seen_cmp.contains(&(cb, ci)) {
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
            let Some(Reg::V(dst_reg)) = sel.writes.first().map(|w| w.0) else {
                continue;
            };
            let (on_set, cand_reg, is_direct_dst) = match (&sv.src[0], &sv.src[1]) {
                (&Operand::Vector { reg: r0, dwords: 1 }, &Operand::Vector { reg: r1, dwords: 1 }) => {
                    if r0 == dst_reg && r1 != dst_reg {
                        (true, r1, true)
                    } else if r1 == dst_reg && r0 != dst_reg {
                        (false, r0, true)
                    } else if r0 != r1 {
                        if eq && val == u32::MAX {
                            (true, r1, false)
                        } else if !eq && val == 0xFE {
                            (true, r1, false)
                        } else if eq && val == 0xFE {
                            // `v_cmp_eq_u32 s0, 0xfe, v_hk; v_cndmask_b32 v_tmp, v_cand, v_hit, s0; v_mov_b32 v_hit, v_tmp`
                            // (`f22a76fc:s3,s4`, `0f9382de:s1,s2`, `3592426e:s6`, etc.): commits when `v_hk != 0xfe`.
                            (false, r0, false)
                        } else {
                            continue;
                        }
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
            // Only real commit predicates (`Eq(u32::MAX)` / `Ne(0xfe)`, plus synthetic unit-test
            // predicates `Eq(1)` / `Ne(0)`): filters out `node == 0` ray-restore selects (`0x0aa8`),
            // inverted `Ne(u32::MAX)` selects (`0x10a0`), and front-face `Eq(0xfe)` `min_f32` updates (`0x36a8`).
            if !matches!(
                commit,
                Commit::Eq(u32::MAX) | Commit::Ne(0xFE) | Commit::Eq(1) | Commit::Ne(0)
            ) {
                continue;
            }
            // Skip sibling selects that commit `t` / `hit_kind` / `bary_i` / `bary_j` or float ALU
            // results (e.g. nearest front-face `v_min_f32` `t`) under the same decision compare.
            let cand_is_scalar_attr = sel.read(Reg::V(cand_reg)).is_some_and(|cv| {
                tv.t.contains(&cv)
                    || tv.hit_kind.contains(&cv)
                    || tv.bary_i.contains(&cv)
                    || tv.bary_j.contains(&cv)
                    || defs.inst.get(&cv).is_some_and(|&(db, di)| {
                        matches!(
                            p.blocks[db].insts[di].name(),
                            "v_min_f32" | "v_max_f32" | "v_add_f32" | "v_mul_f32" | "v_fma_f32" | "v_sub_f32"
                        )
                    })
            });
            if cand_is_scalar_attr {
                continue;
            }
            let commit_dst = if is_direct_dst {
                dst_reg
            } else {
                let keep_op = if on_set { &sv.src[0] } else { &sv.src[1] };
                let &Operand::Vector { reg: keep_reg, .. } = keep_op else {
                    continue;
                };
                if keep_reg == dst_reg {
                    dst_reg
                } else {
                    let copied_to_keep = p.blocks.iter().enumerate().any(|(b, blk)| {
                        region.w[b]
                            && blk.insts.iter().any(|ins| {
                                ins.name() == "v_mov_b32"
                                    && ins.write(Reg::V(keep_reg)).is_some()
                                    && ins.read(Reg::V(dst_reg)).is_some()
                            })
                    });
                    if copied_to_keep { keep_reg } else { continue }
                }
            };
            // Never treat a ray origin/direction restore (`0x0aa8`) as a hit commit.
            if ray[1..7]
                .iter()
                .any(|&r| r & RAY_SGPR == 0 && r as u8 == commit_dst)
            {
                continue;
            }
            if let Some((_, list)) = by_cmp.iter_mut().find(|(k, _)| *k == (cb, ci)) {
                list.push((sel_i, decision, commit, cand_reg, commit_dst));
            } else {
                by_cmp.push(((cb, ci), vec![(sel_i, decision, commit, cand_reg, commit_dst)]));
            }
        }

        // Helper: returns true if `v` is directly used inside `W` as the base of an
        // instance-header `+52` (`Contribution`) or `+60` (`Base`) load (so it is `Instance`,
        // not triangle `Hit`).
        let cand_loads_inst_hdr_in_w = |v: u8| -> bool {
            let mut vals = HashSet::new();
            let target = Reg::V(v);
            for (_b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| region.w[*b]) {
                for ph in &blk.phis {
                    if ph.reg == target {
                        vals.insert(ph.value);
                    }
                }
                for ins in &blk.insts {
                    vals.extend(ins.write(target));
                }
            }
            if vals.is_empty() {
                return false;
            }
            p.blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| region.w[*b])
                .flat_map(|(_, blk)| blk.insts.iter())
                .any(|ins| {
                    ins.name() == "global_load_dword"
                        && matches!(const_offset_from(p, defs, ins, &vals), Some(56 | 60 | 112))
                })
        };

        for ((cb, ci), mut sels) in by_cmp {
            if seen_cmp.contains(&(cb, ci)) {
                continue;
            }
            if sels.len() > 1 {
                sels.sort_by_key(|&(_, _, _, cand_reg, commit_dst)| {
                    let is_inst = cand_loads_inst_hdr_in_w(cand_reg);
                    let has_st = has_strict_status_test_after_exit(p, region, commit_dst);
                    let (_, dst_inst_only) =
                        instance_ptr_loads_after_exit(p, cfg, defs, region, commit_dst, None);
                    (is_inst, dst_inst_only, !has_st)
                });
            }
            for (sel_i, decision, commit, cand_reg, commit_dst) in sels {
                let can_use_ci = ci < sel_i
                    && !insts[ci..sel_i].iter().any(|ins| {
                        ins.write(Reg::V(cand_reg)).is_some()
                            || ins.write(Reg::S(EXEC)).is_some()
                            || (p.wave64 && ins.write(Reg::S(EXEC + 1)).is_some())
                    });
                // For `Commit::Ne(0xfe)` single-block bodies (`f22a76fc:s3,s4`, `08e50a38:s2`,
                // `3adb6fc8:s1,s2`), the front-face `t` select sits between `ci` and `sel_i` so
                // `J` MUST be `sel_i`; for `Commit::Eq(u32::MAX)`, sibling commit selects sit
                // between `ci` and `sel_i` so `J` MUST prefer `ci`.
                let ji_candidates: Vec<usize> = if matches!(commit, Commit::Ne(0xFE)) {
                    if can_use_ci {
                        vec![sel_i, ci]
                    } else {
                        vec![sel_i]
                    }
                } else if can_use_ci {
                    vec![ci, sel_i]
                } else {
                    vec![sel_i]
                };

                let mut found_for_sel: Option<DiscoveredBody> = None;
                // 1. Single-block body slice inside `jb` (scan entire `min_start..ji` so
                //    `FORCE_NON_OPAQUE` single-block bodies after inline triangle intersection
                //    such as `f22a76fc:s3,s4` `c=0x3694, j=0x36b0` are always reached).
                'single: for &ji in &ji_candidates {
                    let mut min_start = 0;
                    for k in (0..ji).rev() {
                        if forbidden_in_body(&insts[k])
                            || insts[k].write(Reg::S(EXEC)).is_some()
                            || (p.wave64 && insts[k].write(Reg::S(EXEC + 1)).is_some())
                        {
                            min_start = k + 1;
                            break;
                        }
                    }
                    for start_i in min_start..ji {
                        let mut blocks = vec![false; p.blocks.len()];
                        blocks[jb] = true;
                        let range = BodyRange {
                            c: (jb, start_i),
                            j: (jb, ji),
                            blocks,
                        };
                        if let Some(bd) = try_build_body(
                            p,
                            cfg,
                            defs,
                            region,
                            tv,
                            range,
                            (cb, ci),
                            decision,
                            commit,
                            cand_reg,
                            commit_dst,
                        ) {
                            found_for_sel = Some(bd);
                            break 'single;
                        }
                    }
                }

                // 2. Multi-block structured candidate body slice (nested `if`/`else` / diamond CFG)
                //    walking immediate dominators upward from `jb` strictly inside `W \ {E}`.
                //    Continue upward to the outermost valid non-bypass dominator so inner body
                //    merge diamonds (`3adb6fc8:s0`, `306e8053:s1`, `08e50a38:s0`) do not truncate
                //    leading candidate field loads (`0x12a8..0x1348`).
                if found_for_sel.is_none() {
                    let mut dom = cfg.idom[jb];
                    while dom != usize::MAX && dom != jb && region.w[dom] && dom != region.e {
                        // Never swallow an opaque-bypass fork jumping directly to `jb` once a
                        // valid enclosed body has already been found.
                        let is_bypass_fork = found_for_sel.is_some()
                            && p.blocks[dom].exit.successors().contains(&jb);
                        if !is_bypass_fork
                            && let Some(blocks) = slice_multiblock_body(p, cfg, &region.w, dom, jb)
                        {
                            let dom_insts = &p.blocks[dom].insts;
                            let mut min_start = 0;
                            for k in (0..dom_insts.len()).rev() {
                                if forbidden_in_body(&dom_insts[k]) {
                                    min_start = k + 1;
                                    break;
                                }
                            }
                            let max_start = dom_insts.len().min(min_start + 12);
                            'dom_try: for start_i in min_start..max_start {
                                if start_i + 1 == dom_insts.len()
                                    && dom_insts[start_i].name().starts_with("s_cbranch_")
                                {
                                    continue;
                                }
                                for &ji in &ji_candidates {
                                    let range = BodyRange {
                                        c: (dom, start_i),
                                        j: (jb, ji),
                                        blocks: blocks.clone(),
                                    };
                                    if let Some(bd) = try_build_body(
                                        p,
                                        cfg,
                                        defs,
                                        region,
                                        tv,
                                        range,
                                        (cb, ci),
                                        decision,
                                        commit,
                                        cand_reg,
                                        commit_dst,
                                    ) {
                                        found_for_sel = Some(bd);
                                        break 'dom_try;
                                    }
                                }
                            }
                        }
                        let next = cfg.idom[dom];
                        if next == dom {
                            break;
                        }
                        dom = next;
                    }
                }

                if let Some(bd) = found_for_sel {
                    let is_primary = |c: Commit| matches!(c, Commit::Eq(u32::MAX) | Commit::Ne(0xFE));
                    if let Some((prev_cmp, prev_bd)) = &best {
                        if *prev_cmp != (cb, ci) {
                            // Prefer real retail commit predicates (`Eq(u32::MAX)` / `Ne(0xfe)`) over
                            // synthetic `Eq(1)` / `Ne(0)` matches; fail closed only when two distinct
                            // commits of the same priority collide.
                            match (is_primary(prev_bd.commit), is_primary(bd.commit)) {
                                (false, true) => {
                                    seen_cmp.insert((cb, ci));
                                    best = Some(((cb, ci), bd));
                                    break;
                                }
                                (true, false) => break,
                                _ => return None,
                            }
                        }
                        break;
                    }
                    seen_cmp.insert((cb, ci));
                    best = Some(((cb, ci), bd));
                    break;
                }
            }
        }
    }
    best.map(|(_, bd)| bd)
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
    let target = Reg::V(reg);
    p.blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| w[*b])
        .any(|(b, blk)| {
            blk.phis
                .iter()
                .any(|ph| ph.reg == target && set.contains(&ph.value))
                || blk.insts.iter().enumerate().any(|(i, ins)| {
                    !body.contains(b, i) && ins.write(target).is_some_and(|v| set.contains(&v))
                })
        })
}

fn is_instance_ptr_in_body_range(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    w: &[bool],
    range: &BodyRange,
    reg: u8,
) -> bool {
    let mut vals = HashSet::new();
    let target = Reg::V(reg);
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for ph in &blk.phis {
            if ph.reg == target {
                vals.insert(ph.value);
            }
        }
        for (i, ins) in blk.insts.iter().enumerate() {
            if !range.contains(b, i) {
                vals.extend(ins.write(target));
            }
        }
    }
    if vals.is_empty() {
        return false;
    }
    cfg.rpo.iter().filter(|&&b| range.blocks[b]).any(|&b| {
        let from = if b == range.c.0 { range.c.1 } else { 0 };
        let to = if b == range.j.0 {
            range.j.1
        } else {
            p.blocks[b].insts.len()
        };
        p.blocks[b].insts[from..to].iter().any(|ins| {
            ins.name() == "global_load_dword"
                && matches!(
                    const_offset_from(p, defs, ins, &vals),
                    Some(48 | 52 | 56 | 60 | 112)
                )
        })
    })
}

fn collect_body_ptr_values_for(
    p: &Program,
    w: &[bool],
    body: Option<&BodyRange>,
    regs_with_meaning: &[(u8, Meaning)],
    want: Meaning,
) -> HashSet<Value> {
    let mut vals = HashSet::new();
    let ptr_regs: Vec<u8> = regs_with_meaning
        .iter()
        .filter(|&&(_, m)| m == want)
        .map(|&(r, _)| r)
        .collect();
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for ph in &blk.phis {
            if let Reg::V(v) = ph.reg
                && ptr_regs.contains(&v)
            {
                vals.insert(ph.value);
            }
        }
        for (i, ins) in blk.insts.iter().enumerate() {
            if body.is_none_or(|r| !r.contains(b, i)) {
                for &r in &ptr_regs {
                    vals.extend(ins.write(Reg::V(r)));
                }
            }
        }
    }
    vals
}

/// Checks whether a candidate VGPR holding `rcp_denom` is used strictly for sign comparisons
/// with `0.0` inside `body_insts` (matching `sites::facing_check`, 38/64 root RT shaders).
/// Checks only reads of SSA values belonging to `rcp_denom` (so reusing the VGPR later in
/// the body for `v_min_f32` front-face `t`, e.g. `3adb6fc8:s1,s2` `v52`, does not reject it).
fn used_only_as_facing_in_body(
    p: &Program,
    body_insts: &[&Inst],
    v: u8,
    rcp_denom: &HashSet<Value>,
) -> bool {
    let reg = Reg::V(v);
    let mut seen = false;
    for &ins in body_insts {
        if !ir::operand_reads(p, ins).contains(&reg) {
            continue;
        }
        if !ins.read(reg).is_some_and(|rv| rcp_denom.contains(&rv)) {
            continue;
        }
        seen = true;
        let name = ins.name();
        if !name.starts_with("v_cmp_") || !name.ends_with("_f32") {
            return false;
        }
        let Fields::Valu(val) = &ins.fields else {
            return false;
        };
        if val.src.len() < 2 {
            return false;
        }
        let other_is_zero = (sites::regs_of(&val.src[0]).contains(&reg)
            && operand_float(&val.src[1]) == Some(0.0))
            || (sites::regs_of(&val.src[1]).contains(&reg)
                && operand_float(&val.src[0]) == Some(0.0));
        if !other_is_zero {
            return false;
        }
    }
    seen
}

/// Checks whether an SGPR candidate is XORed into a hit-kind value (instance front-CCW flag,
/// directly or after a 1-bit `v_bfe_u32`/`v_and_b32` extract into a `0xFE`/`0xFF` select, e.g.
/// `3adb6fc8:s1,s2` `s32`/`s24`, `306e8053:s3,s4`).
fn is_scalar_winding_in_body(
    p: &Program,
    defs: &DefMap,
    body_insts: &[&Inst],
    sreg: u8,
    hit_kind: &HashSet<Value>,
) -> bool {
    let reg = Reg::S(sreg);
    let mut bit_vals: HashSet<Value> = HashSet::new();
    let mut hitkind_sel_vals: HashSet<Value> = HashSet::new();
    for &ins in body_insts {
        if ins.name() == "v_cndmask_b32"
            && let Fields::Valu(val) = &ins.fields
            && val.src.len() >= 2
        {
            let resolve_op = |op: &Operand| -> Option<u32> {
                sites::constant(op).or_else(|| {
                    let r = sites::regs_of(op).into_iter().next()?;
                    resolve_const_u32(p, defs, ins.read(r)?, 4)
                })
            };
            if matches!(
                (resolve_op(&val.src[0]), resolve_op(&val.src[1])),
                (Some(0xFE), Some(0xFF)) | (Some(0xFF), Some(0xFE))
            ) {
                for &(_, w) in &ins.writes {
                    hitkind_sel_vals.insert(w);
                }
            }
        }
        if matches!(ins.name(), "v_bfe_u32" | "v_and_b32") && ins.read(reg).is_some() {
            for &(_, w) in &ins.writes {
                bit_vals.insert(w);
            }
        }
    }
    body_insts.iter().any(|ins| {
        let uses_sreg = ins.read(reg).is_some();
        let uses_bit = ins.reads.iter().any(|&(_, v)| bit_vals.contains(&v));
        let uses_hk = ins
            .reads
            .iter()
            .any(|&(_, v)| hit_kind.contains(&v) || hitkind_sel_vals.contains(&v));
        (matches!(ins.name(), "v_xor_b32" | "v_bfe_u32" | "v_and_b32") && uses_sreg && uses_hk)
            || (ins.name() == "v_xor_b32" && uses_bit && uses_hk)
    })
}

/// Checks whether an SGPR candidate acts as a candidate instance pointer (tested against `0`
/// via `s_cmp_*` or directly used as a `global_load_dword` base at instance offsets, reading
/// its incoming SSA value defined outside `range` so reused scratch SGPRs like `s0` in
/// `002e93a6`/`96ccb14e`/`dbdbf362` keep `Meaning::Offset`).
fn is_scalar_instance_in_body(
    defs: &DefMap,
    range: &BodyRange,
    body_insts: &[&Inst],
    sreg: u8,
) -> bool {
    let reg = Reg::S(sreg);
    let is_defined_inside = |v: Value| -> bool {
        defs.inst
            .get(&v)
            .is_some_and(|&(db, di)| range.contains(db, di))
            || defs
                .phi
                .get(&v)
                .is_some_and(|&(pb, _)| range.blocks[pb] && pb != range.c.0)
    };
    let mut seen = false;
    for &ins in body_insts {
        let Some(v) = ins.read(reg) else {
            continue;
        };
        if is_defined_inside(v) {
            continue;
        }
        if matches!(ins.name(), "s_cmp_eq_u32" | "s_cmp_lg_u32" | "v_cmp_ne_u32" | "v_cmp_eq_u32") {
            seen = true;
        } else if ins.name() == "global_load_dword"
            && matches!(load_imm_offset(ins), Some(48 | 52 | 56 | 60 | 112))
        {
            seen = true;
        }
    }
    seen
}

/// Checks whether VGPR `v` read inside the candidate body is actually a committed output
/// written ONLY at/after commit `J` (i.e. `Site::entry_in_body` on an accept-first-hit walk,
/// holding its value at `E` when the body runs: `002e93a6:v39`, `07c93bfb:v37`, `0e64f14f:v43`,
/// `96ccb14e:v42`, `dbdbf362:v14`).
fn is_entry_in_body_output(
    p: &Program,
    region: &Region,
    range: &BodyRange,
    cmp_at: (usize, usize),
    v: u8,
) -> bool {
    let reg = Reg::V(v);
    let (jb, ci) = cmp_at;
    let cmp_writes: HashSet<Value> = p.blocks[jb].insts[ci]
        .writes
        .iter()
        .map(|&(_, val)| val)
        .collect();
    // Must be updated by a commit `v_cndmask_b32` in `jb` at/after `ci` preserving its old value
    // on miss (`src0 == v` or `src1 == v`) under the commit compare's mask.
    let updated_at_commit = p.blocks[jb].insts[ci..].iter().any(|ins| {
        if ins.name() != "v_cndmask_b32" || ins.write(reg).is_none() {
            return false;
        }
        let Fields::Valu(sv) = &ins.fields else {
            return false;
        };
        let mask_reg = match sv.src.get(2) {
            Some(&Operand::Scalar { code, .. }) => Reg::S(code),
            _ => Reg::S(VCC),
        };
        let uses_cmp = ins
            .read(mask_reg)
            .is_some_and(|mv| cmp_writes.contains(&mv));
        let dst_op = Operand::Vector { reg: v, dwords: 1 };
        uses_cmp && sv.src.len() >= 2 && (sv.src[0] == dst_op || sv.src[1] == dst_op)
    });
    if !updated_at_commit {
        return false;
    }
    // Must NOT be written inside `W` on any path before `C` (e.g. in `test`'s block or `C`'s
    // block before `C`).
    if p.blocks[region.test.0]
        .insts
        .iter()
        .any(|ins| ins.write(reg).is_some())
    {
        return false;
    }
    if p.blocks[range.c.0].insts[..range.c.1]
        .iter()
        .any(|ins| ins.write(reg).is_some())
    {
        return false;
    }
    true
}

/// Checks whether a candidate VGPR `v` carries the instance's front-counter-clockwise
/// winding bit (`Meaning::Zero`, XORed into `HitKind` or a `0xFE`/`0xFF` face select inside
/// `body_insts`, 22 body sites such as `08e50a38`, `0f9382de`, `0fa0a1fc`, `41d94341`).
fn is_candidate_winding_in_body(
    p: &Program,
    defs: &DefMap,
    w: &[bool],
    range: &BodyRange,
    body_insts: &[&Inst],
    v: u8,
    hit_kind: &HashSet<Value>,
) -> bool {
    let reg = Reg::V(v);
    let mut read_vals: HashSet<Value> = HashSet::new();
    let mut bit_vals: HashSet<Value> = HashSet::new();
    let mut hitkind_sel_vals: HashSet<Value> = HashSet::new();
    let mut used_in_xor_or_bit = false;
    for &ins in body_insts {
        if ins.name() == "v_cndmask_b32"
            && let Fields::Valu(val) = &ins.fields
            && val.src.len() >= 2
        {
            let resolve_op = |op: &Operand| -> Option<u32> {
                sites::constant(op).or_else(|| {
                    let r = sites::regs_of(op).into_iter().next()?;
                    resolve_const_u32(p, defs, ins.read(r)?, 4)
                })
            };
            if matches!(
                (resolve_op(&val.src[0]), resolve_op(&val.src[1])),
                (Some(0xFE), Some(0xFF)) | (Some(0xFF), Some(0xFE))
            ) {
                for &(_, w) in &ins.writes {
                    hitkind_sel_vals.insert(w);
                }
            }
        }
        if let Some(val) = ins.read(reg)
            && ir::operand_reads(p, ins).contains(&reg)
        {
            read_vals.insert(val);
            let name = ins.name();
            if matches!(name, "v_bfe_u32" | "v_and_b32") {
                for &(_, w) in &ins.writes {
                    bit_vals.insert(w);
                }
            }
            if matches!(name, "v_xor_b32" | "v_bfe_u32" | "v_and_b32" | "v_or_b32")
                && ins
                    .reads
                    .iter()
                    .any(|&(_, rv)| hit_kind.contains(&rv) || hitkind_sel_vals.contains(&rv))
            {
                used_in_xor_or_bit = true;
            }
        }
    }
    if !used_in_xor_or_bit && !bit_vals.is_empty() {
        used_in_xor_or_bit = body_insts.iter().any(|ins| {
            ins.name() == "v_xor_b32"
                && ins.reads.iter().any(|&(_, rv)| bit_vals.contains(&rv))
                && ins
                    .reads
                    .iter()
                    .any(|&(_, rv)| hit_kind.contains(&rv) || hitkind_sel_vals.contains(&rv))
        });
    }
    if used_in_xor_or_bit {
        return true;
    }
    // Check if `v` was extracted in `W \ body` as a 1-bit winding flag (`v_bfe_u32(_, _, 1)`
    // or `v_and_b32(_, 1)` / `v_lshrrev_b32`) from an instance `+52` load.
    let mut vis = HashSet::new();
    let mut work: Vec<(Value, u32)> = read_vals.into_iter().map(|val| (val, 0)).collect();
    let mut saw_bit_extract = false;
    let mut saw_inst52 = false;
    while let Some((val, depth)) = work.pop() {
        if depth > 6 || !vis.insert(val) {
            continue;
        }
        if let Some(&(pb, pk)) = defs.phi.get(&val) {
            if w[pb] {
                for &arg in &p.blocks[pb].phis[pk].args {
                    work.push((arg, depth + 1));
                }
            }
            continue;
        }
        let Some(&(b, i)) = defs.inst.get(&val) else {
            continue;
        };
        if !w[b] || range.contains(b, i) {
            continue;
        }
        let ins = &p.blocks[b].insts[i];
        match ins.name() {
            "global_load_dword" | "s_load_dword" => {
                if load_imm_offset(ins) == Some(52)
                    || (load_imm_offset(ins) == Some(0) && addr_chain_has_const_add(p, defs, ins, 52))
                {
                    saw_inst52 = true;
                }
            }
            "v_bfe_u32" | "s_bfe_u32" => {
                let width = match &ins.fields {
                    Fields::Valu(val) => val.src.get(2).and_then(sites::constant),
                    Fields::Sop { src, .. } => src.get(2).and_then(sites::constant),
                    _ => None,
                };
                if width == Some(1) {
                    saw_bit_extract = true;
                }
                for &(_, rv) in &ins.reads {
                    work.push((rv, depth + 1));
                }
            }
            "v_and_b32" | "s_and_b32" | "v_lshrrev_b32" | "s_lshr_b32" | "v_mov_b32"
            | "s_mov_b32" | "v_cndmask_b32" => {
                if matches!(ins.name(), "v_and_b32" | "s_and_b32") {
                    let src: &[Operand] = match &ins.fields {
                        Fields::Valu(val) => &val.src,
                        Fields::Sop { src, .. } => src,
                        _ => &[],
                    };
                    if src.iter().any(|op| sites::constant(op) == Some(1)) {
                        saw_bit_extract = true;
                    }
                }
                for &(_, rv) in &ins.reads {
                    work.push((rv, depth + 1));
                }
            }
            _ => {}
        }
    }
    saw_bit_extract && saw_inst52
}

/// Checks whether an SGPR candidate feeds address arithmetic ending in `global_load_dword`
/// candidate field loads (`Body::scalars` `Meaning::Offset`), using forward `sites::follow`
/// dataflow inside `range` (catches low/high 64-bit node-offset dwords and view-base masks
/// such as `s0/s28/s29` in `002e93a6` and `s14/s40/s41` in `0e64f14f`).
fn is_scalar_offset_in_body(
    p: &Program,
    cfg: &Cfg,
    range: &BodyRange,
    body_insts: &[&Inst],
    sreg: u8,
) -> bool {
    let reg = Reg::S(sreg);
    let mut tainted: crate::det::HashSet<Value> = crate::det::HashSet::default();
    for &ins in body_insts {
        if let Some(v) = ins.read(reg) {
            tainted.insert(v);
        }
    }
    if tainted.is_empty() {
        return false;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            if !range.blocks[b] {
                continue;
            }
            if b != range.c.0 {
                for ph in &p.blocks[b].phis {
                    if !tainted.contains(&ph.value) && ph.args.iter().any(|a| tainted.contains(a)) {
                        tainted.insert(ph.value);
                        changed = true;
                    }
                }
            }
            let from = if b == range.c.0 { range.c.1 } else { 0 };
            let to = if b == range.j.0 {
                range.j.1
            } else {
                p.blocks[b].insts.len()
            };
            for ins in &p.blocks[b].insts[from..to] {
                let Some(data) = sites::data_sources(ins) else {
                    continue;
                };
                if ins
                    .reads
                    .iter()
                    .any(|(r, v)| data.contains(r) && tainted.contains(v))
                {
                    for &(_, w) in &ins.writes {
                        changed |= tainted.insert(w);
                    }
                }
            }
        }
    }
    body_insts.iter().any(|ins| {
        ins.name() == "global_load_dword" && {
            let op_reads = ir::operand_reads(p, ins);
            ins.reads
                .iter()
                .any(|&(r, v)| op_reads.contains(&r) && tainted.contains(&v))
        }
    })
}

/// Classifies `global_load_dword*` instructions in `insts` against symbolic triangle, instance,
/// and `Field::Base` provenance sets (fixpoint over multi-step `Base` chains).
/// When `allow_extended` is `true` (post-`X` committed loads only), also classifies
/// `ObjectToWorld(k)`, `TriangleOrder`, `Scale`, and `TriangleVertex(k)`.
#[allow(clippy::too_many_arguments)]
fn classify_field_loads_in(
    p: &Program,
    defs: &DefMap,
    insts: &[&Inst],
    tri_vals: &mut HashSet<Value>,
    inst_vals: &mut HashSet<Value>,
    base_vals: &mut HashSet<Value>,
    offset_vals: Option<&HashSet<Value>>,
    fail_on_unknown: bool,
    allow_extended: bool,
) -> Option<Vec<(usize, Field)>> {
    let mut loads_by_off: HashMap<usize, Field> = HashMap::new();
    let mut order_vals: HashSet<Value> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &ins in insts {
            let name = ins.name();
            if !name.starts_with("global_load_dword") {
                continue;
            }
            if loads_by_off.contains_key(&ins.machine.offset) {
                continue;
            }
            let tri_off = const_offset_from(p, defs, ins, tri_vals);
            let inst_off = const_offset_from(p, defs, ins, inst_vals);
            let base_off = const_offset_from(p, defs, ins, base_vals);
            let offset_off = offset_vals.and_then(|ov| const_offset_from(p, defs, ins, ov));
            let has_inst_or_off =
                !inst_vals.is_empty() || offset_vals.is_some_and(|ov| !ov.is_empty());
            let (off, is_tri, is_inst, from_base) = match (tri_off, inst_off, base_off, offset_off) {
                // Triangle load through BLAS `Base` (`Base + (tri_ptr << 3) + 48/52/56/60`) must
                // keep triangle semantics when no direct `inst_off` matched.
                (Some(to), None, Some(_), _) if matches!(to, 48 | 52 | 56 | 60) => {
                    (to, true, false, false)
                }
                // Separate instance pointer matched -> prefer instance semantics when distinct.
                (Some(_), Some(io), _, _) => (io, false, true, false),
                (Some(to), None, _, _) => (to, true, !has_inst_or_off, false),
                (None, Some(io), _, _) => (io, false, true, false),
                // BVH32 candidate body instance loads via `view_base + s_offset` (`Meaning::Offset`).
                (None, None, _, Some(oo)) => (oo, false, true, false),
                (None, None, Some(bo), None) => (bo, false, true, true),
                (None, None, None, None) => continue,
            };
            // Defer `global_load_dwordx3` triangle-vertex loads (`0 | 12 | 24`) to the post-fixpoint
            // pass below once `order_vals` is fully populated.
            if allow_extended
                && name == "global_load_dwordx3"
                && is_tri
                && matches!(off, 0 | 12 | 24)
            {
                continue;
            }
            let field = match (off, is_tri, is_inst, from_base) {
                (0..=44, false, true, false) if allow_extended && off % 4 == 0 => {
                    Field::ObjectToWorld((off / 4) as u8)
                }
                (48, true, false, false) => Field::Geometry,
                (48, true, true, false) if tri_off.is_some() && inst_off.is_none() => Field::Geometry,
                (48, _, _, _) => Field::InstanceId,
                (52 | 56, true, false, false) => Field::Primitive,
                (52, true, true, false) if tri_off.is_some() && inst_off.is_none() => Field::Primitive,
                (52, _, _, _) => Field::Contribution,
                (56, true, true, false) if tri_off.is_some() && inst_off.is_none() => Field::Primitive,
                (60, true, false, false) if allow_extended => {
                    for w in &ins.writes {
                        order_vals.insert(w.1);
                    }
                    Field::TriangleOrder
                }
                (60, true, true, false)
                    if allow_extended && tri_off.is_some() && inst_off.is_none() =>
                {
                    for w in &ins.writes {
                        order_vals.insert(w.1);
                    }
                    Field::TriangleOrder
                }
                (60, false, true, true) if allow_extended => Field::Scale,
                (56 | 60, _, _, _) => {
                    for w in &ins.writes {
                        base_vals.insert(w.1);
                    }
                    Field::Base
                }
                (112, _, _, _) => Field::InstanceIndex,
                _ if !fail_on_unknown => continue,
                _ => return None,
            };
            loads_by_off.insert(ins.machine.offset, field);
            changed = true;
        }
    }
    // Post-fixpoint pass for post-`X` triangle vertex corner loads (`Field::TriangleVertex(0|3|6)`),
    // now that `order_vals` and `base_vals` have reached fixpoint so order-indexed `offset: 0`
    // loads decode exact corners `0 / 3 / 6` instead of collapsing to `TriangleVertex(0)`.
    if allow_extended {
        for &ins in insts {
            let name = ins.name();
            if !matches!(name, "global_load_dwordx3" | "global_load_dword")
                || loads_by_off.contains_key(&ins.machine.offset)
            {
                continue;
            }
            if !order_vals.is_empty()
                && let Some(vo) =
                    match_triangle_vertex_offset(p, defs, ins, tri_vals, &order_vals)
            {
                loads_by_off.insert(ins.machine.offset, Field::TriangleVertex(vo));
                continue;
            }
            if name == "global_load_dwordx3"
                && let Some(to) = const_offset_from(p, defs, ins, tri_vals)
                && matches!(to, 0 | 12 | 24)
            {
                loads_by_off.insert(ins.machine.offset, Field::TriangleVertex((to / 4) as u8));
            }
        }
    }
    let mut out: Vec<(usize, Field)> = loads_by_off.into_iter().collect();
    out.sort_unstable_by_key(|&(off, _)| off);
    Some(out)
}

/// Recognizes post-`X` triangle vertex corner loads (`Field::TriangleVertex(0 | 3 | 6)`)
/// whose address derives from `tri_vals` and a previously classified `TriangleOrder` word.
/// Decodes RDNA2's `TriangleOrder` corner bit-offset selection on `offset: 0` loads:
/// - `v_bfe_u32(_, ((66072 >> ((order << 1) & 30)) << 2) & 12, 3)` -> `TriangleVertex(3)`
/// - `v_bfe_u32(_, (order << 2) & 12, 3)` -> `TriangleVertex(0)`
/// - `v_bfe_u32(_, order & 12, 3)` -> `TriangleVertex(6)`
fn match_triangle_vertex_offset(
    p: &Program,
    defs: &DefMap,
    ins: &Inst,
    tri_vals: &HashSet<Value>,
    order_vals: &HashSet<Value>,
) -> Option<u8> {
    if !matches!(ins.name(), "global_load_dwordx3" | "global_load_dword") {
        return None;
    }
    let imm = load_imm_offset(ins)?;
    let lo_addr = match &ins.fields {
        Fields::Flat { addr: Some(a), .. } => sites::regs_of(a).into_iter().next(),
        _ => None,
    };
    // Use BFS so shallow `v_bfe_u32` -> `TriangleOrder` chains are always discovered before deep
    // phi graphs on the sibling base-pointer operand can exhaust the visit budget.
    let mut vis = HashSet::new();
    let mut work: std::collections::VecDeque<Value> = lo_addr
        .and_then(|r| ins.read(r))
        .into_iter()
        .collect();
    let mut saw_tri = const_offset_from(p, defs, ins, tri_vals).is_some();
    let mut saw_order = false;
    let mut bfe_off_val: Option<Value> = None;
    let mut steps = 0usize;
    while let Some(v) = work.pop_front() {
        if steps > 512 || !vis.insert(v) {
            continue;
        }
        steps += 1;
        if tri_vals.contains(&v) {
            saw_tri = true;
            continue;
        }
        if order_vals.contains(&v) {
            saw_order = true;
            continue;
        }
        if let Some(&(pb, pk)) = defs.phi.get(&v) {
            for &arg in &p.blocks[pb].phis[pk].args {
                work.push_back(arg);
            }
            continue;
        }
        if let Some(&(b, i)) = defs.inst.get(&v) {
            let def = &p.blocks[b].insts[i];
            if def.name() == "v_bfe_u32"
                && bfe_off_val.is_none()
                && let Fields::Valu(bv) = &def.fields
                && bv.src.len() >= 3
                && sites::constant(&bv.src[2]) == Some(3)
                && let Some(off_r) = sites::regs_of(&bv.src[1]).into_iter().next()
                && let Some(ov) = def.read(off_r)
            {
                bfe_off_val = Some(ov);
                work.push_back(ov);
                continue;
            }
            // Follow explicit source operands ONLY (never implicit old-value `dst` reads or
            // `EXEC`, which would contaminate corner 0/3/6 tracing with overwritten registers).
            let src_ops: &[Operand] = match &def.fields {
                Fields::Valu(fv) => &fv.src,
                Fields::Sop { src, .. } => src,
                _ => &[],
            };
            for op in src_ops {
                for r in sites::regs_of(op) {
                    if let Some(rv) = def.read(r) {
                        work.push_back(rv);
                    }
                }
            }
        }
    }
    if !(saw_tri && saw_order) {
        return None;
    }
    if imm != 0 {
        return match imm {
            12 => Some(3),
            24 => Some(6),
            _ => None,
        };
    }
    if let Some(ov) = bfe_off_val {
        let mut ovis = HashSet::new();
        let mut owork = std::collections::VecDeque::from([ov]);
        let mut saw_lut_66072 = false;
        let mut saw_shl2 = false;
        let mut saw_ord_in_off = false;
        while let Some(cur) = owork.pop_front() {
            if !ovis.insert(cur) {
                continue;
            }
            if order_vals.contains(&cur) {
                saw_ord_in_off = true;
                continue;
            }
            if let Some(&(pb, pk)) = defs.phi.get(&cur) {
                for &arg in &p.blocks[pb].phis[pk].args {
                    owork.push_back(arg);
                }
                continue;
            }
            if let Some(&(b, i)) = defs.inst.get(&cur) {
                let def = &p.blocks[b].insts[i];
                if let Fields::Valu(fv) = &def.fields {
                    let op_const = |op: &Operand| -> Option<u32> {
                        sites::constant(op).or_else(|| {
                            let r = sites::regs_of(op).into_iter().next()?;
                            let sv = def.read(r)?;
                            resolve_const_u32(p, defs, sv, 8)
                        })
                    };
                    if fv.src.iter().any(|op| op_const(op) == Some(66072)) {
                        saw_lut_66072 = true;
                    }
                    // For `v_lshrrev_b32(shift, order_val)` unpacking the byte from `TriangleOrder`,
                    // stop at `order_vals` rather than walking the unrelated shift-amount operand.
                    if def.name() == "v_lshrrev_b32"
                        && fv.src.len() >= 2
                        && let Some(vr) = sites::regs_of(&fv.src[1]).into_iter().next()
                        && let Some(vv) = def.read(vr)
                        && order_vals.contains(&vv)
                    {
                        saw_ord_in_off = true;
                        continue;
                    }
                    if def.name() == "v_lshlrev_b32"
                        && fv.src.first().and_then(op_const) == Some(2)
                    {
                        saw_shl2 = true;
                    }
                    for op in &fv.src {
                        for r in sites::regs_of(op) {
                            if let Some(rv) = def.read(r) {
                                owork.push_back(rv);
                            }
                        }
                    }
                }
            }
        }
        if saw_ord_in_off {
            return Some(if saw_lut_66072 {
                3
            } else if saw_shl2 {
                0
            } else {
                6
            });
        }
    }
    Some(0)
}

/// Compact fixed-size register bitset matching `ir.rs`'s 514-register domain (`[u64; 9]`).
#[inline]
fn reg_bit(r: Reg) -> usize {
    match r {
        Reg::S(c) => usize::from(c),
        Reg::Scc => 256,
        Reg::V(v) => 257 + usize::from(v),
        Reg::ModeIeee => 513,
    }
}

/// Computes registers defined in `W` (outside `body`) that are live at exit `X` using
/// SSA `Value`-flow over `W` and blocks reachable from `X` without re-entering `W`.
/// Builds an SSA `EXEC`-narrowing subset lattice (`s_and_saveexec_*`, `s_and*`, `s_andn2*`,
/// `v_cmpx*`, `s_mov` copies, uniform `phi`s) so a write under `E1` kills prior values for
/// readers under any `E2 ⊆ E1`, while still exposing `old_v` whenever `EXEC` widens or a
/// partial write (`v_writelane_b32`, `sdwa`/`dpp`, `keeps_dst_bits`) preserves inactive lanes.
fn live_out_of_walk(
    p: &Program,
    region: &Region,
    body: Option<&BodyRange>,
    other_walks: Option<&[bool]>,
) -> HashSet<Reg> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Kills {
        len: u8,
        items: [(u32, u32); 4],
    }
    impl Kills {
        const EMPTY: Self = Self {
            len: 0,
            items: [(u32::MAX, u32::MAX); 4],
        };
        fn as_slice(&self) -> &[(u32, u32)] {
            &self.items[..self.len as usize]
        }
    }

    let n = p.blocks.len();
    let in_other = |b: usize| other_walks.is_some_and(|ow| ow[b]);
    let mut reach = vec![false; n];
    let mut rqueue = Vec::new();
    if region.x < n && !region.w[region.x] && !in_other(region.x) {
        reach[region.x] = true;
        rqueue.push(region.x);
    }
    let mut qi = 0;
    while qi < rqueue.len() {
        let b = rqueue[qi];
        qi += 1;
        for s in p.blocks[b].exit.successors() {
            if !region.w[s] && !in_other(s) && !reach[s] {
                reach[s] = true;
                rqueue.push(s);
            }
        }
    }
    if rqueue.is_empty() {
        return HashSet::new();
    }

    let mut max_val = 0usize;
    for blk in &p.blocks {
        for ph in &blk.phis {
            max_val = max_val.max(ph.value.0 as usize);
            for &a in &ph.args {
                max_val = max_val.max(a.0 as usize);
            }
        }
        for ins in &blk.insts {
            for &(_, v) in &ins.reads {
                max_val = max_val.max(v.0 as usize);
            }
            for &(_, v) in &ins.writes {
                max_val = max_val.max(v.0 as usize);
            }
        }
    }
    let nv = max_val + 1;

    // Build SSA `canon` + `narrow_parent` trees for `EXEC` (lo, and hi on wave64).
    let mut canon_lo: Vec<u32> = (0..nv as u32).collect();
    let mut canon_hi: Vec<u32> = (0..nv as u32).collect();
    let mut parent_lo: Vec<u32> = vec![u32::MAX; nv];
    let mut parent_hi: Vec<u32> = vec![u32::MAX; nv];
    let is_sub = |mut child: u32, anc: u32, parent: &[u32]| -> bool {
        if child == u32::MAX || anc == u32::MAX {
            return false;
        }
        for _ in 0..16 {
            if child == anc {
                return true;
            }
            let p_next = parent[child as usize];
            if p_next == u32::MAX || p_next == child {
                return false;
            }
            child = p_next;
        }
        false
    };
    let set_alias = |canon: &mut [u32], dst: Value, src_canon: u32| -> bool {
        let d = dst.0 as usize;
        if canon[d] != src_canon {
            canon[d] = src_canon;
            true
        } else {
            false
        }
    };
    let set_narrow = |canon: &[u32], parent: &mut [u32], dst: Value, p_val: Value| -> bool {
        let dc = canon[dst.0 as usize];
        let pc = canon[p_val.0 as usize];
        if dc == pc || parent[dc as usize] == pc || is_sub(pc, dc, parent) {
            return false;
        }
        parent[dc as usize] = pc;
        true
    };
    let exec_lo_reg = Reg::S(EXEC);
    let exec_hi_reg = Reg::S(EXEC + 1);
    let mut ex_changed = true;
    while ex_changed {
        ex_changed = false;
        for &b in &rqueue {
            let blk = &p.blocks[b];
            for ph in &blk.phis {
                if !matches!(ph.reg, Reg::S(_)) {
                    continue;
                }
                let mut same_lo: Option<u32> = None;
                let mut ok_lo = true;
                let mut same_hi: Option<u32> = None;
                let mut ok_hi = true;
                for (pi, &arg) in ph.args.iter().enumerate() {
                    let Some(&pred) = blk.preds.get(pi) else {
                        ok_lo = false;
                        ok_hi = false;
                        break;
                    };
                    if !reach[pred] {
                        if region.w[pred] && !(b == region.x && is_exec(ph.reg, p.wave64)) {
                            ok_lo = false;
                            ok_hi = false;
                            break;
                        }
                        continue;
                    }
                    let cl = canon_lo[arg.0 as usize];
                    match same_lo {
                        None => same_lo = Some(cl),
                        Some(prev) if prev != cl => ok_lo = false,
                        _ => {}
                    }
                    if p.wave64 {
                        let ch = canon_hi[arg.0 as usize];
                        match same_hi {
                            None => same_hi = Some(ch),
                            Some(prev) if prev != ch => ok_hi = false,
                            _ => {}
                        }
                    }
                }
                if ok_lo && let Some(c) = same_lo {
                    ex_changed |= set_alias(&mut canon_lo, ph.value, c);
                }
                if p.wave64 && ok_hi && let Some(c) = same_hi {
                    ex_changed |= set_alias(&mut canon_hi, ph.value, c);
                }
            }
            for ins in &blk.insts {
                let name = ins.name();
                if name.starts_with("v_cmpx_") {
                    if let (Some(oe), Some(ne)) = (ins.read(exec_lo_reg), ins.write(exec_lo_reg)) {
                        ex_changed |= set_narrow(&canon_lo, &mut parent_lo, ne, oe);
                    }
                    if p.wave64
                        && let (Some(oe), Some(ne)) =
                            (ins.read(exec_hi_reg), ins.write(exec_hi_reg))
                    {
                        ex_changed |= set_narrow(&canon_hi, &mut parent_hi, ne, oe);
                    }
                    continue;
                }
                let Fields::Sop {
                    dst: Some(Operand::Scalar { code, dwords }),
                    src,
                    ..
                } = &ins.fields
                else {
                    continue;
                };
                if name == "s_and_saveexec_b32" && *dwords == 1 {
                    if let Some(oe) = ins.read(exec_lo_reg) {
                        if let Some(sv) = ins.write(Reg::S(*code)) {
                            let c = canon_lo[oe.0 as usize];
                            ex_changed |= set_alias(&mut canon_lo, sv, c);
                        }
                        if let Some(ne) = ins.write(exec_lo_reg) {
                            ex_changed |= set_narrow(&canon_lo, &mut parent_lo, ne, oe);
                        }
                    }
                } else if name == "s_and_saveexec_b64" && *dwords == 2 {
                    if let Some(oe) = ins.read(exec_lo_reg) {
                        if let Some(sv) = ins.write(Reg::S(*code)) {
                            let c = canon_lo[oe.0 as usize];
                            ex_changed |= set_alias(&mut canon_lo, sv, c);
                        }
                        if let Some(ne) = ins.write(exec_lo_reg) {
                            ex_changed |= set_narrow(&canon_lo, &mut parent_lo, ne, oe);
                        }
                    }
                    if p.wave64 && let Some(oe) = ins.read(exec_hi_reg) {
                        if let Some(sv) = ins.write(Reg::S(*code + 1)) {
                            let c = canon_hi[oe.0 as usize];
                            ex_changed |= set_alias(&mut canon_hi, sv, c);
                        }
                        if let Some(ne) = ins.write(exec_hi_reg) {
                            ex_changed |= set_narrow(&canon_hi, &mut parent_hi, ne, oe);
                        }
                    }
                } else if name == "s_or_saveexec_b32" && *dwords == 1 {
                    if let (Some(oe), Some(sv)) = (ins.read(exec_lo_reg), ins.write(Reg::S(*code)))
                    {
                        let c = canon_lo[oe.0 as usize];
                        ex_changed |= set_alias(&mut canon_lo, sv, c);
                    }
                } else if name == "s_or_saveexec_b64" && *dwords == 2 {
                    if let (Some(oe), Some(sv)) = (ins.read(exec_lo_reg), ins.write(Reg::S(*code)))
                    {
                        let c = canon_lo[oe.0 as usize];
                        ex_changed |= set_alias(&mut canon_lo, sv, c);
                    }
                    if p.wave64
                        && let (Some(oe), Some(sv)) =
                            (ins.read(exec_hi_reg), ins.write(Reg::S(*code + 1)))
                    {
                        let c = canon_hi[oe.0 as usize];
                        ex_changed |= set_alias(&mut canon_hi, sv, c);
                    }
                } else if matches!(
                    name,
                    "s_and_b32" | "s_and_b64" | "s_andn2_b32" | "s_andn2_b64"
                ) && *code == EXEC
                {
                    let pick_parent = |hi: bool| -> Option<Value> {
                        let s0 = match src.first() {
                            Some(&Operand::Scalar { code: sc, .. }) => {
                                ins.read(Reg::S(sc + u8::from(hi)))
                            }
                            _ => None,
                        };
                        if matches!(name, "s_andn2_b32" | "s_andn2_b64") {
                            return s0;
                        }
                        if s0.is_some() {
                            return s0;
                        }
                        match src.get(1) {
                            Some(&Operand::Scalar { code: sc, .. }) => {
                                ins.read(Reg::S(sc + u8::from(hi)))
                            }
                            _ => None,
                        }
                    };
                    if let (Some(pv), Some(ne)) = (pick_parent(false), ins.write(exec_lo_reg)) {
                        ex_changed |= set_narrow(&canon_lo, &mut parent_lo, ne, pv);
                    }
                    if p.wave64
                        && matches!(name, "s_and_b64" | "s_andn2_b64")
                        && let (Some(pv), Some(ne)) = (pick_parent(true), ins.write(exec_hi_reg))
                    {
                        ex_changed |= set_narrow(&canon_hi, &mut parent_hi, ne, pv);
                    }
                } else if name == "s_mov_b32"
                    && *dwords == 1
                    && let Some(&Operand::Scalar {
                        code: sc,
                        dwords: 1,
                    }) = src.first()
                {
                    if let (Some(sv), Some(dv)) = (ins.read(Reg::S(sc)), ins.write(Reg::S(*code))) {
                        let cl = canon_lo[sv.0 as usize];
                        ex_changed |= set_alias(&mut canon_lo, dv, cl);
                        if p.wave64 {
                            let ch = canon_hi[sv.0 as usize];
                            ex_changed |= set_alias(&mut canon_hi, dv, ch);
                        }
                    }
                } else if name == "s_mov_b64"
                    && *dwords == 2
                    && let Some(&Operand::Scalar {
                        code: sc,
                        dwords: 2,
                    }) = src.first()
                {
                    if let (Some(sv), Some(dv)) = (ins.read(Reg::S(sc)), ins.write(Reg::S(*code))) {
                        let cl = canon_lo[sv.0 as usize];
                        ex_changed |= set_alias(&mut canon_lo, dv, cl);
                    }
                    if p.wave64
                        && let (Some(sv), Some(dv)) =
                            (ins.read(Reg::S(sc + 1)), ins.write(Reg::S(*code + 1)))
                    {
                        let ch = canon_hi[sv.0 as usize];
                        ex_changed |= set_alias(&mut canon_hi, dv, ch);
                    }
                }
            }
        }
    }

    let exec_pair_sub = |r: (u32, u32), w: (u32, u32)| -> bool {
        is_sub(r.0, w.0, &parent_lo) && (!p.wave64 || is_sub(r.1, w.1, &parent_hi))
    };
    let read_killed = |kills: Kills, reader: Option<(u32, u32)>| -> bool {
        let Some(re) = reader else { return false };
        kills.as_slice().iter().any(|&kw| exec_pair_sub(re, kw))
    };
    let add_kill = |kills: Kills, kw: (u32, u32)| -> Kills {
        if kills.as_slice().iter().any(|&k| exec_pair_sub(kw, k)) {
            return kills;
        }
        let mut out = Kills::EMPTY;
        for &k in kills.as_slice() {
            if !exec_pair_sub(k, kw) && (out.len as usize) < 4 {
                out.items[out.len as usize] = k;
                out.len += 1;
            }
        }
        if (out.len as usize) < 4 {
            out.items[out.len as usize] = kw;
            out.len += 1;
        }
        out
    };
    let intersect_kills = |a: Kills, b: Kills| -> Kills {
        let mut out = Kills::EMPTY;
        for &ka in a.as_slice() {
            if b.as_slice().iter().any(|&kb| exec_pair_sub(ka, kb)) && (out.len as usize) < 4 {
                out.items[out.len as usize] = ka;
                out.len += 1;
            }
        }
        for &kb in b.as_slice() {
            if a.as_slice().iter().any(|&ka| exec_pair_sub(kb, ka))
                && !out.as_slice().iter().any(|&ko| exec_pair_sub(kb, ko))
                && (out.len as usize) < 4
            {
                out.items[out.len as usize] = kb;
                out.len += 1;
            }
        }
        out
    };

    // Seed taint from `W \ body` definitions (`Unkilled` = live on all lanes).
    let mut origin: Vec<Option<Reg>> = vec![None; nv];
    let mut state: Vec<Option<Kills>> = vec![None; nv];
    let mut work: Vec<Value> = Vec::new();
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| region.w[*b]) {
        if body.is_none() {
            for ph in &blk.phis {
                if !is_exec_or_vcc(ph.reg, p.wave64) {
                    let i = ph.value.0 as usize;
                    if origin[i].is_none() {
                        origin[i] = Some(ph.reg);
                        state[i] = Some(Kills::EMPTY);
                        work.push(ph.value);
                    }
                }
            }
        }
        for (idx, ins) in blk.insts.iter().enumerate() {
            if body.is_none_or(|r| !r.contains(b, idx)) {
                for &(r, val) in &ins.writes {
                    if !is_exec_or_vcc(r, p.wave64) {
                        let i = val.0 as usize;
                        if origin[i].is_none() {
                            origin[i] = Some(r);
                            state[i] = Some(Kills::EMPTY);
                            work.push(val);
                        }
                    }
                }
            }
        }
    }

    // Precompute SSA edges `(next_val, Option<kill_exec>)` over `W` `phi`s and `reach`
    // (`phi` + masked/partial VALU writes). Deliberately skip `body` scratch pass-throughs
    // (matching `sites::walk_defs`) so body temporaries never mask as walk live-outs.
    let mut edges: Vec<Vec<(Value, Option<(u32, u32)>)>> = vec![Vec::new(); nv];
    let mut direct_reads: Vec<(Value, Option<(u32, u32)>)> = Vec::new();
    let exec_pair_of = |ins: &Inst| -> Option<(u32, u32)> {
        let lo = canon_lo[ins.read(exec_lo_reg)?.0 as usize];
        let hi = if p.wave64 {
            canon_hi[ins.read(exec_hi_reg)?.0 as usize]
        } else {
            0
        };
        Some((lo, hi))
    };
    for (_b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| region.w[*b]) {
        for ph in &blk.phis {
            if is_exec_or_vcc(ph.reg, p.wave64) {
                continue;
            }
            for (pi, &arg) in ph.args.iter().enumerate() {
                if let Some(&pred) = blk.preds.get(pi)
                    && region.w[pred]
                {
                    edges[arg.0 as usize].push((ph.value, None));
                }
            }
        }
    }
    // Backward SSA dead-ALU pruning inside `reach` (matching `sites.rs:4385`):
    // a `Valu`/`Sop` instruction (non-`EXEC`-write) none of whose written `Value`s reaches any
    // non-ALU/branch/`EXEC` effect is dead and does not make its operands live out of `W`.
    let is_pure_alu = |ins: &Inst| -> bool {
        matches!(ins.fields, Fields::Valu(_) | Fields::Sop { .. })
            && !ins.writes.is_empty()
            && !ins.writes.iter().any(|&(r, _)| is_exec(r, p.wave64))
    };
    let mut rev_deps: Vec<Vec<Value>> = vec![Vec::new(); nv];
    let mut needed = vec![false; nv];
    let mut nq: Vec<Value> = Vec::new();
    for &b in &rqueue {
        let blk = &p.blocks[b];
        for ph in &blk.phis {
            let pv = ph.value.0 as usize;
            for (pi, &arg) in ph.args.iter().enumerate() {
                if let Some(&pred) = blk.preds.get(pi)
                    && reach[pred]
                {
                    rev_deps[pv].push(arg);
                }
            }
        }
        for ins in &blk.insts {
            if is_pure_alu(ins) {
                let op_reads = ir::operand_reads(p, ins);
                let mut op_bits = [0u64; 9];
                for r in op_reads {
                    let i = reg_bit(r);
                    op_bits[i >> 6] |= 1u64 << (i & 63);
                }
                let is_wl = ins.name() == "v_writelane_b32";
                for &(_, wv) in &ins.writes {
                    let wi = wv.0 as usize;
                    for &(rr, rv) in &ins.reads {
                        let i = reg_bit(rr);
                        let in_ops = (op_bits[i >> 6] & (1u64 << (i & 63))) != 0;
                        if in_ops || (is_wl && ins.write(rr).is_some()) {
                            rev_deps[wi].push(rv);
                        }
                    }
                }
            } else {
                for &(_, rv) in &ins.reads {
                    let ri = rv.0 as usize;
                    if !needed[ri] {
                        needed[ri] = true;
                        nq.push(rv);
                    }
                }
            }
        }
    }
    let mut ni_q = 0;
    while ni_q < nq.len() {
        let v = nq[ni_q];
        ni_q += 1;
        for &dep in &rev_deps[v.0 as usize] {
            let di = dep.0 as usize;
            if !needed[di] {
                needed[di] = true;
                nq.push(dep);
            }
        }
    }

    for &b in &rqueue {
        let blk = &p.blocks[b];
        for ph in &blk.phis {
            if is_exec_or_vcc(ph.reg, p.wave64) {
                continue;
            }
            for (pi, &arg) in ph.args.iter().enumerate() {
                if let Some(&pred) = blk.preds.get(pi)
                    && (region.w[pred] || reach[pred])
                {
                    edges[arg.0 as usize].push((ph.value, None));
                }
            }
        }
        for ins in &blk.insts {
            let op_reads = ir::operand_reads(p, ins);
            let mut op_bits = [0u64; 9];
            for r in op_reads {
                let i = reg_bit(r);
                op_bits[i >> 6] |= 1u64 << (i & 63);
            }
            let is_wl = ins.name() == "v_writelane_b32";
            let ex_pair = exec_pair_of(ins);
            let partial_opcode = is_wl
                || ir::keeps_dst_bits(ins.name())
                || matches!(&ins.fields, Fields::Valu(v) if v.sdwa.is_some() || v.dpp.is_some());
            let inst_needed = !is_pure_alu(ins)
                || ins.writes.iter().any(|&(_, wv)| needed[wv.0 as usize]);
            for &(r, rv) in &ins.reads {
                if is_exec_or_vcc(r, p.wave64) {
                    continue;
                }
                let i = reg_bit(r);
                let in_ops = (op_bits[i >> 6] & (1u64 << (i & 63))) != 0;
                if in_ops || (is_wl && ins.write(r).is_some()) {
                    if inst_needed {
                        direct_reads.push((rv, ex_pair));
                    }
                } else if matches!(r, Reg::V(_))
                    && let Some(wv) = ins.write(r)
                {
                    let kill = if partial_opcode { None } else { ex_pair };
                    edges[rv.0 as usize].push((wv, kill));
                }
            }
        }
    }

    let mut wi = 0;
    while wi < work.len() {
        let v = work[wi];
        wi += 1;
        let orig = origin[v.0 as usize];
        let cur = state[v.0 as usize].unwrap_or(Kills::EMPTY);
        for &(next, kill) in &edges[v.0 as usize] {
            let propagated = match kill {
                Some(kw) => add_kill(cur, kw),
                None => cur,
            };
            let ni = next.0 as usize;
            let next_state = match state[ni] {
                None => {
                    origin[ni] = orig;
                    Some(propagated)
                }
                Some(prev) => {
                    let merged = intersect_kills(prev, propagated);
                    if merged == prev {
                        continue;
                    }
                    Some(merged)
                }
            };
            state[ni] = next_state;
            work.push(next);
        }
    }

    let mut out = HashSet::new();
    for (rv, reader_exec) in direct_reads {
        let i = rv.0 as usize;
        if let (Some(r), Some(kills)) = (origin[i], state[i])
            && !read_killed(kills, reader_exec)
        {
            out.insert(r);
        }
    }
    out
}

/// Checks whether register `v` is initialized to 0 (directly or via a constant-0 copy such
/// as `v_mov_b32 v14, v16` in `32ed072b`/`02737aba`/`559d9f01`) entering `E` and updated by
/// `v_add_u32`/`v_add_nc_u32` +1 inside `W`.
fn is_iter_counter(p: &Program, defs: &DefMap, region: &Region, v: u8) -> bool {
    let reg = Reg::V(v);
    let outside_preds: Vec<usize> = p.blocks[region.e]
        .preds
        .iter()
        .copied()
        .filter(|&q| !region.w[q])
        .collect();
    let init_zero = if let Some(ph) = p.blocks[region.e].phis.iter().find(|ph| ph.reg == reg) {
        !outside_preds.is_empty()
            && p.blocks[region.e]
                .preds
                .iter()
                .zip(&ph.args)
                .filter(|&(&q, _)| !region.w[q])
                .all(|(_, &arg)| resolve_const_u32(p, defs, arg, 8) == Some(0))
    } else if let Some(first_wr) = p.blocks[region.e].insts.iter().find(|i| i.write(reg).is_some())
        && first_wr.name() == "v_mov_b32"
        && let Fields::Valu(val) = &first_wr.fields
        && let Some(op) = val.src.first()
    {
        sites::constant(op) == Some(0)
            || sites::regs_of(op)
                .into_iter()
                .next()
                .and_then(|r| first_wr.read(r))
                .is_some_and(|sv| resolve_const_u32(p, defs, sv, 8) == Some(0))
    } else {
        !outside_preds.is_empty()
            && outside_preds.iter().all(|&q| {
                p.blocks[q].insts.iter().rev().find_map(|i| {
                    if i.write(reg).is_some() {
                        match &i.fields {
                            Fields::Valu(val) if i.name() == "v_mov_b32" => {
                                let op = val.src.first()?;
                                Some(
                                    sites::constant(op) == Some(0)
                                        || sites::regs_of(op)
                                            .into_iter()
                                            .next()
                                            .and_then(|r| i.read(r))
                                            .is_some_and(|sv| resolve_const_u32(p, defs, sv, 8) == Some(0)),
                                )
                            }
                            _ => Some(false),
                        }
                    } else {
                        None
                    }
                }) == Some(true)
            })
    };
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
    if init_zero && inc {
        return true;
    }
    // Also recognize cap-flag outputs (`Meaning::Zero`, e.g. `645f9200` `v37`, `4e816e1e` `v34`,
    // `07c93bfb` `v53`, `f22a76fc` `v45/v25/v49/v51`, `3592426e` `v46`, `08e50a38` `v21`):
    // `s_cmp*_u32` / `s_cmpk_*_u32` / `v_cmp_*_u32` against `0xFFFF`/`0xFFFE` or an incremented
    // loop counter -> `0` or `-1` via `v_cndmask_b32` (VOP2 or VOP3) or `s_cselect_b32` + `v_mov_b32`.
    let is_loop_inc_val = |rv: Value| -> bool {
        let mut vis_inc = HashSet::new();
        let mut q_inc = vec![(rv, 0u32)];
        while let Some((cur, d)) = q_inc.pop() {
            if d > 6 || !vis_inc.insert(cur) {
                continue;
            }
            if let Some(&(pb, pk)) = defs.phi.get(&cur)
                && region.w[pb]
            {
                for &arg in &p.blocks[pb].phis[pk].args {
                    q_inc.push((arg, d + 1));
                }
                continue;
            }
            if let Some(&(ib, ii)) = defs.inst.get(&cur)
                && region.w[ib]
            {
                let i_ins = &p.blocks[ib].insts[ii];
                let is_plus_one = match (i_ins.name(), &i_ins.fields) {
                    ("s_addk_i32", Fields::Sop { imm: Some(1), .. }) => true,
                    ("s_add_i32" | "s_add_u32", Fields::Sop { src, .. }) => {
                        src.iter().any(|op| sites::constant(op) == Some(1))
                    }
                    ("v_add_u32" | "v_add_nc_u32" | "v_add_co_u32", Fields::Valu(v)) => {
                        v.src.iter().any(|op| sites::constant(op) == Some(1))
                    }
                    _ => false,
                };
                if is_plus_one {
                    return true;
                }
            }
        }
        false
    };
    let traces_to_cap_cmp = |seed: Value| -> bool {
        let mut vis = HashSet::new();
        let mut work = vec![(seed, 0u32)];
        while let Some((sv, d)) = work.pop() {
            if d > 16 || !vis.insert(sv) {
                continue;
            }
            if let Some(&(pb, pk)) = defs.phi.get(&sv) {
                for &arg in &p.blocks[pb].phis[pk].args {
                    work.push((arg, d + 1));
                }
                continue;
            }
            if let Some(&(db, di)) = defs.inst.get(&sv) {
                let di_ins = &p.blocks[db].insts[di];
                if matches!(
                    di_ins.name(),
                    "s_cmp_le_u32"
                        | "s_cmp_lt_u32"
                        | "s_cmp_ge_u32"
                        | "s_cmp_gt_u32"
                        | "s_cmp_eq_u32"
                        | "s_cmp_lg_u32"
                        | "s_cmpk_le_u32"
                        | "s_cmpk_lt_u32"
                        | "s_cmpk_ge_u32"
                        | "s_cmpk_gt_u32"
                        | "s_cmpk_eq_u32"
                        | "s_cmpk_lg_u32"
                        | "v_cmp_gt_u32"
                        | "v_cmp_le_u32"
                        | "v_cmp_lt_u32"
                        | "v_cmp_ge_u32"
                ) {
                    let has_cap_const = match &di_ins.fields {
                        Fields::Valu(v) => v
                            .src
                            .iter()
                            .any(|op| matches!(sites::constant(op), Some(0xFFFF | 0xFFFE))),
                        Fields::Sop { src, imm, .. } => {
                            matches!(*imm, Some(0xFFFF | 0xFFFE))
                                || src
                                    .iter()
                                    .any(|op| matches!(sites::constant(op), Some(0xFFFF | 0xFFFE)))
                        }
                        _ => false,
                    };
                    let is_cap_cmp =
                        has_cap_const || di_ins.reads.iter().any(|&(_, rv)| is_loop_inc_val(rv));
                    if is_cap_cmp {
                        return true;
                    }
                }
                for &(_, rv) in &di_ins.reads {
                    work.push((rv, d + 1));
                }
            }
        }
        false
    };
    let is_cap_flag = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| region.w[*b])
        .flat_map(|(_, blk)| blk.insts.iter())
        .any(|i| {
            if i.write(reg).is_none() {
                return false;
            }
            if i.name() == "v_cndmask_b32"
                && matches!(&i.fields, Fields::Valu(val) if val.src.len() >= 2 && matches!(
                    (sites::constant(&val.src[0]), sites::constant(&val.src[1])),
                    (Some(0), Some(u32::MAX)) | (Some(u32::MAX), Some(0))
                ))
            {
                let mask_r = match &i.fields {
                    Fields::Valu(val) => match val.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                        _ => Reg::S(VCC),
                    },
                    _ => return false,
                };
                return i.read(mask_r).is_some_and(traces_to_cap_cmp);
            }
            if i.name() == "v_mov_b32"
                && let Fields::Valu(val) = &i.fields
                && let Some(&Operand::Scalar { code, .. }) = val.src.first()
                && let Some(sv) = i.read(Reg::S(code))
            {
                // Wave-uniform scalar pass counter copied to a VGPR (`s_add_i32 s44, s44, 1;
                // v_mov_b32 v25, s44` in `f22a76fc`, `3592426e`, `36f04a4e`, `be59cd59`, etc.).
                if is_loop_inc_val(sv) {
                    return true;
                }
                // Scalar cap select (`s_cmpk_gt_u32 s11, 0xfffe; s_cselect_b32 sX, -1, 0; v_mov_b32 v_cap, sX`).
                if let Some(&(sb, si)) = defs.inst.get(&sv) {
                    let s_ins = &p.blocks[sb].insts[si];
                    if s_ins.name() == "s_cselect_b32"
                        && let Fields::Sop { src, .. } = &s_ins.fields
                        && src.len() >= 2
                        && matches!(
                            (sites::constant(&src[0]), sites::constant(&src[1])),
                            (Some(0), Some(u32::MAX)) | (Some(u32::MAX), Some(0))
                        )
                    {
                        return s_ins.read(Reg::Scc).is_some_and(traces_to_cap_cmp);
                    }
                }
            }
            false
        });
    is_cap_flag
}

/// Checks whether every read of VGPR `v` after `X` (outside `W`) is a committed-status test
/// (`== 0`, `!= 0`, `& 4`) or address arithmetic feeding a committed field load.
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
                let ok_ptr_op = sites::status_test(inst, reg)
                    || (sites::data_sources(inst).is_some_and(|d| d.contains(&reg))
                        && (inst.name().starts_with("global_load_dword")
                            || matches!(
                                inst.name(),
                                "v_and_b32" | "v_lshrrev_b32" | "v_lshlrev_b32" | "v_lshlrev_b64"
                                    | "v_add_co_u32" | "v_add_nc_u32" | "v_or_b32" | "v_mov_b32"
                            )));
                if !ok_ptr_op {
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

/// Returns `(loads_node_hdr, loads_instance_only)` indicating whether register `v` is used
/// outside `W` as the base of `global_load_dword` header offsets (`48/52/56/60/112`) and
/// whether it loads instance-exclusive offsets (`0..=44` `ObjectToWorld` or `112` `InstanceIndex`).
fn instance_ptr_loads_after_exit(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    v: u8,
    all_walks: Option<&[bool]>,
) -> (bool, bool) {
    let target = Reg::V(v);
    let mut ptr_vals: HashSet<Value> = HashSet::new();
    for (_b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| region.w[*b]) {
        for ph in &blk.phis {
            if ph.reg == target {
                ptr_vals.insert(ph.value);
            }
        }
        for ins in &blk.insts {
            ptr_vals.extend(ins.write(target));
        }
    }
    if ptr_vals.is_empty() {
        return (false, false);
    }
    let mut any_hdr = false;
    let mut inst_only = false;
    for &b in &cfg.rpo {
        if region.w[b] || all_walks.is_some_and(|aw| aw[b]) {
            continue;
        }
        for ins in &p.blocks[b].insts {
            if !ins.name().starts_with("global_load_dword") {
                continue;
            }
            match const_offset_from(p, defs, ins, &ptr_vals) {
                Some(0..=44 | 112) => {
                    any_hdr = true;
                    inst_only = true;
                }
                Some(48 | 52 | 56 | 60) => {
                    any_hdr = true;
                }
                _ => {}
            }
        }
    }
    (any_hdr, inst_only)
}

#[cfg(test)]
fn used_as_instance_ptr_after_exit(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    v: u8,
) -> bool {
    instance_ptr_loads_after_exit(p, cfg, defs, region, v, None).0
}

/// Checks whether a `v_writelane_b32` stack VGPR `sv` written in `W` is read before being
/// overwritten after `X` (matching `Meaning::Stack`).
fn used_as_stack_after_exit(p: &Program, region: &Region, sv: u8) -> bool {
    let reg = Reg::V(sv);
    let mut vis = vec![false; p.blocks.len()];
    let mut work = vec![region.x];
    while let Some(b) = work.pop() {
        if region.w[b] || std::mem::replace(&mut vis[b], true) {
            continue;
        }
        let mut killed = false;
        for ins in &p.blocks[b].insts {
            if ir::operand_reads(p, ins).contains(&reg) {
                return true;
            }
            if ins.write(reg).is_some() {
                killed = true;
                break;
            }
        }
        if !killed {
            work.extend(p.blocks[b].exit.successors());
        }
    }
    false
}

/// Checks whether `v` is directly read by a `sites::status_test` instruction after `X` before overwrite.
fn has_strict_status_test_after_exit(p: &Program, region: &Region, v: u8) -> bool {
    let reg = Reg::V(v);
    let mut vis = vec![false; p.blocks.len()];
    let mut work = vec![region.x];
    while let Some(b) = work.pop() {
        if region.w[b] || std::mem::replace(&mut vis[b], true) {
            continue;
        }
        let mut killed = false;
        for ins in &p.blocks[b].insts {
            if ir::operand_reads(p, ins).contains(&reg) && sites::status_test(ins, reg) {
                return true;
            }
            if ins.write(reg).is_some() {
                killed = true;
                break;
            }
        }
        if !killed {
            work.extend(p.blocks[b].exit.successors());
        }
    }
    false
}

/// Classifies live-out registers and (for candidate-body walks) post-`X` committed field loads.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn classify_outputs_and_loads(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    ray: [u16; 7],
    tv: &TriValues,
    body: Option<&DiscoveredBody>,
    other_walks: Option<&[bool]>,
) -> Option<(Vec<(u8, Meaning)>, Vec<(usize, Field)>, u8)> {
    let body_range = body.map(|b| &b.range);
    let live = live_out_of_walk(p, region, body_range, other_walks);
    classify_outputs_and_loads_with_live(p, cfg, defs, region, ray, tv, body, live, &[], None)
}

#[allow(clippy::too_many_arguments)]
fn classify_outputs_and_loads_with_live(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    region: &Region,
    ray: [u16; 7],
    tv: &TriValues,
    body: Option<&DiscoveredBody>,
    live: HashSet<Reg>,
    extra_entry_outputs: &[(u8, Meaning)],
    all_walks: Option<&[bool]>,
) -> Option<(Vec<(u8, Meaning)>, Vec<(usize, Field)>, u8)> {
    let body_range = body.map(|b| &b.range);
    let mut outputs: Vec<(u8, Meaning)> = Vec::new();
    let mut hit_reg: Option<u8> = body.map(|b| b.commit_dst);

    let mut live_sorted: Vec<Reg> = live.into_iter().collect();
    live_sorted.sort_unstable();

    let mut ptr_cands: Vec<u8> = Vec::new();
    let mut unclassified: Vec<u8> = Vec::new();
    for r in live_sorted {
        let Reg::V(v) = r else {
            // Live-out SGPR defined inside walk -> fail closed unless sites::exec_kept handles EXEC.
            return None;
        };
        if hit_reg == Some(v) {
            outputs.push((v, Meaning::Hit));
            continue;
        }
        if ray[0] & RAY_SGPR == 0 && v == ray[0] as u8 {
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
        if is_iter_counter(p, defs, region, v) {
            outputs.push((v, Meaning::Zero));
            continue;
        }
        // Classify deterministic value-set outputs (`HitKind`/`BaryI`/`BaryJ`/`Stack`) and
        // instance-exclusive pointers (`0..=44` / `112`) BEFORE assigning `Meaning::Hit` vs
        // `Meaning::Instance` so neither a barycentric VGPR nor a triangle pointer steals the
        // wrong role.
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
        let (any_hdr, inst_only) =
            instance_ptr_loads_after_exit(p, cfg, defs, region, v, all_walks);
        if inst_only {
            outputs.push((v, Meaning::Instance));
            continue;
        }
        if any_hdr {
            if body.is_some_and(|bd| bd.candidates.iter().any(|&(cr, _)| cr == v) && v != bd.commit_dst) {
                return None;
            }
            ptr_cands.push(v);
            continue;
        }
        if body.is_none()
            && p.blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| region.w[*b])
                .flat_map(|(_, blk)| blk.insts.iter())
                .any(|i| i.name() == "v_writelane_b32" && i.write(Reg::V(v)).is_some())
        {
            outputs.push((v, Meaning::Stack));
            continue;
        }
        unclassified.push(v);
    }
    for v in unclassified {
        if body.is_none() && hit_reg.is_none() && used_only_as_status_test(p, region, v) {
            hit_reg = Some(v);
            outputs.push((v, Meaning::Hit));
            continue;
        }
        #[cfg(test)]
        if std::env::var_os("LARP_DIAG_BDD").is_some() {
            eprintln!("    CLASSIFY_REJ E={:#x} unclassified=V({v}) outputs={outputs:?}", p.blocks[region.e].offset);
        }
        return None;
    }
    if hit_reg.is_none() && body.is_none() {
        let status_ptrs: Vec<u8> = ptr_cands
            .iter()
            .copied()
            .filter(|&v| has_strict_status_test_after_exit(p, region, v))
            .collect();
        if status_ptrs.len() == 1 {
            let hv = status_ptrs[0];
            hit_reg = Some(hv);
            outputs.push((hv, Meaning::Hit));
            for pv in ptr_cands {
                if pv != hv {
                    outputs.push((pv, Meaning::Instance));
                }
            }
        } else if ptr_cands.len() == 1 && outputs.iter().any(|o| o.1 == Meaning::Instance) {
            let hv = ptr_cands[0];
            hit_reg = Some(hv);
            outputs.push((hv, Meaning::Hit));
        } else if ptr_cands.len() == 2 {
            // Disambiguate `(Hit, Instance)` on body-less BVH32 walks (`b0f71128`, `47c46db3`):
            // the `Instance` pointer loads `Field::Base` (`+56`/`+60`) whose result feeds a load
            // combined with the `Hit` triangle pointer (and/or is written from a top-level SGPR).
            let outside_insts: Vec<&Inst> = cfg
                .rpo
                .iter()
                .filter(|&&b| !region.w[b] && all_walks.is_none_or(|aw| !aw[b]))
                .flat_map(|&b| p.blocks[b].insts.iter())
                .collect();
            let ptr_vals_of = |v: u8| -> HashSet<Value> {
                collect_body_ptr_values_for(p, &region.w, body_range, &[(v, Meaning::Hit)], Meaning::Hit)
            };
            let feeds_base_to = |inst_v: u8, tri_v: u8| -> bool {
                let ivs = ptr_vals_of(inst_v);
                let tvs = ptr_vals_of(tri_v);
                let mut bvs: HashSet<Value> = HashSet::new();
                for &ins in &outside_insts {
                    if ins.name() == "global_load_dword"
                        && matches!(const_offset_from(p, defs, ins, &ivs), Some(56 | 60))
                    {
                        for &(_, w) in &ins.writes {
                            bvs.insert(w);
                        }
                    }
                }
                if bvs.is_empty() {
                    return false;
                }
                outside_insts.iter().any(|ins| {
                    ins.name() == "global_load_dword"
                        && matches!(const_offset_from(p, defs, ins, &tvs), Some(48 | 52 | 56))
                        && const_offset_from(p, defs, ins, &bvs).is_some()
                })
            };
            let a = ptr_cands[0];
            let b = ptr_cands[1];
            let a_is_inst = feeds_base_to(a, b);
            let b_is_inst = feeds_base_to(b, a);
            if a_is_inst != b_is_inst {
                let (iv, hv) = if a_is_inst { (a, b) } else { (b, a) };
                hit_reg = Some(hv);
                outputs.push((hv, Meaning::Hit));
                outputs.push((iv, Meaning::Instance));
            } else {
                return None;
            }
        } else {
            return None;
        }
    } else {
        for pv in ptr_cands {
            outputs.push((pv, Meaning::Instance));
        }
    }

    // On body-less walks (`sites::meanings_check` forbids `Meaning::Stack` on sites with a
    // candidate body), keep any `v_writelane_b32` stack VGPR that is read after `X` (BDD
    // liveness already catches any masked first write in `X` that preserves inactive lanes).
    if body.is_none() {
        for (_b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| region.w[*b]) {
            for ins in &blk.insts {
                if ins.name() == "v_writelane_b32"
                    && let Some(&(Reg::V(sv), _)) = ins.writes.first()
                    && !outputs.iter().any(|&(r, _)| r == sv)
                    && used_as_stack_after_exit(p, region, sv)
                {
                    outputs.push((sv, Meaning::Stack));
                }
            }
        }
    }

    // Append `Site::entry_in_body` outputs discovered from BDD `at_c[k]` (accept-first-hit
    // committed outputs like `0e64f14f:v43`, `96ccb14e:v42`, `dbdbf362:v14` that are read at
    // their entry-at-E value inside the body and written only at commit).
    for &(r, m) in extra_entry_outputs {
        if !outputs.iter().any(|&(er, _)| er == r) {
            outputs.push((r, m));
        }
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

    // Match `sites::check_body`: fail closed if a candidate body writes any non-`Hit` output
    // register (`a41f0b55:s0` `V(57)`).
    if let Some(br) = body_range {
        for &(r, m) in &outputs {
            if m != Meaning::Hit
                && p.blocks.iter().enumerate().any(|(b, blk)| {
                    br.blocks[b]
                        && blk
                            .insts
                            .iter()
                            .enumerate()
                            .any(|(i, ins)| br.contains(b, i) && ins.write(Reg::V(r)).is_some())
                })
            {
                return None;
            }
        }
    }

    // Discover post-X committed field loads (allowed on candidate-body walks AND extended
    // body-less sites whose outputs include Instance/HitKind/Bary or post-X field reads).
    let mut loads = Vec::new();
    let has_ptr_outputs = body.is_some()
        || outputs
            .iter()
            .any(|o| matches!(o.1, Meaning::Instance | Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ));
    if has_ptr_outputs {
        let mut tri_vals =
            collect_body_ptr_values_for(p, &region.w, body_range, &outputs, Meaning::Hit);
        let mut inst_vals =
            collect_body_ptr_values_for(p, &region.w, body_range, &outputs, Meaning::Instance);
        let mut base_vals = HashSet::new();
        let outside_insts: Vec<&Inst> = cfg
            .rpo
            .iter()
            .filter(|&&b| !region.w[b] && all_walks.is_none_or(|aw| !aw[b]))
            .flat_map(|&b| p.blocks[b].insts.iter())
            .collect();
        // Post-X committed loads allow unrelated non-BVH `global_load_dword` instructions in
        // `outside_insts` (`fail_on_unknown = false`); `sites::memory_check` strictly verifies
        // fail-closed that every real structure-memory load is classified.
        loads = classify_field_loads_in(
            p,
            defs,
            &outside_insts,
            &mut tri_vals,
            &mut inst_vals,
            &mut base_vals,
            None,
            false,
            true,
        )?;
    }

    Some((outputs, loads, hit_reg))
}

struct CandidateLift {
    site: Site,
    ssa: DynamicSsa,
    walk: Vec<bool>,
    body_range: Option<BodyRange>,
    multiblock_body: bool,
    loads_vec: Vec<(usize, Field)>,
}

/// Symbolic `HitOrigin` tracking which BVH traversal site(s) feed a committed pointer value
/// across phis, selects, and lane reads (`W18D-5`, clean-room after `L1-pengvin` `stenvro`
/// `4c3fc095`/`7f1493f1`, `GPL-3.0-or-later`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
enum HitOrigin {
    #[default]
    None,
    Single(usize),
    Multi(BTreeSet<usize>),
}

impl HitOrigin {
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::None, x) | (x, Self::None) => x.clone(),
            (Self::Single(a), Self::Single(b)) if a == b => Self::Single(*a),
            (Self::Single(a), Self::Single(b)) => {
                let mut s = BTreeSet::new();
                s.insert(*a);
                s.insert(*b);
                Self::Multi(s)
            }
            (Self::Single(a), Self::Multi(s)) | (Self::Multi(s), Self::Single(a)) => {
                let mut out = s.clone();
                out.insert(*a);
                Self::Multi(out)
            }
            (Self::Multi(a), Self::Multi(b)) => {
                let mut out = a.clone();
                out.extend(b.iter().copied());
                Self::Multi(out)
            }
        }
    }

    fn insert(&mut self, site: usize) -> bool {
        let next = self.join(&Self::Single(site));
        if &next != self {
            *self = next;
            true
        } else {
            false
        }
    }

    fn to_vec(&self) -> Vec<usize> {
        match self {
            Self::None => Vec::new(),
            Self::Single(q) => vec![*q],
            Self::Multi(s) => s.iter().copied().collect(),
        }
    }
}

/// Propagates symbolic `HitOrigin` + `CommittedHitSentinel` provenance across all blocks
/// outside the walks (through phis, `v_cndmask_b32`, `v_readlane_b32`, copies, tag-clears,
/// and ALU data ops) so post-join `global_load_dword` accesses shared by **2-site pairs**
/// or **3-site triples** (22/64 root RT shaders: 11 pairs + 11 triples) link cleanly via `group`.
fn resolve_grouped_sites(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    found: &mut [CandidateLift],
) -> usize {
    if found.len() < 2 {
        return 0;
    }
    let mut in_any_walk = vec![false; p.blocks.len()];
    for c in found.iter() {
        for (b, &w) in c.walk.iter().enumerate() {
            in_any_walk[b] |= w;
        }
    }

    // Track `HitOrigin` and `CommittedHitSentinel` separately for triangle (`Hit`) and
    // instance (`Instance`) pointers so shared post-join loads distinguish `Geometry`/`Primitive`
    // from `InstanceId`/`Contribution`.
    let mut tri_origins: HashMap<Value, HitOrigin> = HashMap::new();
    let mut inst_origins: HashMap<Value, HitOrigin> = HashMap::new();
    let mut base_origins: HashMap<Value, HitOrigin> = HashMap::new();
    let mut sentinels: HashMap<Value, Option<Value>> = HashMap::new();
    for (k, c) in found.iter().enumerate() {
        if c.site.body.is_none() {
            continue;
        }
        let tri_regs: Vec<u8> = c
            .site
            .outputs
            .iter()
            .filter(|o| o.1 == Meaning::Hit)
            .map(|&(r, _)| r)
            .collect();
        let inst_regs: Vec<u8> = c
            .site
            .outputs
            .iter()
            .filter(|o| o.1 == Meaning::Instance)
            .map(|&(r, _)| r)
            .collect();
        for (_b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| c.walk[*b]) {
            for ph in &blk.phis {
                if let Reg::V(v) = ph.reg {
                    if tri_regs.contains(&v) {
                        tri_origins.entry(ph.value).or_default().insert(k);
                        sentinels.entry(ph.value).or_insert(Some(ph.value));
                    }
                    if inst_regs.contains(&v) {
                        inst_origins.entry(ph.value).or_default().insert(k);
                        sentinels.entry(ph.value).or_insert(Some(ph.value));
                    }
                }
            }
            for ins in &blk.insts {
                for &r in &tri_regs {
                    if let Some(val) = ins.write(Reg::V(r)) {
                        tri_origins.entry(val).or_default().insert(k);
                        sentinels.entry(val).or_insert(None);
                    }
                }
                for &r in &inst_regs {
                    if let Some(val) = ins.write(Reg::V(r)) {
                        inst_origins.entry(val).or_default().insert(k);
                        sentinels.entry(val).or_insert(None);
                    }
                }
            }
        }
    }

    if tri_origins.is_empty() && inst_origins.is_empty() {
        return 0;
    }

    let propagate = |origins: &mut HashMap<Value, HitOrigin>,
                     sentinels: &mut HashMap<Value, Option<Value>>| {
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &cfg.rpo {
                if in_any_walk[b] {
                    continue;
                }
                for ph in &p.blocks[b].phis {
                    let mut merged = origins.get(&ph.value).cloned().unwrap_or_default();
                    let mut merged_sent: Option<Value> = sentinels.get(&ph.value).copied().flatten();
                    for &arg in &ph.args {
                        if let Some(src) = origins.get(&arg) {
                            merged = merged.join(src);
                        }
                        if let Some(Some(sv)) = sentinels.get(&arg) {
                            merged_sent = match merged_sent {
                                None => Some(*sv),
                                Some(prev) if prev == *sv => Some(prev),
                                Some(_) => Some(ph.value),
                            };
                        }
                    }
                    if matches!(merged, HitOrigin::Multi(_)) {
                        // A multi-origin phi owns its own `CommittedHitSentinel`.
                        merged_sent = Some(ph.value);
                    }
                    if origins.get(&ph.value) != Some(&merged) && merged != HitOrigin::None {
                        origins.insert(ph.value, merged);
                        sentinels.insert(ph.value, merged_sent);
                        changed = true;
                    }
                }
                for (ii, ins) in p.blocks[b].insts.iter().enumerate() {
                    // Never propagate `tri_origins` / `inst_origins` across memory loads: a
                    // `Field::Base` load belongs in `base_origins`, not `inst_origins`.
                    if ins.name().starts_with("global_load_") || ins.name().starts_with("buffer_load_") {
                        continue;
                    }
                    let mut srcs = sites::data_sources(ins).unwrap_or_default();
                    // In guarded `s_and_saveexec` / `s_andn2_b32` if/else blocks (`3592426e`,
                    // `b58eb3ca`, `36f04a4e`, `a74a0746`), a constant `v_mov_b32` or float VALU
                    // before the `EXEC` flip preserves inactive-lane pointer provenance via the
                    // implicit old-value read on `dst`.
                    let keeps_inactive_ptr = inst_before_exec_flip(&p.blocks[b], ii)
                        && ((ins.name() == "v_mov_b32"
                            && matches!(&ins.fields, Fields::Valu(fv) if fv.src.first().and_then(sites::constant).is_some()))
                            || ins.name().ends_with("_f32")
                            || ins.name().ends_with("_f16")
                            || ins.name().ends_with("_f64"));
                    if keeps_inactive_ptr
                        && let Some(&(dst_r @ Reg::V(_), _)) = ins.writes.first()
                        && !srcs.contains(&dst_r)
                    {
                        srcs.push(dst_r);
                    }
                    if srcs.is_empty() {
                        continue;
                    }
                    let mut merged = HitOrigin::None;
                    let mut merged_sent: Option<Value> = None;
                    for r in srcs {
                        if let Some(v) = ins.read(r)
                            && let Some(src) = origins.get(&v)
                        {
                            merged = merged.join(src);
                            if let Some(Some(sv)) = sentinels.get(&v) {
                                merged_sent = match merged_sent {
                                    None => Some(*sv),
                                    Some(prev) if prev == *sv => Some(prev),
                                    Some(_) => Some(v),
                                };
                            }
                        }
                    }
                    if merged != HitOrigin::None {
                        for &(_, w) in &ins.writes {
                            let entry = origins.entry(w).or_default();
                            let next = entry.join(&merged);
                            if &next != entry {
                                *entry = next;
                                sentinels.insert(w, merged_sent);
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    };
    propagate(&mut tri_origins, &mut sentinels);
    propagate(&mut inst_origins, &mut sentinels);

    // Inspect post-join `global_load_dword` accesses to discover unambiguous 2-site pairs
    // and 3-site triples (near + continuation + far).
    let mut group_loads: HashMap<Vec<usize>, Vec<(usize, Field)>> = HashMap::new();
    let mut invalid_sites: HashSet<usize> = HashSet::new();
    let mut base_vals_all: HashSet<Value> = HashSet::new();
    let outside_insts: Vec<&Inst> = cfg
        .rpo
        .iter()
        .filter(|&&b| !in_any_walk[b])
        .flat_map(|&b| p.blocks[b].insts.iter())
        .collect();

    let mut did_base = true;
    while did_base {
        did_base = false;
        for &ins in &outside_insts {
            if ins.name() != "global_load_dword" {
                continue;
            }
            let addr_reads = ir::operand_reads(p, ins);
            let mut tri_origin = HitOrigin::None;
            let mut inst_origin = HitOrigin::None;
            let mut base_origin = HitOrigin::None;
            for &(r, v) in &ins.reads {
                if !addr_reads.contains(&r) {
                    continue;
                }
                if let Some(s) = tri_origins.get(&v) {
                    tri_origin = tri_origin.join(s);
                }
                if let Some(s) = inst_origins.get(&v) {
                    inst_origin = inst_origin.join(s);
                }
                if let Some(s) = base_origins.get(&v) {
                    base_origin = base_origin.join(s);
                }
            }
            let members = tri_origin.join(&inst_origin).join(&base_origin).to_vec();
            if members.len() < 2 {
                continue;
            }
            if members.len() > 3 {
                invalid_sites.extend(members.iter().copied());
                continue;
            }
            if members.iter().any(|&m| found[m].site.body.is_none()) {
                continue;
            }
            let member_has = |o: &HitOrigin| -> bool {
                let v = o.to_vec();
                v.iter().any(|m| members.contains(m))
            };
            let tri_vals: HashSet<Value> = tri_origins
                .iter()
                .filter(|(_, o)| member_has(o))
                .map(|(&v, _)| v)
                .collect();
            let inst_vals: HashSet<Value> = inst_origins
                .iter()
                .filter(|(_, o)| member_has(o))
                .map(|(&v, _)| v)
                .collect();
            let tri_off = const_offset_from(p, defs, ins, &tri_vals);
            let inst_off = const_offset_from(p, defs, ins, &inst_vals);
            let base_off = const_offset_from(p, defs, ins, &base_vals_all);
            let (off, is_tri_only) = match (tri_off, inst_off, base_off) {
                (Some(to), None, Some(_)) if matches!(to, 48 | 52 | 56 | 60) => (to, true),
                (Some(_), Some(io), _) => (io, false),
                (Some(to), None, _) => (to, true),
                (None, Some(io), _) => (io, false),
                (None, None, Some(bo)) => (bo, false),
                (None, None, None) => continue,
            };
            let field = match (off, is_tri_only) {
                (48, true) => Field::Geometry,
                (48, false) => Field::InstanceId,
                (52 | 56, true) => Field::Primitive,
                (52, false) => Field::Contribution,
                (56 | 60, false) => {
                    for &(_, w) in &ins.writes {
                        did_base |= base_vals_all.insert(w);
                        let ent = base_origins.entry(w).or_default();
                        for &m in &members {
                            ent.insert(m);
                        }
                    }
                    Field::Base
                }
                (112, _) => Field::InstanceIndex,
                _ => continue,
            };
            let list = group_loads.entry(members).or_default();
            if !list.iter().any(|&(o, _)| o == ins.machine.offset) {
                list.push((ins.machine.offset, field));
            }
        }
    }

    // Also link sites that already share identical post-X committed load offsets in
    // `found[k].loads_vec` (e.g. BVH32 sun-shadow triples `1250dc06` / `fb515ca9` / `ffd9788b`
    // where `s0`'s committed `Hit`/`Instance` VGPR flows through `s1` and `s2`'s `E` phis into
    // post-join loads after `s2.x`).
    let mut shared_from_loads: HashMap<usize, Vec<usize>> = HashMap::new();
    for (k, c) in found.iter().enumerate() {
        if c.site.body.is_none() {
            continue;
        }
        for &(o, _) in &c.loads_vec {
            let owners = shared_from_loads.entry(o).or_default();
            if !owners.contains(&k) {
                owners.push(k);
            }
        }
    }
    for (o, owners) in &shared_from_loads {
        if (2..=3).contains(&owners.len()) {
            let field = found[owners[0]]
                .loads_vec
                .iter()
                .find(|&&(lo, _)| lo == *o)
                .map(|&(_, f)| f);
            if let Some(f) = field {
                let list = group_loads.entry(owners.clone()).or_default();
                if !list.iter().any(|&(lo, _)| lo == *o) {
                    list.push((*o, f));
                }
            }
        }
    }

    // Apply unambiguous group links (2-site pairs and 3-site triples): keep any load unique to a
    // single member (e.g. `1250dc06:s0`'s post-near loads before `s1`) on that member, and place
    // shared post-join loads on `members.last()` when `members[0]` already owns unique earlier
    // loads (triples), otherwise on `members[0]` (pairs).
    let mut assigned: HashSet<usize> = HashSet::new();
    let mut groups: Vec<Vec<usize>> = group_loads.keys().cloned().collect();
    // Prefer larger cohesive triples over partial sub-pairs when overlapping.
    groups.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    let mut grouped_sites = 0usize;
    for members in groups {
        if members.iter().any(|m| invalid_sites.contains(m) || assigned.contains(m)) {
            continue;
        }
        // Reject if any member participates in a conflicting group of the same or larger size.
        let conflict = group_loads
            .keys()
            .any(|other| other != &members && other.len() >= members.len() && other.iter().any(|m| members.contains(m)));
        if conflict {
            continue;
        }
        let mut shared_offs: HashSet<usize> = HashSet::new();
        let mut shared_entries: Vec<(usize, Field)> = Vec::new();
        for (other_members, shared) in &group_loads {
            if other_members.iter().all(|m| members.contains(m)) {
                for &entry in shared {
                    if shared_offs.insert(entry.0) {
                        shared_entries.push(entry);
                    }
                }
            }
        }
        // Any offset listed on >1 member of `members` is also a shared post-join load.
        let mut per_off_cnt: HashMap<usize, (usize, Field)> = HashMap::new();
        for &m in &members {
            for &(o, f) in &found[m].loads_vec {
                per_off_cnt
                    .entry(o)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, f));
            }
        }
        for (o, (cnt, f)) in per_off_cnt {
            if cnt > 1 && shared_offs.insert(o) {
                shared_entries.push((o, f));
            }
        }
        shared_entries.sort_unstable_by_key(|&(o, _)| o);
        let first_has_unique = found[members[0]]
            .loads_vec
            .iter()
            .any(|&(o, _)| !shared_offs.contains(&o));
        let shared_owner = if first_has_unique {
            *members.last().unwrap()
        } else {
            members[0]
        };
        for &m in &members {
            let peers: Vec<usize> = members.iter().copied().filter(|&x| x != m).collect();
            found[m].site.group = intern_usizes(peers);
            assigned.insert(m);
            let mut own: Vec<(usize, Field)> = found[m]
                .loads_vec
                .iter()
                .copied()
                .filter(|&(o, _)| !shared_offs.contains(&o))
                .collect();
            if m == shared_owner {
                for &entry in &shared_entries {
                    if !own.iter().any(|&(o, _)| o == entry.0) {
                        own.push(entry);
                    }
                }
            }
            own.sort_unstable_by_key(|&(o, _)| o);
            found[m].loads_vec = own.clone();
            found[m].site.loads = intern_fields(own);
        }
        grouped_sites += members.len();
    }
    grouped_sites
}

struct PreLift {
    region: Region,
    ray: [u16; 7],
    view_off: usize,
    roots: Vec<usize>,
    tv: TriValues,
    body: Option<DiscoveredBody>,
    lane_flags: Option<u8>,
    tmin: Tmin,
    mask_ssa: SsaU32,
    mask_shifted_24: bool,
    extra_entry_outputs: Vec<(u8, Meaning)>,
}

impl PreLift {
    fn placeholder_site_with_outputs(&self, p: &Program, outs: &[(u8, Meaning)]) -> Site {
        let mask_u32 = match (self.mask_ssa, self.mask_shifted_24) {
            (SsaU32::Const(m), _) => m,
            (SsaU32::Reg(Reg::S(sreg)), false) if sreg < VCC => MASK_SGPR | u32::from(sreg),
            _ => 0,
        };
        let body_site = self.body.as_ref().map(|b| Body {
            c: b.c_off,
            j: b.j_off,
            decision: b.decision,
            commit: b.commit,
            candidates: intern_meanings(b.candidates.clone()),
            loads: intern_fields(b.loads.clone()),
            scalars: intern_meanings(b.scalars.clone()),
        });
        Site {
            entry: p.blocks[self.region.e].offset,
            exit: p.blocks[self.region.x].offset,
            test: p.blocks[self.region.test.0].insts[self.region.test.1]
                .machine
                .offset,
            bottom: self
                .region
                .bottom
                .map(|(bb, bi)| p.blocks[bb].insts[bi].machine.offset),
            ray: self.ray,
            view: self.view_off,
            roots: intern_usizes(self.roots.clone()),
            flags: if self.body.is_none() { FORCE_OPAQUE } else { 0 },
            lane_flags: self.lane_flags,
            mask: mask_u32,
            tmin: self.tmin,
            outputs: intern_meanings(outs.to_vec()),
            loads: &[],
            body: body_site,
            group: &[],
        }
    }
}

/// Checks whether VGPR `v` read inside `bd.range` actually holds a pre-entry / `E`-phi value
/// at `C` (never written on any forward/acyclic walk path from `E` to `C`, only updated at
/// commit after `J` / opaque commit merge), identifying `Site::entry_in_body` outputs
/// (`0e64f14f:v43`, `96ccb14e:v42`, `dbdbf362:v14`, `002e93a6:v39`, `07c93bfb:v37`).
fn is_unwritten_before_body_entry(
    p: &Program,
    cfg: &Cfg,
    region: &Region,
    range: &BodyRange,
    v: u8,
) -> bool {
    let reg = Reg::V(v);
    if p.blocks[range.c.0].insts[..range.c.1]
        .iter()
        .any(|ins| ins.write(reg).is_some())
    {
        return false;
    }
    let mut rpo_pos = vec![usize::MAX; p.blocks.len()];
    for (idx, &b) in cfg.rpo.iter().enumerate() {
        rpo_pos[b] = idx;
    }
    // Walk ONLY forward (non-backedge) predecessors inside `W \ range` backward from `c.0` up
    // to `region.e` so inner BLAS-loop backedges from commit merge blocks (`0e64f14f:BB#351 ->
    // BB#358 -> BB#130 -> BB#131`) do not falsely mark committed outputs as written before `C`.
    let mut vis = vec![false; p.blocks.len()];
    let mut stack: Vec<usize> = p.blocks[range.c.0]
        .preds
        .iter()
        .copied()
        .filter(|&q| region.w[q] && !range.blocks[q] && rpo_pos[q] < rpo_pos[range.c.0])
        .collect();
    while let Some(b) = stack.pop() {
        if std::mem::replace(&mut vis[b], true) {
            continue;
        }
        if p.blocks[b].insts.iter().any(|ins| ins.write(reg).is_some()) {
            return false;
        }
        if b != region.e {
            for &q in &p.blocks[b].preds {
                if region.w[q] && !range.blocks[q] && rpo_pos[q] < rpo_pos[b] {
                    stack.push(q);
                }
            }
        }
    }
    // Must be written somewhere in `W \ body` (e.g. commit block after `J`).
    p.blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| region.w[*b])
        .any(|(b, blk)| {
            blk.insts
                .iter()
                .enumerate()
                .any(|(i, ins)| !range.contains(b, i) && ins.write(reg).is_some())
        })
}

/// Completes `pl.body`'s `candidates` / `scalars` (and `pl.extra_entry_outputs` for
/// `Site::entry_in_body` accept-first-hit outputs) directly from exact BDD `at_c[k]` liveness.
fn complete_body_from_bdd_live(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    pl: &mut PreLift,
    live_into: &[Reg],
) -> bool {
    let Some(bd) = pl.body.as_mut() else {
        return false;
    };
    let mut changed = false;
    let body_insts: Vec<&Inst> = cfg
        .rpo
        .iter()
        .filter(|&&b| bd.range.blocks[b])
        .flat_map(|&b| {
            let from = if b == bd.range.c.0 { bd.range.c.1 } else { 0 };
            let to = if b == bd.range.j.0 {
                bd.range.j.1
            } else {
                p.blocks[b].insts.len()
            };
            p.blocks[b].insts[from..to].iter()
        })
        .collect();

    // 1. Demote any misclassified `Site::entry_in_body` output from `bd.candidates` into
    //    `pl.extra_entry_outputs` (e.g. `0e64f14f:v43`, `96ccb14e:v42`, `dbdbf362:v14`).
    let mut promote: Vec<(u8, Meaning)> = Vec::new();
    bd.candidates.retain(|&(v, m)| {
        if v != bd.commit_dst
            && matches!(
                m,
                Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ | Meaning::Instance | Meaning::CommittedTOrEntry
            )
            && is_unwritten_before_body_entry(p, cfg, &pl.region, &bd.range, v)
        {
            promote.push((v, m));
            false
        } else {
            true
        }
    });
    if !promote.is_empty() {
        changed = true;
        for (v, m) in promote {
            if !pl.extra_entry_outputs.iter().any(|&(ev, _)| ev == v) {
                pl.extra_entry_outputs.push((v, m));
            }
        }
    }

    // 2. Classify any exact BDD `live_into` register missing from `bd.candidates` / `bd.scalars`.
    for &r in live_into {
        match r {
            Reg::V(v) => {
                if bd.candidates.iter().any(|&(cv, _)| cv == v)
                    || pl.extra_entry_outputs.iter().any(|&(ev, _)| ev == v)
                {
                    continue;
                }
                let meaning = if v == bd.commit_dst {
                    // Accept-first-hit committed hit register read at entry value.
                    if is_unwritten_before_body_entry(p, cfg, &pl.region, &bd.range, v) {
                        pl.extra_entry_outputs.push((v, Meaning::Hit));
                        changed = true;
                        continue;
                    }
                    None
                } else if is_reg_in_value_set(p, &pl.region.w, &bd.range, v, &pl.tv.t) {
                    Some(Meaning::T)
                } else if is_reg_in_value_set(p, &pl.region.w, &bd.range, v, &pl.tv.hit_kind) {
                    if is_unwritten_before_body_entry(p, cfg, &pl.region, &bd.range, v) {
                        pl.extra_entry_outputs.push((v, Meaning::HitKind));
                        changed = true;
                        continue;
                    }
                    Some(Meaning::HitKind)
                } else if is_reg_in_value_set(p, &pl.region.w, &bd.range, v, &pl.tv.bary_i) {
                    if is_unwritten_before_body_entry(p, cfg, &pl.region, &bd.range, v) {
                        pl.extra_entry_outputs.push((v, Meaning::BaryI));
                        changed = true;
                        continue;
                    }
                    Some(Meaning::BaryI)
                } else if is_reg_in_value_set(p, &pl.region.w, &bd.range, v, &pl.tv.bary_j) {
                    if is_unwritten_before_body_entry(p, cfg, &pl.region, &bd.range, v) {
                        pl.extra_entry_outputs.push((v, Meaning::BaryJ));
                        changed = true;
                        continue;
                    }
                    Some(Meaning::BaryJ)
                } else if is_reg_in_value_set(p, &pl.region.w, &bd.range, v, &pl.tv.rcp_denom)
                    && used_only_as_facing_in_body(p, &body_insts, v, &pl.tv.rcp_denom)
                {
                    Some(Meaning::Facing)
                } else if is_instance_ptr_in_body_range(p, cfg, defs, &pl.region.w, &bd.range, v) {
                    Some(Meaning::Instance)
                } else if is_candidate_winding_in_body(
                    p,
                    defs,
                    &pl.region.w,
                    &bd.range,
                    &body_insts,
                    v,
                    &pl.tv.hit_kind,
                ) {
                    Some(Meaning::Zero)
                } else {
                    None
                };
                if let Some(m) = meaning {
                    bd.candidates.push((v, m));
                    changed = true;
                }
            }
            Reg::S(sreg) if sreg < VCC => {
                if bd.scalars.iter().any(|&(sr, _)| sr == sreg) {
                    continue;
                }
                let meaning = if is_scalar_winding_in_body(p, defs, &body_insts, sreg, &pl.tv.hit_kind) {
                    Some(Meaning::Zero)
                } else if is_scalar_instance_in_body(defs, &bd.range, &body_insts, sreg) {
                    Some(Meaning::Instance)
                } else if is_scalar_offset_in_body(p, cfg, &bd.range, &body_insts, sreg) {
                    Some(Meaning::Offset)
                } else {
                    None
                };
                if let Some(m) = meaning {
                    bd.scalars.push((sreg, m));
                    changed = true;
                }
            }
            _ => {}
        }
    }
    // Refresh `bd.loads` whenever candidate/scalar provenance grew (e.g. a newly added
    // `Meaning::Offset` / `Meaning::Instance` scalar unlocks BVH32 candidate body loads).
    if changed {
        let mut tri_vals = collect_body_ptr_values_for(
            p,
            &pl.region.w,
            Some(&bd.range),
            &bd.candidates,
            Meaning::Hit,
        );
        let mut inst_vals = collect_body_ptr_values_for(
            p,
            &pl.region.w,
            Some(&bd.range),
            &bd.candidates,
            Meaning::Instance,
        );
        let mut offset_vals = HashSet::new();
        let is_defined_inside_body = |v: Value| -> bool {
            defs.inst
                .get(&v)
                .is_some_and(|&(db, di)| bd.range.contains(db, di))
                || defs
                    .phi
                    .get(&v)
                    .is_some_and(|&(pb, _)| bd.range.blocks[pb] && pb != bd.range.c.0)
        };
        for &(sreg, m) in &bd.scalars {
            for &ins in &body_insts {
                if let Some(v) = ins.read(Reg::S(sreg))
                    && !is_defined_inside_body(v)
                {
                    match m {
                        Meaning::Instance => {
                            inst_vals.insert(v);
                        }
                        Meaning::Offset => {
                            offset_vals.insert(v);
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut base_vals = HashSet::new();
        if let Some(refreshed) = classify_field_loads_in(
            p,
            defs,
            &body_insts,
            &mut tri_vals,
            &mut inst_vals,
            &mut base_vals,
            Some(&offset_vals),
            true,
            false,
        ) {
            bd.loads = refreshed;
        }
    }
    changed
}

/// Computes an optimistic seed output list for Phase-2 BDD convergence before finalization,
/// so sibling walks (`head(k)`) immediately kill their own outputs rather than leaking them
/// backward into preceding walks of a pair/triple.
fn seed_outputs_for_pre(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    pl: &PreLift,
    all_walks: &[bool],
) -> Vec<(u8, Meaning)> {
    let mut outs: Vec<(u8, Meaning)> = Vec::new();
    let mut push_unique = |r: u8, m: Meaning| {
        if !outs.iter().any(|&(er, _)| er == r) {
            outs.push((r, m));
        }
    };
    if let Some(bd) = &pl.body {
        push_unique(bd.commit_dst, Meaning::Hit);
    }
    if pl.ray[0] & RAY_SGPR == 0 {
        push_unique(pl.ray[0] as u8, Meaning::CommittedTOrEntry);
    }
    let body_range = pl.body.as_ref().map(|b| &b.range);
    let dummy_range = BodyRange {
        c: (usize::MAX, 0),
        j: (usize::MAX, 0),
        blocks: vec![false; p.blocks.len()],
    };
    let check_range = body_range.unwrap_or(&dummy_range);
    // Scan VGPRs defined in `W \ body` for deterministic committed outputs.
    let mut walk_vgprs: Vec<u8> = Vec::new();
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| pl.region.w[*b]) {
        for (i, ins) in blk.insts.iter().enumerate() {
            if body_range.is_none_or(|r| !r.contains(b, i)) {
                for &(r, _) in &ins.writes {
                    if let Reg::V(v) = r
                        && !walk_vgprs.contains(&v)
                    {
                        walk_vgprs.push(v);
                    }
                }
            }
        }
    }
    walk_vgprs.sort_unstable();
    for v in walk_vgprs {
        if pl.body.as_ref().is_some_and(|bd| bd.candidates.iter().any(|&(c, _)| c == v) && v != bd.commit_dst) {
            continue;
        }
        if is_iter_counter(p, defs, &pl.region, v) {
            push_unique(v, Meaning::Zero);
        } else if is_reg_in_value_set(p, &pl.region.w, check_range, v, &pl.tv.hit_kind) {
            push_unique(v, Meaning::HitKind);
        } else if is_reg_in_value_set(p, &pl.region.w, check_range, v, &pl.tv.bary_i) {
            push_unique(v, Meaning::BaryI);
        } else if is_reg_in_value_set(p, &pl.region.w, check_range, v, &pl.tv.bary_j) {
            push_unique(v, Meaning::BaryJ);
        } else if instance_ptr_loads_after_exit(p, cfg, defs, &pl.region, v, Some(all_walks)).0 {
            push_unique(v, Meaning::Instance);
        }
    }
    outs
}

fn refine_seed_outputs(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    pl: &PreLift,
    live: &HashSet<Reg>,
    all_walks: &[bool],
) -> Vec<(u8, Meaning)> {
    let mut outs: Vec<(u8, Meaning)> = Vec::new();
    let mut push_unique = |r: u8, m: Meaning| {
        if !outs.iter().any(|&(er, _)| er == r) {
            outs.push((r, m));
        }
    };
    if let Some(bd) = &pl.body {
        push_unique(bd.commit_dst, Meaning::Hit);
    }
    let body_range = pl.body.as_ref().map(|b| &b.range);
    let dummy_range = BodyRange {
        c: (usize::MAX, 0),
        j: (usize::MAX, 0),
        blocks: vec![false; p.blocks.len()],
    };
    let check_range = body_range.unwrap_or(&dummy_range);
    let mut live_v: Vec<u8> = live
        .iter()
        .filter_map(|&r| match r {
            Reg::V(v) => Some(v),
            _ => None,
        })
        .collect();
    live_v.sort_unstable();
    for v in live_v {
        if pl.ray[0] & RAY_SGPR == 0 && v == pl.ray[0] as u8 {
            push_unique(v, Meaning::CommittedTOrEntry);
        } else if is_iter_counter(p, defs, &pl.region, v) {
            push_unique(v, Meaning::Zero);
        } else if is_reg_in_value_set(p, &pl.region.w, check_range, v, &pl.tv.hit_kind) {
            push_unique(v, Meaning::HitKind);
        } else if is_reg_in_value_set(p, &pl.region.w, check_range, v, &pl.tv.bary_i) {
            push_unique(v, Meaning::BaryI);
        } else if is_reg_in_value_set(p, &pl.region.w, check_range, v, &pl.tv.bary_j) {
            push_unique(v, Meaning::BaryJ);
        } else if instance_ptr_loads_after_exit(p, cfg, defs, &pl.region, v, Some(all_walks)).0 {
            push_unique(v, Meaning::Instance);
        } else if pl.body.is_none() && used_only_as_status_test(p, &pl.region, v) {
            push_unique(v, Meaning::Hit);
        }
    }
    for &(r, m) in &pl.extra_entry_outputs {
        push_unique(r, m);
    }
    outs
}

fn pre_lift_region(
    p: &Program,
    res: &Resources,
    cfg: &Cfg,
    defs: &DefMap,
    region: Region,
) -> Option<PreLift> {
    let Some(ray) = extract_ray_with_sgpr(p, &region, defs) else {
        STAT_REJECT_RAY.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let test_inst = &p.blocks[region.test.0].insts[region.test.1];
    let Some(dst) = extract_bvh_dst(test_inst) else {
        STAT_REJECT_RAY.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let Some((view_off, view_words)) = discover_view(p, cfg, defs, res, &region) else {
        STAT_REJECT_VIEW.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let Some(roots) = discover_roots(p, cfg, defs, &region, &view_words) else {
        STAT_REJECT_ROOTS.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let tv = analyze_tri_values(p, cfg, defs, &region, dst);
    let body = discover_body(p, cfg, defs, &region, ray, &tv);
    let lane_flags = discover_lane_flags(p, cfg, defs, &region, body.as_ref().map(|b| &b.range));
    let Some(tmin) = discover_tmin(
        p,
        cfg,
        defs,
        &region,
        ray,
        &tv,
        body.as_ref().map(|b| &b.range),
    ) else {
        STAT_REJECT_TMIN.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let Some((mask_ssa, mask_shifted_24)) =
        discover_mask_ssa(p, cfg, defs, &region, body.as_ref().map(|b| &b.range))
    else {
        STAT_REJECT_MASK.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    Some(PreLift {
        region,
        ray,
        view_off,
        roots,
        tv,
        body,
        lane_flags,
        tmin,
        mask_ssa,
        mask_shifted_24,
        extra_entry_outputs: Vec::new(),
    })
}

fn finalize_pre_lift(
    p: &Program,
    cfg: &Cfg,
    defs: &DefMap,
    pl: &PreLift,
    live: HashSet<Reg>,
    all_walks: Option<&[bool]>,
) -> Option<CandidateLift> {
    let Some((outputs, loads, hit_reg)) = classify_outputs_and_loads_with_live(
        p,
        cfg,
        defs,
        &pl.region,
        pl.ray,
        &pl.tv,
        pl.body.as_ref(),
        live,
        &pl.extra_entry_outputs,
        all_walks,
    ) else {
        STAT_REJECT_OUTPUTS.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let Some((flags_ssa, flags_static)) = discover_flags_ssa(
        p,
        cfg,
        defs,
        &pl.region,
        pl.ray,
        &pl.tv,
        pl.body.as_ref(),
        hit_reg,
        pl.lane_flags,
    ) else {
        STAT_REJECT_FLAGS.fetch_add(1, Ordering::Relaxed);
        return None;
    };

    let body_range = pl.body.as_ref().map(|b| b.range.clone());
    let multiblock_body = pl.body.as_ref().is_some_and(|b| b.multiblock);
    let body_site = pl.body.as_ref().map(|b| Body {
        c: b.c_off,
        j: b.j_off,
        decision: b.decision,
        commit: b.commit,
        candidates: intern_meanings(b.candidates.clone()),
        loads: intern_fields(b.loads.clone()),
        scalars: intern_meanings(b.scalars.clone()),
    });
    let flags_u32 = match flags_ssa {
        SsaU32::Const(f) => f,
        SsaU32::Reg(_) => flags_static,
    };
    let (mask_u32, norm_mask_ssa, norm_mask_shift) = match (pl.mask_ssa, pl.mask_shifted_24) {
        (SsaU32::Const(m), _) => (m, SsaU32::Const(m), false),
        (SsaU32::Reg(Reg::S(sreg)), false) if sreg < VCC => {
            let encoded = MASK_SGPR | u32::from(sreg);
            (encoded, SsaU32::Const(encoded), false)
        }
        (other, s24) => (0, other, s24),
    };
    let ssa = DynamicSsa {
        flags: flags_ssa,
        flags_static,
        mask: norm_mask_ssa,
        mask_shifted_24: norm_mask_shift,
        tmin: pl.tmin,
    };
    let site = Site {
        entry: p.blocks[pl.region.e].offset,
        exit: p.blocks[pl.region.x].offset,
        test: p.blocks[pl.region.test.0].insts[pl.region.test.1]
            .machine
            .offset,
        bottom: pl
            .region
            .bottom
            .map(|(bb, bi)| p.blocks[bb].insts[bi].machine.offset),
        ray: pl.ray,
        view: pl.view_off,
        roots: intern_usizes(pl.roots.clone()),
        flags: flags_u32,
        lane_flags: pl.lane_flags,
        mask: mask_u32,
        tmin: pl.tmin,
        outputs: intern_meanings(outputs),
        loads: intern_fields(loads.clone()),
        body: body_site,
        group: &[],
    };
    Some(CandidateLift {
        site,
        ssa,
        walk: pl.region.w.clone(),
        body_range,
        multiblock_body,
        loads_vec: loads,
    })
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
        // v24 = runtime mask loaded from table/constant buffer outside W (never a folded constant).
        if dynamic_mask {
            w.extend(s_load_dword_off(14, 4, 64));
            w.push(v_mov_b32(24, 14));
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
            w.extend(buffer_store_dword(28, 16));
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
    fn discover_tmin_accepts_v_cmpx_and_excludes_class() {
        let v_cmpx_le_f32 = |src0: u32, vsrc1: u32| 0x7C00_0000 | 0x13 << 17 | vsrc1 << 9 | src0;
        let v_cmp_class_f32 = |src0: u32, vsrc1: u32| 0x7C00_0000 | 0x88 << 17 | vsrc1 << 9 | src0;
        let v_cmpx_class_f32 =
            |src0: u32, vsrc1: u32| 0x7C00_0000 | 0x98 << 17 | vsrc1 << 9 | src0;
        let empty_tv = || TriValues {
            t_num: HashSet::new(),
            denom: HashSet::new(),
            bary_i_num: HashSet::new(),
            bary_j_num: HashSet::new(),
            rcp_denom: HashSet::new(),
            t: HashSet::new(),
            bary_i: HashSet::new(),
            bary_j: HashSet::new(),
            hit_kind: HashSet::new(),
        };

        // 1. `v_cmpx_le_f32 exec, 0.5, v23` recovers `Tmin::Const(0.5)` and ignores a trailing
        //    `v_cmpx_class_f32 v23, v29`.
        let w = vec![
            v_mov_b32(23, 128),
            v_mov_b32(29, 129),
            v_cmpx_le_f32(240, 23),
            v_cmpx_class_f32(256 + 23, 29),
            S_ENDPGM,
        ];
        let (_, p) = make_cs_native(w, false);
        let cfg = Cfg::build(&p);
        let defs = DefMap::build(&p);
        let mut tv = empty_tv();
        let t_val = p.blocks[0].insts[0].write(Reg::V(23)).expect("t write");
        tv.t.insert(t_val);
        let region = Region {
            e: 0,
            x: p.blocks.len(),
            w: vec![true; p.blocks.len()],
            test: (0, 0),
            bottom: None,
        };
        let found = discover_tmin(&p, &cfg, &defs, &region, [0, 1, 2, 3, 4, 5, 6], &tv, None);
        assert!(matches!(found, Some(Tmin::Const(f)) if f == 0.5), "got {found:?}");

        // 2. Both `v_cmp_class_f32` and `v_cmpx_class_f32` are ignored even when reading `t`.
        for class_op in [v_cmp_class_f32(256 + 23, 29), v_cmpx_class_f32(256 + 23, 29)] {
            let w_cls = vec![v_mov_b32(23, 128), v_mov_b32(29, 129), class_op, S_ENDPGM];
            let (_, p_cls) = make_cs_native(w_cls, false);
            let cfg_cls = Cfg::build(&p_cls);
            let defs_cls = DefMap::build(&p_cls);
            let mut tv_cls = empty_tv();
            let t_cls = p_cls.blocks[0].insts[0].write(Reg::V(23)).expect("t write");
            tv_cls.t.insert(t_cls);
            let region_cls = Region {
                e: 0,
                x: p_cls.blocks.len(),
                w: vec![true; p_cls.blocks.len()],
                test: (0, 0),
                bottom: None,
            };
            assert!(
                discover_tmin(
                    &p_cls,
                    &cfg_cls,
                    &defs_cls,
                    &region_cls,
                    [0, 1, 2, 3, 4, 5, 6],
                    &tv_cls,
                    None
                )
                .is_none(),
                "class op must not be treated as a tmin compare"
            );
        }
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

    const fn s_mov_b64(sdst: u32, src0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x04 << 8 | src0
    }
    const fn s_and_saveexec_b32(sdst: u32, src0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x3C << 8 | src0
    }
    const fn s_xor_b32(sdst: u32, src0: u32, src1: u32) -> u32 {
        0x8000_0000 | 0x12 << 23 | sdst << 16 | src1 << 8 | src0
    }
    const fn v_lshrrev_b32(vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        0x0000_0000 | 0x16 << 25 | vdst << 17 | vsrc1 << 9 | src0
    }
    const fn v_lshlrev_b32(vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        0x0000_0000 | 0x1A << 25 | vdst << 17 | vsrc1 << 9 | src0
    }
    const fn v_or_b32(vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        0x0000_0000 | 0x1C << 25 | vdst << 17 | vsrc1 << 9 | src0
    }
    const fn v_add_u32_e32(vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        0x0000_0000 | 0x25 << 25 | vdst << 17 | vsrc1 << 9 | src0
    }

    fn make_cs_native(code: Vec<u32>, wave64: bool) -> (NativeProgram, Program) {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 48,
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
            code: code.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        (native, p)
    }

    fn lower_and_validate(hash: u64, native: &NativeProgram, p: &Program) {
        with_lift_mode(LiftMode::Auto, || {
            let plan = sites::plan(hash, native, p)
                .expect("auto bvh lift must return Some")
                .unwrap_or_else(|e| panic!("sites::plan failed: {e}"));
            let q = sites::apply(&plan, p).expect("sites::apply");
            let q_st = structure::structure(&q).expect("q structure");
            let q_res =
                resource::track(&q, &native.layout, native.stage, Some(&q_st)).expect("q track");
            let q_io = io::raise(&q, native).expect("q io");
            let c = crate::dxbc::Container {
                digest: [0; 16],
                version: (0, 0),
                size: 0,
                parts: Vec::new(),
                raw: &[],
            };
            let shader = crate::emit::emit(&c, native, &q, &q_st, &q_io, &q_res)
                .expect("emit lifted RayQuery shader");
            assert!(
                shader.root_srvs.contains(&sites::SLOT_RTAS),
                "lifted shader must declare TLAS root SRV"
            );
            if let Ok(mut v) = crate::emit::validator::Validator::load(
                crate::emit::validator::Validator::default_path().as_deref(),
            ) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy)
                    .expect("lifted BVH4->RayQuery DXIL failed dxil.dll validation");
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

        // 2. Dynamic non-constant instance mask -> lifted as first-class SSA Reg in
        //    `discover_lifted_sites`, omitted from static `discover_sites`, and lowered
        //    end-to-end through `sites::plan` -> `rayquery.rs` -> valid `dx.op.rayQuery_TraceRayInline` DXIL.
        let before = lift_stats();
        let (native_dyn, p_dyn) = build_synthetic_bvh64(false, true, 0.0_f32.to_bits(), false, false);
        let st_dyn = structure::structure(&p_dyn).expect("structure");
        let res_dyn =
            resource::track(&p_dyn, &native_dyn.layout, native_dyn.stage, Some(&st_dyn))
                .unwrap_or_default();
        let lifted_dyn = discover_lifted_sites(&p_dyn, &st_dyn, &res_dyn);
        assert_eq!(lifted_dyn.len(), 1);
        assert_eq!(lifted_dyn[0].ssa.mask, SsaU32::Reg(Reg::V(24)));
        assert!(lifted_dyn[0].ssa.mask_shifted_24);
        assert!(lift_stats().dynamic_ssa_lifted > before.dynamic_ssa_lifted);
        assert!(discover_sites(&p_dyn, &st_dyn, &res_dyn).is_empty());
        lower_and_validate(0xDEAD_BEEF_CAFE_0005u64, &native_dyn, &p_dyn);

        // 2b. Dynamic non-constant cull multiplier (runtime SSA `flags`): lifted as `SsaU32::Reg`
        //     while preserving proven static `FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH`.
        let mut fw: Vec<u32> = Vec::new();
        fw.push(s_mov_b32(5, 0x80));
        fw.extend(s_load_dwordx4(8, 4));
        fw.extend(s_load_dword_off(12, 8, 48));
        fw.extend(s_load_dword_off(14, 4, 64));
        fw.push(v_mov_b32(29, 14));
        fw.push(v_mov_b32(0, 8));
        fw.push(v_mov_b32(1, 9));
        fw.push(v_mov_b32(8, 255));
        fw.push(100.0_f32.to_bits());
        for r in 9..=11u32 {
            fw.push(v_mov_b32(r, 128));
        }
        fw.push(v_mov_b32(12, 128));
        fw.push(v_mov_b32(13, 128));
        fw.push(v_mov_b32(14, 242));
        fw.push(v_mov_b32(15, 242));
        fw.push(v_mov_b32(16, 242));
        fw.push(v_mov_b32(17, 242));
        fw.push(v_mov_b32(7, 128));
        fw.push(s_mov_b32(13, EXEC_LO));
        let fe = fw.len();
        fw.extend(image_bvh64_intersect_ray(
            18,
            8,
            [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ));
        fw.push(v_rcp_f32(22, 256 + 19));
        fw.push(v_mul_f32(23, 22, 256 + 18));
        fw.push(v_mul_f32(25, 19, 256 + 29));
        fw.push(v_cmp_le_f32_vcc(128, 23));
        fw.extend(global_load_dword(26, 0, 48));
        fw.push(v_and_b32(27, 26, 255));
        fw.push(0x4000_0000);
        fw.push(v_cmp_ne_u32_vcc(128, 27));
        let fbr_loop = fw.len();
        fw.push(0);
        fw.push(v_mov_b32(7, 256 + 0));
        let fbr_x = fw.len();
        fw.push(0);
        let fback = fw.len();
        fw[fbr_loop] = s_cbranch_execz(((fback as i32) - (fbr_loop as i32 + 1)) as i16);
        fw.push(s_mov_b32(EXEC_LO, 13));
        let flatch = fw.len();
        fw.push(s_branch(((fe as i32) - (flatch as i32 + 1)) as i16));
        let fx = fw.len();
        fw[fbr_x] = s_branch(((fx as i32) - (fbr_x as i32 + 1)) as i16);
        fw.push(s_mov_b32(EXEC_LO, 13));
        fw.push(v_cmp_ne_u32_vcc(128, 7));
        fw.push(v_mov_b32(28, 129));
        fw.push(v_cndmask_b32(28, 28, 128));
        fw.extend(s_load_dwordx4(16, 4));
        let flast = fw.len() - 1;
        fw[flast] = 125 << 25 | 32;
        fw.extend(buffer_store_dword(28, 16));
        fw.push(S_ENDPGM);
        let before_f = lift_stats();
        let (fnative, fp) = make_cs_native(fw, false);
        let fst = structure::structure(&fp).expect("flags structure");
        let fres =
            resource::track(&fp, &fnative.layout, fnative.stage, Some(&fst)).unwrap_or_default();
        let flifted = discover_lifted_sites(&fp, &fst, &fres);
        assert_eq!(flifted.len(), 1);
        assert_eq!(flifted[0].ssa.flags, SsaU32::Reg(Reg::V(29)));
        assert_eq!(
            flifted[0].ssa.flags_static,
            FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH
        );
        assert!(lift_stats().dynamic_ssa_lifted > before_f.dynamic_ssa_lifted);
        lower_and_validate(0xDEAD_BEEF_CAFE_0006u64, &fnative, &fp);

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

    #[test]
    fn discovers_verifies_and_lowers_wave64_bvh64_to_valid_dxil() {
        let mut w: Vec<u32> = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend(s_load_dwordx4(8, 4));
        w.extend(s_load_dword_off(12, 8, 48));
        w.push(v_mov_b32(0, 8));
        w.push(v_mov_b32(1, 9));
        w.push(v_mov_b32(8, 255));
        w.push(100.0_f32.to_bits());
        for r in 9..=11u32 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(12, 128));
        w.push(v_mov_b32(13, 128));
        w.push(v_mov_b32(14, 242));
        w.push(v_mov_b32(15, 242));
        w.push(v_mov_b32(16, 242));
        w.push(v_mov_b32(17, 242));
        w.push(v_mov_b32(7, 128));
        // Wave64 EXEC save pair s[14:15].
        w.push(s_mov_b64(14, EXEC_LO));

        let e_idx = w.len();
        w.extend(image_bvh64_intersect_ray(
            18,
            8,
            [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ));
        w.push(v_rcp_f32(22, 256 + 19));
        w.push(v_mul_f32(23, 22, 256 + 18));
        w.push(v_mul_f32(25, 19, 255));
        w.push(0.0_f32.to_bits());
        w.push(v_cmp_le_f32_vcc(128, 23));
        w.extend(global_load_dword(26, 0, 48));
        w.push(v_and_b32(27, 26, 255));
        w.push(0x4000_0000);
        w.push(v_cmp_ne_u32_vcc(128, 27));
        let br_loop_idx = w.len();
        w.push(0);
        w.push(v_mov_b32(7, 256 + 0));
        let br_x_idx = w.len();
        w.push(0);
        let back_idx = w.len();
        w[br_loop_idx] = s_cbranch_execz(((back_idx as i32) - (br_loop_idx as i32 + 1)) as i16);
        w.push(s_mov_b64(EXEC_LO, 14));
        let latch_br = w.len();
        w.push(s_branch(((e_idx as i32) - (latch_br as i32 + 1)) as i16));
        let x_idx = w.len();
        w[br_x_idx] = s_branch(((x_idx as i32) - (br_x_idx as i32 + 1)) as i16);

        w.push(s_mov_b64(EXEC_LO, 14));
        w.push(v_cmp_ne_u32_vcc(128, 7));
        w.push(v_mov_b32(28, 129));
        w.push(v_cndmask_b32(28, 28, 128));
        w.extend(s_load_dwordx4(16, 4));
        let last_idx = w.len() - 1;
        w[last_idx] = 125 << 25 | 32;
        w.extend(buffer_store_dword(28, 16));
        w.push(S_ENDPGM);

        let before = lift_stats();
        let (native, p) = make_cs_native(w, true);
        let st = structure::structure(&p).expect("wave64 structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap_or_default();
        let lifted = discover_lifted_sites(&p, &st, &res);
        assert_eq!(lifted.len(), 1, "expected 1 lifted Wave64 site");
        assert!(lifted[0].wave64);
        assert!(lift_stats().wave64_lifted > before.wave64_lifted);
        lower_and_validate(0xDEAD_BEEF_CAFE_0064u64, &native, &p);
    }

    #[test]
    fn discovers_multiblock_diamond_body_with_hitkind_bary_and_post_x_loads() {
        let mut w: Vec<u32> = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend(s_load_dwordx4(8, 4));
        w.extend(s_load_dword_off(12, 8, 48));
        w.push(v_mov_b32(0, 8));
        w.push(v_mov_b32(1, 9));
        w.push(v_mov_b32(8, 255));
        w.push(100.0_f32.to_bits());
        for r in 9..=11u32 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(12, 128));
        w.push(v_mov_b32(13, 128));
        w.push(v_mov_b32(14, 242));
        w.push(v_mov_b32(15, 242));
        w.push(v_mov_b32(16, 242));
        w.push(v_mov_b32(17, 242));
        w.push(v_mov_b32(7, 128));
        w.push(v_mov_b32(31, 128)); // committed HitKind
        w.push(v_mov_b32(32, 128)); // committed BaryI
        w.push(v_mov_b32(33, 128)); // committed BaryJ
        w.push(s_mov_b32(13, EXEC_LO));

        // Header block E:
        let e_idx = w.len();
        w.extend(image_bvh64_intersect_ray(
            18,
            8,
            [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ));
        w.push(v_rcp_f32(22, 256 + 19));
        w.push(v_mul_f32(23, 22, 256 + 18)); // t
        w.push(v_mul_f32(34, 22, 256 + 20)); // bary_i
        w.push(v_mul_f32(35, 22, 256 + 21)); // bary_j
        // HitKind via sign-bit shift + 0xFE
        w.push(v_lshrrev_b32(36, 19, 128 + 31));
        w.push(v_or_b32(36, 36, 255));
        w.push(0xFE);
        w.push(v_mul_f32(25, 19, 255));
        w.push(0.0_f32.to_bits());
        w.push(v_cmp_le_f32_vcc(128, 23));
        w.extend(global_load_dword(26, 0, 48));
        w.push(v_and_b32(27, 26, 255));
        w.push(0x4000_0000);
        w.push(v_cmp_ne_u32_vcc(128, 27));
        // Copy current candidate triangle pointer into `v39` inside W (matching real RDNA2 BVH loops).
        w.push(v_mov_b32(39, 256 + 0));
        let br_to_latch = w.len();
        w.push(0); // patched s_cbranch_vccnz -> latch

        // Candidate body block C: structured if/else diamond reading candidate tri pointer `v39`
        // (+48 Geometry, >> 8 drops unknown bit 0) and candidate `t` (v23 > 0.5).
        w.extend(global_load_dword(41, 39, 48));
        w.push(v_lshrrev_b32(41, 41, 128 + 8));
        w.push(v_cmp_lt_f32_vcc(240, 23));
        w.push(s_and_saveexec_b32(14, VCC_LO));
        let br_else = w.len();
        w.push(0); // s_cbranch_execz -> else
        // then: v30 = v41 | 1 (non-zero commit if tri geometry valid)
        w.push(v_or_b32(30, 41, 129));
        w.push(v_cmp_ne_u32_vcc(128, 30));
        w.push(v_mov_b32(30, 128));
        w.push(v_cndmask_b32(30, 30, 129));
        let else_idx = w.len();
        w[br_else] = s_cbranch_execz(((else_idx as i32) - (br_else as i32 + 1)) as i16);
        w.push(s_xor_b32(EXEC_LO, EXEC_LO, 14));
        let br_j = w.len();
        w.push(0); // s_cbranch_execz -> J
        // else: v30 = 0
        w.push(v_mov_b32(30, 128));
        let j_idx = w.len();
        w[br_j] = s_cbranch_execz(((j_idx as i32) - (br_j as i32 + 1)) as i16);
        // Merge block J: restore EXEC, compare decision v30 == 1, select commit v7 from v39
        w.push(s_mov_b32(EXEC_LO, 14));
        w.push(v_cmp_eq_u32_vcc(129, 30));
        w.push(v_cndmask_b32(7, 39, 256 + 7));
        w.push(v_cndmask_b32(8, 23, 256 + 8));
        w.push(v_cndmask_b32(31, 36, 256 + 31));
        w.push(v_cndmask_b32(32, 34, 256 + 32));
        w.push(v_cndmask_b32(33, 35, 256 + 33));
        let latch_idx = w.len();
        w[br_to_latch] = s_cbranch_vccnz(((latch_idx as i32) - (br_to_latch as i32 + 1)) as i16);
        w.push(v_cmp_ne_u32_vcc(128, 7));
        let br_exit = w.len();
        w.push(0); // s_cbranch_vccnz -> exit (keeps EXEC active entering X)
        let back_br = w.len();
        w.push(s_branch(((e_idx as i32) - (back_br as i32 + 1)) as i16));
        let x_idx = w.len();
        w[br_exit] = s_cbranch_vccnz(((x_idx as i32) - (br_exit as i32 + 1)) as i16);

        // Exit block X: post-X `global_load_dword` of Geometry (+48, >> 8 clears unknown bit 0)
        // and Primitive (+52) after tag-mask `& !7`, plus HitKind / BaryI / BaryJ use.
        w.push(s_mov_b32(EXEC_LO, 13));
        w.push(v_and_b32(37, 7, 255));
        w.push(0xFFFF_FFF8);
        w.extend(global_load_dword(38, 37, 48));
        w.push(v_lshrrev_b32(38, 38, 128 + 8));
        w.extend(global_load_dword(39, 37, 52));
        w.push(v_add_u32_e32(40, 38, 256 + 39));
        w.push(v_add_u32_e32(40, 40, 256 + 31));
        w.push(v_add_u32_e32(40, 40, 256 + 32));
        w.push(v_add_u32_e32(40, 40, 256 + 33));
        w.extend(s_load_dwordx4(16, 4));
        let last_idx = w.len() - 1;
        w[last_idx] = 125 << 25 | 32;
        w.extend(buffer_store_dword(40, 16));
        w.push(S_ENDPGM);

        let before = lift_stats();
        let (native, p) = make_cs_native(w, false);
        let st = structure::structure(&p).expect("diamond structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap_or_default();
        let lifted = discover_lifted_sites(&p, &st, &res);
        assert_eq!(lifted.len(), 1, "expected 1 multi-block diamond site");
        assert!(lifted[0].multiblock_body, "expected multiblock_body=true");
        assert!(lift_stats().multiblock_lifted > before.multiblock_lifted);
        let s = &lifted[0].site;
        assert!(s.outputs.iter().any(|o| o.1 == Meaning::HitKind));
        assert!(s.outputs.iter().any(|o| o.1 == Meaning::BaryI));
        assert!(s.outputs.iter().any(|o| o.1 == Meaning::BaryJ));
        assert!(s.loads.iter().any(|l| l.1 == Field::Geometry));
        assert!(s.loads.iter().any(|l| l.1 == Field::Primitive));
        lower_and_validate(0xDEAD_BEEF_CAFE_00B1u64, &native, &p);
    }

    #[test]
    fn discovers_paired_sites_and_dynamic_ssa_tmin_and_const_fold_mask() {
        // Part A: constant-folded shifted mask (`v_lshlrev_b32(24, 0x40)`) + runtime `Tmin::Reg` (v20).
        let mut w: Vec<u32> = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend(s_load_dwordx4(8, 4));
        w.extend(s_load_dword_off(12, 8, 48));
        w.push(v_mov_b32(0, 8));
        w.push(v_mov_b32(1, 9));
        w.push(v_mov_b32(8, 255));
        w.push(100.0_f32.to_bits());
        for r in 9..=11u32 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(12, 128));
        w.push(v_mov_b32(13, 128));
        w.push(v_mov_b32(14, 242));
        w.push(v_mov_b32(15, 242));
        w.push(v_mov_b32(16, 242));
        w.push(v_mov_b32(17, 242));
        w.push(v_mov_b32(7, 128));
        // v42 = runtime tmin loaded from descriptor table `s4 + 64` (separate from BVH view `s8`).
        w.extend(s_load_dword_off(14, 4, 64));
        w.push(v_mov_b32(42, 14));
        // v24 = 0x40 << 24 (constant-foldable shifted mask).
        w.push(v_mov_b32(29, 128 + 64));
        w.push(v_lshlrev_b32(24, 29, 128 + 24));
        w.push(s_mov_b32(13, EXEC_LO));

        let e_idx = w.len();
        w.extend(image_bvh64_intersect_ray(
            18,
            8,
            [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ));
        w.push(v_rcp_f32(22, 256 + 19));
        w.push(v_mul_f32(23, 22, 256 + 18));
        w.push(v_mul_f32(25, 19, 255));
        w.push(0.0_f32.to_bits());
        w.push(v_cmp_le_f32_vcc(256 + 42, 23));
        w.extend(global_load_dword(26, 0, 48));
        w.push(v_and_b32(27, 26, 256 + 24));
        w.push(v_cmp_ne_u32_vcc(128, 27));
        let br_loop = w.len();
        w.push(0);
        w.push(v_mov_b32(7, 256 + 0));
        let br_x = w.len();
        w.push(0);
        let back = w.len();
        w[br_loop] = s_cbranch_execz(((back as i32) - (br_loop as i32 + 1)) as i16);
        w.push(s_mov_b32(EXEC_LO, 13));
        let latch = w.len();
        w.push(s_branch(((e_idx as i32) - (latch as i32 + 1)) as i16));
        let x_idx = w.len();
        w[br_x] = s_branch(((x_idx as i32) - (br_x as i32 + 1)) as i16);

        w.push(s_mov_b32(EXEC_LO, 13));
        w.push(v_cmp_ne_u32_vcc(128, 7));
        w.push(v_mov_b32(28, 129));
        w.push(v_cndmask_b32(28, 28, 128));
        w.extend(s_load_dwordx4(16, 4));
        let last_idx = w.len() - 1;
        w[last_idx] = 125 << 25 | 32;
        w.extend(buffer_store_dword(28, 16));
        w.push(S_ENDPGM);

        let before = lift_stats();
        let (native, p) = make_cs_native(w, false);
        let st = structure::structure(&p).expect("tmin structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap_or_default();
        let lifted = discover_lifted_sites(&p, &st, &res);
        assert_eq!(lifted.len(), 1);
        assert_eq!(lifted[0].ssa.mask, SsaU32::Const(0x40));
        assert!(matches!(lifted[0].ssa.tmin, Tmin::Reg { reg: 42, .. }));
        assert!(lift_stats().dynamic_ssa_lifted > before.dynamic_ssa_lifted);
        lower_and_validate(0xDEAD_BEEF_CAFE_00C1u64, &native, &p);

        // Part B: Two sequential candidate-body loops whose committed `Hit` pointers (v7) merge
        // into a shared post-join `global_load_dword` (+48 >> 8 = Field::Geometry) -> `pair: Some`.
        let mut pw: Vec<u32> = Vec::new();
        pw.push(s_mov_b32(5, 0x80));
        pw.extend(s_load_dwordx4(8, 4));
        pw.extend(s_load_dword_off(12, 8, 48));
        pw.push(v_mov_b32(0, 8));
        pw.push(v_mov_b32(1, 9));
        pw.push(v_mov_b32(8, 255));
        pw.push(100.0_f32.to_bits());
        for r in 9..=11u32 {
            pw.push(v_mov_b32(r, 128));
        }
        pw.push(v_mov_b32(12, 128));
        pw.push(v_mov_b32(13, 128));
        pw.push(v_mov_b32(14, 242));
        pw.push(v_mov_b32(15, 242));
        pw.push(v_mov_b32(16, 242));
        pw.push(v_mov_b32(17, 242));
        pw.push(v_mov_b32(7, 128));
        pw.push(s_mov_b32(13, EXEC_LO));

        // Emit helper loop with a single-block candidate body updating `v7`.
        let emit_body_loop = |code: &mut Vec<u32>, br_after_idx: Option<usize>| -> usize {
            let e = code.len();
            if let Some(bi) = br_after_idx {
                code[bi] = s_cbranch_vccnz(((e as i32) - (bi as i32 + 1)) as i16);
            }
            code.extend(image_bvh64_intersect_ray(
                18,
                8,
                [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            ));
            code.push(v_rcp_f32(22, 256 + 19));
            code.push(v_mul_f32(23, 22, 256 + 18));
            code.push(v_mul_f32(25, 19, 255));
            code.push(0.0_f32.to_bits());
            code.push(v_cmp_le_f32_vcc(128, 23));
            code.extend(global_load_dword(26, 0, 48));
            code.push(v_and_b32(27, 26, 255));
            code.push(0x4000_0000);
            code.push(v_cmp_ne_u32_vcc(128, 27));
            // Copy current candidate triangle pointer into `v39` inside W.
            code.push(v_mov_b32(39, 256 + 0));
            let br_l = code.len();
            code.push(0);
            // Single-block candidate body reading candidate tri ptr v39 (+48 >> 8) and t (v23 > 0.5).
            code.extend(global_load_dword(41, 39, 48));
            code.push(v_lshrrev_b32(41, 41, 128 + 8));
            code.push(v_cmp_lt_f32_vcc(240, 23));
            code.push(v_mov_b32(30, 128));
            code.push(v_cndmask_b32(30, 30, 129));
            code.push(v_or_b32(30, 30, 256 + 41));
            code.push(v_cmp_ne_u32_vcc(128, 30));
            code.push(v_mov_b32(30, 128));
            code.push(v_cndmask_b32(30, 30, 129));
            code.push(v_cmp_eq_u32_vcc(129, 30));
            code.push(v_cndmask_b32(7, 39, 256 + 7));
            let l_idx = code.len();
            code[br_l] = s_cbranch_vccnz(((l_idx as i32) - (br_l as i32 + 1)) as i16);
            code.push(v_cmp_ne_u32_vcc(128, 7));
            let br_x = code.len();
            code.push(0);
            let back = code.len();
            code.push(s_branch(((e as i32) - (back as i32 + 1)) as i16));
            let x = code.len();
            code[br_x] = s_cbranch_vccnz(((x as i32) - (br_x as i32 + 1)) as i16);
            code.push(s_mov_b32(EXEC_LO, 13));
            x
        };
        let _x0 = emit_body_loop(&mut pw, None);
        // If v7 == 0, run second traversal loop; else skip straight to shared post-join load!
        pw.push(v_cmp_ne_u32_vcc(128, 7));
        let br_join = pw.len();
        pw.push(0); // s_cbranch_vccnz -> join
        let _x1 = emit_body_loop(&mut pw, None);
        let join_idx = pw.len();
        pw[br_join] = s_cbranch_vccnz(((join_idx as i32) - (br_join as i32 + 1)) as i16);
        // Shared post-join load from merged v7 (clearing node type tag bits `& !7` first, matching real RDNA2)!
        pw.push(v_and_b32(37, 7, 255));
        pw.push(0xFFFF_FFF8);
        pw.extend(global_load_dword(38, 37, 48));
        pw.push(v_lshrrev_b32(38, 38, 128 + 8));
        pw.extend(s_load_dwordx4(16, 4));
        let last_idx = pw.len() - 1;
        pw[last_idx] = 125 << 25 | 32;
        pw.extend(buffer_store_dword(38, 16));
        pw.push(S_ENDPGM);

        let before_p = lift_stats();
        let (pnative, pp) = make_cs_native(pw, false);
        let pst = structure::structure(&pp).expect("pair structure");
        let pres =
            resource::track(&pp, &pnative.layout, pnative.stage, Some(&pst)).unwrap_or_default();
        let plifted = discover_lifted_sites(&pp, &pst, &pres);
        assert_eq!(plifted.len(), 2, "expected 2 paired sites");
        assert!(plifted[0].paired && plifted[1].paired);
        assert_eq!(plifted[0].site.group, &[1]);
        assert_eq!(plifted[1].site.group, &[0]);
        assert!(!plifted[0].site.loads.is_empty());
        assert!(plifted[1].site.loads.is_empty());
        assert!(lift_stats().pair_lifted >= before_p.pair_lifted + 2);
        lower_and_validate(0xDEAD_BEEF_CAFE_00D2u64, &pnative, &pp);
    }

    #[test]
    fn bitwise_finite_and_counters_reject_non_finite() {
        assert!(is_finite_bits(0x0000_0000)); // +0.0
        assert!(is_finite_bits(0x8000_0000)); // -0.0
        assert!(is_finite_bits(0x0000_0001)); // subnormal
        assert!(is_finite_bits(0x7F7F_FFFF)); // f32::MAX
        assert!(is_finite_bits(0xFF7F_FFFF)); // -f32::MAX
        assert!(!is_finite_bits(0x7F80_0000)); // +Inf
        assert!(!is_finite_bits(0xFF80_0000)); // -Inf
        assert!(!is_finite_bits(0x7FC0_0000)); // qNaN
        assert!(!is_finite_bits(0x7F80_0001)); // sNaN
        assert!(!is_finite_bits(0xFFFF_FFFF)); // -NaN

        let before_rej = bvh_lift_rejected_count();
        let (native_bad, p_bad) = build_synthetic_bvh64(true, false, 0.0_f32.to_bits(), false, false);
        let st_bad = structure::structure(&p_bad).expect("structure");
        let res_bad =
            resource::track(&p_bad, &native_bad.layout, native_bad.stage, Some(&st_bad))
                .unwrap_or_default();
        assert!(discover_lifted_sites(&p_bad, &st_bad, &res_bad).is_empty());
        assert!(bvh_lift_rejected_count() > before_rej);

        let before_ok = bvh_lifted_count();
        let (native_ok, p_ok) = build_synthetic_bvh64(false, false, 0.0_f32.to_bits(), false, false);
        let st_ok = structure::structure(&p_ok).expect("structure");
        let res_ok =
            resource::track(&p_ok, &native_ok.layout, native_ok.stage, Some(&st_ok))
                .unwrap_or_default();
        assert_eq!(discover_lifted_sites(&p_ok, &st_ok, &res_ok).len(), 1);
        assert!(bvh_lifted_count() > before_ok);
    }

    #[test]
    fn discovers_ray_sgpr_lane_flags_and_clears_accept_first_under_dynamic_flags() {
        let mut w: Vec<u32> = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend(s_load_dwordx4(8, 4));
        w.extend(s_load_dword_off(12, 8, 48));
        // Walk-invariant ray direction SGPR s15 (copied from root constant s0) + per-lane
        // D3D ray-flags VGPR v29 (copied from root constant s1).
        w.push(s_mov_b32(15, 0));
        w.push(v_mov_b32(29, 1));
        w.push(v_mov_b32(0, 8));
        w.push(v_mov_b32(1, 9));
        w.push(v_mov_b32(8, 255));
        w.push(100.0_f32.to_bits());
        for r in 9..=11u32 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(12, 128));
        w.push(v_mov_b32(13, 128));
        w.push(v_mov_b32(14, 242));
        w.push(v_mov_b32(15, 242));
        w.push(v_mov_b32(16, 242));
        w.push(v_mov_b32(17, 242));
        w.push(v_mov_b32(7, 128));
        w.push(s_mov_b32(13, EXEC_LO));

        let e_idx = w.len();
        // Copy walk-invariant s15 into v12 right before the BVH test -> RAY_SGPR | 15.
        w.push(v_mov_b32(12, 15));
        w.extend(image_bvh64_intersect_ray(
            18,
            8,
            [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ));
        w.push(v_rcp_f32(22, 256 + 19));
        w.push(v_mul_f32(23, 22, 256 + 18));
        w.push(v_mul_f32(25, 19, 255));
        w.push(0.0_f32.to_bits());
        w.push(v_cmp_le_f32_vcc(128, 23));
        // Read per-lane ray-flags bit 0x80 (CULL_NON_OPAQUE) from v29 + opacity load +52.
        w.push(v_and_b32(30, 29, 255));
        w.push(CULL_NON_OPAQUE);
        w.extend(global_load_dword(31, 0, 52));
        w.extend(global_load_dword(26, 0, 48));
        w.push(v_and_b32(27, 26, 255));
        w.push(0x4000_0000);
        w.push(v_cmp_ne_u32_vcc(128, 27));
        let br_loop = w.len();
        w.push(0);
        w.push(v_mov_b32(7, 256 + 0));
        let br_x = w.len();
        w.push(0);
        let back = w.len();
        w[br_loop] = s_cbranch_execz(((back as i32) - (br_loop as i32 + 1)) as i16);
        w.push(s_mov_b32(EXEC_LO, 13));
        let latch = w.len();
        w.push(s_branch(((e_idx as i32) - (latch as i32 + 1)) as i16));
        let x_idx = w.len();
        w[br_x] = s_branch(((x_idx as i32) - (br_x as i32 + 1)) as i16);

        w.push(s_mov_b32(EXEC_LO, 13));
        w.push(v_cmp_ne_u32_vcc(128, 7));
        w.push(v_mov_b32(28, 129));
        w.push(v_cndmask_b32(28, 28, 128));
        w.extend(s_load_dwordx4(16, 4));
        let last_idx = w.len() - 1;
        w[last_idx] = 125 << 25 | 32;
        w.extend(buffer_store_dword(28, 16));
        w.push(S_ENDPGM);

        let before = lift_stats();
        let (native, p) = make_cs_native(w, false);
        let st = structure::structure(&p).expect("ray_sgpr/lane_flags structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap_or_default();
        let lifted = discover_lifted_sites(&p, &st, &res);
        assert_eq!(lifted.len(), 1);
        let s = &lifted[0].site;
        assert_eq!(s.ray[4], RAY_SGPR | 15, "expected v12 <- s15 promoted to RAY_SGPR|15");
        assert_eq!(s.lane_flags, Some(29), "expected v29 detected as lane_flags");
        assert_eq!(
            s.flags & CULL_NON_OPAQUE,
            0,
            "static CULL_NON_OPAQUE must stay 0 when lane_flags dynamically carries bit 0x80 (b0f71128)"
        );
        assert_eq!(
            s.flags & ACCEPT_FIRST_HIT_AND_END_SEARCH,
            0,
            "W18D-5 must clear ACCEPT_FIRST_HIT_AND_END_SEARCH when lane_flags is dynamic"
        );
        assert!(lift_stats().ray_sgpr_lifted > before.ray_sgpr_lifted);
        assert!(lift_stats().lane_flags_lifted > before.lane_flags_lifted);
        lower_and_validate(0xDEAD_BEEF_CAFE_00E1u64, &native, &p);
    }

    #[test]
    fn hit_origin_join_and_3_site_triple_grouping() {
        let mut h = HitOrigin::None;
        assert!(h.insert(0));
        assert!(!h.insert(0));
        assert!(h.insert(1));
        assert!(h.insert(2));
        assert_eq!(h.to_vec(), vec![0, 1, 2]);

        // Build 3 sequential candidate-body loops whose committed `Hit` pointers (v7) merge
        // into one shared post-join `global_load_dword` (+48 >> 8 = Field::Geometry).
        let mut pw: Vec<u32> = Vec::new();
        pw.push(s_mov_b32(5, 0x80));
        pw.extend(s_load_dwordx4(8, 4));
        pw.extend(s_load_dword_off(12, 8, 48));
        pw.push(v_mov_b32(0, 8));
        pw.push(v_mov_b32(1, 9));
        pw.push(v_mov_b32(8, 255));
        pw.push(100.0_f32.to_bits());
        for r in 9..=11u32 {
            pw.push(v_mov_b32(r, 128));
        }
        pw.push(v_mov_b32(12, 128));
        pw.push(v_mov_b32(13, 128));
        pw.push(v_mov_b32(14, 242));
        pw.push(v_mov_b32(15, 242));
        pw.push(v_mov_b32(16, 242));
        pw.push(v_mov_b32(17, 242));
        pw.push(v_mov_b32(7, 128));
        pw.push(s_mov_b32(13, EXEC_LO));

        let emit_loop = |code: &mut Vec<u32>| {
            let e = code.len();
            code.extend(image_bvh64_intersect_ray(
                18,
                8,
                [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            ));
            code.push(v_rcp_f32(22, 256 + 19));
            code.push(v_mul_f32(23, 22, 256 + 18));
            code.push(v_mul_f32(25, 19, 255));
            code.push(0.0_f32.to_bits());
            code.push(v_cmp_le_f32_vcc(128, 23));
            code.extend(global_load_dword(26, 0, 48));
            code.push(v_and_b32(27, 26, 255));
            code.push(0x4000_0000);
            code.push(v_cmp_ne_u32_vcc(128, 27));
            code.push(v_mov_b32(39, 256 + 0));
            let br_l = code.len();
            code.push(0);
            code.extend(global_load_dword(41, 39, 48));
            code.push(v_lshrrev_b32(41, 41, 128 + 8));
            code.push(v_cmp_lt_f32_vcc(240, 23));
            code.push(v_mov_b32(30, 128));
            code.push(v_cndmask_b32(30, 30, 129));
            code.push(v_or_b32(30, 30, 256 + 41));
            code.push(v_cmp_ne_u32_vcc(128, 30));
            code.push(v_mov_b32(30, 128));
            code.push(v_cndmask_b32(30, 30, 129));
            code.push(v_cmp_eq_u32_vcc(129, 30));
            code.push(v_cndmask_b32(7, 39, 256 + 7));
            let l_idx = code.len();
            code[br_l] = s_cbranch_vccnz(((l_idx as i32) - (br_l as i32 + 1)) as i16);
            code.push(v_cmp_ne_u32_vcc(128, 7));
            let br_x = code.len();
            code.push(0);
            let back = code.len();
            code.push(s_branch(((e as i32) - (back as i32 + 1)) as i16));
            let x = code.len();
            code[br_x] = s_cbranch_vccnz(((x as i32) - (br_x as i32 + 1)) as i16);
            code.push(s_mov_b32(EXEC_LO, 13));
        };
        emit_loop(&mut pw);
        pw.push(v_cmp_ne_u32_vcc(128, 7));
        let br_join1 = pw.len();
        pw.push(0);
        emit_loop(&mut pw);
        pw.push(v_cmp_ne_u32_vcc(128, 7));
        let br_join2 = pw.len();
        pw.push(0);
        emit_loop(&mut pw);
        let join_idx = pw.len();
        pw[br_join1] = s_cbranch_vccnz(((join_idx as i32) - (br_join1 as i32 + 1)) as i16);
        pw[br_join2] = s_cbranch_vccnz(((join_idx as i32) - (br_join2 as i32 + 1)) as i16);
        pw.push(v_and_b32(37, 7, 255));
        pw.push(0xFFFF_FFF8);
        pw.extend(global_load_dword(38, 37, 48));
        pw.push(v_lshrrev_b32(38, 38, 128 + 8));
        pw.extend(s_load_dwordx4(16, 4));
        let last_idx = pw.len() - 1;
        pw[last_idx] = 125 << 25 | 32;
        pw.extend(buffer_store_dword(38, 16));
        pw.push(S_ENDPGM);

        let before = lift_stats();
        let (native, p) = make_cs_native(pw, false);
        let st = structure::structure(&p).expect("triple structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap_or_default();
        let lifted = discover_lifted_sites(&p, &st, &res);
        assert_eq!(lifted.len(), 3, "expected 3 triple-grouped sites");
        assert_eq!(lifted[0].site.group, &[1, 2]);
        assert_eq!(lifted[1].site.group, &[0, 2]);
        assert_eq!(lifted[2].site.group, &[0, 1]);
        assert!(!lifted[0].site.loads.is_empty());
        assert!(lifted[1].site.loads.is_empty() && lifted[2].site.loads.is_empty());
        assert!(lift_stats().pair_lifted >= before.pair_lifted + 3);
        lower_and_validate(0xDEAD_BEEF_CAFE_00F3u64, &native, &p);
    }

    #[test]
    fn discovers_mask_sgpr_and_extended_post_x_fields() {
        let mut w: Vec<u32> = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend(s_load_dwordx4(8, 4));
        w.extend(s_load_dword_off(12, 8, 48));
        // Runtime SGPR instance mask `s14` (low 8 bits, tested against `inst48 >> 24`).
        w.extend(s_load_dword_off(14, 4, 64));
        w.push(v_mov_b32(0, 8));
        w.push(v_mov_b32(1, 9));
        w.push(v_mov_b32(8, 255));
        w.push(100.0_f32.to_bits());
        for r in 9..=11u32 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(12, 128));
        w.push(v_mov_b32(13, 128));
        w.push(v_mov_b32(14, 242));
        w.push(v_mov_b32(15, 242));
        w.push(v_mov_b32(16, 242));
        w.push(v_mov_b32(17, 242));
        w.push(v_mov_b32(7, 128));
        w.push(s_mov_b32(13, EXEC_LO));

        let e_idx = w.len();
        w.extend(image_bvh64_intersect_ray(
            18,
            8,
            [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ));
        w.push(v_rcp_f32(22, 256 + 19));
        w.push(v_mul_f32(23, 22, 256 + 18));
        w.push(v_mul_f32(25, 19, 255));
        w.push(0.0_f32.to_bits());
        w.push(v_cmp_le_f32_vcc(128, 23));
        w.extend(global_load_dword(26, 0, 48));
        w.push(v_lshrrev_b32(26, 26, 128 + 24));
        w.push(v_and_b32(27, 26, 14));
        w.push(v_cmp_ne_u32_vcc(128, 27));
        let br_loop = w.len();
        w.push(0);
        w.push(v_mov_b32(7, 256 + 0));
        let br_x = w.len();
        w.push(0);
        let back = w.len();
        w[br_loop] = s_cbranch_execz(((back as i32) - (br_loop as i32 + 1)) as i16);
        w.push(s_mov_b32(EXEC_LO, 13));
        let latch = w.len();
        w.push(s_branch(((e_idx as i32) - (latch as i32 + 1)) as i16));
        let x_idx = w.len();
        w[br_x] = s_branch(((x_idx as i32) - (br_x as i32 + 1)) as i16);

        w.push(s_mov_b32(EXEC_LO, 13));
        w.push(v_cmp_ne_u32_vcc(128, 7));
        w.push(v_mov_b32(28, 129));
        w.push(v_cndmask_b32(28, 28, 128));
        w.extend(s_load_dwordx4(16, 4));
        let last_idx = w.len() - 1;
        w[last_idx] = 125 << 25 | 32;
        w.extend(buffer_store_dword(28, 16));
        w.push(S_ENDPGM);

        let before = lift_stats();
        let (native, p) = make_cs_native(w, false);
        let st = structure::structure(&p).expect("mask_sgpr structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap_or_default();
        let lifted = discover_lifted_sites(&p, &st, &res);
        assert_eq!(lifted.len(), 1);
        assert_eq!(lifted[0].site.mask, MASK_SGPR | 14);
        assert!(lift_stats().mask_sgpr_lifted > before.mask_sgpr_lifted);
        lower_and_validate(0xDEAD_BEEF_CAFE_00F4u64, &native, &p);
    }

    const fn s_and_b32(sdst: u32, src0: u32, src1: u32) -> u32 {
        0x8000_0000 | 0x0E << 23 | sdst << 16 | src1 << 8 | src0
    }
    const fn s_lshl_b32(sdst: u32, src0: u32, src1: u32) -> u32 {
        0x8000_0000 | 0x1E << 23 | sdst << 16 | src1 << 8 | src0
    }
    const fn s_brev_b32(sdst: u32, src0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x0B << 8 | src0
    }
    const fn s_cmp_lt_u32(src0: u32, src1: u32) -> u32 {
        0xBF00_0000 | 0x0A << 16 | src1 << 8 | src0
    }
    const fn global_load_dwordx4(vdst: u32, vaddr: u32, off: u32) -> [u32; 2] {
        // FLAT/GLOBAL seg=2 (global), op=0x0E (load_dwordx4), saddr=NULL(0x7D)
        [
            0xDC00_0000 | 2 << 14 | 0x0E << 18 | (off & 0x0FFF),
            vdst << 24 | 0x7D << 16 | vaddr,
        ]
    }

    #[test]
    fn discovers_multi_exit_cleanup_and_offset0_add48_x4_mask() {
        // Models two retail patterns verified on the 64-shader corpus:
        // 1. Multi-exit loop where `exits = [commit_cleanup, X]` with `commit_cleanup -> X`
        //    and `X` also entered from an outside skip edge (`17829ac7`/`afeea48b`/`51ada146`).
        // 2. `global_load_dwordx4` at `offset: 0` after `v_add_nc_u32 +48`, tested against
        //    `0x5800_0000` (`3592426e`/`b58eb3ca`).
        let mut w: Vec<u32> = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend(s_load_dwordx4(8, 4));
        w.extend(s_load_dword_off(12, 8, 48));
        w.push(v_mov_b32(0, 8));
        w.push(v_mov_b32(1, 9));
        w.push(v_mov_b32(8, 255));
        w.push(100.0_f32.to_bits());
        for r in 9..=11u32 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(12, 128));
        w.push(v_mov_b32(13, 128));
        w.push(v_mov_b32(14, 242));
        w.push(v_mov_b32(15, 242));
        w.push(v_mov_b32(16, 242));
        w.push(v_mov_b32(17, 242));
        w.push(v_mov_b32(7, 128));
        w.push(s_mov_b32(13, EXEC_LO));
        // Root-skip outside edge jumping directly to X if tmax == 0 (like 32ed072b / 17829ac7 / 51ada146).
        w.push(v_cmp_eq_u32_vcc(128, 8));
        let br_skip_x = w.len();
        w.push(0); // patched s_cbranch_vccnz -> X

        let e_idx = w.len();
        w.extend(image_bvh64_intersect_ray(
            18,
            8,
            [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ));
        w.push(v_rcp_f32(22, 256 + 19));
        w.push(v_mul_f32(23, 22, 256 + 18));
        w.push(v_mul_f32(25, 19, 255));
        w.push(0.0_f32.to_bits());
        w.push(v_cmp_le_f32_vcc(128, 23));
        // Instance header +48..64 loaded via `v_add_nc_u32 +48` + `global_load_dwordx4 off=0`.
        w.push(v_add_co_u32_imm(30, 0, 128 + 48));
        w.push(v_mov_b32(31, 256 + 1));
        w.extend(global_load_dwordx4(26, 30, 0));
        w.push(v_and_b32(27, 26, 255));
        w.push(0x5800_0000);
        w.push(v_cmp_ne_u32_vcc(128, 27));
        // Direct exit #1 -> X (miss / early-out straight to X).
        let br_direct_x = w.len();
        w.push(0); // patched s_cbranch_execz -> X
        // Exit #2 -> cleanup block C1 (not on a path back to E) -> X.
        let br_cleanup = w.len();
        w.push(0); // patched s_cbranch_vccnz -> C1
        w.push(s_mov_b32(EXEC_LO, 13));
        let back_idx = w.len();
        w.push(s_branch(((e_idx as i32) - (back_idx as i32 + 1)) as i16));
        let c1_idx = w.len();
        w[br_cleanup] = s_cbranch_vccnz(((c1_idx as i32) - (br_cleanup as i32 + 1)) as i16);
        w.push(v_mov_b32(7, 256 + 0));
        let c1_br = w.len();
        w.push(0); // patched s_branch -> X

        let x_idx = w.len();
        w[br_skip_x] = s_cbranch_vccnz(((x_idx as i32) - (br_skip_x as i32 + 1)) as i16);
        w[br_direct_x] = s_cbranch_execz(((x_idx as i32) - (br_direct_x as i32 + 1)) as i16);
        w[c1_br] = s_branch(((x_idx as i32) - (c1_br as i32 + 1)) as i16);
        w.push(s_mov_b32(EXEC_LO, 13));
        w.push(v_cmp_ne_u32_vcc(128, 7));
        w.push(v_mov_b32(28, 129));
        w.push(v_cndmask_b32(28, 28, 128));
        w.extend(s_load_dwordx4(16, 4));
        let last_idx = w.len() - 1;
        w[last_idx] = 125 << 25 | 32;
        w.extend(buffer_store_dword(28, 16));
        w.push(S_ENDPGM);

        let (native, p) = make_cs_native(w, false);
        let st = structure::structure(&p).expect("multi-exit structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap_or_default();
        let lifted = discover_lifted_sites(&p, &st, &res);
        assert_eq!(lifted.len(), 1, "expected 1 lifted multi-exit x4-mask site");
        assert_eq!(lifted[0].site.mask, 0x58);
        lower_and_validate(0xDEAD_BEEF_CAFE_00F5u64, &native, &p);
    }

    #[test]
    fn discovers_scalar_s_brev_threshold_and_shifted_sgpr_mask() {
        // Mode 0: `s_load_dwordx4` at +48 + `s_brev_b32(-4)` (= 0x3FFF_FFFF) + `s_cmp_lt_u32` (`559d9f01`) -> `0xC0`.
        // Mode 1: `s_lshl_b32 s14, s15, 24` + `v_and_b32` (`caf96a32` / `6d7fe774`) -> `MASK_SGPR | 15`.
        // Mode 2: `s_load_dwordx4` at +48 + `s_and_b32 s14, s16, 0xD500_0000` (`32ed072b` / `02737aba`) -> `0xD5`.
        let build_scalar_mask = |mode: u8| -> (NativeProgram, Program) {
            let mut w: Vec<u32> = Vec::new();
            w.push(s_mov_b32(5, 0x80));
            w.extend(s_load_dwordx4(8, 4));
            w.extend(s_load_dword_off(12, 8, 48));
            if mode == 1 {
                w.extend(s_load_dword_off(15, 4, 64));
            }
            w.push(v_mov_b32(0, 8));
            w.push(v_mov_b32(1, 9));
            w.push(v_mov_b32(8, 255));
            w.push(100.0_f32.to_bits());
            for r in 9..=11u32 {
                w.push(v_mov_b32(r, 128));
            }
            w.push(v_mov_b32(12, 128));
            w.push(v_mov_b32(13, 128));
            w.push(v_mov_b32(14, 242));
            w.push(v_mov_b32(15, 242));
            w.push(v_mov_b32(16, 242));
            w.push(v_mov_b32(17, 242));
            w.push(v_mov_b32(7, 128));
            w.push(s_mov_b32(13, EXEC_LO));

            let e_idx = w.len();
            w.extend(image_bvh64_intersect_ray(
                18,
                8,
                [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            ));
            w.push(v_rcp_f32(22, 256 + 19));
            w.push(v_mul_f32(23, 22, 256 + 18));
            w.push(v_mul_f32(25, 19, 255));
            w.push(0.0_f32.to_bits());
            w.push(v_cmp_le_f32_vcc(128, 23));
            match mode {
                1 => {
                    w.extend(global_load_dword(26, 0, 48));
                    w.push(s_lshl_b32(14, 15, 128 + 24));
                    w.push(v_and_b32(27, 26, 14));
                    w.push(v_cmp_ne_u32_vcc(128, 27));
                }
                2 => {
                    w.extend(s_load_dwordx4(16, 8));
                    let ld_off = w.len() - 1;
                    w[ld_off] = 125 << 25 | 48;
                    w.push(s_and_b32(14, 16, 255));
                    w.push(0xD500_0000);
                }
                _ => {
                    w.extend(s_load_dwordx4(16, 8));
                    let ld_off = w.len() - 1;
                    w[ld_off] = 125 << 25 | 48;
                    w.push(s_brev_b32(14, 196)); // Const(196) = -4 -> 0x3FFF_FFFF
                    w.push(s_cmp_lt_u32(14, 16));
                }
            }
            let br_loop = w.len();
            w.push(0);
            w.push(v_mov_b32(7, 256 + 0));
            let br_x = w.len();
            w.push(0);
            let back = w.len();
            w[br_loop] = s_cbranch_execz(((back as i32) - (br_loop as i32 + 1)) as i16);
            w.push(s_mov_b32(EXEC_LO, 13));
            let latch = w.len();
            w.push(s_branch(((e_idx as i32) - (latch as i32 + 1)) as i16));
            let x_idx = w.len();
            w[br_x] = s_branch(((x_idx as i32) - (br_x as i32 + 1)) as i16);

            w.push(s_mov_b32(EXEC_LO, 13));
            w.push(v_cmp_ne_u32_vcc(128, 7));
            w.push(v_mov_b32(28, 129));
            w.push(v_cndmask_b32(28, 28, 128));
            w.extend(s_load_dwordx4(20, 4));
            let last_idx = w.len() - 1;
            w[last_idx] = 125 << 25 | 32;
            w.extend(buffer_store_dword(28, 20));
            w.push(S_ENDPGM);
            make_cs_native(w, false)
        };

        let (nat_a, p_a) = build_scalar_mask(0);
        let st_a = structure::structure(&p_a).expect("s_brev structure");
        let res_a =
            resource::track(&p_a, &nat_a.layout, nat_a.stage, Some(&st_a)).unwrap_or_default();
        let lifted_a = discover_lifted_sites(&p_a, &st_a, &res_a);
        assert_eq!(lifted_a.len(), 1, "expected 1 lifted s_brev threshold site");
        assert_eq!(lifted_a[0].site.mask, 0xC0);

        let (nat_b, p_b) = build_scalar_mask(1);
        let st_b = structure::structure(&p_b).expect("shifted sgpr structure");
        let res_b =
            resource::track(&p_b, &nat_b.layout, nat_b.stage, Some(&st_b)).unwrap_or_default();
        let lifted_b = discover_lifted_sites(&p_b, &st_b, &res_b);
        assert_eq!(lifted_b.len(), 1, "expected 1 lifted s_lshl_b32 mask_s site");
        assert_eq!(lifted_b[0].site.mask, MASK_SGPR | 15);
        lower_and_validate(0xDEAD_BEEF_CAFE_00F6u64, &nat_b, &p_b);

        let (nat_c, p_c) = build_scalar_mask(2);
        let st_c = structure::structure(&p_c).expect("s_and_b32 mask structure");
        let res_c =
            resource::track(&p_c, &nat_c.layout, nat_c.stage, Some(&st_c)).unwrap_or_default();
        let lifted_c = discover_lifted_sites(&p_c, &st_c, &res_c);
        assert_eq!(lifted_c.len(), 1, "expected 1 lifted scalar s_and_b32 mask site");
        assert_eq!(lifted_c[0].site.mask, 0xD5);
    }

    #[test]
    fn root_s_or_48_and_fail_closed_bodyless_image_sample_and_int_cull() {
        let s_or_b32 = |sdst: u32, src0: u32, src1: u32| -> u32 {
            0x8000_0000 | 0x10 << 23 | sdst << 16 | src1 << 8 | src0
        };
        let s_lshl_b64 = |sdst: u32, src0: u32, src1: u32| -> u32 {
            0x8000_0000 | 0x1F << 23 | sdst << 16 | src1 << 8 | src0
        };
        let v_mul_i32_i24 = |vdst: u32, vsrc1: u32, src0: u32| -> u32 {
            0x09 << 25 | vdst << 17 | vsrc1 << 9 | src0
        };
        let v_cmp_lt_i32_vcc = |src0: u32, vsrc1: u32| -> u32 {
            0x7C00_0000 | 0x81 << 17 | vsrc1 << 9 | src0
        };
        let image_sample_lz = |vdst: u32, vaddr: u32, srsrc: u32, ssamp: u32| -> [u32; 2] {
            [
                0xF000_0000 | 0x27 << 18 | 1 << 15 | 0x1 << 8,
                vaddr | vdst << 8 | (srsrc >> 2) << 16 | (ssamp >> 2) << 21,
            ]
        };

        let build = |mode: u8| -> (NativeProgram, Program) {
            let mut w: Vec<u32> = Vec::new();
            w.push(s_mov_b32(5, 0x80));
            w.extend(s_load_dwordx4(8, 4));
            // Mode 0: `s_lshl_b64 s[16:17], s[8:9], 8; s_or_b32 s16, s16, 48; s_load_dword s12, s[16:17], 0`.
            w.push(s_lshl_b64(16, 8, 128 + 8));
            w.push(s_or_b32(16, 16, 128 + 48));
            w.extend(s_load_dword_off(12, 16, 0));
            w.push(v_mov_b32(0, 8));
            w.push(v_mov_b32(1, 9));
            w.push(v_mov_b32(8, 255));
            w.push(100.0_f32.to_bits());
            for r in 9..=11u32 {
                w.push(v_mov_b32(r, 128));
            }
            w.push(v_mov_b32(12, 128));
            w.push(v_mov_b32(13, 128));
            w.push(v_mov_b32(14, 242));
            w.push(v_mov_b32(15, 242));
            w.push(v_mov_b32(16, 242));
            w.push(v_mov_b32(17, 242));
            w.push(v_mov_b32(7, 128));
            w.push(s_mov_b32(13, EXEC_LO));

            let e_idx = w.len();
            w.extend(image_bvh64_intersect_ray(
                18,
                8,
                [0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            ));
            w.push(v_rcp_f32(22, 256 + 19));
            w.push(v_mul_f32(23, 22, 256 + 18));
            w.push(v_cmp_le_f32_vcc(128, 23));
            w.extend(global_load_dword(26, 0, 48));
            w.push(v_and_b32(27, 26, 255));
            w.push(0xD500_0000);
            w.push(v_cmp_ne_u32_vcc(128, 27));
            if mode == 1 {
                w.extend(image_sample_lz(29, 9, 8, 4));
            } else if mode == 2 {
                w.push(v_mul_i32_i24(27, 19, 129));
                w.push(v_cmp_lt_i32_vcc(193, 27)); // Const(193) = -1
            }
            let br_loop = w.len();
            w.push(0);
            w.push(v_mov_b32(7, 256 + 0));
            let br_x = w.len();
            w.push(0);
            let back = w.len();
            w[br_loop] = s_cbranch_execz(((back as i32) - (br_loop as i32 + 1)) as i16);
            w.push(s_mov_b32(EXEC_LO, 13));
            let latch = w.len();
            w.push(s_branch(((e_idx as i32) - (latch as i32 + 1)) as i16));
            let x_idx = w.len();
            w[br_x] = s_branch(((x_idx as i32) - (br_x as i32 + 1)) as i16);

            w.push(s_mov_b32(EXEC_LO, 13));
            w.push(v_cmp_ne_u32_vcc(128, 7));
            w.push(v_mov_b32(28, 129));
            w.push(v_cndmask_b32(28, 28, 128));
            w.extend(s_load_dwordx4(20, 4));
            let last_idx = w.len() - 1;
            w[last_idx] = 125 << 25 | 32;
            w.extend(buffer_store_dword(28, 20));
            w.push(S_ENDPGM);
            make_cs_native(w, false)
        };

        let (nat_ok, p_ok) = build(0);
        let st_ok = structure::structure(&p_ok).expect("s_or_48 root structure");
        let res_ok =
            resource::track(&p_ok, &nat_ok.layout, nat_ok.stage, Some(&st_ok)).unwrap_or_default();
        let lifted_ok = discover_lifted_sites(&p_ok, &st_ok, &res_ok);
        assert_eq!(lifted_ok.len(), 1, "s_lshl_b64 + s_or_b32(48) root must lift");
        assert_eq!(lifted_ok[0].site.roots.len(), 1);
        lower_and_validate(0xDEAD_BEEF_CAFE_00F7u64, &nat_ok, &p_ok);

        let (nat_img, p_img) = build(1);
        let st_img = structure::structure(&p_img).expect("bodyless image_sample structure");
        let res_img = resource::track(&p_img, &nat_img.layout, nat_img.stage, Some(&st_img))
            .unwrap_or_default();
        assert!(
            discover_lifted_sites(&p_img, &st_img, &res_img).is_empty(),
            "body-less walk containing image_sample_lz must fail closed"
        );

        let (nat_cull, p_cull) = build(2);
        let st_cull = structure::structure(&p_cull).expect("int cull structure");
        let res_cull = resource::track(&p_cull, &nat_cull.layout, nat_cull.stage, Some(&st_cull))
            .unwrap_or_default();
        assert!(
            discover_lifted_sites(&p_cull, &st_cull, &res_cull).is_empty(),
            "integer v_mul_i32_i24 + v_cmp_lt_i32(-1) cull must fail closed"
        );
    }

    const fn s_cmp_lt_i32(src0: u32, src1: u32) -> u32 {
        0xBF00_0000 | 0x04 << 16 | src1 << 8 | src0
    }
    const fn v_bfe_u32(vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [0xD548_0000 | vdst, src2 << 18 | src1 << 9 | src0]
    }
    const fn v_bfe_i32(vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [0xD549_0000 | vdst, src2 << 18 | src1 << 9 | src0]
    }
    const fn v_writelane_b32(vdst: u32, src0: u32, src1: u32) -> [u32; 2] {
        [0xD761_0000 | vdst, src1 << 9 | src0]
    }

    #[test]
    fn ns3_51_lane_flags_bfe_i32_and_uncond_0x204() {
        // 1. `v_bfe_i32 v5, v2, 4, 2` + unconditional `v_or_b32 v2, 0x204, v1` (in pre-header
        //    BB#0, keeping v2 walk-invariant in BB#1) disambiguates against an unrelated
        //    candidate `v3` tested only with `v_bfe_u32 v6, v3, 4, 2`.
        let mut w: Vec<u32> = Vec::new();
        w.push(v_or_b32(2, 1, 255));
        w.push(ACCEPT_FIRST_HIT_AND_END_SEARCH | SKIP_PROCEDURAL_PRIMITIVES);
        w.push(v_mov_b32(3, 128));
        let br_e = w.len();
        w.push(0); // jump to BB#1 (walk block)
        let e_idx = w.len();
        w[br_e] = s_branch(((e_idx as i32) - (br_e as i32 + 1)) as i16);
        w.extend(v_bfe_i32(5, 256 + 2, 128 + 4, 128 + 2));
        w.extend(v_bfe_u32(6, 256 + 3, 128 + 4, 128 + 2));
        w.push(S_ENDPGM);
        let (_, p) = make_cs_native(w, false);
        let cfg = Cfg::build(&p);
        let defs = DefMap::build(&p);
        let eb = sites::block_at(&p, e_idx * 4).expect("walk block");
        let mut region_w = vec![false; p.blocks.len()];
        region_w[eb] = true;
        let region = Region {
            e: eb,
            x: p.blocks.len(),
            test: (eb, 0),
            bottom: None,
            w: region_w,
        };
        let lf = discover_lane_flags(&p, &cfg, &defs, &region, None);
        assert_eq!(lf, Some(2), "unique unconditional 0x204 candidate must win");
        assert_eq!(
            lane_flags_uncond_const_bits(&p, &defs, &region, 2),
            ACCEPT_FIRST_HIT_AND_END_SEARCH | SKIP_PROCEDURAL_PRIMITIVES
        );
        assert_eq!(
            lane_flags_uncond_const_bits(&p, &defs, &region, 3),
            0,
            "non-0x204 lane_flags must report 0 (clears 0x4 per W18D-5)"
        );

        // 2. Fail-closed negative: two equally qualified candidates with no 0x204 disambiguator.
        let mut w_amb: Vec<u32> = Vec::new();
        w_amb.extend(v_bfe_i32(5, 256 + 2, 128 + 4, 128 + 2));
        w_amb.extend(v_bfe_i32(6, 256 + 3, 128 + 4, 128 + 2));
        w_amb.push(S_ENDPGM);
        let (_, p_amb) = make_cs_native(w_amb, false);
        let cfg_amb = Cfg::build(&p_amb);
        let defs_amb = DefMap::build(&p_amb);
        let mut rw_amb = vec![false; p_amb.blocks.len()];
        rw_amb[0] = true;
        let reg_amb = Region {
            e: 0,
            x: p_amb.blocks.len(),
            test: (0, 0),
            bottom: None,
            w: rw_amb,
        };
        assert_eq!(
            discover_lane_flags(&p_amb, &cfg_amb, &defs_amb, &reg_amb, None),
            None,
            "ambiguous lane_flags candidates must fail closed"
        );
    }

    #[test]
    fn ns3_51_live_out_exec_subset_dead_alu_and_writelane() {
        // Walk block 0 defines v10 (overwritten under E1 then read under E1 -> killed),
        // v11 (overwritten under E1 then read after restoring E0 -> LIVE),
        // v12 (read only by dead pure ALU -> pruned),
        // v13 (partial v_writelane_b32 under E1 -> LIVE).
        let mut w: Vec<u32> = Vec::new();
        // BB#0 (walk): define v10, v11, v12, v13
        w.push(v_mov_b32(10, 129));
        w.push(v_mov_b32(11, 130));
        w.push(v_mov_b32(12, 131));
        w.push(v_mov_b32(13, 132));
        let br_x = w.len();
        w.push(0); // jump to BB#1 (X)
        let x_idx = w.len();
        w[br_x] = s_branch(((x_idx as i32) - (br_x as i32 + 1)) as i16);
        // BB#1 (X): dead ALU read of v12; narrow E0 -> E1; kill v10 under E1; read v10 under E1;
        // kill v11 under E1; partial writelane v13; restore E0; store v11.
        w.push(v_add_co_u32_imm(20, 12, 129)); // dead pure ALU reading v12
        w.push(s_and_saveexec_b32(13, VCC_LO));
        w.push(v_mov_b32(10, 128));
        w.push(v_mov_b32(11, 128));
        w.extend(v_writelane_b32(13, 129, 128));
        w.extend(s_load_dwordx4(16, 4));
        let last = w.len() - 1;
        w[last] = 125 << 25 | 32;
        w.extend(buffer_store_dword(10, 16)); // read v10 under E1 (killed!)
        w.push(s_mov_b32(EXEC_LO, 13)); // restore E0
        w.extend(buffer_store_dword(11, 16)); // read v11 under E0 (LIVE!)
        w.extend(buffer_store_dword(13, 16)); // read v13 under E0 (LIVE!)
        w.push(S_ENDPGM);

        let (_, p) = make_cs_native(w, false);
        let xb = sites::block_at(&p, x_idx * 4).expect("X block");
        let mut rw = vec![false; p.blocks.len()];
        rw[0] = true;
        let reg = Region {
            e: 0,
            x: xb,
            test: (0, 0),
            bottom: None,
            w: rw,
        };
        let live = live_out_of_walk(&p, &reg, None, None);
        assert!(
            !live.contains(&Reg::V(10)),
            "v10 overwritten under E1 and read under E1 must be killed: {live:?}"
        );
        assert!(
            live.contains(&Reg::V(11)),
            "v11 overwritten under E1 and read under restored E0 must stay live: {live:?}"
        );
        assert!(
            !live.contains(&Reg::V(12)),
            "v12 read only by dead pure ALU must be pruned: {live:?}"
        );
        assert!(
            live.contains(&Reg::V(13)),
            "v13 touched by v_writelane_b32 must stay live: {live:?}"
        );

        // With `other_walks` marking X itself excluded, nothing escapes.
        let mut ow = vec![false; p.blocks.len()];
        ow[xb] = true;
        assert!(live_out_of_walk(&p, &reg, None, Some(&ow)).is_empty());
    }

    #[test]
    fn ns3_51_signed_mask_0x80_and_side_offset_helpers() {
        // Signed `s_cmp_lt_i32 s10, 0` on instance mask tests sign bit `0x80`.
        // Also verify `side_field_offset` accepts aligned `4..=60 | 112` and rejects `0`/`3`/`116`.
        let mut w: Vec<u32> = Vec::new();
        w.push(s_cmp_lt_i32(10, 128));
        w.push(s_add_u32(11, 10, 128 + 4)); // +4 (valid field offset)
        w.push(s_add_u32(12, 10, 255)); // +112 (valid InstanceIndex offset)
        w.push(112);
        w.push(s_add_u32(13, 10, 128 + 3)); // +3 (unaligned -> None)
        w.push(s_add_u32(14, 10, 255)); // +116 (out of range -> None)
        w.push(116);
        w.push(S_ENDPGM);
        let (_, p) = make_cs_native(w, false);
        let cfg = Cfg::build(&p);
        let defs = DefMap::build(&p);
        let mut rw = vec![false; p.blocks.len()];
        rw[0] = true;
        let reg = Region {
            e: 0,
            x: p.blocks.len(),
            test: (0, 0),
            bottom: None,
            w: rw,
        };
        let seed_val = p.blocks[0].insts[0].read(Reg::S(10)).expect("s10 read");
        let seeds: HashSet<Value> = [seed_val].into_iter().collect();
        assert_eq!(
            discover_mask_from_seeds(&p, &cfg, &defs, &reg, None, seeds),
            Some((SsaU32::Const(0x80), false))
        );
        // Fail-closed negative: empty seed set yields None.
        assert_eq!(
            discover_mask_from_seeds(&p, &cfg, &defs, &reg, None, HashSet::new()),
            None
        );

        let v4 = p.blocks[0].insts[1].write(Reg::S(11)).expect("s11 write");
        let v112 = p.blocks[0].insts[2].write(Reg::S(12)).expect("s12 write");
        let v3 = p.blocks[0].insts[3].write(Reg::S(13)).expect("s13 write");
        let v116 = p.blocks[0].insts[4].write(Reg::S(14)).expect("s14 write");
        assert_eq!(side_field_offset(&p, &defs, v4, 4), Some(4));
        assert_eq!(side_field_offset(&p, &defs, v112, 4), Some(112));
        assert_eq!(side_field_offset(&p, &defs, v3, 4), None);
        assert_eq!(side_field_offset(&p, &defs, v116, 4), None);
    }

    fn diagnose_one_site(
        p: &Program,
        res: &Resources,
        cfg: &Cfg,
        defs: &DefMap,
        test_site: (usize, usize),
    ) -> String {
        let Some(region) = discover_region(p, cfg, test_site) else {
            return "rej_region".to_string();
        };
        let Some(ray) = extract_ray_with_sgpr(p, &region, defs) else {
            return "rej_ray".to_string();
        };
        let test_inst = &p.blocks[region.test.0].insts[region.test.1];
        let Some(dst) = extract_bvh_dst(test_inst) else {
            return "rej_ray(dst)".to_string();
        };
        let Some((_view_off, view_words)) = discover_view(p, cfg, defs, res, &region) else {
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
                _ => {}
            }
            let mut visited: HashSet<Value> = HashSet::new();
            let mut work = seeds;
            let mut cands: Vec<usize> = Vec::new();
            while let Some(v) = work.pop() {
                if visited.len() >= 512 || !visited.insert(v) {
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
                    let off = inst.machine.offset;
                    if !cands.contains(&off) {
                        cands.push(off);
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
            return format!("rej_view(cands={cands:x?},visited={})", visited.len());
        };
        let Some(_roots) = discover_roots(p, cfg, defs, &region, &view_words) else {
            return "rej_roots".to_string();
        };
        let tv = analyze_tri_values(p, cfg, defs, &region, dst);
        let body = discover_body(p, cfg, defs, &region, ray, &tv);
        let lane_flags = discover_lane_flags(p, cfg, defs, &region, body.as_ref().map(|b| &b.range));
        let body_why = if body.is_none() {
            diagnose_body_failure(p, cfg, defs, &region, &tv)
        } else {
            String::new()
        };
        let Some(_tmin) = discover_tmin(
            p,
            cfg,
            defs,
            &region,
            ray,
            &tv,
            body.as_ref().map(|b| &b.range),
        ) else {
            return format!("rej_tmin(body={},tv_t={},rcp={},bw={body_why})", body.is_some(), tv.t.len(), tv.rcp_denom.len());
        };
        let Some(_mask) =
            discover_mask_ssa(p, cfg, defs, &region, body.as_ref().map(|b| &b.range))
        else {
            return format!("rej_mask(body={},bw={body_why})", body.is_some());
        };
        let Some((_outputs, _loads, hit_reg)) =
            classify_outputs_and_loads(p, cfg, defs, &region, ray, &tv, body.as_ref(), None)
        else {
            let body_range = body.as_ref().map(|b| &b.range);
            let live = live_out_of_walk(p, &region, body_range, None);
            let mut live_s: Vec<Reg> = live.into_iter().collect();
            live_s.sort_unstable();
            let mut detail = Vec::new();
            let mut hit_reg: Option<u8> = body.as_ref().map(|b| b.commit_dst);
            let dummy_range = BodyRange {
                c: (usize::MAX, 0),
                j: (usize::MAX, 0),
                blocks: vec![false; p.blocks.len()],
            };
            let check_range = body_range.unwrap_or(&dummy_range);
            let mut unclassified = Vec::new();
            for r in &live_s {
                match *r {
                    Reg::V(v) => {
                        let tag = if hit_reg == Some(v) {
                            "hit"
                        } else if ray[0] & RAY_SGPR == 0 && v == ray[0] as u8 {
                            "t_or_entry"
                        } else if is_iter_counter(p, defs, &region, v) {
                            "iter"
                        } else if is_reg_in_value_set(p, &region.w, check_range, v, &tv.hit_kind) {
                            "hk"
                        } else if is_reg_in_value_set(p, &region.w, check_range, v, &tv.bary_i) {
                            "bi"
                        } else if is_reg_in_value_set(p, &region.w, check_range, v, &tv.bary_j) {
                            "bj"
                        } else if used_as_instance_ptr_after_exit(p, cfg, defs, &region, v) {
                            "inst"
                        } else if body.is_none()
                            && p.blocks
                                .iter()
                                .enumerate()
                                .filter(|(b, _)| region.w[*b])
                                .flat_map(|(_, blk)| blk.insts.iter())
                                .any(|i| i.name() == "v_writelane_b32" && i.write(Reg::V(v)).is_some())
                        {
                            "stack"
                        } else {
                            unclassified.push(v);
                            continue;
                        };
                        let _ = tag;
                    }
                    other => detail.push(format!("{other:?}:SGPR")),
                }
            }
            for v in unclassified {
                if body.is_none() && hit_reg.is_none() && used_only_as_status_test(p, &region, v) {
                    hit_reg = Some(v);
                    continue;
                }
                let mut why = String::new();
                if std::env::var("LARP_DUMP_UNK").is_ok() {
                    let reg = Reg::V(v);
                    let mut vis = vec![false; p.blocks.len()];
                    let mut q = vec![region.x];
                    'outer: while let Some(bb) = q.pop() {
                        if region.w[bb] || std::mem::replace(&mut vis[bb], true) {
                            continue;
                        }
                        let mut killed = false;
                        for ins in &p.blocks[bb].insts {
                            if ir::operand_reads(p, ins).contains(&reg) {
                                let ok_ptr = sites::status_test(ins, reg)
                                    || (sites::data_sources(ins).is_some_and(|d| d.contains(&reg))
                                        && (ins.name().starts_with("global_load_dword")
                                            || matches!(
                                                ins.name(),
                                                "v_and_b32" | "v_lshrrev_b32" | "v_lshlrev_b32" | "v_lshlrev_b64"
                                                    | "v_add_co_u32" | "v_add_nc_u32" | "v_or_b32" | "v_mov_b32"
                                            )));
                                if !ok_ptr {
                                    why = format!("@{:#x}:{}", ins.machine.offset, ins.name());
                                    break 'outer;
                                }
                            }
                            if ins.write(reg).is_some() {
                                killed = true;
                                break;
                            }
                        }
                        if !killed {
                            q.extend(p.blocks[bb].exit.successors());
                        }
                    }
                }
                if why.is_empty() {
                    let status_ok = used_only_as_status_test(p, &region, v);
                    detail.push(format!("v{v}:UNK(hr={hit_reg:?},st={status_ok})"));
                } else {
                    detail.push(format!("v{v}:UNK({why})"));
                }
            }
            if detail.is_empty() && hit_reg.is_none() {
                detail.push("no_hit".to_string());
            } else if detail.is_empty() {
                // Pinpoint which post-classification check failed inside `classify_outputs_and_loads`.
                let mut reason = "other".to_string();
                if let Some(hr) = hit_reg {
                    for (_b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| region.w[*b]) {
                        for ins in &blk.insts {
                            if ins.name() == "v_writelane_b32"
                                && let Some(&(Reg::V(sv), _)) = ins.writes.first()
                                && sv != hr
                                && !live_s.contains(&Reg::V(sv))
                                && !used_as_stack_after_exit(p, &region, sv)
                                && p.blocks[region.x].insts.first().is_some_and(|xi| {
                                    xi.write(Reg::V(sv)).is_some() && xi.read(Reg::V(sv)).is_some()
                                })
                            {
                                reason = format!("masked_stack_v{sv}");
                            }
                        }
                    }
                    if reason == "other" {
                        // Replay `classify_field_loads_in` to report offending `global_load_dword`.
                        let br = body.as_ref().map(|b| &b.range);
                        let mut dummy_out: Vec<(u8, Meaning)> = vec![(hr, Meaning::Hit)];
                        let dr = BodyRange { c: (usize::MAX, 0), j: (usize::MAX, 0), blocks: vec![false; p.blocks.len()] };
                        let cr = br.unwrap_or(&dr);
                        for r in &live_s {
                            if let Reg::V(v) = *r && v != hr {
                                if is_reg_in_value_set(p, &region.w, cr, v, &tv.hit_kind) {
                                    dummy_out.push((v, Meaning::HitKind));
                                } else if is_reg_in_value_set(p, &region.w, cr, v, &tv.bary_i) {
                                    dummy_out.push((v, Meaning::BaryI));
                                } else if is_reg_in_value_set(p, &region.w, cr, v, &tv.bary_j) {
                                    dummy_out.push((v, Meaning::BaryJ));
                                } else if used_as_instance_ptr_after_exit(p, cfg, defs, &region, v) {
                                    dummy_out.push((v, Meaning::Instance));
                                }
                            }
                        }
                        let mut tv_vals = collect_body_ptr_values_for(p, &region.w, br, &dummy_out, Meaning::Hit);
                        let mut iv_vals = collect_body_ptr_values_for(p, &region.w, br, &dummy_out, Meaning::Instance);
                        let mut bv_vals = HashSet::new();
                        let out_insts: Vec<&Inst> = cfg.rpo.iter().filter(|&&b| !region.w[b]).flat_map(|&b| p.blocks[b].insts.iter()).collect();
                        if classify_field_loads_in(p, defs, &out_insts, &mut tv_vals, &mut iv_vals, &mut bv_vals, None, true, true).is_none() {
                            for &ins in &out_insts {
                                if ins.name().starts_with("global_load_dword") {
                                    let to = const_offset_from(p, defs, ins, &tv_vals);
                                    let io = const_offset_from(p, defs, ins, &iv_vals);
                                    let bo = const_offset_from(p, defs, ins, &bv_vals);
                                    if to.is_some() || io.is_some() || bo.is_some() {
                                        let o = to.or(io).or(bo).unwrap_or(-1);
                                        if !matches!(o, 0..=60 | 112) {
                                            reason = format!("load@{:#x}(t={to:?},i={io:?},b={bo:?})", ins.machine.offset);
                                            break;
                                        }
                                    }
                                }
                            }
                            if reason == "other" {
                                reason = "post_x_load_none".to_string();
                            }
                        }
                    }
                }
                detail.push(format!("post_x(body={},why={reason})", body.is_some()));
            }
            return format!(
                "rej_out(body={},live={},bad={},bw={body_why})",
                body.is_some(),
                live_s.len(),
                detail.join(",")
            );
        };
        let Some(_flags) = discover_flags_ssa(
            p,
            cfg,
            defs,
            &region,
            ray,
            &tv,
            body.as_ref(),
            hit_reg,
            lane_flags,
        ) else {
            return format!(
                "rej_flags(body={},lane_flags={lane_flags:?},bw={body_why})",
                body.is_some()
            );
        };
        "ok".to_string()
    }

    fn diagnose_body_failure(
        p: &Program,
        cfg: &Cfg,
        defs: &DefMap,
        region: &Region,
        tv: &TriValues,
    ) -> String {
        let mut notes: Vec<String> = Vec::new();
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
                if !matches!(
                    cmp.name(),
                    "v_cmp_eq_u32" | "v_cmp_eq_i32" | "v_cmp_ne_u32" | "v_cmp_ne_i32"
                ) {
                    continue;
                }
                let Fields::Valu(cv) = &cmp.fields else {
                    continue;
                };
                let val = match (&cv.src[0], &cv.src[1]) {
                    (&Operand::Vector { .. }, c) | (c, &Operand::Vector { .. }) => sites::constant(c),
                    _ => None,
                };
                let (Some(Reg::V(dst_reg)), Some(val)) = (sel.writes.first().map(|w| w.0), val) else {
                    continue;
                };
                let (&Operand::Vector { reg: r0, dwords: 1 }, &Operand::Vector { reg: r1, dwords: 1 }) =
                    (&sv.src[0], &sv.src[1])
                else {
                    continue;
                };
                let cand_reg = if r0 == dst_reg && r1 != dst_reg {
                    r1
                } else if r1 == dst_reg && r0 != dst_reg {
                    r0
                } else if val == u32::MAX || val == 0xFE {
                    r1
                } else {
                    continue;
                };
                let is_attr = sel.read(Reg::V(cand_reg)).is_some_and(|v| {
                    tv.t.contains(&v) || tv.hit_kind.contains(&v) || tv.bary_i.contains(&v) || tv.bary_j.contains(&v)
                });
                if is_attr {
                    continue;
                }
                let mut bad_reads = Vec::new();
                let mut dom = cfg.idom[jb];
                let mut steps = 0;
                while dom != usize::MAX && dom != jb && region.w[dom] && dom != region.e && steps < 6 {
                    steps += 1;
                    if let Some(blocks) = slice_multiblock_body(p, cfg, &region.w, dom, jb) {
                        let range = BodyRange {
                            c: (dom, 0),
                            j: (jb, ci),
                            blocks,
                        };
                        let wdefs = collect_defs_outside_body(p, &region.w, &range);
                        let exposed: Vec<Reg> = upward_exposed_reads(p, cfg, &range)
                            .into_iter()
                            .filter(|r| wdefs.contains(r))
                            .collect();
                        let binsts: Vec<&Inst> = cfg
                            .rpo
                            .iter()
                            .filter(|&&b| range.blocks[b])
                            .flat_map(|&b| {
                                let from = if b == dom { 0 } else { 0 };
                                let to = if b == jb { ci } else { p.blocks[b].insts.len() };
                                p.blocks[b].insts[from..to].iter()
                            })
                            .collect();
                        let mut miss = Vec::new();
                        for r in exposed {
                            let ok = match r {
                                Reg::V(v) => {
                                    v == cand_reg
                                        || is_entry_in_body_output(p, region, &range, (cb, ci), v)
                                        || is_reg_in_value_set(p, &region.w, &range, v, &tv.t)
                                        || is_reg_in_value_set(p, &region.w, &range, v, &tv.hit_kind)
                                        || is_reg_in_value_set(p, &region.w, &range, v, &tv.bary_i)
                                        || is_reg_in_value_set(p, &region.w, &range, v, &tv.bary_j)
                                        || (is_reg_in_value_set(p, &region.w, &range, v, &tv.rcp_denom)
                                            && used_only_as_facing_in_body(p, &binsts, v, &tv.rcp_denom))
                                        || is_instance_ptr_in_body_range(p, cfg, defs, &region.w, &range, v)
                                        || is_candidate_winding_in_body(
                                            p,
                                            defs,
                                            &region.w,
                                            &range,
                                            &binsts,
                                            v,
                                            &tv.hit_kind,
                                        )
                                }
                                Reg::S(s) if s < VCC => {
                                    is_scalar_winding_in_body(p, defs, &binsts, s, &tv.hit_kind)
                                        || is_scalar_instance_in_body(defs, &range, &binsts, s)
                                        || is_scalar_offset_in_body(p, cfg, &range, &binsts, s)
                                }
                                _ => false,
                            };
                            if !ok {
                                miss.push(format!("{r:?}"));
                            }
                        }
                        if miss.len() <= 4 {
                            bad_reads.push(format!("d{:#x}:miss={}", p.blocks[dom].offset, miss.join("+")));
                        }
                    }
                    let next = cfg.idom[dom];
                    if next == dom {
                        break;
                    }
                    dom = next;
                }
                if !bad_reads.is_empty() && notes.len() < 3 {
                    notes.push(format!("sel@{:#x}(c=v{cand_reg},k={val:#x}):[{}]", sel.machine.offset, bad_reads.join("|")));
                }
            }
        }
        if notes.is_empty() {
            "no_cand_sel".to_string()
        } else {
            notes.join(";")
        }
    }

    fn site_field_diffs(t: &Site, l: &Site) -> Vec<String> {
        let mut d = Vec::new();
        if l.bottom != t.bottom {
            d.push(format!("bottom({:?}!={:?})", l.bottom, t.bottom));
        }
        if l.ray != t.ray {
            d.push(format!("ray({:?}!={:?})", l.ray, t.ray));
        }
        if l.view != t.view {
            d.push(format!("view({:#x}!={:#x})", l.view, t.view));
        }
        if l.roots != t.roots {
            d.push(format!("roots({:x?}!={:x?})", l.roots, t.roots));
        }
        if l.flags != t.flags {
            d.push(format!("flags({:#x}!={:#x})", l.flags, t.flags));
        }
        if l.lane_flags != t.lane_flags {
            d.push(format!("lane_flags({:?}!={:?})", l.lane_flags, t.lane_flags));
        }
        if l.mask != t.mask {
            d.push(format!("mask({:#x}!={:#x})", l.mask, t.mask));
        }
        if !tmin_eq(l.tmin, t.tmin) {
            d.push(format!("tmin({:?}!={:?})", l.tmin, t.tmin));
        }
        if sorted_outputs(l.outputs) != sorted_outputs(t.outputs) {
            d.push(format!("out({:?}!={:?})", sorted_outputs(l.outputs), sorted_outputs(t.outputs)));
        }
        let body_ok = match (&t.body, &l.body) {
            (None, None) => true,
            (Some(tb), Some(lb)) => {
                tb.c == lb.c
                    && tb.j == lb.j
                    && tb.decision == lb.decision
                    && tb.commit == lb.commit
                    && sorted_outputs(tb.candidates) == sorted_outputs(lb.candidates)
                    && tb.loads == lb.loads
                    && sorted_outputs(tb.scalars) == sorted_outputs(lb.scalars)
            }
            _ => false,
        };
        if !body_ok {
            d.push(format!("body({:?}!={:?})", l.body, t.body));
        }
        if l.loads != t.loads {
            d.push(format!("loads({:?}!={:?})", l.loads, t.loads));
        }
        if l.group != t.group {
            d.push(format!("group({:?}!={:?})", l.group, t.group));
        }
        d
    }

    fn dump_walk_ir(p: &Program, region: &Region, label: &str) {
        eprintln!(
            "  DUMP {label}: E={:#x} X={:#x} test={:#x} bottom={:?} blocks={}",
            p.blocks[region.e].offset,
            p.blocks[region.x].offset,
            p.blocks[region.test.0].insts[region.test.1].machine.offset,
            region
                .bottom
                .map(|(b, i)| format!("{:#x}", p.blocks[b].insts[i].machine.offset)),
            region.w.iter().filter(|&&b| b).count(),
        );
        for (b, blk) in p.blocks.iter().enumerate() {
            if !region.w[b] {
                continue;
            }
            eprintln!("    BB#{b} @{:#x} preds={:?} exit={:?}", blk.offset, blk.preds, blk.exit);
            for ph in &blk.phis {
                eprintln!("      phi {:?} = {:?} <- {:?}", ph.reg, ph.value, ph.args);
            }
            for ins in &blk.insts {
                eprintln!(
                    "      {:#06x}: {} {:?} reads={:?} writes={:?}",
                    ins.machine.offset,
                    ins.name(),
                    ins.fields,
                    ins.reads,
                    ins.writes
                );
            }
        }
    }

    #[test]
    fn verify_retail_bvh_lift_corpus() {
        let Ok(dir) = std::env::var("LARP_VERIFY_BVH_CORPUS_DIR") else {
            return;
        };
        let only = std::env::var("LARP_VERIFY_BVH_ONLY").ok();
        let dump_filter = std::env::var("LARP_DUMP_BVH_SITE").ok();
        let verbose = std::env::var("LARP_VERIFY_BVH_VERBOSE").is_ok();

        let mut table_by_hash: HashMap<u64, Vec<&'static Site>> = HashMap::new();
        for n in 0..sites::sites_listed() {
            if let (Some((h, _, _, _)), Some(s)) = (sites::counter_site(n), sites::site(n as u32)) {
                table_by_hash.entry(h).or_default().push(s);
            }
        }

        if let Ok(catalog_path) = std::env::var("LARP_VERIFY_BVH_CATALOG") {
            let _ = std::fs::create_dir_all(&dir);
            let mut need: HashSet<u64> = table_by_hash
                .keys()
                .copied()
                .filter(|h| !std::path::Path::new(&dir).join(format!("{h:016x}.bin")).exists())
                .collect();
            if !need.is_empty() {
                let bytes = std::fs::read(&catalog_path).expect("read LARP_VERIFY_BVH_CATALOG");
                let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
                let mut extracted = 0usize;
                while let Some((len, tail)) = rest.split_first_chunk::<4>() {
                    let n = u32::from_le_bytes(*len) as usize;
                    let Some((c_bytes, tail)) = tail.split_at_checked(n) else {
                        break;
                    };
                    if let Ok(c) = crate::dxbc::Container::parse(c_bytes) {
                        let h = super::super::by_hash::hash(&c);
                        if need.remove(&h) {
                            let out_path = std::path::Path::new(&dir).join(format!("{h:016x}.bin"));
                            std::fs::write(out_path, c_bytes).expect("write extracted rt bin");
                            extracted += 1;
                            if need.is_empty() {
                                break;
                            }
                        }
                    }
                    rest = tail;
                }
                eprintln!(
                    "EXTRACTED {extracted} retail RT shader(s) from {catalog_path}; missing={}",
                    need.len()
                );
            }
        }

        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .expect("read LARP_VERIFY_BVH_CORPUS_DIR")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "bin"))
            .collect();
        entries.sort();

        let before = lift_stats();
        let mut total_shaders = 0usize;
        let mut shaders_with_lifts = 0usize;
        let mut total_table_sites = 0usize;
        let mut total_lifted = 0usize;
        let mut total_region_match = 0usize;
        let mut total_exact = 0usize;
        let mut total_mismatch = 0usize;
        let mut semantic_diff = 0usize;
        let mut rej_hist: HashMap<String, usize> = HashMap::new();
        let mut verify_fail = 0usize;

        for path in entries {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            if let Some(ref f) = only
                && !f.split(',').any(|x| name.starts_with(x.trim()))
            {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read bin");
            let c = crate::dxbc::Container::parse(&bytes).expect("parse dxbc");
            let mut native = crate::emit::translated_program(&c).expect("native");
            crate::emit::postfx::apply(&mut native);
            let p = crate::spill::build(&native).expect("spill");
            let hash = super::super::by_hash::hash(&c);
            let Some(t_sites) = table_by_hash.get(&hash) else {
                eprintln!("SKIP {name} (not in table, hash={hash:016x})");
                continue;
            };
            total_shaders += 1;
            total_table_sites += t_sites.len();
            let st = crate::structure::structure_rt_sites(&p)
                .or_else(|_| crate::structure::structure(&p))
                .expect("structure");
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st))
                .unwrap_or_default();
            let cfg = Cfg::build(&p);
            let defs = DefMap::build(&p);

            let mut lifted = discover_lifted_sites(&p, &st, &res);
            apply_opaque_safe_flag_overrides(hash, &mut lifted);
            if !lifted.is_empty() {
                shaders_with_lifts += 1;
            }
            total_lifted += lifted.len();

            let mut shader_reasons: Vec<String> = Vec::new();
            let mut shader_diffs: Vec<String> = Vec::new();
            for (k, t) in t_sites.iter().enumerate() {
                let test_pos = p.blocks.iter().enumerate().find_map(|(b, blk)| {
                    blk.insts
                        .iter()
                        .enumerate()
                        .find(|(_, i)| i.machine.offset == t.test)
                        .map(|(i, _)| (b, i))
                });
                if let Some(l) = lifted
                    .iter()
                    .find(|l| l.site.entry == t.entry && l.site.exit == t.exit && l.site.test == t.test)
                {
                    total_region_match += 1;
                    let diffs = site_field_diffs(t, &l.site);
                    if diffs.is_empty() {
                        total_exact += 1;
                    } else {
                        total_mismatch += 1;
                        let body_sem_ok = match (&t.body, &l.site.body) {
                            (None, None) => true,
                            (Some(tb), Some(lb)) => {
                                tb.j == lb.j
                                    && tb.decision == lb.decision
                                    && tb.commit == lb.commit
                                    && tb.loads == lb.loads
                                    && sorted_outputs(tb.scalars) == sorted_outputs(lb.scalars)
                            }
                            _ => false,
                        };
                        let t_grp: Vec<(usize, usize, usize)> = {
                            let mut g: Vec<_> = t
                                .group
                                .iter()
                                .filter_map(|&idx| t_sites.get(idx).map(|s| (s.entry, s.exit, s.test)))
                                .collect();
                            g.sort_unstable();
                            g
                        };
                        let l_grp: Vec<(usize, usize, usize)> = {
                            let mut g: Vec<_> = l
                                .site
                                .group
                                .iter()
                                .filter_map(|&idx| {
                                    lifted
                                        .get(idx)
                                        .map(|s| (s.site.entry, s.site.exit, s.site.test))
                                })
                                .collect();
                            g.sort_unstable();
                            g
                        };
                        let t_out = sorted_outputs(t.outputs);
                        let l_out = sorted_outputs(l.site.outputs);
                        let out_subset = l_out.iter().all(|o| t_out.contains(o));
                        // A group shares one set of committed field registers; placing shared
                        // post-join loads on the first vs last member of the group is equivalent
                        // as long as the union of `(offset, Field)` loads across the group is exact.
                        let loads_ok = if l.site.loads == t.loads {
                            true
                        } else if !t.group.is_empty() && t_grp == l_grp {
                            let mut tl: Vec<(usize, Field)> = t.loads.to_vec();
                            for &idx in t.group {
                                if let Some(ps) = t_sites.get(idx) {
                                    tl.extend_from_slice(ps.loads);
                                }
                            }
                            tl.sort_unstable_by_key(|&(o, _)| o);
                            tl.dedup();
                            let mut ll: Vec<(usize, Field)> = l.site.loads.to_vec();
                            for &idx in l.site.group {
                                if let Some(ps) = lifted.get(idx) {
                                    ll.extend_from_slice(ps.site.loads);
                                }
                            }
                            ll.sort_unstable_by_key(|&(o, _)| o);
                            ll.dedup();
                            tl == ll
                        } else {
                            false
                        };
                        if l.site.bottom != t.bottom
                            || l.site.ray != t.ray
                            || l.site.view != t.view
                            || l.site.roots != t.roots
                            || l.site.flags != t.flags
                            || l.site.lane_flags != t.lane_flags
                            || l.site.mask != t.mask
                            || !tmin_eq(l.site.tmin, t.tmin)
                            || !loads_ok
                            || !body_sem_ok
                            || t_grp != l_grp
                            || !out_subset
                        {
                            semantic_diff += 1;
                            eprintln!("  SEMANTIC_DIFF {name}:s{k}: {}", diffs.join(", "));
                        }
                        if l.site.roots != t.roots {
                            for &ro in t.roots {
                                if let Some(ins) = p.blocks.iter().flat_map(|b| b.insts.iter()).find(|i| i.machine.offset == ro) {
                                    eprintln!("  ROOT_INST {name}:s{k} @{ro:#x}: {} {:?} reads={:?}", ins.name(), ins.fields, ins.reads);
                                    let mut vis = HashSet::new();
                                    let mut q: Vec<(Value, u32)> = ins.reads.iter().map(|&(_, v)| (v, 0)).collect();
                                    while let Some((v, d)) = q.pop() {
                                        if d > 4 || !vis.insert(v) {
                                            continue;
                                        }
                                        if let Some(&(db, di)) = defs.inst.get(&v) {
                                            let dins = &p.blocks[db].insts[di];
                                            eprintln!("    def d={d} @{:#x}: {} {:?} reads={:?}", dins.machine.offset, dins.name(), dins.fields, dins.reads);
                                            for &(_, rv) in &dins.reads {
                                                q.push((rv, d + 1));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        shader_diffs.push(format!("s{k}: {}", diffs.join(", ")));
                    }
                } else if let Some(tp) = test_pos {
                    let reason = diagnose_one_site(&p, &res, &cfg, &defs, tp);
                    let final_reason = if reason == "ok" {
                        if let Some(r) = discover_region(&p, &cfg, tp) {
                            if r.e != t.entry || r.x != t.exit {
                                let re_off = p.blocks[r.e].offset;
                                let rx_off = p.blocks[r.x].offset;
                                if re_off != t.entry || rx_off != t.exit {
                                    format!("region_diff(E:{re_off:#x}!={:#x},X:{rx_off:#x}!={:#x})", t.entry, t.exit)
                                } else {
                                    "post_filter(heap_or_overlap)".to_string()
                                }
                            } else {
                                "post_filter(heap_or_overlap)".to_string()
                            }
                        } else {
                            "post_filter".to_string()
                        }
                    } else {
                        reason
                    };
                    *rej_hist.entry(final_reason.clone()).or_default() += 1;
                    shader_reasons.push(format!("s{k}={final_reason}"));
                } else {
                    *rej_hist.entry("missing_test".to_string()).or_default() += 1;
                    shader_reasons.push(format!("s{k}=missing_test"));
                }

                if let Some(ref df) = dump_filter
                    && df.split(',').any(|x| {
                        let pat = format!("{name}:s{k}");
                        x.trim() == name || x.trim() == pat || name.starts_with(x.trim())
                    })
                    && let Some(tp) = test_pos
                {
                    if let Some(reg) = discover_region(&p, &cfg, tp) {
                        dump_walk_ir(&p, &reg, &format!("{name}:s{k}"));
                    } else {
                        eprintln!("  DUMP {name}:s{k}: no region discovered for test {:#x}", t.test);
                    }
                }
            }

            if !lifted.is_empty() {
                let v_before = lift_stats().reject_verify;
                with_lift_mode(LiftMode::All, || {
                    let _ = sites::plan(hash, &native, &p);
                });
                if lift_stats().reject_verify > v_before {
                    verify_fail += lifted.len();
                    eprintln!("VERIFY_FAIL {name} (lifted={})", lifted.len());
                }
            }

            if let Ok(off_str) = std::env::var("LARP_DUMP_OFFSETS") {
                let wants: Vec<usize> = off_str
                    .split(',')
                    .filter_map(|s| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
                    .collect();
                for (b, blk) in p.blocks.iter().enumerate() {
                    if blk.insts.iter().any(|i| wants.contains(&i.machine.offset)) {
                        eprintln!("  DUMP_BLK {name} BB#{b} @{:#x} preds={:?} exit={:?}", blk.offset, blk.preds, blk.exit);
                        for ph in &blk.phis {
                            eprintln!("    phi {:?} = {:?} <- {:?}", ph.reg, ph.value, ph.args);
                        }
                        for ins in &blk.insts {
                            eprintln!(
                                "    {:#06x}: {} {:?} reads={:?} writes={:?}",
                                ins.machine.offset,
                                ins.name(),
                                ins.fields,
                                ins.reads,
                                ins.writes
                            );
                        }
                    }
                }
            }

            if verbose || !shader_diffs.is_empty() || !lifted.is_empty() {
                eprintln!(
                    "CORPUS {name}: table={} lifted={} reasons=[{}] diffs=[{}]",
                    t_sites.len(),
                    lifted.len(),
                    shader_reasons.join(" "),
                    shader_diffs.join(" | "),
                );
            }
        }

        let after = lift_stats();
        let mut hist_sorted: Vec<_> = rej_hist.into_iter().collect();
        hist_sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        eprintln!(
            "=== BVH_LIFT CORPUS SUMMARY: shaders={total_shaders} with_lifts={shaders_with_lifts} table_sites={total_table_sites} lifted={total_lifted} region_match={total_region_match} exact={total_exact} verified_mismatch={total_mismatch} semantic_diff={semantic_diff} verify_fail={verify_fail} ==="
        );
        eprintln!("  per-site diag hist: {:?}", hist_sorted);
        eprintln!(
            "  stat deltas: lifted={} rej={} (reg={} ray={} view={} roots={} tmin={} mask={} out={} flags={} heap_only={} verify={})",
            after.lifted - before.lifted,
            after.rejected - before.rejected,
            after.reject_region - before.reject_region,
            after.reject_ray - before.reject_ray,
            after.reject_view - before.reject_view,
            after.reject_roots - before.reject_roots,
            after.reject_tmin - before.reject_tmin,
            after.reject_mask - before.reject_mask,
            after.reject_outputs - before.reject_outputs,
            after.reject_flags - before.reject_flags,
            after.reject_heap_view_only - before.reject_heap_view_only,
            after.reject_verify - before.reject_verify,
        );
        assert_eq!(total_lifted, total_table_sites, "all retail sites must lift!");
        assert_eq!(total_region_match, total_table_sites, "all retail regions must match!");
        assert_eq!(semantic_diff, 0, "semantic_diff must be 0 across retail corpus!");
        assert_eq!(verify_fail, 0, "verify_fail must be 0 across retail corpus!");
    }
}
