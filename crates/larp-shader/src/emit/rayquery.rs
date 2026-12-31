//! The synthetic instructions of [`super::super::sites`](crate::emit::sites) as inline DXIL ray queries
//! (`AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`), and the counting
//! of the sites with a candidate body (diagnostics builds).
//!
//! 64-site extensions (`HEAP_VIEW`, `RAY_SGPR`, `MASK_SGPR`, `lane_flags`, `Meaning::{Facing,
//! Offset, Stack}`, `Body::scalars`, and `PoolQuery` extended matrix/triangle-corner fields)
//! ported from `57-larp-more-better` v0.8.1 / `larp-frontier` (`GPL-3.0-or-later`), keeping
//! ButterCream's `WL-D1` `+Inf` `TMax` clamp, `V7-A3` hit-guarded getters,
//! `LARP_RQ_PROCEED_CAP`, shared opaque RQ handle, `bvh_lift` dynamic SSA, and `NM-0c` synthetic misses.
//!
//! The query of a site without a candidate body, under the instruction's lane guard:
//!
//! ```text
//! ray valid (no NaN among t min, t max, origin, direction; max(t min, 0) <= t max; heap RTAS valid):
//!     q = AllocateRayQuery(flags); TraceRayInline(q, structure, flags | lane flags, mask, ray)
//!     while Proceed(q) {}      (triangles only, all opaque: no candidate to look at)
//!     hit = CommittedStatus(q) == triangle
//!     t = CommittedRayT(q)    (when an output gives it)
//!     (extended fields: committed front face, barycentrics, field registers, object-to-world
//!     matrix, and triangle corners from the host's position pool or stand-in orthonormal basis)
//! else: a miss
//! ```
//!
//! A site with a candidate body is a loop the program's own control flow makes
//! ([`sites`]' substitution); each synthetic instruction of it does one step, under its
//! lane guard:
//!
//! ```text
//! E (Trace):          q = AllocateRayQuery(flags); traced = guard and ray valid;
//!                     where traced: TraceRayInline(q, ...)
//! P (Proceed):        flag = traced and Proceed(q)        (in every lane, capped)
//! P' (Candidate):     candidate registers and fields from q's candidate getters -> C
//! J (Commit):         where the decision register holds a commit value:
//!                     CommitNonOpaqueTriangleHit(q)        -> P
//! X' (Committed):     outputs and committed fields from q's committed getters, the
//!                     outputs' values at E where it missed -> X
//! ```

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::sites::{
    self, CULL_BACK_FACING_TRIANGLES, CULL_FRONT_FACING_TRIANGLES, DynamicSsa, Kind, Meaning,
    RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT,
    SITE_SAMPLES, SsaU32, Synthetic, Tmin, USER_RTAS,
};
use super::{Attr, Bin, Cast, Inst, Lower, Reg, Rmw, Term, V, Why, pred};
use crate::native::RootType;

/// Always-on Stage 0 `AtomicU64` counters for `W18D-5` `HitOrigin` / `CommittedHitSentinel`
/// phi propagation, dynamic SSA `tmin` lowering, `NS3-5.1` pure-HW `FORCE_OPAQUE`
/// backface-split lowering (1-trace-first + 2-trace fallback), `AllocateRayQuery` static
/// handle coalescing, branchless `Proceed()` steps, and deferred extended-field getters.
static STAT_RAYQUERY_PHI_HIT_ORIGIN: AtomicU64 = AtomicU64::new(0);
static STAT_RAYQUERY_DYNAMIC_TMIN: AtomicU64 = AtomicU64::new(0);
static STAT_RAYQUERY_BACKFACE_SPLIT: AtomicU64 = AtomicU64::new(0);
static STAT_RAYQUERY_BACKFACE_1TRACE: AtomicU64 = AtomicU64::new(0);
static STAT_RAYQUERY_COALESCE_STATIC: AtomicU64 = AtomicU64::new(0);
static STAT_RAYQUERY_BRANCHLESS_PROCEED: AtomicU64 = AtomicU64::new(0);
static STAT_RAYQUERY_EXT_DEFER: AtomicU64 = AtomicU64::new(0);

/// Returns cumulative `HitOrigin` / `CommittedHitSentinel` merge phis emitted by `rayquery`.
#[allow(dead_code)]
pub fn rayquery_phi_hit_origin_count() -> u64 {
    STAT_RAYQUERY_PHI_HIT_ORIGIN.load(Ordering::Relaxed)
}

/// Returns cumulative dynamic SSA `tmin` operands lowered by `rayquery`.
#[allow(dead_code)]
pub fn rayquery_dynamic_tmin_count() -> u64 {
    STAT_RAYQUERY_DYNAMIC_TMIN.load(Ordering::Relaxed)
}

/// Returns cumulative `FORCE_NON_OPAQUE` `Commit::Ne(0xfe)` sites lowered via the
/// pure-HW `FORCE_OPAQUE` backface split (`LARP_RQ_BACKFACE_SPLIT`).
#[allow(dead_code)]
pub fn rayquery_backface_split_count() -> u64 {
    STAT_RAYQUERY_BACKFACE_SPLIT.load(Ordering::Relaxed)
}

/// Returns cumulative backface-split sites lowered with 1-trace-first no-cull `FORCE_OPAQUE`
/// traversal (`LARP_RQ_BACKFACE_1TRACE`, eliminating the second trace on misses & back-face hits).
#[allow(dead_code)]
pub fn rayquery_backface_1trace_count() -> u64 {
    STAT_RAYQUERY_BACKFACE_1TRACE.load(Ordering::Relaxed)
}

/// Returns cumulative `AllocateRayQuery` calls whose non-structural static flags were moved
/// to `TraceRayInline` so sequential sites coalesce onto shared handles (`LARP_RQ_COALESCE_STATIC`).
#[allow(dead_code)]
pub fn rayquery_coalesce_static_count() -> u64 {
    STAT_RAYQUERY_COALESCE_STATIC.load(Ordering::Relaxed)
}

/// Returns cumulative non-counted `ray_proceed` steps emitted without a separate `candidate` block.
#[allow(dead_code)]
pub fn rayquery_branchless_proceed_count() -> u64 {
    STAT_RAYQUERY_BRANCHLESS_PROCEED.load(Ordering::Relaxed)
}

/// Returns cumulative extended-field sites whose non-pool getters & `ObjectToWorld` matrix
/// were deferred after `PoolQuery::pool_triangle_positions` to cut live VGPR pressure.
#[allow(dead_code)]
pub fn rayquery_ext_defer_count() -> u64 {
    STAT_RAYQUERY_EXT_DEFER.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static TEST_RQ_BACKFACE_SPLIT: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_RQ_BACKFACE_1TRACE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_RQ_COALESCE_STATIC: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `LARP_RQ_BACKFACE_SPLIT` (default ON; `=0|off|false|no` burn-in kill-switch):
/// splits structurally eligible `FORCE_NON_OPAQUE` `Commit::Ne(0xfe)` sites (empty loads,
/// single-block body) into pure-HW `FORCE_OPAQUE` trace(s), falling back to `FORCE_NON_OPAQUE`
/// only if a `TRIANGLE_CULL_DISABLE` instance slips past face culling.
fn rq_backface_split_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RQ_BACKFACE_SPLIT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_RQ_BACKFACE_SPLIT")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// `LARP_RQ_BACKFACE_1TRACE` (default ON; `=0|off|false|no` burn-in kill-switch):
/// runs a single no-cull `FORCE_OPAQUE` trace first on eligible `Commit::Ne(0xfe)` sites,
/// finishing in 1 trace on misses and back-face-first hits (`99.8%+` of `f22a76fc` Sites 4 & 5)
/// and reusing the same `FORCE_OPAQUE` handle for a second `CULL_FRONT_FACING` trace only when
/// Query 1 hits a front face. `=0` reverts to the legacy 2-trace `CULL_FRONT` + `CULL_BACK` path.
fn rq_backface_1trace_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RQ_BACKFACE_1TRACE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_RQ_BACKFACE_1TRACE")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// `LARP_RQ_COALESCE_STATIC` (default ON; `=0|off|false|no` burn-in kill-switch):
/// keeps structural static flags (`FORCE_OPAQUE`, `ACCEPT_FIRST_HIT`, `SKIP_PROCEDURAL`) on
/// `AllocateRayQuery` while passing dynamic TTU flags (`CULL_*` on NVIDIA, `FORCE_NON_OPAQUE`
/// on `BackfaceSplit` rare fallback and NVIDIA) through `TraceRayInline`, letting `opt.rs`
/// coalesce sequential `RayQuery` handles and cut live handle pressure across `Proceed()`.
fn rq_coalesce_static_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RQ_COALESCE_STATIC.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_RQ_COALESCE_STATIC")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Computes `AllocateRayQuery(constRayFlags)` while preserving all full flags on `TraceRayInline`.
/// Always retains `FORCE_OPAQUE` (`0x1`), `ACCEPT_FIRST_HIT_AND_END_SEARCH` (`0x4`), and
/// `SKIP_PROCEDURAL_PRIMITIVES` (`0x200`).
fn alloc_ray_flags(flags: u32, skip_proc: bool, strip_non_opaque_all_vendors: bool) -> u32 {
    let base = ray_flags(flags, skip_proc);
    if !rq_coalesce_static_enabled() {
        return base;
    }
    let mut out = base;
    if strip_non_opaque_all_vendors {
        out &= !sites::FORCE_NON_OPAQUE;
    }
    if super::host_nvidia() {
        out &= !(CULL_BACK_FACING_TRIANGLES
            | CULL_FRONT_FACING_TRIANGLES
            | sites::FORCE_NON_OPAQUE);
    }
    if out != base {
        STAT_RAYQUERY_COALESCE_STATIC.fetch_add(1, Ordering::Relaxed);
    }
    out
}

/// Structural eligibility predicate for the pure-HW 2-trace `FORCE_OPAQUE` backface split
/// (no hash hardcoding).
fn is_backface_split_eligible(site: &sites::Site, dyn_ssa: Option<DynamicSsa>) -> bool {
    if !rq_backface_split_enabled() || sites::counted() {
        return false;
    }
    let Some(body) = site.body.as_ref() else {
        return false;
    };
    let flags_static = dyn_ssa.map_or(site.flags, |d| d.flags_static);
    let has_dyn_flags = dyn_ssa.is_some_and(|d| matches!(d.flags, SsaU32::Reg(_)));
    flags_static == sites::FORCE_NON_OPAQUE
        && !has_dyn_flags
        && site.lane_flags.is_none()
        && matches!(body.commit, sites::Commit::Ne(0xfe))
        && site.group.is_empty()
        && site.loads.is_empty()
        && !site.extended_fields()
        && site
            .outputs
            .iter()
            .all(|&(_, m)| matches!(m, Meaning::Hit | Meaning::CommittedTOrEntry | Meaning::Zero))
        && body.loads.is_empty()
        && body.scalars.iter().all(|&(_, m)| m == Meaning::Zero)
        && body.candidates.iter().all(|&(_, m)| {
            matches!(
                m,
                Meaning::T
                    | Meaning::HitKind
                    | Meaning::Facing
                    | Meaning::Zero
                    | Meaning::Hit
                    | Meaning::Instance
            )
        })
        && body.j > body.c
        && body.j - body.c <= 64
}

/// `proceed_count` sentinel values marking fast-path single-shot candidate replay for
/// [`BackfaceSplit`]: `FIRST` runs the candidate body once on the nearest front face;
/// `DONE` terminates the loop on the subsequent `Kind::Proceed` step.
const BACKFACE_SPLIT_SENTINEL_FIRST: u32 = 0x8000_0000;
const BACKFACE_SPLIT_SENTINEL_DONE: u32 = 0x8000_0001;

/// `LARP_SUN_LEAF_ALPHA` (default ON; `=0|off|false|no` burn-in kill-switch):
/// emits native DXIL parity with `shaders/replace/sun_leaf_alpha.hlsli` for the 20
/// `RTShadowTrace32*` sun-shadow shaders (`emit_sun_alpha_commits()`).
fn sun_leaf_alpha_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_SUN_LEAF_ALPHA")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Sentinel encoding for "miss / no committed hit" across loop & merge phis (`W18D-5`).
const COMMITTED_HIT_SENTINEL: u32 = 0;
/// Marker encoding for a proven `COMMITTED_TRIANGLE_HIT` across loop & merge phis (`W18D-5`).
const COMMITTED_HIT_VALUE: u32 = 1;

/// Symbolic origin set identifying which ray-query site(s) produced a committed hit across
/// loop and merge phis (`W18D-5`, clean-room after `L1-pengvin` `stenvro` `4c3fc095`/`7f1493f1`,
/// `GPL-3.0-or-later`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub(super) enum HitOrigin {
    None,
    Single(u32),
    Multi(BTreeSet<u32>),
}

impl HitOrigin {
    #[allow(dead_code)]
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
}

/// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`): all BLASes built by
/// `larp-gpu::rt` contain triangle geometry only (no procedural AABBs), so
/// setting this static flag lets the GPU driver/RT cores take the hardware
/// triangle-only traversal fast path.
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
/// `D3D12_RAY_FLAG_CULL_NON_OPAQUE` (`0x80`): culls all non-opaque primitives in hardware.
const CULL_NON_OPAQUE: u32 = 0x80;
/// Ray-flag mask guaranteeing hardware `Proceed()` never yields a non-opaque triangle candidate
/// (`RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_NON_OPAQUE`).
const ALL_OPAQUE_RAY_FLAGS: u32 = sites::FORCE_OPAQUE | CULL_NON_OPAQUE;

/// Static classification of whether a ray query's flags guarantee `(rflags & 0x81) != 0`
/// (`66-native-runtime-amd 3d7a1a55`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StaticAllOpaque {
    /// Provably all-opaque (`CULL_NON_OPAQUE` set, or `FORCE_OPAQUE` set with `FORCE_NON_OPAQUE`
    /// clear and no dynamic flag override).
    Always,
    /// Provably never guaranteed all-opaque from known flag bits.
    Never,
    /// Runtime-dependent ray flags (`dyn_flags` or `lane_flags`): branch on `(rflags & 0x81) != 0`.
    Dynamic,
}

fn classify_all_opaque(
    raw_flags: u32,
    has_dyn_flags: bool,
    has_lane_flags: bool,
) -> StaticAllOpaque {
    let dynamic = has_dyn_flags || has_lane_flags;
    if (raw_flags & CULL_NON_OPAQUE) != 0
        || ((raw_flags & sites::FORCE_OPAQUE) != 0
            && (raw_flags & sites::FORCE_NON_OPAQUE) == 0
            && !dynamic)
    {
        StaticAllOpaque::Always
    } else if !dynamic {
        StaticAllOpaque::Never
    } else {
        StaticAllOpaque::Dynamic
    }
}

/// Keeps `IndirectionTable` active whenever `indirection_table_enabled()` is on and either
/// direct SM 6.6 bindless is off OR `view_title_limit()` is below `VIRTUAL_VIEWS_MAX`
/// (e.g. `770,622` on 1M-capped NVIDIA GPUs, matching `lower.rs:22353`).
fn use_indirection_table(indirection_on: bool, direct_sm66: bool, title_limit: u32) -> bool {
    indirection_on
        && (!direct_sm66
            || (title_limit > 0 && title_limit < crate::emit::shader::VIRTUAL_VIEWS_MAX))
}

/// Resolves a virtual view-heap slot through `IndirectionTable` when
/// [`use_indirection_table`] applies (capped heaps under `LARP_DIRECT_SM66_BINDLESS=1`
/// or legacy mode with `IndirectionTable` enabled), clamping to `title_limit` when non-zero.
fn emit_sun_indirection_or_clamp(
    s: &mut crate::emit::shader::Shader,
    block: usize,
    idx: V,
    indirection_on: bool,
    direct_sm66: bool,
    title_limit: u32,
) -> V {
    let i32t = s.t.i32;
    if use_indirection_table(indirection_on, direct_sm66, title_limit) {
        let vmax = s.m.i32(crate::emit::shader::VIRTUAL_VIEWS_MAX);
        let virt = s.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[idx, vmax]);
        let two = s.m.i32(2);
        let byte = s.m.bin(block, Bin::Shl, virt, two);
        let h = s.indirection_table_handle();
        let iu = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let ret = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let r = s.op(
            block,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let phys = s.m.extract(block, r, 0);
        match title_limit {
            0 => phys,
            limit => {
                let end = s.m.i32(limit);
                s.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[phys, end])
            }
        }
    } else {
        match title_limit {
            0 => idx,
            limit => {
                let end = s.m.i32(limit);
                s.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[idx, end])
            }
        }
    }
}

/// Iteration cap for per-candidate `Proceed` loops (matches `larp-more-better` v0.8.1).
const RAY_QUERY_CANDIDATE_CAP: u32 = 4095;

/// Triangle corner mapping for `sites::Field::TriangleVertex` elements 0, 3, 6
/// (title corner order 0x09: first corner at element 3, second at 0, third at 6).
const CORNERS: [usize; 3] = [1, 0, 2];

/// Only compute shaders carry the `u127, space99` NVAPI extension descriptor table
/// (`larp-gpu` `pipeline/host.rs`), so gate `op98` emission strictly to compute shaders.
#[inline]
fn use_nvapi_op98(s: &crate::emit::shader::Shader) -> bool {
    sites::nvapi_op98()
        && !s.pixel
        && s.mesh.is_none()
        && s.geometry.is_none()
        && s.threads.is_some()
}

fn ray_flags(flags: u32, skip_procedural: bool) -> u32 {
    if skip_procedural {
        flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES
    } else {
        flags & !RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES
    }
}

/// Iteration cap on opaque `RayQuery::Proceed` loops (`S4`, ReVIctory):
/// `LARP_RQ_PROCEED_CAP` (default `512`; `0` = uncapped).
fn rq_proceed_cap() -> u32 {
    static CAP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("LARP_RQ_PROCEED_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(512)
    })
}

/// What [`Lower::ray_query`] gives.
struct Traced {
    /// Whether it hit (false in lanes it does not run).
    hit: V,
    /// `W18D-5` `CommittedHitSentinel` phi (`COMMITTED_HIT_VALUE` on hit,
    /// `COMMITTED_HIT_SENTINEL` on miss/untraced).
    sentinel: V,
    /// The committed t (0 where it did not hit), when the site gives it.
    t: Option<V>,
    /// Extended fields (`sites::Site::extended_fields`): committed front face, barycentrics,
    /// and committed field registers in `sites::Field::slot` order (false / 0 where missed).
    front: Option<V>,
    bary: Option<[V; 2]>,
    committed: Vec<V>,
}

enum RayTarget {
    Root(V),
    Heap(V),
}

impl RayTarget {
    fn handle(self, shader: &mut crate::emit::shader::Shader, block: usize) -> V {
        match self {
            Self::Root(handle) => handle,
            Self::Heap(index) => shader.rtas_heap_handle(block, index),
        }
    }
}

/// A site's structure and ray ([`Lower::site_ray`]).
struct Ray {
    target: RayTarget,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
    clamp_tmin: bool,
    /// As dwords: origin, direction, t min, t max.
    ray: [V; 8],
    /// For `HEAP_VIEW`: whether the slot holds a host ray-tracing structure below `TITLE_LIMIT`.
    in_heap: Option<V>,
}

/// Pure-HW `FORCE_OPAQUE` split state captured at `E` (`Kind::Trace`) and
/// dominated through `head` / `cand` / `commit` / `out`.
#[derive(Clone, Copy)]
struct BackfaceSplit {
    /// `i1`: true on untraced lanes and pure-HW fast-path lanes; false strictly when
    /// `fb_blk` traced `rq_fb` due to a `TRIANGLE_CULL_DISABLE` mismatch.
    fast: V,
    /// `i1`: nearest back-face hit flag (valid when `fast` is true; false when untraced).
    fast_back_hit: V,
    /// `f32`: nearest back-face committed `t` (`0.0` when missed or untraced).
    fast_back_t: V,
    /// `i32` bits: nearest front-face committed `t` (`0` when missed or untraced).
    fast_front_t: V,
}

/// The query of a site with a candidate body, from its trace at E to its committed hit at
/// X' ([`Kind::Trace`]).
pub(super) struct OpenQuery {
    rq: V,
    /// Whether the lane traced (in E's guard, with a valid ray).
    traced: V,
    /// The ray as traced, as dwords: origin, direction, t min, t max.
    ray: [V; 8],
    /// `W18D-5` symbolic origin of this query's committed hits across candidate-loop phis.
    hit_origin: HitOrigin,
    /// `WorldRayOrigin` float components captured at `E` for phi propagation.
    world_origin: [V; 3],
    /// `CommittedHitSentinel` value propagated across `E -> P -> X'` (`0` until hit committed).
    committed_sentinel: V,
    /// Present when lowered via the pure-HW 2-trace `FORCE_OPAQUE` backface split.
    backface_split: Option<BackfaceSplit>,
}

impl<'a> Lower<'a> {
    /// A synthetic instruction of [`sites`].
    pub(super) fn synthetic(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
        if sites::host_no_rt() {
            return self.synthetic_missed(inst, b, i, s, site);
        }
        match s.kind {
            Kind::Init => {
                let zero = self.s.m.i32(0);
                for r in s.spares() {
                    self.write_placed(inst, r, zero, None);
                }
                Ok(())
            }
            Kind::Query => {
                if super::super::by_hash::checkerboard_needs_depth_border() {
                    self.init_checkerboard_depth_border();
                }
                let guard = self.guard(b, i)?;
                let q = self.ray_query(inst, s, site, guard)?;
                for &(reg, meaning) in site.outputs {
                    let v = self.output(inst, reg, meaning, &q)?;
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                if !q.committed.is_empty() {
                    let zero = self.s.m.i32(0);
                    for (reg, &v) in s.committed_fields().into_iter().zip(&q.committed) {
                        let v = self.s.m.select(self.cur, q.hit, v, zero);
                        self.write_placed(inst, reg, v, guard);
                    }
                }
                Ok(())
            }
            Kind::Trace => self.ray_trace(inst, b, i, s, site),
            Kind::Proceed => self.ray_proceed(inst, s),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, site),
            Kind::Commit => self.ray_commit(inst, b, i, s, site),
            Kind::Committed => self.ray_committed(inst, b, i, s, site),
        }
    }

    /// Clean synthetic miss path for `sites::host_no_rt()` (`NM-0c`, clean-room after
    /// `cicicitroen/pascal-gtx10` & `CheatoOfficial/pascalvodka`, GPL-3.0-or-later):
    /// emits zero `RayQuery` instructions, binds no TLAS, and leaves `SFI0_RAYTRACING_1_1` clear.
    fn synthetic_missed(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let zero = self.s.m.i32(0);
        let mut regs = Vec::new();
        let mut vals = Vec::new();
        let guard = match s.kind {
            Kind::Init => {
                for r in s.spares() {
                    self.write_placed(inst, r, zero, None);
                }
                return Ok(());
            }
            Kind::Trace => {
                self.write_placed(inst, s.proceed_count(), zero, None);
                self.write_placed(inst, s.proceed(), zero, None);
                return Ok(());
            }
            Kind::Commit => {
                if site.flags & sites::ACCEPT_FIRST_HIT_AND_END_SEARCH != 0 {
                    let guard = self.guard(b, i)?;
                    self.write_placed(inst, s.proceed(), zero, guard);
                }
                return Ok(());
            }
            Kind::Proceed => {
                self.write_placed(inst, s.proceed(), zero, None);
                self.write_placed(inst, s.proceed_count(), zero, None);
                return Ok(());
            }
            Kind::Query | Kind::Committed => {
                let guard = self.guard(b, i)?;
                for &(reg, meaning) in site.outputs {
                    let v = match meaning {
                        Meaning::Hit | Meaning::Instance | Meaning::Zero => zero,
                        Meaning::CommittedTOrEntry
                        | Meaning::HitKind
                        | Meaning::BaryI
                        | Meaning::BaryJ
                        | Meaning::Stack => {
                            let entry = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                            self.i32_of(entry)?
                        }
                        Meaning::T | Meaning::Facing | Meaning::Offset => {
                            return Err("an output a missed query cannot give");
                        }
                    };
                    regs.push(Reg::V(reg));
                    vals.push(v);
                }
                if s.kind == Kind::Committed || site.extended_fields() || !site.loads.is_empty() {
                    for reg in s.committed_fields() {
                        regs.push(reg);
                        vals.push(zero);
                    }
                }
                guard
            }
            Kind::Candidate => {
                let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
                let guard = self.guard(b, i)?;
                for &(reg, _) in body.candidates {
                    regs.push(Reg::V(reg));
                    vals.push(zero);
                }
                for reg in s.candidate_fields() {
                    regs.push(reg);
                    vals.push(zero);
                }
                for &(reg, _) in body.scalars {
                    self.write_placed(inst, Reg::S(reg), zero, None);
                }
                guard
            }
        };
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Initializes `CS_TraceShadowRays_Checkerboard`'s depth-rejected tile-edge border words
    /// (LDS bytes 2036..2051 = dwords 509..512) to f16 +inf (`0x7c00_7c00`) once in the entry
    /// block when the console ray-traversal loop is replaced by an inline ray query.
    fn init_checkerboard_depth_border(&mut self) {
        use super::super::by_hash::{CHECKERBOARD_DEPTH_BORDER_INF, CHECKERBOARD_DEPTH_BORDER_WORD};
        if self.checkerboard_border_done
            || self.s.lds_dwords < CHECKERBOARD_DEPTH_BORDER_WORD + 4
        {
            return;
        }
        self.checkerboard_border_done = true;
        let e = self.s.entry;
        let lds = self.s.lds();
        let inf = self.s.m.i32(CHECKERBOARD_DEPTH_BORDER_INF);
        for k in 0..4u32 {
            let idx = self.s.m.i32(CHECKERBOARD_DEPTH_BORDER_WORD + k);
            let ptr = self.s.m.element(e, lds, idx);
            let _ = self.s.m.atomic(e, Rmw::Xchg, ptr, inf);
        }
        self.group_sync(e);
    }

    /// The value of output `reg` with this meaning after the query `q`, the register's value
    /// at E read from `inst`.
    fn output(&mut self, inst: &Inst, reg: u8, meaning: Meaning, q: &Traced) -> Result<V, Why> {
        let zero = self.s.m.i32(COMMITTED_HIT_SENTINEL);
        let hit = q.hit;
        let at_e = |l: &mut Self| -> Result<V, Why> {
            let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
            l.i32_of(v)
        };
        Ok(match meaning {
            Meaning::Hit => q.sentinel,
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => {
                let entry = at_e(self)?;
                let t = q.t.ok_or("a committed-t output without the query's t")?;
                let t = self.as_int(t);
                self.s.m.select(self.cur, hit, t, entry)
            }
            Meaning::Instance if q.front.is_some() => q.sentinel,
            Meaning::HitKind if q.front.is_some() => {
                let entry = at_e(self)?;
                let kind = self.hit_kind(self.cur, q.front.expect("checked"));
                self.s.m.select(self.cur, hit, kind, entry)
            }
            Meaning::BaryI | Meaning::BaryJ if q.bary.is_some() => {
                let entry = at_e(self)?;
                let bary = q.bary.expect("checked")[usize::from(meaning == Meaning::BaryJ)];
                let v = self.as_int(bary);
                self.s.m.select(self.cur, hit, v, entry)
            }
            Meaning::Stack => at_e(self)?,
            _ => return Err("an output a query without a candidate body cannot give"),
        })
    }

    /// Returns a single shared entry-block `AllocateRayQuery` handle (allocated
    /// lazily with `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` when enabled), reused across
    /// sequential opaque ray-query sites so drivers allocate one traversal stack instead
    /// of one per site (`27-cnf-kittygasm` `ece40cb`).
    fn shared_ray_query(&mut self) -> V {
        if let Some(rq) = self.shared_rq {
            return rq;
        }
        let i32t = self.s.t.i32;
        let base_flags = self.s.m.i32(ray_flags(0, sites::skip_procedural()));
        let rq = self.s.op(
            self.s.entry,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32t,
            178,
            &[base_flags],
        );
        self.shared_rq = Some(rq);
        rq
    }

    /// Reads dynamic `SsaU32::Reg` operands for `flags`, `mask`, and dynamic `Tmin::Reg`
    /// in `self.cur` (before branching into `trace`, which `self.cur` strictly dominates).
    fn read_dyn_inputs(
        &mut self,
        inst: &Inst,
        site: &sites::Site,
        dyn_ssa: Option<DynamicSsa>,
    ) -> Result<(Option<V>, Option<(V, bool)>, Option<(V, bool)>), Why> {
        let dyn_flags = match dyn_ssa.map(|d| d.flags) {
            Some(SsaU32::Reg(r)) => {
                let v = inst.read(r).ok_or("an unread ray flags register")?;
                Some(self.i32_of(v)?)
            }
            _ => None,
        };
        let dyn_mask = match dyn_ssa.map(|d| d.mask) {
            Some(SsaU32::Reg(r)) => {
                let v = inst.read(r).ok_or("an unread ray mask register")?;
                Some((self.i32_of(v)?, dyn_ssa.is_some_and(|d| d.mask_shifted_24)))
            }
            _ => None,
        };
        let dyn_tmin = match dyn_ssa.map(|d| d.tmin).unwrap_or(site.tmin) {
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread dynamic t min register")?;
                let bits = self.i32_of(v)?;
                STAT_RAYQUERY_DYNAMIC_TMIN.fetch_add(1, Ordering::Relaxed);
                Some((self.as_float(bits), true))
            }
            Tmin::Const(f) if dyn_ssa.is_some() => {
                let clamp = !(!f.is_nan() && f >= 0.0 && !f.is_sign_negative());
                if matches!(site.tmin, Tmin::Const(sf) if sf.to_bits() == f.to_bits()) {
                    None
                } else {
                    Some((self.s.m.f32(f.to_bits()), clamp))
                }
            }
            Tmin::Const(_) => None,
        };
        Ok((dyn_flags, dyn_mask, dyn_tmin))
    }

    /// Emits `TraceRayInline` ray flags in `blk`: `static_flags` (with
    /// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` when enabled), ORed with bitwise IEEE-754
    /// cull-multiplier flags when `dyn_flags` is present (zero `fcmp`), and optional
    /// per-lane flags register (`Site::lane_flags`).
    fn emit_ray_flags(&mut self, blk: usize, static_flags: u32, dyn_flags: Option<V>) -> V {
        emit_dynamic_ray_flags(&mut self.s, blk, static_flags, dyn_flags)
    }

    /// `TraceRayInline`'s flags, in block `c`: `flags`, OR the lane-flags register's value
    /// as `inst` (at E) reads it where the site has one.
    fn trace_flags(&mut self, c: usize, inst: &Inst, site: &sites::Site, flags: V) -> Result<V, Why> {
        let Some(reg) = site.lane_flags else {
            return Ok(flags);
        };
        let v = inst.read(Reg::V(reg)).ok_or("an unread lane-flags register")?;
        let v = self.i32_of(v)?;
        let v = if sites::skip_procedural() {
            v
        } else {
            let mask = self.s.m.i32(!RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
            self.s.m.bin(c, Bin::And, v, mask)
        };
        Ok(self.s.m.bin(c, Bin::Or, flags, v))
    }

    /// The instance mask of the site's query where an SGPR holds it (`sites::MASK_SGPR`):
    /// its value as `inst` (at E) reads it, in `self.cur`; `None`: the table's constant.
    fn mask_register(&mut self, inst: &Inst, site: &sites::Site) -> Result<Option<V>, Why> {
        if site.mask & sites::MASK_SGPR == 0 {
            return Ok(None);
        }
        let v = inst.read(Reg::S(site.mask as u8)).ok_or("an unread instance-mask register")?;
        self.i32_of(v).map(Some)
    }

    /// Emits `TraceRayInline` 8-bit instance inclusion mask in `blk`.
    fn emit_ray_mask(&mut self, blk: usize, static_mask: u32, dyn_mask: Option<(V, bool)>) -> V {
        emit_dynamic_ray_mask(&mut self.s, blk, static_mask, dyn_mask)
    }

    /// The query of site `s` in the lanes `guard` lets through ([`Traced`]). Ends in a block
    /// of its own (`self.cur`).
    fn ray_query(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site, guard: Option<V>) -> Result<Traced, Why> {
        let Ray { target, tmax, origin, direction, tmin, clamp_tmin, ray: _, in_heap } = self.site_ray(inst, s, site)?;
        let mask_reg = self.mask_register(inst, site)?;
        let (i1, i32t, f32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.f32, self.s.t.void);
        let dyn_ssa = sites::dynamic_ssa(s.site);
        let flags_static = dyn_ssa.map_or(site.flags, |d| d.flags_static);
        let skip_proc = sites::skip_procedural();
        let fls = self.s.m.bool(false);
        let no_t = self.s.m.f32(0);
        let gate = self.begin_guarded(guard);
        let (dyn_flags, dyn_mask, dyn_tmin) = self.read_dyn_inputs(inst, site, dyn_ssa)?;
        let (tmin, clamp_tmin) = match dyn_tmin {
            Some((dt, dc)) => (dt, dc),
            None => (tmin, clamp_tmin),
        };
        let c = self.cur;
        let (mut valid, tmin, tmax) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction);
        if let Some(in_heap) = in_heap {
            let cc = self.cur;
            valid = self.s.m.bin(cc, Bin::And, valid, in_heap);
        }
        let (trace, walk, done, join) =
            (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(valid, trace, join));
        let raw_flags = flags_static;
        let alloc_flags = self.s.m.i32(alloc_ray_flags(raw_flags, skip_proc, false));
        let rq = if self.ray_queries.is_empty() {
            self.shared_ray_query()
        } else {
            self.s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[alloc_flags])
        };
        let flags = if skip_proc {
            self.emit_ray_flags(trace, raw_flags, dyn_flags)
        } else {
            let base = self.s.m.i32(raw_flags & !RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
            let mask_off = self.s.m.i32(!RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
            let f = if dyn_flags.is_some() {
                let d = emit_dynamic_ray_flags(&mut self.s, trace, raw_flags, dyn_flags);
                self.s.m.bin(trace, Bin::And, d, mask_off)
            } else {
                base
            };
            f
        };
        let flags = self.trace_flags(trace, inst, site, flags)?;
        let mask = mask_reg.unwrap_or_else(|| self.emit_ray_mask(trace, site.mask, dyn_mask));
        let handle = target.handle(&mut self.s, trace);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        self.s.m.terminate(trace, Term::Br(walk));
        // Every candidate is an opaque triangle when `(rflags & 0x81) != 0`.
        // Cap Proceed iterations via LARP_RQ_PROCEED_CAP (S4, default 512) to prevent GPU TDRs.
        let all_opaque =
            classify_all_opaque(raw_flags, dyn_flags.is_some(), site.lane_flags.is_some());
        let cap = rq_proceed_cap();
        let miss_sentinel = self.s.m.i32(COMMITTED_HIT_SENTINEL);
        emit_bodyless_proceed(
            &mut self.s,
            trace,
            walk,
            done,
            rq,
            flags,
            all_opaque,
            skip_proc,
            cap,
        );
        let status = self.s.op(done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(COMMITTED_HIT_VALUE);
        let hit = self.s.m.cmp(done, pred::EQ, status, one);
        let extended = site.extended_fields();
        let (end, hit_there, hit_sentinel_val, t, front, bary, committed) = if site.needs_t() || extended {
            // V7-A3: execute CommittedRayT (op 200) and all committed getters strictly inside
            // the hit-guarded block across all vendors (including NVIDIA).
            let read_hit = self.s.m.new_block();
            self.s.m.terminate(done, Term::CondBr(hit, read_hit, join));
            self.cur = read_hit;
            let (t, front, bary, committed) = if extended {
                // Fetch only the 3 pool-lookup keys before `pool_triangle_positions`, deferring
                // `t`, `front`, `bary`, `id`, `contrib`, and the 12-float `ObjectToWorld` matrix
                // until after the pool memory loads to cut peak VGPR pressure.
                let index = self.s.op(read_hit, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 207, &[rq]);
                let geometry = self.s.op(read_hit, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 209, &[rq]);
                let prim = self.s.op(read_hit, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 210, &[rq]);
                let view = self.view_index(s, site)?.0;
                let tru = self.s.m.bool(true);
                let corners = if site.needs_triangle_vertices() {
                    if let Some(p) = self.s.ray_query_committed_triangle_positions(self.cur, rq) {
                        std::array::from_fn(|k| p[CORNERS[k / 3] * 3 + (k % 3)])
                    } else if use_nvapi_op98(&self.s) {
                        let (counter, stores) = self.s.nvapi_handles();
                        sites::nvapi_op98_triangle_positions(&mut self.s, self.cur, rq, [counter, stores])
                    } else {
                        let mut query = PoolQuery { s: &mut self.s, cur: self.cur };
                        let out = query.pool_triangle_positions(rq, tru, view, [index, geometry, prim]);
                        self.cur = query.cur;
                        out
                    }
                } else {
                    [self.s.m.f32(0); 9]
                };
                let end_blk = self.cur;
                let t = site
                    .needs_t()
                    .then(|| self.s.op(end_blk, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]));
                let front = Some(self.s.op(end_blk, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]));
                let bary = Some(self.query_barycentrics(end_blk, rq, true));
                let id = self.s.op(end_blk, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 208, &[rq]);
                let contrib = self.s.op(end_blk, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 215, &[rq]);
                let eight = self.s.m.i32(8);
                let geom_shl = self.s.m.bin(end_blk, Bin::Shl, geometry, eight);
                let mut committed = Vec::with_capacity(26);
                committed.extend([id, contrib, index, geom_shl, prim]);
                committed.extend(self.emit_object_to_world_and_pack_corners(end_blk, rq, corners));
                STAT_RAYQUERY_EXT_DEFER.fetch_add(1, Ordering::Relaxed);
                (t, front, bary, committed)
            } else {
                let t = site
                    .needs_t()
                    .then(|| self.s.op(read_hit, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]));
                (t, None, None, Vec::new())
            };
            let end = self.cur;
            self.s.m.terminate(end, Term::Br(join));
            (end, self.s.m.bool(true), one, t, front, bary, committed)
        } else {
            self.s.m.terminate(done, Term::Br(join));
            let sent = self.s.m.select(done, hit, one, miss_sentinel);
            (done, hit, sent, None, None, None, Vec::new())
        };
        self.cur = join;
        let hit_phi_state = emit_hit_origin_sentinel_phi(
            &mut self.s,
            join,
            HitOrigin::Single(s.site),
            origin,
            hit_there,
            hit_sentinel_val,
            miss_sentinel,
            end,
            (site.needs_t() || extended).then_some((fls, miss_sentinel, done)),
            (fls, miss_sentinel, c),
            false,
            rq,
        );
        let mut values = vec![(hit_phi_state.hit, fls), (hit_phi_state.sentinel, miss_sentinel)];
        let mut join_value = |l: &mut Self, v: V, none: V| {
            let ty = l.s.m.type_of(v);
            let phi = l.s.m.phi(join, ty);
            let mut incoming = vec![(v, end)];
            if site.needs_t() || extended {
                incoming.push((none, done));
            }
            incoming.push((none, c));
            l.s.m.set_phi(phi, incoming);
            values.push((phi, none));
        };
        if let Some(tv) = t {
            join_value(self, tv, no_t);
        }
        if let Some(fv) = front {
            join_value(self, fv, fls);
        }
        for &bv in bary.iter().flatten() {
            join_value(self, bv, no_t);
        }
        for &cv in &committed {
            let zero = self.s.m.i32(0);
            join_value(self, cv, zero);
        }
        let mut out = self.end_guarded(gate, &values).into_iter();
        let mut next = || out.next().expect("one value each");
        let hit = next();
        let sentinel = next();
        let t = t.map(|_| next());
        let front = front.map(|_| next());
        let bary = bary.map(|_| [next(), next()]);
        let committed = committed.iter().map(|_| next()).collect();
        Ok(Traced { hit, sentinel, t, front, bary, committed })
    }

    /// Reads `CommittedObjectToWorld3x4` row by row in `blk` (strictly after `pool_triangle_positions`
    /// so its 12 floats are never live across the 4-stage pool memory loads) and packs all 21 dwords
    /// (`ObjectToWorld` then `corners`).
    fn emit_object_to_world_and_pack_corners(&mut self, blk: usize, rq: V, corners: [V; 9]) -> Vec<V> {
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let mut floats = Vec::with_capacity(21);
        for row in 0..3 {
            for column in 0..4 {
                let (r, k) = (self.s.m.i32(row), self.s.m.i8(column));
                floats.push(self.s.op(blk, "rayQuery_StateMatrix.f32", Attr::ReadOnly, f32t, 188, &[rq, r, k]));
            }
        }
        floats.extend(corners);
        floats.into_iter().map(|v| self.s.m.cast(blk, Cast::Bitcast, v, i32t)).collect()
    }

    /// The structure view `k` of site `s` (`SLOT_RTAS`): descriptor-tracked index among the
    /// program's non-heap structure views (or `sites::view_slot` for dynamic `bvh_lift` sites).
    fn view_index(&mut self, s: Synthetic, site: &sites::Site) -> Result<(u32, u8, u32), Why> {
        let (slot, dword) = self.rtas_view(site.view)?;
        let Some((_, all)) = sites::program_of(s.site) else {
            let k = sites::view_slot(s.site).ok_or("a ray-query site not in the table")?;
            if k >= u32::from(RTAS_VIEWS) {
                return Err("more structure views in a program than structure slots");
            }
            return Ok((k, slot, dword));
        };
        let mut views: Vec<(u8, u32)> = Vec::new();
        for other in all.iter().filter(|o| !o.heap_view()) {
            let v = self.rtas_view(other.view)?;
            if !views.contains(&v) {
                views.push(v);
            }
        }
        let k = views
            .iter()
            .position(|&v| v == (slot, dword))
            .ok_or("a structure view not among the program's")? as u32;
        if k >= u32::from(RTAS_VIEWS) {
            return Err("more structure views in a program than structure slots");
        }
        Ok((k, slot, dword))
    }

    /// The structure of a site whose view comes from the view heap (`sites::Site::heap_view`).
    /// Handles both `LARP_PACKED_T252=1` (`VIEW_STRUCTURE` bit in `SLOT_STRIDES`) and legacy
    /// `SLOT_SHIFTS` (`SHIFT_STRUCTURE = 0x80`).
    fn rtas_heap(&mut self, site: &sites::Site) -> Result<(RayTarget, Option<V>), Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| {
                block
                    .insts
                    .iter()
                    .position(|i| i.machine.offset == site.view_load())
                    .map(|i| (b, i))
            })
            .ok_or("a ray-query site's structure view load is gone")?;
        let index = self.heap_index(at, 0, false)?;
        let limit = crate::emit::view_title_limit();
        let limit = if limit == 0 {
            crate::emit::SLOT_STRIDES_COUNT
        } else {
            limit
        };
        let (marker, bit) = if super::packed_t252_enabled() {
            let c = self.cur;
            let last = self.s.m.i32(crate::emit::SLOT_STRIDES_COUNT - 1);
            let i32t = self.s.t.i32;
            let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            let two = self.s.m.i32(2);
            let byte = self.s.m.bin(c, Bin::Shl, slot, two);
            (
                self.host_table_dword(crate::emit::SLOT_STRIDES, byte),
                crate::emit::VIEW_STRUCTURE,
            )
        } else {
            (self.shift_at(index), crate::emit::SHIFT_STRUCTURE)
        };
        let in_heap = heap_rtas_valid(&mut self.s, self.cur, index, marker, bit, limit);
        Ok((RayTarget::Heap(index), Some(in_heap)))
    }

    /// The structure site `s` traces against and its ray, as `inst` (at E) reads them.
    fn site_ray(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site) -> Result<Ray, Why> {
        let (target, in_heap) = if site.heap_view() {
            self.rtas_heap(site)?
        } else {
            let (k, slot, dword) = self.view_index(s, site)?;
            self.host_word(RootType::Other(USER_RTAS + k), slot, dword);
            (RayTarget::Root(self.s.rtas_handle(SLOT_RTAS + k as u8)), None)
        };
        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(sites::ray_reg(r)).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(f.to_bits()),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
                self.i32_of(v)?
            }
        };
        let clamp_tmin = !matches!(site.tmin, Tmin::Const(f) if !f.is_nan() && f >= 0.0 && !f.is_sign_negative());
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        Ok(Ray {
            target,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin: x[7],
            clamp_tmin,
            // (as samples keep it: origin, direction, t min, t max)
            ray: [bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0]],
            in_heap,
        })
    }

    /// Whether the ray is valid (finite origin/direction, non-denormal direction `>= 0x0080_0000`,
    /// finite `tmin`, `tmax <= +Inf` clamped to `f32::MAX`, `max(tmin, 0.0) <= tmax`) using
    /// bitwise IEEE-754 integer checks on all cards (zero `fcmp`, zero SM6 `isfinite()`,
    /// `W37-SH08` / `02-larpcity` `#1722`).
    fn ray_valid(&mut self, tmin: V, clamp_tmin: bool, tmax: V, origin: [V; 3], direction: [V; 3]) -> (V, V, V) {
        emit_ray_valid(&mut self.s, self.cur, tmin, clamp_tmin, tmax, origin, direction)
    }

    /// The root parameter slot and table dword of the structure view the scalar load at
    /// `offset` reads (as `Self::view_address` takes it).
    fn rtas_view(&mut self, offset: usize) -> Result<(u8, u32), Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.insts.iter().position(|i| i.machine.offset == offset).map(|i| (b, i)))
            .ok_or("a ray-query site's structure view load is gone")?;
        let a = self.scalar.get(&at).copied().ok_or("an untracked structure view load")?;
        let rp = *self.x.native.layout.get(a.param).ok_or("a structure view not in a table")?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return Err("a structure view not at a fixed place of a table");
        }
        Ok((rp.slot, a.offset / 4))
    }

    /// A site with a candidate body, at E: allocates its query and traces the ray in the
    /// lanes of the guard whose ray is valid; diagnostics builds count them.
    fn ray_trace(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray { target, tmax, origin, direction, tmin, clamp_tmin, mut ray, in_heap } = self.site_ray(inst, s, site)?;
        let mask_reg = self.mask_register(inst, site)?;
        let dyn_ssa = sites::dynamic_ssa(s.site);
        let flags_static = dyn_ssa.map_or(site.flags, |d| d.flags_static);
        let skip_proc = sites::skip_procedural();
        let (dyn_flags, dyn_mask, dyn_tmin) = self.read_dyn_inputs(inst, site, dyn_ssa)?;
        let (tmin, clamp_tmin) = match dyn_tmin {
            Some((dt, dc)) => (dt, dc),
            None => (tmin, clamp_tmin),
        };
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        if is_backface_split_eligible(site, dyn_ssa) {
            return self.ray_trace_backface_split(
                inst, s, site, guard, target, in_heap, tmax, origin, direction, tmin, clamp_tmin,
                ray, mask_reg, dyn_mask, skip_proc,
            );
        }
        let c = self.cur;
        let raw_flags = flags_static;
        let alloc_flags = self.s.m.i32(alloc_ray_flags(raw_flags, skip_proc, false));
        let rq = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[alloc_flags]);
        let (mut valid, tmin, tmax) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction);
        if let Some(in_heap) = in_heap {
            let cc = self.cur;
            valid = self.s.m.bin(cc, Bin::And, valid, in_heap);
        }
        ray[6] = self.as_int(tmin);
        ray[7] = self.as_int(tmax);
        let traced = match guard {
            Some(g) => self.s.m.bin(self.cur, Bin::And, g, valid),
            None => valid,
        };
        let head_c = self.cur;
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head_c, Term::CondBr(traced, trace, join));
        let flags = if skip_proc {
            self.emit_ray_flags(trace, raw_flags, dyn_flags)
        } else {
            let base = self.s.m.i32(raw_flags & !RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
            let mask_off = self.s.m.i32(!RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
            if dyn_flags.is_some() {
                let d = emit_dynamic_ray_flags(&mut self.s, trace, raw_flags, dyn_flags);
                self.s.m.bin(trace, Bin::And, d, mask_off)
            } else {
                base
            }
        };
        let flags = self.trace_flags(trace, inst, site, flags)?;
        let mask = mask_reg.unwrap_or_else(|| self.emit_ray_mask(trace, site.mask, dyn_mask));
        let handle = target.handle(&mut self.s, trace);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        if sites::counted() && !sites::is_dynamic(s.site) {
            self.body_count(trace, s, 0);
        }
        let zero = self.s.m.i32(COMMITTED_HIT_SENTINEL);
        let one = self.s.m.i32(1);
        let all_opaque =
            classify_all_opaque(raw_flags, dyn_flags.is_some(), site.lane_flags.is_some());
        let proceed_init = match all_opaque {
            StaticAllOpaque::Always => {
                let trace_done =
                    emit_opaque_proceed_on(&mut self.s, trace, rq, skip_proc, rq_proceed_cap());
                self.s.m.terminate(trace_done, Term::Br(join));
                zero
            }
            StaticAllOpaque::Dynamic => {
                let all_opaque_mask = self.s.m.i32(ALL_OPAQUE_RAY_FLAGS);
                let masked = self.s.m.bin(trace, Bin::And, flags, all_opaque_mask);
                let is_all_opaque = self.s.m.cmp(trace, pred::NE, masked, zero);
                let fast_blk = self.s.m.new_block();
                let slow_blk = self.s.m.new_block();
                self.s.m.terminate(trace, Term::CondBr(is_all_opaque, fast_blk, slow_blk));
                let fast_done =
                    emit_opaque_proceed_on(&mut self.s, fast_blk, rq, skip_proc, rq_proceed_cap());
                self.s.m.terminate(fast_done, Term::Br(join));
                self.s.m.terminate(slow_blk, Term::Br(join));
                let phi = self.s.m.phi(join, i32t);
                self.s
                    .m
                    .set_phi(phi, vec![(zero, head_c), (zero, fast_done), (one, slow_blk)]);
                phi
            }
            StaticAllOpaque::Never => {
                self.s.m.terminate(trace, Term::Br(join));
                // Hoist `if (traced)` outside the Proceed() loop: E branches directly to `out` when
                // `PROCEED == 0` so untraced lanes bypass the loop header entirely.
                self.s.m.select(join, traced, one, zero)
            }
        };
        self.cur = join;
        self.write_placed(inst, s.proceed_count(), zero, None);
        self.write_placed(inst, s.proceed(), proceed_init, None);
        self.ray_queries.insert(
            s.site,
            OpenQuery {
                rq,
                traced,
                ray,
                hit_origin: HitOrigin::Single(s.site),
                world_origin: origin,
                committed_sentinel: zero,
                backface_split: None,
            },
        );
        Ok(())
    }

    /// Runs `Proceed()` on a static `FORCE_OPAQUE` query: a single call when
    /// `SKIP_PROCEDURAL_PRIMITIVES` is set (triangle-only BLAS), or a capped loop otherwise.
    fn emit_opaque_proceed(&mut self, blk: usize, rq: V, skip_proc: bool) -> usize {
        emit_opaque_proceed_on(&mut self.s, blk, rq, skip_proc, rq_proceed_cap())
    }

    /// Lowers an eligible `FORCE_NON_OPAQUE` `Commit::Ne(0xfe)` site at `E` into pure-HW
    /// `FORCE_OPAQUE` traversal, falling back to `rq_fb` (`FORCE_NON_OPAQUE`) only if a
    /// `TRIANGLE_CULL_DISABLE` instance slips past face culling.
    ///
    /// Default (`LARP_RQ_BACKFACE_1TRACE=1`): 1-trace-first single-handle algorithm:
    /// 1. `rq_op` (`AllocateRayQuery(FORCE_OPAQUE | SKIP_PROCEDURAL)`) traces with NO face culling.
    ///    - Miss (`99.8%+` of `f22a76fc` Sites 4 & 5) -> done in 1 trace!
    ///    - Back-face hit (`!is_front`) -> global nearest triangle is already a back face -> done in 1 trace!
    ///    - Front-face hit (`is_front`, `t1`) -> `t1` is provably the nearest front face; reuse `rq_op`
    ///      with `FORCE_OPAQUE | CULL_FRONT_FACING` for Query 2 (fallback to `rq_fb` only if Q2 hits
    ///      a `TRIANGLE_CULL_DISABLE` front face).
    /// 2. Untraced lanes take `fast = true` with `(hit=false, t=0.0, proceed=0)`, killing `traced`
    ///    at `E` and proving `bs.fast == false => traced == true` at `X'`.
    ///
    /// Legacy (`LARP_RQ_BACKFACE_1TRACE=0`): 2-trace `CULL_FRONT` + `CULL_BACK` (`6e24d28f`).
    #[allow(clippy::too_many_arguments)]
    fn ray_trace_backface_split(
        &mut self,
        inst: &Inst,
        s: Synthetic,
        site: &sites::Site,
        guard: Option<V>,
        target: RayTarget,
        in_heap: Option<V>,
        tmax: V,
        origin: [V; 3],
        direction: [V; 3],
        tmin: V,
        clamp_tmin: bool,
        mut ray: [V; 8],
        mask_reg: Option<V>,
        dyn_mask: Option<(V, bool)>,
        skip_proc: bool,
    ) -> Result<(), Why> {
        let (i1, i32t, f32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.f32, self.s.t.void);
        let c = self.cur;
        let fb_flag_bits = ray_flags(sites::FORCE_NON_OPAQUE, skip_proc);
        let fb_alloc_bits = alloc_ray_flags(sites::FORCE_NON_OPAQUE, skip_proc, true);
        let flags_fb = self.s.m.i32(fb_flag_bits);
        let alloc_fb = self.s.m.i32(fb_alloc_bits);
        let rq_fb = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[alloc_fb]);
        let (mut valid, tmin, tmax) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction);
        if let Some(in_heap) = in_heap {
            let cc = self.cur;
            valid = self.s.m.bin(cc, Bin::And, valid, in_heap);
        }
        ray[6] = self.as_int(tmin);
        ray[7] = self.as_int(tmax);
        let traced = match guard {
            Some(g) => self.s.m.bin(self.cur, Bin::And, g, valid),
            None => valid,
        };
        let head_c = self.cur;
        let fls = self.s.m.bool(false);
        let tru = self.s.m.bool(true);
        let zero = self.s.m.i32(COMMITTED_HIT_SENTINEL);
        let zero_f = self.s.m.f32(0);
        let one = self.s.m.i32(COMMITTED_HIT_VALUE);
        let sentinel_first = self.s.m.i32(BACKFACE_SPLIT_SENTINEL_FIRST);

        let (fast, fast_back_hit, fast_back_t, fast_front_t, proceed_init, count_init) =
            if rq_backface_1trace_enabled() {
                let trace = self.s.m.new_block();
                let q1_read = self.s.m.new_block();
                let q2_blk = self.s.m.new_block();
                let q2_read = self.s.m.new_block();
                let fb_blk = self.s.m.new_block();
                let join = self.s.m.new_block();
                self.s.m.terminate(head_c, Term::CondBr(traced, trace, join));

                let handle = target.handle(&mut self.s, trace);
                let mask = mask_reg.unwrap_or_else(|| self.emit_ray_mask(trace, site.mask, dyn_mask));

                // Single pure-HW FORCE_OPAQUE handle reused across Q1 (no-cull) and Q2 (CULL_FRONT).
                let q1_flag_bits = ray_flags(sites::FORCE_OPAQUE, skip_proc);
                let q2_flag_bits = ray_flags(
                    sites::FORCE_OPAQUE | CULL_FRONT_FACING_TRIANGLES,
                    skip_proc,
                );
                let flags_q1 = self.s.m.i32(q1_flag_bits);
                let flags_q2 = self.s.m.i32(q2_flag_bits);
                let rq_op = self.s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags_q1]);

                // Query 1: global nearest triangle (no face culling -> immune to CULL_DISABLE).
                let mut q1_args = vec![rq_op, handle, flags_q1, mask];
                q1_args.extend(origin);
                q1_args.push(tmin);
                q1_args.extend(direction);
                q1_args.push(tmax);
                self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &q1_args);
                let q1_done = self.emit_opaque_proceed(trace, rq_op, skip_proc);
                let q1_status = self.s.op(q1_done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq_op]);
                let q1_hit = self.s.m.cmp(q1_done, pred::EQ, q1_status, one);
                // Miss -> straight to join in 1 trace!
                self.s.m.terminate(q1_done, Term::CondBr(q1_hit, q1_read, join));

                // V7-A3: read committed getters strictly inside hit-guarded block.
                let q1_is_front = self.s.op(q1_read, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq_op]);
                let q1_t = self.s.op(q1_read, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq_op]);
                // Back face first -> straight to join in 1 trace! Front face -> run Q2.
                self.s.m.terminate(q1_read, Term::CondBr(q1_is_front, q2_blk, join));

                // Query 2 (front-face-first only): nearest back face via CULL_FRONT_FACING on same rq_op.
                let q1_t_bits = self.s.m.cast(q2_blk, Cast::Bitcast, q1_t, i32t);
                let mut q2_args = vec![rq_op, handle, flags_q2, mask];
                q2_args.extend(origin);
                q2_args.push(tmin);
                q2_args.extend(direction);
                q2_args.push(tmax);
                self.s.op(q2_blk, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &q2_args);
                let q2_done = self.emit_opaque_proceed(q2_blk, rq_op, skip_proc);
                let q2_status = self.s.op(q2_done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq_op]);
                let q2_hit = self.s.m.cmp(q2_done, pred::EQ, q2_status, one);
                self.s.m.terminate(q2_done, Term::CondBr(q2_hit, q2_read, join));

                let q2_is_front = self.s.op(q2_read, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq_op]);
                let q2_t = self.s.op(q2_read, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq_op]);
                // Self-verify: if Q2 hit a TRIANGLE_CULL_DISABLE front face, fall back to rq_fb.
                self.s.m.terminate(q2_read, Term::CondBr(q2_is_front, fb_blk, join));

                let mut fb_args = vec![rq_fb, handle, flags_fb, mask];
                fb_args.extend(origin);
                fb_args.push(tmin);
                fb_args.extend(direction);
                fb_args.push(tmax);
                self.s.op(fb_blk, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &fb_args);
                self.s.m.terminate(fb_blk, Term::Br(join));

                self.cur = join;
                let fast = self.s.m.phi(join, i1);
                self.s.m.set_phi(
                    fast,
                    vec![
                        (tru, head_c),
                        (tru, q1_done),
                        (tru, q1_read),
                        (tru, q2_done),
                        (tru, q2_read),
                        (fls, fb_blk),
                    ],
                );
                let fast_back_hit = self.s.m.phi(join, i1);
                self.s.m.set_phi(
                    fast_back_hit,
                    vec![
                        (fls, head_c),
                        (fls, q1_done),
                        (tru, q1_read),
                        (fls, q2_done),
                        (tru, q2_read),
                        (fls, fb_blk),
                    ],
                );
                let fast_back_t = self.s.m.phi(join, f32t);
                self.s.m.set_phi(
                    fast_back_t,
                    vec![
                        (zero_f, head_c),
                        (zero_f, q1_done),
                        (q1_t, q1_read),
                        (zero_f, q2_done),
                        (q2_t, q2_read),
                        (zero_f, fb_blk),
                    ],
                );
                let fast_front_t = self.s.m.phi(join, i32t);
                self.s.m.set_phi(
                    fast_front_t,
                    vec![
                        (zero, head_c),
                        (zero, q1_done),
                        (zero, q1_read),
                        (q1_t_bits, q2_done),
                        (q1_t_bits, q2_read),
                        (zero, fb_blk),
                    ],
                );
                let proceed_init = self.s.m.phi(join, i32t);
                self.s.m.set_phi(
                    proceed_init,
                    vec![
                        (zero, head_c),
                        (zero, q1_done),
                        (zero, q1_read),
                        (one, q2_done),
                        (one, q2_read),
                        (one, fb_blk),
                    ],
                );
                let count_init = self.s.m.phi(join, i32t);
                self.s.m.set_phi(
                    count_init,
                    vec![
                        (zero, head_c),
                        (zero, q1_done),
                        (zero, q1_read),
                        (sentinel_first, q2_done),
                        (sentinel_first, q2_read),
                        (zero, fb_blk),
                    ],
                );
                STAT_RAYQUERY_BACKFACE_1TRACE.fetch_add(1, Ordering::Relaxed);
                (fast, fast_back_hit, fast_back_t, fast_front_t, proceed_init, count_init)
            } else {
                // Legacy 2-trace `CULL_FRONT` + `CULL_BACK` (`6e24d28f`, `LARP_RQ_BACKFACE_1TRACE=0`).
                let back_flag_bits = ray_flags(
                    sites::FORCE_OPAQUE | CULL_FRONT_FACING_TRIANGLES,
                    skip_proc,
                );
                let front_flag_bits = ray_flags(
                    sites::FORCE_OPAQUE | CULL_BACK_FACING_TRIANGLES,
                    skip_proc,
                );
                let trace = self.s.m.new_block();
                let back_read = self.s.m.new_block();
                let back_join = self.s.m.new_block();
                let front_blk = self.s.m.new_block();
                let front_read = self.s.m.new_block();
                let front_join = self.s.m.new_block();
                let fb_blk = self.s.m.new_block();
                let join = self.s.m.new_block();
                self.s.m.terminate(head_c, Term::CondBr(traced, trace, join));

                let handle = target.handle(&mut self.s, trace);
                let mask = mask_reg.unwrap_or_else(|| self.emit_ray_mask(trace, site.mask, dyn_mask));

                let flags_back = self.s.m.i32(back_flag_bits);
                let rq_back = self.s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags_back]);
                let mut back_args = vec![rq_back, handle, flags_back, mask];
                back_args.extend(origin);
                back_args.push(tmin);
                back_args.extend(direction);
                back_args.push(tmax);
                self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &back_args);
                let back_done = self.emit_opaque_proceed(trace, rq_back, skip_proc);
                let back_status = self.s.op(back_done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq_back]);
                let back_hit = self.s.m.cmp(back_done, pred::EQ, back_status, one);
                self.s.m.terminate(back_done, Term::CondBr(back_hit, back_read, back_join));

                let back_is_front = self.s.op(back_read, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq_back]);
                let back_t_f = self.s.op(back_read, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq_back]);
                self.s.m.terminate(back_read, Term::Br(back_join));

                let fb1 = self.s.m.phi(back_join, i1);
                self.s.m.set_phi(fb1, vec![(back_is_front, back_read), (fls, back_done)]);
                let back_t_f_phi = self.s.m.phi(back_join, f32t);
                self.s.m.set_phi(back_t_f_phi, vec![(back_t_f, back_read), (tmax, back_done)]);
                let back_t_hit_f = self.s.m.phi(back_join, f32t);
                self.s.m.set_phi(back_t_hit_f, vec![(back_t_f, back_read), (zero_f, back_done)]);
                self.s.m.terminate(back_join, Term::CondBr(fb1, fb_blk, front_blk));

                let flags_front = self.s.m.i32(front_flag_bits);
                let rq_front = self.s.op(front_blk, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags_front]);
                let mut front_args = vec![rq_front, handle, flags_front, mask];
                front_args.extend(origin);
                front_args.push(tmin);
                front_args.extend(direction);
                front_args.push(back_t_f_phi);
                self.s.op(front_blk, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &front_args);
                let front_done = self.emit_opaque_proceed(front_blk, rq_front, skip_proc);
                let front_status = self.s.op(front_done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq_front]);
                let front_hit = self.s.m.cmp(front_done, pred::EQ, front_status, one);
                self.s.m.terminate(front_done, Term::CondBr(front_hit, front_read, front_join));

                let front_is_front = self.s.op(front_read, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq_front]);
                let front_t_f = self.s.op(front_read, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq_front]);
                let front_t_bits_r = self.s.m.cast(front_read, Cast::Bitcast, front_t_f, i32t);
                let fb2_r = self.s.m.bin(front_read, Bin::Xor, front_is_front, tru);
                self.s.m.terminate(front_read, Term::Br(front_join));

                let fb2 = self.s.m.phi(front_join, i1);
                self.s.m.set_phi(fb2, vec![(fb2_r, front_read), (fls, front_done)]);
                let front_hit_phi = self.s.m.phi(front_join, i1);
                self.s.m.set_phi(front_hit_phi, vec![(tru, front_read), (fls, front_done)]);
                let front_t_bits = self.s.m.phi(front_join, i32t);
                self.s.m.set_phi(front_t_bits, vec![(front_t_bits_r, front_read), (zero, front_done)]);
                self.s.m.terminate(front_join, Term::CondBr(fb2, fb_blk, join));

                let mut fb_args = vec![rq_fb, handle, flags_fb, mask];
                fb_args.extend(origin);
                fb_args.push(tmin);
                fb_args.extend(direction);
                fb_args.push(tmax);
                self.s.op(fb_blk, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &fb_args);
                self.s.m.terminate(fb_blk, Term::Br(join));

                self.cur = join;
                let fast = self.s.m.phi(join, i1);
                self.s.m.set_phi(fast, vec![(tru, head_c), (tru, front_join), (fls, fb_blk)]);
                let fast_back_hit = self.s.m.phi(join, i1);
                self.s.m.set_phi(fast_back_hit, vec![(fls, head_c), (back_hit, front_join), (fls, fb_blk)]);
                let fast_back_t = self.s.m.phi(join, f32t);
                self.s.m.set_phi(fast_back_t, vec![(zero_f, head_c), (back_t_hit_f, front_join), (zero_f, fb_blk)]);
                let fast_front_t = self.s.m.phi(join, i32t);
                self.s.m.set_phi(fast_front_t, vec![(zero, head_c), (front_t_bits, front_join), (zero, fb_blk)]);

                let fast_proceed = self.s.m.select(front_join, front_hit_phi, one, zero);
                let fast_count = self.s.m.select(front_join, front_hit_phi, sentinel_first, zero);
                let proceed_init = self.s.m.phi(join, i32t);
                self.s.m.set_phi(proceed_init, vec![(zero, head_c), (fast_proceed, front_join), (one, fb_blk)]);
                let count_init = self.s.m.phi(join, i32t);
                self.s.m.set_phi(count_init, vec![(zero, head_c), (fast_count, front_join), (zero, fb_blk)]);
                (fast, fast_back_hit, fast_back_t, fast_front_t, proceed_init, count_init)
            };

        self.write_placed(inst, s.proceed_count(), count_init, None);
        self.write_placed(inst, s.proceed(), proceed_init, None);
        self.ray_queries.insert(
            s.site,
            OpenQuery {
                rq: rq_fb,
                traced,
                ray,
                hit_origin: HitOrigin::Single(s.site),
                world_origin: origin,
                committed_sentinel: zero,
                backface_split: Some(BackfaceSplit {
                    fast,
                    fast_back_hit,
                    fast_back_t,
                    fast_front_t,
                }),
            },
        );
        STAT_RAYQUERY_BACKFACE_SPLIT.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// The query of a site with a candidate body (its [`Kind::Trace`] came first: E
    /// dominates the loop).
    fn open_query(&self, s: Synthetic) -> Result<(V, V, [V; 8]), Why> {
        let q = self.ray_queries.get(&s.site).ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced, q.ray))
    }

    /// The optional [`BackfaceSplit`] state for site `s`.
    fn open_backface_split(&self, s: Synthetic) -> Result<Option<BackfaceSplit>, Why> {
        let q = self.ray_queries.get(&s.site).ok_or("a ray query used before its trace")?;
        Ok(q.backface_split)
    }

    /// At the loop head (reached only by lanes that traced; `E` already bypassed untraced
    /// lanes straight to `out`): steps `Proceed()` with a single `RAY_QUERY_CANDIDATE_CAP`
    /// counter and returns flag 1 on candidate, else 0. Diagnostics builds count candidates.
    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic) -> Result<(), Why> {
        let (rq, _, _) = self.open_query(s)?;
        let bs = self.open_backface_split(s)?;
        let (i1, i32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let count = inst.read(s.proceed_count()).ok_or("an unread ray-query candidate count")?;
        let count = self.i32_of(count)?;
        let zero = self.s.m.i32(COMMITTED_HIT_SENTINEL);
        let one = self.s.m.i32(1);
        let counted_cand = sites::counted() && !sites::is_dynamic(s.site);
        let (abort, step, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        let fast_incoming = if let Some(bs) = bs {
            let (fast_blk, slow_blk) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(c, Term::CondBr(bs.fast, fast_blk, slow_blk));
            let sentinel_first = self.s.m.i32(BACKFACE_SPLIT_SENTINEL_FIRST);
            let sentinel_done = self.s.m.i32(BACKFACE_SPLIT_SENTINEL_DONE);
            let first_pass = self.s.m.cmp(fast_blk, pred::EQ, count, sentinel_first);
            let fast_flag = self.s.m.select(fast_blk, first_pass, one, zero);
            self.s.m.terminate(fast_blk, Term::Br(join));
            let cap = self.s.m.i32(RAY_QUERY_CANDIDATE_CAP);
            let at_cap = self.s.m.cmp(slow_blk, pred::IUGE, count, cap);
            self.s.m.terminate(slow_blk, Term::CondBr(at_cap, abort, step));
            Some((sentinel_done, fast_flag, fast_blk))
        } else {
            let cap = self.s.m.i32(RAY_QUERY_CANDIDATE_CAP);
            let at_cap = self.s.m.cmp(c, pred::IUGE, count, cap);
            self.s.m.terminate(c, Term::CondBr(at_cap, abort, step));
            None
        };
        self.s.op(abort, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[rq]);
        self.s.m.terminate(abort, Term::Br(join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let (mut count_in, mut flag_in) = if counted_cand {
            let candidate = self.s.m.new_block();
            self.s.m.terminate(step, Term::CondBr(more, candidate, join));
            let next = self.s.m.bin(candidate, Bin::Add, count, one);
            self.body_count(candidate, s, 1);
            self.s.m.terminate(candidate, Term::Br(join));
            (
                vec![(count, abort), (count, step), (next, candidate)],
                vec![(zero, abort), (zero, step), (one, candidate)],
            )
        } else {
            // Release / non-counted path: emit branchless step (count+1 is dead when !more
            // since `join` immediately exits the loop when flag==0).
            let next = self.s.m.bin(step, Bin::Add, count, one);
            let step_flag = self.s.m.select(step, more, one, zero);
            self.s.m.terminate(step, Term::Br(join));
            STAT_RAYQUERY_BRANCHLESS_PROCEED.fetch_add(1, Ordering::Relaxed);
            (
                vec![(count, abort), (next, step)],
                vec![(zero, abort), (step_flag, step)],
            )
        };
        self.cur = join;
        let count_phi = self.s.m.phi(join, i32t);
        let flag = self.s.m.phi(join, i32t);
        if let Some((sentinel_done, fast_flag, fast_blk)) = fast_incoming {
            count_in.push((sentinel_done, fast_blk));
            flag_in.push((fast_flag, fast_blk));
        }
        self.s.m.set_phi(count_phi, count_in);
        self.s.m.set_phi(flag, flag_in);
        // `W18D-5`: keep `q.committed_sentinel` pointing at `E`'s dominating `zero` so direct
        // `E -> out` (untraced) and `commit/back -> out` (accept-first) edges stay SSA-valid.
        STAT_RAYQUERY_PHI_HIT_ORIGIN.fetch_add(1, Ordering::Relaxed);
        self.write_placed(inst, s.proceed_count(), count_phi, None);
        self.write_placed(inst, s.proceed(), flag, None);
        Ok(())
    }

    /// The field registers' values from the query's getters (`committed`: the committed
    /// hit's, else the candidate's), in [`sites::Field::slot`] order, in block `c`, returning
    /// `(shifted_fields, raw_geometry_index)`.
    fn query_fields(&mut self, c: usize, rq: V, committed: bool) -> (Vec<V>, V) {
        let fields = emit_query_fields(&mut self.s, c, rq, committed);
        let eight = self.s.m.i32(8);
        let raw_geom = self.s.m.bin(c, Bin::LShr, fields[3], eight);
        (fields, raw_geom)
    }

    /// The triangle's barycentrics (`committed`: the committed hit's), in block `c`.
    fn query_barycentrics(&mut self, c: usize, rq: V, committed: bool) -> [V; 2] {
        emit_query_barycentrics(&mut self.s, c, rq, committed)
    }

    /// The hit kind of a triangle hit: 0xFE front face, 0xFF back face.
    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    /// At P', under the guard: the candidate registers and the candidate's field registers.
    fn ray_candidate(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let bs = self.open_backface_split(s)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let gate = self.begin_guarded(guard);
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        let mut regs = Vec::new();
        let mut values = Vec::new();
        if let Some(bs) = bs {
            // Fast path synthesizes the nearest front-face candidate directly from `bs.fast_front_t`
            // with zero `RayQuery` getter ops; fallback reads from `rq_fb`.
            let entry = self.cur;
            let (fast_blk, slow_blk, merge_blk) = (
                self.s.m.new_block(),
                self.s.m.new_block(),
                self.s.m.new_block(),
            );
            self.s.m.terminate(entry, Term::CondBr(bs.fast, fast_blk, slow_blk));
            let needs_t = body.candidates.iter().any(|o| o.1 == Meaning::T);
            let needs_front = body
                .candidates
                .iter()
                .any(|o| matches!(o.1, Meaning::HitKind | Meaning::Facing));
            let t = needs_t.then(|| self.s.op(slow_blk, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]));
            let front = needs_front.then(|| self.s.op(slow_blk, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]));
            let fe = self.s.m.i32(0xFE);
            let plus_one_bits = self.s.m.i32(1.0f32.to_bits());
            let plus = self.s.m.f32(1.0f32.to_bits());
            let minus = self.s.m.f32((-1.0f32).to_bits());
            for &(reg, meaning) in body.candidates {
                let (fast_v, slow_v) = match meaning {
                    Meaning::T => (
                        bs.fast_front_t,
                        self.s.m.cast(slow_blk, Cast::Bitcast, t.ok_or("candidate t not read")?, i32t),
                    ),
                    Meaning::HitKind => (
                        fe,
                        self.hit_kind(slow_blk, front.ok_or("candidate front not read")?),
                    ),
                    Meaning::Hit | Meaning::Instance => (one, one),
                    Meaning::Zero => (zero, zero),
                    Meaning::Facing => {
                        let f = front.ok_or("candidate front not read")?;
                        let facing = self.s.m.select(slow_blk, f, plus, minus);
                        (plus_one_bits, self.s.m.cast(slow_blk, Cast::Bitcast, facing, i32t))
                    }
                    Meaning::BaryI | Meaning::BaryJ | Meaning::CommittedTOrEntry | Meaning::Offset | Meaning::Stack => {
                        return Err("a candidate register the backface split cannot give");
                    }
                };
                let phi = self.s.m.phi(merge_blk, i32t);
                self.s.m.set_phi(phi, vec![(fast_v, fast_blk), (slow_v, slow_blk)]);
                regs.push(Reg::V(reg));
                values.push((phi, zero));
            }
            self.s.m.terminate(fast_blk, Term::Br(merge_blk));
            self.s.m.terminate(slow_blk, Term::Br(merge_blk));
            self.cur = merge_blk;
            for reg in s.candidate_fields() {
                regs.push(reg);
                values.push((zero, zero));
            }
        } else {
            let c = self.cur;
            let needs_t = body.candidates.iter().any(|o| o.1 == Meaning::T);
            let needs_front = body
                .candidates
                .iter()
                .any(|o| matches!(o.1, Meaning::HitKind | Meaning::Facing));
            let t = needs_t.then(|| self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]));
            let front = needs_front.then(|| self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]));
            let bary = body
                .candidates
                .iter()
                .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
                .then(|| self.query_barycentrics(c, rq, false));
            for &(reg, meaning) in body.candidates {
                let v = match meaning {
                    Meaning::T => self.as_int(t.ok_or("candidate t not read")?),
                    Meaning::HitKind => self.hit_kind(c, front.ok_or("candidate front not read")?),
                    Meaning::Hit | Meaning::Instance => one,
                    Meaning::BaryI | Meaning::BaryJ => {
                        let [bi, bj] = bary.ok_or("barycentrics not read")?;
                        self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                    }
                    Meaning::Zero => zero,
                    Meaning::Facing => {
                        let f = front.ok_or("candidate front not read")?;
                        let plus = self.s.m.f32(1.0f32.to_bits());
                        let minus = self.s.m.f32((-1.0f32).to_bits());
                        let facing = self.s.m.select(c, f, plus, minus);
                        self.as_int(facing)
                    }
                    Meaning::CommittedTOrEntry | Meaning::Offset | Meaning::Stack => {
                        return Err("a candidate register the query cannot give");
                    }
                };
                regs.push(Reg::V(reg));
                values.push((v, zero));
            }
            let cand_fields: Vec<Reg> = s.candidate_fields().into_iter().collect();
            if !cand_fields.is_empty() {
                for (reg, v) in cand_fields.into_iter().zip(self.query_fields(c, rq, false).0) {
                    regs.push(reg);
                    values.push((v, zero));
                }
            }
        }
        let out = self.end_guarded(gate, &values);
        for (reg, v) in regs.into_iter().zip(out) {
            self.write_placed(inst, reg, v, guard);
        }
        for &(reg, meaning) in body.scalars {
            let v = self.s.m.i32(u32::from(meaning == Meaning::Instance));
            self.write_placed(inst, Reg::S(reg), v, None);
        }
        Ok(())
    }

    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value (or, for the 20 `RTShadowTrace32*` sun-shadow shaders, where native
    /// `emit_sun_alpha_commits()` approves paths 2 & 3), under J's guard. On
    /// `ACCEPT_FIRST_HIT_AND_END_SEARCH` sites, clears `PROCEED` on committed lanes so
    /// `sites::body_loop` breaks straight to `out` without re-entering `Proceed()`.
    fn ray_commit(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let bs = self.open_backface_split(s)?;
        let void = self.s.t.void;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision)).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let accept_first = site.flags & sites::ACCEPT_FIRST_HIT_AND_END_SEARCH != 0;
        let prev_flag = if accept_first {
            let f = inst.read(s.proceed()).ok_or("an unread ray-query proceed flag at commit")?;
            Some(self.i32_of(f)?)
        } else {
            None
        };
        let c = self.cur;
        let (p, value) = match body.commit {
            sites::Commit::Eq(k) => (pred::EQ, k),
            sites::Commit::Ne(k) => (pred::NE, k),
        };
        let want = self.s.m.i32(value);
        let console_yes = self.s.m.cmp(c, p, d, want);
        let yes = if sun_leaf_alpha_enabled() && sites::is_sun_leaf_alpha_site(s.site) {
            let records = self.sun_body_records(b, i)?;
            let sampler = self.sun_body_sampler(b, i)?;
            self.emit_sun_alpha_commits(rq, guard, console_yes, records, sampler)?
        } else {
            match guard {
                Some(g) => self.s.m.bin(c, Bin::And, g, console_yes),
                None => console_yes,
            }
        };
        let yes = if let Some(bs) = bs {
            let tru = self.s.m.bool(true);
            let not_fast = self.s.m.bin(self.cur, Bin::Xor, bs.fast, tru);
            self.s.m.bin(self.cur, Bin::And, not_fast, yes)
        } else {
            yes
        };
        let dec_blk = self.cur;
        let (commit, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(dec_blk, Term::CondBr(yes, commit, join));
        self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
        if sites::counted() && !sites::is_dynamic(s.site) {
            self.body_count(commit, s, 2);
        }
        self.s.m.terminate(commit, Term::Br(join));
        self.cur = join;
        if let Some(prev) = prev_flag {
            let zero = self.s.m.i32(0);
            let keep_going = self.s.m.select(join, yes, zero, prev);
            self.write_placed(inst, s.proceed(), keep_going, guard);
        }
        Ok(())
    }

    /// Resolves the candidate body's own `records` (`R`) view heap slot (at byte offset
    /// `+0x100` in the body's `RootType::Table` parameter, which is distinct from `site.view`'s
    /// TLAS table parameter!) by walking backward from `Kind::Commit` `(b, i)` to
    /// `Kind::Candidate`, matching `sun_body_sampler`.
    fn sun_body_records(&mut self, b: usize, i: usize) -> Result<V, Why> {
        let mut work = vec![(b, i)];
        let mut seen = vec![false; self.x.p.blocks.len()];
        let mut found: Option<((usize, usize), u8)> = None;
        'search: while let Some((cb, limit)) = work.pop() {
            let blk = &self.x.p.blocks[cb];
            for ci in (0..limit.min(blk.insts.len())).rev() {
                if let Some(syn) = sites::Synthetic::of(&blk.insts[ci].machine)
                    && syn.kind == Kind::Candidate
                {
                    continue 'search;
                }
                if let Some(super::Source::Loaded { load, first }) =
                    self.descriptors.get(&((cb, ci), false))
                    && let Some(a) = self.scalar.get(load)
                    && self
                        .x
                        .native
                        .layout
                        .get(a.param)
                        .is_some_and(|rp| rp.root == RootType::Table)
                    && a.offset.checked_add(4 * u32::from(*first)) == Some(0x100)
                {
                    found = Some((*load, *first));
                    break 'search;
                }
            }
            if !std::mem::replace(&mut seen[cb], true) {
                for &pred_b in &blk.preds {
                    if !seen[pred_b] {
                        work.push((pred_b, self.x.p.blocks[pred_b].insts.len()));
                    }
                }
            }
        }
        let (load, first) = found.ok_or("a sun alpha commit site has no candidate-body +0x100 records load")?;
        let raw = self.heap_index(load, first, false)?;
        if crate::emit::direct_sm66_bindless() {
            Ok(emit_sun_indirection_or_clamp(
                &mut self.s,
                self.cur,
                raw,
                crate::emit::shader::indirection_table_enabled(),
                true,
                crate::emit::shader::view_title_limit(),
            ))
        } else {
            // Strip `LARP_PACKED_T252` high shift/in-heap bits (`TABLE_SLOT_MASK`) so
            // `heap_handle` and `shift_at` receive the physical view-heap slot rather than
            // clamping a shifted `t252` entry to `NULL_SLOT`.
            let (_, slot, _) = self.in_heap(raw);
            Ok(slot)
        }
    }

    /// Finds and binds the candidate body's own `SamplerState` handle (matching
    /// `sun_leaf_alpha.hlsli`'s `s` parameter — e.g. global static sampler in `space2`, never
    /// an unbound `space0` slot) by walking backward from `Kind::Commit` `(b, i)` to
    /// `Kind::Candidate`.
    fn sun_body_sampler(&mut self, b: usize, i: usize) -> Result<V, Why> {
        let mut work = vec![(b, i)];
        let mut seen = vec![false; self.x.p.blocks.len()];
        let mut found: Option<((usize, usize), super::Source)> = None;
        'search: while let Some((cb, limit)) = work.pop() {
            let blk = &self.x.p.blocks[cb];
            for ci in (0..limit.min(blk.insts.len())).rev() {
                if let Some(syn) = sites::Synthetic::of(&blk.insts[ci].machine)
                    && syn.kind == Kind::Candidate
                {
                    continue 'search;
                }
                if let Some(ss) = self.descriptors.get(&((cb, ci), true)) {
                    found = Some(((cb, ci), (*ss).clone()));
                    break 'search;
                }
            }
            if !std::mem::replace(&mut seen[cb], true) {
                for &pred_b in &blk.preds {
                    if !seen[pred_b] {
                        work.push((pred_b, self.x.p.blocks[pred_b].insts.len()));
                    }
                }
            }
        }
        let ((sb, si), ss) = found.ok_or("a sun alpha commit site has no candidate-body sampler")?;
        self.handle((sb, si), &ss, true, (14, 0))
    }

    /// Resolves a record's 27-bit virtual view heap slot (`word & 0x07FFFFFFu`) without
    /// shifting past 32 bits, matching `sun_leaf_alpha.hlsli::sun_leaf_slot()`.
    fn sun_resolve_virt_slot(&mut self, block: usize, word: V) -> V {
        let mask27 = self.s.m.i32(0x07FF_FFFF);
        let idx = self.s.m.bin(block, Bin::And, word, mask27);
        emit_sun_indirection_or_clamp(
            &mut self.s,
            block,
            idx,
            crate::emit::shader::indirection_table_enabled(),
            crate::emit::direct_sm66_bindless(),
            crate::emit::shader::view_title_limit(),
        )
    }

    /// Native DXIL parity with `shaders/replace/sun_leaf_alpha.hlsli::sun_alpha_commits()`
    /// for the 20 `RTShadowTrace32*` sun-shadow shaders. Uses strictly bitwise IEEE-754
    /// threshold checks (zero `isfinite()` / `fcmp` on threshold).
    fn emit_sun_alpha_commits(
        &mut self,
        rq: V,
        guard: Option<V>,
        console_yes: V,
        records: V,
        sampler_h: V,
    ) -> Result<V, Why> {
        sites::note_sun_alpha_site_emitted();
        let i1 = self.s.t.i1;
        let i32t = self.s.t.i32;
        let f32t = self.s.t.f32;
        let entry = self.cur;
        let (alpha_check, alpha_test, alpha_face, alpha_sample, uv_f32_blk, uv_snorm_blk, alpha_interp, merge) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        let fls = self.s.m.bool(false);
        let mut merge_in: Vec<(V, usize)> = Vec::with_capacity(5);
        match guard {
            Some(g) => {
                self.s.m.terminate(entry, Term::CondBr(g, alpha_check, merge));
                merge_in.push((fls, entry));
            }
            None => {
                self.s.m.terminate(entry, Term::Br(alpha_check));
            }
        }

        let ret_i32 = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let iu = self.s.m.undef(i32t);
        let fu = self.s.m.undef(f32t);
        let align4 = self.s.m.i32(4);
        let max_off = self.s.m.i32(2_147_483_584);
        let align_mask = self.s.m.i32(!3u32);
        let mask1 = self.s.m.i8(1);
        let mask2 = self.s.m.i8(3);
        let mask4 = self.s.m.i8(15);
        let zero_i = self.s.m.i32(0);

        let sun_off = |s: &mut crate::emit::shader::Shader, b: usize, shift: V, off: V| -> V {
            let clamped_raw = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[off, max_off]);
            let clamped = s.m.bin(b, Bin::And, clamped_raw, align_mask);
            let sum = s.m.bin(b, Bin::Add, clamped, shift);
            let wrapped = s.m.cmp(b, pred::IULT, sum, shift);
            s.m.select(b, wrapped, clamped, sum)
        };
        let raw_load = |s: &mut crate::emit::shader::Shader, b: usize, h: V, byte: V, mask: V| -> V {
            s.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                ret_i32,
                139,
                &[h, byte, iu, mask, align4],
            )
        };

        // Helper block position for `shift_at` inside `alpha_check`.
        self.cur = alpha_check;
        let rec_h = self.s.heap_handle(alpha_check, records, false, false, (11, 0));
        let rec_shift = self.shift_at(records);
        // DXIL op 214 = `RayQuery_CandidateInstanceContributionToHitGroupIndex`
        // (`Field::Contribution`; op 202 is `CandidateInstanceID`, NOT contribution!).
        let contrib = self.s.op(alpha_check, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 214, &[rq]);
        let geom = self.s.op(alpha_check, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 203, &[rq]);
        let m3fff = self.s.m.i32(0x3FFF);
        let contrib_lo = self.s.m.bin(alpha_check, Bin::And, contrib, m3fff);
        let r = self.s.m.bin(alpha_check, Bin::Add, contrib_lo, geom);
        let k116 = self.s.m.i32(116);
        let at = self.s.m.bin(alpha_check, Bin::Mul, r, k116);
        let k4 = self.s.m.i32(4);
        let at_p4 = self.s.m.bin(alpha_check, Bin::Add, at, k4);
        let off_p4 = sun_off(&mut self.s, alpha_check, rec_shift, at_p4);
        let flags_r = raw_load(&mut self.s, alpha_check, rec_h, off_p4, mask1);
        let flags_w = self.s.m.extract(alpha_check, flags_r, 0);
        let k32 = self.s.m.i32(32);
        let bit5 = self.s.m.bin(alpha_check, Bin::And, flags_w, k32);
        let is_path_23 = self.s.m.cmp(alpha_check, pred::EQ, bit5, zero_i);
        // Path 1 (`bit 5` set) keeps the console's decision untouched.
        self.s.m.terminate(alpha_check, Term::CondBr(is_path_23, alpha_test, merge));
        merge_in.push((console_yes, alpha_check));

        // Path 2/3: check `R[r] & 0x3C000` and bitwise IEEE-754 `!(0.0f < threshold)`
        // (exact IEEE-754: `0.0f < threshold` iff `(bits.wrapping_sub(1)) < 0x7F80_0000`).
        let off_at = sun_off(&mut self.s, alpha_test, rec_shift, at);
        let kinds_r = raw_load(&mut self.s, alpha_test, rec_h, off_at, mask1);
        let kinds = self.s.m.extract(alpha_test, kinds_r, 0);
        let k84 = self.s.m.i32(84);
        let at_p84 = self.s.m.bin(alpha_test, Bin::Add, at, k84);
        let off_p84 = sun_off(&mut self.s, alpha_test, rec_shift, at_p84);
        let thresh_r = raw_load(&mut self.s, alpha_test, rec_h, off_p84, mask1);
        let thresh_bits = self.s.m.extract(alpha_test, thresh_r, 0);
        let k_skip = self.s.m.i32(0x3C000);
        let skip_bits = self.s.m.bin(alpha_test, Bin::And, kinds, k_skip);
        let skip_kind = self.s.m.cmp(alpha_test, pred::NE, skip_bits, zero_i);
        let one_i = self.s.m.i32(1);
        let thresh_m1 = self.s.m.bin(alpha_test, Bin::Sub, thresh_bits, one_i);
        let pos_inf = self.s.m.i32(0x7F80_0000);
        let thresh_pos = self.s.m.cmp(alpha_test, pred::IULT, thresh_m1, pos_inf);
        let tru = self.s.m.bool(true);
        let not_pos = self.s.m.bin(alpha_test, Bin::Xor, thresh_pos, tru);
        let no_test = self.s.m.bin(alpha_test, Bin::Or, skip_kind, not_pos);
        let k7 = self.s.m.i32(7);
        let k3 = self.s.m.i32(3);
        let kind_lo = self.s.m.bin(alpha_test, Bin::And, kinds, k7);
        let whole = self.s.m.cmp(alpha_test, pred::EQ, kind_lo, k3);
        self.s.m.terminate(alpha_test, Term::CondBr(no_test, merge, alpha_face));
        merge_in.push((whole, alpha_test));

        // Path 3 (`!whole`): reject decals (`bit 9`) and back-face one-sided (`!front && !bit 8`).
        let cand_front = self.s.op(alpha_face, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]);
        let k512 = self.s.m.i32(512);
        let decal_bits = self.s.m.bin(alpha_face, Bin::And, kinds, k512);
        let is_decal = self.s.m.cmp(alpha_face, pred::NE, decal_bits, zero_i);
        let k256 = self.s.m.i32(256);
        let two_bits = self.s.m.bin(alpha_face, Bin::And, kinds, k256);
        let not_two_sided = self.s.m.cmp(alpha_face, pred::EQ, two_bits, zero_i);
        let back_face = self.s.m.bin(alpha_face, Bin::Xor, cand_front, tru);
        let back_one_sided = self.s.m.bin(alpha_face, Bin::And, back_face, not_two_sided);
        let bad_face = self.s.m.bin(alpha_face, Bin::Or, is_decal, back_one_sided);
        let not_whole = self.s.m.bin(alpha_face, Bin::Xor, whole, tru);
        let reject_p3 = self.s.m.bin(alpha_face, Bin::And, not_whole, bad_face);
        self.s.m.terminate(alpha_face, Term::CondBr(reject_p3, merge, alpha_sample));
        merge_in.push((fls, alpha_face));

        // Fetch `rec4` (`R[r]+4..+16`), triangle cluster vertex indices, and stream header.
        self.cur = alpha_sample;
        let rec4 = raw_load(&mut self.s, alpha_sample, rec_h, off_p4, mask4);
        let rec4_x = self.s.m.extract(alpha_sample, rec4, 0);
        let rec4_z = self.s.m.extract(alpha_sample, rec4, 2);
        let rec4_w = self.s.m.extract(alpha_sample, rec4, 3);
        let k6 = self.s.m.i32(6);
        let sw_sh = self.s.m.bin(alpha_sample, Bin::LShr, rec4_x, k6);
        let sw_bit = self.s.m.bin(alpha_sample, Bin::And, sw_sh, one_i);
        let swapped = self.s.m.cmp(alpha_sample, pred::EQ, sw_bit, one_i);

        let geo_slot = self.sun_resolve_virt_slot(alpha_sample, rec4_z);
        let uv_slot = self.sun_resolve_virt_slot(alpha_sample, rec4_w);
        let geo_h = self.s.heap_handle(alpha_sample, geo_slot, false, true, (11, 0));
        let geo_shift = self.shift_at(geo_slot);
        let head_off = sun_off(&mut self.s, alpha_sample, geo_shift, zero_i);
        let head_r = raw_load(&mut self.s, alpha_sample, geo_h, head_off, mask2);
        let head_x = self.s.m.extract(alpha_sample, head_r, 0);
        let head_y = self.s.m.extract(alpha_sample, head_r, 1);
        let hx_sh = self.s.m.bin(alpha_sample, Bin::Shl, head_x, k4);
        let k_words = self.s.m.i32(2_097_136);
        let hx_m = self.s.m.bin(alpha_sample, Bin::And, hx_sh, k_words);
        let k12 = self.s.m.i32(12);
        let words = self.s.m.bin(alpha_sample, Bin::Or, hx_m, k12);

        let primitive = self.s.op(alpha_sample, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 204, &[rq]);
        let two_i = self.s.m.i32(2);
        let prim_sh = self.s.m.bin(alpha_sample, Bin::Shl, primitive, two_i);
        let p_at = self.s.m.bin(alpha_sample, Bin::Add, prim_sh, words);
        let p_off = sun_off(&mut self.s, alpha_sample, geo_shift, p_at);
        let p_r = raw_load(&mut self.s, alpha_sample, geo_h, p_off, mask1);
        let pv = self.s.m.extract(alpha_sample, p_r, 0);
        let k17 = self.s.m.i32(17);
        let cl_sh = self.s.m.bin(alpha_sample, Bin::LShr, pv, k17);
        let k32752 = self.s.m.i32(32_752);
        let cl_m = self.s.m.bin(alpha_sample, Bin::And, cl_sh, k32752);
        let cluster = self.s.m.bin(alpha_sample, Bin::Add, k12, cl_m);
        let cl_off = sun_off(&mut self.s, alpha_sample, geo_shift, cluster);
        let cl_r = raw_load(&mut self.s, alpha_sample, geo_h, cl_off, mask2);
        let cl_x = self.s.m.extract(alpha_sample, cl_r, 0);
        let cl_y = self.s.m.extract(alpha_sample, cl_r, 1);
        let hy_sh = self.s.m.bin(alpha_sample, Bin::Shl, head_y, two_i);
        let list_base = self.s.m.bin(alpha_sample, Bin::Add, words, hy_sh);
        let clx_sh = self.s.m.bin(alpha_sample, Bin::Shl, cl_x, two_i);
        let k65536 = self.s.m.i32(65_536);
        let clx_m = self.s.m.bin(alpha_sample, Bin::And, clx_sh, k65536);
        let k65535 = self.s.m.i32(65_535);
        let cly_m = self.s.m.bin(alpha_sample, Bin::And, cl_y, k65535);
        let cl_comb = self.s.m.bin(alpha_sample, Bin::Or, clx_m, cly_m);
        let cl_comb_sh = self.s.m.bin(alpha_sample, Bin::Shl, cl_comb, one_i);
        let list = self.s.m.bin(alpha_sample, Bin::Add, list_base, cl_comb_sh);

        let k254 = self.s.m.i32(254);
        let k16 = self.s.m.i32(16);
        let k13 = self.s.m.i32(13);
        let load_vtx = |s: &mut crate::emit::shader::Shader, sh_off: V| -> V {
            let vtx_at = s.m.bin(alpha_sample, Bin::Add, list, sh_off);
            let off = sun_off(s, alpha_sample, geo_shift, vtx_at);
            let w_r = raw_load(s, alpha_sample, geo_h, off, mask1);
            let w = s.m.extract(alpha_sample, w_r, 0);
            let hi_bit = s.m.bin(alpha_sample, Bin::LShr, vtx_at, one_i);
            let is_hi = s.m.bin(alpha_sample, Bin::And, hi_bit, one_i);
            let is_hi_b = s.m.cmp(alpha_sample, pred::EQ, is_hi, one_i);
            let hi = s.m.bin(alpha_sample, Bin::LShr, w, k16);
            let lo = s.m.bin(alpha_sample, Bin::And, w, k65535);
            s.m.select(alpha_sample, is_hi_b, hi, lo)
        };
        let p_l1 = self.s.m.bin(alpha_sample, Bin::Shl, pv, one_i);
        let o0 = self.s.m.bin(alpha_sample, Bin::And, p_l1, k254);
        let p_r6 = self.s.m.bin(alpha_sample, Bin::LShr, pv, k6);
        let o1 = self.s.m.bin(alpha_sample, Bin::And, p_r6, k254);
        let p_r13 = self.s.m.bin(alpha_sample, Bin::LShr, pv, k13);
        let o2 = self.s.m.bin(alpha_sample, Bin::And, p_r13, k254);
        let corner0 = load_vtx(&mut self.s, o0);
        let corner1 = load_vtx(&mut self.s, o1);
        let corner2 = load_vtx(&mut self.s, o2);
        let c0 = self.s.m.select(alpha_sample, swapped, corner2, corner0);
        let c2 = self.s.m.select(alpha_sample, swapped, corner0, corner2);

        let uv_h = self.s.heap_handle(alpha_sample, uv_slot, false, true, (11, 0));
        let uv_shift = self.shift_at(uv_slot);
        let st_off = sun_off(&mut self.s, alpha_sample, uv_shift, k12);
        let st_r = raw_load(&mut self.s, alpha_sample, uv_h, st_off, mask1);
        let stream = self.s.m.extract(alpha_sample, st_r, 0);
        let k15 = self.s.m.i32(15);
        let st_kind = self.s.m.bin(alpha_sample, Bin::And, stream, k15);
        let floats = self.s.m.cmp(alpha_sample, pred::EQ, st_kind, two_i);
        let k3_sh = self.s.m.bin(alpha_sample, Bin::LShr, stream, k3);
        let k60 = self.s.m.i32(60);
        let stride = self.s.m.bin(alpha_sample, Bin::And, k3_sh, k60);
        let k7_sh = self.s.m.bin(alpha_sample, Bin::LShr, stream, k7);
        let k_first = self.s.m.i32(33_554_428);
        let first = self.s.m.bin(alpha_sample, Bin::And, k7_sh, k_first);
        let k_vtx = self.s.m.i32(0x00FF_FFFF);
        let uv_byte = |s: &mut crate::emit::shader::Shader, corner: V| -> V {
            let cm = s.m.bin(alpha_sample, Bin::And, corner, k_vtx);
            let mul = s.m.bin(alpha_sample, Bin::Mul, cm, stride);
            let add = s.m.bin(alpha_sample, Bin::Add, mul, first);
            sun_off(s, alpha_sample, uv_shift, add)
        };
        let uv_off0 = uv_byte(&mut self.s, c0);
        let uv_off1 = uv_byte(&mut self.s, corner1);
        let uv_off2 = uv_byte(&mut self.s, c2);
        self.s.m.terminate(alpha_sample, Term::CondBr(floats, uv_f32_blk, uv_snorm_blk));

        // Branch A: 2x f32 UV.
        let mut f_uv = [fu; 6];
        for (idx, off) in [uv_off0, uv_off1, uv_off2].into_iter().enumerate() {
            let r2 = raw_load(&mut self.s, uv_f32_blk, uv_h, off, mask2);
            let x = self.s.m.extract(uv_f32_blk, r2, 0);
            let y = self.s.m.extract(uv_f32_blk, r2, 1);
            f_uv[idx * 2] = self.s.m.cast(uv_f32_blk, Cast::Bitcast, x, f32t);
            f_uv[idx * 2 + 1] = self.s.m.cast(uv_f32_blk, Cast::Bitcast, y, f32t);
        }
        self.s.m.terminate(uv_f32_blk, Term::Br(alpha_interp));

        // Branch B: 2x snorm16 UV * scale at +124.
        let k124 = self.s.m.i32(124);
        let sc_off = sun_off(&mut self.s, uv_snorm_blk, uv_shift, k124);
        let sc_r = raw_load(&mut self.s, uv_snorm_blk, uv_h, sc_off, mask1);
        let sc_w = self.s.m.extract(uv_snorm_blk, sc_r, 0);
        let scale = self.s.m.cast(uv_snorm_blk, Cast::Bitcast, sc_w, f32t);
        let inv_32767 = self.s.m.f32((1.0f32 / 32767.0f32).to_bits());
        let neg_one = self.s.m.f32((-1.0f32).to_bits());
        let mut s_uv = [fu; 6];
        for (idx, off) in [uv_off0, uv_off1, uv_off2].into_iter().enumerate() {
            let r1 = raw_load(&mut self.s, uv_snorm_blk, uv_h, off, mask1);
            let w = self.s.m.extract(uv_snorm_blk, r1, 0);
            let lx = self.s.m.bin(uv_snorm_blk, Bin::Shl, w, k16);
            let ix = self.s.m.bin(uv_snorm_blk, Bin::AShr, lx, k16);
            let iy = self.s.m.bin(uv_snorm_blk, Bin::AShr, w, k16);
            let fx = self.s.m.cast(uv_snorm_blk, Cast::SiToFp, ix, f32t);
            let fy = self.s.m.cast(uv_snorm_blk, Cast::SiToFp, iy, f32t);
            let nx = self.s.m.bin(uv_snorm_blk, Bin::Mul, fx, inv_32767);
            let ny = self.s.m.bin(uv_snorm_blk, Bin::Mul, fy, inv_32767);
            let cx = self.s.op(uv_snorm_blk, "binary.f32", Attr::ReadNone, f32t, 35, &[nx, neg_one]);
            let cy = self.s.op(uv_snorm_blk, "binary.f32", Attr::ReadNone, f32t, 35, &[ny, neg_one]);
            s_uv[idx * 2] = self.s.m.bin(uv_snorm_blk, Bin::Mul, scale, cx);
            s_uv[idx * 2 + 1] = self.s.m.bin(uv_snorm_blk, Bin::Mul, scale, cy);
        }
        self.s.m.terminate(uv_snorm_blk, Term::Br(alpha_interp));

        // Interpolate UVs with candidate barycentrics (op 193), transform via R[r]+68..+80,
        // wrap with frac() (op 22), sample alpha from NonUniform Texture2D at s3 LOD 0.0.
        let mut uvs = [fu; 6];
        for k in 0..6 {
            let phi = self.s.m.phi(alpha_interp, f32t);
            self.s.m.set_phi(phi, vec![(f_uv[k], uv_f32_blk), (s_uv[k], uv_snorm_blk)]);
            uvs[k] = phi;
        }
        let [bx, by] = emit_query_barycentrics(&mut self.s, alpha_interp, rq, false);
        let one_f = self.s.m.f32(1.0f32.to_bits());
        let w0a = self.s.m.bin(alpha_interp, Bin::Sub, one_f, bx);
        let w0 = self.s.m.bin(alpha_interp, Bin::Sub, w0a, by);
        let interp = |s: &mut crate::emit::shader::Shader, c0v: V, c1v: V, c2v: V| -> V {
            let t0 = s.m.bin(alpha_interp, Bin::Mul, c0v, w0);
            let t1 = s.m.bin(alpha_interp, Bin::Mul, c1v, bx);
            let t2 = s.m.bin(alpha_interp, Bin::Mul, c2v, by);
            let t01 = s.m.bin(alpha_interp, Bin::Add, t0, t1);
            s.m.bin(alpha_interp, Bin::Add, t01, t2)
        };
        let u = interp(&mut self.s, uvs[0], uvs[2], uvs[4]);
        let v = interp(&mut self.s, uvs[1], uvs[3], uvs[5]);
        let k68 = self.s.m.i32(68);
        let at_p68 = self.s.m.bin(alpha_interp, Bin::Add, at, k68);
        let off_p68 = sun_off(&mut self.s, alpha_interp, rec_shift, at_p68);
        let fit_r = raw_load(&mut self.s, alpha_interp, rec_h, off_p68, mask4);
        let fit_f = |s: &mut crate::emit::shader::Shader, lane: u32| -> V {
            let raw = s.m.extract(alpha_interp, fit_r, lane);
            s.m.cast(alpha_interp, Cast::Bitcast, raw, f32t)
        };
        let fx = fit_f(&mut self.s, 0);
        let fy = fit_f(&mut self.s, 1);
        let fz = fit_f(&mut self.s, 2);
        let fw = fit_f(&mut self.s, 3);
        let tu0 = self.s.m.bin(alpha_interp, Bin::Mul, fx, u);
        let tu = self.s.m.bin(alpha_interp, Bin::Add, tu0, fz);
        let tv0 = self.s.m.bin(alpha_interp, Bin::Mul, fy, v);
        let tv = self.s.m.bin(alpha_interp, Bin::Add, tv0, fw);
        let wu = self.s.op(alpha_interp, "unary.f32", Attr::ReadNone, f32t, 22, &[tu]);
        let wv = self.s.op(alpha_interp, "unary.f32", Attr::ReadNone, f32t, 22, &[tv]);

        let k52 = self.s.m.i32(52);
        let at_p52 = self.s.m.bin(alpha_interp, Bin::Add, at, k52);
        let off_p52 = sun_off(&mut self.s, alpha_interp, rec_shift, at_p52);
        let img_r = raw_load(&mut self.s, alpha_interp, rec_h, off_p52, mask1);
        let img_w = self.s.m.extract(alpha_interp, img_r, 0);
        let img_slot = self.sun_resolve_virt_slot(alpha_interp, img_w);
        let tex_h = self.s.heap_handle(alpha_interp, img_slot, false, true, (2, 0x409));
        let sh = sampler_h;
        let zero_f = self.s.m.f32(0);
        let sample_r = self.s.op(
            alpha_interp,
            "sampleLevel.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            62,
            &[tex_h, sh, wu, wv, fu, fu, zero_i, zero_i, iu, zero_f],
        );
        let alpha = self.s.m.extract(alpha_interp, sample_r, 3);
        let threshold = self.s.m.cast(alpha_interp, Cast::Bitcast, thresh_bits, f32t);
        let alpha_pass = self.s.m.cmp(alpha_interp, pred::OGE, alpha, threshold);
        self.s.m.terminate(alpha_interp, Term::Br(merge));
        merge_in.push((alpha_pass, alpha_interp));

        let final_yes = self.s.m.phi(merge, i1);
        self.s.m.set_phi(final_yes, merge_in);
        self.cur = merge;
        Ok(final_yes)
    }

    /// Reads committed ray-query state only for traced lanes (`run`), and branches on
    /// `COMMITTED_TRIANGLE_HIT` before reading ALL committed getters including `CommittedRayT`
    /// (`entry -> test -> read -> join`) across all vendors including NVIDIA (`V7-A3`).
    /// On a miss, only `CommittedStatus` (184) executes; `CommittedRayT` (200),
    /// `CommittedTriangleFrontFace` (192), barycentrics (194), and instance/geometry/primitive
    /// getters (207-210, 215) execute strictly inside the hit-guarded block (`04-jaxe` `6a57cb3`).
    fn committed_record(
        &mut self,
        entry: usize,
        run: V,
        rq: V,
        needs_t: bool,
        needs_front: bool,
        needs_geometry: bool,
        needs_bary: bool,
        needs_fields: bool,
    ) -> (usize, Vec<V>) {
        emit_committed_record(
            &mut self.s,
            entry,
            run,
            rq,
            needs_t,
            needs_front,
            needs_geometry,
            needs_bary,
            needs_fields,
        )
    }

    /// At X', under the guard: the outputs and the committed field registers from the
    /// committed hit, in lanes that traced; a miss elsewhere. Diagnostics builds count the
    /// hits and keep samples of them.
    fn ray_committed(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let (rq, traced, ray) = self.open_query(s)?;
        let (hit_origin, world_origin, miss_sentinel_in) = self
            .ray_queries
            .get(&s.site)
            .map(|q| (q.hit_origin.clone(), q.world_origin, q.committed_sentinel))
            .unwrap_or_else(|| {
                let z = self.s.m.f32(0);
                (HitOrigin::Single(s.site), [z, z, z], self.s.m.i32(COMMITTED_HIT_SENTINEL))
            });
        let i32t = self.s.t.i32;
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let counted = sites::counted() && !sites::is_dynamic(s.site);
        let extended = site.extended_fields();
        let needs_t = counted || site.outputs.iter().any(|o| o.1 == Meaning::CommittedTOrEntry);
        let needs_front = counted || site.outputs.iter().any(|o| o.1 == Meaning::HitKind);
        let needs_bary = site.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let commit_fields: Vec<Reg> = s.committed_fields().into_iter().collect();
        let needs_fields = counted || extended || !commit_fields.is_empty();
        let ext_view = if extended {
            Some(self.view_index(s, site)?.0)
        } else {
            None
        };
        let bs = self.open_backface_split(s)?;
        let (j, out, sentinel_phi) = if let Some(bs) = bs {
            // Fast path reads the nearest back face directly from `E`'s phis (zero
            // `rayQuery_StateScalar` calls). Untraced lanes also carry `fast=true` with
            // `(hit=false, t=0.0)`, so `fast=false` strictly implies `traced=true` and
            // `traced` dies at `E`.
            let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
            let (fb_blk, merge_blk) = (self.s.m.new_block(), self.s.m.new_block());
            let fls = self.s.m.bool(false);
            let tru = self.s.m.bool(true);
            let one = self.s.m.i32(COMMITTED_HIT_VALUE);
            let zero = self.s.m.i32(COMMITTED_HIT_SENTINEL);
            let no_t = self.s.m.f32(0);
            let (fast_pred, fast_hit, fast_t) = if let Some(g) = guard {
                let fast_blk = self.s.m.new_block();
                self.s.m.terminate(c, Term::CondBr(bs.fast, fast_blk, fb_blk));
                let fh = self.s.m.select(fast_blk, g, bs.fast_back_hit, fls);
                let ft = needs_t.then(|| self.s.m.select(fast_blk, g, bs.fast_back_t, no_t));
                self.s.m.terminate(fast_blk, Term::Br(merge_blk));
                (fast_blk, fh, ft)
            } else {
                // Direct edge `c -> merge_blk` with zero intermediate `fast_blk`.
                self.s.m.terminate(c, Term::CondBr(bs.fast, merge_blk, fb_blk));
                (c, bs.fast_back_hit, needs_t.then_some(bs.fast_back_t))
            };

            let fb_run = guard.unwrap_or(tru);
            let (fb_join, fb_phis) =
                self.committed_record(fb_blk, fb_run, rq, needs_t, false, false, false, false);
            self.s.m.terminate(fb_join, Term::Br(merge_blk));

            let hit_phi = self.s.m.phi(merge_blk, i1);
            self.s.m.set_phi(hit_phi, vec![(fast_hit, fast_pred), (fb_phis[0], fb_join)]);
            let sent = self.s.m.select(merge_blk, hit_phi, one, zero);
            let mut phis = Vec::with_capacity(1 + usize::from(needs_t));
            phis.push(hit_phi);
            if let Some(ft) = fast_t {
                let t_phi = self.s.m.phi(merge_blk, f32t);
                self.s.m.set_phi(t_phi, vec![(ft, fast_pred), (fb_phis[1], fb_join)]);
                phis.push(t_phi);
            }
            STAT_RAYQUERY_PHI_HIT_ORIGIN.fetch_add(1, Ordering::Relaxed);
            (merge_blk, phis, sent)
        } else if extended {
            let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
            let test = self.s.m.new_block();
            let read = self.s.m.new_block();
            let join = self.s.m.new_block();
            self.s.m.terminate(c, Term::CondBr(run, test, join));
            let status = self.s.op(test, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
            let one = self.s.m.i32(COMMITTED_HIT_VALUE);
            let hit = self.s.m.cmp(test, pred::EQ, status, one);
            self.s.m.terminate(test, Term::CondBr(hit, read, join));
            let (fls, tru, zero, no_t) = (
                self.s.m.bool(false),
                self.s.m.bool(true),
                self.s.m.i32(0),
                self.s.m.f32(0),
            );
            // Fetch only the 3 pool-lookup keys before `pool_triangle_positions`, deferring
            // `t`, `front`, `bary`, `id`, `contrib`, and `ObjectToWorld` (12 floats) until
            // after the 4-stage pool loads so ~15 VGPRs stay out of the pool live set.
            let index = self.s.op(read, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 207, &[rq]);
            let geom = self.s.op(read, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 209, &[rq]);
            let prim = self.s.op(read, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 210, &[rq]);
            self.cur = read;
            let corners = if site.needs_triangle_vertices() {
                if let Some(p) = self.s.ray_query_committed_triangle_positions(self.cur, rq) {
                    std::array::from_fn(|k| p[CORNERS[k / 3] * 3 + (k % 3)])
                } else if use_nvapi_op98(&self.s) {
                    let (counter, stores) = self.s.nvapi_handles();
                    sites::nvapi_op98_triangle_positions(&mut self.s, self.cur, rq, [counter, stores])
                } else {
                    let mut query = PoolQuery { s: &mut self.s, cur: self.cur };
                    let out = query.pool_triangle_positions(rq, tru, ext_view.expect("ext_view"), [index, geom, prim]);
                    self.cur = query.cur;
                    out
                }
            } else {
                [self.s.m.f32(0); 9]
            };
            let end = self.cur;
            let mut vals = Vec::new();
            if needs_t {
                let tv = self.s.op(end, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
                vals.push((tv, no_t, no_t));
            }
            if needs_front {
                let fv = self.s.op(end, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
                vals.push((fv, fls, fls));
            }
            if counted {
                vals.push((geom, zero, zero));
            }
            if needs_bary {
                vals.extend(self.query_barycentrics(end, rq, true).map(|v| (v, no_t, no_t)));
            }
            let id = self.s.op(end, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 208, &[rq]);
            let contrib = self.s.op(end, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 215, &[rq]);
            let eight = self.s.m.i32(8);
            let geom_shl = self.s.m.bin(end, Bin::Shl, geom, eight);
            let mut flds = Vec::with_capacity(26);
            flds.extend([id, contrib, index, geom_shl, prim]);
            flds.extend(self.emit_object_to_world_and_pack_corners(end, rq, corners));
            STAT_RAYQUERY_EXT_DEFER.fetch_add(1, Ordering::Relaxed);
            vals.extend(flds.into_iter().map(|v| (v, zero, zero)));
            self.s.m.terminate(end, Term::Br(join));
            let hit_phi_state = emit_hit_origin_sentinel_phi(
                &mut self.s,
                join,
                hit_origin,
                world_origin,
                tru,
                one,
                miss_sentinel_in,
                end,
                Some((fls, miss_sentinel_in, test)),
                (fls, zero, c),
                false,
                rq,
            );
            let mut phis = Vec::with_capacity(vals.len() + 1);
            phis.push(hit_phi_state.hit);
            for (on_hit, on_miss, untraced) in vals {
                let phi = self.s.m.phi(join, self.s.m.type_of(on_hit));
                self.s.m.set_phi(phi, vec![(on_hit, end), (on_miss, test), (untraced, c)]);
                phis.push(phi);
            }
            (join, phis, hit_phi_state.sentinel)
        } else {
            let (join, phis) =
                self.committed_record(c, run, rq, needs_t, needs_front, counted, needs_bary, needs_fields);
            let one = self.s.m.i32(COMMITTED_HIT_VALUE);
            let zero = self.s.m.i32(COMMITTED_HIT_SENTINEL);
            let sent = self.s.m.select(join, phis[0], one, zero);
            STAT_RAYQUERY_PHI_HIT_ORIGIN.fetch_add(1, Ordering::Relaxed);
            (join, phis, sent)
        };
        self.cur = j;
        let (fls, zero) = (self.s.m.bool(false), self.s.m.i32(COMMITTED_HIT_SENTINEL));
        let mut cursor = 0usize;
        let hit = out[cursor];
        cursor += 1;
        let t = needs_t.then(|| {
            let v = self.as_int(out[cursor]);
            cursor += 1;
            v
        });
        let front = needs_front.then(|| {
            let v = out[cursor];
            cursor += 1;
            v
        });
        let geometry = if counted {
            let v = out[cursor];
            cursor += 1;
            v
        } else {
            zero
        };
        let bary_count = 2 * usize::from(needs_bary);
        let bary: Vec<V> = out[cursor..cursor + bary_count].iter().map(|&v| self.as_int(v)).collect();
        cursor += bary_count;
        let bs_active = bs.is_some();
        let fields: Vec<V> = if bs_active {
            vec![zero; commit_fields.len()]
        } else {
            out[cursor..].to_vec()
        };
        let kind = front.map(|f| self.hit_kind(j, f));
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => sentinel_phi,
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, t.ok_or("committed t not read")?, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, kind.ok_or("committed hit kind not read")?, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T | Meaning::Offset | Meaning::Stack | Meaning::Facing => {
                    return Err("an output the committed hit cannot give");
                }
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        regs.extend(commit_fields);
        vals.extend(fields.iter().copied());
        if counted {
            let (count, after) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(j, Term::CondBr(hit, count, after));
            self.body_count(count, s, 3);
            self.s.m.terminate(count, Term::Br(after));
            self.cur = after;
            if s.site < SAMPLE_SITES {
                let front_i = self.s.m.cast(after, Cast::ZExt, front.unwrap_or(fls), i32t);
                let [index, id, primitive] = [fields[2], fields[0], fields[4]];
                let geometry = self.s.m.select(after, hit, geometry, zero);
                let none = self.s.m.i32(0);
                let record: Vec<V> =
                    ray.iter().copied().chain([t.unwrap_or(zero), index, id, geometry, primitive, front_i, none, none]).collect();
                self.body_sample(s, hit, &record);
            }
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Adds 1 to cell `cell` of site `s`'s counts, in block `block`.
    fn body_count(&mut self, block: usize, s: Synthetic, cell: u32) {
        let i32t = self.s.t.i32;
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let byte = self.s.m.i32((s.site * 4 + cell) * 4);
        let iu = self.s.m.undef(i32t);
        self.s.op(block, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, byte, iu, iu, one]);
    }

    /// A site with a candidate body, at X': where it hit, the lane's sample ([`SAMPLES_AT`])
    /// if it is among the first: `record` (the ray, the committed hit's t, instance index,
    /// instance ID, geometry, primitive and front face, two dwords 0).
    fn body_sample(&mut self, s: Synthetic, hit: V, record: &[V]) {
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let area = SAMPLES_AT + s.site * SITE_SAMPLES;
        let (take, store, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(hit, take, join));
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (iu, zero, one, four) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(4));
        let counter = self.s.m.i32(area * 4);
        let n = self.s.op(take, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, counter, iu, iu, one]);
        let limit = self.s.m.i32(SAMPLES_KEPT);
        let room = self.s.m.cmp(take, pred::IULT, n, limit);
        self.s.m.terminate(take, Term::CondBr(room, store, join));
        let stride = self.s.m.i32(SAMPLE_DWORDS);
        let first = self.s.m.i32(area + 1);
        let at = self.s.m.bin(store, Bin::Mul, n, stride);
        let at = self.s.m.bin(store, Bin::Add, first, at);
        let at = self.s.m.bin(store, Bin::Mul, at, four);
        let (mask, align) = (self.s.m.i8(0xF), self.s.m.i32(4));
        for (q, quad) in record.chunks(4).enumerate() {
            let off = self.s.m.i32(16 * q as u32);
            let byte = self.s.m.bin(store, Bin::Add, at, off);
            let mut args = vec![h, byte, iu];
            args.extend(quad);
            args.extend([mask, align]);
            self.s.op(store, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
        self.s.m.terminate(store, Term::Br(join));
        self.cur = join;
    }
}

struct PoolQuery<'a> {
    s: &'a mut crate::emit::shader::Shader,
    cur: usize,
}

impl PoolQuery<'_> {
    /// Committed triangle object-space corners from `SLOT_POOL` / `SLOT_INSTANCES + view`,
    /// falling back to [`Self::synthetic_triangle`] when no copy covers the hit.
    fn pool_triangle_positions(&mut self, rq: V, hit: V, view: u32, [index, geometry, primitive]: [V; 3]) -> [V; 9] {
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let c = self.cur;
        let array = self.s.root_uav_handle(sites::SLOT_INSTANCES + view as u8);
        let pool = self.s.root_uav_handle(sites::SLOT_POOL);
        let (undef, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        let ret_i32 = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let mask1 = self.s.m.i8(1);
        let load = |l: &mut Self, block: usize, handle: V, byte: V, n: u8| -> Vec<V> {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(block, "rawBufferLoad.f32", Attr::ReadOnly, l.s.t.res_ret, 139, &[handle, byte, undef, mask, align]);
            (0..u32::from(n)).map(|k| l.s.m.extract(block, r, k)).collect()
        };
        let dword = |l: &mut Self, block: usize, handle: V, byte: V| -> V {
            let r = l.s.op(block, "rawBufferLoad.i32", Attr::ReadOnly, ret_i32, 139, &[handle, byte, undef, mask1, align]);
            l.s.m.extract(block, r, 0)
        };
        let (instance, header, extent, read, none, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(c, Term::CondBr(hit, instance, none));
        let four = self.s.m.i32(4);
        let byte = self.s.m.bin(instance, Bin::Mul, index, four);
        let at = dword(self, instance, array, byte);
        let early = self.s.m.i32(0x7fff_0000);
        let has = self.s.m.cmp(instance, pred::IULT, at, early);
        self.s.m.terminate(instance, Term::CondBr(has, header, none));
        let geometries = dword(self, header, pool, at);
        let in_copy = self.s.m.cmp(header, pred::IULT, geometry, geometries);
        self.s.m.terminate(header, Term::CondBr(in_copy, extent, none));
        let one = self.s.m.i32(1);
        let g = self.s.m.bin(extent, Bin::Add, geometry, one);
        let g = self.s.m.bin(extent, Bin::Mul, g, four);
        let g = self.s.m.bin(extent, Bin::Add, at, g);
        let first = dword(self, extent, pool, g);
        let t = self.s.m.bin(extent, Bin::Add, geometries, one);
        let t = self.s.m.bin(extent, Bin::Mul, t, four);
        let t = self.s.m.bin(extent, Bin::Add, at, t);
        let triangles = dword(self, extent, pool, t);
        let triangle = self.s.m.bin(extent, Bin::Add, first, primitive);
        let in_copy = self.s.m.cmp(extent, pred::IULT, triangle, triangles);
        let area = self.s.m.bin(extent, Bin::Add, t, four);
        let stride = self.s.m.i32(36);
        let tri = self.s.m.bin(extent, Bin::Mul, triangle, stride);
        let tri = self.s.m.bin(extent, Bin::Add, area, tri);
        let most = self.s.m.i32(0x7fff_ffc0 - 36);
        let below = self.s.m.cmp(extent, pred::IULE, tri, most);
        let in_copy = self.s.m.bin(extent, Bin::And, in_copy, below);
        self.s.m.terminate(extent, Term::CondBr(in_copy, read, none));
        let mut corners = Vec::with_capacity(3);
        for k in 0..3u32 {
            let off = self.s.m.i32(12 * k);
            let byte = self.s.m.bin(read, Bin::Add, tri, off);
            corners.push(load(self, read, pool, byte, 3));
        }
        self.s.m.terminate(read, Term::Br(join));
        let real: Vec<V> = CORNERS.iter().flat_map(|&k| corners[k].clone()).collect();
        let stand_in = self.synthetic_triangle(none, rq);
        self.s.m.terminate(none, Term::Br(join));
        self.cur = join;
        std::array::from_fn(|k| {
            let phi = self.s.m.phi(join, f32t);
            self.s.m.set_phi(phi, vec![(real[k], read), (stand_in[k], none)]);
            phi
        })
    }

    /// Stand-in orthonormal basis corners (Duff et al., 2017) when no position copy exists.
    fn synthetic_triangle(&mut self, c: usize, rq: V) -> [V; 9] {
        let f32t = self.s.t.f32;
        let zero = self.s.m.f32(0);
        let one = self.s.m.f32(1.0f32.to_bits());
        let minus_one = self.s.m.f32((-1.0f32).to_bits());
        let infinity = self.s.m.f32(f32::INFINITY.to_bits());
        let least = self.s.m.f32(1.0e-30f32.to_bits());
        let d: [V; 3] = std::array::from_fn(|k| {
            let k = self.s.m.i8(k as u8);
            self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 212, &[rq, k])
        });
        let mut len2 = zero;
        for v in d {
            let square = self.s.m.bin(c, Bin::Mul, v, v);
            len2 = self.s.m.bin(c, Bin::Add, len2, square);
        }
        let positive = self.s.m.cmp(c, pred::OGT, len2, zero);
        let finite = self.s.m.cmp(c, pred::OLT, len2, infinity);
        let valid = self.s.m.bin(c, Bin::And, positive, finite);
        let small = self.s.m.cmp(c, pred::OLT, len2, least);
        let safe = self.s.m.select(c, small, least, len2);
        let rsqrt = self.s.op(c, "unary.f32", Attr::ReadNone, f32t, 25, &[safe]);
        let scale = self.s.m.select(c, valid, rsqrt, zero);
        let n = d.map(|v| {
            let v = self.s.m.select(c, valid, v, zero);
            self.s.m.bin(c, Bin::Mul, v, scale)
        });
        let nonnegative = self.s.m.cmp(c, pred::OGE, n[2], zero);
        let sign = self.s.m.select(c, nonnegative, one, minus_one);
        let denominator = self.s.m.bin(c, Bin::Add, sign, n[2]);
        let a = self.s.m.bin(c, Bin::SDiv, minus_one, denominator);
        let xy = self.s.m.bin(c, Bin::Mul, n[0], n[1]);
        let b = self.s.m.bin(c, Bin::Mul, xy, a);
        let xx = self.s.m.bin(c, Bin::Mul, n[0], n[0]);
        let xxa = self.s.m.bin(c, Bin::Mul, xx, a);
        let yy = self.s.m.bin(c, Bin::Mul, n[1], n[1]);
        let yya = self.s.m.bin(c, Bin::Mul, yy, a);
        let sign_xxa = self.s.m.bin(c, Bin::Mul, sign, xxa);
        let a_x = self.s.m.bin(c, Bin::Add, one, sign_xxa);
        let a_y = self.s.m.bin(c, Bin::Mul, sign, b);
        let sign_x = self.s.m.bin(c, Bin::Mul, sign, n[0]);
        let a_z = self.s.m.bin(c, Bin::Sub, zero, sign_x);
        let b_y = self.s.m.bin(c, Bin::Add, sign, yya);
        let b_z = self.s.m.bin(c, Bin::Sub, zero, n[1]);
        [zero, zero, zero, a_x, a_y, a_z, b, b_y, b_z]
    }
}

fn heap_rtas_valid(
    s: &mut crate::emit::shader::Shader,
    block: usize,
    index: V,
    marker: V,
    structure_bit: u32,
    limit: u32,
) -> V {
    let structure = s.m.i32(structure_bit);
    let set = s.m.bin(block, Bin::And, marker, structure);
    let marked = s.m.cmp(block, pred::EQ, set, structure);
    let end = s.m.i32(limit);
    let bounded = s.m.cmp(block, pred::IULT, index, end);
    s.m.bin(block, Bin::And, marked, bounded)
}

/// Reads committed ray-query state only for traced lanes (`run`), and branches on
/// `COMMITTED_TRIANGLE_HIT` before reading ALL committed getters including `CommittedRayT`
/// (`entry -> test -> read -> join`) across all vendors including NVIDIA (`V7-A3`).
fn emit_committed_record(
    s: &mut crate::emit::shader::Shader,
    entry: usize,
    run: V,
    rq: V,
    needs_t: bool,
    needs_front: bool,
    needs_geometry: bool,
    needs_bary: bool,
    needs_fields: bool,
) -> (usize, Vec<V>) {
    let test = s.m.new_block();
    let join = s.m.new_block();
    s.m.terminate(entry, Term::CondBr(run, test, join));
    let (i1, i32t, f32t) = (s.t.i1, s.t.i32, s.t.f32);
    let status = s.op(test, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
    // COMMITTED_TRIANGLE_HIT = 1
    let one = s.m.i32(1);
    let hit = s.m.cmp(test, pred::EQ, status, one);
    let (fls, tru, zero, no_t) = (
        s.m.bool(false),
        s.m.bool(true),
        s.m.i32(0),
        s.m.f32(0),
    );
    let needs_hit_getters = needs_t || needs_front || needs_geometry || needs_bary || needs_fields;
    let (read, values): (Option<usize>, Vec<(V, V, V)>) = if needs_hit_getters {
        let read = s.m.new_block();
        s.m.terminate(test, Term::CondBr(hit, read, join));
        let mut values = vec![(tru, fls, fls)];
        if needs_t {
            // V7-A3: CommittedRayT (op 200) strictly inside the hit-guarded block.
            let t = s.op(read, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
            values.push((t, no_t, no_t));
        }
        if needs_front {
            let front = s.op(read, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
            values.push((front, fls, fls));
        }
        if needs_geometry {
            let geometry = s.op(read, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 209, &[rq]);
            values.push((geometry, zero, zero));
        }
        if needs_bary {
            values.extend(emit_query_barycentrics(s, read, rq, true).map(|v| (v, no_t, no_t)));
        }
        if needs_fields {
            values.extend(emit_query_fields(s, read, rq, true).into_iter().map(|v| (v, zero, zero)));
        }
        s.m.terminate(read, Term::Br(join));
        (Some(read), values)
    } else {
        s.m.terminate(test, Term::Br(join));
        (None, vec![(hit, hit, fls)])
    };
    let mut out = Vec::with_capacity(values.len());
    for (on_hit, on_miss, untraced) in values {
        let phi = s.m.phi(join, s.m.type_of(on_hit));
        let incoming = match read {
            Some(read) => vec![(on_hit, read), (on_miss, test), (untraced, entry)],
            None => vec![(on_miss, test), (untraced, entry)],
        };
        s.m.set_phi(phi, incoming);
        out.push(phi);
    }
    (join, out)
}

fn emit_query_fields(s: &mut crate::emit::shader::Shader, c: usize, rq: V, committed: bool) -> Vec<V> {
    let i32t = s.t.i32;
    let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
    let mut out = Vec::with_capacity(ops.len());
    for (slot, &(candidate, commit)) in ops.iter().enumerate() {
        let op = if committed { commit } else { candidate };
        let mut v = s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, &[rq]);
        if slot == 3 {
            let eight = s.m.i32(8);
            v = s.m.bin(c, Bin::Shl, v, eight);
        }
        out.push(v);
    }
    out
}

fn emit_query_barycentrics(s: &mut crate::emit::shader::Shader, c: usize, rq: V, committed: bool) -> [V; 2] {
    let f32t = s.t.f32;
    let op = if committed { 194 } else { 193 };
    let (i, j) = (s.m.i8(0), s.m.i8(1));
    let bi = s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, i]);
    let bj = s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, j]);
    [bi, bj]
}

/// Clamps `+Inf` (`0x7F80_0000`) `TMax` to `f32::MAX` (`0x7F7F_FFFF`) with a bitwise
/// IEEE-754 check (never SM6 `isfinite()`, never `fcmp`), preserving NaN, `-0.0`, `-Inf`,
/// and all finite values (`WL-D1`, `66-native-runtime-amd` `8752678a` `NR2`, GPL-3.0-or-later).
fn clamp_tmax_inf(s: &mut crate::emit::shader::Shader, c: usize, tmax: V) -> (V, V) {
    let i32t = s.t.i32;
    let inf = s.m.i32(f32::INFINITY.to_bits());
    let fmax = s.m.i32(f32::MAX.to_bits());
    let raw_bits = s.m.cast(c, Cast::Bitcast, tmax, i32t);
    let is_pos_inf = s.m.cmp(c, pred::EQ, raw_bits, inf);
    let clamped_bits = s.m.select(c, is_pos_inf, fmax, raw_bits);
    let clamped_tmax = s.m.cast(c, Cast::Bitcast, clamped_bits, s.t.f32);
    (clamped_bits, clamped_tmax)
}

/// Result of propagating `HitOrigin` and `CommittedHitSentinel` across a merge block (`W18D-5`).
#[allow(dead_code)]
struct CommittedHitPhi {
    origin: HitOrigin,
    hit: V,
    sentinel: V,
    world_origin: [V; 3],
    object_origin: Option<[V; 3]>,
}

/// Emits merge phis for `hit: i1`, `CommittedHitSentinel: i32`, and `HitOrigin`
/// (`WorldRayOrigin` / optional `ObjectRayOrigin`, op `211` strictly inside `hit_block`)
/// across `(hit_block, optional miss_block, untraced_block)`.
#[allow(clippy::too_many_arguments)]
fn emit_hit_origin_sentinel_phi(
    s: &mut crate::emit::shader::Shader,
    join: usize,
    origin: HitOrigin,
    world_origin: [V; 3],
    hit_flag: V,
    hit_sentinel: V,
    miss_sentinel_val: V,
    hit_block: usize,
    miss: Option<(V, V, usize)>,
    untraced: (V, V, usize),
    fetch_object_origin: bool,
    rq: V,
) -> CommittedHitPhi {
    let i1 = s.t.i1;
    let i32t = s.t.i32;
    let f32t = s.t.f32;
    let hit_phi = s.m.phi(join, i1);
    let mut hit_in = vec![(hit_flag, hit_block)];
    if let Some((m_hit, _, m_blk)) = miss {
        hit_in.push((m_hit, m_blk));
    }
    hit_in.push((untraced.0, untraced.2));
    s.m.set_phi(hit_phi, hit_in);

    let sent_phi = s.m.phi(join, i32t);
    let mut sent_in = vec![(hit_sentinel, hit_block)];
    if let Some((_, m_sent, m_blk)) = miss {
        sent_in.push((m_sent, m_blk));
    }
    sent_in.push((untraced.1, untraced.2));
    s.m.set_phi(sent_phi, sent_in);

    let zero_f = s.m.f32(0);
    let object_origin = if fetch_object_origin {
        let obj_hit: [V; 3] = std::array::from_fn(|k| {
            let comp = s.m.i8(k as u8);
            // DXIL opcode 211: RayQuery_CommittedObjectRayOrigin (hit-guarded block only).
            s.op(hit_block, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 211, &[rq, comp])
        });
        Some(std::array::from_fn(|k| {
            let phi = s.m.phi(join, f32t);
            let mut inc = vec![(obj_hit[k], hit_block)];
            if let Some((_, _, m_blk)) = miss {
                inc.push((zero_f, m_blk));
            }
            inc.push((zero_f, untraced.2));
            s.m.set_phi(phi, inc);
            phi
        }))
    } else {
        None
    };

    let _ = miss_sentinel_val;
    STAT_RAYQUERY_PHI_HIT_ORIGIN.fetch_add(1, Ordering::Relaxed);
    CommittedHitPhi {
        origin,
        hit: hit_phi,
        sentinel: sent_phi,
        world_origin,
        object_origin,
    }
}

/// Checks that a ray is sound on all GPUs: finite origin and direction, non-denormal direction
/// (`max(|dx|, |dy|, |dz|) >= 0x0080_0000`), finite `tmin`, `+Inf` `tmax` clamped to `f32::MAX`
/// (`WL-D1`), and `max(tmin, 0.0) <= tmax` (allowing `-0.0 == +0.0` and rejecting negative/NaN
/// `tmax`). Uses bitwise IEEE-754 integer ops only (zero `fcmp`, zero SM6 `isfinite()`,
/// `W37-SH08` / `02-larpcity` `#1722`) so `Module::strict_fp_insts()` stays unpoisoned.
fn emit_ray_valid(
    s: &mut crate::emit::shader::Shader,
    c: usize,
    tmin: V,
    clamp_tmin: bool,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
) -> (V, V, V) {
    let i32t = s.t.i32;
    let inf = s.m.i32(f32::INFINITY.to_bits());
    let exp_mask = s.m.i32(0x7F80_0000);
    let (max_bits, clamped_tmax) = clamp_tmax_inf(s, c, tmax);
    let neg_zero = s.m.i32((-0.0_f32).to_bits());
    let max_is_neg_zero = s.m.cmp(c, pred::EQ, max_bits, neg_zero);
    let (valid, clamped_tmin): (V, V) =
        if !clamp_tmin && s.m.float_k(tmin).is_some_and(|v| v.to_bits() == 0) {
            // Most sites start at literal +0. Allowed TMax encodings are +0..=+inf (clamped to
            // f32::MAX above), plus -0 (both NaN signs are > +inf and != -0, so rejected here).
            let non_negative = s.m.cmp(c, pred::IULE, max_bits, inf);
            (s.m.bin(c, Bin::Or, non_negative, max_is_neg_zero), tmin)
        } else {
            let zero = s.m.i32(0);
            let min_bits = s.m.cast(c, Cast::Bitcast, tmin, i32t);
            let (bits, clamped) = if clamp_tmin {
                let non_negative = s.m.cmp(c, pred::IULE, min_bits, inf);
                let bits = s.m.select(c, non_negative, min_bits, zero);
                (bits, s.m.cast(c, Cast::Bitcast, bits, s.t.f32))
            } else {
                (min_bits, tmin)
            };
            // A signed comparison rejects negative TMax, except that -0 is the same endpoint as +0.
            let max_key = s.m.select(c, max_is_neg_zero, zero, max_bits);
            let in_order = s.m.cmp(c, pred::SLE, bits, max_key);
            // Bitwise IEEE-754 finite guard on original `tmin` (rejects `-Inf`, `+Inf`, and `NaN`).
            let tmin_exp = s.m.bin(c, Bin::And, min_bits, exp_mask);
            let tmin_finite = s.m.cmp(c, pred::NE, tmin_exp, exp_mask);
            let order_ok = s.m.bin(c, Bin::And, in_order, tmin_finite);
            // `max_key` is 0 for -0.0 and raw `max_bits` otherwise (`+Inf` clamped to `f32::MAX`),
            // so `IULE(max_key, inf)` rejects negative `tmax` and all NaNs while allowing `0..=+Inf`.
            let max_ok = s.m.cmp(c, pred::IULE, max_key, inf);
            (s.m.bin(c, Bin::And, order_ok, max_ok), clamped)
        };
    let finite = emit_ray_finite(s, c, origin, direction);
    (s.m.bin(c, Bin::And, valid, finite), clamped_tmin, clamped_tmax)
}

/// Bitwise IEEE-754 check that all 6 origin/direction components are strictly finite
/// (`(bits & 0x7FFF_FFFF) < 0x7F80_0000`) and at least one direction component is non-denormal
/// (`(|dx| | |dy| | |dz|) >= 0x0080_0000`, `f32::MIN_POSITIVE`). Zero `isfinite()`, zero `fcmp`
/// (`W37-SH08`, `02-larpcity` `#1722`).
fn emit_ray_finite(
    s: &mut crate::emit::shader::Shader,
    c: usize,
    origin: [V; 3],
    direction: [V; 3],
) -> V {
    let i32t = s.t.i32;
    let abs_mask = s.m.i32(0x7FFF_FFFF);
    let inf = s.m.i32(0x7F80_0000);
    let min_normal = s.m.i32(f32::MIN_POSITIVE.to_bits());
    let zero = s.m.i32(0);
    let mut finite = s.m.bool(true);
    let mut dir_or = zero;
    for (k, &v) in origin.iter().chain(&direction).enumerate() {
        let bits = s.m.cast(c, Cast::Bitcast, v, i32t);
        let mag = s.m.bin(c, Bin::And, bits, abs_mask);
        let below = s.m.cmp(c, pred::IULT, mag, inf);
        finite = if k == 0 {
            below
        } else {
            s.m.bin(c, Bin::And, finite, below)
        };
        if k >= 3 {
            dir_or = if k == 3 {
                mag
            } else {
                s.m.bin(c, Bin::Or, dir_or, mag)
            };
        }
    }
    let normal_dir = s.m.cmp(c, pred::IULE, min_normal, dir_or);
    s.m.bin(c, Bin::And, finite, normal_dir)
}

/// Runs `Proceed()` for an all-opaque query (`FORCE_OPAQUE` or `CULL_NON_OPAQUE`): a single call
/// when `SKIP_PROCEDURAL_PRIMITIVES` is set (triangle-only BLAS), or a capped loop otherwise.
fn emit_opaque_proceed_on(
    s: &mut crate::emit::shader::Shader,
    blk: usize,
    rq: V,
    skip_proc: bool,
    cap: u32,
) -> usize {
    let (i1, i32t, void) = (s.t.i1, s.t.i32, s.t.void);
    if skip_proc {
        let _ = s.op(blk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        return blk;
    }
    let done = s.m.new_block();
    if cap > 0 {
        let (walk, cont, abort_blk) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        let zero_i = s.m.i32(0);
        let one_i = s.m.i32(1);
        let cap_v = s.m.i32(cap);
        s.m.terminate(blk, Term::Br(walk));
        let iter = s.m.phi(walk, i32t);
        let more = s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        s.m.terminate(walk, Term::CondBr(more, cont, done));
        let next = s.m.bin(cont, Bin::Add, iter, one_i);
        let under = s.m.cmp(cont, pred::IULT, next, cap_v);
        s.m.terminate(cont, Term::CondBr(under, walk, abort_blk));
        s.m.set_phi(iter, vec![(zero_i, blk), (next, cont)]);
        s.op(abort_blk, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[rq]);
        s.m.terminate(abort_blk, Term::Br(done));
    } else {
        let walk = s.m.new_block();
        s.m.terminate(blk, Term::Br(walk));
        let more = s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        s.m.terminate(walk, Term::CondBr(more, walk, done));
    }
    done
}

/// Emits bodyless `Proceed()` lowering with `StaticAllOpaque::{Always, Dynamic, Never}`
/// (`66-native-runtime-amd 3d7a1a55`).
#[allow(clippy::too_many_arguments)]
fn emit_bodyless_proceed(
    s: &mut crate::emit::shader::Shader,
    from: usize,
    walk: usize,
    done: usize,
    rq: V,
    flags: V,
    all_opaque: StaticAllOpaque,
    skip_proc: bool,
    cap: u32,
) {
    let (i1, i32t, void) = (s.t.i1, s.t.i32, s.t.void);
    let emit_loop = |s: &mut crate::emit::shader::Shader, pred_blk: usize, head: usize| {
        if cap > 0 {
            let (cont, abort_blk) = (s.m.new_block(), s.m.new_block());
            let zero_i = s.m.i32(0);
            let one_i = s.m.i32(1);
            let cap_v = s.m.i32(cap);
            let iter = s.m.phi(head, i32t);
            let more = s.op(head, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
            s.m.terminate(head, Term::CondBr(more, cont, done));
            let next = s.m.bin(cont, Bin::Add, iter, one_i);
            let under = s.m.cmp(cont, pred::IULT, next, cap_v);
            s.m.terminate(cont, Term::CondBr(under, head, abort_blk));
            s.m.set_phi(iter, vec![(zero_i, pred_blk), (next, cont)]);
            s.op(abort_blk, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[rq]);
            s.m.terminate(abort_blk, Term::Br(done));
        } else {
            let more = s.op(head, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
            s.m.terminate(head, Term::CondBr(more, head, done));
        }
    };
    match all_opaque {
        StaticAllOpaque::Always => {
            let end = emit_opaque_proceed_on(s, walk, rq, skip_proc, cap);
            s.m.terminate(end, Term::Br(done));
        }
        StaticAllOpaque::Dynamic => {
            let zero_i = s.m.i32(0);
            let all_opaque_mask = s.m.i32(ALL_OPAQUE_RAY_FLAGS);
            let masked = s.m.bin(walk, Bin::And, flags, all_opaque_mask);
            let is_all_opaque = s.m.cmp(walk, pred::NE, masked, zero_i);
            let (fast_blk, slow_blk) = (s.m.new_block(), s.m.new_block());
            s.m.terminate(walk, Term::CondBr(is_all_opaque, fast_blk, slow_blk));
            let fast_end = emit_opaque_proceed_on(s, fast_blk, rq, skip_proc, cap);
            s.m.terminate(fast_end, Term::Br(done));
            emit_loop(s, walk, slow_blk);
        }
        StaticAllOpaque::Never => emit_loop(s, from, walk),
    }
}

/// Encodes `TraceRayInline` ray flags with `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`).
/// When `dyn_flags` holds a runtime IEEE-754 float cull multiplier (`bvh_lift::discover_flags_ssa`),
/// converts `> 0.0` to `CULL_BACK_FACING_TRIANGLES` (`0x10`) and `< 0.0` to
/// `CULL_FRONT_FACING_TRIANGLES` (`0x20`) bitwise so `strict_fp_insts()` stays unpoisoned.
fn emit_dynamic_ray_flags(
    s: &mut crate::emit::shader::Shader,
    blk: usize,
    static_flags: u32,
    dyn_flags: Option<V>,
) -> V {
    let base = s.m.i32(static_flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
    let Some(bits) = dyn_flags else {
        return base;
    };
    let one = s.m.i32(1);
    let neg_one = s.m.i32(0x8000_0001);
    let inf = s.m.i32(f32::INFINITY.to_bits());
    let zero = s.m.i32(0);
    let cull_back_k = s.m.i32(CULL_BACK_FACING_TRIANGLES);
    let cull_front_k = s.m.i32(CULL_FRONT_FACING_TRIANGLES);
    let pos_key = s.m.bin(blk, Bin::Sub, bits, one);
    let is_pos = s.m.cmp(blk, pred::IULT, pos_key, inf);
    let neg_key = s.m.bin(blk, Bin::Sub, bits, neg_one);
    let is_neg = s.m.cmp(blk, pred::IULT, neg_key, inf);
    let cull_back = s.m.select(blk, is_pos, cull_back_k, zero);
    let cull_front = s.m.select(blk, is_neg, cull_front_k, zero);
    let cull = s.m.bin(blk, Bin::Or, cull_back, cull_front);
    s.m.bin(blk, Bin::Or, base, cull)
}

/// Encodes `TraceRayInline`'s 8-bit instance inclusion mask, shifting right by 24 when a
/// runtime SSA mask register was matched directly against raw instance header `+48` bits `24..31`.
fn emit_dynamic_ray_mask(
    s: &mut crate::emit::shader::Shader,
    blk: usize,
    static_mask: u32,
    dyn_mask: Option<(V, bool)>,
) -> V {
    match dyn_mask {
        Some((raw, true)) => {
            let s24 = s.m.i32(24);
            s.m.bin(blk, Bin::LShr, raw, s24)
        }
        Some((raw, false)) => {
            let mff = s.m.i32(0xFF);
            s.m.bin(blk, Bin::And, raw, mff)
        }
        None => s.m.i32(static_mask),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    #[test]
    fn dynamic_ray_flags_and_mask_emit_bitwise_without_fcmp() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let dyn_k = s.m.i32(1.0_f32.to_bits());
        let dyn_m = s.m.i32(0x4000_0000);
        let _f = emit_dynamic_ray_flags(&mut s, entry, 0x5, Some(dyn_k));
        let _m_hi = emit_dynamic_ray_mask(&mut s, entry, 0, Some((dyn_m, true)));
        let _m_lo = emit_dynamic_ray_mask(&mut s, entry, 0, Some((dyn_m, false)));
        s.m.terminate(entry, Term::Ret);
        let ir = s.m.print_ir();
        assert!(!ir.contains("fcmp"), "dynamic ray flags must not emit fcmp:\n{ir}");
        assert!(ir.contains("2139095040"), "expected +Inf (0x7F80_0000) bound:\n{ir}");
        assert!(ir.contains("-2147483647"), "expected 0x8000_0001 negative key:\n{ir}");
        assert!(ir.contains("LShr"), "expected LShr for shifted_24 mask:\n{ir}");
        assert!(ir.contains("Int(517)"), "expected static_flags(0x5) | 0x200 = 517:\n{ir}");
        assert!(ir.contains("Int(16)"), "expected CULL_BACK_FACING_TRIANGLES (0x10):\n{ir}");
        assert!(ir.contains("Int(32)"), "expected CULL_FRONT_FACING_TRIANGLES (0x20):\n{ir}");
    }

    /// Verifies `WL-D1`: `emit_ray_valid` clamps `+Inf` (`0x7F80_0000`) `TMax` to `f32::MAX`
    /// (`0x7F7F_FFFF`) with a bitwise IEEE-754 check (zero `fcmp`, zero `isfinite`) before
    /// `TraceRayInline`.
    #[test]
    fn emit_ray_valid_clamps_pos_inf_tmax_bitwise_without_isfinite() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let tmin = s.m.f32(0);
        let tmax_inf = s.m.f32(f32::INFINITY.to_bits());
        let origin = [s.m.f32(0); 3];
        let dir = [s.m.f32(0), s.m.f32(0), s.m.f32(1.0_f32.to_bits())];
        let (_valid, _tmin_out, tmax_out) = emit_ray_valid(&mut s, entry, tmin, false, tmax_inf, origin, dir);
        let _ = tmax_out;
        let ir = s.m.print_ir();
        assert!(
            ir.contains("2139095040") || ir.contains("7f800000"),
            "expected bitwise +Inf (0x7F80_0000) check in IR:\n{ir}"
        );
        assert!(
            ir.contains("2139095039") || ir.contains("7f7fffff"),
            "expected f32::MAX (0x7F7F_FFFF) clamp target in IR:\n{ir}"
        );
        assert!(!ir.contains("fcmp"), "emit_ray_valid must not emit fcmp:\n{ir}");
        assert!(!ir.contains("isfinite"), "must never emit SM6 isfinite:\n{ir}");
    }

    /// Verifies `V7-A3`: real `emit_committed_record` places `CommittedRayT` (op 200) AND all
    /// other committed getters strictly inside the hit-guarded basic block across ALL vendors
    /// (including NVIDIA), never in the `CommittedStatus` (op 184) block. Also checks the
    /// `needs_t`-only path (`needs_front = needs_geometry = needs_bary = needs_fields = false`).
    #[test]
    fn committed_record_guards_committed_ray_t_and_all_getters_all_vendors() {
        for is_nvidia in [false, true] {
            for all_getters in [false, true] {
                let prev_nv = super::super::host_nvidia();
                super::super::set_host_nvidia(is_nvidia);
                let mut s = Shader::new(false);
                let entry = s.entry;
                let rq_flags = s.m.i32(0);
                let rq = s.op(entry, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[rq_flags]);
                let run = s.m.bool(true);
                let (join, out) = emit_committed_record(
                    &mut s,
                    entry,
                    run,
                    rq,
                    true,
                    all_getters,
                    all_getters,
                    all_getters,
                    all_getters,
                );
                assert_eq!(out.len(), if all_getters { 11 } else { 2 });
                s.m.terminate(join, Term::Ret);
                let ir = s.m.print_ir();
                super::super::set_host_nvidia(prev_nv);

                // Parse constant value IDs printed by `Module::print_ir()` (`cN = tM Int(opcode)`).
                let const_id = |opcode: u32| -> Option<String> {
                    let needle = format!("Int({opcode})");
                    ir.lines().find_map(|line| {
                        let (lhs, rhs) = line.split_once(" = ")?;
                        if lhs.starts_with('c') && rhs.ends_with(&needle) {
                            Some(format!("Const({})", &lhs[1..]))
                        } else {
                            None
                        }
                    })
                };
                let blocks: Vec<&str> = ir.split("\nb").collect();
                let c184 = const_id(184).expect("const 184 (CommittedStatus)");
                let c200 = const_id(200).expect("const 200 (CommittedRayT)");
                let status_bb = blocks
                    .iter()
                    .find(|b| b.contains(&format!("[{c184},")) || b.contains(&format!("[{c184}]")))
                    .expect("op 184 block");
                assert!(
                    !status_bb.contains(&format!("[{c200},")) && !status_bb.contains(&format!("[{c200}]")),
                    "CommittedRayT (200) must NOT share block with CommittedStatus (184) (nvidia={is_nvidia}, all={all_getters}):\n{ir}"
                );
                assert!(
                    status_bb.contains("CondBr("),
                    "CommittedStatus (184) block must branch on hit before CommittedRayT:\n{ir}"
                );
                let t_bb = blocks
                    .iter()
                    .find(|b| b.contains(&format!("[{c200},")) || b.contains(&format!("[{c200}]")))
                    .expect("op 200 block");
                if all_getters {
                    for op in [192u32, 194, 207, 208, 209, 210, 215] {
                        let cop = const_id(op).unwrap_or_else(|| panic!("const {op} missing:\n{ir}"));
                        assert!(
                            t_bb.contains(&format!("[{cop},")) || t_bb.contains(&format!("[{cop}]")),
                            "missing committed getter op {op} ({cop}) in hit-guarded block:\n{ir}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn hit_origin_join_tracks_none_single_and_multi() {
        let mut a = HitOrigin::None;
        a = a.join(&HitOrigin::Single(3));
        assert_eq!(a, HitOrigin::Single(3));
        assert_eq!(a.join(&HitOrigin::Single(3)), HitOrigin::Single(3));
        let multi = a.join(&HitOrigin::Single(7));
        let expected: BTreeSet<u32> = [3, 7].into_iter().collect();
        assert_eq!(multi, HitOrigin::Multi(expected.clone()));
        let expected3: BTreeSet<u32> = [3, 7, 9].into_iter().collect();
        assert_eq!(multi.join(&HitOrigin::Single(9)), HitOrigin::Multi(expected3));
    }

    #[test]
    fn hit_origin_sentinel_phi_propagates_and_guards_object_origin() {
        let before = rayquery_phi_hit_origin_count();
        let mut s = Shader::new(false);
        let entry = s.entry;
        let rq_flags = s.m.i32(0);
        let rq = s.op(entry, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[rq_flags]);
        let hit_blk = s.m.new_block();
        let miss_blk = s.m.new_block();
        let join = s.m.new_block();
        let cond = s.m.bool(true);
        s.m.terminate(entry, Term::CondBr(cond, hit_blk, join));
        s.m.terminate(hit_blk, Term::Br(join));
        s.m.terminate(miss_blk, Term::Br(join));
        let tru = s.m.bool(true);
        let fls = s.m.bool(false);
        let one = s.m.i32(COMMITTED_HIT_VALUE);
        let zero = s.m.i32(COMMITTED_HIT_SENTINEL);
        let origin = [
            s.m.f32(1.0_f32.to_bits()),
            s.m.f32(2.0_f32.to_bits()),
            s.m.f32(3.0_f32.to_bits()),
        ];
        let phi = emit_hit_origin_sentinel_phi(
            &mut s,
            join,
            HitOrigin::Single(42),
            origin,
            tru,
            one,
            zero,
            hit_blk,
            Some((fls, zero, miss_blk)),
            (fls, zero, entry),
            true,
            rq,
        );
        assert_eq!(phi.origin, HitOrigin::Single(42));
        assert!(phi.object_origin.is_some());
        s.m.terminate(join, Term::Ret);
        let ir = s.m.print_ir();
        assert!(rayquery_phi_hit_origin_count() > before);
        assert!(ir.contains("Int(211)"), "expected CommittedObjectRayOrigin opcode 211:\n{ir}");
        assert!(!ir.contains("fcmp"), "hit_origin_sentinel_phi must not emit fcmp:\n{ir}");
        assert!(!ir.contains("isfinite"), "must never emit SM6 isfinite:\n{ir}");
    }

    #[test]
    fn emit_ray_valid_dynamic_tmin_uses_bitwise_finite_guard() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let dyn_tmin = s.m.f32(0.25_f32.to_bits());
        let tmax = s.m.f32(100.0_f32.to_bits());
        let origin = [s.m.f32(0); 3];
        let dir = [s.m.f32(0), s.m.f32(0), s.m.f32(1.0_f32.to_bits())];
        let (_valid, _tmin_out, _tmax_out) =
            emit_ray_valid(&mut s, entry, dyn_tmin, true, tmax, origin, dir);
        let ir = s.m.print_ir();
        assert!(
            ir.contains("2139095040"),
            "expected bitwise exponent mask 0x7F80_0000 in dynamic tmin check:\n{ir}"
        );
        assert!(
            ir.contains("Cmp(33,"),
            "expected bitwise (asuint(tmin) & 0x7F80_0000) != 0x7F80_0000 (ICMP_NE=33) check:\n{ir}"
        );
        assert!(!ir.contains("fcmp"), "dynamic tmin guard must not emit fcmp:\n{ir}");
        assert!(!ir.contains("isfinite"), "must never emit SM6 isfinite:\n{ir}");
    }

    #[test]
    #[ignore = "NS3-5.1 offline retail validation of 18 miss-only + 16 battlemage shaders via dxil.dll"]
    fn ns3_51_validate_18_miss_and_16_battlemage_retail() {
        use std::collections::{BTreeMap, HashSet};
        use std::path::PathBuf;
        use crate::dxbc::{Container, FourCC};
        use crate::emit::legacy::{self, LegacyShaderConfig, SFI0_RAYTRACING_1_1};
        use crate::emit::sites;
        use crate::emit::validator::Validator;

        const MISS_18: &[&str] = &[
            "002e93a6cc2aa355",
            "07c93bfb77fecebb",
            "0873f80dd84a3c5c",
            "0e64f14fae060d04",
            "17829ac71aab4e8d",
            "32ed072b9f845048",
            "3592426e3e9142d8",
            "36f04a4ed0ad1d9b",
            "6d7fe7745ab9c6d8",
            "96ccb14ef981fd85",
            "a1b20bc47e3c9597",
            "afeea48bbb9913ad",
            "b58eb3ca6ee46427",
            "caf96a3229145fa6",
            "dbdbf36298727135",
            "e8c962358d862e3f",
            "f22a76fcb967ee59",
            "f607780aa8e502d0",
        ];
        const BMG_16: &[&str] = &[
            "02737aba304c298a",
            "17829ac71aab4e8d",
            "306e8053bb5c7b83",
            "32ed072b9f845048",
            "3592426e3e9142d8",
            "36f04a4ed0ad1d9b",
            "3adb6fc86da11a5b",
            "3d121c93c7f9a057",
            "559d9f0184e15fe3",
            "9ac4b1d124bf5473",
            "a1b20bc47e3c9597",
            "a74a0746279f960d",
            "aeb93e0888250bd3",
            "afeea48bbb9913ad",
            "be59cd593738e557",
            "f22a76fcb967ee59",
        ];

        fn psv0_structure_count(dxil: &[u8]) -> usize {
            let Ok(c) = Container::parse(dxil) else { return 0 };
            let Some(psv) = c.part(FourCC::PSV0) else { return 0 };
            let d = psv.data;
            let u32_at = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap()) as usize;
            if d.len() < 16 {
                return 0;
            }
            let info = u32_at(0);
            if d.len() < info + 12 {
                return 0;
            }
            let count = u32_at(info + 4);
            let stride = u32_at(info + 8);
            let table_at = info + 12;
            if stride < 24 {
                return 0;
            }
            (0..count)
                .filter(|&k| {
                    let at = table_at + k * stride;
                    at + 20 <= d.len() && u32_at(at + 16) == 16
                })
                .count()
        }

        fn translate_strict(raw: &[u8]) -> Result<crate::emit::HostShader, String> {
            let c = Container::parse(raw).map_err(|e| format!("parse: {e}"))?;
            let mut native = crate::emit::translated_program(&c).map_err(|e| format!("decode: {e}"))?;
            crate::emit::postfx::apply(&mut native);
            let p = crate::spill::build(&native).map_err(|e| format!("spill: {e}"))?;
            let q = sites::substituted(&c, &native, &p).ok_or_else(|| "sites::substituted returned None".to_owned())?;
            crate::emit::translate_built(&c, &native, &q).map_err(|e| format!("translate_built: {e}"))
        }

        fn dump_dxil_ir(dxil: &[u8], tag: &str) -> String {
            let tmp = std::env::temp_dir().join(format!("ns3-51-{tag}-{}.dxil", std::process::id()));
            std::fs::write(&tmp, dxil).expect("write temp dxil");
            let dxc = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe";
            let out = std::process::Command::new(dxc)
                .args(["-dumpbin"])
                .arg(&tmp)
                .output()
                .expect("run dxc -dumpbin");
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "dxc -dumpbin failed for {tag}: {}", String::from_utf8_lossy(&out.stderr));
            String::from_utf8_lossy(&out.stdout).into_owned()
        }

        fn count_substr(haystack: &str, needle: &str) -> usize {
            haystack.matches(needle).count()
        }

        fn check_committed_getters_guarded(disasm: &str) -> Result<(), String> {
            // Ensure no committed getter call (`@dx.op.rayQuery_State*` with op 188,192,194,200,207..=211,215)
            // shares a basic block with `CommittedStatus` (op 184).
            for block in disasm.split("\n; <label>:") {
                let calls_status = block.contains("call i32 @dx.op.rayQuery_StateScalar.i32(i32 184,");
                if !calls_status {
                    continue;
                }
                for op in [188, 192, 194, 200, 207, 208, 209, 210, 211, 215] {
                    let needle = format!("(i32 {op},");
                    if block.lines().any(|l| l.contains("@dx.op.rayQuery_State") && l.contains(&needle)) {
                        return Err(format!("committed getter op {op} shares basic block with CommittedStatus(184)"));
                    }
                }
            }
            Ok(())
        }

        let local = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA");
        let catalog = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
        let bytes = std::fs::read(&catalog).expect("read created-shaders.bin");
        let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
        let mut need: HashSet<&str> = MISS_18.iter().chain(BMG_16.iter()).copied().collect();
        let mut containers: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        while let Some((len, tail)) = rest.split_first_chunk::<4>() {
            let n = u32::from_le_bytes(*len) as usize;
            let Some((c, tail)) = tail.split_at_checked(n) else { break };
            let h = blake3::hash(c).to_hex();
            let short = &h[..16];
            if need.remove(short) {
                containers.insert(short.to_owned(), c.to_vec());
                if need.is_empty() {
                    break;
                }
            }
            rest = tail;
        }
        assert!(need.is_empty(), "Missing retail containers: {need:?}");

        let val_path = Validator::default_path().expect("dxil.dll not found");
        let mut validator = Validator::load(Some(&val_path)).expect("load dxil.dll");

        // Part 1: 18/18 miss-only under no_rt_miss=true AND set_host_rt_mode(false, Pool, false) (rt_tier=0).
        let prev_rt_tier = crate::emit::host_rt_tier();
        crate::emit::set_host_rt_tier(0);
        sites::set_host_rt_mode(false, sites::TrianglePositions::Pool, false);
        let miss_cfg = LegacyShaderConfig {
            no_rt_miss: true,
            ..Default::default()
        };
        let mut miss_ok = 0usize;
        let mut miss_fail = Vec::new();
        legacy::with_config(miss_cfg, || {
            for &h in MISS_18 {
                let raw = containers.get(h).expect("miss container");
                match translate_strict(raw) {
                    Ok(mut hs) => {
                        let val_res = validator.validate(&mut hs.dxil);
                        let sfi0 = legacy::read_sfi0(&hs.dxil);
                        let rt_flag = (sfi0 & SFI0_RAYTRACING_1_1) != 0;
                        let structures = psv0_structure_count(&hs.dxil);
                        let rtas_srvs: Vec<u8> = hs
                            .root_srvs
                            .iter()
                            .copied()
                            .filter(|&s| sites::is_rtas_slot(s))
                            .collect();
                        let rtas_ud: Vec<u32> = hs
                            .user_data
                            .iter()
                            .filter_map(|u| match u.root {
                                crate::native::RootType::Other(k)
                                    if (sites::USER_RTAS..sites::USER_RTAS + u32::from(sites::RTAS_VIEWS)).contains(&k) =>
                                {
                                    Some(k)
                                }
                                _ => None,
                            })
                            .collect();
                        let rt_uavs: Vec<u8> = hs
                            .root_uavs
                            .iter()
                            .copied()
                            .filter(|&s| {
                                (sites::SLOT_INSTANCES..sites::SLOT_INSTANCES + sites::RTAS_VIEWS).contains(&s)
                                    || s == sites::SLOT_POOL
                                    || s == sites::SLOT_RT_COUNTS
                            })
                            .collect();
                        let disasm = dump_dxil_ir(&hs.dxil, &format!("miss-{h}"));
                        let rq_alloc = count_substr(&disasm, "call i32 @dx.op.allocateRayQuery");
                        let rq_ops = count_substr(&disasm, "@dx.op.rayQuery_");
                        let isfin = count_substr(&disasm, "isfinite");
                        let rtas_decl = count_substr(&disasm, "RaytracingAccelerationStructure");
                        let ok = val_res.is_ok()
                            && !rt_flag
                            && structures == 0
                            && rtas_srvs.is_empty()
                            && rtas_ud.is_empty()
                            && rt_uavs.is_empty()
                            && rq_alloc == 0
                            && rq_ops == 0
                            && rtas_decl == 0
                            && isfin == 0;
                        println!(
                            "MISS {h}: val={} sfi0_rt={} structs={} rtas_srvs={rtas_srvs:?} rtas_ud={rtas_ud:?} rt_uavs={rt_uavs:?} rq_alloc={rq_alloc} rq_ops={rq_ops} rtas_decl={rtas_decl} isfinite={isfin} bytes={}",
                            if val_res.is_ok() { "OK" } else { "ERR" },
                            rt_flag,
                            structures,
                            hs.dxil.len()
                        );
                        if ok {
                            miss_ok += 1;
                        } else {
                            miss_fail.push(format!("{h}: val={val_res:?} rt_flag={rt_flag} structs={structures} rtas_srvs={rtas_srvs:?} rtas_ud={rtas_ud:?} rt_uavs={rt_uavs:?} rq_alloc={rq_alloc} rq_ops={rq_ops} rtas_decl={rtas_decl} isfin={isfin}"));
                        }
                    }
                    Err(e) => {
                        println!("MISS {h}: STRICT TRANSLATE ERR: {e}");
                        miss_fail.push(format!("{h}: strict translate err {e}"));
                    }
                }
            }
        });
        println!("=== MISS SUMMARY: {miss_ok}/{} OK ===", MISS_18.len());

        // Part 2: 16/16 battlemage under committed_guard=true + host_intel_windows=true.
        crate::emit::set_host_rt_tier(prev_rt_tier);
        sites::set_host_rt_mode(true, sites::TrianglePositions::Pool, true);
        let prev_intel = crate::emit::TEST_INTEL_WINDOWS.replace(Some(true));
        let mut bmg_ok = 0usize;
        let mut bmg_fail = Vec::new();
        for &h in BMG_16 {
            let raw = containers.get(h).expect("bmg container");
            match translate_strict(raw) {
                Ok(mut hs) => {
                    let val_res = validator.validate(&mut hs.dxil);
                    let sfi0 = legacy::read_sfi0(&hs.dxil);
                    let structures = psv0_structure_count(&hs.dxil);
                    let disasm = dump_dxil_ir(&hs.dxil, &format!("bmg-{h}"));
                    let rq_alloc = count_substr(&disasm, "call i32 @dx.op.allocateRayQuery");
                    let rq_calls = disasm.lines().filter(|l| l.contains("call ") && l.contains("@dx.op.rayQuery_")).count();
                    let barriers = disasm.lines().filter(|l| l.contains("call void @dx.op.barrier(")).count();
                    let isfin = count_substr(&disasm, "isfinite");
                    let guard_res = check_committed_getters_guarded(&disasm);
                    let ok = val_res.is_ok() && isfin == 0 && guard_res.is_ok() && rq_alloc > 0;
                    println!(
                        "BMG  {h}: val={} sfi0={sfi0:#x} structs={structures} rq_alloc={rq_alloc} rq_calls={rq_calls} barriers={barriers} guard={} isfinite={isfin} bytes={} root_srvs={:?} root_uavs={:?}",
                        if val_res.is_ok() { "OK" } else { "ERR" },
                        if guard_res.is_ok() { "OK" } else { "ERR" },
                        hs.dxil.len(),
                        hs.root_srvs,
                        hs.root_uavs,
                    );
                    if h == "559d9f0184e15fe3" {
                        for (ln, line) in disasm.lines().enumerate() {
                            if line.contains("@dx.op.barrier(") || line.contains("atomicrmw") && line.contains("2036") {
                                println!("  559d9f01:{ln}: {}", line.trim());
                            }
                        }
                    }
                    if ok {
                        bmg_ok += 1;
                    } else {
                        bmg_fail.push(format!("{h}: val={val_res:?} guard={guard_res:?} rq_alloc={rq_alloc} isfin={isfin}"));
                    }
                }
                Err(e) => {
                    println!("BMG  {h}: STRICT TRANSLATE ERR: {e}");
                    bmg_fail.push(format!("{h}: strict translate err {e}"));
                }
            }
        }
        crate::emit::TEST_INTEL_WINDOWS.set(prev_intel);
        println!("=== BMG SUMMARY: {bmg_ok}/{} OK ===", BMG_16.len());

        assert!(miss_fail.is_empty(), "MISS failures:\n{}", miss_fail.join("\n"));
        assert!(bmg_fail.is_empty(), "BMG failures:\n{}", bmg_fail.join("\n"));
    }

    fn make_eligible_site() -> sites::Site {
        static OUTS: &[(u8, Meaning)] = &[
            (31, Meaning::Hit),
            (16, Meaning::CommittedTOrEntry),
            (49, Meaning::Zero),
        ];
        static CANDS: &[(u8, Meaning)] = &[
            (46, Meaning::T),
            (50, Meaning::HitKind),
            (52, Meaning::Zero),
            (29, Meaning::Hit),
        ];
        sites::Site {
            entry: 0x2ff0,
            exit: 0x3818,
            test: 0x329c,
            bottom: None,
            ray: [16, 34, 36, 43, 33, 35, 38],
            view: 0x2ef4,
            roots: &[],
            flags: sites::FORCE_NON_OPAQUE,
            lane_flags: None,
            mask: 0xff,
            tmin: Tmin::Const(0.0),
            outputs: OUTS,
            loads: &[],
            body: Some(sites::Body {
                c: 0x3694,
                j: 0x36b0,
                decision: 50,
                commit: sites::Commit::Ne(0xfe),
                candidates: CANDS,
                loads: &[],
                scalars: &[],
            }),
            group: &[],
        }
    }

    #[test]
    fn backface_split_eligibility_predicate() {
        let prev = TEST_RQ_BACKFACE_SPLIT.replace(Some(true));
        let base = make_eligible_site();
        assert!(is_backface_split_eligible(&base, None));

        // Kill-switch off disables eligibility.
        TEST_RQ_BACKFACE_SPLIT.set(Some(false));
        assert!(!is_backface_split_eligible(&base, None));
        TEST_RQ_BACKFACE_SPLIT.set(Some(true));

        // Wrong commit kind.
        let mut s = base.clone();
        s.body.as_mut().unwrap().commit = sites::Commit::Eq(0xfe);
        assert!(!is_backface_split_eligible(&s, None));
        s.body.as_mut().unwrap().commit = sites::Commit::Ne(0xff);
        assert!(!is_backface_split_eligible(&s, None));

        // Wrong flags (not exact FORCE_NON_OPAQUE).
        let mut s = base.clone();
        s.flags = sites::CULL_BACK_FACING_TRIANGLES;
        assert!(!is_backface_split_eligible(&s, None));
        s.flags = sites::FORCE_NON_OPAQUE | sites::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        assert!(!is_backface_split_eligible(&s, None));

        // lane_flags or dynamic-register ray flags present (const DynamicSsa from auto-bvh-lift IS eligible).
        let mut s = base.clone();
        s.lane_flags = Some(12);
        assert!(!is_backface_split_eligible(&s, None));
        let const_dyn_ssa = DynamicSsa {
            flags_static: sites::FORCE_NON_OPAQUE,
            flags: SsaU32::Const(sites::FORCE_NON_OPAQUE),
            mask: SsaU32::Const(0xff),
            mask_shifted_24: false,
            tmin: Tmin::Const(0.0),
        };
        assert!(is_backface_split_eligible(&base, Some(const_dyn_ssa)));
        let reg_flags_ssa = DynamicSsa {
            flags: SsaU32::Reg(crate::ir::Reg::V(10)),
            ..const_dyn_ssa
        };
        assert!(!is_backface_split_eligible(&base, Some(reg_flags_ssa)));
        let bad_static_flags_ssa = DynamicSsa {
            flags_static: sites::CULL_BACK_FACING_TRIANGLES,
            ..const_dyn_ssa
        };
        assert!(!is_backface_split_eligible(&base, Some(bad_static_flags_ssa)));

        // Non-empty site loads, body loads, or group.
        static FAKE_LOADS: &[(usize, sites::Field)] = &[(0x100, sites::Field::InstanceId)];
        let mut s = base.clone();
        s.loads = FAKE_LOADS;
        assert!(!is_backface_split_eligible(&s, None));
        let mut s = base.clone();
        s.body.as_mut().unwrap().loads = FAKE_LOADS;
        assert!(!is_backface_split_eligible(&s, None));
        let mut s = base.clone();
        s.group = &[1];
        assert!(!is_backface_split_eligible(&s, None));

        // Disallowed output, candidate, or scalar meanings.
        static BAD_OUTS: &[(u8, Meaning)] = &[(31, Meaning::HitKind)];
        let mut s = base.clone();
        s.outputs = BAD_OUTS;
        assert!(!is_backface_split_eligible(&s, None));
        static BAD_CANDS: &[(u8, Meaning)] = &[(46, Meaning::BaryI)];
        let mut s = base.clone();
        s.body.as_mut().unwrap().candidates = BAD_CANDS;
        assert!(!is_backface_split_eligible(&s, None));
        static OK_SCALARS: &[(u8, Meaning)] = &[(32, Meaning::Zero)];
        static BAD_SCALARS: &[(u8, Meaning)] = &[(32, Meaning::Instance)];
        let mut s = base.clone();
        s.body.as_mut().unwrap().scalars = OK_SCALARS;
        assert!(is_backface_split_eligible(&s, None));
        s.body.as_mut().unwrap().scalars = BAD_SCALARS;
        assert!(!is_backface_split_eligible(&s, None));

        // Body size guard (j > c && j - c <= 64).
        let mut s = base.clone();
        s.body.as_mut().unwrap().j = s.body.as_ref().unwrap().c;
        assert!(!is_backface_split_eligible(&s, None));
        s.body.as_mut().unwrap().j = s.body.as_ref().unwrap().c + 65;
        assert!(!is_backface_split_eligible(&s, None));
        s.body.as_mut().unwrap().j = s.body.as_ref().unwrap().c + 64;
        assert!(is_backface_split_eligible(&s, None));

        // No body.
        let mut s = base.clone();
        s.body = None;
        assert!(!is_backface_split_eligible(&s, None));

        TEST_RQ_BACKFACE_SPLIT.set(prev);
    }

    /// Real-corpus validation of all 18 shaders / 26 `Commit::Ne(0xfe)` sites across
    /// `nv_w32`, `amd_w32`, and `amd_w64` using `TEST_RQ_BACKFACE_SPLIT` to compare `=0`
    /// vs `=1` in one binary, verifying `STAT_RAYQUERY_BACKFACE_SPLIT == 26` per target,
    /// `dxil.dll val=OK`, `0` allocas, `0` SM6 `isfinite()`, and dumping `nv_w32` `~b` DXILs.
    #[test]
    #[ignore = "NS3-5.1 offline retail validation of 18 backface-split shaders (26 sites)"]
    fn ns3_51_backface_split_corpus_18() {
        use std::collections::{BTreeMap, HashSet};
        use std::path::PathBuf;
        use crate::dxbc::Container;
        use crate::emit::sites;
        use crate::emit::validator::Validator;

        const SHADERS_18: &[&str] = &[
            "08e50a381bf0a55d",
            "0f9382de73901605",
            "0fa0a1fcb90a8d21",
            "306e8053bb5c7b83",
            "3592426e3e9142d8",
            "381ef16494cc782d",
            "3adb6fc86da11a5b",
            "41d9434155880e8a",
            "6d7fe7745ab9c6d8",
            "8e5d070d8d4793ea",
            "9ac4b1d124bf5473",
            "a74a0746279f960d",
            "aeb93e0888250bd3",
            "b58eb3ca6ee46427",
            "ca91c1392fd098a4",
            "d5f6125b52723fc9",
            "f22a76fcb967ee59",
            "f76abe011ea678b3",
        ];
        const DUMP_3: &[&str] = &[
            "f22a76fcb967ee59",
            "3592426e3e9142d8",
            "b58eb3ca6ee46427",
        ];

        fn translate_strict(raw: &[u8]) -> Result<crate::emit::HostShader, String> {
            let c = Container::parse(raw).map_err(|e| format!("parse: {e}"))?;
            let mut native = crate::emit::translated_program(&c).map_err(|e| format!("decode: {e}"))?;
            crate::emit::postfx::apply(&mut native);
            let p = crate::spill::build(&native).map_err(|e| format!("spill: {e}"))?;
            let q = sites::substituted(&c, &native, &p)
                .ok_or_else(|| "sites::substituted returned None".to_owned())?;
            crate::emit::translate_built(&c, &native, &q)
                .map_err(|e| format!("translate_built: {e}"))
        }

        fn dump_dxil_ir(dxil: &[u8], tag: &str) -> String {
            let tmp = std::env::temp_dir().join(format!("ns3-51-bs-{tag}-{}.dxil", std::process::id()));
            std::fs::write(&tmp, dxil).expect("write temp dxil");
            let dxc = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe";
            let out = std::process::Command::new(dxc)
                .args(["-dumpbin"])
                .arg(&tmp)
                .output()
                .expect("run dxc -dumpbin");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "dxc -dumpbin failed for {tag}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).into_owned()
        }

        fn count_insts(disasm: &str) -> usize {
            disasm
                .lines()
                .filter(|l| {
                    let t = l.trim_start();
                    !t.is_empty()
                        && !t.starts_with(';')
                        && !t.starts_with('!')
                        && !t.starts_with("define ")
                        && !t.starts_with("declare ")
                        && !t.starts_with("attributes ")
                        && !t.starts_with("target ")
                        && !t.starts_with("source_filename")
                        && !t.starts_with('%')
                        || t.contains(" = ")
                        || t.starts_with("call ")
                        || t.starts_with("br ")
                        || t.starts_with("ret ")
                        || t.starts_with("switch ")
                        || t.starts_with("store ")
                })
                .filter(|l| {
                    let t = l.trim_start();
                    !t.starts_with(";")
                        && !t.starts_with("!")
                        && !t.starts_with("define ")
                        && !t.starts_with("declare ")
                        && !t.starts_with("attributes ")
                        && !t.starts_with("target ")
                        && !t.starts_with("source_filename")
                        && !t.starts_with('%')
                            || t.contains(" = ")
                })
                .filter(|l| {
                    let t = l.trim_start();
                    !t.starts_with("%dx.types.") && !t.starts_with("%struct.")
                })
                .count()
        }

        let local = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA");
        let catalog = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
        let bytes = std::fs::read(&catalog).expect("read created-shaders.bin");
        let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
        let mut need: HashSet<&str> = SHADERS_18.iter().copied().collect();
        let mut containers: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        while let Some((len, tail)) = rest.split_first_chunk::<4>() {
            let n = u32::from_le_bytes(*len) as usize;
            let Some((c, tail)) = tail.split_at_checked(n) else { break };
            let h = blake3::hash(c).to_hex();
            let short = &h[..16];
            if need.remove(short) {
                containers.insert(short.to_owned(), c.to_vec());
                if need.is_empty() {
                    break;
                }
            }
            rest = tail;
        }
        assert!(need.is_empty(), "Missing retail containers: {need:?}");

        let val_path = Validator::default_path().expect("dxil.dll not found");
        let mut validator = Validator::load(Some(&val_path)).expect("load dxil.dll");
        let dump_dir = PathBuf::from(r"C:\projects\GTAVI CL\runs\replace-bisect\ns3-51-w2-backface-dxil");
        std::fs::create_dir_all(&dump_dir).expect("create dump dir");

        let prev_nv = super::super::TEST_HOST_NVIDIA.get();
        let prev_amd = super::super::TEST_HOST_AMD.get();
        let prev_amd_win = super::super::TEST_HOST_AMD_WINDOWS.get();
        let prev_w32 = super::super::TEST_HOST_WAVE32.get();
        let prev_bs = TEST_RQ_BACKFACE_SPLIT.get();
        let prev_rt_tier = crate::emit::host_rt_tier();
        crate::emit::set_host_rt_tier(11);
        sites::set_host_rt_mode(true, sites::TrianglePositions::Pool, false);

        let targets = [
            ("nv_w32", true, false, false, true),
            ("amd_w32", false, true, true, true),
            ("amd_w64", false, true, true, false),
        ];
        let mut fails = Vec::new();
        for (tname, nv, amd, amd_win, w32) in targets {
            super::super::TEST_HOST_NVIDIA.set(Some(nv));
            super::super::TEST_HOST_AMD.set(Some(amd));
            super::super::TEST_HOST_AMD_WINDOWS.set(Some(amd_win));
            super::super::TEST_HOST_WAVE32.set(Some(w32));

            let before_stat = rayquery_backface_split_count();
            let mut ok_count = 0usize;
            for &h in SHADERS_18 {
                let raw = containers.get(h).expect("container");
                TEST_RQ_BACKFACE_SPLIT.set(Some(false));
                let base_hs = match translate_strict(raw) {
                    Ok(mut hs) => {
                        let _ = validator.validate(&mut hs.dxil);
                        hs
                    }
                    Err(e) => {
                        fails.push(format!("{tname} {h} base err: {e}"));
                        continue;
                    }
                };
                let base_ir = dump_dxil_ir(&base_hs.dxil, &format!("{tname}-{h}-off"));

                TEST_RQ_BACKFACE_SPLIT.set(Some(true));
                let mut split_hs = match translate_strict(raw) {
                    Ok(hs) => hs,
                    Err(e) => {
                        fails.push(format!("{tname} {h} split err: {e}"));
                        continue;
                    }
                };
                let val_res = validator.validate(&mut split_hs.dxil);
                let split_ir = dump_dxil_ir(&split_hs.dxil, &format!("{tname}-{h}-on"));
                let allocas = split_ir.matches(" alloca ").count();
                let isfin = split_ir.matches("isfinite").count();
                let rq_alloc_0 = base_ir.matches("call i32 @dx.op.allocateRayQuery").count();
                let rq_alloc_1 = split_ir.matches("call i32 @dx.op.allocateRayQuery").count();
                let rq_proc_0 = base_ir.matches("call i1 @dx.op.rayQuery_Proceed.i1").count();
                let rq_proc_1 = split_ir.matches("call i1 @dx.op.rayQuery_Proceed.i1").count();
                let rq_trace_0 = base_ir.matches("@dx.op.rayQuery_TraceRayInline").count();
                let rq_trace_1 = split_ir.matches("@dx.op.rayQuery_TraceRayInline").count();
                let blocks_0 = base_ir.matches("; <label>:").count();
                let blocks_1 = split_ir.matches("; <label>:").count();
                let insts_0 = count_insts(&base_ir);
                let insts_1 = count_insts(&split_ir);
                let ok = val_res.is_ok() && allocas == 0 && isfin == 0;
                println!(
                    "BS {tname:7} {h}: val={} bytes={}->{} insts={}->{} blks={}->{} rq_alloc={}->{} trace={}->{} proc={}->{} allocas={allocas} isfin={isfin}",
                    if val_res.is_ok() { "OK" } else { "ERR" },
                    base_hs.dxil.len(),
                    split_hs.dxil.len(),
                    insts_0,
                    insts_1,
                    blocks_0,
                    blocks_1,
                    rq_alloc_0,
                    rq_alloc_1,
                    rq_trace_0,
                    rq_trace_1,
                    rq_proc_0,
                    rq_proc_1,
                );
                if ok {
                    ok_count += 1;
                } else {
                    fails.push(format!("{tname} {h}: val={val_res:?} allocas={allocas} isfin={isfin}"));
                }
                if tname == "nv_w32" && DUMP_3.contains(&h) {
                    let out_path = dump_dir.join(format!("{h}.compute.dxil"));
                    std::fs::write(&out_path, &split_hs.dxil).expect("write dumped dxil");
                    println!("  DUMPED {}", out_path.display());
                }
            }
            let delta = rayquery_backface_split_count() - before_stat;
            println!("=== {tname}: {ok_count}/{} val=OK, STAT_RAYQUERY_BACKFACE_SPLIT delta={delta} ===", SHADERS_18.len());
            if delta != 26 {
                fails.push(format!("{tname}: expected STAT_RAYQUERY_BACKFACE_SPLIT delta=26, got {delta}"));
            }
        }

        super::super::TEST_HOST_NVIDIA.set(prev_nv);
        super::super::TEST_HOST_AMD.set(prev_amd);
        super::super::TEST_HOST_AMD_WINDOWS.set(prev_amd_win);
        super::super::TEST_HOST_WAVE32.set(prev_w32);
        TEST_RQ_BACKFACE_SPLIT.set(prev_bs);
        crate::emit::set_host_rt_tier(prev_rt_tier);

        assert!(fails.is_empty(), "Backface split failures:\n{}", fails.join("\n"));
    }

    #[test]
    fn w3_f22a_alloc_ray_flags_and_switches() {
        let prev_nv = super::super::TEST_HOST_NVIDIA.replace(Some(true));
        let prev_cs = TEST_RQ_COALESCE_STATIC.replace(Some(true));
        let prev_1t = TEST_RQ_BACKFACE_1TRACE.replace(Some(true));

        let before = rayquery_coalesce_static_count();
        // On NVIDIA: CULL_BACK (0x10), CULL_FRONT (0x20), FORCE_NON_OPAQUE (0x2) strip from
        // AllocateRayQuery while FORCE_OPAQUE (0x1), ACCEPT_FIRST_HIT (0x4), SKIP_PROC (0x200) stay.
        assert_eq!(alloc_ray_flags(CULL_BACK_FACING_TRIANGLES, true, false), 0x200);
        assert_eq!(alloc_ray_flags(sites::FORCE_NON_OPAQUE, true, true), 0x200);
        assert_eq!(alloc_ray_flags(sites::FORCE_OPAQUE | CULL_FRONT_FACING_TRIANGLES, true, false), 0x201);
        assert_eq!(
            alloc_ray_flags(sites::ACCEPT_FIRST_HIT_AND_END_SEARCH | CULL_BACK_FACING_TRIANGLES, true, false),
            0x204
        );
        assert_eq!(alloc_ray_flags(sites::FORCE_OPAQUE, true, false), 0x201);
        assert!(rayquery_coalesce_static_count() >= before + 4);

        // On non-NVIDIA (AMD/Intel): CULL_BACK stays static on regular sites; only BackfaceSplit's
        // rare fallback strips FORCE_NON_OPAQUE.
        super::super::TEST_HOST_NVIDIA.set(Some(false));
        assert_eq!(alloc_ray_flags(CULL_BACK_FACING_TRIANGLES, true, false), 0x210);
        assert_eq!(alloc_ray_flags(sites::FORCE_NON_OPAQUE, true, true), 0x200);
        assert_eq!(alloc_ray_flags(sites::FORCE_NON_OPAQUE, true, false), 0x202);

        // Kill-switch =0 restores exact unmodified flags on all vendors.
        TEST_RQ_COALESCE_STATIC.set(Some(false));
        super::super::TEST_HOST_NVIDIA.set(Some(true));
        assert_eq!(alloc_ray_flags(CULL_BACK_FACING_TRIANGLES, true, false), 0x210);
        assert_eq!(alloc_ray_flags(sites::FORCE_NON_OPAQUE, true, true), 0x202);

        // 1-trace switch toggle.
        assert!(rq_backface_1trace_enabled());
        TEST_RQ_BACKFACE_1TRACE.set(Some(false));
        assert!(!rq_backface_1trace_enabled());

        super::super::TEST_HOST_NVIDIA.set(prev_nv);
        TEST_RQ_COALESCE_STATIC.set(prev_cs);
        TEST_RQ_BACKFACE_1TRACE.set(prev_1t);
    }

    #[test]
    fn w3_f22a_stat_counters_real_shaders() {
        use std::collections::{BTreeMap, HashSet};
        use std::path::PathBuf;

        let local = match std::env::var("LOCALAPPDATA") {
            Ok(v) => v,
            Err(_) => return,
        };
        let catalog = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
        let Ok(bytes) = std::fs::read(&catalog) else {
            return;
        };
        let Some(mut rest) = bytes.strip_prefix(b"VICPSHD1") else {
            return;
        };
        const TOP3: &[&str] = &[
            "f22a76fcb967ee59",
            "36f04a4ed0ad1d9b",
            "6d7fe7745ab9c6d8",
        ];
        let mut need: HashSet<&str> = TOP3.iter().copied().collect();
        let mut containers: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        while let Some((len, tail)) = rest.split_first_chunk::<4>() {
            let n = u32::from_le_bytes(*len) as usize;
            let Some((c, tail)) = tail.split_at_checked(n) else {
                break;
            };
            let h = blake3::hash(c).to_hex();
            let short = &h[..16];
            if need.remove(short) {
                containers.insert(short.to_owned(), c.to_vec());
                if need.is_empty() {
                    break;
                }
            }
            rest = tail;
        }
        assert!(need.is_empty(), "Missing Top 3 retail containers: {need:?}");

        let prev_nv = super::super::TEST_HOST_NVIDIA.replace(Some(true));
        let prev_amd = super::super::TEST_HOST_AMD.replace(Some(false));
        let prev_w32 = super::super::TEST_HOST_WAVE32.replace(Some(true));
        let prev_bs = TEST_RQ_BACKFACE_SPLIT.replace(Some(true));
        let prev_1t = TEST_RQ_BACKFACE_1TRACE.replace(Some(true));
        let prev_cs = TEST_RQ_COALESCE_STATIC.replace(Some(true));
        let prev_rt_tier = crate::emit::host_rt_tier();
        crate::emit::set_host_rt_tier(11);
        sites::set_host_rt_mode(true, sites::TrianglePositions::Pool, false);

        let b_split = rayquery_backface_split_count();
        let b_1t = rayquery_backface_1trace_count();
        let b_cs = rayquery_coalesce_static_count();
        let b_bp = rayquery_branchless_proceed_count();
        let b_ed = rayquery_ext_defer_count();

        for &h in TOP3 {
            crate::emit::translate(containers.get(h).unwrap()).expect("translate top3 nv_w32");
        }

        let d_split = rayquery_backface_split_count() - b_split;
        let d_1t = rayquery_backface_1trace_count() - b_1t;
        let d_cs = rayquery_coalesce_static_count() - b_cs;
        let d_bp = rayquery_branchless_proceed_count() - b_bp;
        let d_ed = rayquery_ext_defer_count() - b_ed;

        // f22a76fc has 2 BackfaceSplit sites + 3 normal sites; 36f04a4e has 4 sites;
        // 6d7fe774 has 6 extended sites + 1 BackfaceSplit site.
        println!(
            "STAT_TOP3(nv_w32): split=+{d_split} 1trace=+{d_1t} coalesce=+{d_cs} branchless_proceed=+{d_bp} ext_defer=+{d_ed}"
        );
        assert_eq!(d_split, 3, "expected 3 BackfaceSplit sites (f22a S4/S5 + 6d7f S7)");
        assert_eq!(d_1t, 3, "expected 3 1-trace-first sites");
        assert!(d_cs >= 10, "expected >=10 coalesced AllocateRayQuery sites, got {d_cs}");
        assert!(d_bp >= 16, "expected >=16 branchless Proceed steps, got {d_bp}");
        assert_eq!(d_ed, 6, "expected 6 extended-field deferred sites in 6d7fe774");

        // Verify kill-switches disable 1trace and coalesce cleanly without breaking translate.
        TEST_RQ_BACKFACE_1TRACE.set(Some(false));
        TEST_RQ_COALESCE_STATIC.set(Some(false));
        let b_1t_off = rayquery_backface_1trace_count();
        let b_cs_off = rayquery_coalesce_static_count();
        crate::emit::translate(containers.get("f22a76fcb967ee59").unwrap())
            .expect("translate f22a kill-switch off");
        assert_eq!(rayquery_backface_1trace_count() - b_1t_off, 0);
        assert_eq!(rayquery_coalesce_static_count() - b_cs_off, 0);

        super::super::TEST_HOST_NVIDIA.set(prev_nv);
        super::super::TEST_HOST_AMD.set(prev_amd);
        super::super::TEST_HOST_WAVE32.set(prev_w32);
        TEST_RQ_BACKFACE_SPLIT.set(prev_bs);
        TEST_RQ_BACKFACE_1TRACE.set(prev_1t);
        TEST_RQ_COALESCE_STATIC.set(prev_cs);
        crate::emit::set_host_rt_tier(prev_rt_tier);
    }

    #[test]
    fn sound_rays_all_card_bitwise_ir_and_semantics() {
        use crate::emit::bitcode::{Const, Op};

        let eval = |tmin: u32, clamp_tmin: bool, tmax: u32, origin: [u32; 3], dir: [u32; 3]| -> (bool, u32, u32, String) {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let tmin_v = s.m.f32(tmin);
            let tmax_v = s.m.f32(tmax);
            let origin_v = origin.map(|b| s.m.f32(b));
            let dir_v = dir.map(|b| s.m.f32(b));
            let (valid, tmin_out, tmax_out) = emit_ray_valid(
                &mut s,
                entry,
                tmin_v,
                clamp_tmin,
                tmax_v,
                origin_v,
                dir_v,
            );
            s.m.terminate(entry, Term::Ret);
            assert!(s.m.verify().is_ok(), "{:?}", s.m.verify());
            let ir = s.m.print_ir();
            assert!(!ir.contains("fcmp"), "emit_ray_valid must not emit fcmp:\n{ir}");
            assert!(!ir.contains("isfinite"), "emit_ray_valid must not emit isfinite:\n{ir}");
            let mut vals = vec![0u32; s.m.insts().len()];
            let read_v = |v: V, vals: &[u32], m: &crate::emit::bitcode::Module| -> u32 {
                match v {
                    V::Inst(i) => vals[i as usize],
                    V::Const(c) => match m.consts()[c as usize].1 {
                        Const::Int(x) => x as u32,
                        Const::Float(b) => b,
                        _ => panic!("unexpected const"),
                    },
                    _ => panic!("unexpected value"),
                }
            };
            for &id in &s.m.blocks()[entry].body {
                let out = match s.m.insts()[id as usize].op {
                    Op::Cast(Cast::Bitcast, x) => read_v(x, &vals, &s.m),
                    Op::Bin(Bin::And, a, b) => read_v(a, &vals, &s.m) & read_v(b, &vals, &s.m),
                    Op::Bin(Bin::Or, a, b) => read_v(a, &vals, &s.m) | read_v(b, &vals, &s.m),
                    Op::Cmp(p, a, b) => {
                        let (x, y) = (read_v(a, &vals, &s.m), read_v(b, &vals, &s.m));
                        let ok = match p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IULT => x < y,
                            pred::IULE => x <= y,
                            pred::SLE => (x as i32) <= (y as i32),
                            other => panic!("unexpected cmp pred {other}"),
                        };
                        u32::from(ok)
                    }
                    Op::Select(c, t, f) => {
                        if read_v(c, &vals, &s.m) != 0 {
                            read_v(t, &vals, &s.m)
                        } else {
                            read_v(f, &vals, &s.m)
                        }
                    }
                    ref other => panic!("unexpected op in emit_ray_valid: {other:?}"),
                };
                vals[id as usize] = out;
            }
            (
                read_v(valid, &vals, &s.m) != 0,
                read_v(tmin_out, &vals, &s.m),
                read_v(tmax_out, &vals, &s.m),
                ir,
            )
        };

        let unit_dir = [0, 0, 1.0_f32.to_bits()];
        let (ok, _, _, ir) = eval(0, false, 1.0_f32.to_bits(), [0; 3], unit_dir);
        assert!(ok, "unit ray must be valid");
        assert!(ir.contains("2147483647"), "expected 0x7FFF_FFFF mask:\n{ir}");
        assert!(ir.contains("2139095040"), "expected 0x7F80_0000 bound:\n{ir}");
        assert!(ir.contains("8388608"), "expected 0x0080_0000 MIN_POSITIVE bound:\n{ir}");
        assert!(ir.contains("Cmp(36,"), "expected unsigned IULT (<) checks:\n{ir}");

        let inf = f32::INFINITY.to_bits();
        let ninf = f32::NEG_INFINITY.to_bits();
        let nan = f32::NAN.to_bits();
        let fmax = f32::MAX.to_bits();
        let min_pos = f32::MIN_POSITIVE.to_bits();
        let neg_zero = (-0.0_f32).to_bits();

        // Finite origin/dir & non-denormal dir (>= 0x0080_0000).
        assert!(!eval(0, false, 1.0_f32.to_bits(), [0, inf, 0], unit_dir).0, "+Inf origin");
        assert!(!eval(0, false, 1.0_f32.to_bits(), [ninf, 0, 0], unit_dir).0, "-Inf origin");
        assert!(!eval(0, false, 1.0_f32.to_bits(), [0, 0, nan], unit_dir).0, "NaN origin");
        assert!(!eval(0, false, 1.0_f32.to_bits(), [0; 3], [inf, 0, 1.0_f32.to_bits()]).0, "+Inf dir");
        assert!(!eval(0, false, 1.0_f32.to_bits(), [0; 3], [0, ninf, 1.0_f32.to_bits()]).0, "-Inf dir");
        assert!(!eval(0, false, 1.0_f32.to_bits(), [0; 3], [0, 0, nan]).0, "NaN dir");
        assert!(!eval(0, false, 1.0_f32.to_bits(), [0; 3], [0, neg_zero, 0]).0, "zero dir");
        assert!(!eval(0, false, 1.0_f32.to_bits(), [0; 3], [1, 0, 0x807F_FFFF]).0, "denormal dir");
        assert!(eval(0, false, 1.0_f32.to_bits(), [0; 3], [0, 0x8000_0000 | min_pos, 0]).0, "-MIN_POSITIVE dir");

        // tmax <= +Inf (clamped to f32::MAX) and finite tmin.
        let (ok, _, tmax_out, _) = eval(0.5_f32.to_bits(), true, inf, [fmax, 0, 0], unit_dir);
        assert!(ok && tmax_out == fmax, "+Inf tmax valid and clamped to f32::MAX");
        assert!(!eval(0, false, ninf, [0; 3], unit_dir).0, "-Inf tmax");
        assert!(!eval(0, false, nan, [0; 3], unit_dir).0, "NaN tmax");
        assert!(eval(0, false, neg_zero, [0; 3], unit_dir).0, "-0.0 tmax with +0.0 tmin");
        assert!(!eval(inf, true, inf, [0; 3], unit_dir).0, "+Inf tmin");
        assert!(!eval(ninf, true, 1.0_f32.to_bits(), [0; 3], unit_dir).0, "-Inf tmin");
        assert!(!eval(nan, true, 1.0_f32.to_bits(), [0; 3], unit_dir).0, "NaN tmin");
        let (ok, tmin_out, _, _) = eval((-1.0_f32).to_bits(), true, 1.0_f32.to_bits(), [0; 3], unit_dir);
        assert!(ok && tmin_out == 0, "negative finite tmin clamped to +0.0");
        assert!(!eval(2.0_f32.to_bits(), true, 1.0_f32.to_bits(), [0; 3], unit_dir).0, "tmin > tmax");
    }

    #[test]
    fn cull_non_opaque_and_static_all_opaque_dynamic_branch() {
        assert_eq!(classify_all_opaque(sites::FORCE_OPAQUE, false, false), StaticAllOpaque::Always);
        assert_eq!(classify_all_opaque(CULL_NON_OPAQUE, false, false), StaticAllOpaque::Always);
        assert_eq!(classify_all_opaque(CULL_NON_OPAQUE, true, true), StaticAllOpaque::Always);
        assert_eq!(
            classify_all_opaque(sites::FORCE_OPAQUE | sites::FORCE_NON_OPAQUE, false, false),
            StaticAllOpaque::Never
        );
        assert_eq!(classify_all_opaque(0, false, false), StaticAllOpaque::Never);
        assert_eq!(classify_all_opaque(0, true, false), StaticAllOpaque::Dynamic);
        assert_eq!(classify_all_opaque(0, false, true), StaticAllOpaque::Dynamic);
        assert_eq!(
            classify_all_opaque(sites::FORCE_OPAQUE, false, true),
            StaticAllOpaque::Dynamic
        );

        let build = |mode: StaticAllOpaque| {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let walk = s.m.new_block();
            let done = s.m.new_block();
            let flags = s.m.i32(0);
            let rq = s.op(entry, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[flags]);
            s.m.terminate(entry, Term::Br(walk));
            emit_bodyless_proceed(&mut s, entry, walk, done, rq, flags, mode, true, 512);
            s.m.terminate(done, Term::Ret);
            assert!(s.m.verify().is_ok(), "{:?}\n{}", s.m.verify(), s.m.print_ir());
            s.m.print_ir()
        };
        let always_ir = build(StaticAllOpaque::Always);
        assert!(!always_ir.contains("CondBr("), "Always must skip loop:\n{always_ir}");
        let dyn_ir = build(StaticAllOpaque::Dynamic);
        assert!(dyn_ir.contains("Int(129)"), "Dynamic must test (rflags & 0x81):\n{dyn_ir}");
        assert!(dyn_ir.contains("Cmp(33,"), "Dynamic must emit NE compare:\n{dyn_ir}");
        let never_ir = build(StaticAllOpaque::Never);
        assert!(!never_ir.contains("Int(129)"), "Never must not emit 0x81 branch:\n{never_ir}");
        assert!(never_ir.contains("CondBr("), "Never must keep Proceed loop:\n{never_ir}");
    }

    #[test]
    fn indirection_table_kept_for_nvidia_770k_cap() {
        let vmax = crate::emit::shader::VIRTUAL_VIEWS_MAX;
        assert!(use_indirection_table(true, true, 770_622));
        assert!(use_indirection_table(true, true, 999_999));
        assert!(!use_indirection_table(true, true, vmax));
        assert!(!use_indirection_table(true, true, 0));
        assert!(use_indirection_table(true, false, 0));
        assert!(use_indirection_table(true, false, 770_622));
        assert!(!use_indirection_table(false, false, 770_622));
        assert!(!use_indirection_table(false, true, 770_622));
    }

    #[test]
    fn sun_indirection_or_clamp_routes_capped_heap_through_indirection_table() {
        let run = |indirection_on: bool, direct_sm66: bool, title_limit: u32| {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let raw = s.m.i32(42);
            let out = emit_sun_indirection_or_clamp(
                &mut s,
                entry,
                raw,
                indirection_on,
                direct_sm66,
                title_limit,
            );
            s.m.terminate(entry, Term::Ret);
            assert!(s.m.verify().is_ok(), "{:?}", s.m.verify());
            let mut ind_handles = 0usize;
            let mut raw_loads = 0usize;
            let mut umins = Vec::new();
            for inst in s.m.insts() {
                if let crate::emit::bitcode::Op::Call(f, args) = &inst.op {
                    let name = &s.m.funcs()[*f as usize].name;
                    if name == "dx.op.createHandleFromHeap" {
                        ind_handles += 1;
                        assert_eq!(
                            s.m.int_value(args[1]),
                            Some(i64::from(crate::emit::shader::indirection_view_slot()))
                        );
                    } else if name.starts_with("dx.op.rawBufferLoad") {
                        raw_loads += 1;
                    } else if name == "dx.op.binary.i32" && s.m.int_value(args[0]) == Some(40) {
                        umins.push(s.m.int_value(args[2]));
                    }
                }
            }
            (ind_handles, raw_loads, umins, out == raw)
        };

        let vmax = crate::emit::shader::VIRTUAL_VIEWS_MAX;
        // Capped heap under direct SM 6.6 MUST indirect through `IndirectionTable` before clamping.
        let (h, r, u, same) = run(true, true, 770_622);
        assert_eq!((h, r, same), (1, 1, false));
        assert_eq!(u, vec![Some(i64::from(vmax)), Some(770_622)]);

        // Uncapped wide heap (`>= VIRTUAL_VIEWS_MAX` or `0`) bypasses `IndirectionTable`.
        assert_eq!(run(true, true, vmax), (0, 0, vec![Some(i64::from(vmax))], false));
        assert_eq!(run(true, true, 0), (0, 0, vec![], true));

        // Legacy mode with indirection enabled always loads `IndirectionTable`.
        assert_eq!(run(true, false, 770_622).0, 1);
        assert_eq!(run(true, false, 770_622).1, 1);

        // Indirection disabled clamps directly.
        assert_eq!(run(false, true, 770_622), (0, 0, vec![Some(770_622)], false));
    }

    #[test]
    fn s19_nvapi_op98_corner_reorder_and_pure_dxil_ir() {
        let raw = [10, 11, 12, 20, 21, 22, 30, 31, 32];
        assert_eq!(sites::reorder_corners_102(raw), [20, 21, 22, 10, 11, 12, 30, 31, 32]);

        let mut s = Shader::new(false);
        let entry = s.entry;
        let rq_flags = s.m.i32(1);
        let rq = s.op(entry, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[rq_flags]);
        let counter = s.root_uav_handle(0);
        let stores = s.root_uav_handle(1);
        let corners = sites::nvapi_op98_triangle_positions(&mut s, entry, rq, [counter, stores]);
        s.m.terminate(entry, Term::Ret);
        assert!(s.m.verify().is_ok(), "{:?}", s.m.verify());

        let mut counter_ops = 0usize;
        let mut store_offsets = Vec::new();
        let mut saw_ray_flags_195 = false;
        for inst in s.m.insts() {
            if let crate::emit::bitcode::Op::Call(f, args) = &inst.op {
                let name = &s.m.funcs()[*f as usize].name;
                let opcode = args.first().and_then(|&v| s.m.int_value(v));
                if name.starts_with("dx.op.bufferUpdateCounter") && opcode == Some(70) {
                    counter_ops += 1;
                } else if name.starts_with("dx.op.rayQuery_StateScalar") && opcode == Some(195) {
                    saw_ray_flags_195 = true;
                } else if name.starts_with("dx.op.rawBufferStore") && opcode == Some(140) {
                    let off = args.get(3).and_then(|&v| s.m.int_value(v));
                    let val = args.get(4).and_then(|&v| s.m.int_value(v));
                    store_offsets.push((off, val));
                }
            }
        }
        assert!(saw_ray_flags_195, "op98 must query RayFlags (DXIL op 195)");
        assert_eq!(counter_ops, 10, "op98 must emit 1 slot + 9 vertex counter increments");
        assert_eq!(store_offsets, vec![(Some(0), Some(98)), (Some(76), None)]);

        // Returned order must be [1, 0, 2]: first corner is vertex index 1 (counter increment #4, #5, #6).
        let ir = s.m.print_ir();
        assert!(!ir.contains("isfinite"), "op98 must not emit isfinite:\n{ir}");
        assert!(!ir.contains("fcmp"), "op98 must not emit fcmp:\n{ir}");
        let mut seen_ids = corners.to_vec();
        seen_ids.sort_by_key(|v| format!("{v:?}"));
        seen_ids.dedup();
        assert_eq!(seen_ids.len(), 9, "expected 9 distinct corner float values");
    }

    #[test]
    fn s19_op98_probe_dxil_validates_and_declares_u127_space99() {
        use crate::emit::validator::Validator;

        let mut blob = sites::op98_probe_dxil();
        let container = crate::Container::parse(&blob).expect("parse op98 probe DXBC");
        let psv = container.part(crate::FourCC::PSV0).expect("PSV0 part").data;
        let psv_hdr = u32::from_le_bytes(psv[..4].try_into().unwrap()) as usize;
        let table = &psv[4 + psv_hdr..];
        let count = u32::from_le_bytes(table[..4].try_into().unwrap()) as usize;
        let stride = u32::from_le_bytes(table[4..8].try_into().unwrap()) as usize;
        assert_eq!(count, 3, "expected t<SLOT_RTAS> SRV, u0 UAV, and u127/space99 counter UAV");
        assert!(stride >= 24, "unexpected PSV0 resource entry stride {stride}");
        let has_nvapi = table[8..]
            .chunks_exact(stride)
            .take(count)
            .any(|r| {
                let kind = u32::from_le_bytes(r[0..4].try_into().unwrap());
                let space = u32::from_le_bytes(r[4..8].try_into().unwrap());
                let lo = u32::from_le_bytes(r[8..12].try_into().unwrap());
                let hi = u32::from_le_bytes(r[12..16].try_into().unwrap());
                let dxil_kind = u32::from_le_bytes(r[16..20].try_into().unwrap());
                kind == 9
                    && space == sites::NVAPI_SPACE
                    && lo == sites::NVAPI_REGISTER
                    && hi == sites::NVAPI_REGISTER
                    && dxil_kind == 12
            });
        assert!(has_nvapi, "op98 probe must declare u127, space99 UAVStructuredWithCounter (kind=9, dxil_kind=12)");

        // Lazy handle invariant: a compute shader that never calls `nvapi_handles()` must emit zero `space99` bindings.
        let mut plain = Shader::new(false);
        plain.threads = Some([1, 1, 1]);
        plain.m.terminate(plain.entry, Term::Ret);
        let plain_blob = plain.finish();
        let plain_c = crate::Container::parse(&plain_blob).expect("parse plain DXBC");
        if let Some(plain_psv) = plain_c.part(crate::FourCC::PSV0) {
            let hdr = u32::from_le_bytes(plain_psv.data[..4].try_into().unwrap()) as usize;
            let tbl = &plain_psv.data[4 + hdr..];
            if tbl.len() >= 4 {
                let cnt = u32::from_le_bytes(tbl[..4].try_into().unwrap()) as usize;
                if cnt > 0 {
                    let strd = u32::from_le_bytes(tbl[4..8].try_into().unwrap()) as usize;
                    assert!(strd >= 24, "unexpected PSV0 resource entry stride {strd}");
                    assert!(tbl[8..].chunks_exact(strd).take(cnt).all(|r| {
                        u32::from_le_bytes(r[4..8].try_into().unwrap()) != sites::NVAPI_SPACE
                    }));
                }
            }
        }

        // Validate container with Microsoft dxil.dll when present on Windows.
        if let Some(val_path) = Validator::default_path() {
            let mut validator = Validator::load(Some(&val_path)).expect("load dxil.dll");
            validator
                .validate(&mut blob)
                .expect("op98 probe DXIL must pass dxil.dll validation");
        }
    }
}
