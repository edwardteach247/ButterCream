//! Static LDS safety analysis, bounded read-after-read barrier deduplication,
//! speculative-LICM gating, and clean-room bounded newest-at-root BDD guard
//! structurization (`W14D-11`, gated by `LARP_LDS_OPT`, default ON; `=0` disables).
//!
//! - LDS disjointness / lane-privacy & adjacent/RAR barrier dedup adapted from
//!   `88-victory-low-end` PR#4/#5 (`GPL-3.0-or-later`). **Strictly NO
//!   `LDS_WRITE_ONLY_OK` unsafe shortcut!**
//! - Bounded newest-at-root BDD guard structurization is a clean-room Bryant
//!   (1986) ROBDD implementation with explicit node/apply-step/cache caps and
//!   fail-closed `BddOutcome::Overflow` fallback (zero code copied from
//!   `90-blackwall-core`).

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Upper bound (1 MiB) on symbolic byte offsets and per-group lane footprints
/// so 32-bit address addition cannot wrap modulo `2^32`.
#[cfg(test)]
pub(crate) const MAX_LDS_OFFSET: u64 = 1 << 20;

/// DXIL `dx.op.barrier` mode flags.
pub(crate) const BARRIER_SYNC_GROUP: u32 = 1;
pub(crate) const BARRIER_TGSM_FENCE: u32 = 8;
pub(crate) const BARRIER_GROUP_AND_TGSM: u32 = BARRIER_SYNC_GROUP | BARRIER_TGSM_FENCE;

#[cfg(test)]
thread_local! {
    static TEST_LDS_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runtime gate `LARP_LDS_OPT` (default ON; `0`/`off`/`false`/`no` disables).
pub(crate) fn lds_opt_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LDS_OPT.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::bitcode::opt::env_switch_default_on("LARP_LDS_OPT"))
}

#[cfg(test)]
pub(crate) fn with_lds_opt<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_LDS_OPT.replace(Some(on));
    let out = f();
    TEST_LDS_OPT.set(prev);
    out
}

static STAT_BARRIERS_DROPPED: AtomicU64 = AtomicU64::new(0);
static STAT_RAR_DROPPED: AtomicU64 = AtomicU64::new(0);
static STAT_SPEC_LICM_LIFTS: AtomicU64 = AtomicU64::new(0);
static STAT_BDD_NODES: AtomicU64 = AtomicU64::new(0);
static STAT_BDD_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static STAT_BDD_SIMPLIFIED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LdsOptStats {
    pub barriers_dropped: u64,
    pub rar_dropped: u64,
    pub spec_licm_lifts: u64,
    pub bdd_nodes: u64,
    pub bdd_fallbacks: u64,
    pub bdd_simplified: u64,
}

#[inline]
pub(crate) fn record_barrier_drop(rar: bool) {
    STAT_BARRIERS_DROPPED.fetch_add(1, Ordering::Relaxed);
    if rar {
        STAT_RAR_DROPPED.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_spec_licm_lift(count: u64) {
    STAT_SPEC_LICM_LIFTS.fetch_add(count, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_bdd_simplified() {
    STAT_BDD_SIMPLIFIED.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn lds_opt_stats() -> LdsOptStats {
    LdsOptStats {
        barriers_dropped: STAT_BARRIERS_DROPPED.load(Ordering::Relaxed),
        rar_dropped: STAT_RAR_DROPPED.load(Ordering::Relaxed),
        spec_licm_lifts: STAT_SPEC_LICM_LIFTS.load(Ordering::Relaxed),
        bdd_nodes: STAT_BDD_NODES.load(Ordering::Relaxed),
        bdd_fallbacks: STAT_BDD_FALLBACKS.load(Ordering::Relaxed),
        bdd_simplified: STAT_BDD_SIMPLIFIED.load(Ordering::Relaxed),
    }
}

// ---------------------------------------------------------------------------
// 1. Adjacent & Bounded Read-After-Read `dx.op.barrier` Dedup
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    /// Saw `B_anchor(mode)` with `(mode & BARRIER_GROUP_AND_TGSM) == BARRIER_GROUP_AND_TGSM`.
    AfterAnchor {
        anchor_mode: u32,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid(mid_mode)` at body index `mid_pos`.
    AfterMid {
        mid_mode: u32,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid -> [>=1 LDS load] -> non-LDS sink store(s)`.
    /// Drops `B_mid` only if the block ends at `Term::Ret` and `mid_mode` has no UAV fences.
    TailBeforeRet { mid_pos: usize },
}

/// Intra-block `dx.op.barrier` state machine eliminating both immediately
/// adjacent covered barriers and bounded read-after-read barriers between
/// `addrspace(3)` LDS loads.
#[derive(Debug, Default)]
pub(crate) struct RarBarrierTracker {
    /// `(body_pos, mode)` of the last barrier if no memory/lane op ran since it.
    adj: Option<(usize, u32)>,
    rar: RarState,
}

impl RarBarrierTracker {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Resets both adjacent and RAR tracking on an atomic, LDS write, unknown
    /// memory write, wave/quad op, or side-effecting call.
    pub(crate) fn on_hazard(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
    }

    /// Records a plain load (`is_lds`: true if `addrspace(3)`, false if read-only SRV/CBV/private).
    pub(crate) fn on_load(&mut self, is_lds: bool) {
        self.adj = None;
        if is_lds {
            match &mut self.rar {
                RarState::AfterAnchor { saw_lds_load, .. }
                | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                RarState::TailBeforeRet { .. } | RarState::None => {}
            }
        }
    }

    /// Records a non-atomic, non-LDS sink store (stage output or UAV write).
    /// Breaks adjacent tracking and preserves RAR elimination only for a
    /// `Term::Ret`-terminated tail where `mid_mode` carries no UAV fence bits.
    pub(crate) fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & BARRIER_SYNC_GROUP) != 0 && (mid_mode & !BARRIER_GROUP_AND_TGSM) == 0 => {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    /// Processes `dx.op.barrier(mode)` at `body_pos`. Returns `Some((drop_pos, is_rar))`
    /// when a barrier can be dropped safely.
    pub(crate) fn on_barrier(&mut self, body_pos: usize, mode: u32) -> Option<(usize, bool)> {
        if let Some((prev_pos, prev_mode)) = self.adj {
            if (prev_mode & mode) == mode {
                // Keep `prev_pos`, drop `body_pos`.
                return Some((body_pos, false));
            }
            if (prev_mode & mode) == prev_mode {
                // Replace `prev_pos` with stronger `body_pos`.
                self.adj = Some((body_pos, mode));
                if (mode & BARRIER_GROUP_AND_TGSM) == BARRIER_GROUP_AND_TGSM {
                    self.rar = RarState::AfterAnchor {
                        anchor_mode: mode,
                        saw_lds_load: false,
                    };
                } else {
                    self.rar = RarState::None;
                }
                return Some((prev_pos, false));
            }
            self.adj = Some((body_pos, mode));
            self.rar = if (mode & BARRIER_GROUP_AND_TGSM) == BARRIER_GROUP_AND_TGSM {
                RarState::AfterAnchor {
                    anchor_mode: mode,
                    saw_lds_load: false,
                }
            } else {
                RarState::None
            };
            return None;
        }

        self.adj = Some((body_pos, mode));
        let mut dropped = None;
        self.rar = match self.rar {
            RarState::AfterAnchor {
                anchor_mode,
                saw_lds_load: true,
            } if (mode & BARRIER_GROUP_AND_TGSM) != 0 && (anchor_mode & mode) == mode => {
                RarState::AfterMid {
                    mid_mode: mode,
                    mid_pos: body_pos,
                    saw_lds_load: false,
                }
            }
            RarState::AfterMid {
                mid_pos,
                mid_mode,
                saw_lds_load: true,
                ..
            } if (mode & BARRIER_GROUP_AND_TGSM) == BARRIER_GROUP_AND_TGSM
                && (mid_mode & !BARRIER_GROUP_AND_TGSM) == 0 =>
            {
                dropped = Some((mid_pos, true));
                RarState::AfterAnchor {
                    anchor_mode: mode,
                    saw_lds_load: false,
                }
            }
            _ => {
                if (mode & BARRIER_GROUP_AND_TGSM) == BARRIER_GROUP_AND_TGSM {
                    RarState::AfterAnchor {
                        anchor_mode: mode,
                        saw_lds_load: false,
                    }
                } else {
                    RarState::None
                }
            }
        };
        dropped
    }

    /// On `Term::Ret`, returns `Some(mid_pos)` if a trailing RAR barrier with no
    /// UAV fence bits sits solely between LDS reads and block return.
    pub(crate) fn on_ret(&self) -> Option<usize> {
        match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & BARRIER_SYNC_GROUP) != 0 && (mid_mode & !BARRIER_GROUP_AND_TGSM) == 0 => {
                Some(mid_pos)
            }
            RarState::TailBeforeRet { mid_pos } => Some(mid_pos),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Static LDS Disjointness & Lane-Privacy Proofs (NO `LDS_WRITE_ONLY_OK`!)
// ---------------------------------------------------------------------------

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LdsAccessKind {
    Read,
    Write,
    Rmw,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LdsAddr {
    /// Base LDS global symbol ID (distinguishes disjoint arrays).
    pub base_id: u32,
    /// Constant byte offset from `base_id`.
    pub offset: u64,
    /// Proven base alignment trailing-zero count (e.g. `2` for 4-byte dword alignment).
    pub base_align_tz: u32,
    /// Optional linear thread-ID stride in bytes (`0` = shared uniform address).
    pub tid_stride: u64,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LdsAccess {
    pub kind: LdsAccessKind,
    pub width: u64,
    pub addr: Option<LdsAddr>,
    /// True when written data is provably group-uniform (always true for reads/RMWs).
    pub uniform_data: bool,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LdsSafety {
    ReadOnly,
    DisjointRanges,
    LanePrivate,
    Unsafe,
}

/// Conservative byte-range overlap check matching `88-victory-low-end`'s
/// alignment-aware enclosing-dword rule.
#[cfg(test)]
pub(crate) fn ranges_may_overlap(off_a: u64, w_a: u64, off_b: u64, w_b: u64, align4: bool) -> bool {
    let range_for = |off: u64, w: u64, peer_w: u64| -> (u64, u64) {
        if w >= 4 {
            if align4 {
                let lo = off & !3;
                let hi = ((off.saturating_add(w).saturating_sub(4)) & !3).saturating_add(4);
                (lo, hi)
            } else if peer_w < 4 {
                (off.saturating_sub(3), off.saturating_add(w))
            } else {
                (off, off.saturating_add(w))
            }
        } else {
            (off, off.saturating_add(w))
        }
    };
    let (a0, a1) = range_for(off_a, w_a, w_b);
    let (b0, b1) = range_for(off_b, w_b, w_a);
    a0 < b1 && b0 < a1
}

/// Proves whether a set of LDS accesses inside a single region/loop is safe
/// without inter-half barriers. **Refuses ALL unresolved writes and atomics**
/// (strictly no `LDS_WRITE_ONLY_OK` shortcut).
#[cfg(test)]
pub(crate) fn prove_lds_safety(accesses: &[LdsAccess], group_threads: u64, has_cycle: bool) -> LdsSafety {
    if accesses.is_empty() {
        return LdsSafety::ReadOnly;
    }
    let has_write_or_rmw = accesses.iter().any(|a| a.kind != LdsAccessKind::Read);
    if !has_write_or_rmw {
        return LdsSafety::ReadOnly;
    }
    if accesses.iter().any(|a| a.addr.is_none() || a.width == 0) {
        return LdsSafety::Unsafe;
    }

    // Refinement A: constant disjoint byte ranges on shared uniform base(s),
    // acyclic only, zero RMWs, and strictly group-uniform write data.
    if !has_cycle && accesses.iter().all(|a| {
        let Some(addr) = &a.addr else { return false };
        a.kind != LdsAccessKind::Rmw
            && (a.kind != LdsAccessKind::Write || a.uniform_data)
            && addr.tid_stride == 0
            && addr.offset.checked_add(a.width).is_some_and(|end| end <= MAX_LDS_OFFSET)
    }) {
        let mut overlaps = false;
        'outer: for (i, a) in accesses.iter().enumerate() {
            let ea = a.addr.as_ref().unwrap();
            for b in accesses.iter().skip(i + 1) {
                let eb = b.addr.as_ref().unwrap();
                if ea.base_id != eb.base_id {
                    continue;
                }
                if !matches!((a.kind, b.kind), (LdsAccessKind::Write, _) | (_, LdsAccessKind::Write)) {
                    continue;
                }
                let align4 = ea.base_align_tz >= 2 && eb.base_align_tz >= 2;
                if ranges_may_overlap(ea.offset, a.width, eb.offset, b.width, align4) {
                    overlaps = true;
                    break 'outer;
                }
            }
        }
        if !overlaps {
            return LdsSafety::DisjointRanges;
        }
    }

    // Refinement B: injective lane-private slots across the full thread group.
    if group_threads == 0 {
        return LdsSafety::Unsafe;
    }
    struct LaneFootprint {
        base_id: u32,
        offset: u64,
        tid_stride: u64,
        lo: u64,
        hi: u64,
        has_write: bool,
    }
    let mut footprints: Vec<LaneFootprint> = Vec::with_capacity(accesses.len());
    for a in accesses {
        let addr = a.addr.as_ref().unwrap();
        if addr.tid_stride == 0 {
            // Shared read alongside lane-private write must still prove non-overlap.
            if a.kind != LdsAccessKind::Read {
                return LdsSafety::Unsafe;
            }
            let Some(hi) = addr.offset.checked_add(a.width) else {
                return LdsSafety::Unsafe;
            };
            if hi > MAX_LDS_OFFSET {
                return LdsSafety::Unsafe;
            }
            footprints.push(LaneFootprint {
                base_id: addr.base_id,
                offset: addr.offset,
                tid_stride: 0,
                lo: addr.offset,
                hi,
                has_write: false,
            });
            continue;
        }
        if addr.tid_stride < a.width {
            return LdsSafety::Unsafe;
        }
        let Some(span) = (group_threads - 1).checked_mul(addr.tid_stride) else {
            return LdsSafety::Unsafe;
        };
        let Some(hi) = addr.offset.checked_add(span).and_then(|v| v.checked_add(a.width)) else {
            return LdsSafety::Unsafe;
        };
        if hi > MAX_LDS_OFFSET {
            return LdsSafety::Unsafe;
        }
        footprints.push(LaneFootprint {
            base_id: addr.base_id,
            offset: addr.offset,
            tid_stride: addr.tid_stride,
            lo: addr.offset,
            hi,
            has_write: true,
        });
    }
    for (i, a) in footprints.iter().enumerate() {
        for b in footprints.iter().skip(i + 1) {
            if a.base_id != b.base_id || !(a.has_write || b.has_write) {
                continue;
            }
            // Same injective `(base_id, offset, tid_stride)` cluster addresses the exact
            // same lane-private slot for every thread, so threads never alias each other.
            if a.tid_stride != 0 && a.tid_stride == b.tid_stride && a.offset == b.offset {
                continue;
            }
            if a.lo < b.hi && b.lo < a.hi {
                return LdsSafety::Unsafe;
            }
        }
    }
    LdsSafety::LanePrivate
}

/// Conservative `SPEC_LICM` gate: permits hoisting non-trapping pure ALU ops
/// out of conditional loop blocks only when estimated VGPR pressure has ample headroom.
pub(crate) fn allow_spec_licm(est_vgprs: usize, hoisted_so_far: usize) -> bool {
    const MAX_SPEC_LICM_VGPRS: usize = 56;
    const MAX_SPEC_LICM_PER_LOOP: usize = 16;
    est_vgprs < MAX_SPEC_LICM_VGPRS && hoisted_so_far < MAX_SPEC_LICM_PER_LOOP
}

// ---------------------------------------------------------------------------
// 3. Clean-Room Bounded Newest-at-Root BDD Mask Structurization (`W14D-11`)
// ---------------------------------------------------------------------------

/// Resource caps for [`BddTable`]. Exceeding any cap immediately returns
/// [`BddOutcome::Overflow`] — never a fabricated terminal `false`/`true`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BddLimits {
    pub max_nodes: usize,
    pub max_apply_steps: usize,
    pub max_cache_entries: usize,
}

impl Default for BddLimits {
    fn default() -> Self {
        Self {
            max_nodes: 4096,
            max_apply_steps: 16_384,
            max_cache_entries: 8192,
        }
    }
}

/// Fail-closed result of a bounded BDD operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BddOutcome<T> {
    Ok(T),
    Overflow,
}

/// Node handle inside [`BddTable`]. `FALSE = 0`, `TRUE = 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct BddId(pub u32);

impl BddId {
    pub(crate) const FALSE: Self = Self(0);
    pub(crate) const TRUE: Self = Self(1);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BddNode {
    var: u32,
    hi: BddId,
    lo: BddId,
}

/// Boolean combinators supported by [`structurize_exec_guards`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GuardOp {
    Atom(u32),
    Not(usize),
    And(usize, usize),
    Or(usize, usize),
    Xor(usize, usize),
}

/// Result of bounded newest-at-root guard structurization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BddStructResult {
    /// Guard expression simplifies identically to `const_val` (`true` or `false`).
    Constant(bool),
    /// Guard expression simplifies identically to `leaf_atom` (positive or negated).
    SingleAtom { atom: u32, negated: bool },
    /// Non-trivial canonical BDD built within limits (`node_count` unique nodes).
    Canonical { node_count: usize },
    /// Limit reached; caller MUST fail closed and keep the original guard IR.
    Overflow,
}

/// Clean-room reduced ordered binary decision diagram table (Bryant 1986).
pub(crate) struct BddTable {
    nodes: Vec<BddNode>,
    unique: HashMap<BddNode, BddId>,
    ite_cache: HashMap<(BddId, BddId, BddId), BddId>,
    limits: BddLimits,
    apply_steps: usize,
}

impl BddTable {
    pub(crate) fn new(limits: BddLimits) -> Self {
        let cap = limits.max_nodes.min(256);
        let mut nodes = Vec::with_capacity(cap.max(2));
        // Sentinel terminals use `var = u32::MAX` so any real variable sorts above them.
        nodes.push(BddNode {
            var: u32::MAX,
            hi: BddId::FALSE,
            lo: BddId::FALSE,
        });
        nodes.push(BddNode {
            var: u32::MAX,
            hi: BddId::TRUE,
            lo: BddId::TRUE,
        });
        Self {
            nodes,
            unique: HashMap::new(),
            ite_cache: HashMap::new(),
            limits,
            apply_steps: 0,
        }
    }

    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn var_of(&self, id: BddId) -> u32 {
        self.nodes[id.0 as usize].var
    }

    fn cofactor(&self, id: BddId, var: u32, branch_hi: bool) -> BddId {
        let n = self.nodes[id.0 as usize];
        if n.var == var {
            if branch_hi { n.hi } else { n.lo }
        } else {
            id
        }
    }

    fn mk_node(&mut self, var: u32, hi: BddId, lo: BddId) -> BddOutcome<BddId> {
        if hi == lo {
            return BddOutcome::Ok(hi);
        }
        let key = BddNode { var, hi, lo };
        if let Some(&id) = self.unique.get(&key) {
            return BddOutcome::Ok(id);
        }
        if self.nodes.len() >= self.limits.max_nodes {
            return BddOutcome::Overflow;
        }
        let id = BddId(self.nodes.len() as u32);
        self.nodes.push(key);
        self.unique.insert(key, id);
        BddOutcome::Ok(id)
    }

    /// Creates a positive literal node for variable rank `var` (lower rank sits closer to root).
    pub(crate) fn atom(&mut self, var: u32) -> BddOutcome<BddId> {
        self.mk_node(var, BddId::TRUE, BddId::FALSE)
    }

    /// Computes `if c then t else e` with strict step, cache, and node caps.
    pub(crate) fn ite(&mut self, c: BddId, t: BddId, e: BddId) -> BddOutcome<BddId> {
        if c == BddId::TRUE {
            return BddOutcome::Ok(t);
        }
        if c == BddId::FALSE {
            return BddOutcome::Ok(e);
        }
        if t == e {
            return BddOutcome::Ok(t);
        }
        if t == BddId::TRUE && e == BddId::FALSE {
            return BddOutcome::Ok(c);
        }
        if self.apply_steps >= self.limits.max_apply_steps {
            return BddOutcome::Overflow;
        }
        self.apply_steps += 1;

        let key = (c, t, e);
        if let Some(&cached) = self.ite_cache.get(&key) {
            return BddOutcome::Ok(cached);
        }

        let top_var = self.var_of(c).min(self.var_of(t)).min(self.var_of(e));
        let hi = match self.ite(
            self.cofactor(c, top_var, true),
            self.cofactor(t, top_var, true),
            self.cofactor(e, top_var, true),
        ) {
            BddOutcome::Ok(v) => v,
            BddOutcome::Overflow => return BddOutcome::Overflow,
        };
        let lo = match self.ite(
            self.cofactor(c, top_var, false),
            self.cofactor(t, top_var, false),
            self.cofactor(e, top_var, false),
        ) {
            BddOutcome::Ok(v) => v,
            BddOutcome::Overflow => return BddOutcome::Overflow,
        };
        let res = match self.mk_node(top_var, hi, lo) {
            BddOutcome::Ok(v) => v,
            BddOutcome::Overflow => return BddOutcome::Overflow,
        };
        if self.ite_cache.len() >= self.limits.max_cache_entries {
            return BddOutcome::Overflow;
        }
        self.ite_cache.insert(key, res);
        BddOutcome::Ok(res)
    }

    pub(crate) fn not(&mut self, a: BddId) -> BddOutcome<BddId> {
        self.ite(a, BddId::FALSE, BddId::TRUE)
    }

    pub(crate) fn and(&mut self, a: BddId, b: BddId) -> BddOutcome<BddId> {
        self.ite(a, b, BddId::FALSE)
    }

    pub(crate) fn or(&mut self, a: BddId, b: BddId) -> BddOutcome<BddId> {
        self.ite(a, BddId::TRUE, b)
    }

    pub(crate) fn xor(&mut self, a: BddId, b: BddId) -> BddOutcome<BddId> {
        let nb = match self.not(b) {
            BddOutcome::Ok(v) => v,
            BddOutcome::Overflow => return BddOutcome::Overflow,
        };
        self.ite(a, nb, b)
    }
}

/// Structurizes a boolean guard DAG using **newest-at-root** variable ordering:
/// atoms encountered later in `terms` receive smaller BDD variable ranks so
/// recently-pushed exec predicates dominate near the root.
pub(crate) fn structurize_exec_guards(terms: &[GuardOp], limits: BddLimits) -> BddStructResult {
    let Some(root_idx) = terms.len().checked_sub(1) else {
        return BddStructResult::Constant(true);
    };
    // Assign newest-at-root ranks: last distinct atom seen gets rank 0.
    let mut atom_order: Vec<u32> = Vec::new();
    for term in terms.iter().rev() {
        if let GuardOp::Atom(a) = *term
            && !atom_order.contains(&a)
        {
            atom_order.push(a);
        }
    }
    let mut rank_of: HashMap<u32, u32> = HashMap::with_capacity(atom_order.len());
    for (rank, &atom) in atom_order.iter().enumerate() {
        rank_of.insert(atom, rank as u32);
    }

    let mut bdd = BddTable::new(limits);
    let mut vals: Vec<BddId> = Vec::with_capacity(terms.len());
    for term in terms {
        let out = match *term {
            GuardOp::Atom(a) => bdd.atom(rank_of[&a]),
            GuardOp::Not(x) if x < vals.len() => bdd.not(vals[x]),
            GuardOp::And(a, b) if a < vals.len() && b < vals.len() => bdd.and(vals[a], vals[b]),
            GuardOp::Or(a, b) if a < vals.len() && b < vals.len() => bdd.or(vals[a], vals[b]),
            GuardOp::Xor(a, b) if a < vals.len() && b < vals.len() => bdd.xor(vals[a], vals[b]),
            _ => return BddStructResult::Overflow,
        };
        match out {
            BddOutcome::Ok(id) => vals.push(id),
            BddOutcome::Overflow => {
                STAT_BDD_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                return BddStructResult::Overflow;
            }
        }
    }

    STAT_BDD_NODES.fetch_add(bdd.node_count() as u64, Ordering::Relaxed);
    let root = vals[root_idx];
    if root == BddId::FALSE {
        return BddStructResult::Constant(false);
    }
    if root == BddId::TRUE {
        return BddStructResult::Constant(true);
    }
    let node = bdd.nodes[root.0 as usize];
    if node.hi == BddId::TRUE && node.lo == BddId::FALSE {
        return BddStructResult::SingleAtom {
            atom: atom_order[node.var as usize],
            negated: false,
        };
    }
    if node.hi == BddId::FALSE && node.lo == BddId::TRUE {
        return BddStructResult::SingleAtom {
            atom: atom_order[node.var as usize],
            negated: true,
        };
    }
    BddStructResult::Canonical {
        node_count: bdd.node_count(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_ranges_and_lane_private_refuse_hazards_without_write_only_shortcut() {
        let disjoint = [
            LdsAccess {
                kind: LdsAccessKind::Write,
                width: 4,
                addr: Some(LdsAddr { base_id: 0, offset: 0, base_align_tz: 2, tid_stride: 0 }),
                uniform_data: true,
            },
            LdsAccess {
                kind: LdsAccessKind::Read,
                width: 4,
                addr: Some(LdsAddr { base_id: 0, offset: 4, base_align_tz: 2, tid_stride: 0 }),
                uniform_data: true,
            },
        ];
        assert_eq!(prove_lds_safety(&disjoint, 64, false), LdsSafety::DisjointRanges);
        assert_eq!(prove_lds_safety(&disjoint, 64, true), LdsSafety::Unsafe);

        let non_uniform_write = [LdsAccess {
            kind: LdsAccessKind::Write,
            width: 4,
            addr: Some(LdsAddr { base_id: 0, offset: 0, base_align_tz: 2, tid_stride: 0 }),
            uniform_data: false,
        }];
        assert_eq!(prove_lds_safety(&non_uniform_write, 64, false), LdsSafety::Unsafe);

        let lane_priv = [
            LdsAccess {
                kind: LdsAccessKind::Write,
                width: 4,
                addr: Some(LdsAddr { base_id: 0, offset: 0, base_align_tz: 2, tid_stride: 4 }),
                uniform_data: false,
            },
            LdsAccess {
                kind: LdsAccessKind::Rmw,
                width: 4,
                addr: Some(LdsAddr { base_id: 0, offset: 0, base_align_tz: 2, tid_stride: 4 }),
                uniform_data: true,
            },
        ];
        assert_eq!(prove_lds_safety(&lane_priv, 64, true), LdsSafety::LanePrivate);

        let unresolved = [LdsAccess {
            kind: LdsAccessKind::Write,
            width: 4,
            addr: None,
            uniform_data: false,
        }];
        assert_eq!(prove_lds_safety(&unresolved, 64, false), LdsSafety::Unsafe);
    }

    #[test]
    fn rar_barrier_tracker_drops_redundant_and_respects_hazards() {
        let mut t = RarBarrierTracker::new();
        assert_eq!(t.on_barrier(0, BARRIER_GROUP_AND_TGSM), None);
        t.on_load(true);
        assert_eq!(t.on_barrier(2, BARRIER_GROUP_AND_TGSM), None);
        t.on_load(true);
        assert_eq!(t.on_barrier(4, BARRIER_GROUP_AND_TGSM), Some((2, true)));

        let mut t2 = RarBarrierTracker::new();
        assert_eq!(t2.on_barrier(0, BARRIER_GROUP_AND_TGSM), None);
        t2.on_load(true);
        assert_eq!(t2.on_barrier(2, BARRIER_GROUP_AND_TGSM), None);
        t2.on_hazard(); // LDS store / atomic / wave op breaks RAR.
        t2.on_load(true);
        assert_eq!(t2.on_barrier(4, BARRIER_GROUP_AND_TGSM), None);

        let mut t3 = RarBarrierTracker::new();
        assert_eq!(t3.on_barrier(0, BARRIER_GROUP_AND_TGSM), None);
        t3.on_load(true);
        assert_eq!(t3.on_barrier(2, BARRIER_SYNC_GROUP | 2), None); // includes UAV global fence
        t3.on_load(true);
        t3.on_non_lds_sink_store();
        assert_eq!(t3.on_ret(), None);
    }

    #[test]
    fn bdd_newest_at_root_simplifies_and_overflows_cleanly() {
        // `x & (x | y)` == `x`
        let terms = [
            GuardOp::Atom(10),
            GuardOp::Atom(20),
            GuardOp::Or(0, 1),
            GuardOp::And(0, 2),
        ];
        assert_eq!(
            structurize_exec_guards(&terms, BddLimits::default()),
            BddStructResult::SingleAtom {
                atom: 10,
                negated: false,
            }
        );

        // 200-term chain under tight cap must return Overflow (never fake terminal).
        let mut chain = Vec::with_capacity(399);
        chain.push(GuardOp::Atom(0));
        for k in 1..200u32 {
            let a = chain.len();
            chain.push(GuardOp::Atom(k));
            let prev = a - 1;
            chain.push(GuardOp::Xor(prev, a));
        }
        let tight = BddLimits {
            max_nodes: 32,
            max_apply_steps: 64,
            max_cache_entries: 64,
        };
        assert_eq!(structurize_exec_guards(&chain, tight), BddStructResult::Overflow);
    }
}
