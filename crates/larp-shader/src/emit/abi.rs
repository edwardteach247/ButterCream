//! The unified resource-binding planner (`LARP_UNIFIED_ABI_PLANNER`, adapted from `01-vodka`
//! `crates/larp-shader/src/emit/abi.rs`, GPL-3.0-or-later): which of a stage's static table
//! bindings leave the descriptor heaps for native root-signature bindings, chosen together under
//! one DWORD budget.
//!
//! Co-design with ButterCream's 64-DWORD `GlobalGfx` root signature
//! (`larp-gpu/src/pipeline/host.rs:3666`):
//! - Today (console user-data layout): `10` fixed non-UD DWORDs (`t255`, `t254`, `t252`, `t247`,
//!   `t2`, `t3`) + `24` (`VS_MAX_UD`) + `24` (`PS_MAX_UD`) = `58` fixed DWORDs, leaving
//!   [`GLOBAL_GFX_FREE_DWORDS`] = `6` DWORDs (`3 × 2` `GLOBAL_GFX_PS_DIRECT_SRVS`).
//! - With `LARP_USER_DATA_DENSE=1` (`lower::user_words_cap`: `Vs=16`, `Ms=20`, `Ps=20`, `Cs=24`),
//!   shrinking `VS_MAX_UD`/`PS_MAX_UD` in `pipeline/host.rs` to `20 + 20` drops fixed overhead to
//!   `50` DWORDs, giving `abi::plan` [`GLOBAL_GFX_FREE_WITH_DENSE_DWORDS`] = `14` DWORDs!
//!
//! This module is pure (candidates in, [`Plan`] out, nothing of the program read) and feeds
//! [`super::tables`] (unified `TableRegisters` + `target_ir::MidIrOp` seam) and [`stage0_stats`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ir::Block;
use crate::native::HwStage;

/// Stage 0 activation counters for [`plan_for_stage`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AbiStage0Stats {
    pub plans_built: u64,
    pub promoted_cbvs: u64,
    pub promoted_srvs: u64,
    pub bundled_views: u64,
}

static ABI_PLANS_BUILT: AtomicU64 = AtomicU64::new(0);
static ABI_PROMOTED_CBVS: AtomicU64 = AtomicU64::new(0);
static ABI_PROMOTED_SRVS: AtomicU64 = AtomicU64::new(0);
static ABI_BUNDLED_VIEWS: AtomicU64 = AtomicU64::new(0);

/// Snapshot of Stage 0 counters recorded by [`plan_for_stage`].
pub fn stage0_stats() -> AbiStage0Stats {
    AbiStage0Stats {
        plans_built: ABI_PLANS_BUILT.load(Ordering::Relaxed),
        promoted_cbvs: ABI_PROMOTED_CBVS.load(Ordering::Relaxed),
        promoted_srvs: ABI_PROMOTED_SRVS.load(Ordering::Relaxed),
        bundled_views: ABI_BUNDLED_VIEWS.load(Ordering::Relaxed),
    }
}

/// Plans promoted bindings for `stage` under the active root-signature DWORD budget
/// and records Stage 0 telemetry counters ([`stage0_stats`]).
pub(crate) fn plan_for_stage(
    stage: HwStage,
    candidates: &[Candidate],
    dense: bool,
    bundle: Bundle,
    raw_views: usize,
    raw_tables: bool,
    uavs: usize,
) -> Plan {
    let p = plan(
        candidates,
        Limits {
            budget: stage_free_dwords(stage, dense),
            bundle,
            raw_views,
            raw_tables,
            allow_bundle_raw: matches!(stage, HwStage::Ps | HwStage::Cs),
            uavs,
        },
    );
    ABI_PLANS_BUILT.fetch_add(1, Ordering::Relaxed);
    ABI_PROMOTED_CBVS.fetch_add(p.cbvs.len() as u64, Ordering::Relaxed);
    ABI_PROMOTED_SRVS.fetch_add((p.root_srvs.len() + p.raw_tables.len()) as u64, Ordering::Relaxed);
    ABI_BUNDLED_VIEWS.fetch_add(p.bundled.len() as u64, Ordering::Relaxed);
    p
}

/// Exact D3D12 root-signature DWORD limit.
pub(crate) const GLOBAL_GFX_TOTAL_DWORDS: u32 = 64;
/// Non-user-data fixed DWORDs in ButterCream's `GlobalGfx`:
/// `SLOT_STRIDES` (2) + `SLOT_MEMORY` (2) + `SLOT_TABLES` (1) + `SLOT_TABLES_PS` (1)
/// + `t2` (2) + `t3` (2) = 10 DWORDs.
pub(crate) const GLOBAL_GFX_FIXED_DESCRIPTORS: u32 = 10;
/// Current fixed `GlobalGfx` footprint (`10 + VS_MAX_UD(24) + PS_MAX_UD(24) = 58`).
pub(crate) const GLOBAL_GFX_FIXED_BASE_DWORDS: u32 = GLOBAL_GFX_FIXED_DESCRIPTORS + 24 + 24;
/// Free `GlobalGfx` DWORDs available today (`64 - 58 = 6`, currently `3 × 2` PS direct SRV/CBVs).
pub(crate) const GLOBAL_GFX_FREE_DWORDS: u32 =
    GLOBAL_GFX_TOTAL_DWORDS - GLOBAL_GFX_FIXED_BASE_DWORDS;
/// Free `GlobalGfx` DWORDs once `pipeline/host.rs` shrinks `VS_MAX_UD`/`PS_MAX_UD` to match
/// `lower::user_words_cap` (`Ms=20`, `Ps=20`, `Vs=16`) under `LARP_USER_DATA_DENSE=1` (`64 - 50 = 14`).
pub(crate) const GLOBAL_GFX_FREE_WITH_DENSE_DWORDS: u32 =
    GLOBAL_GFX_TOTAL_DWORDS - (GLOBAL_GFX_FIXED_DESCRIPTORS + 20 + 20);
/// Fixed non-promoted DWORDs in `GlobalCompute` (`51`: `t253`, `t255`, `t254`, `u253`, `t252`,
/// `t2`, `t3`, 3 RTAS, 4 UAVs, `CS_MAX_UD=24`), leaving `12` promoted DWORDs (`63 <= 64`).
pub(crate) const GLOBAL_COMPUTE_FIXED_DWORDS: u32 = 51;
/// Free promoted-binding DWORDs in `GlobalCompute` (`6 × 2 = 12`).
pub(crate) const GLOBAL_COMPUTE_FREE_DWORDS: u32 = 12;

/// Free promoted-binding DWORD budget for `stage` under ButterCream's root signatures.
/// - Graphics (base): [`GLOBAL_GFX_FREE_DWORDS`] = `6` (`3 × 2` direct slots).
/// - Graphics (`dense`): [`GLOBAL_GFX_FREE_WITH_DENSE_DWORDS`] = `14` (`7 × 2` direct slots).
/// - Compute: [`GLOBAL_COMPUTE_FREE_DWORDS`] = `12` (`6 × 2` `GlobalCompute` direct slots).
pub(crate) const fn stage_free_dwords(stage: HwStage, dense: bool) -> u32 {
    if matches!(stage, HwStage::Cs) {
        GLOBAL_COMPUTE_FREE_DWORDS
    } else if dense {
        GLOBAL_GFX_FREE_WITH_DENSE_DWORDS
    } else {
        GLOBAL_GFX_FREE_DWORDS
    }
}

/// Total root-signature DWORDs consumed by a graphics stage (`GlobalGfx`) or compute stage
/// (`GlobalCompute`) when combining user-data layout (`dense`) with `plan_dwords`.
pub(crate) const fn total_root_sig_dwords(stage: HwStage, dense: bool, plan_dwords: u32) -> u32 {
    if matches!(stage, HwStage::Cs) {
        GLOBAL_COMPUTE_FIXED_DWORDS + plan_dwords
    } else if dense {
        (GLOBAL_GFX_FIXED_DESCRIPTORS + 20 + 20) + plan_dwords
    } else {
        GLOBAL_GFX_FIXED_BASE_DWORDS + plan_dwords
    }
}

/// True when `plan_dwords` fits both the stage's free promoted budget and D3D12's 64-DWORD cap
/// under the selected `dense` (`LARP_USER_DATA_DENSE`) user-data layout.
pub(crate) const fn stage_within_root_sig_budget(
    stage: HwStage,
    dense: bool,
    plan_dwords: u32,
) -> bool {
    plan_dwords <= stage_free_dwords(stage, dense)
        && total_root_sig_dwords(stage, dense, plan_dwords) <= GLOBAL_GFX_TOTAL_DWORDS
}

/// What one use inside a loop counts for, per loop level: a binding read in
/// an inner loop is read that much more often than one read once.
pub(crate) const LOOP_BOOST: u64 = 8;
/// The deepest nesting that still raises a use's weight.
pub(crate) const LOOP_LEVELS: u32 = 3;

/// The raw views (constant-offset root SRVs and raw table SRVs) one stage
/// can have: each takes two bits of `USER_PROMOTED_SRV_SHIFTS`.
pub(crate) const RAW_VIEWS: usize = 16;
/// The most root CBVs, table SRVs outside the bundle, views of the bundle
/// and table UAVs a plan takes, whatever the budget (registers and the
/// D3D12 limit of eight UAV registers without the 64-UAV feature).
pub(crate) const MOST_CBVS: usize = 14;
pub(crate) const MOST_TABLES: usize = 24;
pub(crate) const MOST_BUNDLED: usize = 48;
pub(crate) const MOST_UAVS: usize = 8;

/// A table place: (root parameter, entry of the table).
pub(crate) type Place = (u8, u32);

/// What a candidate would become.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A root CBV: two DWORDs.
    Cbv,
    /// A raw buffer read only at fixed offsets below `max_bytes`: a root
    /// SRV (two DWORDs), or a raw table SRV (one) where two do not fit.
    ConstRaw { max_bytes: u32 },
    /// A raw buffer read at computed offsets: a table SRV of its own.
    Raw,
    /// A texture or typed buffer of `shape` read as `props1`: a table SRV
    /// of its own, or one of the bundle.
    View { shape: u8, props1: u32 },
    /// A texture written (or read) through unordered access: a table UAV.
    Uav { shape: u8, props1: u32 },
    /// A sampler table's samplers `first..first + count`: one table.
    Samplers { count: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub place: Place,
    pub kind: Kind,
    /// Its uses, each boosted by its loop depth ([`use_weight`]).
    pub weight: u64,
}

/// How views share a table (`LARP_BUNDLE_TABLE_SRVS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bundle {
    /// Never: a table each.
    Off,
    /// The views that do not fit with a table each share one (the default):
    /// what fitted before keeps its own table and its zero-copy bind.
    Overflow,
    /// Every view, when there are two or more.
    All,
}

/// What the planner may spend and take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limits {
    /// The DWORDs left for promoted bindings: the stage's cap less what its
    /// root signature holds anyway.
    pub budget: u32,
    pub bundle: Bundle,
    /// Raw views still free ([`RAW_VIEWS`] at most).
    pub raw_views: usize,
    /// A constant-offset raw view that finds no two DWORDs may take a table.
    pub raw_tables: bool,
    /// Whether `reclaim` / overflow may fold `raw_tables` into the 1-DWORD SRV
    /// bundle (`bundle_raw`). Enabled on `Ps`/`Cs` (low draw counts, big CBV/SRV
    /// wins); disabled on `Ms`/`Vs` where per-draw fed raw buffers thrash the
    /// bundle cache and promote small GPU-owned shadow buffers to root SRVs.
    pub allow_bundle_raw: bool,
    pub uavs: usize,
}

/// What a plan takes, each list in the order its registers are given.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Plan {
    pub cbvs: Vec<Place>,
    /// (place, max_bytes)
    pub root_srvs: Vec<(Place, u32)>,
    /// Raw table SRVs.
    pub raw_tables: Vec<Place>,
    /// Views with a table each: (place, shape, props1).
    pub views: Vec<(Place, u8, u32)>,
    /// Views of the bundle (two or more, or none; when `bundle_raw` is set,
    /// `raw_tables` and `bundled` share one 1-DWORD descriptor table starting at `t0`).
    pub bundled: Vec<(Place, u8, u32)>,
    /// True when `raw_tables` were reclaimed into the single 1-DWORD SRV bundle
    /// alongside any bundled views (so `t0..` is one contiguous descriptor table).
    pub bundle_raw: bool,
    pub uavs: Vec<(Place, u8, u32)>,
    /// (place, count)
    pub samplers: Vec<(Place, u8)>,
}

impl Plan {
    /// The root-signature DWORDs the plan takes.
    pub(crate) fn dwords(&self) -> u32 {
        let srv_tables = if self.bundle_raw {
            usize::from(self.raw_tables.len() + self.views.len() + self.bundled.len() > 0)
        } else {
            self.raw_tables.len() + self.views.len() + usize::from(!self.bundled.is_empty())
        };
        (2 * (self.cbvs.len() + self.root_srvs.len())
            + srv_tables
            + usize::from(!self.uavs.is_empty())
            + self.samplers.len()) as u32
    }
}

/// Relative cost per dynamic use. Samplers remain in their own
/// last-priority class regardless of this multiplier.
pub(crate) fn stage_weight(stage: crate::native::HwStage, kind: Kind) -> u64 {
    use crate::native::HwStage::*;
    match (stage, kind) {
        (Ps, Kind::View { shape: 1..=7, .. }) => 6,
        (Ms, Kind::ConstRaw { .. } | Kind::Raw) => 6,
        (Cs, Kind::Raw | Kind::Uav { .. }) => 5,
        (_, Kind::Samplers { .. }) => 2,
        _ => 4,
    }
}

/// The weight of one use at loop depth `depth`.
pub(crate) fn use_weight(depth: u32) -> u64 {
    LOOP_BOOST.pow(depth.min(LOOP_LEVELS))
}

/// Picks from `candidates` under `limits`. Deterministic: ties go to the
/// lower place. Each place appears at most once in `candidates`.
pub(crate) fn plan<'a>(candidates: &'a [Candidate], limits: Limits) -> Plan {
    let mut out = Plan::default();
    let cost = |k: &Kind| match k {
        Kind::Cbv | Kind::ConstRaw { .. } => 2u32,
        _ => 1,
    };
    let mut ranked: Vec<&Candidate> = candidates.iter().filter(|c| c.weight > 0).collect();
    // By weight per DWORD, highest first: w1 / c1 > w2 / c2.
    // Sampler tables are considered strictly after all CBV/SRV/UAV candidates
    // so they only consume genuinely spare root-signature DWORDs and never
    // demote a Root SRV or force descriptor-bundle copying.
    ranked.sort_by(|a, b| {
        let sa = matches!(a.kind, Kind::Samplers { .. });
        let sb = matches!(b.kind, Kind::Samplers { .. });
        let (ca, cb) = (u64::from(cost(&a.kind)), u64::from(cost(&b.kind)));
        sa.cmp(&sb)
            .then_with(|| (b.weight.saturating_mul(ca)).cmp(&a.weight.saturating_mul(cb)))
            .then_with(|| a.place.cmp(&b.place))
    });
    let mut left = limits.budget;
    let mut raw_left = limits.raw_views.min(RAW_VIEWS);
    let views_all: Vec<&Candidate> = ranked
        .iter()
        .copied()
        .filter(|c| matches!(c.kind, Kind::View { .. }))
        .collect();
    // Every view in one table: its DWORD is set aside first.
    let bundle_all = limits.bundle == Bundle::All && views_all.len() >= 2 && left >= 1;
    if bundle_all {
        left -= 1;
        for c in views_all.iter().take(MOST_BUNDLED) {
            if let Kind::View { shape, props1 } = c.kind {
                out.bundled.push((c.place, shape, props1));
            }
        }
    }
    let mut picked_views: Vec<&'a Candidate> = Vec::new();
    let mut spare: Vec<&'a Candidate> = Vec::new();
    let mut bundle_reserved = false;
    let mut bundle_raw = false;
    let mut uav_table_reserved = false;
    // In `Bundle::Overflow`, non-view bindings (root CBVs, root SRVs, UAV table,
    // sampler tables) cannot share the SRV bundle, whereas texture views — and
    // if still short, raw table SRVs — can share one 1-DWORD SRV descriptor
    // table (`t0..`, space2) at zero extra shader cost. Reclaim lowest-weight
    // individual view tables first, then fold raw tables into the same bundle.
    let reclaim = |need: u32,
                   allow_raw_fold: bool,
                   left: &mut u32,
                   raw_tables_len: usize,
                   picked_views: &mut Vec<&'a Candidate>,
                   spare: &mut Vec<&'a Candidate>,
                   bundle_reserved: &mut bool,
                   bundle_raw: &mut bool|
     -> bool {
        if *left >= need {
            return true;
        }
        if limits.bundle != Bundle::Overflow {
            return false;
        }
        let shortfall = (need - *left) as usize;
        // 1) Try reclaiming individual view tables alone first.
        let move_v = if *bundle_reserved {
            shortfall
        } else {
            shortfall + 1
        };
        if !*bundle_raw
            && picked_views.len() >= move_v
            && spare.len() + move_v <= MOST_BUNDLED
        {
            for _ in 0..move_v {
                if let Some(v) = picked_views.pop() {
                    spare.push(v);
                }
            }
            *bundle_reserved = true;
            *left += shortfall as u32;
            return true;
        }
        // 2) Still short: fold ALL individual raw tables + views into one 1-DWORD SRV bundle
        //    (only on stages that allow `bundle_raw` and for high-value non-`Raw` bindings).
        if limits.allow_bundle_raw && allow_raw_fold && !*bundle_raw && raw_tables_len > 0 {
            let total_in_bundle = raw_tables_len + picked_views.len() + spare.len();
            if total_in_bundle >= 2 && total_in_bundle <= MOST_BUNDLED {
                let freed = raw_tables_len + picked_views.len() - usize::from(!*bundle_reserved);
                if *left + freed as u32 >= need {
                    while let Some(v) = picked_views.pop() {
                        spare.push(v);
                    }
                    *bundle_reserved = true;
                    *bundle_raw = true;
                    *left += freed as u32;
                    return true;
                }
            }
        }
        false
    };
    for c in ranked {
        match c.kind {
            Kind::Cbv => {
                if out.cbvs.len() < MOST_CBVS
                    && reclaim(
                        2,
                        true,
                        &mut left,
                        out.raw_tables.len(),
                        &mut picked_views,
                        &mut spare,
                        &mut bundle_reserved,
                        &mut bundle_raw,
                    )
                {
                    left -= 2;
                    out.cbvs.push(c.place);
                }
            }
            Kind::ConstRaw { max_bytes } => {
                if raw_left == 0 {
                    continue;
                }
                if reclaim(
                    2,
                    true,
                    &mut left,
                    out.raw_tables.len(),
                    &mut picked_views,
                    &mut spare,
                    &mut bundle_reserved,
                    &mut bundle_raw,
                ) {
                    left -= 2;
                    raw_left -= 1;
                    out.root_srvs.push((c.place, max_bytes));
                } else if limits.raw_tables {
                    if bundle_raw && out.raw_tables.len() + spare.len() < MOST_BUNDLED {
                        raw_left -= 1;
                        out.raw_tables.push(c.place);
                    } else if !bundle_raw
                        && out.raw_tables.len() + picked_views.len() < MOST_TABLES
                        && reclaim(
                            1,
                            false,
                            &mut left,
                            out.raw_tables.len(),
                            &mut picked_views,
                            &mut spare,
                            &mut bundle_reserved,
                            &mut bundle_raw,
                        )
                    {
                        if !bundle_raw {
                            left -= 1;
                        }
                        raw_left -= 1;
                        out.raw_tables.push(c.place);
                    }
                }
            }
            Kind::Raw => {
                if raw_left > 0 {
                    if bundle_raw {
                        if out.raw_tables.len() + spare.len() < MOST_BUNDLED {
                            raw_left -= 1;
                            out.raw_tables.push(c.place);
                        }
                    } else if out.raw_tables.len() + picked_views.len() < MOST_TABLES
                        && reclaim(
                            1,
                            false,
                            &mut left,
                            out.raw_tables.len(),
                            &mut picked_views,
                            &mut spare,
                            &mut bundle_reserved,
                            &mut bundle_raw,
                        )
                    {
                        if !bundle_raw {
                            left -= 1;
                        }
                        raw_left -= 1;
                        out.raw_tables.push(c.place);
                    }
                }
            }
            Kind::View { .. } => {
                if bundle_all {
                    continue;
                }
                if bundle_raw {
                    if out.raw_tables.len() + spare.len() < MOST_BUNDLED {
                        spare.push(c);
                    }
                } else if !bundle_reserved
                    && left >= 1
                    && out.raw_tables.len() + picked_views.len() < MOST_TABLES
                {
                    left -= 1;
                    picked_views.push(c);
                } else if bundle_reserved && spare.len() < MOST_BUNDLED {
                    spare.push(c);
                } else if left >= 1 && out.raw_tables.len() + picked_views.len() < MOST_TABLES {
                    left -= 1;
                    picked_views.push(c);
                } else {
                    spare.push(c);
                }
            }
            Kind::Uav { shape, props1 } => {
                let needs_raw = shape == 11;
                if out.uavs.len() < limits.uavs.min(MOST_UAVS) && (!needs_raw || raw_left > 0) {
                    if uav_table_reserved {
                        if needs_raw {
                            raw_left -= 1;
                        }
                        out.uavs.push((c.place, shape, props1));
                    } else if reclaim(
                        1,
                        true,
                        &mut left,
                        out.raw_tables.len(),
                        &mut picked_views,
                        &mut spare,
                        &mut bundle_reserved,
                        &mut bundle_raw,
                    ) {
                        left -= 1;
                        uav_table_reserved = true;
                        if needs_raw {
                            raw_left -= 1;
                        }
                        out.uavs.push((c.place, shape, props1));
                    }
                }
            }
            Kind::Samplers { count } => {
                // Only promote sampler tables from spare budget without reclaiming
                // view/raw tables or stealing the DWORD needed by an overflow bundle.
                let reserve = u32::from(!bundle_reserved && !bundle_raw && spare.len() >= 2);
                if count > 0 && left >= 1 + reserve {
                    left -= 1;
                    out.samplers.push((c.place, count));
                }
            }
        }
    }
    // Order raw buffer UAVs (shape == 11) first in `out.uavs` so their shift indices
    // are deterministic (`15 - raw_tables.len() - u_reg`).
    out.uavs.sort_by_key(|&(_, shape, _)| u8::from(shape != 11));
    if bundle_raw {
        out.bundle_raw = true;
        spare.sort_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.place.cmp(&b.place)));
        for c in spare
            .into_iter()
            .take(MOST_BUNDLED.saturating_sub(out.raw_tables.len()))
        {
            if let Kind::View { shape, props1 } = c.kind {
                out.bundled.push((c.place, shape, props1));
            }
        }
        return out;
    }
    for c in picked_views {
        if let Kind::View { shape, props1 } = c.kind {
            out.views.push((c.place, shape, props1));
        }
    }
    // The views left over share one table: with a DWORD already reserved by
    // reclamation, with a DWORD still free, with the DWORD of the last view
    // that got its own, or by folding `raw_tables` + `views` + `spare` into one
    // 1-DWORD bundle when no views were picked individually.
    if limits.bundle == Bundle::Overflow && !spare.is_empty() {
        spare.sort_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.place.cmp(&b.place)));
        let mut members: Vec<(Place, u8, u32)> = Vec::new();
        if bundle_reserved {
            // 1 DWORD already reserved; `spare` holds at least 2 reclaimed views.
        } else if left >= 1 {
            if spare.len() >= 2 {
                left -= 1;
            } else {
                // One view left and a DWORD free: a table of its own.
                if let Kind::View { shape, props1 } = spare[0].kind
                    && out.raw_tables.len() + out.views.len() < MOST_TABLES
                {
                    left -= 1;
                    out.views.push((spare[0].place, shape, props1));
                }
                spare.clear();
            }
        } else if let Some(last) = out.views.pop() {
            members.push(last);
        } else if limits.allow_bundle_raw
            && !out.raw_tables.is_empty()
            && out.raw_tables.len() + spare.len() <= MOST_BUNDLED
        {
            // Zero free DWORDs and zero individual views, but raw tables exist:
            // fold raw tables + spare views into ONE 1-DWORD SRV bundle!
            out.bundle_raw = true;
            for c in spare
                .into_iter()
                .take(MOST_BUNDLED.saturating_sub(out.raw_tables.len()))
            {
                if let Kind::View { shape, props1 } = c.kind {
                    out.bundled.push((c.place, shape, props1));
                }
            }
            return out;
        } else {
            spare.clear();
        }
        for c in spare
            .into_iter()
            .take(MOST_BUNDLED.saturating_sub(members.len()))
        {
            if let Kind::View { shape, props1 } = c.kind {
                members.push((c.place, shape, props1));
            }
        }
        if members.len() >= 2 {
            out.bundled = members;
        } else if let Some(one) = members.pop() {
            // (The view that gave its DWORD takes it back.)
            out.views.push(one);
        }
    }
    let _ = left;
    out
}

/// Each block's loop depth: the natural loops (a back edge to a block that
/// dominates its source) the block lies in. Unreachable blocks: 0.
pub(crate) fn loop_depths(blocks: &[Block]) -> Vec<u32> {
    let n = blocks.len();
    let mut depth = vec![0u32; n];
    if n == 0 {
        return depth;
    }
    let order = crate::ir::reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = crate::ir::idoms(blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| {
        loop {
            if a == b {
                return true;
            }
            let d = idom[b];
            if d == usize::MAX || d == b {
                return false;
            }
            b = d;
        }
    };
    // One body per header: loops that share a header are one loop.
    let mut bodies: std::collections::BTreeMap<usize, Vec<bool>> = std::collections::BTreeMap::new();
    for &b in &order {
        for s in blocks[b].exit.successors() {
            if index[s] == usize::MAX || !dominates(s, b) {
                continue;
            }
            let body = bodies.entry(s).or_insert_with(|| vec![false; n]);
            body[s] = true;
            let mut stack = vec![b];
            while let Some(x) = stack.pop() {
                if body[x] || index[x] == usize::MAX {
                    continue;
                }
                body[x] = true;
                stack.extend(blocks[x].preds.iter().copied());
            }
        }
    }
    for body in bodies.values() {
        for (b, inside) in body.iter().enumerate() {
            if *inside {
                depth[b] += 1;
            }
        }
    }
    depth
}

/// `LARP_UNIFIED_ABI_PLANNER` (default OFF for isolated A/B; set `1`/`on`/`true`/`yes`
/// to rank `direct_constants` with loop-depth and stage weights under the 64-DWORD co-budget).
pub(crate) fn unified() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::lower::parse_switch_on("LARP_UNIFIED_ABI_PLANNER"))
}

/// `LARP_PROMOTE_SAMPLERS` (default on when wired).
pub(crate) fn promote_samplers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::lower::parse_switch_default_on("LARP_PROMOTE_SAMPLERS"))
}

/// `LARP_PROMOTE_TABLE_UAVS` (default on when wired).
pub(crate) fn promote_table_uavs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::lower::parse_switch_default_on("LARP_PROMOTE_TABLE_UAVS"))
}

/// `LARP_BUNDLE_TABLE_SRVS`: unset, `1` or `overflow`: [`Bundle::Overflow`];
/// `all`: [`Bundle::All`]; `0`/`off`/`false`/`no`: [`Bundle::Off`].
pub(crate) fn bundle_mode() -> Bundle {
    static MODE: OnceLock<Bundle> = OnceLock::new();
    *MODE.get_or_init(|| bundle_of(std::env::var("LARP_BUNDLE_TABLE_SRVS").ok().as_deref()))
}

pub(crate) fn bundle_of(value: Option<&str>) -> Bundle {
    match value.map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("all") => Bundle::All,
        Some(s) if !super::lower::parse_switch_default_on_val(Some(s)) => Bundle::Off,
        _ => Bundle::Overflow,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Exit;
    use crate::native::HwStage;

    fn cand(place: Place, kind: Kind, weight: u64) -> Candidate {
        Candidate { place, kind, weight }
    }

    fn view(n: u32, weight: u64) -> Candidate {
        cand((0, n), Kind::View { shape: 2, props1: 0x409 }, weight)
    }

    fn limits(budget: u32, bundle: Bundle) -> Limits {
        Limits {
            budget,
            bundle,
            raw_views: RAW_VIEWS,
            raw_tables: true,
            allow_bundle_raw: true,
            uavs: MOST_UAVS,
        }
    }

    #[test]
    fn unified_defaults_off_when_unset() {
        if std::env::var_os("LARP_UNIFIED_ABI_PLANNER").is_some() {
            return;
        }
        assert!(!unified());
    }

    #[test]
    fn weights_favor_stage_local_work() {
        let texture = Kind::View { shape: 2, props1: 0x409 };
        assert!(stage_weight(HwStage::Ps, texture) > stage_weight(HwStage::Cs, texture));
        assert!(stage_weight(HwStage::Ms, Kind::Raw) > stage_weight(HwStage::Ps, Kind::Raw));
    }

    #[test]
    fn global_gfx_dense_budget_stays_within_64_dwords() {
        use super::super::lower::user_words_cap;
        let vs_ps = GLOBAL_GFX_FIXED_DESCRIPTORS
            + user_words_cap(HwStage::Vs)
            + user_words_cap(HwStage::Ps);
        let ms_ps = GLOBAL_GFX_FIXED_DESCRIPTORS
            + user_words_cap(HwStage::Ms)
            + user_words_cap(HwStage::Ps);
        assert!(vs_ps <= GLOBAL_GFX_TOTAL_DWORDS);
        assert!(ms_ps <= GLOBAL_GFX_TOTAL_DWORDS);
        assert_eq!(GLOBAL_GFX_TOTAL_DWORDS - ms_ps, GLOBAL_GFX_FREE_WITH_DENSE_DWORDS);
        assert_eq!(GLOBAL_GFX_FREE_DWORDS, 6);
        assert_eq!(GLOBAL_GFX_FREE_WITH_DENSE_DWORDS, 14);
        assert!(user_words_cap(HwStage::Cs) <= 24);
    }

    #[test]
    fn a_plan_never_passes_its_budget() {
        let mut all = Vec::new();
        for n in 0..40u32 {
            all.push(cand((1, n), Kind::Cbv, u64::from(n % 7 + 1)));
            all.push(cand(
                (2, n),
                Kind::ConstRaw { max_bytes: 64 },
                u64::from(n % 5 + 1),
            ));
            all.push(cand((3, n), Kind::Raw, u64::from(n % 3 + 1)));
            all.push(view(n, u64::from(n % 11 + 1)));
            all.push(cand((4, n), Kind::Uav { shape: 2, props1: 0x409 }, 1));
            all.push(cand((5 + (n % 3) as u8, n), Kind::Samplers { count: 4 }, 2));
        }
        for bundle in [Bundle::Off, Bundle::Overflow, Bundle::All] {
            for budget in 0..=64u32 {
                let p = plan(&all, limits(budget, bundle));
                assert!(p.dwords() <= budget, "{bundle:?} {budget}: {} dwords", p.dwords());
                assert!(p.cbvs.len() <= MOST_CBVS);
                let raw_uavs = p.uavs.iter().filter(|u| u.1 == 11).count();
                assert!(p.root_srvs.len() + p.raw_tables.len() + raw_uavs <= RAW_VIEWS);
                if p.bundle_raw {
                    assert!(p.views.is_empty());
                    let total_bundled = p.raw_tables.len() + p.bundled.len();
                    assert!(total_bundled >= 2 && total_bundled <= MOST_BUNDLED);
                } else {
                    assert!(p.raw_tables.len() + p.views.len() <= MOST_TABLES);
                    assert!(p.bundled.len() <= MOST_BUNDLED && p.bundled.len() != 1);
                }
                assert!(p.uavs.len() <= MOST_UAVS);
                let mut places: Vec<Place> = p
                    .cbvs
                    .iter()
                    .copied()
                    .chain(p.root_srvs.iter().map(|x| x.0))
                    .chain(p.raw_tables.iter().copied())
                    .chain(p.views.iter().map(|x| x.0))
                    .chain(p.bundled.iter().map(|x| x.0))
                    .chain(p.uavs.iter().map(|x| x.0))
                    .chain(p.samplers.iter().map(|x| x.0))
                    .collect();
                let n = places.len();
                places.sort_unstable();
                places.dedup();
                assert_eq!(places.len(), n);
            }
        }
    }

    #[test]
    fn candidates_are_taken_by_weight_per_dword() {
        let c = [
            cand((0, 0), Kind::Cbv, 10),
            cand((0, 1), Kind::Raw, 10),
            cand((0, 2), Kind::Cbv, 30),
        ];
        let p = plan(&c, limits(3, Bundle::Off));
        assert_eq!(p.cbvs, vec![(0, 2)]);
        assert_eq!(p.raw_tables, vec![(0, 1)]);
        let c = [view(5, 1), view(3, 1), view(4, 1)];
        let p = plan(&c, limits(2, Bundle::Off));
        assert_eq!(p.views.iter().map(|v| v.0.1).collect::<Vec<_>>(), vec![3, 4]);
        assert_eq!(plan(&[view(0, 0)], limits(8, Bundle::Overflow)), Plan::default());
        assert_eq!(plan(&c, limits(0, Bundle::All)), Plan::default());
    }

    #[test]
    fn a_constant_offset_raw_view_is_a_root_srv_or_a_table() {
        let c = [
            cand((0, 0), Kind::ConstRaw { max_bytes: 96 }, 4),
            cand((0, 1), Kind::ConstRaw { max_bytes: 16 }, 3),
        ];
        let p = plan(&c, limits(3, Bundle::Off));
        assert_eq!(p.root_srvs, vec![((0, 0), 96)]);
        assert_eq!(p.raw_tables, vec![(0, 1)]);
        let many: Vec<Candidate> = (0..20).map(|n| cand((0, n), Kind::Raw, 1)).collect();
        let p = plan(&many, limits(64, Bundle::Off));
        assert_eq!(p.raw_tables.len(), RAW_VIEWS);
        let p = plan(&many, Limits { raw_views: 3, ..limits(64, Bundle::Off) });
        assert_eq!(p.raw_tables.len(), 3);
        let p = plan(&c, Limits { raw_tables: false, ..limits(3, Bundle::Off) });
        assert_eq!((p.root_srvs.len(), p.raw_tables.len()), (1, 0));
    }

    #[test]
    fn views_share_a_table_as_the_mode_says() {
        let v: Vec<Candidate> = (0..6).map(|n| view(n, u64::from(10 - n))).collect();
        let p = plan(&v, limits(6, Bundle::Overflow));
        assert_eq!((p.views.len(), p.bundled.len(), p.dwords()), (6, 0, 6));
        let p = plan(&v, limits(3, Bundle::Overflow));
        assert_eq!(p.views.iter().map(|x| x.0.1).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(p.bundled.iter().map(|x| x.0.1).collect::<Vec<_>>(), vec![2, 3, 4, 5]);
        assert_eq!(p.dwords(), 3);
        let p = plan(&v, limits(3, Bundle::Off));
        assert_eq!((p.views.len(), p.bundled.len()), (3, 0));
        let p = plan(&v, limits(3, Bundle::All));
        assert_eq!((p.views.len(), p.bundled.len(), p.dwords()), (0, 6, 1));
        let p = plan(&v[..1], limits(3, Bundle::All));
        assert_eq!((p.views.len(), p.bundled.len()), (1, 0));
        let p = plan(&v[..2], limits(1, Bundle::Overflow));
        assert_eq!((p.views.len(), p.bundled.len(), p.dwords()), (0, 2, 1));
        let mut mixed = v.clone();
        mixed.push(cand((1, 0), Kind::Cbv, 4));
        let p = plan(&mixed, limits(3, Bundle::All));
        assert_eq!((p.cbvs.len(), p.bundled.len(), p.dwords()), (1, 6, 3));
    }

    #[test]
    fn overflow_bundle_reclaims_view_dwords_for_cbvs_and_srvs() {
        let mut c: Vec<Candidate> = (0..10).map(|n| view(n, u64::from(19 - n))).collect();
        for n in 0..4u32 {
            c.push(cand((1, n), Kind::Cbv, 12));
        }
        let p = plan(&c, limits(11, Bundle::Overflow));
        assert_eq!(p.cbvs.len(), 4);
        assert_eq!(p.views.len(), 2);
        assert_eq!(p.bundled.len(), 8);
        assert_eq!(p.dwords(), 11);
    }

    #[test]
    fn raw_tables_and_uavs_bundle_under_tight_budget() {
        let mut c = Vec::new();
        for n in 0..8u32 {
            c.push(cand((0, n), Kind::Raw, 20));
        }
        for n in 0..6u32 {
            c.push(cand((1, n), Kind::View { shape: 2, props1: 0x409 }, 15));
        }
        for n in 0..4u32 {
            c.push(cand((2, n), Kind::Cbv, 18));
        }
        for n in 0..2u32 {
            c.push(cand((3, n), Kind::Uav { shape: 11, props1: 0 }, 16));
        }
        for n in 2..4u32 {
            c.push(cand((3, n), Kind::Uav { shape: 2, props1: 0x409 }, 12));
        }
        let p = plan(&c, limits(10, Bundle::Overflow));
        assert_eq!(p.cbvs.len(), 4);
        assert!(p.bundle_raw);
        assert_eq!(p.raw_tables.len(), 8);
        assert_eq!(p.bundled.len(), 6);
        assert!(p.views.is_empty());
        assert_eq!(p.uavs.len(), 4);
        assert_eq!(p.uavs[0].1, 11);
        assert_eq!(p.uavs[1].1, 11);
        assert_eq!(p.dwords(), 10);

        let mut no_raw_bun = limits(10, Bundle::Overflow);
        no_raw_bun.allow_bundle_raw = false;
        let p2 = plan(&c, no_raw_bun);
        assert!(!p2.bundle_raw);
        assert!(p2.dwords() <= 10);
    }

    #[test]
    fn the_bundle_switch_parses() {
        assert_eq!(bundle_of(None), Bundle::Overflow);
        assert_eq!(bundle_of(Some("1")), Bundle::Overflow);
        assert_eq!(bundle_of(Some("overflow")), Bundle::Overflow);
        assert_eq!(bundle_of(Some(" ALL ")), Bundle::All);
        for off in ["0", "off", "OFF", "false", "no"] {
            assert_eq!(bundle_of(Some(off)), Bundle::Off);
        }
    }

    fn block(preds: &[usize], exit: Exit) -> Block {
        Block {
            offset: 0,
            preds: preds.to_vec(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit,
        }
    }

    #[test]
    fn loop_depths_count_the_loops_around_a_block() {
        let blocks = vec![
            block(&[], Exit::Jump(1)),
            block(&[0, 4], Exit::Jump(2)),
            block(&[1, 3], Exit::Jump(3)),
            block(&[2], Exit::Branch { taken: 2, not_taken: 4 }),
            block(&[3], Exit::Branch { taken: 1, not_taken: 5 }),
            block(&[4], Exit::End),
        ];
        assert_eq!(loop_depths(&blocks), vec![0, 1, 2, 2, 1, 0]);
        assert_eq!(loop_depths(&[block(&[], Exit::End)]), vec![0]);
        assert_eq!(use_weight(0), 1);
        assert_eq!(use_weight(2), LOOP_BOOST * LOOP_BOOST);
        assert_eq!(use_weight(9), use_weight(LOOP_LEVELS));
    }

    #[test]
    fn plan_for_stage_respects_budget_and_records_stage0_stats() {
        assert_eq!(stage_free_dwords(HwStage::Ps, false), GLOBAL_GFX_FREE_DWORDS);
        assert_eq!(
            stage_free_dwords(HwStage::Ps, true),
            GLOBAL_GFX_FREE_WITH_DENSE_DWORDS
        );
        assert_eq!(stage_free_dwords(HwStage::Ms, false), 6);
        assert_eq!(stage_free_dwords(HwStage::Ms, true), 14);
        assert_eq!(stage_free_dwords(HwStage::Cs, false), 12);

        let before = stage0_stats();
        let c = [
            cand((0, 0), Kind::Cbv, 64),
            cand((0, 1), Kind::ConstRaw { max_bytes: 256 }, 40),
            cand((0, 2), Kind::Raw, 30),
            view(3, 25),
            view(4, 24),
            view(5, 23),
        ];
        let p_base = plan_for_stage(HwStage::Ps, &c, false, Bundle::Overflow, RAW_VIEWS, true, 0);
        assert!(p_base.dwords() <= GLOBAL_GFX_FREE_DWORDS);
        let p_dense = plan_for_stage(HwStage::Ps, &c, true, Bundle::Overflow, RAW_VIEWS, true, 0);
        assert!(p_dense.dwords() <= GLOBAL_GFX_FREE_WITH_DENSE_DWORDS);
        assert!(p_dense.dwords() >= p_base.dwords());
        let after = stage0_stats();
        assert_eq!(after.plans_built, before.plans_built + 2);
        assert_eq!(
            after.promoted_cbvs,
            before.promoted_cbvs + (p_base.cbvs.len() + p_dense.cbvs.len()) as u64
        );
        assert_eq!(
            after.promoted_srvs,
            before.promoted_srvs
                + (p_base.root_srvs.len()
                    + p_base.raw_tables.len()
                    + p_dense.root_srvs.len()
                    + p_dense.raw_tables.len()) as u64
        );
        assert_eq!(
            after.bundled_views,
            before.bundled_views + (p_base.bundled.len() + p_dense.bundled.len()) as u64
        );
    }
}
