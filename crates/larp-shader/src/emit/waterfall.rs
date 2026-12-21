//! Branch sinking of single-arm pure defs, budget-capped uniform table-load
//! LICM gating, and waterfall-exit helpers (`W14D-6`, inspired by `37-legend`,
//! `GPL-3.0-or-later`; gated by `LARP_WATERFALL_OPT`, default ON; `=0` disables).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
thread_local! {
    static TEST_WATERFALL_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runtime gate `LARP_WATERFALL_OPT` (default ON; `0`/`off`/`false`/`no` disables).
pub(crate) fn waterfall_opt_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WATERFALL_OPT.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::bitcode::opt::env_switch_default_on("LARP_WATERFALL_OPT"))
}

#[cfg(test)]
pub(crate) fn with_waterfall_opt<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_WATERFALL_OPT.replace(Some(on));
    let out = f();
    TEST_WATERFALL_OPT.set(prev);
    out
}

static STAT_SUNK_BRANCH_DEFS: AtomicU64 = AtomicU64::new(0);
static STAT_TABLE_LOADS_LIFTED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn record_sunk_branch_def(n: u64) {
    STAT_SUNK_BRANCH_DEFS.fetch_add(n, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_table_load_lifted(n: u64) {
    STAT_TABLE_LOADS_LIFTED.fetch_add(n, Ordering::Relaxed);
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn waterfall_opt_stats() -> (u64, u64) {
    (
        STAT_SUNK_BRANCH_DEFS.load(Ordering::Relaxed),
        STAT_TABLE_LOADS_LIFTED.load(Ordering::Relaxed),
    )
}

/// Budget guard for hoisting loop-invariant read-only table / descriptor loads
/// to a single-entry loop preheader without causing VGPR spills.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TableLiftBudget {
    pub max_lifts: usize,
    pub max_live_ins: usize,
    pub max_vgprs: usize,
}

impl Default for TableLiftBudget {
    fn default() -> Self {
        Self {
            max_lifts: 16,
            max_live_ins: 24,
            max_vgprs: 64,
        }
    }
}

impl TableLiftBudget {
    /// Returns whether lifting one more loop-invariant table load stays within
    /// register-pressure and live-in caps.
    #[inline]
    pub(crate) fn can_lift(self, est_vgprs: usize, live_ins: usize, lifted: usize) -> bool {
        est_vgprs < self.max_vgprs && live_ins < self.max_live_ins && lifted < self.max_lifts
    }
}

/// Decides whether a pure single-block instruction defined before `CondBr(c, t, f)`
/// may be sunk directly into `dst` (either `t` or `f`) to shorten live ranges.
#[inline]
pub(crate) fn should_sink_single_arm(
    dst_pred_count: usize,
    dst_loop_depth: u32,
    src_loop_depth: u32,
    is_pure_non_trapping: bool,
) -> bool {
    is_pure_non_trapping && dst_pred_count == 1 && dst_loop_depth <= src_loop_depth
}

/// Returns true when a `dx.op` function name corresponds to a read-only
/// constant/table load safe for budget-capped LICM lifting.
#[inline]
pub(crate) fn is_readonly_table_op(fn_name: &str) -> bool {
    matches!(
        fn_name,
        "dx.op.cbufferLoadLegacy.i32"
            | "dx.op.cbufferLoadLegacy.f32"
            | "dx.op.cbufferLoad.i32"
            | "dx.op.cbufferLoad.f32"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_lift_budget_and_sink_guards() {
        let budget = TableLiftBudget::default();
        assert!(budget.can_lift(48, 12, 0));
        assert!(!budget.can_lift(64, 12, 0), "high VGPR must block lift");
        assert!(!budget.can_lift(48, 24, 0), "live-in cap must block lift");
        assert!(!budget.can_lift(48, 12, 16), "per-loop lift cap must block lift");

        assert!(should_sink_single_arm(1, 0, 0, true));
        assert!(!should_sink_single_arm(2, 0, 0, true), "multi-pred target forbidden");
        assert!(!should_sink_single_arm(1, 1, 0, true), "sinking into deeper loop forbidden");
        assert!(!should_sink_single_arm(1, 0, 0, false), "impure/trapping op forbidden");
        assert!(is_readonly_table_op("dx.op.cbufferLoadLegacy.i32"));
        assert!(!is_readonly_table_op("dx.op.bufferStore.i32"));
    }
}
