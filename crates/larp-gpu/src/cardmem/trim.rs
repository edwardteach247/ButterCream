//! Clean-room ButterCream-native VRAM & commit-pressure cache trimmer
//! (`LARP_VRAM_TRIM`, default ON).
//!
//! Classifies each DXGI [`super::Snapshot`] + OS [`CommitPressure`] sample into
//! four pressure bands (`Calm`, `Warm`, `High`, `OverBudget`) with zero-work
//! calm-band bypass and per-band rate limiting:
//! - `Calm`: VRAM usage has comfortable margin below `target()` and OS commit is
//!   `Normal` -> does zero work on the frame path.
//! - `Warm`: VRAM is within `128 MiB` of `target()` or OS commit is `Tight` ->
//!   nudges idle buffer/texture spares on a 1 s cadence.
//! - `High`: VRAM exceeded `target()` (or discrete shared-memory spill pressure
//!   engaged) -> trims spare texture heaps, idle heaps, and kept mip textures on
//!   a 250 ms cadence.
//! - `OverBudget` / `CommitPressure::Critical` / urgent OOM reclaim: synchronously
//!   drains empty spare texture heaps, empty D3D12MA blocks, parked recycled
//!   textures, empty buffer heaps, RT transient pools (plus inactive cached
//!   BLAS entries when over budget), kept mips (`try_lock`), idle upload pools,
//!   and owned slabs.

use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::commit_pressure::CommitPressure;

/// Margin below [`super::Figures::target`] where proactive `Warm` trimming
/// starts waking idle caches before hitting `target()`.
const WARM_MARGIN: u64 = 128 << 20;

const WARM_INTERVAL: Duration = Duration::from_millis(1_000);
const HIGH_INTERVAL: Duration = Duration::from_millis(250);
/// `12-funk-larp` Critical/OverBudget drain bump: halve urgent cooldown (`100 -> 50 ms`)
/// while bytes are actively reclaimed, and back off to `500 ms` once caches are
/// already empty (`reclaimed == 0`) so sustained spill on 3-4 GB GPUs avoids
/// 20 Hz redundant lock-walks.
const OVER_BUDGET_INTERVAL: Duration = Duration::from_millis(50);
const OVER_BUDGET_IDLE_INTERVAL: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Band {
    Calm = 0,
    Warm = 1,
    High = 2,
    OverBudget = 3,
}

impl Band {
    fn interval(self) -> Option<Duration> {
        match self {
            Band::Calm => None,
            Band::Warm => Some(WARM_INTERVAL),
            Band::High => Some(HIGH_INTERVAL),
            Band::OverBudget => Some(OVER_BUDGET_INTERVAL),
        }
    }
}

pub(crate) fn parse_trim_enabled(value: Option<&OsStr>) -> bool {
    !matches!(
        value
            .and_then(OsStr::to_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether proactive VRAM cache trimming is enabled (`LARP_VRAM_TRIM`, default
/// ON; `0|off|false|no` disables automatic ticks while still allowing explicit
/// OOM [`trim_urgent`] recovery).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_trim_enabled(std::env::var_os("LARP_VRAM_TRIM").as_deref());
        tracing::info!(
            on,
            "card memory: proactive VRAM cache trimmer {} (LARP_VRAM_TRIM)",
            if on { "on" } else { "off" }
        );
        on
    })
}

/// Pure split pressure classification separating local VRAM (`vram`) from OS
/// commit headroom (`commit`) on discrete GPUs (`snap.discrete == true`). On
/// UMA / unknown adapters, unified pressure governs both bands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PressureBands {
    pub(crate) vram: Band,
    pub(crate) commit: Band,
}

impl PressureBands {
    #[inline]
    pub(crate) fn overall(self) -> Band {
        self.vram.max(self.commit)
    }

    #[inline]
    pub(crate) fn is_calm(self) -> bool {
        self.vram == Band::Calm && self.commit == Band::Calm
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrimActions {
    vram_warm: bool,
    vram_high: bool,
    vram_urgent: bool,
    pc_warm: bool,
    pc_critical: bool,
}

fn plan_actions(bands: PressureBands) -> TrimActions {
    TrimActions {
        vram_warm: bands.vram == Band::Warm,
        vram_high: bands.vram == Band::High,
        vram_urgent: bands.vram == Band::OverBudget,
        pc_warm: bands.commit >= Band::Warm,
        pc_critical: bands.commit >= Band::OverBudget,
    }
}

fn classify_vram(snap: super::Snapshot) -> Band {
    let f = snap.local;
    if f.over_budget() {
        return Band::OverBudget;
    }
    if f.budget == 0 {
        return Band::Calm;
    }
    let target = f.target();
    if f.used > target || snap.spill_pressure() {
        return Band::High;
    }
    if f.used > target.saturating_sub(WARM_MARGIN) {
        return Band::Warm;
    }
    Band::Calm
}

/// Classifies local VRAM and OS commit pressure independently on discrete GPUs
/// so `CommitPressure::Tight`/`Critical` only trims host-RAM/commit-backed pools
/// while local VRAM headroom is green. UMA/unknown adapters stay unified.
pub(crate) fn classify_split(snap: super::Snapshot, commit: CommitPressure) -> PressureBands {
    let vram = classify_vram(snap);
    let commit_band = match commit {
        CommitPressure::Normal => Band::Calm,
        CommitPressure::Tight => Band::Warm,
        CommitPressure::Critical => Band::OverBudget,
    };
    if snap.discrete {
        PressureBands { vram, commit: commit_band }
    } else {
        let unified = vram.max(commit_band);
        PressureBands { vram: unified, commit: unified }
    }
}

/// Pure pressure band classifier for unit-testable threshold behavior.
#[cfg(test)]
pub(crate) fn classify(snap: super::Snapshot, commit: CommitPressure) -> Band {
    classify_split(snap, commit).overall()
}

struct Gate {
    last_band: Band,
    last_run: Option<Instant>,
    over_budget_idle: bool,
}

impl Gate {
    const fn new() -> Self {
        Self {
            last_band: Band::Calm,
            last_run: None,
            over_budget_idle: false,
        }
    }

    fn should_run(&mut self, band: Band, now: Instant, woken: bool) -> bool {
        let Some(base_interval) = band.interval() else {
            self.last_band = Band::Calm;
            self.over_budget_idle = false;
            return false;
        };
        let escalated = band > self.last_band;
        let interval = if band == Band::OverBudget && self.over_budget_idle {
            OVER_BUDGET_IDLE_INTERVAL
        } else {
            base_interval
        };
        let elapsed_ok = self.last_run.is_none_or(|t| now.saturating_duration_since(t) >= interval);
        if woken || escalated || elapsed_ok {
            self.last_band = band;
            self.last_run = Some(now);
            if escalated || woken || band != Band::OverBudget {
                self.over_budget_idle = false;
            }
            true
        } else {
            false
        }
    }

    fn note_result(&mut self, band: Band, reclaimed: u64) {
        self.over_budget_idle = band == Band::OverBudget && reclaimed == 0;
    }
}

struct Counters {
    ticks: AtomicU64,
    urgent_runs: AtomicU64,
    over_budget_urgent: AtomicU64,
    reclaimed_bytes: AtomicU64,
}

impl Counters {
    const fn new() -> Self {
        Self {
            ticks: AtomicU64::new(0),
            urgent_runs: AtomicU64::new(0),
            over_budget_urgent: AtomicU64::new(0),
            reclaimed_bytes: AtomicU64::new(0),
        }
    }

    fn stats(&self) -> TrimStats {
        TrimStats {
            ticks: self.ticks.load(Ordering::Relaxed),
            urgent_runs: self.urgent_runs.load(Ordering::Relaxed),
            over_budget_urgent: self.over_budget_urgent.load(Ordering::Relaxed),
            reclaimed_bytes: self.reclaimed_bytes.load(Ordering::Relaxed),
        }
    }
}

static GATE: Mutex<Gate> = Mutex::new(Gate::new());
static WAKE: AtomicBool = AtomicBool::new(false);
static COUNTERS: Counters = Counters::new();

/// Requests that the next trim check bypass rate limiting immediately.
pub(crate) fn wake() {
    WAKE.store(true, Ordering::Release);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrimStats {
    pub(crate) ticks: u64,
    pub(crate) urgent_runs: u64,
    pub(crate) over_budget_urgent: u64,
    pub(crate) reclaimed_bytes: u64,
}

pub(crate) fn stats() -> TrimStats {
    COUNTERS.stats()
}

fn tick_step(
    enabled: bool,
    snap: super::Snapshot,
    commit: CommitPressure,
    gate: &Mutex<Gate>,
    wake: &AtomicBool,
    now: Instant,
    counters: &Counters,
    execute: impl FnOnce(TrimActions, u64) -> u64,
) {
    if !enabled {
        return;
    }
    let bands = classify_split(snap, commit);
    if bands.is_calm() {
        return;
    }
    let woken = wake.swap(false, Ordering::AcqRel);
    let run = {
        let Ok(mut g) = gate.try_lock() else { return };
        g.should_run(bands.overall(), now, woken)
    };
    if !run {
        return;
    }
    counters.ticks.fetch_add(1, Ordering::Relaxed);
    let actions = plan_actions(bands);
    if actions.vram_urgent {
        counters.urgent_runs.fetch_add(1, Ordering::Relaxed);
        counters.over_budget_urgent.fetch_add(1, Ordering::Relaxed);
    }
    let over_bytes = snap.local.used.saturating_sub(snap.local.budget);
    let reclaimed = execute(actions, over_bytes);
    if reclaimed > 0 {
        counters.reclaimed_bytes.fetch_add(reclaimed, Ordering::Relaxed);
    }
    if let Ok(mut g) = gate.try_lock() {
        g.note_result(bands.overall(), reclaimed);
    }
}

/// Periodic non-blocking trim hook invoked from [`super::look`] strictly
/// outside `LOOK`'s mutex. Zero-work in [`Band::Calm`].
pub(crate) fn tick(snap: super::Snapshot) {
    if !enabled() {
        return;
    }
    let commit = crate::commit_pressure::current();
    tick_step(
        true,
        snap,
        commit,
        &GATE,
        &WAKE,
        Instant::now(),
        &COUNTERS,
        |actions, over_bytes| {
            let mut reclaimed = 0u64;

            // Pure-VRAM (`DEFAULT`-heap) pools: only driven by `bands.vram` on discrete GPUs.
            if actions.vram_urgent {
                // Defer the shared tail when `pc_critical` also runs so it executes once.
                reclaimed = reclaimed.saturating_add(run_urgent_pass(
                    actions.pc_critical,
                    over_bytes,
                    !actions.pc_critical,
                ));
            } else if actions.vram_high {
                if crate::texheap::keep_empty_on() {
                    crate::texheap::keep_empty(0);
                }
                let excess = snap
                    .local
                    .used
                    .saturating_sub(snap.local.target())
                    .max(crate::texheap::block_size());
                crate::texheap::request_trim(excess);
                crate::mips::trim_kept_try(CommitPressure::Tight);
                crate::heaps::trim_idle(crate::host::now_ms());
            } else if actions.vram_warm {
                crate::texheap::maybe_trim_to_adaptive();
                crate::heaps::trim_idle(crate::host::now_ms());
            }

            // Host-RAM / commit-backed pools: driven by `bands.commit`.
            if actions.pc_critical {
                if !actions.vram_urgent {
                    reclaimed = reclaimed.saturating_add(crate::heaps::trim_empty_critical_pc().1);
                }
                crate::mips::trim_kept_try(CommitPressure::Critical);
                crate::host::trim_upload_pool_idle();
                crate::ownedslab::sweep();
            } else if actions.pc_warm {
                if !actions.vram_high {
                    crate::mips::trim_kept_try(CommitPressure::Tight);
                }
                if !actions.vram_warm && !actions.vram_high && !actions.vram_urgent {
                    crate::heaps::trim_idle(crate::host::now_ms());
                }
                crate::host::trim_upload_pool_idle();
            }

            reclaimed
        },
    );
}

/// Shared deadlock-safe urgent reclaim pass. Note that `mips::trim_kept_try`,
/// `host::trim_upload_pool_idle`, `ownedslab::sweep`, and `rt::cache::relieve`
/// do not return freed byte counts, so the returned sum is a lower bound.
fn run_urgent_pass(include_pc: bool, rt_over_bytes: u64, run_shared_tail: bool) -> u64 {
    let mut reclaimed = 0u64;
    reclaimed = reclaimed.saturating_add(crate::texheap::drain_spares_now(0));
    reclaimed = reclaimed.saturating_add(crate::texheap::drain_empty_blocks_now(0));
    crate::texheap::wake_compaction();
    let (parked_bytes, parked_evicted) = crate::texheap::make::evict_for_budget(u64::MAX);
    if !parked_evicted.is_empty() {
        crate::host::retire_release(0, parked_evicted);
    }
    reclaimed = reclaimed.saturating_add(parked_bytes);
    reclaimed = reclaimed.saturating_add(crate::heaps::drain_empty_heaps_now(include_pc));
    let rt_reclaimed = if rt_over_bytes > 0 {
        crate::rt::trim_for_vram_pressure(rt_over_bytes)
    } else {
        crate::rt::trim_pools()
    };
    reclaimed = reclaimed.saturating_add(rt_reclaimed);
    if run_shared_tail {
        // `12-funk-larp`: Critical/Over VRAM drain bump trims kept mips and idle
        // upload/slab pools even before OS commit itself hits Critical.
        crate::mips::trim_kept_try(CommitPressure::Critical);
        crate::host::trim_upload_pool_idle();
        crate::ownedslab::sweep();
    }
    reclaimed
}

/// Synchronous urgent trim pass called on D3D12 / OS commit OOM refusals
/// ([`super::commit::reclaim_emergency`]). Always deadlock-safe (every callee
/// uses `try_lock` or leaf locks and drops COM handles outside locks).
pub(crate) fn trim_urgent() -> u64 {
    COUNTERS.urgent_runs.fetch_add(1, Ordering::Relaxed);
    WAKE.store(false, Ordering::Release);
    let reclaimed = run_urgent_pass(true, u64::MAX, true);
    if reclaimed > 0 {
        COUNTERS.reclaimed_bytes.fetch_add(reclaimed, Ordering::Relaxed);
    }
    reclaimed
}

fn format_summary_line(on: bool, s: TrimStats) -> String {
    let oom_urgent = s.urgent_runs.saturating_sub(s.over_budget_urgent);
    format!(
        "; vram trim (LARP_VRAM_TRIM={}): {} ticks, {} urgent ({} over-budget, {} oom; {} MB reclaimed)",
        if on { "on" } else { "off" },
        s.ticks,
        s.urgent_runs,
        s.over_budget_urgent,
        oom_urgent,
        s.reclaimed_bytes >> 20,
    )
}

/// Compact summary appended to `cardmem::line()`.
pub(crate) fn summary_line() -> String {
    format_summary_line(enabled(), stats())
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{Figures, Snapshot};

    const GB: u64 = 1 << 30;
    const MB: u64 = 1 << 20;

    fn snap_with_uma(budget: u64, used: u64, non_local_tight: bool, uma: Option<bool>) -> Snapshot {
        let nl_budget = if non_local_tight { 16 * GB } else { 0 };
        let nl_used = if non_local_tight { 16 * GB } else { 0 };
        Snapshot::from_parts(Figures { budget, system: budget, used }, nl_budget, nl_used, uma)
    }

    fn snap(budget: u64, used: u64, non_local_tight: bool) -> Snapshot {
        snap_with_uma(budget, used, non_local_tight, Some(false))
    }

    #[test]
    fn parse_trim_enabled_defaults_on_and_honors_disable_words() {
        assert!(parse_trim_enabled(None));
        assert!(parse_trim_enabled(Some(OsStr::new("1"))));
        for off in ["0", "off", "OFF", "false", "no", " false "] {
            assert!(!parse_trim_enabled(Some(OsStr::new(off))), "{off}");
        }
    }

    #[test]
    fn classify_bands_respect_target_margin_spill_and_commit_pressure() {
        let budget = 16 * GB;
        let target = Figures { budget, system: budget, used: 0 }.target();

        // Comfortably under target - 128 MiB -> Calm (zero-work path).
        assert_eq!(classify(snap(budget, target - WARM_MARGIN, false), CommitPressure::Normal), Band::Calm);
        // Inside 128 MiB of target -> Warm.
        assert_eq!(classify(snap(budget, target - WARM_MARGIN + MB, false), CommitPressure::Normal), Band::Warm);
        // Tight OS commit elevates overall band to Warm.
        assert_eq!(classify(snap(budget, 4 * GB, false), CommitPressure::Tight), Band::Warm);
        // Past target (under budget) -> High.
        assert_eq!(classify(snap(budget, target + MB, false), CommitPressure::Normal), Band::High);
        // Discrete non-local spill at >=75% local -> High.
        assert_eq!(classify(snap(budget, 12 * GB, true), CommitPressure::Normal), Band::High);
        // Past budget or Critical OS commit -> OverBudget.
        assert_eq!(classify(snap(budget, budget + MB, false), CommitPressure::Normal), Band::OverBudget);
        assert_eq!(classify(snap(budget, 2 * GB, false), CommitPressure::Critical), Band::OverBudget);
    }

    #[test]
    fn classify_split_isolates_commit_pressure_on_discrete_and_unifies_on_uma() {
        let budget = 16 * GB;
        let target = Figures { budget, system: budget, used: 0 }.target();

        // Discrete GPU + green VRAM + Normal commit -> Calm (zero-overhead).
        let calm = classify_split(snap_with_uma(budget, 4 * GB, false, Some(false)), CommitPressure::Normal);
        assert!(calm.is_calm());

        // Discrete GPU + green VRAM + Critical commit -> ONLY host-RAM/commit pools trim!
        let discrete_green =
            classify_split(snap_with_uma(budget, 4 * GB, false, Some(false)), CommitPressure::Critical);
        assert_eq!(discrete_green, PressureBands { vram: Band::Calm, commit: Band::OverBudget });
        assert_eq!(
            plan_actions(discrete_green),
            TrimActions {
                vram_warm: false,
                vram_high: false,
                vram_urgent: false,
                pc_warm: true,
                pc_critical: true,
            }
        );

        // Discrete GPU + green VRAM + Tight commit -> no VRAM trimming.
        let discrete_tight =
            classify_split(snap_with_uma(budget, 4 * GB, false, Some(false)), CommitPressure::Tight);
        assert_eq!(discrete_tight, PressureBands { vram: Band::Calm, commit: Band::Warm });
        assert_eq!(
            plan_actions(discrete_tight),
            TrimActions {
                vram_warm: false,
                vram_high: false,
                vram_urgent: false,
                pc_warm: true,
                pc_critical: false,
            }
        );

        // Discrete GPU + tight VRAM (past target) + Critical commit -> High VRAM + critical PC.
        let discrete_high =
            classify_split(snap_with_uma(budget, target + MB, false, Some(false)), CommitPressure::Critical);
        assert_eq!(discrete_high, PressureBands { vram: Band::High, commit: Band::OverBudget });
        assert!(plan_actions(discrete_high).vram_high);
        assert!(plan_actions(discrete_high).pc_critical);

        // Discrete GPU + over-budget VRAM + Critical commit -> both urgent.
        let discrete_over =
            classify_split(snap_with_uma(budget, budget + MB, false, Some(false)), CommitPressure::Critical);
        assert_eq!(discrete_over, PressureBands { vram: Band::OverBudget, commit: Band::OverBudget });
        assert!(plan_actions(discrete_over).vram_urgent);
        assert!(plan_actions(discrete_over).pc_critical);

        // UMA GPU + green local VRAM + Critical commit -> unified pressure governs both.
        let uma_crit =
            classify_split(snap_with_uma(budget, 4 * GB, false, Some(true)), CommitPressure::Critical);
        assert_eq!(uma_crit, PressureBands { vram: Band::OverBudget, commit: Band::OverBudget });
        assert_eq!(
            plan_actions(uma_crit),
            TrimActions {
                vram_warm: false,
                vram_high: false,
                vram_urgent: true,
                pc_warm: true,
                pc_critical: true,
            }
        );

        // Unknown UMA classification fails closed to unified pressure.
        let unknown_crit =
            classify_split(snap_with_uma(budget, 4 * GB, false, None), CommitPressure::Critical);
        assert_eq!(unknown_crit, PressureBands { vram: Band::OverBudget, commit: Band::OverBudget });
    }

    #[test]
    fn gate_rate_limits_same_band_and_runs_immediately_on_escalation_or_wake() {
        let mut gate = Gate::new();
        let t0 = Instant::now();

        assert!(!gate.should_run(Band::Calm, t0, false));
        assert!(gate.should_run(Band::Warm, t0, false));
        // Within 1 s Warm cooldown -> skipped.
        assert!(!gate.should_run(Band::Warm, t0 + Duration::from_millis(500), false));
        // Escalation to High fires immediately.
        assert!(gate.should_run(Band::High, t0 + Duration::from_millis(500), false));
        // Within 250 ms High cooldown -> skipped unless woken.
        assert!(!gate.should_run(Band::High, t0 + Duration::from_millis(600), false));
        assert!(gate.should_run(Band::High, t0 + Duration::from_millis(600), true));
        // After 250 ms High cooldown -> fires again.
        assert!(gate.should_run(Band::High, t0 + Duration::from_millis(850), false));
        // Escalation to OverBudget fires immediately.
        assert!(gate.should_run(Band::OverBudget, t0 + Duration::from_millis(860), false));
    }

    #[test]
    fn tick_step_counts_over_budget_urgent_respects_backoff_wake_and_kill_switch() {
        let gate = Mutex::new(Gate::new());
        let wake = AtomicBool::new(true);
        let counters = Counters::new();
        let t0 = Instant::now();
        let over = snap(4 * GB, 4 * GB + 1048 * MB, false);
        let calm = snap(4 * GB, 2 * GB, false);

        // Kill-switch (`LARP_VRAM_TRIM=0`) returns early without mutating wake or counters.
        let mut called = 0u32;
        tick_step(false, over, CommitPressure::Normal, &gate, &wake, t0, &counters, |_, _| {
            called += 1;
            0
        });
        assert_eq!(called, 0);
        assert!(wake.load(Ordering::Relaxed));
        assert_eq!(
            counters.stats(),
            TrimStats { ticks: 0, urgent_runs: 0, over_budget_urgent: 0, reclaimed_bytes: 0 }
        );

        // Calm band stays zero-work.
        tick_step(true, calm, CommitPressure::Normal, &gate, &wake, t0, &counters, |_, _| {
            called += 1;
            0
        });
        assert_eq!(called, 0);
        assert!(wake.load(Ordering::Relaxed));

        // First OverBudget tick increments both urgent counters and passes overshoot bytes.
        wake.store(false, Ordering::Relaxed);
        let mut seen = None;
        tick_step(true, over, CommitPressure::Normal, &gate, &wake, t0, &counters, |a, ob| {
            seen = Some((a, ob));
            64 * MB
        });
        assert_eq!(
            seen,
            Some((
                TrimActions {
                    vram_warm: false,
                    vram_high: false,
                    vram_urgent: true,
                    pc_warm: false,
                    pc_critical: false,
                },
                1048 * MB,
            ))
        );
        assert_eq!(
            counters.stats(),
            TrimStats {
                ticks: 1,
                urgent_runs: 1,
                over_budget_urgent: 1,
                reclaimed_bytes: 64 * MB,
            }
        );

        // Within 50 ms OverBudget cooldown without wake -> skipped.
        tick_step(
            true,
            over,
            CommitPressure::Normal,
            &gate,
            &wake,
            t0 + Duration::from_millis(25),
            &counters,
            |_, _| {
                called += 1;
                MB
            },
        );
        assert_eq!(called, 0);
        assert_eq!(counters.stats().urgent_runs, 1);

        // Explicit wake bypasses the 50 ms cooldown and clears `wake`.
        // Returning 0 reclaimed bytes engages the 500 ms idle OverBudget backoff.
        wake.store(true, Ordering::Relaxed);
        tick_step(
            true,
            over,
            CommitPressure::Normal,
            &gate,
            &wake,
            t0 + Duration::from_millis(30),
            &counters,
            |_, _| 0,
        );
        assert!(!wake.load(Ordering::Relaxed));
        assert_eq!(counters.stats().ticks, 2);
        assert_eq!(counters.stats().urgent_runs, 2);
        assert_eq!(counters.stats().over_budget_urgent, 2);

        // After a 0-reclaim OverBudget pass, +50 ms (t0+80ms) is throttled to avoid 20 Hz lock-walks.
        tick_step(
            true,
            over,
            CommitPressure::Normal,
            &gate,
            &wake,
            t0 + Duration::from_millis(80),
            &counters,
            |_, _| {
                called += 1;
                0
            },
        );
        assert_eq!(called, 0);
        assert_eq!(counters.stats().ticks, 2);

        // After the full 500 ms idle backoff (t0+530ms), fires again and resets to 50 ms when bytes are reclaimed.
        tick_step(
            true,
            over,
            CommitPressure::Normal,
            &gate,
            &wake,
            t0 + Duration::from_millis(530),
            &counters,
            |_, _| MB,
        );
        assert_eq!(counters.stats().ticks, 3);
        assert_eq!(counters.stats().urgent_runs, 3);
        assert_eq!(counters.stats().over_budget_urgent, 3);

        // Discrete GPU with green VRAM + Critical OS commit ticks after 50 ms (reclaimed > 0 reset idle backoff).
        let mut pc_seen = None;
        tick_step(
            true,
            calm,
            CommitPressure::Critical,
            &gate,
            &wake,
            t0 + Duration::from_millis(580),
            &counters,
            |a, ob| {
                pc_seen = Some((a, ob));
                0
            },
        );
        assert_eq!(
            pc_seen,
            Some((
                TrimActions {
                    vram_warm: false,
                    vram_high: false,
                    vram_urgent: false,
                    pc_warm: true,
                    pc_critical: true,
                },
                0,
            ))
        );
        assert_eq!(
            counters.stats(),
            TrimStats {
                ticks: 4,
                urgent_runs: 3,
                over_budget_urgent: 3,
                reclaimed_bytes: 65 * MB,
            }
        );

        // Simulate 2 explicit OOM `trim_urgent()` calls and verify summary formatting.
        counters.urgent_runs.fetch_add(2, Ordering::Relaxed);
        assert_eq!(
            format_summary_line(true, counters.stats()),
            "; vram trim (LARP_VRAM_TRIM=on): 4 ticks, 5 urgent (3 over-budget, 2 oom; 65 MB reclaimed)"
        );
        assert_eq!(
            format_summary_line(false, TrimStats { ticks: 0, urgent_runs: 0, over_budget_urgent: 0, reclaimed_bytes: 0 }),
            "; vram trim (LARP_VRAM_TRIM=off): 0 ticks, 0 urgent (0 over-budget, 0 oom; 0 MB reclaimed)"
        );
    }
}
