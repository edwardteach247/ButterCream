//! Clean-room ButterCreme-native VRAM & commit-pressure cache trimmer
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
//!   drains empty spare texture heaps, empty buffer heaps, RT pools, kept mips
//!   (`try_lock`), idle upload pools, and owned slabs.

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
const OVER_BUDGET_INTERVAL: Duration = Duration::from_millis(100);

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

/// Pure pressure band classifier for unit-testable threshold behavior.
pub(crate) fn classify(snap: super::Snapshot, commit: CommitPressure) -> Band {
    let f = snap.local;
    if commit >= CommitPressure::Critical || f.over_budget() {
        return Band::OverBudget;
    }
    if f.budget == 0 {
        return if commit >= CommitPressure::Tight { Band::Warm } else { Band::Calm };
    }
    let target = f.target();
    if f.used > target || snap.spill_pressure() {
        return Band::High;
    }
    if commit >= CommitPressure::Tight || f.used > target.saturating_sub(WARM_MARGIN) {
        return Band::Warm;
    }
    Band::Calm
}

struct Gate {
    last_band: Band,
    last_run: Option<Instant>,
}

impl Gate {
    const fn new() -> Self {
        Self {
            last_band: Band::Calm,
            last_run: None,
        }
    }

    fn should_run(&mut self, band: Band, now: Instant, woken: bool) -> bool {
        let Some(interval) = band.interval() else {
            self.last_band = Band::Calm;
            return false;
        };
        let escalated = band > self.last_band;
        let elapsed_ok = self.last_run.is_none_or(|t| now.saturating_duration_since(t) >= interval);
        if woken || escalated || elapsed_ok {
            self.last_band = band;
            self.last_run = Some(now);
            true
        } else {
            false
        }
    }
}

static GATE: Mutex<Gate> = Mutex::new(Gate::new());
static WAKE: AtomicBool = AtomicBool::new(false);
static TICKS: AtomicU64 = AtomicU64::new(0);
static URGENT_RUNS: AtomicU64 = AtomicU64::new(0);
static RECLAIMED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Requests that the next trim check bypass rate limiting immediately.
pub(crate) fn wake() {
    WAKE.store(true, Ordering::Release);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrimStats {
    pub(crate) ticks: u64,
    pub(crate) urgent_runs: u64,
    pub(crate) reclaimed_bytes: u64,
}

pub(crate) fn stats() -> TrimStats {
    TrimStats {
        ticks: TICKS.load(Ordering::Relaxed),
        urgent_runs: URGENT_RUNS.load(Ordering::Relaxed),
        reclaimed_bytes: RECLAIMED_BYTES.load(Ordering::Relaxed),
    }
}

/// Periodic non-blocking trim hook invoked from [`super::look`] strictly
/// outside `LOOK`'s mutex. Zero-work in [`Band::Calm`].
pub(crate) fn tick(snap: super::Snapshot) {
    if !enabled() {
        return;
    }
    let commit = crate::commit_pressure::current();
    let band = classify(snap, commit);
    if band == Band::Calm {
        return;
    }
    let woken = WAKE.swap(false, Ordering::AcqRel);
    let run = {
        let Ok(mut gate) = GATE.try_lock() else { return };
        gate.should_run(band, Instant::now(), woken)
    };
    if !run {
        return;
    }
    TICKS.fetch_add(1, Ordering::Relaxed);
    match band {
        Band::Calm => {}
        Band::Warm => {
            crate::texheap::maybe_trim_to_adaptive();
            crate::heaps::trim_idle(crate::host::now_ms());
        }
        Band::High => {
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
        }
        Band::OverBudget => {
            let reclaimed = run_urgent_pass();
            RECLAIMED_BYTES.fetch_add(reclaimed, Ordering::Relaxed);
        }
    }
}

fn run_urgent_pass() -> u64 {
    let mut reclaimed = 0u64;
    reclaimed = reclaimed.saturating_add(crate::texheap::drain_spares_now(0));
    reclaimed = reclaimed.saturating_add(crate::texheap::drain_empty_blocks_now(0));
    reclaimed = reclaimed.saturating_add(crate::heaps::drain_empty_heaps_now(true));
    reclaimed = reclaimed.saturating_add(crate::rt::trim_pools());
    crate::mips::trim_kept_try(CommitPressure::Critical);
    crate::host::trim_upload_pool_idle();
    crate::ownedslab::sweep();
    reclaimed
}

/// Synchronous urgent trim pass called on D3D12 / OS commit OOM refusals
/// ([`super::commit::reclaim_emergency`]). Always deadlock-safe (every callee
/// uses `try_lock` or leaf locks and drops COM handles outside locks).
pub(crate) fn trim_urgent() -> u64 {
    URGENT_RUNS.fetch_add(1, Ordering::Relaxed);
    WAKE.store(false, Ordering::Release);
    let reclaimed = run_urgent_pass();
    RECLAIMED_BYTES.fetch_add(reclaimed, Ordering::Relaxed);
    reclaimed
}

/// Compact summary appended to `cardmem::line()`.
pub(crate) fn summary_line() -> String {
    let s = stats();
    format!(
        "; vram trim (LARP_VRAM_TRIM={}): {} ticks, {} urgent ({} MB reclaimed)",
        if enabled() { "on" } else { "off" },
        s.ticks,
        s.urgent_runs,
        s.reclaimed_bytes >> 20,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{Figures, Snapshot};

    const GB: u64 = 1 << 30;
    const MB: u64 = 1 << 20;

    fn snap(budget: u64, used: u64, non_local_tight: bool) -> Snapshot {
        let nl_budget = if non_local_tight { 16 * GB } else { 0 };
        let nl_used = if non_local_tight { 16 * GB } else { 0 };
        Snapshot::from_parts(Figures { budget, system: budget, used }, nl_budget, nl_used, Some(false))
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
        // Tight OS commit elevates even calm VRAM to Warm.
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
}
