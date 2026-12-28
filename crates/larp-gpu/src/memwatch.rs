//! Release-safe periodic memory watch & leak slope tracker (`W13E-2`).
//!
//! Adapted for ButterCream's existing memory APIs (`cardmem::cached_figures`,
//! `hostmem::now`, `texheap::empty_bytes`, `heaps::trim_empty_over_budget`):
//! never locks render hot paths, never alters frame pacing, and exposes a
//! compact [`summary`] string for exit and crash logs. Disable via
//! `LARP_MEM_WATCH=0`.

use std::collections::VecDeque;
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use crate::hostmem::{POOLS, Place};

/// Seconds between samples.
const PERIOD_S: u64 = 60;
/// Samples kept (1 hour).
const MAX_SAMPLES: usize = 60;
/// Slope window (30 minutes; avoids cache-warmup false alarms).
const WINDOW_S: u64 = 1800;
/// Warmup period ignored by leak warnings.
const SETTLE_S: u64 = 600;
/// Default leak slope warning threshold (MB/min).
const DEFAULT_WARN_MB_MIN: f64 = 20.0;
/// Default category growth threshold within [`WINDOW_S`] (1 GiB).
const WARN_CATEGORY_BYTES: u64 = 1 << 30;

/// One lock-free memory snapshot.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub at_s: u64,
    pub card_budget: u64,
    pub card_used: u64,
    pub tracked_card: u64,
    pub texheap_empty: u64,
    pub pools_card: [u64; POOLS.len()],
}

/// Fires once when a value passes its limit; re-arms below half the limit.
#[derive(Clone, Copy, Debug, Default)]
struct Latch(bool);

impl Latch {
    fn passes(&mut self, value: f64, limit: f64) -> bool {
        if self.0 {
            self.0 = value >= limit * 0.5;
            false
        } else {
            self.0 = value > limit;
            self.0
        }
    }
}

/// Least-squares slope of `(seconds, bytes)` points in MiB/min.
pub fn slope_mib_per_min(points: &[(u64, u64)]) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p.0 as f64).sum::<f64>() / n;
    let my = points.iter().map(|p| p.1 as f64).sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for &(x, y) in points {
        let dx = x as f64 - mx;
        sxy += dx * (y as f64 - my);
        sxx += dx * dx;
    }
    if sxx == 0.0 {
        0.0
    } else {
        sxy / sxx * 60.0 / f64::from(1 << 20)
    }
}

/// Whole percent of `part` in `whole`, or 0 when `whole == 0`.
pub const fn pct(part: u64, whole: u64) -> u64 {
    if whole == 0 {
        0
    } else {
        (part as u128 * 100 / whole as u128) as u64
    }
}

struct State {
    ring: VecDeque<Sample>,
    warn_mb_min: f64,
    card_latch: Latch,
    pool_latches: [Latch; POOLS.len()],
    trims: u64,
}

impl State {
    fn new(warn_mb_min: f64) -> Self {
        Self {
            ring: VecDeque::with_capacity(MAX_SAMPLES),
            warn_mb_min,
            card_latch: Latch::default(),
            pool_latches: [Latch::default(); POOLS.len()],
            trims: 0,
        }
    }

    fn ingest(&mut self, sample: Sample) -> (Option<String>, bool) {
        if self.ring.len() == MAX_SAMPLES {
            self.ring.pop_front();
        }
        self.ring.push_back(sample);

        let window: Vec<Sample> = self
            .ring
            .iter()
            .filter(|s| s.at_s >= SETTLE_S && s.at_s >= sample.at_s.saturating_sub(WINDOW_S))
            .copied()
            .collect();
        let mut warning = None;
        if sample.at_s >= SETTLE_S && window.len() >= 2 {
            let pts: Vec<(u64, u64)> = window.iter().map(|s| (s.at_s, s.card_used)).collect();
            let slope = slope_mib_per_min(&pts);
            if self.card_latch.passes(slope, self.warn_mb_min) {
                warning = Some(format!(
                    "memwatch: VRAM usage rising at {slope:.1} MiB/min ({} MiB / {} MiB, {}%)",
                    sample.card_used >> 20,
                    sample.card_budget >> 20,
                    pct(sample.card_used, sample.card_budget),
                ));
            } else if let Some(first) = window.first() {
                for (i, pool) in POOLS.iter().enumerate() {
                    let delta = sample.pools_card[i].saturating_sub(first.pools_card[i]);
                    if self.pool_latches[i].passes(delta as f64, WARN_CATEGORY_BYTES as f64) {
                        warning = Some(format!(
                            "memwatch: pool '{}' grew +{} MiB over {} s",
                            pool.name(),
                            delta >> 20,
                            sample.at_s.saturating_sub(first.at_s),
                        ));
                        break;
                    }
                }
            }
        }
        let need_trim = sample.card_budget > 0 && sample.card_used > sample.card_budget;
        (warning, need_trim)
    }

    fn format_summary(&self) -> Option<String> {
        let last = self.ring.back()?;
        let min_s = last.at_s.saturating_sub(WINDOW_S);
        let mut pts: Vec<(u64, u64)> = self
            .ring
            .iter()
            .filter(|s| s.at_s >= SETTLE_S && s.at_s >= min_s)
            .map(|s| (s.at_s, s.card_used))
            .collect();
        if pts.is_empty() {
            pts = self
                .ring
                .iter()
                .filter(|s| s.at_s >= min_s)
                .map(|s| (s.at_s, s.card_used))
                .collect();
        }
        Some(format!(
            "memwatch: vram={} / {} MiB ({}%), tracked={} MiB, texheap_empty={} MiB, slope={:.1} MiB/min, trims={}",
            last.card_used >> 20,
            last.card_budget >> 20,
            pct(last.card_used, last.card_budget),
            last.tracked_card >> 20,
            last.texheap_empty >> 20,
            slope_mib_per_min(&pts),
            self.trims,
        ))
    }
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();

fn enabled() -> bool {
    !matches!(
        std::env::var("LARP_MEM_WATCH")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "off" | "false")
    )
}

fn warn_limit_mb_min() -> f64 {
    std::env::var("LARP_MEM_WATCH_WARN_MB_MIN")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_WARN_MB_MIN)
}

fn take_sample(start: Instant) -> Sample {
    let figs = crate::cardmem::cached_figures();
    let acct = crate::hostmem::now();
    let mut pools_card = [0u64; POOLS.len()];
    for (i, pool) in POOLS.iter().enumerate() {
        pools_card[i] = acct.card_bytes(*pool);
    }
    Sample {
        at_s: start.elapsed().as_secs(),
        card_budget: figs.map_or(0, |f| f.budget),
        card_used: figs.map_or(0, |f| f.used),
        tracked_card: acct.total(Place::Card),
        texheap_empty: crate::texheap::empty_bytes(),
        pools_card,
    }
}

/// Starts the low-priority background memory watcher once per process.
pub fn start() {
    if !enabled() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let state = STATE.get_or_init(|| Mutex::new(State::new(warn_limit_mb_min())));
        let _ = std::thread::Builder::new()
            .name("larp-memwatch".into())
            .spawn(move || {
                let start = Instant::now();
                loop {
                    std::thread::sleep(Duration::from_secs(PERIOD_S));
                    let sample = take_sample(start);
                    let (warn, need_trim) = {
                        let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
                        let out = g.ingest(sample);
                        if out.1 {
                            g.trims += 1;
                        }
                        out
                    };
                    if let Some(msg) = warn {
                        tracing::warn!(target: "larp_gpu::memwatch", "{msg}");
                    }
                    if need_trim {
                        let (count, freed) = crate::heaps::trim_empty_over_budget();
                        if count > 0 {
                            tracing::info!(
                                target: "larp_gpu::memwatch",
                                count,
                                freed_mib = freed >> 20,
                                "memwatch: VRAM over budget; released {count} empty heaps ({} MiB)",
                                freed >> 20
                            );
                        }
                    }
                }
            });
    });
}

/// Compact one-line summary for exit logs and crash bundles.
pub fn summary() -> Option<String> {
    STATE
        .get()
        .and_then(|s| s.lock().unwrap_or_else(|e| e.into_inner()).format_summary())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_and_latch_detect_sustained_growth_and_rearm() {
        // +30 MiB/min across 10 minutes
        let pts: Vec<(u64, u64)> = (0..=10)
            .map(|m| (m * 60, (1024 + m * 30) << 20))
            .collect();
        let s = slope_mib_per_min(&pts);
        assert!((s - 30.0).abs() < 0.01, "got {s}");

        let mut latch = Latch::default();
        assert!(latch.passes(25.0, 20.0));
        assert!(!latch.passes(22.0, 20.0));
        assert!(!latch.passes(15.0, 20.0)); // still above half (10.0)
        assert!(!latch.passes(9.0, 20.0)); // re-armed
        assert!(latch.passes(25.0, 20.0));
    }

    #[test]
    fn ingest_warns_after_settle_and_requests_trim_over_budget() {
        let mut st = State::new(20.0);
        for m in 0..=15u64 {
            let sample = Sample {
                at_s: m * 60,
                card_budget: 8000 << 20,
                card_used: (6000 + m * 25) << 20,
                tracked_card: 5000 << 20,
                texheap_empty: 128 << 20,
                pools_card: [0; POOLS.len()],
            };
            let (warn, trim) = st.ingest(sample);
            assert!(!trim);
            if m <= 10 {
                assert!(warn.is_none(), "expected no warning before settled baseline (m={m})");
            } else if m == 11 {
                assert!(warn.is_some(), "expected warning on first interval after SETTLE_S");
            }
        }
        let over = Sample {
            at_s: 16 * 60,
            card_budget: 8000 << 20,
            card_used: 8100 << 20,
            ..Sample::default()
        };
        assert!(st.ingest(over).1);
        assert!(st.format_summary().unwrap().contains("vram=8100 / 8000 MiB"));
    }

    #[test]
    fn boot_ramp_before_settle_does_not_warn() {
        let mut st = State::new(20.0);
        for m in 0..=15u64 {
            let used_mib = if m == 0 {
                0
            } else if m <= 5 {
                m * 1217 / 5
            } else {
                1217
            };
            let mut pools_card = [0; POOLS.len()];
            pools_card[0] = used_mib << 20;
            let sample = Sample {
                at_s: m * 60,
                card_budget: 8000 << 20,
                card_used: used_mib << 20,
                tracked_card: used_mib << 20,
                texheap_empty: 0,
                pools_card,
            };
            let (warn, trim) = st.ingest(sample);
            assert!(!trim);
            assert!(
                warn.is_none(),
                "unexpected warning after boot ramp at m={m} ({}s): {warn:?}",
                sample.at_s
            );
        }
        let summary = st.format_summary().unwrap();
        assert!(
            summary.contains("slope=0.0 MiB/min"),
            "expected flat settled slope in summary: {summary}"
        );
    }
}
