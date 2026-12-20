//! Lock-free card-wait recorder and 5-second periodic summary dump (`W13E-1`).
//!
//! Zero overhead when disabled (`LARP_CARD_WAITS=1` enables). Wait sites call
//! [`record`] with elapsed microseconds and a short static site label; every
//! 5 seconds a background reader or explicit [`maybe_dump`] formats a compact
//! lock-free snapshot without blocking the submit or render threads.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{OnceLock};
use std::time::Instant;

/// Maximum tracked distinct wait sites (fixed array, zero allocation on hot path).
pub const MAX_SITES: usize = 32;
/// Dump interval in milliseconds (5 s).
pub const DUMP_INTERVAL_MS: u64 = 5_000;

struct SiteSlot {
    label: AtomicUsize,
    count: AtomicU64,
    total_us: AtomicU64,
    max_us: AtomicU64,
}

impl SiteSlot {
    const fn new() -> Self {
        Self {
            label: AtomicUsize::new(0),
            count: AtomicU64::new(0),
            total_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
        }
    }
}

static SITES: [SiteSlot; MAX_SITES] = [const { SiteSlot::new() }; MAX_SITES];
static LABELS: [&'static str; MAX_SITES] = [
    "fence:drain",
    "fence:submit",
    "fence:present",
    "fence:copyback",
    "fence:rt",
    "fence:readback",
    "fence:resize",
    "fence:shutdown",
    "queue:graphics",
    "queue:compute",
    "queue:copy",
    "swapchain:acquire",
    "swapchain:present",
    "pipeline:wait",
    "residency:evict",
    "residency:make",
    "site16",
    "site17",
    "site18",
    "site19",
    "site20",
    "site21",
    "site22",
    "site23",
    "site24",
    "site25",
    "site26",
    "site27",
    "site28",
    "site29",
    "site30",
    "site31",
];

static ENABLED: OnceLock<bool> = OnceLock::new();
static EPOCH: OnceLock<Instant> = OnceLock::new();
static LAST_DUMP_MS: AtomicU64 = AtomicU64::new(0);
static OPEN_WAITS: AtomicU64 = AtomicU64::new(0);
static DUMPING: AtomicBool = AtomicBool::new(false);

fn parse_enabled(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

#[inline]
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| parse_enabled(std::env::var("LARP_CARD_WAITS").ok().as_deref()))
}

#[inline]
fn now_ms() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Snapshot row for one wait site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SiteSnapshot {
    pub site: &'static str,
    pub count: u64,
    pub total_us: u64,
    pub max_us: u64,
}

/// RAII scope guard tracking an open card wait; zero-cost when disabled.
pub struct WaitGuard {
    site: usize,
    start: Option<Instant>,
}

impl WaitGuard {
    #[inline]
    pub fn enter(site: usize) -> Self {
        if !enabled() {
            return Self { site, start: None };
        }
        OPEN_WAITS.fetch_add(1, Relaxed);
        Self {
            site: site.min(MAX_SITES - 1),
            start: Some(Instant::now()),
        }
    }
}

impl Drop for WaitGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(start) = self.start {
            OPEN_WAITS.fetch_sub(1, Relaxed);
            record_slot(self.site, start.elapsed().as_micros() as u64);
        }
    }
}

/// Lock-free recording of one elapsed wait into fixed slot `site`.
#[inline]
pub fn record(site: usize, elapsed_us: u64) {
    if !enabled() {
        return;
    }
    record_slot(site.min(MAX_SITES - 1), elapsed_us);
}

#[inline]
fn record_slot(site: usize, elapsed_us: u64) {
    let slot = &SITES[site];
    slot.label.store(site + 1, Relaxed);
    slot.count.fetch_add(1, Relaxed);
    slot.total_us.fetch_add(elapsed_us, Relaxed);
    let mut prev = slot.max_us.load(Relaxed);
    while elapsed_us > prev {
        match slot.max_us.compare_exchange_weak(prev, elapsed_us, Relaxed, Relaxed) {
            Ok(_) => break,
            Err(actual) => prev = actual,
        }
    }
}

/// Drains all slots into a sorted snapshot (highest total wait first).
pub fn drain_snapshot() -> Vec<SiteSnapshot> {
    let mut out = Vec::new();
    for (idx, slot) in SITES.iter().enumerate() {
        let count = slot.count.swap(0, Relaxed);
        if count == 0 {
            continue;
        }
        let total_us = slot.total_us.swap(0, Relaxed);
        let max_us = slot.max_us.swap(0, Relaxed);
        out.push(SiteSnapshot {
            site: LABELS[idx],
            count,
            total_us,
            max_us,
        });
    }
    out.sort_by_key(|row| std::cmp::Reverse(row.total_us));
    out
}

/// Formats a compact single-line summary for a 5-second dump.
pub fn format_summary(rows: &[SiteSnapshot], open_now: u64) -> Option<String> {
    if rows.is_empty() && open_now == 0 {
        return None;
    }
    let mut parts = Vec::with_capacity(rows.len().min(8));
    for r in rows.iter().take(8) {
        parts.push(format!(
            "{}={}x/{:.1}ms(max {:.1}ms)",
            r.site,
            r.count,
            r.total_us as f64 / 1000.0,
            r.max_us as f64 / 1000.0
        ));
    }
    Some(format!("card_waits(open={open_now}): {}", parts.join(", ")))
}

/// Emits a 5-second lock-free dump to tracing when enabled and due.
pub fn maybe_dump() {
    if !enabled() {
        return;
    }
    let now = now_ms();
    let prev = LAST_DUMP_MS.load(Relaxed);
    if now.saturating_sub(prev) < DUMP_INTERVAL_MS {
        return;
    }
    if DUMPING.swap(true, Relaxed) {
        return;
    }
    if LAST_DUMP_MS
        .compare_exchange(prev, now, Relaxed, Relaxed)
        .is_ok()
    {
        let rows = drain_snapshot();
        if let Some(line) = format_summary(&rows, OPEN_WAITS.load(Relaxed)) {
            tracing::info!(target: "larp_gpu::card_waits", "{line}");
        }
    }
    DUMPING.store(false, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_enable_switch_strictly() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("0")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some(" ON ")));
    }

    #[test]
    fn lock_free_slot_accumulates_sorts_and_drains() {
        let _ = drain_snapshot();
        record_slot(0, 1_500);
        record_slot(0, 4_000);
        record_slot(2, 12_000);
        let rows = drain_snapshot();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].site, "fence:present");
        assert_eq!(rows[0].count, 1);
        assert_eq!(rows[0].total_us, 12_000);
        assert_eq!(rows[1].site, "fence:drain");
        assert_eq!(rows[1].count, 2);
        assert_eq!(rows[1].total_us, 5_500);
        assert_eq!(rows[1].max_us, 4_000);
        let summary = format_summary(&rows, 1).unwrap();
        assert!(summary.contains("open=1"));
        assert!(summary.contains("fence:present=1x/12.0ms"));
        assert!(drain_snapshot().is_empty());
    }
}
