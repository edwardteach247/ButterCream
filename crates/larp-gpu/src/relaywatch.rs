//! Lock-free relay queue stall & latency tracker (`W13E-1`).
//!
//! Tracks submit -> relay -> land progression with relaxed atomic timestamps
//! so stalled command relays surface immediately with exact phase age and
//! backlog depth, without adding any mutexes to the submit/land hot path.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Default relay stall threshold in milliseconds.
pub const DEFAULT_STALL_MS: u64 = 5_000;

static EPOCH: OnceLock<Instant> = OnceLock::new();
static SUBMITTED_SEQ: AtomicU64 = AtomicU64::new(0);
static LANDED_SEQ: AtomicU64 = AtomicU64::new(0);
static LAST_SUBMIT_MS: AtomicU64 = AtomicU64::new(0);
static LAST_LAND_MS: AtomicU64 = AtomicU64::new(0);
static MAX_BACKLOG: AtomicU64 = AtomicU64::new(0);

#[inline]
fn now_ms() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Snapshot of relay health.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelayStatus {
    pub submitted: u64,
    pub landed: u64,
    pub backlog: u64,
    pub max_backlog: u64,
    pub stalled_ms: u64,
    pub stalled: bool,
}

/// Marks a batch handed off to the relay worker.
#[inline]
pub fn note_submit() {
    let sub = SUBMITTED_SEQ.fetch_add(1, Relaxed) + 1;
    let landed = LANDED_SEQ.load(Relaxed);
    let backlog = sub.saturating_sub(landed);
    LAST_SUBMIT_MS.store(now_ms().max(1), Relaxed);
    let mut prev = MAX_BACKLOG.load(Relaxed);
    while backlog > prev {
        match MAX_BACKLOG.compare_exchange_weak(prev, backlog, Relaxed, Relaxed) {
            Ok(_) => break,
            Err(actual) => prev = actual,
        }
    }
}

/// Marks a batch landed on the host D3D12 queue.
#[inline]
pub fn note_land() {
    LANDED_SEQ.fetch_add(1, Relaxed);
    LAST_LAND_MS.store(now_ms().max(1), Relaxed);
}

/// Pure stall evaluator suitable for deterministic testing.
#[inline]
pub const fn evaluate(
    submitted: u64,
    landed: u64,
    max_backlog: u64,
    last_submit_ms: u64,
    last_land_ms: u64,
    now_ms: u64,
    threshold_ms: u64,
) -> RelayStatus {
    let backlog = submitted.saturating_sub(landed);
    let ref_ms = if last_land_ms > 0 { last_land_ms } else { last_submit_ms };
    let stalled_ms = if backlog > 0 && ref_ms > 0 {
        now_ms.saturating_sub(ref_ms)
    } else {
        0
    };
    RelayStatus {
        submitted,
        landed,
        backlog,
        max_backlog,
        stalled_ms,
        stalled: backlog > 0 && stalled_ms >= threshold_ms,
    }
}

/// Reads the current lock-free relay status.
pub fn status(threshold_ms: u64) -> RelayStatus {
    evaluate(
        SUBMITTED_SEQ.load(Relaxed),
        LANDED_SEQ.load(Relaxed),
        MAX_BACKLOG.load(Relaxed),
        LAST_SUBMIT_MS.load(Relaxed),
        LAST_LAND_MS.load(Relaxed),
        now_ms(),
        threshold_ms,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_stalled_backlog_and_clears_when_landed() {
        let idle = evaluate(10, 10, 4, 1_000, 1_000, 20_000, DEFAULT_STALL_MS);
        assert!(!idle.stalled);
        assert_eq!(idle.backlog, 0);
        assert_eq!(idle.stalled_ms, 0);

        let busy = evaluate(12, 10, 4, 1_000, 1_000, 3_500, DEFAULT_STALL_MS);
        assert!(!busy.stalled);
        assert_eq!(busy.backlog, 2);
        assert_eq!(busy.stalled_ms, 2_500);

        let stuck = evaluate(12, 10, 4, 1_000, 1_000, 6_500, DEFAULT_STALL_MS);
        assert!(stuck.stalled);
        assert_eq!(stuck.backlog, 2);
        assert_eq!(stuck.stalled_ms, 5_500);
    }

    #[test]
    fn first_batch_uses_submit_timestamp_before_any_land() {
        let first = evaluate(1, 0, 1, 2_000, 0, 7_000, DEFAULT_STALL_MS);
        assert!(first.stalled);
        assert_eq!(first.stalled_ms, 5_000);
    }
}
