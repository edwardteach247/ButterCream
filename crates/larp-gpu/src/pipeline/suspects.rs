//! Clean-room `device_removed` PSO suspect quarantine (`Q-2.2`, inspired by
//! `87-lnx-xsp 7065ae2`, clean-room implementation — zero copied code).
//!
//! Records timestamps when host pipelines finish compiling and when a
//! `DXGI_ERROR_DEVICE_REMOVED` / `DEVICE_HUNG` occurs. Pipelines compiled within
//! the asymmetric `[crash - 3 min, crash + 2 min]` window around a device loss
//! are tagged as suspects for diagnostics / optional quarantine so repeated TDRs
//! during shader compilation can be narrowed down without deleting valid blobs.
//!
//! Coordinator stitch hooks in `pipeline/make.rs` / `host.rs`:
//! - Call `crate::pipeline::host::suspects::note_compiled(key, unix_secs)` after host PSO creation.
//! - Call `crate::pipeline::host::suspects::collect_suspects(crash_unix_secs)` on device-removed.

#![cfg_attr(not(test), allow(dead_code))] // Coordinator stitch hooks for `pipeline/make.rs` & `host.rs` (`Q-2.2`).

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

/// Seconds before a `device_removed` timestamp included in the suspect window (`-3 min`).
pub(crate) const WINDOW_BEFORE_SECS: u64 = 180;
/// Seconds after a `device_removed` timestamp included in the suspect window (`+2 min`).
pub(crate) const WINDOW_AFTER_SECS: u64 = 120;
/// Maximum retained compile history entries (FIFO bounded ring).
const MAX_HISTORY: usize = 2048;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompiledEvent {
    pub(crate) key: String,
    pub(crate) at_unix_secs: u64,
}

static HISTORY: OnceLock<Mutex<VecDeque<CompiledEvent>>> = OnceLock::new();

fn history() -> &'static Mutex<VecDeque<CompiledEvent>> {
    HISTORY.get_or_init(|| Mutex::new(VecDeque::new()))
}

/// Returns whether `compiled_at` falls inside `[crash_at - 3m, crash_at + 2m]`.
#[inline]
pub(crate) fn in_suspect_window(compiled_at: u64, crash_at: u64) -> bool {
    let start = crash_at.saturating_sub(WINDOW_BEFORE_SECS);
    let end = crash_at.saturating_add(WINDOW_AFTER_SECS);
    compiled_at >= start && compiled_at <= end
}

/// Filters `events` for unique pipeline keys falling inside `[crash_at - 3m, crash_at + 2m]`.
pub(crate) fn filter_suspects<'a>(
    events: impl IntoIterator<Item = &'a CompiledEvent>,
    crash_at: u64,
) -> Vec<String> {
    let mut out = Vec::new();
    for ev in events {
        if in_suspect_window(ev.at_unix_secs, crash_at) && !out.contains(&ev.key) {
            out.push(ev.key.clone());
        }
    }
    out
}

/// Records a newly created pipeline key with its Unix timestamp in seconds.
pub(crate) fn note_compiled(key: String, at_unix_secs: u64) {
    let mut h = history().lock().unwrap_or_else(|e| e.into_inner());
    if h.len() >= MAX_HISTORY {
        h.pop_front();
    }
    h.push_back(CompiledEvent { key, at_unix_secs });
}

/// Collects all recorded suspect pipeline keys inside `[crash_at - 3m, crash_at + 2m]`.
#[allow(dead_code)] // Coordinator stitch target from `host.rs` device-removed reporting.
pub(crate) fn collect_suspects(crash_at: u64) -> Vec<String> {
    let h = history().lock().unwrap_or_else(|e| e.into_inner());
    filter_suspects(h.iter(), crash_at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suspect_window_matches_minus_3m_plus_2m_and_dedups() {
        let crash = 1_000_000u64;
        assert!(!in_suspect_window(crash - 181, crash));
        assert!(in_suspect_window(crash - 180, crash));
        assert!(in_suspect_window(crash, crash));
        assert!(in_suspect_window(crash + 120, crash));
        assert!(!in_suspect_window(crash + 121, crash));

        let events = [
            CompiledEvent { key: "too_early".into(), at_unix_secs: crash - 181 },
            CompiledEvent { key: "edge_lo".into(), at_unix_secs: crash - 180 },
            CompiledEvent { key: "mid".into(), at_unix_secs: crash - 5 },
            CompiledEvent { key: "mid".into(), at_unix_secs: crash + 10 },
            CompiledEvent { key: "edge_hi".into(), at_unix_secs: crash + 120 },
            CompiledEvent { key: "too_late".into(), at_unix_secs: crash + 121 },
        ];
        assert_eq!(
            filter_suspects(&events, crash),
            vec!["edge_lo", "mid", "edge_hi"]
        );
    }
}
