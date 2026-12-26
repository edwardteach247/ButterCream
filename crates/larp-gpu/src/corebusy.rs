//! Title-vs-background CPU core-% attribution, accepted-present F9 counting,
//! and non-repeating dismissed compact warning tracker (`NS3-6.1`, clean-room).
//!
//! Mounted from `overlay.rs` via `#[path = "corebusy.rs"] pub mod corebusy;`.
//! Zero lock contention on frame-present hot paths: accepted-present counting is
//! a single relaxed atomic increment.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// Accepted swapchain presents counted separately from skipped/dropped frames.
static ACCEPTED_PRESENTS: AtomicU64 = AtomicU64::new(0);
/// Most recent packed `(title_pct_x10 << 32) | bg_pct_x10` core utilization sample.
static CORE_SPLIT_PACKED: AtomicU64 = AtomicU64::new(0);

/// Split between title-thread CPU utilization and background-worker CPU utilization
/// expressed as percentages of total logical cores (`0.0..=100.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoreSplit {
    pub title_pct: f32,
    pub bg_pct: f32,
}

impl CoreSplit {
    /// Computes normalized title-vs-background percentages from 100 ns CPU deltas
    /// over `wall_100ns` across `logical_cores`.
    pub fn from_deltas(
        title_cpu_100ns: u64,
        bg_cpu_100ns: u64,
        wall_100ns: f64,
        logical_cores: usize,
    ) -> Option<Self> {
        if !wall_100ns.is_finite() || wall_100ns <= 0.0 || logical_cores == 0 {
            return None;
        }
        let denom = wall_100ns * logical_cores as f64;
        let title_pct = ((title_cpu_100ns as f64 / denom) * 100.0).clamp(0.0, 100.0) as f32;
        let bg_pct = ((bg_cpu_100ns as f64 / denom) * 100.0).clamp(0.0, 100.0) as f32;
        Some(Self { title_pct, bg_pct })
    }

    /// Formats a compact F9 summary label (e.g. `"T 24% / BG 6%"`).
    pub fn format_short(self) -> String {
        format!("T {:.0}% / BG {:.0}%", self.title_pct, self.bg_pct)
    }
}

/// Classifies a thread label as belonging to background workers/compilers vs title/render work.
pub fn is_background_thread(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.contains("precompile")
        || lower.contains("worker")
        || lower.contains("bgidle")
        || lower.contains("shader")
        || lower.contains("compile")
        || lower.contains("dstorage")
        || lower.contains("f9-threads")
        || lower.contains("perf-panel")
        || lower.contains("csv")
        || lower.contains("hitch-watch")
}

/// Stores the latest title-vs-background core-% split lock-free.
pub fn record_core_split(split: CoreSplit) {
    let t10 = (split.title_pct.clamp(0.0, 100.0) * 10.0).round() as u64;
    let b10 = (split.bg_pct.clamp(0.0, 100.0) * 10.0).round() as u64;
    CORE_SPLIT_PACKED.store((t10 << 32) | (b10 & 0xFFFF_FFFF), Ordering::Relaxed);
}

/// Reads the latest title-vs-background core-% split if at least one sample has been recorded.
pub fn core_split() -> Option<CoreSplit> {
    let packed = CORE_SPLIT_PACKED.load(Ordering::Relaxed);
    if packed == 0 {
        return None;
    }
    Some(CoreSplit {
        title_pct: (packed >> 32) as f32 / 10.0,
        bg_pct: (packed & 0xFFFF_FFFF) as f32 / 10.0,
    })
}

/// Aggregates a slice of `(thread_name, per_core_percent)` entries into a [`CoreSplit`]
/// normalized by `logical_cores` and publishes it for the F9 overlay.
pub fn publish_thread_samples<'a>(
    samples: impl IntoIterator<Item = (&'a str, f32)>,
    logical_cores: usize,
) -> Option<CoreSplit> {
    if logical_cores == 0 {
        return None;
    }
    let mut title_sum = 0.0f64;
    let mut bg_sum = 0.0f64;
    let mut any = false;
    for (name, pct) in samples {
        if !pct.is_finite() || pct < 0.0 {
            continue;
        }
        any = true;
        if is_background_thread(name) {
            bg_sum += f64::from(pct);
        } else {
            title_sum += f64::from(pct);
        }
    }
    if !any {
        return None;
    }
    let denom = logical_cores as f64;
    let split = CoreSplit {
        title_pct: (title_sum / denom).clamp(0.0, 100.0) as f32,
        bg_pct: (bg_sum / denom).clamp(0.0, 100.0) as f32,
    };
    record_core_split(split);
    Some(split)
}

/// Increments the accepted-present counter reported by F9 (call once per accepted swapchain present).
#[inline]
pub fn record_accepted_present() {
    ACCEPTED_PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// Returns total accepted swapchain presents recorded so far.
#[inline]
pub fn accepted_presents() -> u64 {
    ACCEPTED_PRESENTS.load(Ordering::Relaxed)
}

/// Tracks compact F9 warning keys dismissed by the user so they never re-appear repeatedly
/// for the same condition during a session.
#[derive(Default)]
pub struct CompactWarnTracker {
    dismissed: HashSet<String>,
    active_key: Option<String>,
}

impl CompactWarnTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Offers a warning `key`; returns `true` only if it has not already been dismissed.
    pub fn show(&mut self, key: &str) -> bool {
        if self.dismissed.contains(key) {
            return false;
        }
        self.active_key = Some(key.to_owned());
        true
    }

    /// Dismisses the currently active warning (if any) permanently for this session.
    pub fn dismiss_active(&mut self) -> Option<String> {
        let key = self.active_key.take()?;
        self.dismissed.insert(key.clone());
        Some(key)
    }

    /// Dismisses a specific warning `key` permanently for this session.
    #[allow(dead_code)]
    pub fn dismiss_key(&mut self, key: &str) {
        self.dismissed.insert(key.to_owned());
        if self.active_key.as_deref() == Some(key) {
            self.active_key = None;
        }
    }

    /// Returns the currently visible non-dismissed warning key, if any.
    pub fn active(&self) -> Option<&str> {
        self.active_key.as_deref()
    }

    /// Clears all dismissed keys (e.g. when resetting diagnostics).
    #[allow(dead_code)]
    pub fn clear(&mut self) {
        self.dismissed.clear();
        self.active_key = None;
    }
}

static COMPACT_WARN: Mutex<Option<CompactWarnTracker>> = Mutex::new(None);

fn with_tracker<R>(f: impl FnOnce(&mut CompactWarnTracker) -> R) -> R {
    let mut guard = COMPACT_WARN.lock().unwrap_or_else(PoisonError::into_inner);
    f(guard.get_or_insert_with(CompactWarnTracker::new))
}

/// Requests displaying a compact F9 warning for `key`; returns `false` if already dismissed.
pub fn request_compact_warn(key: &str) -> bool {
    with_tracker(|t| t.show(key))
}

/// Dismisses the active compact F9 warning so it does not repeat.
#[allow(dead_code)]
pub fn dismiss_compact_warn() -> Option<String> {
    with_tracker(CompactWarnTracker::dismiss_active)
}

/// Returns the active compact F9 warning key, if visible.
pub fn active_compact_warn() -> Option<String> {
    with_tracker(|t| t.active().map(str::to_owned))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_split_separates_title_and_background_threads() {
        let split = CoreSplit::from_deltas(200, 50, 100.0, 4).expect("valid split");
        assert!((split.title_pct - 50.0).abs() < 1e-4);
        assert!((split.bg_pct - 12.5).abs() < 1e-4);
        assert_eq!(split.format_short(), "T 50% / BG 12%");

        assert!(CoreSplit::from_deltas(10, 10, 0.0, 4).is_none());
        assert!(CoreSplit::from_deltas(10, 10, 100.0, 0).is_none());

        assert!(is_background_thread("larp-precompile-0"));
        assert!(is_background_thread("dstorage worker"));
        assert!(!is_background_thread("larp submit"));
        assert!(!is_background_thread("MainThread"));

        let pub_split = publish_thread_samples(
            [("larp submit", 100.0), ("shader-compile", 60.0), ("MainThread", 80.0)],
            4,
        )
        .expect("published split");
        assert!((pub_split.title_pct - 45.0).abs() < 1e-3);
        assert!((pub_split.bg_pct - 15.0).abs() < 1e-3);
    }

    #[test]
    fn accepted_presents_increment_monotonically() {
        let before = accepted_presents();
        record_accepted_present();
        record_accepted_present();
        assert!(accepted_presents() >= before + 2);
    }

    #[test]
    fn dismissed_compact_warn_does_not_repeat_for_same_key() {
        let mut tracker = CompactWarnTracker::new();
        assert!(tracker.show("vram-over"));
        assert_eq!(tracker.active(), Some("vram-over"));
        assert_eq!(tracker.dismiss_active().as_deref(), Some("vram-over"));
        assert_eq!(tracker.active(), None);
        // Same key must stay suppressed after dismissal.
        assert!(!tracker.show("vram-over"));
        // Distinct warning key still displays once.
        assert!(tracker.show("shader-stutter"));
        assert_eq!(tracker.active(), Some("shader-stutter"));
        tracker.clear();
        assert!(tracker.show("vram-over"));
    }
}
