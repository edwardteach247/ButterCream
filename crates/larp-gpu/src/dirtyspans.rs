//! Opt-in dirty-span sub-range tracking for uploaded buffer objects
//! (`LARP_DIRTY_SPANS=1`, `Mangrove 5765dd7`).
//!
//! Default OFF so ButterCream's `bufobj::cached_shadow_fast` + `close_queued`
//! fast path stays untouched unless explicitly enabled or proven faster by
//! profiling. Tracks coalesced dirty `(offset, len)` intervals per buffer object
//! and collapses cleanly to `DirtyResult::Whole` when span count exceeds
//! [`MAX_SPANS`] or coverage exceeds [`WHOLE_THRESHOLD_NUM`]/[`WHOLE_THRESHOLD_DEN`].

use std::sync::OnceLock;

const MAX_SPANS: usize = 32;
const MERGE_GAP: usize = 256;

/// Switch, read once. Opt-in (`LARP_DIRTY_SPANS=1|on|true|yes`).
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = std::env::var("LARP_DIRTY_SPANS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        });
        if enabled {
            tracing::info!("LARP_DIRTY_SPANS=1: opt-in buffer-object dirty-span sub-range tracking enabled");
        }
        enabled
    })
}

/// Outcome of draining a buffer object's recorded dirty spans.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DirtyResult {
    /// No sub-range recorded since the last drain.
    Clean,
    /// Disjoint sorted `(offset, len)` sub-ranges to upload.
    Spans(Vec<(usize, usize)>),
    /// Too many spans or coverage too dense; upload the full buffer.
    Whole,
}

/// Per-buffer coalesced dirty interval tracker.
#[derive(Default, Debug)]
pub(crate) struct DirtySpans {
    /// Sorted, disjoint `[start, end)` byte intervals relative to buffer start.
    ranges: Vec<(usize, usize)>,
    whole: bool,
}

impl DirtySpans {
    pub(crate) const fn new() -> Self {
        Self { ranges: Vec::new(), whole: false }
    }

    pub(crate) fn mark_whole(&mut self) {
        self.whole = true;
        self.ranges.clear();
    }

    /// Records `[offset, offset + len)` (clamped to `buf_len`) as dirty,
    /// coalescing overlapping or `<= MERGE_GAP` adjacent intervals.
    pub(crate) fn record(&mut self, offset: usize, len: usize, buf_len: usize) {
        if self.whole || len == 0 || offset >= buf_len {
            return;
        }
        let end = offset.saturating_add(len).min(buf_len);
        if end <= offset {
            return;
        }
        if offset == 0 && end == buf_len {
            self.mark_whole();
            return;
        }
        let pos = self.ranges.partition_point(|&(s, _)| s < offset);
        let mut lo = offset;
        let mut hi = end;
        let mut first = pos;
        if first > 0 && self.ranges[first - 1].1.saturating_add(MERGE_GAP) >= lo {
            first -= 1;
            lo = lo.min(self.ranges[first].0);
            hi = hi.max(self.ranges[first].1);
        }
        let mut last = pos;
        while last < self.ranges.len() && self.ranges[last].0 <= hi.saturating_add(MERGE_GAP) {
            hi = hi.max(self.ranges[last].1);
            last += 1;
        }
        self.ranges.splice(first..last, [(lo, hi)]);
        if self.ranges.len() > MAX_SPANS {
            self.mark_whole();
            return;
        }
        let dirty_bytes: usize = self.ranges.iter().map(|&(s, e)| e - s).sum();
        if dirty_bytes * 4 >= buf_len * 3 {
            self.mark_whole();
        }
    }

    /// Drains all recorded dirty intervals and resets to clean.
    pub(crate) fn take(&mut self) -> DirtyResult {
        if self.whole {
            self.whole = false;
            self.ranges.clear();
            return DirtyResult::Whole;
        }
        if self.ranges.is_empty() {
            return DirtyResult::Clean;
        }
        let spans = self.ranges.drain(..).map(|(s, e)| (s, e - s)).collect();
        DirtyResult::Spans(spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_spans_coalesce_and_collapse_to_whole() {
        let mut ds = DirtySpans::new();
        assert_eq!(ds.take(), DirtyResult::Clean);

        ds.record(1024, 64, 65536);
        ds.record(1100, 64, 65536); // within MERGE_GAP (256B) -> merges to [1024, 1164)
        ds.record(8192, 128, 65536);
        assert_eq!(ds.take(), DirtyResult::Spans(vec![(1024, 140), (8192, 128)]));
        assert_eq!(ds.take(), DirtyResult::Clean);

        // Dense coverage (>= 75%) collapses to Whole.
        ds.record(0, 50000, 65536);
        assert_eq!(ds.take(), DirtyResult::Whole);
    }
}
