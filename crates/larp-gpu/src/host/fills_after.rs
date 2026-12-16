//! Run-by-run GPU-written CBV fill hazard resolution (`W9A-5` / `46-ravana`
//! `564889ae`, `7acf8864`, `fbe8f772`):
//!
//! A constant buffer view that cannot be bound directly in-place reads a
//! deferred scratch fill (`Step::Fill`: `FillTable` / `FillRoot`), copied on
//! the CPU from title RAM when the submission is prepared. When an earlier
//! list in the same submission writes those bytes via a GPU UAV/copy, or when
//! the bytes lie in the fed heap's `cards_own` GPU-only ranges, or when a
//! partial overlap straddles a GPU-taken buffer (e.g. a 64 KiB root CBV
//! spanning past a smaller taken buffer), title RAM holds stale bytes.
//!
//! With `RAVANA_FILLS_BEHIND_WRITES` (default ON; `0`/`off`/`false`/`no`
//! disables) and `RAVANA_FILLS_OVER_TAKES` (default ON; `0`/`off`/`false`/`no`
//! disables), each such fill is decomposed at submission into non-overlapping
//! runs with 4-tier priority:
//! 1. GPU-taken buffer slices (`Why::Takes`),
//! 2. Newest-first earlier-list declared GPU writes (`Why::Lists`),
//! 3. Fed-heap `cards_own` GPU-only slices (`Why::CardOwn`),
//! 4. Untouched gaps remain populated by the CPU `Step::Fill`.
//!
//! Each planned GPU run is emitted via `HostList::card_fills` ->
//! `PreludeWork::Fills` right in front of the consuming list (behind the
//! submission's earlier lists, guarded by Enhanced Buffer Barriers
//! `barriers::card_copy_buffers_before_on`).

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::shadow::Shadow;

/// `RAVANA_FILLS_BEHIND_WRITES` (default ON unless `0`/`off`/`false`/`no`).
pub(crate) fn behind_writes_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("RAVANA_FILLS_BEHIND_WRITES").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "cbv fills: run-by-run GPU-written CBV fill recovery (RAVANA_FILLS_BEHIND_WRITES)"
        );
        on
    })
}

/// `RAVANA_FILLS_OVER_TAKES` (default ON unless `0`/`off`/`false`/`no`).
pub(crate) fn over_takes_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("RAVANA_FILLS_OVER_TAKES").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "cbv fills: GPU-side copy for fills over taken buffers (RAVANA_FILLS_OVER_TAKES)"
        );
        on
    })
}

/// Diagnostic counters: `[lists_runs, card_own_runs, takes_runs, left_own, left_unbacked]`.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Coalesced set of non-overlapping half-open title address ranges `[from, to)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Spans(BTreeMap<u64, u64>);

impl Spans {
    /// Adds `[from, to)` and coalesces any touching or overlapping intervals.
    pub(crate) fn add(&mut self, mut from: u64, mut to: u64) {
        if from >= to {
            return;
        }
        if let Some((&prev_from, &prev_to)) = self.0.range(..=from).next_back()
            && prev_to >= from
        {
            from = prev_from;
            to = to.max(prev_to);
        }
        let mut remove = Vec::new();
        for (&start, &end) in self.0.range(from..=to) {
            to = to.max(end);
            remove.push(start);
        }
        for start in remove {
            self.0.remove(&start);
        }
        self.0.insert(from, to);
    }

    /// Merges every range of `other` into `self`.
    pub(crate) fn join(&mut self, other: &Self) {
        for (&from, &to) in &other.0 {
            self.add(from, to);
        }
    }

    /// Whether any range in `self` overlaps `[from, to)`.
    pub(crate) fn meets(&self, from: u64, to: u64) -> bool {
        if from >= to || self.0.is_empty() {
            return false;
        }
        if let Some((_, &prev_to)) = self.0.range(..=from).next_back()
            && prev_to > from
        {
            return true;
        }
        self.0.range(from..to).next().is_some()
    }

    /// Ranges in `self` intersecting `[from, to)`, clipped to `[from, to)`.
    pub(crate) fn within(&self, from: u64, to: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        if from >= to || self.0.is_empty() {
            return out;
        }
        if let Some((&prev_from, &prev_to)) = self.0.range(..=from).next_back()
            && prev_to > from
        {
            out.push((prev_from.max(from), prev_to.min(to)));
        }
        for (&start, &end) in self.0.range(from..to) {
            if out.last().is_some_and(|&(_, last_end)| start < last_end) {
                continue;
            }
            out.push((start.max(from), end.min(to)));
        }
        out
    }

    /// Gaps in `[from, to)` not covered by any range in `self`.
    pub(crate) fn missing(&self, from: u64, to: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        if from >= to {
            return out;
        }
        let mut cursor = from;
        for (a, b) in self.within(from, to) {
            if a > cursor {
                out.push((cursor, a));
            }
            cursor = cursor.max(b);
        }
        if cursor < to {
            out.push((cursor, to));
        }
        out
    }

    #[allow(dead_code)]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

/// Per-`HostList` declared GPU writes and own-list fill hazard tracking.
#[derive(Default)]
pub(crate) struct Own {
    /// Coalesced title ranges this list's shaders/copies are declared to write.
    pub(crate) written: Spans,
    /// Same writes grouped by the `Shadow` copy each write went through
    /// (ordered with most-recently-written copies last).
    pub(crate) through: Vec<(Arc<Shadow>, Spans)>,
    /// Scratch destination CPU pointers whose deferred fill followed a write
    /// of its own bytes on the same list.
    pub(crate) after: HashSet<usize>,
}

impl Own {
    pub(crate) fn clear(&mut self) {
        self.written.clear();
        self.through.clear();
        self.after.clear();
    }

    #[allow(dead_code)]
    pub(crate) fn is_empty(&self) -> bool {
        self.written.is_empty() && self.through.is_empty() && self.after.is_empty()
    }

    /// Notes that shaders on this list write `[from, to)` through `copy`.
    pub(crate) fn wrote(&mut self, copy: &Arc<Shadow>, from: u64, to: u64) {
        if from >= to {
            return;
        }
        self.written.add(from, to);
        if let Some((_, spans)) = self
            .through
            .iter_mut()
            .rev()
            .find(|(known, _)| Arc::ptr_eq(known, copy))
        {
            spans.add(from, to);
            return;
        }
        let mut spans = Spans::default();
        spans.add(from, to);
        self.through.push((Arc::clone(copy), spans));
    }

    /// Notes a deferred fill of `[from, from + len)` into scratch pointer `into`.
    pub(crate) fn filled(&mut self, from: u64, len: u64, into: usize) {
        if !self.written.is_empty() && self.written.meets(from, from.saturating_add(len)) {
            self.after.insert(into);
        }
    }

    /// Returns the most recently written `Shadow` on this list whose writes meet
    /// `[from, from + len)` AND whose span covers the entire `[from, from + len)`
    /// (for immediate on-card copy at bind via `card_constants` / `card_constants_at`).
    pub(crate) fn own_written_covering(&self, from: u64, len: u64) -> Option<Arc<Shadow>> {
        let end = from.saturating_add(len);
        if len == 0 || self.written.is_empty() || !self.written.meets(from, end) {
            return None;
        }
        for (copy, spans) in self.through.iter().rev() {
            if spans.meets(from, end) {
                let (c_start, c_len) = copy.span();
                if from >= c_start && end <= c_start.saturating_add(c_len) {
                    return Some(Arc::clone(copy));
                }
            }
        }
        None
    }
}

/// Why a sub-run of a CBV fill is copied on the GPU in front of its list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Why {
    /// An earlier list of the same submission wrote its bytes.
    Lists,
    /// Its bytes lie in the fed heap's GPU-only `cards_own` ranges.
    CardOwn,
    /// Its bytes lie in a GPU-taken buffer (`wcheap`).
    Takes,
}

/// Abstract copy source for pure unit testing of [`runs`] and [`plan`].
pub(crate) trait Source: Clone {
    fn span(&self) -> (u64, u64);
    fn same(&self, other: &Self) -> bool;
}

impl Source for Arc<Shadow> {
    fn span(&self) -> (u64, u64) {
        Shadow::span(self)
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(self, other)
    }
}

/// A deferred CBV scratch fill as the planner sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fill {
    /// Title source address.
    pub(crate) from: u64,
    /// Bytes read by the view.
    pub(crate) read: u64,
    /// Scratch destination CPU address (used to locate the `GPU_UPLOAD` chunk).
    pub(crate) into: usize,
}

/// A non-overlapping sub-run of `fill` copied from `source` on the GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Planned<S> {
    pub(crate) fill: Fill,
    pub(crate) source: S,
    pub(crate) at: u64,
    pub(crate) copied: u64,
    pub(crate) why: Why,
}

/// Submission state a list's CBV fills are planned against.
pub(crate) struct Against<'a, S> {
    pub(crate) through: &'a [(S, Spans)],
    pub(crate) card_own: &'a [(u64, u64)],
    pub(crate) fed: Option<&'a S>,
    pub(crate) takes: &'a [S],
}

fn meets_sorted(ranges: &[(u64, u64)], from: u64, to: u64) -> bool {
    let at = ranges.partition_point(|&(_, end)| end <= from);
    from < to && ranges.get(at).is_some_and(|&(start, _)| start < to)
}

fn within_sorted(ranges: &[(u64, u64)], from: u64, to: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
    let at = ranges.partition_point(|&(_, end)| end <= from);
    ranges
        .get(at..)
        .unwrap_or_default()
        .iter()
        .take_while(move |&&(start, _)| start < to)
        .map(move |&(start, end)| (start.max(from), end.min(to)))
}

fn cut_to<S: Source>(source: &S, from: u64, to: u64) -> Option<(u64, u64)> {
    let (start, bytes) = source.span();
    let (from, to) = (from.max(start), to.min(start.saturating_add(bytes)));
    (from < to).then_some((from, to))
}

type Meeting<'a, S> = (&'a S, bool, Option<&'a Spans>, Why);

/// Decomposes `[fill.from, end)` into disjoint GPU-copy runs according to the
/// 4-priority precedence:
/// 1. Taken buffers (`Why::Takes`),
/// 2. Newest-first earlier-list declared writes (`Why::Lists`),
/// 3. Fed-heap `cards_own` GPU-only sub-ranges (`Why::CardOwn`),
/// 4. Remaining gaps stay from the CPU `Step::Fill`.
pub(crate) fn runs<S: Source>(fill: Fill, end: u64, against: &Against<'_, S>) -> Vec<Planned<S>> {
    let mut meeting: Vec<Meeting<'_, S>> = Vec::new();
    for (source, spans) in against.through.iter().rev() {
        if spans.meets(fill.from, end) {
            meeting.push((source, false, Some(spans), Why::Lists));
        }
    }
    if let Some(fed) = against.fed
        && meets_sorted(against.card_own, fill.from, end)
    {
        match meeting.iter_mut().find(|(known, ..)| known.same(fed)) {
            Some((_, own, _, _)) => *own = true,
            None => meeting.push((fed, true, None, Why::CardOwn)),
        }
    }
    let held: Vec<Option<(u64, u64)>> = meeting
        .iter()
        .map(|(source, ..)| cut_to(*source, fill.from, end))
        .collect();
    let apart = held.iter().enumerate().all(|(index, one)| {
        held.iter().skip(index + 1).all(|other| match (one, other) {
            (Some((from, to)), Some((other_from, other_to))) => {
                to <= other_from || other_to <= from
            }
            _ => true,
        })
    });
    let mut taken = Spans::default();
    let mut out = Vec::new();
    let mut emit = |source: &S, (from, to): (u64, u64), why: Why| {
        let Some((from, to)) = cut_to(source, from, to) else {
            return;
        };
        for (at, past) in taken.missing(from, to) {
            out.push(Planned {
                fill,
                source: source.clone(),
                at,
                copied: past - at,
                why,
            });
        }
        taken.add(from, to);
    };
    // Priority 1: taken GPU-owned buffers.
    for take in against.takes {
        emit(take, (fill.from, end), Why::Takes);
    }
    // Priority 2 & 3: newest-first earlier-list writes, then fed-heap cards_own.
    for &(source, own, written, why) in &meeting {
        if apart {
            emit(source, (fill.from, end), why);
            continue;
        }
        if let Some(spans) = written {
            for range in spans.within(fill.from, end) {
                emit(source, range, Why::Lists);
            }
        }
        if own {
            for range in within_sorted(against.card_own, fill.from, end) {
                emit(source, range, Why::CardOwn);
            }
        }
    }
    out
}

/// Plans all fills of a single list against `against`, skipping any fill whose
/// destination followed an own-list write (`after_own`).
pub(crate) fn plan<S: Source>(
    fills: impl IntoIterator<Item = Fill>,
    after_own: impl Fn(usize) -> bool,
    against: &Against<'_, S>,
) -> (Vec<Planned<S>>, u64) {
    let mut planned = Vec::new();
    let mut left_own = 0u64;
    for fill in fills {
        let runs = runs(fill, fill.from.saturating_add(fill.read), against);
        if runs.is_empty() {
            continue;
        }
        if after_own(fill.into) {
            left_own += 1;
        } else {
            planned.extend(runs);
        }
    }
    (planned, left_own)
}

/// Merges a list's `through` write map into the submission's `earlier` write map,
/// keeping the most-recently-written copies at the back so `.rev()` inspects
/// newest writes first.
pub(crate) fn join<S: Source>(earlier: &mut Vec<(S, Spans)>, through: &[(S, Spans)]) {
    for (source, spans) in through {
        if let Some(pos) = earlier.iter().position(|(known, _)| known.same(source)) {
            let (src, mut joined) = earlier.remove(pos);
            joined.join(spans);
            earlier.push((src, joined));
        } else {
            earlier.push((source.clone(), spans.clone()));
        }
    }
}

/// Runs the run-by-run CBV fill hazard planner across `runs` in submission order.
/// Any planned GPU sub-runs are queued onto the consuming list's `card_fills`
/// (emitted via `PreludeWork::Fills` directly before that list executes, behind
/// Enhanced Buffer Barriers `card_copy_buffers_before_on`).
///
/// The CPU `Step::Fill` still populates all untouched gaps beforehand; the GPU
/// prelude then overwrites only the GPU-written runs in the list's `GPU_UPLOAD`
/// scratch chunk.
pub(crate) fn plan_for_submission(runs: &[&super::HostList]) {
    if runs.is_empty() || !behind_writes_on() {
        return;
    }
    // Skip duplicate list pointers in a single submission (replayed lists cannot
    // take distinct per-position preludes).
    if runs.len() > 1 {
        let mut seen = HashSet::with_capacity(runs.len());
        if !runs.iter().all(|l| seen.insert(std::ptr::from_ref(*l) as usize)) {
            return;
        }
    }
    let takes_on = over_takes_on();
    let card_own = crate::heapfeed::card_owned_snapshot();
    let fed = crate::heapfeed::fed_shadow().cloned();
    let mut earlier: Vec<(Arc<Shadow>, Spans)> = Vec::new();
    let mut written = Spans::default();

    for &list in runs {
        if list.has_copies.load(Ordering::Relaxed) {
            let (fills, after_own) = {
                let deferred = list.deferred_ro();
                let mut fills = Vec::new();
                for step in &deferred.copies {
                    if let &super::Step::Fill(dst, src, len, from) = step
                        && matches!(from, super::StepFrom::FillTable | super::StepFrom::FillRoot)
                        && len > 0
                    {
                        let start = src as u64;
                        let end = start.saturating_add(len as u64);
                        if written.meets(start, end)
                            || meets_sorted(&card_own, start, end)
                            || (takes_on && crate::regions::touches_taken(src, len))
                        {
                            fills.push(Fill { from: start, read: len as u64, into: dst });
                        }
                    }
                }
                let after = if fills.is_empty() {
                    HashSet::new()
                } else {
                    deferred.fills_own.after.clone()
                };
                (fills, after)
            };

            if !fills.is_empty() {
                let mut takes: Vec<Arc<Shadow>> = Vec::new();
                if takes_on {
                    for fill in &fills {
                        for copy in crate::shadow::taken_copies_meeting(fill.from, fill.read) {
                            if !takes.iter().any(|k| Arc::ptr_eq(k, &copy)) {
                                takes.push(copy);
                            }
                        }
                    }
                }
                let against = Against {
                    through: &earlier,
                    card_own: &card_own,
                    fed: fed.as_ref(),
                    takes: &takes,
                };
                let (planned, left_own) = plan(fills, |into| after_own.contains(&into), &against);
                if left_own > 0 {
                    STATS[3].fetch_add(left_own, Ordering::Relaxed);
                }
                if !planned.is_empty() {
                    let mut staged = Vec::with_capacity(planned.len());
                    let mut unbacked = 0u64;
                    for p in planned {
                        let Some(src_off) = p.source.offset_in(p.at) else {
                            unbacked += 1;
                            continue;
                        };
                        let Some((chunk, chunk_at)) = list.fill_chunk(p.fill.into, p.fill.read as usize) else {
                            unbacked += 1;
                            continue;
                        };
                        let dst_off = chunk_at + (p.at - p.fill.from);
                        // Ensure source copy is refreshed/held before the prelude copies from it.
                        p.source.refresh(
                            list,
                            p.at,
                            p.copied,
                            crate::askwhy::Ask::sized(crate::askwhy::Who::Fill, p.copied),
                        );
                        let stat_idx = match p.why {
                            Why::Lists => 0,
                            Why::CardOwn => 1,
                            Why::Takes => 2,
                        };
                        STATS[stat_idx].fetch_add(1, Ordering::Relaxed);
                        staged.push((chunk, dst_off, p.source, src_off, p.copied));
                    }
                    if unbacked > 0 {
                        STATS[4].fetch_add(unbacked, Ordering::Relaxed);
                    }
                    if !staged.is_empty() {
                        list.card_fills
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .extend(staged);
                        list.has_card_fills.store(true, Ordering::Relaxed);
                        list.mark_cold(super::COLD_CARD_FILLS);
                    }
                }
            }
        }
        if list.has_fills_writes.load(Ordering::Relaxed) {
            let deferred = list.deferred_ro();
            if !deferred.fills_own.written.is_empty() {
                join(&mut earlier, &deferred.fills_own.through);
                written.join(&deferred.fills_own.written);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MockCopy {
        id: u32,
        start: u64,
        len: u64,
    }

    impl Source for MockCopy {
        fn span(&self) -> (u64, u64) {
            (self.start, self.len)
        }

        fn same(&self, other: &Self) -> bool {
            self.id == other.id
        }
    }

    #[test]
    fn spans_coalesce_within_and_missing_work() {
        let mut s = Spans::default();
        s.add(10, 20);
        s.add(30, 40);
        s.add(20, 30); // bridges into [10, 40)
        assert!(s.meets(15, 16));
        assert!(!s.meets(40, 50));
        assert_eq!(s.within(0, 50), vec![(10, 40)]);
        assert_eq!(s.missing(0, 50), vec![(0, 10), (40, 50)]);
        assert_eq!(s.within(15, 25), vec![(15, 25)]);
        assert_eq!(s.missing(15, 25), Vec::<(u64, u64)>::new());
    }

    #[test]
    fn runs_follow_four_priority_precedence_and_leave_cpu_gaps() {
        // 64 KiB root CBV [0x1000, 0x2000) meeting:
        // - Priority 1 (Takes): [0x1100, 0x1200)
        // - Priority 2 (Lists newer): copy B writes [0x1180, 0x1300) (clipped behind take -> [0x1200, 0x1300))
        // - Priority 2 (Lists older): copy A writes [0x1280, 0x1400) (clipped behind B -> [0x1300, 0x1400))
        // - Priority 3 (CardOwn): fed heap owns [0x1380, 0x1600) (clipped behind A -> [0x1400, 0x1600))
        // - Priority 4 (CPU gap): [0x1000, 0x1100) and [0x1600, 0x2000) left untouched for Step::Fill!
        let take = MockCopy { id: 1, start: 0x1100, len: 0x100 };
        let copy_a = MockCopy { id: 2, start: 0x1000, len: 0x1000 };
        let copy_b = MockCopy { id: 3, start: 0x1000, len: 0x1000 };
        let fed = MockCopy { id: 4, start: 0x1000, len: 0x2000 };

        let mut spans_a = Spans::default();
        spans_a.add(0x1280, 0x1400);
        let mut spans_b = Spans::default();
        spans_b.add(0x1180, 0x1300);

        let through = vec![(copy_a.clone(), spans_a), (copy_b.clone(), spans_b)];
        let card_own = [(0x1380, 0x1600)];
        let takes = [take.clone()];
        let against = Against {
            through: &through,
            card_own: &card_own,
            fed: Some(&fed),
            takes: &takes,
        };
        let fill = Fill { from: 0x1000, read: 0x1000, into: 0xBEEF };
        let got = runs(fill, 0x2000, &against);

        assert_eq!(
            got,
            vec![
                Planned { fill, source: take, at: 0x1100, copied: 0x100, why: Why::Takes },
                Planned { fill, source: copy_b, at: 0x1200, copied: 0x100, why: Why::Lists },
                Planned { fill, source: copy_a, at: 0x1300, copied: 0x100, why: Why::Lists },
                Planned { fill, source: fed, at: 0x1400, copied: 0x200, why: Why::CardOwn },
            ]
        );
    }

    #[test]
    fn runs_copies_whole_copy_intersection_when_sources_are_disjoint() {
        let copy_a = MockCopy { id: 10, start: 0x1000, len: 0x80 };
        let mut spans_a = Spans::default();
        spans_a.add(0x1020, 0x1040);
        let through = vec![(copy_a.clone(), spans_a)];
        let against = Against { through: &through, card_own: &[], fed: None, takes: &[] };
        let fill = Fill { from: 0x1000, read: 0x200, into: 1 };
        let got = runs(fill, 0x1200, &against);
        // Single copy (disjoint from any other source): copies full intersection [0x1000, 0x1080).
        assert_eq!(
            got,
            vec![Planned { fill, source: copy_a, at: 0x1000, copied: 0x80, why: Why::Lists }]
        );
    }

    #[test]
    fn plan_skips_and_counts_fills_after_own_list_writes() {
        let take = MockCopy { id: 1, start: 0x2000, len: 0x100 };
        let takes = [take.clone()];
        let against = Against { through: &[], card_own: &[], fed: None, takes: &takes };
        let f1 = Fill { from: 0x2000, read: 0x100, into: 101 };
        let f2 = Fill { from: 0x2000, read: 0x100, into: 202 };
        let (planned, left_own) = plan([f1, f2], |into| into == 101, &against);
        assert_eq!(left_own, 1);
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].fill, f2);
    }

    #[test]
    fn join_promotes_more_recently_written_copy_to_newest() {
        let a = MockCopy { id: 1, start: 0, len: 100 };
        let b = MockCopy { id: 2, start: 0, len: 100 };
        let mut s1 = Spans::default();
        s1.add(0, 10);
        let mut s2 = Spans::default();
        s2.add(10, 20);
        let mut earlier = vec![(a.clone(), s1), (b.clone(), s2.clone())];
        join(&mut earlier, &[(a.clone(), s2)]);
        // `a` was written again later, so `a` is now last (newest under `.rev()`).
        assert_eq!(earlier.len(), 2);
        assert_eq!(earlier[0].0, b);
        assert_eq!(earlier[1].0, a);
        assert_eq!(earlier[1].1.within(0, 100), vec![(0, 20)]);
    }
}
