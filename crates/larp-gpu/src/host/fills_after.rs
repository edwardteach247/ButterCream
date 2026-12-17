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

use std::cell::RefCell;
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

/// Coalesced set of non-overlapping half-open title address ranges `[from, to)`,
/// stored as a sorted flat slice-backed `Vec` so `clear()` preserves capacity and
/// `add()` performs zero B-tree node or scratch-`Vec` heap allocations (`V4-A3`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Spans(Vec<(u64, u64)>);

impl Spans {
    /// Adds `[from, to)` and coalesces any touching or overlapping intervals.
    pub(crate) fn add(&mut self, from: u64, to: u64) {
        if from >= to {
            return;
        }
        if let Some(last) = self.0.last_mut() {
            if from > last.1 {
                self.0.push((from, to));
                return;
            }
            if from >= last.0 {
                if to > last.1 {
                    last.1 = to;
                }
                return;
            }
        }
        let lo = self.0.partition_point(|&(_, end)| end < from);
        let hi = lo + self.0[lo..].partition_point(|&(start, _)| start <= to);
        if lo == hi {
            self.0.insert(lo, (from, to));
        } else {
            let merged_from = from.min(self.0[lo].0);
            let merged_to = to.max(self.0[hi - 1].1);
            self.0[lo] = (merged_from, merged_to);
            if hi > lo + 1 {
                self.0.drain(lo + 1..hi);
            }
        }
    }

    /// Merges every range of `other` into `self`.
    pub(crate) fn join(&mut self, other: &Self) {
        if other.0.is_empty() {
            return;
        }
        if self.0.is_empty() {
            self.0.extend_from_slice(&other.0);
            return;
        }
        for &(from, to) in &other.0 {
            self.add(from, to);
        }
    }

    /// Whether any range in `self` overlaps `[from, to)`.
    #[inline]
    pub(crate) fn meets(&self, from: u64, to: u64) -> bool {
        meets_sorted(&self.0, from, to)
    }

    /// Ranges in `self` intersecting `[from, to)`, clipped to `[from, to)`.
    #[allow(dead_code)]
    pub(crate) fn within(&self, from: u64, to: u64) -> Vec<(u64, u64)> {
        if from >= to || self.0.is_empty() {
            return Vec::new();
        }
        within_sorted(&self.0, from, to).collect()
    }

    /// Invokes `f(a, b)` for each gap in `[from, to)` not covered by `self`,
    /// without allocating.
    #[inline]
    fn for_each_missing(&self, from: u64, to: u64, mut f: impl FnMut(u64, u64)) {
        if from >= to {
            return;
        }
        let mut cursor = from;
        for (a, b) in within_sorted(&self.0, from, to) {
            if a > cursor {
                f(cursor, a);
            }
            cursor = cursor.max(b);
        }
        if cursor < to {
            f(cursor, to);
        }
    }

    /// Gaps in `[from, to)` not covered by any range in `self`.
    #[allow(dead_code)]
    pub(crate) fn missing(&self, from: u64, to: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        self.for_each_missing(from, to, |a, b| out.push((a, b)));
        out
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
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
    /// Sorted, deduplicated scratch destination CPU pointers whose deferred fill
    /// followed a write of its own bytes on the same list (reuses capacity on clear).
    pub(crate) after: Vec<usize>,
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
            if let Some(&last) = self.after.last() {
                if into > last {
                    self.after.push(into);
                    return;
                }
                if into == last {
                    return;
                }
            }
            if let Err(pos) = self.after.binary_search(&into) {
                self.after.insert(pos, into);
            }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SrcId {
    Take(u32),
    Earlier(u32),
    Fed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlannedIdx {
    fill: Fill,
    source: SrcId,
    at: u64,
    copied: u64,
    why: Why,
}

/// Lifetime-free reusable scratch buffers for [`runs_into`] / [`plan_into`].
#[derive(Default)]
struct PlanScratch {
    /// `(source_id, covers_card_own, why)`; `SrcId::Earlier(i)` implies `&against.through[i].1`.
    meeting: Vec<(SrcId, bool, Why)>,
    held: Vec<Option<(u64, u64)>>,
    taken: Spans,
    planned: Vec<PlannedIdx>,
}

#[inline]
fn resolve_source<'a, S>(against: &Against<'a, S>, id: SrcId) -> &'a S {
    match id {
        SrcId::Take(i) => &against.takes[i as usize],
        SrcId::Earlier(i) => &against.through[i as usize].0,
        SrcId::Fed => against.fed.expect("SrcId::Fed requires against.fed.is_some()"),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_run<S: Source>(
    fill: Fill,
    src_id: SrcId,
    source: &S,
    from: u64,
    to: u64,
    why: Why,
    taken: &mut Spans,
    planned: &mut Vec<PlannedIdx>,
) {
    let Some((from, to)) = cut_to(source, from, to) else {
        return;
    };
    taken.for_each_missing(from, to, |at, past| {
        planned.push(PlannedIdx {
            fill,
            source: src_id,
            at,
            copied: past - at,
            why,
        });
    });
    taken.add(from, to);
}

fn runs_into<S: Source>(fill: Fill, end: u64, against: &Against<'_, S>, scratch: &mut PlanScratch) {
    scratch.meeting.clear();
    scratch.held.clear();
    scratch.taken.clear();
    for (idx, (_, spans)) in against.through.iter().enumerate().rev() {
        if spans.meets(fill.from, end) {
            scratch.meeting.push((SrcId::Earlier(idx as u32), false, Why::Lists));
        }
    }
    if let Some(fed) = against.fed
        && meets_sorted(against.card_own, fill.from, end)
    {
        match scratch.meeting.iter_mut().find(|(id, ..)| resolve_source(against, *id).same(fed)) {
            Some((_, own, _)) => *own = true,
            None => scratch.meeting.push((SrcId::Fed, true, Why::CardOwn)),
        }
    }
    scratch
        .held
        .extend(scratch.meeting.iter().map(|&(id, ..)| cut_to(resolve_source(against, id), fill.from, end)));
    let apart = scratch.held.iter().enumerate().all(|(index, one)| {
        scratch.held.iter().skip(index + 1).all(|other| match (one, other) {
            (Some((from, to)), Some((other_from, other_to))) => to <= other_from || other_to <= from,
            _ => true,
        })
    });
    let taken = &mut scratch.taken;
    let planned = &mut scratch.planned;
    // Priority 1: taken GPU-owned buffers.
    for (idx, take) in against.takes.iter().enumerate() {
        emit_run(fill, SrcId::Take(idx as u32), take, fill.from, end, Why::Takes, taken, planned);
    }
    // Priority 2 & 3: newest-first earlier-list writes, then fed-heap cards_own.
    for &(src_id, own, why) in &scratch.meeting {
        let source = resolve_source(against, src_id);
        if apart {
            emit_run(fill, src_id, source, fill.from, end, why, taken, planned);
            continue;
        }
        if let SrcId::Earlier(idx) = src_id {
            for (a, b) in within_sorted(&against.through[idx as usize].1.0, fill.from, end) {
                emit_run(fill, src_id, source, a, b, Why::Lists, taken, planned);
            }
        }
        if own {
            for (a, b) in within_sorted(against.card_own, fill.from, end) {
                emit_run(fill, src_id, source, a, b, Why::CardOwn, taken, planned);
            }
        }
    }
}

fn plan_into<S: Source>(
    fills: impl IntoIterator<Item = Fill>,
    after_own: impl Fn(usize) -> bool,
    against: &Against<'_, S>,
    scratch: &mut PlanScratch,
) -> u64 {
    scratch.planned.clear();
    let mut left_own = 0u64;
    for fill in fills {
        let before = scratch.planned.len();
        runs_into(fill, fill.from.saturating_add(fill.read), against, scratch);
        if scratch.planned.len() == before {
            continue;
        }
        if after_own(fill.into) {
            scratch.planned.truncate(before);
            left_own += 1;
        }
    }
    left_own
}

/// Decomposes `[fill.from, end)` into disjoint GPU-copy runs according to the
/// 4-priority precedence:
/// 1. Taken buffers (`Why::Takes`),
/// 2. Newest-first earlier-list declared writes (`Why::Lists`),
/// 3. Fed-heap `cards_own` GPU-only sub-ranges (`Why::CardOwn`),
/// 4. Remaining gaps stay from the CPU `Step::Fill`.
#[allow(dead_code)]
pub(crate) fn runs<S: Source>(fill: Fill, end: u64, against: &Against<'_, S>) -> Vec<Planned<S>> {
    let mut scratch = PlanScratch::default();
    runs_into(fill, end, against, &mut scratch);
    scratch
        .planned
        .into_iter()
        .map(|p| Planned {
            fill: p.fill,
            source: resolve_source(against, p.source).clone(),
            at: p.at,
            copied: p.copied,
            why: p.why,
        })
        .collect()
}

/// Plans all fills of a single list against `against`, skipping any fill whose
/// destination followed an own-list write (`after_own`).
#[allow(dead_code)]
pub(crate) fn plan<S: Source>(
    fills: impl IntoIterator<Item = Fill>,
    after_own: impl Fn(usize) -> bool,
    against: &Against<'_, S>,
) -> (Vec<Planned<S>>, u64) {
    let mut scratch = PlanScratch::default();
    let left_own = plan_into(fills, after_own, against, &mut scratch);
    let planned = scratch
        .planned
        .into_iter()
        .map(|p| Planned {
            fill: p.fill,
            source: resolve_source(against, p.source).clone(),
            at: p.at,
            copied: p.copied,
            why: p.why,
        })
        .collect();
    (planned, left_own)
}

fn join_pooled<S: Source>(
    earlier: &mut Vec<(S, Spans)>,
    through: &[(S, Spans)],
    span_pool: &mut Vec<Spans>,
) {
    for (source, spans) in through {
        if let Some(pos) = earlier.iter().position(|(known, _)| known.same(source)) {
            earlier[pos..].rotate_left(1);
            if let Some((_, joined)) = earlier.last_mut() {
                joined.join(spans);
            }
        } else {
            let mut copy = span_pool.pop().unwrap_or_default();
            copy.clear();
            copy.join(spans);
            earlier.push((source.clone(), copy));
        }
    }
}

/// Merges a list's `through` write map into the submission's `earlier` write map,
/// keeping the most-recently-written copies at the back so `.rev()` inspects
/// newest writes first.
#[allow(dead_code)]
pub(crate) fn join<S: Source>(earlier: &mut Vec<(S, Spans)>, through: &[(S, Spans)]) {
    let mut empty_pool = Vec::new();
    join_pooled(earlier, through, &mut empty_pool);
}

const DUP_INLINE_LIMIT: usize = 8;

#[inline]
fn has_duplicate_small(addrs: &[usize]) -> bool {
    for i in 0..addrs.len() {
        let p = addrs[i];
        for &q in &addrs[i + 1..] {
            if q == p {
                return true;
            }
        }
    }
    false
}

#[inline]
fn has_duplicate_sorted(seen: &mut Vec<usize>) -> bool {
    seen.sort_unstable();
    seen.windows(2).any(|w| w[0] == w[1])
}

#[inline]
fn trim_vec<T>(v: &mut Vec<T>) {
    const MAX_CAP: usize = 4096;
    const KEEP_CAP: usize = 256;
    v.clear();
    if v.capacity() > MAX_CAP {
        v.shrink_to(KEEP_CAP);
    }
}

/// Reusable per-thread scratch arena for [`plan_for_submission`] (`V4-A3`).
/// Always drained in [`ScratchGuard::drop`] so no `Arc<Shadow>` or COM
/// `ID3D12Resource` handle is ever retained across submissions.
#[derive(Default)]
struct SubmitScratch {
    seen: Vec<usize>,
    earlier: Vec<(Arc<Shadow>, Spans)>,
    span_pool: Vec<Spans>,
    written: Spans,
    fills: Vec<Fill>,
    after_own: Vec<usize>,
    takes: Vec<Arc<Shadow>>,
    plan: PlanScratch,
    staged: Vec<super::CardFill>,
    card_own: Vec<(u64, u64)>,
}

impl SubmitScratch {
    fn reset(&mut self) {
        for (_, mut spans) in self.earlier.drain(..) {
            spans.clear();
            if self.span_pool.len() < 64 && spans.0.capacity() > 0 {
                if spans.0.capacity() > 1024 {
                    spans.0.shrink_to(1024);
                }
                self.span_pool.push(spans);
            }
        }
        trim_vec(&mut self.earlier);
        trim_vec(&mut self.seen);
        trim_vec(&mut self.written.0);
        trim_vec(&mut self.fills);
        trim_vec(&mut self.after_own);
        trim_vec(&mut self.takes);
        trim_vec(&mut self.plan.meeting);
        trim_vec(&mut self.plan.held);
        trim_vec(&mut self.plan.taken.0);
        trim_vec(&mut self.plan.planned);
        trim_vec(&mut self.staged);
        trim_vec(&mut self.card_own);
    }
}

thread_local! {
    static SUBMIT_SCRATCH: RefCell<SubmitScratch> = RefCell::new(SubmitScratch::default());
}

struct ScratchGuard(SubmitScratch);

impl ScratchGuard {
    fn take() -> Self {
        let scratch = SUBMIT_SCRATCH
            .try_with(|cell| cell.try_borrow_mut().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default())
            .unwrap_or_default();
        Self(scratch)
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        self.0.reset();
        let returned = std::mem::take(&mut self.0);
        let _ = SUBMIT_SCRATCH.try_with(|cell| {
            if let Ok(mut g) = cell.try_borrow_mut() {
                *g = returned;
            }
        });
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
    // Cheap up-front check: exit without locking or allocating when 0 lists hold
    // deferred CBV fills, and stop accumulating earlier writes once the last
    // list with fills has been planned.
    let Some(last_fill_idx) = runs.iter().rposition(|l| l.has_cbv_fills.load(Ordering::Relaxed)) else {
        return;
    };
    // Skip duplicate list pointers in a single submission (replayed lists cannot
    // take distinct per-position preludes).
    if runs.len() > 1 && runs.len() <= DUP_INLINE_LIMIT {
        let mut addrs = [0usize; DUP_INLINE_LIMIT];
        for (dst, l) in addrs.iter_mut().zip(runs) {
            *dst = std::ptr::from_ref(*l) as usize;
        }
        if has_duplicate_small(&addrs[..runs.len()]) {
            return;
        }
    }
    let mut guard = ScratchGuard::take();
    let s = &mut guard.0;
    if runs.len() > DUP_INLINE_LIMIT {
        s.seen.clear();
        s.seen.extend(runs.iter().map(|l| std::ptr::from_ref(*l) as usize));
        if has_duplicate_sorted(&mut s.seen) {
            return;
        }
    }

    let takes_on = over_takes_on();
    crate::heapfeed::card_owned_snapshot_into(&mut s.card_own);
    let card_own = s.card_own.as_slice();
    let fed = if card_own.is_empty() {
        None
    } else {
        crate::heapfeed::fed_shadow()
    };

    for (idx, &list) in runs[..=last_fill_idx].iter().enumerate() {
        let check_fills = list.has_cbv_fills.load(Ordering::Relaxed)
            && (takes_on || !s.written.is_empty() || !card_own.is_empty());
        let collect_writes = idx < last_fill_idx && list.has_fills_writes.load(Ordering::Relaxed);
        if !check_fills && !collect_writes {
            continue;
        }
        let mut merged_writes = false;
        if check_fills {
            s.fills.clear();
            s.after_own.clear();
            let mut any_touched_taken = false;
            {
                let deferred = list.deferred_ro();
                for step in &deferred.copies {
                    if let &super::Step::Fill(dst, src, len, from) = step
                        && super::is_deferred_cbv_fill(from, len)
                    {
                        let start = src as u64;
                        let end = start.saturating_add(len as u64);
                        let touched_taken = takes_on && crate::regions::touches_taken(src, len);
                        if touched_taken || s.written.meets(start, end) || meets_sorted(&card_own, start, end) {
                            any_touched_taken |= touched_taken;
                            s.fills.push(Fill { from: start, read: len as u64, into: dst });
                        }
                    }
                }
                if !s.fills.is_empty() {
                    if !deferred.fills_own.after.is_empty() {
                        s.after_own.extend_from_slice(&deferred.fills_own.after);
                    }
                } else if collect_writes {
                    // No colliding fills on this list: fold its writes under the same lock.
                    if !deferred.fills_own.written.is_empty() {
                        join_pooled(&mut s.earlier, &deferred.fills_own.through, &mut s.span_pool);
                        s.written.join(&deferred.fills_own.written);
                    }
                    merged_writes = true;
                }
            }

            if !s.fills.is_empty() {
                s.takes.clear();
                if any_touched_taken {
                    for fill in &s.fills {
                        for copy in crate::shadow::taken_copies_meeting(fill.from, fill.read) {
                            if !s.takes.iter().any(|k| Arc::ptr_eq(k, &copy)) {
                                s.takes.push(copy);
                            }
                        }
                    }
                }
                let against = Against {
                    through: &s.earlier,
                    card_own,
                    fed,
                    takes: &s.takes,
                };
                let after_own = &s.after_own;
                let left_own = plan_into(
                    s.fills.iter().copied(),
                    |into| !after_own.is_empty() && after_own.binary_search(&into).is_ok(),
                    &against,
                    &mut s.plan,
                );
                if left_own > 0 {
                    STATS[3].fetch_add(left_own, Ordering::Relaxed);
                }
                if !s.plan.planned.is_empty() {
                    s.staged.clear();
                    let mut unbacked = 0u64;
                    for &p in &s.plan.planned {
                        let source = resolve_source(&against, p.source);
                        let Some(src_off) = source.offset_in(p.at) else {
                            unbacked += 1;
                            continue;
                        };
                        let Some((chunk, chunk_at)) = list.fill_chunk(p.fill.into, p.fill.read as usize) else {
                            unbacked += 1;
                            continue;
                        };
                        let dst_off = chunk_at + (p.at - p.fill.from);
                        // Ensure source copy is refreshed/held before the prelude copies from it.
                        source.refresh(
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
                        s.staged.push((chunk, dst_off, Arc::clone(source), src_off, p.copied));
                    }
                    if unbacked > 0 {
                        STATS[4].fetch_add(unbacked, Ordering::Relaxed);
                    }
                    if !s.staged.is_empty() {
                        list.card_fills
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .extend(s.staged.drain(..));
                        list.has_card_fills.store(true, Ordering::Relaxed);
                        list.mark_cold(super::COLD_CARD_FILLS);
                    }
                }
            }
        }
        if collect_writes && !merged_writes {
            let deferred = list.deferred_ro();
            if !deferred.fills_own.written.is_empty() {
                join_pooled(&mut s.earlier, &deferred.fills_own.through, &mut s.span_pool);
                s.written.join(&deferred.fills_own.written);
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

    #[test]
    fn empty_submission_and_duplicate_ptr_checks() {
        plan_for_submission(&[]);
        assert!(!has_duplicate_small(&[]));
        assert!(!has_duplicate_small(&[0x100]));
        assert!(!has_duplicate_small(&[0x100, 0x200, 0x300]));
        assert!(has_duplicate_small(&[0x100, 0x200, 0x100]));
        let mut big = vec![9, 1, 5, 3, 7, 2, 8, 4, 6];
        assert!(!has_duplicate_sorted(&mut big));
        big.push(5);
        assert!(has_duplicate_sorted(&mut big));
    }

    #[test]
    fn spans_edge_cases_and_own_after_dedup_sorted() {
        let mut s = Spans::default();
        s.add(10, 10);
        s.add(20, 10);
        assert!(s.is_empty());
        s.add(50, 60);
        s.add(10, 20);
        s.add(30, 40);
        s.add(0, 5);
        s.add(15, 55); // collapses [10,20), [30,40), [50,60) into [10,60)
        s.add(20, 30); // subsumed
        assert_eq!(s.0, vec![(0, 5), (10, 60)]);
        assert_eq!(s.missing(0, 70), vec![(5, 10), (60, 70)]);
        s.add(u64::MAX - 4, u64::MAX);
        assert!(s.meets(u64::MAX - 1, u64::MAX));
        let cap = s.0.capacity();
        s.clear();
        assert!(s.is_empty());
        assert_eq!(s.0.capacity(), cap);

        let mut own = Own::default();
        own.written.add(0x100, 0x200);
        own.filled(0x300, 0x10, 0x999); // disjoint -> ignored
        own.filled(0x120, 0x10, 0x300);
        own.filled(0x120, 0x10, 0x100);
        own.filled(0x120, 0x10, 0x200);
        own.filled(0x120, 0x10, 0x200); // duplicate -> ignored
        own.filled(0x120, 0x10, 0x400); // monotonic fast append
        assert_eq!(own.after, vec![0x100, 0x200, 0x300, 0x400]);
    }

    #[test]
    fn scratch_planner_matches_runs_and_plan_across_reused_multi_fill_submissions() {
        let take = MockCopy { id: 1, start: 0x1100, len: 0x100 };
        let copy_a = MockCopy { id: 2, start: 0x1000, len: 0x800 };
        let fed = MockCopy { id: 4, start: 0x1000, len: 0x2000 };
        let copy_c = MockCopy { id: 5, start: 0x3000, len: 0x100 };

        let mut spans_a = Spans::default();
        spans_a.add(0x1180, 0x1300);
        let mut spans_fed = Spans::default();
        spans_fed.add(0x1040, 0x1080);
        let mut spans_c = Spans::default();
        spans_c.add(0x3010, 0x3020);

        let mut pool = Vec::new();
        let mut earlier = Vec::new();
        join_pooled(&mut earlier, &[(copy_a.clone(), spans_a), (fed.clone(), spans_fed)], &mut pool);
        join_pooled(&mut earlier, &[(copy_c.clone(), spans_c)], &mut pool);
        // `fed` appears in both `through` and `against.fed`, merged with `own = true`.
        let card_own = [(0x1280, 0x1500), (0x2000, 0x2100)];
        let takes = [take.clone()];
        let against = Against {
            through: &earlier,
            card_own: &card_own,
            fed: Some(&fed),
            takes: &takes,
        };
        let fills = [
            Fill { from: 0x1000, read: 0x800, into: 10 },
            Fill { from: 0x1000, read: 0x800, into: 20 }, // skipped via after_own
            Fill { from: 0x2000, read: 0x200, into: 30 }, // fed card_own only (apart)
            Fill { from: 0x3000, read: 0x400, into: 40 }, // disjoint copy_c (apart)
            Fill { from: 0x9000, read: 0x100, into: 50 }, // no overlap
        ];
        let after_own = [20usize];
        let (expected, exp_left) = plan(fills, |into| after_own.binary_search(&into).is_ok(), &against);
        assert_eq!(exp_left, 1);
        assert_eq!(
            expected,
            vec![
                Planned { fill: fills[0], source: take.clone(), at: 0x1100, copied: 0x100, why: Why::Takes },
                Planned { fill: fills[0], source: fed.clone(), at: 0x1040, copied: 0x40, why: Why::Lists },
                Planned { fill: fills[0], source: fed.clone(), at: 0x1280, copied: 0x280, why: Why::CardOwn },
                Planned { fill: fills[0], source: copy_a.clone(), at: 0x1200, copied: 0x80, why: Why::Lists },
                Planned { fill: fills[2], source: fed.clone(), at: 0x2000, copied: 0x200, why: Why::CardOwn },
                Planned { fill: fills[3], source: copy_c.clone(), at: 0x3000, copied: 0x100, why: Why::Lists },
            ]
        );

        let mut scratch = PlanScratch::default();
        for _ in 0..3 {
            let left = plan_into(fills, |into| after_own.binary_search(&into).is_ok(), &against, &mut scratch);
            assert_eq!(left, exp_left);
            let got: Vec<Planned<MockCopy>> = scratch
                .planned
                .iter()
                .map(|p| Planned {
                    fill: p.fill,
                    source: resolve_source(&against, p.source).clone(),
                    at: p.at,
                    copied: p.copied,
                    why: p.why,
                })
                .collect();
            assert_eq!(got, expected);
        }
        // Empty fill list on a warmed scratch emits nothing and keeps capacity.
        let cap = scratch.planned.capacity();
        assert_eq!(plan_into(std::iter::empty(), |_| false, &against, &mut scratch), 0);
        assert!(scratch.planned.is_empty());
        assert_eq!(scratch.planned.capacity(), cap);
    }
}
