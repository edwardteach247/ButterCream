//! `LARP_SEND_AS_PREPARED=1` (default ON; `0`/`off`/`false` disables): splits
//! large graphics submissions at closed title-list boundaries into
//! halving-weight groups so early groups execute on the GPU while later groups
//! are still being prepared.
//!
//! Automatically disabled when `StagedDirectory` (`crate::memory::staged::active()`)
//! is active on non-ReBAR GPUs.
//!
//! - `LARP_SEND_AS_PREPARED_PARTS` (or alias `LARP_SENDPREP_PARTS` when unset):
//!   maximum groups per call (`1..=8`, default `3`; `1` cleanly disables splitting).
//! - `LARP_SENDPREP_FIRST_ONLY` (default ON; `0`/`off`/`false` reverts to splitting
//!   every mid-frame batch): restricts splitting to the first heavy graphics batch
//!   of each frame or when `Host::graphics_gpu_idle()` reports the GPU is idle.
//!
//! When disabled (or `parts == 1`), every hook is a single cached check with zero overhead.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

use crate::object::This;

/// A call below this weight (steps + 64 KiB units) is not split.
const MIN_WEIGHT: u64 = 256;
/// Maximum boundary checks attempted per call.
const MAX_TRIES: usize = 4;

fn active() -> bool {
    static MODE: OnceLock<bool> = OnceLock::new();
    let requested = *MODE.get_or_init(|| {
        let v = std::env::var("LARP_SEND_AS_PREPARED").unwrap_or_default();
        // Wave D.2: retired 3-way split by default now that Wave D.1 (COPY DMA) +
        // Wave D.2 (2-stage parallel prelude recording) cut Host::submit prep directly
        // without multiplying submissions/signals/landings 3x per frame. `=1` opts in.
        let flag = match v.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" => true,
            "" | "0" | "off" | "false" | "no" => false,
            other => {
                tracing::warn!(value = other, "LARP_SEND_AS_PREPARED: 0 or 1; anything else uses default (off)");
                false
            }
        };
        let p = parts();
        let on = flag && p > 1;
        if on {
            tracing::info!(
                parts = p,
                first_only = first_only(),
                min_weight = MIN_WEIGHT,
                "send as prepared (LARP_SEND_AS_PREPARED=1): splitting closed title submissions by halving weight"
            );
        } else {
            tracing::info!(
                parts = p,
                "send as prepared (LARP_SEND_AS_PREPARED=0 or parts=1): disabled"
            );
        }
        on
    });
    if !requested {
        return false;
    }
    if crate::memory::staging_active() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!("send as prepared (LARP_SEND_AS_PREPARED=1): auto-disabled while StagedDirectory is active");
        }
        return false;
    }
    true
}

fn parse_parts(primary: Option<&str>, alias: Option<&str>) -> usize {
    primary
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .or_else(|| alias.map(str::trim).filter(|v| !v.is_empty()))
        .and_then(|v| v.parse().ok())
        .unwrap_or(3usize)
        .clamp(1, 8)
}

fn parts() -> usize {
    static PARTS: OnceLock<usize> = OnceLock::new();
    *PARTS.get_or_init(|| {
        let primary = std::env::var("LARP_SEND_AS_PREPARED_PARTS").ok();
        let alias = std::env::var("LARP_SENDPREP_PARTS").ok();
        parse_parts(primary.as_deref(), alias.as_deref())
    })
}

fn first_only() -> bool {
    static FIRST_ONLY: OnceLock<bool> = OnceLock::new();
    *FIRST_ONLY.get_or_init(|| {
        let v = std::env::var("LARP_SENDPREP_FIRST_ONLY").unwrap_or_default();
        match v.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "on" | "true" => true,
            "0" | "off" | "false" | "no" => false,
            other => {
                tracing::warn!(
                    value = other,
                    "LARP_SENDPREP_FIRST_ONLY: 0 or 1; anything else uses default (on)"
                );
                true
            }
        }
    })
}

/// Frame number of the last heavy graphics batch split under `LARP_SENDPREP_FIRST_ONLY=1`.
static LAST_SPLIT_FRAME: AtomicU64 = AtomicU64::new(0);

// Must-be-zero safety counters.
static ORDER_BAD: AtomicU64 = AtomicU64::new(0);
static SIGNAL_EARLY: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static DEP_UNSENT: AtomicU64 = AtomicU64::new(0);

fn warn_mbz(counter: &str, what: std::fmt::Arguments) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 32 {
        tracing::error!("send as prepared (LARP_SEND_AS_PREPARED=1): {counter}: {what}");
    }
}

const K_REFRESH: u8 = 0;
const K_FILL: u8 = 1;
const K_HOST: u8 = 2;
const K_COPY: u8 = 3;

#[derive(Default)]
struct Summary {
    weight: u64,
    run: bool,
    reads: Vec<(usize, usize, usize, u8)>,
    writes: Vec<(usize, usize, usize)>,
    title_writes: Vec<(usize, usize)>,
}

fn summary(hosts: &[&super::HostList], line: Option<(&[(usize, usize)], &[(usize, usize, usize)])>) -> Summary {
    use super::Step;
    let mut s = Summary::default();
    for h in hosts {
        let d = h.deferred();
        s.weight += 1;
        for step in &d.copies {
            s.weight += 1;
            match step {
                &Step::Copy(dst, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    s.reads.push((0, src, src + len, K_COPY));
                    s.reads.push((0, dst, dst + len, K_COPY));
                    s.title_writes.push((dst, dst + len));
                    if let Some((w, _)) = line
                        && (super::touches(w, src, src + len) || super::touches(w, dst, dst + len))
                    {
                        s.writes.push((0, dst, dst + len));
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    s.reads.push((0, src, src + len, K_FILL));
                }
                &Step::HostRead(src, len, _) => s.reads.push((0, src, src + len, K_HOST)),
                Step::Refresh(copy, address, len, _) | Step::Exact(copy, address, len, _) => {
                    let (from, to) = (*address, *address + *len);
                    let mine = std::sync::Arc::as_ptr(copy) as usize;
                    s.reads.push((mine, from, to, K_REFRESH));
                    if matches!(step, Step::Refresh(..))
                        && let Some((w, by)) = line
                        && super::touches_other(w, by, mine, from, to)
                    {
                        for &(o, a, b) in by.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                            s.writes.push((o, a.max(from), b.min(to)));
                        }
                    }
                }
                Step::GpuWrite(copy, address, len) => {
                    s.writes.push((std::sync::Arc::as_ptr(copy) as usize, *address, *address + *len));
                }
                Step::Run(_) => s.run = true,
                Step::Host(_) => {}
            }
        }
        for &(_, at, layout) in &d.backs {
            if layout.title_bytes > 0 {
                s.writes.push((0, at, at.saturating_add(layout.title_bytes)));
            }
        }
    }
    s
}

#[derive(Default)]
struct Prefix {
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
    read: Vec<(usize, usize)>,
}

impl Prefix {
    fn take(&mut self, s: &Summary) {
        super::join_ranges(&mut self.written, s.writes.iter().map(|&(_, a, b)| (a, b)));
        super::join_copy_ranges(&mut self.by_copy, s.writes.iter().copied());
        super::join_ranges(&mut self.read, s.reads.iter().map(|&(_, a, b, _)| (a, b)));
    }
}

fn rest_reason(p: &Prefix, rest: &[Summary]) -> Option<&'static str> {
    if rest.iter().any(|s| s.run) {
        return Some("later Step::Run");
    }
    if rest.iter().flat_map(|s| s.title_writes.iter()).any(|&(a, b)| super::touches(&p.read, a, b)) {
        return Some("later title buffer copy writes earlier read");
    }
    if p.written.is_empty() {
        return None;
    }
    for s in rest {
        for &(copy, a, b, kind) in &s.reads {
            let hit = match kind {
                K_REFRESH => super::touches_other(&p.written, &p.by_copy, copy, a, b),
                _ => super::touches(&p.written, a, b),
            };
            if hit {
                return Some(match kind {
                    K_REFRESH => "later cross-copy refresh over earlier write",
                    K_FILL => "later fill reads earlier write",
                    K_HOST => "later host read over earlier write",
                    _ => "later buffer copy touches earlier write",
                });
            }
        }
    }
    None
}

fn plan(lists: &[This]) -> Vec<usize> {
    let n = lists.len();
    let p = parts();
    if n < 2 || p <= 1 || crate::list::any_has_pending_chunks(lists) {
        return vec![0, n];
    }
    for i in 1..n {
        if !lists[i].is_null() && lists[..i].contains(&lists[i]) {
            return vec![0, n];
        }
    }
    let hosts: Vec<Vec<&super::HostList>> = lists.iter().map(|&l| crate::list::host_lists_of(l)).collect();
    // Fast pre-check: sum weight without cloning `line.written`/`line.by_copy` or allocating
    // per-list `Summary` vectors when the submission is below `MIN_WEIGHT`.
    let mut quick_weight = 0u64;
    for hs in &hosts {
        for h in hs {
            let d = h.deferred();
            quick_weight += 1 + d.copies.len() as u64;
            for step in &d.copies {
                match step {
                    &super::Step::Copy(_, _, len, _) | &super::Step::Fill(_, _, len, _) => {
                        quick_weight += (len >> 16) as u64;
                    }
                    _ => {}
                }
            }
        }
    }
    if quick_weight < MIN_WEIGHT {
        return vec![0, n];
    }
    let sums: Vec<Summary> = super::with_in_air_snapshot(|written, by_copy| {
        hosts.iter().map(|h| summary(h, Some((written, by_copy)))).collect()
    });
    let total: u64 = sums.iter().map(|s| s.weight).sum();
    if total < MIN_WEIGHT {
        return vec![0, n];
    }
    let targets: Vec<u64> = (1..p).map(|k| total >> (p - k)).collect();
    let mut bounds = vec![0];
    let mut t = 0;
    let mut weight = 0u64;
    let mut prefix = Prefix::default();
    let mut tries = 0;
    for j in 1..n {
        weight += sums[j - 1].weight;
        prefix.take(&sums[j - 1]);
        if t >= targets.len() || weight < targets[t] {
            continue;
        }
        if rest_reason(&prefix, &sums[j..]).is_none() {
            bounds.push(j);
            while t < targets.len() && weight >= targets[t] {
                t += 1;
            }
        } else {
            tries += 1;
            if tries >= MAX_TRIES {
                break;
            }
        }
    }
    bounds.push(n);
    bounds
}

struct Call {
    #[cfg(feature = "diagnostics")]
    lists: *const This,
    #[cfg(feature = "diagnostics")]
    n: usize,
    #[cfg(feature = "diagnostics")]
    bounds: Vec<usize>,
    group: usize,
    last_sent: Option<(usize, u64)>,
}

thread_local! {
    static CALL: RefCell<Option<Call>> = const { RefCell::new(None) };
}

static CALL_QUEUE: AtomicUsize = AtomicUsize::new(0);
static PENDING: AtomicUsize = AtomicUsize::new(0);

struct Clear;
impl Drop for Clear {
    fn drop(&mut self) {
        CALL.with(|c| *c.borrow_mut() = None);
    }
}

fn dispatch_groups(
    host: &super::Host,
    lists: &[This],
    queue: usize,
    title_queue: usize,
    bounds: Vec<usize>,
) {
    let groups = bounds.len() - 1;
    let _clear = Clear;
    let tracked = groups > 1 && CALL_QUEUE.compare_exchange(0, title_queue, Relaxed, Relaxed).is_ok();
    if tracked {
        PENDING.store(groups, Relaxed);
    }
    CALL.with(|c| {
        *c.borrow_mut() = Some(Call {
            #[cfg(feature = "diagnostics")]
            lists: lists.as_ptr(),
            #[cfg(feature = "diagnostics")]
            n: lists.len(),
            #[cfg(feature = "diagnostics")]
            bounds: bounds.clone(),
            group: 0,
            last_sent: None,
        });
    });
    for g in 0..groups {
        CALL.with(|c| {
            if let Some(call) = c.borrow_mut().as_mut() {
                call.group = g;
            }
        });
        let (taken, order) = crate::list::detach(&lists[bounds[g]..bounds[g + 1]]);
        crate::queue::enqueue_execute_late(host, taken, order, queue, [0; 2]);
        if tracked {
            PENDING.fetch_sub(1, Relaxed);
        }
    }
    if tracked {
        CALL_QUEUE.store(0, Relaxed);
    }
}

/// Checks whether `LARP_SENDPREP_FIRST_ONLY` permits running `plan()` for this
/// submission. Returns `(allowed, first_of_frame)`.
#[inline]
fn first_only_gate(
    frame: u64,
    last_split_frame: &AtomicU64,
    gpu_idle: impl FnOnce() -> bool,
) -> (bool, bool) {
    let first_of_frame = frame != last_split_frame.load(Relaxed);
    if first_of_frame || gpu_idle() {
        (true, first_of_frame)
    } else {
        (false, false)
    }
}

/// Keeps a submission whole when any of its lists would trigger a texture
/// readback copy in `copyback::buffers::written` (`04-jaxe 6a57cb3`), preventing
/// `LARP_SEND_AS_PREPARED=1` from firing premature mid-submission readbacks or
/// consuming `first` copies before the full `ExecuteCommandLists` completes.
fn has_pending_copyback(lists: &[This]) -> bool {
    let runs: Vec<Vec<&super::HostList>> = lists.iter().map(|&l| crate::list::host_lists_of(l)).collect();
    crate::copyback::buffers::will_copy(&runs)
}

/// Called from `crate::queue::submit_cut` for immediate late submissions.
/// Returns `false` when disabled or unsplit (caller uses normal path).
pub(crate) fn execute(host: &super::Host, lists: &[This], queue: usize, title_queue: usize) -> bool {
    if !active() || lists.len() < 2 {
        return false;
    }
    if first_only() {
        // Restrict splitting to graphics queue wakes (first heavy graphics batch
        // of each frame, or mid-frame whenever the graphics GPU has drained idle).
        if queue != crate::queues::GRAPHICS {
            return false;
        }
        let frame = crate::frame::current();
        let (allowed, first_of_frame) = first_only_gate(frame, &LAST_SPLIT_FRAME, || host.graphics_gpu_idle());
        if !allowed {
            return false;
        }
        let bounds = plan(lists);
        if bounds.len() <= 2 || has_pending_copyback(lists) {
            return false;
        }
        // Atomically claim the frame's first-split slot once a heavy split is confirmed.
        if first_of_frame
            && LAST_SPLIT_FRAME.swap(frame, Relaxed) == frame
            && !host.graphics_gpu_idle()
        {
            return false;
        }
        dispatch_groups(host, lists, queue, title_queue, bounds);
        return true;
    }
    let bounds = plan(lists);
    if bounds.len() <= 2 || has_pending_copyback(lists) {
        return false;
    }
    dispatch_groups(host, lists, queue, title_queue, bounds);
    true
}

/// Called from `Host::submit` once a late group's lists have been signalled on `queue`.
pub(super) fn sent(queue: usize, fence: u64, _runs: &[&super::HostList]) {
    if !active() {
        return;
    }
    CALL.with(|c| {
        let mut c = c.borrow_mut();
        let Some(call) = c.as_mut() else { return };
        let g = call.group;
        if let Some((before, value)) = call.last_sent
            && (g <= before || fence <= value)
        {
            ORDER_BAD.fetch_add(1, Relaxed);
            warn_mbz(
                "order_violations",
                format_args!("group {g} after {before} (fence {fence} <= {value}) on queue {queue}"),
            );
        }
        call.last_sent = Some((g, fence));
        #[cfg(feature = "diagnostics")]
        {
            let end = call.bounds.get(g + 1).copied().unwrap_or(call.n);
            if end >= call.n {
                return;
            }
            // SAFETY: `call.lists` lives for the entire `execute()` call; later groups are not detached yet.
            let rest_lists = unsafe { std::slice::from_raw_parts(call.lists.add(end), call.n - end) };
            let mut p = Prefix::default();
            p.take(&summary(_runs, None));
            let declared = super::declared_writes(_runs);
            let closed = super::closed_ranges(_runs);
            let more: Vec<(usize, usize, usize)> = declared
                .iter()
                .flat_map(|(s, r)| {
                    let o = std::sync::Arc::as_ptr(s) as usize;
                    r.iter().map(move |&(a, b)| (o, a, b))
                })
                .chain(super::closed_in_line(&closed))
                .collect();
            super::join_ranges(&mut p.written, more.iter().map(|&(_, a, b)| (a, b)));
            super::join_copy_ranges(&mut p.by_copy, more);
            let rest: Vec<Summary> = rest_lists.iter().map(|&l| summary(&crate::list::host_lists_of(l), None)).collect();
            if let Some(why) = rest_reason(&p, &rest) {
                DEP_UNSENT.fetch_add(1, Relaxed);
                warn_mbz("sent_with_unsent_dependency", format_args!("group {g}: {why}"));
            }
        }
    });
}

/// Guard check in `crate::queue::signal`: title must not signal the queue while groups remain unsent.
pub(crate) fn title_signal(title_queue: usize) {
    if !active() {
        return;
    }
    if title_queue != 0 && CALL_QUEUE.load(Relaxed) == title_queue && PENDING.load(Relaxed) > 0 {
        SIGNAL_EARLY.fetch_add(1, Relaxed);
        warn_mbz("fence_before_last_group", format_args!("{} groups still unsent", PENDING.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_parts_clamps_to_one_through_eight_and_supports_alias() {
        assert_eq!(parse_parts(None, None), 3);
        assert_eq!(parse_parts(Some("1"), None), 1);
        assert_eq!(parse_parts(Some("0"), None), 1);
        assert_eq!(parse_parts(Some("8"), None), 8);
        assert_eq!(parse_parts(Some("99"), None), 8);
        // Alias used only when primary is unset or blank.
        assert_eq!(parse_parts(None, Some("1")), 1);
        assert_eq!(parse_parts(Some("   "), Some("4")), 4);
        assert_eq!(parse_parts(Some("2"), Some("6")), 2);
    }

    #[test]
    fn first_only_gate_splits_first_batch_or_idle_gpu_only() {
        let last = AtomicU64::new(0);
        // First batch of frame 1 allowed even when GPU is busy.
        assert_eq!(first_only_gate(1, &last, || false), (true, true));
        assert_eq!(last.swap(1, Relaxed), 0);

        // Subsequent mid-frame batch with busy GPU skips splitting.
        assert_eq!(first_only_gate(1, &last, || false), (false, false));

        // Subsequent mid-frame batch when GPU actually drained idle is allowed.
        assert_eq!(first_only_gate(1, &last, || true), (true, false));

        // New frame 2 is allowed again even when GPU is busy.
        assert_eq!(first_only_gate(2, &last, || false), (true, true));
    }
}
