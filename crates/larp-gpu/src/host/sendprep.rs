//! `LARP_SEND_AS_PREPARED=1` (opt-in, off by default): splits large title
//! submissions at closed title-list boundaries into halving-weight groups so
//! early groups execute on the GPU while later groups are still being prepared.
//!
//! Automatically disabled when `StagedDirectory` (`crate::memory::staged::active()`)
//! is active on non-ReBAR GPUs.
//!
//! `LARP_SEND_AS_PREPARED_PARTS`: maximum groups per call (`2..=8`, default `3`).
//! When unset/0, every hook is a single cached check with zero overhead.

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
        let on = match v.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "on" | "true" => true,
            "0" | "off" | "false" => false,
            other => {
                tracing::warn!(value = other, "LARP_SEND_AS_PREPARED: 0 or 1; anything else uses default (on)");
                true
            }
        };
        if on {
            tracing::info!(
                parts = parts(),
                min_weight = MIN_WEIGHT,
                "send as prepared (LARP_SEND_AS_PREPARED=1): splitting closed title submissions by halving weight"
            );
        } else {
            tracing::info!("send as prepared (LARP_SEND_AS_PREPARED=0): disabled");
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

fn parts() -> usize {
    static PARTS: OnceLock<usize> = OnceLock::new();
    *PARTS.get_or_init(|| {
        std::env::var("LARP_SEND_AS_PREPARED_PARTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(3usize)
            .clamp(2, 8)
    })
}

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
        for &(_, at, [row, rows, pitch]) in &d.backs {
            if row > 0 && rows > 0 {
                let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                s.writes.push((0, at, at.saturating_add(span)));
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
    if n < 2 {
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
    let (written, by_copy) = {
        let line = super::line();
        (line.written.clone(), line.by_copy.clone())
    };
    let sums: Vec<Summary> = hosts.iter().map(|h| summary(h, Some((&written, &by_copy)))).collect();
    let total: u64 = sums.iter().map(|s| s.weight).sum();
    if total < MIN_WEIGHT {
        return vec![0, n];
    }
    let p = parts();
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

/// Called from `crate::queue::submit_cut` for immediate late submissions.
/// Returns `false` when disabled (caller uses normal path).
pub(crate) fn execute(host: &super::Host, lists: &[This], queue: usize, title_queue: usize) -> bool {
    if !active() {
        return false;
    }
    let bounds = plan(lists);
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
