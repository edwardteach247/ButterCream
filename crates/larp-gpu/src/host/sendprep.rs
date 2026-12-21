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

use std::cell::{RefCell, UnsafeCell};
use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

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

// ---------------------------------------------------------------------------
// `V6-E1` Lock-Free `SubmittedFences` + SPSC Submit Ring (`LARP_SPSC_SUBMIT=0|1`)
// ---------------------------------------------------------------------------

static SPSC_SUBMIT_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn parse_spsc_submit_flag(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no")
    )
}

/// Feature gate `LARP_SPSC_SUBMIT=0|1` (default `1` after V6 `infgpu` A/B).
/// Enables lock-free [`SubmittedFences`] publication/reads on `Host`.
/// Note: `Host::lock_submitted()` intentionally retains `Mutex` mutual exclusion
/// while `Host::submit`, `execute_present_copy`, and `send_frame` remain
/// multi-producer callers over `QUEUE_RINGS` (which is already SPSC).
#[inline(always)]
pub(crate) fn spsc_submit_enabled() -> bool {
    match SPSC_SUBMIT_CACHE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_spsc_submit_enabled(),
    }
}

#[cold]
#[inline(never)]
fn init_spsc_submit_enabled() -> bool {
    let raw = std::env::var("LARP_SPSC_SUBMIT").ok();
    let on = parse_spsc_submit_flag(raw.as_deref());
    SPSC_SUBMIT_CACHE.store(if on { 2 } else { 1 }, Relaxed);
    tracing::info!(on, "sendprep: lock-free SubmittedFences (LARP_SPSC_SUBMIT)");
    on
}

#[repr(align(64))]
struct CachePadded<T>(T);

const _: () = {
    assert!(std::mem::align_of::<CachePadded<AtomicUsize>>() >= 64);
    assert!(std::mem::size_of::<CachePadded<AtomicUsize>>() % 64 == 0);
    assert!(std::mem::size_of::<CachePadded<AtomicU64>>() % 64 == 0);
};

/// Default capacity of the host submission ring (256 entries = 4 KiB for [`SubmitEntry`]).
pub(crate) const DEFAULT_SUBMIT_RING_CAP: usize = 256;
/// Number of host submission queues tracked by [`SubmittedFences`] (`[GFX, CMP]`).
pub(crate) const SUBMIT_QUEUE_COUNT: usize = 2;

/// Compact 16-byte submission metadata record queued through [`SpscSubmitRing`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SubmitEntry {
    pub(crate) queue: u8,
    pub(crate) flags: u8,
    pub(crate) _pad: u16,
    pub(crate) list_count: u32,
    pub(crate) fence: u64,
}

/// Lock-free cache-line-padded mirror of the `[u64; 2]` submitted fence array
/// on `Host` (enabled via `LARP_SPSC_SUBMIT=1`, default OFF).
pub(crate) struct SubmittedFences {
    queues: [CachePadded<AtomicU64>; SUBMIT_QUEUE_COUNT],
}

impl Default for SubmittedFences {
    fn default() -> Self {
        Self::new()
    }
}

impl SubmittedFences {
    pub(crate) const fn new() -> Self {
        Self {
            queues: [const { CachePadded(AtomicU64::new(0)) }; SUBMIT_QUEUE_COUNT],
        }
    }

    #[inline(always)]
    pub(crate) fn load(&self, queue: usize) -> u64 {
        assert!(queue < SUBMIT_QUEUE_COUNT, "SubmittedFences queue index out of range");
        self.queues[queue].0.load(Acquire)
    }

    #[inline(always)]
    pub(crate) fn publish_max(&self, queue: usize, fence: u64) -> u64 {
        assert!(queue < SUBMIT_QUEUE_COUNT, "SubmittedFences queue index out of range");
        self.queues[queue].0.fetch_max(fence, AcqRel)
    }
}

/// Bounded lock-free single-producer / single-consumer ring buffer with
/// cache-line-padded `head` and `tail` indices and `Acquire`/`Release` ordering.
///
/// Call [`SpscSubmitRing::split`] to obtain a compile-time-enforced exclusive
/// `(SpscSubmitProducer<T>, SpscSubmitConsumer<T>)` pair.
pub(crate) struct SpscSubmitRing<T> {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    mask: usize,
    cap: usize,
    buffer: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// SAFETY: Concurrent access is restricted to one producer (`&mut SpscSubmitProducer`)
// and one consumer (`&mut SpscSubmitConsumer`) sharing disjoint ring slots ordered
// via `Acquire`/`Release` on `head` and `tail`.
unsafe impl<T: Send> Send for SpscSubmitRing<T> {}
unsafe impl<T: Send> Sync for SpscSubmitRing<T> {}

impl<T> SpscSubmitRing<T> {
    /// Creates a ring with capacity rounded up to the next power of two (`>= 2`).
    pub(crate) fn new(min_capacity: usize) -> Self {
        let cap = min_capacity
            .max(2)
            .checked_next_power_of_two()
            .expect("SpscSubmitRing capacity overflow");
        let mut buffer = Vec::with_capacity(cap);
        buffer.resize_with(cap, || UnsafeCell::new(MaybeUninit::uninit()));
        Self {
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            mask: cap - 1,
            cap,
            buffer: buffer.into_boxed_slice(),
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn capacity(&self) -> usize {
        self.cap
    }

    /// Approximate queue depth safe for concurrent observation (`0..=capacity()`).
    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        // Load `head` before `tail` so `tail.wrapping_sub(head)` never underflows.
        let head = self.head.0.load(Acquire);
        let tail = self.tail.0.load(Acquire);
        tail.wrapping_sub(head).min(self.cap)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_full(&self) -> bool {
        self.len() == self.cap
    }

    /// Consumes the ring and splits it into exclusive producer and consumer halves.
    pub(crate) fn split(self) -> (SpscSubmitProducer<T>, SpscSubmitConsumer<T>) {
        let head = self.head.0.load(Relaxed);
        let tail = self.tail.0.load(Relaxed);
        let ring = Arc::new(self);
        let producer = SpscSubmitProducer { ring: Arc::clone(&ring), head_cache: head };
        let consumer = SpscSubmitConsumer { ring, tail_cache: tail };
        (producer, consumer)
    }

    /// Exclusive single-owner push before splitting (zero atomics).
    #[cfg(test)]
    #[inline]
    pub(crate) fn try_push_exclusive(&mut self, value: T) -> Result<(), T> {
        let head = *self.head.0.get_mut();
        let tail = *self.tail.0.get_mut();
        if tail.wrapping_sub(head) == self.cap {
            return Err(value);
        }
        // SAFETY: slot `tail & mask` is vacant and `&mut self` proves exclusivity.
        unsafe {
            (*self.buffer[tail & self.mask].get()).write(value);
        }
        *self.tail.0.get_mut() = tail.wrapping_add(1);
        Ok(())
    }

    /// Exclusive single-owner pop before splitting (zero atomics).
    #[cfg(test)]
    #[inline]
    pub(crate) fn try_pop_exclusive(&mut self) -> Option<T> {
        let head = *self.head.0.get_mut();
        let tail = *self.tail.0.get_mut();
        if tail == head {
            return None;
        }
        // SAFETY: slot `head & mask` is initialized and `&mut self` proves exclusivity.
        let value = unsafe { (*self.buffer[head & self.mask].get()).assume_init_read() };
        *self.head.0.get_mut() = head.wrapping_add(1);
        Some(value)
    }
}

impl<T> Drop for SpscSubmitRing<T> {
    fn drop(&mut self) {
        let mut head = *self.head.0.get_mut();
        let tail = *self.tail.0.get_mut();
        while head != tail {
            // SAFETY: `[head, tail)` holds initialized `T` values and `&mut self`
            // guarantees no producer or consumer remains alive.
            unsafe {
                (*self.buffer[head & self.mask].get()).assume_init_drop();
            }
            head = head.wrapping_add(1);
        }
    }
}

/// Exclusive producer handle for [`SpscSubmitRing`].
pub(crate) struct SpscSubmitProducer<T> {
    ring: Arc<SpscSubmitRing<T>>,
    head_cache: usize,
}

impl<T> SpscSubmitProducer<T> {
    /// Attempts to enqueue `value` without blocking. Returns `Err(value)` when full.
    #[inline]
    pub(crate) fn try_push(&mut self, value: T) -> Result<(), T> {
        let tail = self.ring.tail.0.load(Relaxed);
        if tail.wrapping_sub(self.head_cache) >= self.ring.cap {
            // Synchronize with consumer's `Release` store to `head` before reusing slot.
            self.head_cache = self.ring.head.0.load(Acquire);
            if tail.wrapping_sub(self.head_cache) >= self.ring.cap {
                return Err(value);
            }
        }
        // SAFETY: slot `tail & mask` is free because `tail - head < cap`.
        unsafe {
            (*self.ring.buffer[tail & self.ring.mask].get()).write(value);
        }
        // Publish slot write before updating `tail`.
        self.ring.tail.0.store(tail.wrapping_add(1), Release);
        Ok(())
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn capacity(&self) -> usize {
        self.ring.capacity()
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.ring.len()
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn is_full(&self) -> bool {
        self.ring.is_full()
    }
}

/// Exclusive consumer handle for [`SpscSubmitRing`].
pub(crate) struct SpscSubmitConsumer<T> {
    ring: Arc<SpscSubmitRing<T>>,
    tail_cache: usize,
}

impl<T> SpscSubmitConsumer<T> {
    /// True once the owning producer thread has dropped its handle.
    #[inline(always)]
    pub(crate) fn is_disconnected(&self) -> bool {
        Arc::strong_count(&self.ring) == 1
    }

    /// Attempts to dequeue one element without blocking.
    #[cfg(test)]
    #[inline]
    pub(crate) fn try_pop(&mut self) -> Option<T> {
        let head = self.ring.head.0.load(Relaxed);
        if self.tail_cache == head {
            // Synchronize with producer's `Release` store to `tail` before reading slot.
            self.tail_cache = self.ring.tail.0.load(Acquire);
            if self.tail_cache == head {
                return None;
            }
        }
        // SAFETY: slot `head & mask` was initialized before `tail` advanced.
        let value = unsafe { (*self.ring.buffer[head & self.ring.mask].get()).assume_init_read() };
        // Release slot back to producer after read completes.
        self.ring.head.0.store(head.wrapping_add(1), Release);
        Some(value)
    }

    /// Dequeues up to `max` elements with a single `Acquire` load and a single `Release` store.
    #[inline]
    pub(crate) fn try_pop_batch(&mut self, out: &mut Vec<T>, max: usize) -> usize {
        if max == 0 {
            return 0;
        }
        let head = self.ring.head.0.load(Relaxed);
        let mut avail = self.tail_cache.wrapping_sub(head);
        if avail == 0 {
            self.tail_cache = self.ring.tail.0.load(Acquire);
            avail = self.tail_cache.wrapping_sub(head);
            if avail == 0 {
                return 0;
            }
        }
        let count = avail.min(max);
        out.reserve(count);
        for i in 0..count {
            let idx = head.wrapping_add(i) & self.ring.mask;
            // SAFETY: slot `idx` lies within `[head, tail_cache)` published with `Release`.
            let value = unsafe { (*self.ring.buffer[idx].get()).assume_init_read() };
            out.push(value);
        }
        self.ring.head.0.store(head.wrapping_add(count), Release);
        count
    }

    /// Borrows the front element without removing it.
    #[cfg(test)]
    #[inline]
    pub(crate) fn peek(&mut self) -> Option<&T> {
        let head = self.ring.head.0.load(Relaxed);
        if self.tail_cache == head {
            self.tail_cache = self.ring.tail.0.load(Acquire);
            if self.tail_cache == head {
                return None;
            }
        }
        // SAFETY: `&mut self` prevents concurrent `try_pop` and producer cannot
        // overwrite `head` until we advance `self.ring.head`.
        Some(unsafe { (*self.ring.buffer[head & self.ring.mask].get()).assume_init_ref() })
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn capacity(&self) -> usize {
        self.ring.capacity()
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.ring.len()
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn is_full(&self) -> bool {
        self.ring.is_full()
    }
}

// ---------------------------------------------------------------------------
// Per-Thread Zero-Mutex `SpscSubmitRing` Handoff to `larp-relay`
// ---------------------------------------------------------------------------

static SPSC_ENQUEUED: AtomicU64 = AtomicU64::new(0);
static SPSC_DRAINED: AtomicU64 = AtomicU64::new(0);
static SPSC_FALLBACK: AtomicU64 = AtomicU64::new(0);
static RING_HITS: AtomicU64 = AtomicU64::new(0);
static MUTEX_BYPASSED: AtomicU64 = AtomicU64::new(0);

static SPSC_HAS_NEW_CONSUMERS: AtomicBool = AtomicBool::new(false);
static SPSC_PENDING_CONSUMERS: std::sync::Mutex<Vec<SpscSubmitConsumer<SubmitEntry>>> =
    std::sync::Mutex::new(Vec::new());
static SPSC_ACTIVE_CONSUMERS: std::sync::Mutex<Vec<SpscSubmitConsumer<SubmitEntry>>> =
    std::sync::Mutex::new(Vec::new());
static SPSC_LOG_EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
static SPSC_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static TLS_SUBMIT_PRODUCER: RefCell<Option<SpscSubmitProducer<SubmitEntry>>> =
        const { RefCell::new(None) };
}

/// Records a lock-free ring fast-path hit (e.g. `SubmittedFences` or `push_mpsc`).
#[inline(always)]
pub(crate) fn note_ring_hit(bypassed_mutex: bool) {
    RING_HITS.fetch_add(1, Relaxed);
    if bypassed_mutex {
        MUTEX_BYPASSED.fetch_add(1, Relaxed);
    }
}

/// Enqueues submission metadata onto the calling thread's dedicated zero-mutex
/// [`SpscSubmitRing`] consumed exclusively by `larp-relay`.
#[inline]
pub(crate) fn spsc_enqueue_submit(entry: SubmitEntry) {
    if !spsc_submit_enabled() {
        return;
    }
    let pushed = TLS_SUBMIT_PRODUCER.with(|cell| {
        let mut guard = cell.borrow_mut();
        let prod = guard.get_or_insert_with(|| {
            let (prod, cons) = SpscSubmitRing::<SubmitEntry>::new(DEFAULT_SUBMIT_RING_CAP).split();
            SPSC_PENDING_CONSUMERS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(cons);
            SPSC_HAS_NEW_CONSUMERS.store(true, Release);
            prod
        });
        prod.try_push(entry).is_ok()
    });
    if pushed {
        SPSC_ENQUEUED.fetch_add(1, Relaxed);
        MUTEX_BYPASSED.fetch_add(1, Relaxed);
    } else {
        SPSC_FALLBACK.fetch_add(1, Relaxed);
    }
}

/// Drains all registered per-thread [`SpscSubmitRing`] consumers (called by the
/// single `larp-relay` consumer thread). Reaps disconnected empty rings cleanly.
pub(crate) fn spsc_drain_submits(out: &mut Vec<SubmitEntry>, max_per_ring: usize) -> usize {
    let mut active = SPSC_ACTIVE_CONSUMERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if SPSC_HAS_NEW_CONSUMERS.load(Acquire) {
        let mut pending = SPSC_PENDING_CONSUMERS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        active.extend(pending.drain(..));
        SPSC_HAS_NEW_CONSUMERS.store(false, Release);
    }
    if active.is_empty() {
        return 0;
    }
    let mut total = 0usize;
    let mut i = 0usize;
    while i < active.len() {
        let got = active[i].try_pop_batch(out, max_per_ring);
        total += got;
        if got == 0 && active[i].is_disconnected() {
            active.swap_remove(i);
        } else {
            i += 1;
        }
    }
    if total > 0 {
        SPSC_DRAINED.fetch_add(total as u64, Relaxed);
    }
    total
}

/// Periodic 5-second telemetry for `LARP_SPSC_SUBMIT` and `LARP_LOCKFREE_QUEUE_RINGS`.
pub(crate) fn maybe_log_spsc_stats() {
    let spsc_on = spsc_submit_enabled();
    let lf_on = super::frame_arena::lockfree_queue_rings_enabled();
    if !spsc_on && !lf_on {
        return;
    }
    let now_ms = SPSC_LOG_EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let prev = SPSC_LAST_LOG_MS.load(Relaxed);
    if now_ms.saturating_sub(prev) < 5_000 {
        return;
    }
    if SPSC_LAST_LOG_MS
        .compare_exchange(prev, now_ms, Relaxed, Relaxed)
        .is_ok()
    {
        let qstats = super::frame_arena::queue_rings_stats();
        tracing::info!(
            target: "larp_gpu::sendprep",
            spsc_on,
            lf_rings_on = lf_on,
            spsc_enqueued = SPSC_ENQUEUED.load(Relaxed),
            spsc_drained = SPSC_DRAINED.load(Relaxed),
            spsc_fallback = SPSC_FALLBACK.load(Relaxed),
            ring_hits = RING_HITS.load(Relaxed),
            mutex_bypassed = MUTEX_BYPASSED.load(Relaxed),
            gfx_mpsc_pushes = qstats[0].0,
            gfx_mpsc_overflow = qstats[0].1,
            gfx_mpsc_drained = qstats[0].2,
            cmp_mpsc_pushes = qstats[1].0,
            cmp_mpsc_overflow = qstats[1].1,
            cmp_mpsc_drained = qstats[1].2,
            "sendprep ring stats"
        );
    }
}

#[cfg(test)]
pub(crate) fn spsc_stats_snapshot() -> (u64, u64, u64, u64, u64) {
    (
        SPSC_ENQUEUED.load(Relaxed),
        SPSC_DRAINED.load(Relaxed),
        SPSC_FALLBACK.load(Relaxed),
        RING_HITS.load(Relaxed),
        MUTEX_BYPASSED.load(Relaxed),
    )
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

    #[test]
    fn spsc_ring_wraparound_full_empty_batch_pop_and_fences() {
        let mut ring = SpscSubmitRing::<u64>::new(3);
        assert_eq!(ring.capacity(), 4);
        assert!(ring.is_empty());
        assert!(!ring.is_full());

        assert_eq!(ring.try_push_exclusive(10), Ok(()));
        assert_eq!(ring.try_push_exclusive(20), Ok(()));
        assert_eq!(ring.try_pop_exclusive(), Some(10));
        assert_eq!(ring.try_pop_exclusive(), Some(20));
        assert_eq!(ring.try_pop_exclusive(), None);

        let (mut prod, mut cons) = ring.split();
        assert_eq!(prod.capacity(), 4);
        assert_eq!(cons.capacity(), 4);
        assert!(prod.is_empty());
        assert!(!prod.is_full());

        for round in 0..10u64 {
            for i in 0..4u64 {
                assert_eq!(prod.try_push(round * 10 + i), Ok(()));
            }
            assert!(prod.is_full());
            assert!(cons.is_full());
            assert_eq!(prod.try_push(999), Err(999));
            assert_eq!(cons.peek(), Some(&(round * 10)));
            let mut batch = Vec::new();
            assert_eq!(cons.try_pop_batch(&mut batch, 3), 3);
            assert_eq!(batch, vec![round * 10, round * 10 + 1, round * 10 + 2]);
            assert_eq!(cons.len(), 1);
            assert_eq!(prod.len(), 1);
            assert_eq!(cons.try_pop(), Some(round * 10 + 3));
            assert!(cons.is_empty());
            assert_eq!(cons.try_pop(), None);
        }

        let fences = SubmittedFences::default();
        assert_eq!(fences.load(0), 0);
        assert_eq!(fences.publish_max(0, 42), 0);
        assert_eq!(fences.publish_max(0, 12), 42);
        assert_eq!(fences.load(0), 42);
        assert_eq!(fences.publish_max(1, 99), 0);
        assert_eq!(fences.load(1), 99);
    }

    #[test]
    fn spsc_ring_drop_cleans_unpopped_items_and_separates_cache_lines() {
        struct DropTracker(Arc<AtomicUsize>);
        impl Drop for DropTracker {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let ring = SpscSubmitRing::<DropTracker>::new(8);
        let head_addr = std::ptr::addr_of!(ring.head) as usize;
        let tail_addr = std::ptr::addr_of!(ring.tail) as usize;
        assert!(tail_addr.abs_diff(head_addr) >= 64);

        let (mut prod, mut cons) = ring.split();
        for _ in 0..5 {
            assert!(prod.try_push(DropTracker(Arc::clone(&drops))).is_ok());
        }
        drop(cons.try_pop());
        drop(cons.try_pop());
        assert_eq!(drops.load(Relaxed), 2);
        drop(prod);
        drop(cons);
        assert_eq!(drops.load(Relaxed), 5);

        // Zero-sized payload sanity check.
        let (mut zp, mut zc) = SpscSubmitRing::<()>::new(DEFAULT_SUBMIT_RING_CAP).split();
        assert_eq!(zp.try_push(()), Ok(()));
        assert_eq!(zc.try_pop(), Some(()));
    }

    #[test]
    fn parse_spsc_submit_flag_defaults_off() {
        assert!(parse_spsc_submit_flag(None));
        assert!(parse_spsc_submit_flag(Some("")));
        assert!(!parse_spsc_submit_flag(Some("0")));
        assert!(!parse_spsc_submit_flag(Some("off")));
        assert!(!parse_spsc_submit_flag(Some("false")));
        assert!(!parse_spsc_submit_flag(Some("NO")));
        assert!(parse_spsc_submit_flag(Some("1")));
        assert!(parse_spsc_submit_flag(Some(" true ")));
        assert!(parse_spsc_submit_flag(Some("ON")));
        assert!(parse_spsc_submit_flag(Some("yes")));
    }

    #[test]
    fn spsc_ring_concurrent_producer_consumer_preserves_fifo() {
        const TOTAL: u64 = 150_000;
        let (mut prod, mut cons) = SpscSubmitRing::<SubmitEntry>::new(64).split();

        let producer = std::thread::spawn(move || {
            for seq in 0..TOTAL {
                let mut entry = SubmitEntry {
                    queue: (seq & 1) as u8,
                    flags: (seq & 0xFF) as u8,
                    _pad: 0,
                    list_count: ((seq % 16) + 1) as u32,
                    fence: seq + 1,
                };
                loop {
                    match prod.try_push(entry) {
                        Ok(()) => break,
                        Err(back) => {
                            entry = back;
                            std::hint::spin_loop();
                        }
                    }
                }
            }
        });

        let consumer = std::thread::spawn(move || {
            for expected in 0..TOTAL {
                let item = loop {
                    if let Some(v) = cons.try_pop() {
                        break v;
                    }
                    std::hint::spin_loop();
                };
                assert_eq!(item.fence, expected + 1);
                assert_eq!(item.queue, (expected & 1) as u8);
                assert_eq!(item.flags, (expected & 0xFF) as u8);
                assert_eq!(item._pad, 0);
                assert_eq!(item.list_count, ((expected % 16) + 1) as u32);
            }
            assert!(cons.is_empty());
        });

        producer.join().expect("SPSC producer completed");
        consumer.join().expect("SPSC consumer completed");
    }

    #[test]
    fn tls_spsc_handoff_enqueues_drains_and_reaps_disconnected_producer() {
        let mut drained = Vec::new();
        let (enq0, dr0, _, _, bypass0) = spsc_stats_snapshot();
        let handle = std::thread::spawn(|| {
            if !spsc_submit_enabled() {
                return false;
            }
            for seq in 0..16u64 {
                spsc_enqueue_submit(SubmitEntry {
                    queue: (seq & 1) as u8,
                    flags: 0,
                    _pad: 0,
                    list_count: 1,
                    fence: 500 + seq,
                });
            }
            true
        });
        let ran = handle.join().expect("producer thread completed");
        if ran {
            let mut got = 0usize;
            for _ in 0..4 {
                got += spsc_drain_submits(&mut drained, 64);
            }
            assert!(got >= 16, "expected >= 16 drained entries, got {got}");
            assert!(drained.iter().any(|e| e.fence == 500));
            assert!(drained.iter().any(|e| e.fence == 515));
            let (enq1, dr1, _, _, bypass1) = spsc_stats_snapshot();
            assert!(enq1 >= enq0 + 16);
            assert!(dr1 >= dr0 + 16);
            assert!(bypass1 >= bypass0 + 16);
        }
    }
}
