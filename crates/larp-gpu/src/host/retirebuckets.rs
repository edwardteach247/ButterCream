//! `LARP_RETIRE_BUCKETS` (default ON; `=0` / `=off` disables): objects let go
//! while a submission may still use them wait in one bucket per submission
//! number instead of one flat list ([`super::retire`], [`super::retire_release`]).
//!
//! Title threads read the submission number before taking the lock, so arrival
//! order is nearly but not quite sorted; the flat list had to be scanned whole
//! on every [`super::bury`] while title threads waited to retire. Here a push
//! goes straight to the newest bucket (O(1)) and a drain pops only finished
//! buckets from the front (O(ready)), preserving submission order (ties in
//! arrival order) and recycling emptied bucket `Vec`s up to [`RetirementQueue::SPARE`].
//!
//! Includes Atlas Package (Atlas C11 / Darner #274) — GPL-3.0-or-later.

use std::collections::BTreeMap;
use std::sync::Mutex;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};

use super::{ReleaseEntry, Retired};

/// Whether `LARP_RETIRE_BUCKETS` is enabled (default ON).
#[inline]
pub(super) fn on() -> bool {
    crate::perf_flags::retire_buckets()
}

/// Retired objects grouped by the submission number they wait for.
pub(super) struct RetirementQueue<T> {
    buckets: BTreeMap<u64, Vec<T>>,
    spare: Vec<Vec<T>>,
    len: usize,
}

impl<T> RetirementQueue<T> {
    const SPARE: usize = 64;

    const fn new() -> Self {
        Self {
            buckets: BTreeMap::new(),
            spare: Vec::new(),
            len: 0,
        }
    }

    fn push(&mut self, at: u64, object: T) {
        self.len += 1;
        // Most pushes target the newest submission number.
        if let Some(mut last) = self.buckets.last_entry()
            && *last.key() == at
        {
            last.get_mut().push(object);
            return;
        }
        let spare = &mut self.spare;
        self.buckets
            .entry(at)
            .or_insert_with(|| spare.pop().unwrap_or_default())
            .push(object);
    }

    fn len(&self) -> usize {
        self.len
    }

    /// Moves entries waiting for submissions `<= finished` into `done`, in
    /// submission order (ties in arrival order), without dropping them under lock.
    fn take_ready(&mut self, finished: u64, done: &mut Vec<(u64, T)>) {
        while let Some(first) = self.buckets.first_entry() {
            if *first.key() > finished {
                break;
            }
            let (at, mut bucket) = first.remove_entry();
            self.len -= bucket.len();
            done.extend(bucket.drain(..).map(|object| (at, object)));
            if self.spare.len() < Self::SPARE {
                self.spare.push(bucket);
            }
        }
    }
}

type Release = (usize, Box<dyn std::any::Any + Send>);
static RETIRED: Mutex<RetirementQueue<Retired>> = Mutex::new(RetirementQueue::new());
static RELEASE: Mutex<RetirementQueue<Release>> = Mutex::new(RetirementQueue::new());

/// Lock hold & lock wait telemetry (diagnostics builds only so Release pays
/// zero `QueryPerformanceCounter` overhead on every `retire` / `bury`).
#[cfg(feature = "diagnostics")]
static BURY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(feature = "diagnostics")]
static WAIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn count_time(a: &[AtomicU64; 3], since: std::time::Instant) {
    let ns = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
    a[0].fetch_add(1, Ordering::Relaxed);
    a[1].fetch_add(ns, Ordering::Relaxed);
    a[2].fetch_max(ns, Ordering::Relaxed);
}

/// Inserts a completion-bearing retired object into its submission bucket and
/// returns the new total queued count for the atomic fast-exit counter.
pub(super) fn retire(at: u64, object: Retired) -> usize {
    #[cfg(feature = "diagnostics")]
    let asked = std::time::Instant::now();
    let mut q = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    count_time(&WAIT, asked);
    q.push(at, object);
    q.len()
}

/// Inserts a release-only retired object into its submission bucket and
/// returns the new total queued count for the atomic fast-exit counter.
pub(super) fn retire_release(at: u64, bytes: usize, object: Box<dyn std::any::Any + Send>) -> usize {
    #[cfg(feature = "diagnostics")]
    let asked = std::time::Instant::now();
    let mut q = RELEASE.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    count_time(&WAIT, asked);
    q.push(at, (bytes, object));
    q.len()
}

/// Drains finished plain retired objects without dropping them under lock (or
/// inline), returning `(entries, remaining_count)` so `larp-land-*` can offload
/// COM `Release()` / `Evict()` onto `larp-reaper`.
pub(super) fn take_retired(finished: u64) -> (Vec<(u64, Retired)>, usize) {
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let mut done = Vec::new();
    let remaining = {
        let mut q = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        q.take_ready(finished, &mut done);
        q.len()
    };
    #[cfg(feature = "diagnostics")]
    count_time(&BURY, began);
    (done, remaining)
}

/// Drains finished plain retired objects (dropping them after releasing the
/// lock) and returns the remaining queued count.
pub(super) fn drain_retired(finished: u64) -> usize {
    let (done, remaining) = take_retired(finished);
    drop(done);
    remaining
}

/// Drains finished release-only retired objects for the bounded reaper,
/// returning `(entries, remaining_count)`.
pub(super) fn take_release(finished: u64) -> (Vec<ReleaseEntry>, usize) {
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let mut release = Vec::new();
    let remaining = {
        let mut q = RELEASE.lock().unwrap_or_else(|e| e.into_inner());
        q.take_ready(finished, &mut release);
        q.len()
    };
    #[cfg(feature = "diagnostics")]
    count_time(&BURY, began);
    let entries = release
        .into_iter()
        .map(|(at, (bytes, object))| (at, bytes, object))
        .collect();
    (entries, remaining)
}

/// Objects waiting in the buckets.
pub(super) fn waiting() -> usize {
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).len()
        + RELEASE.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Diagnostics line reporting retirement-bucket lock hold and wait times.
#[cfg(feature = "diagnostics")]
pub(super) fn line() {
    if !on() {
        return;
    }
    let [b, w] = [&BURY, &WAIT].map(|a| a.each_ref().map(|x| x.swap(0, Ordering::Relaxed)));
    if b[0] == 0 && w[0] == 0 {
        return;
    }
    tracing::info!(
        bury_calls = b[0],
        bury_us_mean = format_args!("{:.1}", b[1] as f64 / 1e3 / b[0].max(1) as f64),
        bury_us_most = format_args!("{:.1}", b[2] as f64 / 1e3),
        retire_lock_waits = w[0],
        retire_wait_ns_mean = format_args!("{:.0}", w[1] as f64 / w[0].max(1) as f64),
        retire_wait_us_most = format_args!("{:.1}", w[2] as f64 / 1e3),
        "host retirement buckets since the last line (LARP_RETIRE_BUCKETS)"
    );
}

#[cfg(test)]
mod tests {
    use super::RetirementQueue;

    #[test]
    fn leaves_in_submission_order_ties_in_arrival_order() {
        let mut q = RetirementQueue::new();
        for (at, v) in [(5, 'a'), (5, 'b'), (3, 'c'), (6, 'd'), (5, 'e'), (4, 'f')] {
            q.push(at, v);
        }
        assert_eq!(q.len(), 6);
        let mut done = Vec::new();
        q.take_ready(5, &mut done);
        assert_eq!(done, vec![(3, 'c'), (4, 'f'), (5, 'a'), (5, 'b'), (5, 'e')]);
        assert_eq!(q.len(), 1);
        done.clear();
        q.take_ready(5, &mut done);
        assert!(done.is_empty());
        q.take_ready(6, &mut done);
        assert_eq!(done, vec![(6, 'd')]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn nothing_before_its_submission_finished() {
        let mut q = RetirementQueue::new();
        q.push(10, 1);
        let mut done = Vec::new();
        q.take_ready(9, &mut done);
        assert!(done.is_empty());
        assert_eq!(q.len(), 1);
    }

    #[test]
    fn emptied_buckets_are_reused_up_to_the_cap() {
        let mut q = RetirementQueue::new();
        for at in 0..200 {
            q.push(at, at);
        }
        let mut done = Vec::new();
        q.take_ready(199, &mut done);
        assert_eq!(done.len(), 200);
        assert_eq!(q.spare.len(), RetirementQueue::<u64>::SPARE);
        q.push(500, 1);
        assert_eq!(q.spare.len(), RetirementQueue::<u64>::SPARE - 1);
    }

    #[test]
    fn take_ready_transfers_ownership_without_dropping() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountDrop(Arc<AtomicUsize>);
        impl Drop for CountDrop {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Release);
            }
        }

        let dropped = Arc::new(AtomicUsize::new(0));
        let mut q = RetirementQueue::new();
        q.push(1, CountDrop(Arc::clone(&dropped)));
        q.push(2, CountDrop(Arc::clone(&dropped)));
        let mut done = Vec::new();
        q.take_ready(1, &mut done);
        assert_eq!(done.len(), 1);
        assert_eq!(q.len(), 1);
        assert_eq!(
            dropped.load(Ordering::Acquire),
            0,
            "take_ready must transfer ownership so callers can drop off-thread"
        );
        drop(done);
        assert_eq!(dropped.load(Ordering::Acquire), 1);
        drop(q);
        assert_eq!(dropped.load(Ordering::Acquire), 2);
    }
}
