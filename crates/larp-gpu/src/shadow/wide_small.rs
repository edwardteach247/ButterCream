//! `LARP_WIDE_SMALL` (default ON; `0`/`off`/`false`/`no` disables; `W9C+-3` /
//! `57-larp-more-better v0.6.1`): cost-priced shadow refresh fan-out.
//!
//! Under [`THRESHOLD_NS`] (`60 µs`), jobs run inline on the calling thread
//! without waking worker threads. Above threshold, wakes one worker per
//! [`SHARE_NS`] (`60 µs`), clamped to `1..=min(jobs - 1, threads)`.

/// Fan-out cost floor (`60 µs`): work below this runs inline on the caller thread.
pub(crate) const THRESHOLD_NS: u64 = 60_000;

/// Work increment per additional helper woken above [`THRESHOLD_NS`].
pub(crate) const SHARE_NS: u64 = 60_000;

const SPAN_NS: u64 = 10_000;
const SPAN_PS: u64 = 100;
const PIECE_NS: u64 = SPAN_NS;
const COPY_PS: u64 = 100;

/// Estimated work in nanoseconds (summed across threads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Work(pub(crate) u64);

fn weigh(count: usize, ns: u64, bytes: usize, ps: u64) -> u64 {
    (count as u64)
        .saturating_mul(ns)
        .saturating_add((bytes as u64).saturating_mul(ps) / 1000)
}

impl Work {
    /// `count` shadow refreshes totaling `bytes`.
    pub(crate) fn refreshes(count: usize, bytes: usize) -> Work {
        Work(weigh(count, SPAN_NS, bytes, SPAN_PS))
    }

    /// `count` memory copy/compare pieces totaling `bytes`.
    pub(crate) fn bytes(count: usize, bytes: usize) -> Work {
        Work(weigh(count, PIECE_NS, bytes, COPY_PS))
    }
}

/// Fan-out execution plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// Run every job inline on the calling thread.
    Here,
    /// Wake `n` helper threads; the caller takes remaining jobs.
    Wake(usize),
}

pub(crate) fn plan(small: bool, work: Work, jobs: usize, threads: usize) -> Plan {
    if jobs < 2 || threads == 0 {
        return Plan::Here;
    }
    let most = (jobs - 1).min(threads);
    if !small {
        return Plan::Wake(most);
    }
    if work.0 < THRESHOLD_NS {
        Plan::Here
    } else {
        Plan::Wake(((work.0 / SHARE_NS) as usize).clamp(1, most.max(1)))
    }
}

/// Whether cost-priced fan-out (`LARP_WIDE_SMALL`, default ON) is enabled.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_WIDE_SMALL").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            threshold_us = THRESHOLD_NS / 1000,
            share_us = SHARE_NS / 1000,
            helpers = super::wide_threads(),
            "shadow wide: cost-priced worker fan-out (LARP_WIDE_SMALL)"
        );
        on
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Job, wide_with};
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::ThreadId;
    use std::time::{Duration, Instant};

    fn priced(n: u64) -> Work {
        Work(n * THRESHOLD_NS)
    }

    fn small() -> Work {
        Work(THRESHOLD_NS / 4)
    }

    #[test]
    fn the_estimate_counts_items_and_bytes() {
        let threads = 3;
        let p = |work: Work, jobs: usize| plan(true, work, jobs, threads);
        assert_eq!(p(Work::refreshes(4, 4 * 4096), 4), Plan::Here);
        assert_eq!(p(Work::refreshes(5, 5 * 256), 5), Plan::Here);
        assert_eq!(p(Work::refreshes(60, 60 << 12), 60), Plan::Wake(threads));
        assert_ne!(p(Work::refreshes(4, 8 << 20), 4), Plan::Here);
        assert_ne!(p(Work::bytes(2, 1 << 20), 2), Plan::Here);
        assert_eq!(p(Work::bytes(2, 256 << 10), 2), Plan::Here);
        assert_eq!(p(priced(1), 100), Plan::Wake(1));
        assert_eq!(p(Work(THRESHOLD_NS + 1), 100), Plan::Wake(1));
        assert_eq!(p(priced(2), 100), Plan::Wake(2));
        assert_eq!(p(priced(1000), 100), Plan::Wake(threads));
        assert_eq!(p(priced(1000), 2), Plan::Wake(1));
        assert_eq!(p(priced(1000), 1), Plan::Here);
        assert_eq!(p(priced(1000), 0), Plan::Here);
        assert_eq!(plan(false, small(), 9, threads), Plan::Wake(threads));
        assert_eq!(plan(false, small(), 2, threads), Plan::Wake(1));
        assert_eq!(plan(false, priced(1000), 1, threads), Plan::Here);
        assert_eq!(p(Work::bytes(usize::MAX, usize::MAX), 100), Plan::Wake(threads));
    }

    fn noting(n: usize) -> (Vec<Job>, Arc<Mutex<Vec<ThreadId>>>) {
        let ran: Arc<Mutex<Vec<ThreadId>>> = Arc::default();
        let jobs = (0..n)
            .map(|_| {
                let ran = ran.clone();
                Box::new(move || ran.lock().unwrap().push(std::thread::current().id())) as Job
            })
            .collect();
        (jobs, ran)
    }

    #[test]
    fn small_work_runs_here() {
        let me = std::thread::current().id();
        let (jobs, ran) = noting(5);
        wide_with(true, small(), jobs);
        let ran = ran.lock().unwrap();
        assert_eq!(ran.len(), 5);
        assert_eq!(ran.iter().collect::<HashSet<_>>(), HashSet::from([&me]));
    }

    #[test]
    fn every_job_runs_once() {
        for (on, work) in [
            (false, small()),
            (true, small()),
            (true, priced(1)),
            (true, priced(2)),
            (true, priced(100)),
        ] {
            for n in [0usize, 1, 2, 3, 4, 9, 64] {
                let runs: Arc<Vec<AtomicUsize>> =
                    Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
                let jobs: Vec<Job> = (0..n)
                    .map(|i| {
                        let r = runs.clone();
                        Box::new(move || {
                            r[i].fetch_add(1, Ordering::Relaxed);
                        }) as Job
                    })
                    .collect();
                wide_with(on, work, jobs);
                assert!(runs.iter().all(|r| r.load(Ordering::Relaxed) == 1));
            }
        }
    }

    #[test]
    fn the_join_waits_for_every_job() {
        for _ in 0..20 {
            let second_done = Arc::new(AtomicBool::new(false));
            let all = Arc::new(AtomicUsize::new(0));
            let (s1, s2, a1, a2) = (
                second_done.clone(),
                second_done.clone(),
                all.clone(),
                all.clone(),
            );
            let jobs: Vec<Job> = vec![
                Box::new(move || {
                    let began = Instant::now();
                    while !s1.load(Ordering::Acquire) && began.elapsed() < Duration::from_millis(200) {
                        std::hint::spin_loop();
                    }
                    std::thread::sleep(Duration::from_micros(100));
                    a1.fetch_add(1, Ordering::AcqRel);
                }),
                Box::new(move || {
                    s2.store(true, Ordering::Release);
                    a2.fetch_add(1, Ordering::AcqRel);
                }),
            ];
            wide_with(true, priced(1), jobs);
            assert_eq!(all.load(Ordering::Acquire), 2);
        }
    }
}
