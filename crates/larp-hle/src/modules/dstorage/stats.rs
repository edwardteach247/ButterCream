//! Diagnostics builds: what the storage requests are and where their time
//! goes, printed with the GPU side's report every five seconds
//! (`larp_gpu::on_report`). Requests by kind (zlib, BCPack by BC format,
//! both, plain) with their destination bytes, destination sizes, the
//! sources (file or memory), each request's time by phase (exclusive:
//! the phase a stretch is in when it ends is charged it alone), the waits
//! (in the queue before a worker takes the request; from the title's
//! Submit to the status entry it polls), the queue's depth, the staging
//! refusals and the decoded-result store's counts. A release build keeps
//! the same calls, which do nothing.

/// Where a worker's time goes while it runs a request.
#[derive(Clone, Copy)]
pub(super) enum Phase {
    /// Reading the source file (or a memory source into a buffer).
    Read,
    Inflate,
    /// BCPack.
    Unpack,
    /// Writing the destination: everything in `into_destination` outside
    /// the decode it runs (page arrays, views, a buffer's copy).
    Write,
    /// Looking up and reading the decoded-result store, and copying a
    /// decoded result for it.
    Store,
}

/// How a request was served.
#[derive(Clone, Copy, Debug)]
pub(super) enum Served {
    /// No decoding: read (or copied) into the destination.
    Plain,
    /// Inflated and/or unpacked.
    Decoded,
    /// Its decoded bytes came from the store.
    Stored,
    Failed,
}

#[cfg(any(feature = "diagnostics", test))]
mod samples {
    /// Maximum retained queue/status observations per report interval (`#3056`).
    pub(super) const MAX_WAIT_SAMPLES: usize = 32 * 1024;

    pub(super) struct Samples {
        values: Vec<u32>,
        spare: Vec<u32>,
        seen: u64,
        worst: u32,
        random: u64,
    }

    impl Samples {
        pub(super) const fn new(seed: u64) -> Self {
            Self {
                values: Vec::new(),
                spare: Vec::new(),
                seen: 0,
                worst: 0,
                random: seed,
            }
        }

        pub(super) fn push(&mut self, us: u128) {
            let value = us.min(u128::from(u32::MAX)) as u32;
            self.seen = self.seen.saturating_add(1);
            self.worst = self.worst.max(value);
            if self.values.len() < MAX_WAIT_SAMPLES {
                self.values.push(value);
                return;
            }
            // Algorithm R: uniform bounded reservoir per report interval.
            self.random ^= self.random >> 12;
            self.random ^= self.random << 25;
            self.random ^= self.random >> 27;
            let slot = self.random.wrapping_mul(0x2545_f491_4f6c_dd1d) % self.seen;
            if slot < MAX_WAIT_SAMPLES as u64 {
                self.values[slot as usize] = value;
            }
        }

        pub(super) fn take(&mut self) -> (Vec<u32>, u64, u32) {
            std::mem::swap(&mut self.values, &mut self.spare);
            let values = std::mem::take(&mut self.spare);
            let seen = std::mem::take(&mut self.seen);
            let worst = std::mem::take(&mut self.worst);
            (values, seen, worst)
        }

        pub(super) fn recycle(&mut self, mut values: Vec<u32>) {
            values.clear();
            if values.capacity() > self.spare.capacity() {
                self.spare = values;
            }
        }
    }

    /// Per-interval wait reservoirs and counters merged under one mutex so
    /// status-only and read intervals drain cleanly before filtered `tracing::debug!`.
    pub(super) struct Interval {
        pub(super) since: std::time::Instant,
        pub(super) queue: Samples,
        pub(super) status: Samples,
        pub(super) depth: u64,
        pub(super) refused: u64,
        pub(super) failed: u64,
    }

    impl Interval {
        pub(super) fn new() -> Self {
            Self {
                since: std::time::Instant::now(),
                queue: Samples::new(0x9e37_79b9_7f4a_7c15),
                status: Samples::new(0xd1b5_4a32_d192_ed03),
                depth: 0,
                refused: 0,
                failed: 0,
            }
        }
    }

    pub(super) fn take_interval<const K: usize>(
        waits: &std::sync::Mutex<Option<Interval>>,
        counts: &[std::sync::atomic::AtomicU64; K],
    ) -> Option<(Interval, [u64; K])> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slot = waits.lock().unwrap_or_else(|e| e.into_inner());
        let interval = slot.take()?;
        let requests = counts.each_ref().map(|c| c.swap(0, Relaxed));
        if requests.iter().sum::<u64>() > 0 {
            *slot = Some(Interval::new());
        }
        Some((interval, requests))
    }

    pub(super) fn recycle_interval(
        waits: &std::sync::Mutex<Option<Interval>>,
        queue: Vec<u32>,
        status: Vec<u32>,
    ) {
        let mut slot = waits.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = slot.as_mut() {
            active.queue.recycle(queue);
            active.status.recycle(status);
        }
    }

    pub(super) fn format_spread(mut us: Vec<u32>, seen: u64, worst: u32) -> (String, Vec<u32>) {
        if us.is_empty() {
            return ("none".into(), us);
        }
        us.sort_unstable();
        let at = |q: f64| f64::from(us[((us.len() - 1) as f64 * q) as usize]) / 1e3;
        let text = format!(
            "median {:.2} ms, 99% {:.1}, worst {:.1} ({}/{} samples)",
            at(0.5),
            at(0.99),
            f64::from(worst) / 1e3,
            us.len(),
            seen
        );
        (text, us)
    }

    pub(super) fn busy_average(busy_ns: u64, seconds: f64) -> f64 {
        busy_ns as f64 / 1e9 / seconds.max(f64::EPSILON)
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        use super::{
            Interval, MAX_WAIT_SAMPLES, Samples, busy_average, format_spread, recycle_interval,
            take_interval,
        };

        #[test]
        fn wait_samples_use_a_bounded_reservoir_and_report_total_count() {
            const OBSERVATIONS: u64 = 100_000;
            let mut samples = Samples::new(0x1234_5678_9abc_def0);
            for value in 0..OBSERVATIONS {
                samples.push(u128::from(value));
            }
            assert_eq!(samples.values.len(), MAX_WAIT_SAMPLES);
            assert!(samples.values.capacity() <= MAX_WAIT_SAMPLES);
            assert_eq!(samples.seen, OBSERVATIONS);
            let (values, seen, worst) = samples.take();
            assert_eq!(values.len(), MAX_WAIT_SAMPLES);
            assert_eq!(seen, OBSERVATIONS);
            assert_eq!(worst, (OBSERVATIONS - 1) as u32);
            samples.push(OBSERVATIONS.into());
            samples.recycle(values);
            let (next, next_seen, next_worst) = samples.take();
            assert_eq!((next.len(), next_seen, next_worst), (1, 1, OBSERVATIONS as u32));
            samples.recycle(next);
        }

        #[test]
        fn wait_intervals_drain_status_only_and_read_intervals_without_debug_logging() {
            let counts = [const { AtomicU64::new(0) }; 2];
            let waits = Mutex::new(None);
            {
                let mut slot = waits.lock().unwrap();
                let iv = slot.get_or_insert_with(Interval::new);
                iv.status.push(420);
                iv.refused = 2;
            }
            let (status_only, reqs) = take_interval(&waits, &counts).unwrap();
            assert_eq!(reqs, [0, 0]);
            assert_eq!(status_only.refused, 2);
            let (q, _, _) = {
                let mut iv = status_only;
                let q = iv.queue.take();
                let (s_vals, s_seen, s_worst) = iv.status.take();
                let (s_text, s_vals) = format_spread(s_vals, s_seen, s_worst);
                assert!(s_text.contains("(1/1 samples)"), "{s_text}");
                assert_eq!(s_vals.len(), 1);
                (q, s_text, s_vals)
            };
            assert!(q.0.is_empty());
            assert!(take_interval(&waits, &counts).is_none());

            // Read interval keeps the next interval open and recycles sample buffers.
            {
                let mut slot = waits.lock().unwrap();
                let iv = slot.get_or_insert_with(Interval::new);
                iv.queue.push(1_000);
                iv.status.push(2_000);
                iv.depth = 7;
                iv.failed = 1;
            }
            counts[0].store(3, Relaxed);
            let (mut first, reqs) = take_interval(&waits, &counts).unwrap();
            assert_eq!(reqs, [3, 0]);
            assert_eq!((first.depth, first.failed), (7, 1));
            let (qv, qseen, qworst) = first.queue.take();
            let (sv, sseen, sworst) = first.status.take();
            assert_eq!((qseen, qworst, sseen, sworst), (1, 1_000, 1, 2_000));
            let (_, qv) = format_spread(qv, qseen, qworst);
            let (_, sv) = format_spread(sv, sseen, sworst);
            recycle_interval(&waits, qv, sv);

            let (mut next, reqs) = take_interval(&waits, &counts).unwrap();
            assert_eq!(reqs, [0, 0]);
            assert!(next.queue.take().0.is_empty() && next.status.take().0.is_empty());
            assert_eq!((next.depth, next.refused, next.failed), (0, 0, 0));
            assert!(take_interval(&waits, &counts).is_none());
            assert!(busy_average(1_000_000_000, 0.0).is_finite());
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) use on::*;

#[cfg(not(feature = "diagnostics"))]
pub(super) use off::*;

#[cfg(not(feature = "diagnostics"))]
mod off {
    use super::{Phase, Served};

    /// When a request or status entry was submitted (nothing kept).
    #[derive(Clone, Copy)]
    pub(crate) struct Stamp;

    impl Stamp {
        pub(crate) fn now() -> Stamp {
            Stamp
        }
    }

    pub(crate) fn timed<T>(_: Phase, f: impl FnOnce() -> T) -> T {
        f()
    }
    pub(crate) fn started(_: Stamp) {}
    pub(crate) fn finished(_: &super::super::Request, _: Served) {}
    pub(crate) fn status_written(_: Stamp) {}
    pub(crate) fn depth(_: usize) {}
    pub(crate) fn refused() {}
}

#[cfg(feature = "diagnostics")]
mod on {
    use std::cell::Cell;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    use super::super::{BCPACK, MEMORY_SOURCE, Request, ZLIB, store};
    use super::samples::{Interval, busy_average, format_spread, recycle_interval, take_interval};
    use super::{Phase, Served};

    /// When a request or status entry was submitted.
    #[derive(Clone, Copy)]
    pub(crate) struct Stamp(Instant);

    impl Stamp {
        pub(crate) fn now() -> Stamp {
            Stamp(Instant::now())
        }
    }

    const PHASES: usize = 5;
    /// Plain, decoded, stored (failed requests are counted, not timed).
    const SERVED: usize = 3;
    /// Kinds: plain, zlib, BCPack by BC format (2 + format), zlib then
    /// BCPack (18 + format).
    const KINDS: usize = 34;
    /// Destination sizes: up to 4 KiB, 16, 64, 256 KiB, 1, 4, 16 MiB, more.
    const SIZES: usize = 8;

    static REQUESTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
    static BYTES: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
    static BY_SIZE: [AtomicU64; SIZES] = [const { AtomicU64::new(0) }; SIZES];
    /// File and memory sources.
    static SOURCES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static SERVED_N: [AtomicU64; SERVED] = [const { AtomicU64::new(0) }; SERVED];
    static SERVED_BYTES: [AtomicU64; SERVED] = [const { AtomicU64::new(0) }; SERVED];
    static PHASE_NS: [[AtomicU64; PHASES]; SERVED] =
        [const { [const { AtomicU64::new(0) }; PHASES] }; SERVED];
    static WAITS: Mutex<Option<Interval>> = Mutex::new(None);

    thread_local! {
        /// The phase this worker is in and since when, and the nanoseconds
        /// charged to each phase of its request so far.
        static NOW: Cell<(Option<Phase>, Option<Instant>)> = const { Cell::new((None, None)) };
        static SPENT: Cell<[u64; PHASES]> = const { Cell::new([0; PHASES]) };
    }

    /// Charges the stretch since the last boundary to the phase it was in;
    /// `next` is the phase from now.
    fn boundary(next: Option<Phase>) -> Option<Phase> {
        let now = Instant::now();
        let (phase, since) = NOW.get();
        if let (Some(phase), Some(since)) = (phase, since) {
            let mut spent = SPENT.get();
            spent[phase as usize] += now.duration_since(since).as_nanos() as u64;
            SPENT.set(spent);
        }
        NOW.set((next, Some(now)));
        phase
    }

    /// Runs `f` in `phase`; a phase inside it takes its own stretch.
    pub(crate) fn timed<T>(phase: Phase, f: impl FnOnce() -> T) -> T {
        let outer = boundary(Some(phase));
        let result = f();
        boundary(outer);
        result
    }

    /// A worker takes a request submitted at `queued`.
    pub(crate) fn started(queued: Stamp) {
        let us = queued.0.elapsed().as_micros();
        let mut slot = WAITS.lock().unwrap_or_else(|e| e.into_inner());
        slot.get_or_insert_with(Interval::new).queue.push(us);
    }

    /// A worker has run `request`.
    pub(crate) fn finished(request: &Request, served: Served) {
        boundary(None);
        let spent = SPENT.replace([0; PHASES]);
        let options = request.options;
        let bc = ((options & BCPACK) >> 1) as usize;
        let kind = match (options & ZLIB != 0, bc) {
            (false, 0) => 0,
            (true, 0) => 1,
            (false, bc) => 2 + bc,
            (true, bc) => 18 + bc,
        };
        let bytes = u64::from(request.destination_size);
        REQUESTS[kind].fetch_add(1, Relaxed);
        BYTES[kind].fetch_add(bytes, Relaxed);
        let size = (bytes.saturating_sub(1).max(1).ilog2().saturating_sub(10) as usize / 2).min(SIZES - 1);
        BY_SIZE[size].fetch_add(1, Relaxed);
        SOURCES[usize::from(options & MEMORY_SOURCE != 0)].fetch_add(1, Relaxed);
        let served = match served {
            Served::Plain => 0,
            Served::Decoded => 1,
            Served::Stored => 2,
            Served::Failed => {
                let mut slot = WAITS.lock().unwrap_or_else(|e| e.into_inner());
                slot.get_or_insert_with(Interval::new).failed += 1;
                return;
            }
        };
        SERVED_N[served].fetch_add(1, Relaxed);
        SERVED_BYTES[served].fetch_add(bytes, Relaxed);
        for (sum, ns) in PHASE_NS[served].iter().zip(spent) {
            sum.fetch_add(ns, Relaxed);
        }
    }

    pub(crate) fn status_written(submitted: Stamp) {
        let us = submitted.0.elapsed().as_micros();
        let mut slot = WAITS.lock().unwrap_or_else(|e| e.into_inner());
        slot.get_or_insert_with(Interval::new).status.push(us);
    }

    /// Requests waiting for a worker after a submission.
    pub(crate) fn depth(waiting: usize) {
        let mut slot = WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let iv = slot.get_or_insert_with(Interval::new);
        iv.depth = iv.depth.max(waiting as u64);
    }

    /// A start waited for staging space.
    pub(crate) fn refused() {
        let mut slot = WAITS.lock().unwrap_or_else(|e| e.into_inner());
        slot.get_or_insert_with(Interval::new).refused += 1;
    }

    fn take(a: &AtomicU64) -> u64 {
        a.swap(0, Relaxed)
    }

    fn mb(bytes: u64) -> f64 {
        bytes as f64 / 1e6
    }

    /// The lines, every five seconds while requests run. Drains the interval
    /// before logging so filtered `tracing::debug!` never retains stale samples.
    pub(crate) fn report() {
        let Some((mut interval, requests)) = take_interval(&WAITS, &REQUESTS) else {
            return;
        };
        let seconds = interval.since.elapsed().as_secs_f64();
        let bytes: [u64; KINDS] = std::array::from_fn(|k| take(&BYTES[k]));
        let name = |k: usize| match k {
            0 => "plain".to_string(),
            1 => "zlib".to_string(),
            2..18 => format!("BC{}", k - 2),
            _ => format!("zlib+BC{}", k - 18),
        };
        let kinds: Vec<String> = (0..KINDS)
            .filter(|&k| requests[k] > 0)
            .map(|k| format!("{} {} ({:.1} MB)", name(k), requests[k], mb(bytes[k])))
            .collect();
        let sources = SOURCES.each_ref().map(take);
        let failed = interval.failed;
        let sizes = BY_SIZE.each_ref().map(take);
        let mut busy = 0;
        let served: Vec<String> = ["plain", "decoded", "from the store"]
            .iter()
            .enumerate()
            .map(|(s, what)| {
                let n = take(&SERVED_N[s]);
                let b = take(&SERVED_BYTES[s]);
                let ns = PHASE_NS[s].each_ref().map(take);
                busy += ns.iter().sum::<u64>();
                let per = |p: usize| ns[p] as f64 / 1e6 / n.max(1) as f64;
                format!(
                    "{what} {n} ({:.1} MB): read {:.2}, inflate {:.2}, unpack {:.2}, write {:.2}, store {:.2} \
                     ({:.1} s in all)",
                    mb(b),
                    per(0),
                    per(1),
                    per(2),
                    per(3),
                    per(4),
                    ns.iter().sum::<u64>() as f64 / 1e9
                )
            })
            .collect();
        let (q_vals, q_seen, q_worst) = interval.queue.take();
        let (s_vals, s_seen, s_worst) = interval.status.take();
        let (queue_spread, q_vals) = format_spread(q_vals, q_seen, q_worst);
        let (status_spread, s_vals) = format_spread(s_vals, s_seen, s_worst);
        recycle_interval(&WAITS, q_vals, s_vals);
        let depth = interval.depth;
        let refused = interval.refused;
        tracing::debug!(
            "dstorage requests, last {seconds:.1} s: {} ({:.1} MB of destination; file sources {}, memory {}), \
             failed {failed}; by kind: {}",
            requests.iter().sum::<u64>(),
            mb(bytes.iter().sum()),
            sources[0],
            sources[1],
            kinds.join(", ")
        );
        tracing::debug!(
            "dstorage destination sizes: to 4 KiB {}, 4-16 KiB {}, 16-64 KiB {}, 64-256 KiB {}, 256 KiB-1 MiB {}, \
             1-4 MiB {}, 4-16 MiB {}, over 16 MiB {}",
            sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5], sizes[6], sizes[7]
        );
        tracing::debug!(
            "dstorage time per request, ms by phase (workers busy on average {:.2}): {}",
            busy_average(busy, seconds),
            served.join("; ")
        );
        let (waiting, running) = super::super::depth_now();
        tracing::debug!(
            "dstorage waits: in the queue {queue_spread}; Submit to status entry {status_spread}; queue now {waiting} waiting, {running} \
             running, most waiting after a Submit {depth}; staging refusals {refused}"
        );
        store::report();
    }
}
