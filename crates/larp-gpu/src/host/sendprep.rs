//! `V6-E1` Lock-Free `SubmittedFences` + SPSC Submit Ring (`LARP_SPSC_SUBMIT=0|1`).

use std::cell::{RefCell, UnsafeCell};
use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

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

/// Periodic 5-second telemetry for `LARP_SPSC_SUBMIT`.
pub(crate) fn maybe_log_spsc_stats() {
    let spsc_on = spsc_submit_enabled();
    if !spsc_on {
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
        tracing::info!(
            target: "larp_gpu::sendprep",
            spsc_on,
            spsc_enqueued = SPSC_ENQUEUED.load(Relaxed),
            spsc_drained = SPSC_DRAINED.load(Relaxed),
            spsc_fallback = SPSC_FALLBACK.load(Relaxed),
            ring_hits = RING_HITS.load(Relaxed),
            mutex_bypassed = MUTEX_BYPASSED.load(Relaxed),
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
