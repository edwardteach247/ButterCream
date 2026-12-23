//! Per-status timing for stream score (`01-vodka` `dstorage/notice.rs`).
//! Each slot belongs to its status array. The scheduler serializes publishers,
//! but polls and reuse can race them. Keep these generations independent of
//! scheduling hints, with zero lock, allocation, or log on storage workers.

use super::{E_PENDING, HRESULT, S_OK};
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, AcqRel, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const POLLED: u64 = 1;
const PUBLISHED: u64 = 2;
const STEP: u64 = 4;
const MASK: u64 = !(STEP - 1);

#[derive(Default)]
struct Counts {
    never_polled: AtomicU64,
    recycled: AtomicU64,
    errors: AtomicU64,
    empty: AtomicU64,
}

static COUNTS: Counts = Counts {
    never_polled: AtomicU64::new(0),
    recycled: AtomicU64::new(0),
    errors: AtomicU64::new(0),
    empty: AtomicU64::new(0),
};

pub(super) fn counts() -> [u64; 4] {
    COUNTS.take()
}

impl Counts {
    fn take(&self) -> [u64; 4] {
        [&self.never_polled, &self.recycled, &self.errors, &self.empty].map(|c| c.swap(0, Relaxed))
    }

    fn published(&self, done: u64, result: HRESULT) {
        if result != S_OK {
            self.errors.fetch_add(1, Relaxed);
        } else if done == 0 {
            self.empty.fetch_add(1, Relaxed);
        }
    }

    // Only final reuse or destruction proves a published status was never
    // polled. A pending-only poll counts as a poll, but not an observation.
    fn retire(&self, state: u64, reused: bool) {
        if state == 0 {
            return;
        }
        if reused {
            self.recycled.fetch_add(1, Relaxed);
        }
        if state & (PUBLISHED | POLLED) == PUBLISHED {
            self.never_polled.fetch_add(1, Relaxed);
        }
    }
}

#[derive(Default)]
pub(super) struct Slot {
    state: AtomicU64,
    done: AtomicU64,
    published: AtomicU64,
}

pub(super) fn slots(capacity: usize) -> Box<[Slot]> {
    if !enabled() {
        return Box::default();
    }
    (0..capacity).map(|_| Slot::default()).collect()
}

impl Drop for Slot {
    fn drop(&mut self) {
        COUNTS.retire(*self.state.get_mut(), false);
    }
}

impl Slot {
    pub(super) fn begin(&self) -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(STEP);
        let generation = NEXT.fetch_add(STEP, Relaxed);
        COUNTS.retire(self.state.swap(generation, AcqRel), true);
        generation
    }

    pub(super) fn generation(&self) -> u64 {
        self.state.load(Acquire) & MASK
    }

    // Called under lanes immediately before the HRESULT release store.
    // No score lock, allocation, or log on the worker.
    pub(super) fn publish(
        &self,
        generation: u64,
        done: u64,
        result: HRESULT,
        now: impl FnOnce() -> u64,
    ) {
        if generation == 0 || self.generation() != generation {
            return;
        }
        COUNTS.published(done, result);
        self.done.store(done, Relaxed);
        self.published.store(now(), Relaxed);
        let _ = self.state.fetch_update(Release, Relaxed, |s| {
            (s & MASK == generation).then_some(s | PUBLISHED)
        });
    }

    // The generation must be sampled BEFORE the HRESULT acquire load.
    // The final CAS validates both timestamps and claims the sole sample.
    pub(super) fn poll(
        &self,
        generation: u64,
        result: HRESULT,
        now: impl FnOnce() -> u64,
    ) -> Option<(bool, [u64; 2])> {
        if generation == 0 {
            return None;
        }
        if result == E_PENDING {
            let _ = self.state.fetch_update(Relaxed, Relaxed, |s| {
                (s & MASK == generation && s & POLLED == 0).then_some(s | POLLED)
            });
            return None;
        }
        let observed = now();
        let done = self.done.load(Relaxed);
        let published = self.published.load(Relaxed);
        let state = self
            .state
            .fetch_update(AcqRel, Acquire, |s| {
                (s & MASK == generation && s & PUBLISHED != 0).then_some(0)
            })
            .ok()?;
        if result != S_OK || done == 0 {
            return None;
        }
        Some((
            state & POLLED != 0,
            [published.saturating_sub(done), observed.saturating_sub(published)],
        ))
    }
}

// Opt-in streaming score accumulator (`LARP_STREAM_SCORE=1`).
// Lives alongside `Slot` so `dstorage::score` exposes a clean API with no extra file.

static SCORE: OnceLock<Mutex<ScoreState>> = OnceLock::new();
static CLOCK: OnceLock<Instant> = OnceLock::new();
static OLDEST: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static BARRIER_OVERRIDES: AtomicU64 = AtomicU64::new(0);
static SYNC_OVERRIDES: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct ShieldStats {
    raises: u64,
    charged: Duration,
    wall: Duration,
    expiries: u64,
    refusals: u64,
}

impl ShieldStats {
    fn record(&mut self, step: Option<(Duration, Duration, bool)>) {
        if let Some((charged, wall, expired)) = step {
            self.raises += 1;
            self.charged += charged;
            self.wall += wall;
            self.expiries += u64::from(expired);
        } else {
            self.refusals += 1;
        }
    }
}

struct ScoreState {
    start: Instant,
    frame: Instant,
    position: Option<[f32; 4]>,
    shield: ShieldStats,
    /// `[0]` = first-ready (never saw `E_PENDING`), `[1]` = saw `E_PENDING` first.
    notices: [Vec<[u64; 2]>; 2],
    sync_status: Vec<u64>,
    oldest_max_us: u64,
    driving_s: f64,
    moving_s: f64,
    metres: f64,
    held_s: f64,
    dropped_s: f64,
}

impl ScoreState {
    fn new(now: Instant) -> Self {
        Self {
            start: now,
            frame: now,
            position: None,
            shield: ShieldStats::default(),
            notices: [Vec::new(), Vec::new()],
            sync_status: Vec::new(),
            oldest_max_us: 0,
            driving_s: 0.0,
            moving_s: 0.0,
            metres: 0.0,
            held_s: 0.0,
            dropped_s: 0.0,
        }
    }
}

pub fn enable() {
    observe_queue();
    SCORE.get_or_init(|| Mutex::new(ScoreState::new(Instant::now())));
}

pub fn observe_queue() {
    CLOCK.get_or_init(Instant::now);
}

pub(crate) fn queue_clock_active() -> bool {
    CLOCK.get().is_some()
}

pub(super) fn publish_oldest(oldest: Option<Instant>) {
    if let Some(start) = CLOCK.get() {
        OLDEST.store(
            oldest.map_or(0, |at| 1 + at.saturating_duration_since(*start).as_micros() as u64),
            Relaxed,
        );
    }
}

pub fn oldest_us() -> u64 {
    match (OLDEST.load(Relaxed), CLOCK.get()) {
        (0, _) | (_, None) => 0,
        (stamp, Some(start)) => (start.elapsed().as_micros() as u64).saturating_sub(stamp - 1),
    }
}

#[inline]
pub fn enabled() -> bool {
    SCORE.get().is_some()
}

pub fn held(levels: u8) {
    if levels != 0 && enabled() {
        HELD.fetch_add(u64::from(levels), Relaxed);
    }
}

pub fn dropped(levels: u32) {
    if levels != 0 && enabled() {
        DROPPED.fetch_add(u64::from(levels), Relaxed);
    }
}

pub(super) fn barrier_override(lane: u64) {
    BARRIER_OVERRIDES.fetch_add(1, Relaxed);
    if lane == 16 {
        SYNC_OVERRIDES.fetch_add(1, Relaxed);
    }
}

pub(super) fn barrier_override_count() -> u64 {
    BARRIER_OVERRIDES.load(Relaxed)
}

pub(super) fn sync_status(us: u64) {
    if let Some(score) = SCORE.get() {
        score
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sync_status
            .push(us);
    }
}

pub(super) fn observed(pending: bool, sample: [u64; 2]) {
    if let Some(score) = SCORE.get() {
        score.lock().unwrap_or_else(|e| e.into_inner()).notices[usize::from(pending)].push(sample);
    }
}

// Called only after priority restoration. `None` means admission at +2 was refused for budget.
pub(super) fn shield(step: Option<(Duration, Duration, bool)>) {
    if let Some(score) = SCORE.get() {
        score
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shield
            .record(step);
    }
}

pub fn frame(driving: bool, moving: bool, pos: Option<[f32; 4]>) {
    let Some(score) = SCORE.get() else { return };
    let now = Instant::now();
    let mut s = score.lock().unwrap_or_else(|e| e.into_inner());
    let dt = now.saturating_duration_since(s.frame).as_secs_f64();
    s.frame = now;
    if driving {
        s.driving_s += dt;
    }
    if moving {
        s.moving_s += dt;
    }
    if let (Some(a), Some(b)) = (s.position, pos) {
        let distance = (0..3)
            .map(|j| f64::from(a[j] - b[j]).powi(2))
            .sum::<f64>()
            .sqrt();
        if distance < 100.0 {
            s.metres += distance;
        }
    }
    s.position = pos;
    s.held_s += dt * HELD.swap(0, Relaxed) as f64;
    s.dropped_s += dt * DROPPED.swap(0, Relaxed) as f64;
    s.oldest_max_us = s.oldest_max_us.max(oldest_us());
    let span = now.saturating_duration_since(s.start);
    if span < Duration::from_secs(10) {
        return;
    }
    let first_ready = s.notices[0].len();
    let pending_ready = s.notices[1].len();
    let notice_counts = counts();
    let shield_raises = s.shield.raises;
    let shield_refusals = s.shield.refusals;
    let shield_expiries = s.shield.expiries;
    let barrier_ov = BARRIER_OVERRIDES.swap(0, Relaxed);
    let sync_ov = SYNC_OVERRIDES.swap(0, Relaxed);
    let oldest_max_us = s.oldest_max_us;
    let held_s = s.held_s;
    let dropped_s = s.dropped_s;
    let sync_samples = s.sync_status.len();
    let pos_keep = s.position;
    *s = ScoreState::new(now);
    s.position = pos_keep;
    drop(s);
    tracing::info!(
        span_s = span.as_secs_f64(),
        first_ready,
        pending_ready,
        never_polled = notice_counts[0],
        recycled = notice_counts[1],
        errors = notice_counts[2],
        empty = notice_counts[3],
        shield_raises,
        shield_refusals,
        shield_expiries,
        barrier_overrides = barrier_ov,
        sync_overrides = sync_ov,
        sync_samples,
        oldest_max_us,
        held_s,
        dropped_s,
        "stream score: 10s interval"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observations_split_first_ready_from_pending_and_count_only_once() {
        let slot = Slot::default();
        for pending in [false, true] {
            let g = slot.begin();
            if pending {
                for _ in 0..3 {
                    assert_eq!(slot.poll(g, E_PENDING, || unreachable!()), None);
                }
            }
            slot.publish(g, 100, S_OK, || 104);
            assert_eq!(slot.poll(g, S_OK, || 150), Some((pending, [4, 46])));
            assert_eq!(slot.poll(g, S_OK, || 160), None);
            assert_eq!(slot.generation(), 0);
        }
    }

    #[test]
    fn late_poll_cannot_clear_or_mark_the_reused_slot() {
        let slot = Slot::default();
        let first = slot.begin();
        slot.publish(first, 5, S_OK, || 10);
        assert_eq!(
            slot.poll(first, S_OK, || {
                let next = slot.begin();
                slot.publish(next, 20, S_OK, || 30);
                40
            }),
            None
        );
        assert_eq!(slot.poll(first, E_PENDING, || unreachable!()), None);
        slot.publish(first, 100, S_OK, || unreachable!());
        assert_eq!(slot.poll(slot.generation(), S_OK, || 48), Some((false, [10, 18])));
    }

    #[test]
    fn racing_successful_queries_claim_a_single_sample() {
        let slot = Slot::default();
        let g = slot.begin();
        slot.publish(g, 10, S_OK, || 20);
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let poll = || {
                slot.poll(g, S_OK, || {
                    start.wait();
                    50
                })
            };
            let peer = scope.spawn(poll);
            let samples = [poll(), peer.join().unwrap()];
            assert_eq!(
                samples.into_iter().flatten().collect::<Vec<_>>(),
                [(false, [10, 30])]
            );
        });
    }

    #[test]
    fn errors_and_empty_markers_never_enter_the_latency_distribution() {
        let slot = Slot::default();
        for (done, result) in [(0, S_OK), (11, super::super::END_OF_FILE)] {
            let g = slot.begin();
            slot.publish(g, done, result, || 12);
            assert_eq!(slot.poll(g, result, || 20), None);
            assert_eq!(slot.generation(), 0);
        }
    }

    #[test]
    fn retire_counts_only_unobserved_generations_and_resets_per_window() {
        let c = Counts::default();
        c.retire(0, true);
        c.retire(STEP | PUBLISHED, true);
        c.retire(STEP | PUBLISHED, false);
        c.retire(STEP | POLLED | PUBLISHED, true);
        c.retire(STEP, true);
        c.published(8, S_OK);
        c.published(0, S_OK);
        c.published(0, super::super::END_OF_FILE);
        assert_eq!(c.take(), [2, 3, 1, 1]);
        assert_eq!(c.take(), [0; 4]);
    }
}
