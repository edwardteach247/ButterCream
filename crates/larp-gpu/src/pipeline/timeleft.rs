// SPDX-License-Identifier: GPL-3.0-or-later
//! Pipeline-preparation ETA and percentage progress estimator (`W23E-1(b)`,
//! `02-larpcity 86d1e412d` `#1434`).
//!
//! Uses a 30-second sliding window requiring at least 10 seconds of steady
//! pace (early/late halves within 2x and total work not still expanding >5%).
//! Values are rounded cleanly, held with hysteresis (5 s steady / 10 s rising),
//! and suppress estimates shorter than 20 seconds.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Rolling pace measurement window.
const WINDOW: Duration = Duration::from_secs(30);
/// Minimum elapsed window before producing an estimate.
const MEASURED_FROM: Duration = Duration::from_secs(10);
/// Minimum interval between retained samples.
const SAMPLE_EVERY: Duration = Duration::from_secs(1);
/// Hold time before adopting a falling/appearing/cleared estimate.
const STAYS: Duration = Duration::from_secs(5);
/// Hold time before raising an already displayed estimate.
const STAYS_BEFORE_RISE: Duration = Duration::from_secs(10);
/// Suppress initial ETA display for short remaining durations.
const WORTH_SAYING_SECS: f64 = 20.0;
/// Only display estimates longer than an hour once an eighth of that span has elapsed
/// (`B-08`, `02-larpcity 6c8b49d4e` `#1603`).
const LONG_SECS: f64 = 3600.0;
const LONG_AFTER: f64 = 1.0 / 8.0;

/// Snapshot of pipeline and shader prep progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Queue {
    pub made: u64,
    pub of: u64,
    pub shaders_made: u64,
    pub shaders_of: u64,
}

impl Queue {
    /// Weighted work `(done, total)`, counting each shader as `weight` pipelines.
    #[inline]
    pub fn work(self, weight: u64) -> (f64, f64) {
        let calc = |p: u64, s: u64| p as f64 + s as f64 * weight as f64;
        (calc(self.made, self.shaders_made), calc(self.of, self.shaders_of))
    }

    /// Completion percentage clamped to `0..=100` (returns `100` when `total == 0`).
    #[inline]
    pub fn percent(self, weight: u64) -> u8 {
        let (done, all) = self.work(weight);
        if all <= 0.0 {
            return 100;
        }
        ((done / all) * 100.0).clamp(0.0, 100.0).round() as u8
    }
}

/// Rounded human-readable time remaining.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Left {
    UnderAMinute,
    Minutes(u64),
}

impl Left {
    /// Rounds seconds to `< 1 min`, whole minutes (`< 9.5 min`), or 5-min steps.
    pub fn round(secs: f64) -> Self {
        let minutes = secs / 60.0;
        if secs < 45.0 {
            Self::UnderAMinute
        } else if minutes < 9.5 {
            Self::Minutes((minutes.round() as u64).max(1))
        } else {
            Self::Minutes((minutes / 5.0).round() as u64 * 5)
        }
    }

    /// Formats the ETA string for overlays/status bars.
    pub fn text(self) -> String {
        match self {
            Self::UnderAMinute => "< 1 min left".to_owned(),
            Self::Minutes(1) => "~1 min left".to_owned(),
            Self::Minutes(n) => format!("~{n} min left"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    Appears,
    Goes,
    Falls,
    Rises,
}

/// Stateful ETA estimator with hysteresis against jittery compile times.
#[derive(Default)]
pub struct TimeLeft {
    began: Option<Instant>,
    samples: VecDeque<(Instant, Queue)>,
    shown: Option<Left>,
    change: Option<(Change, Instant)>,
}

impl TimeLeft {
    /// Feeds a snapshot at `now` and returns the currently displayed ETA, if any.
    pub fn update(&mut self, now: Instant, queue: Queue, weight: u64) -> Option<Left> {
        self.began.get_or_insert(now);
        if self.samples.back().is_none_or(|s| now.duration_since(s.0) >= SAMPLE_EVERY) {
            self.samples.push_back((now, queue));
        }
        while self.samples.front().is_some_and(|s| now.duration_since(s.0) > WINDOW) {
            self.samples.pop_front();
        }
        let secs = self.estimate(now, queue, weight);
        let next = secs.map(Left::round);
        let change = match (self.shown, next, secs) {
            (None, Some(_), Some(s)) if s >= WORTH_SAYING_SECS => Some(Change::Appears),
            (Some(_), None, _) => Some(Change::Goes),
            (Some(shown), Some(n), _) if n < shown => Some(Change::Falls),
            (Some(shown), _, Some(s)) if Left::round(s * 0.85) > shown => Some(Change::Rises),
            _ => None,
        };
        self.change = match (change, self.change) {
            (Some(c), Some((was, since))) if c == was => Some((was, since)),
            (c, _) => c.map(|ch| (ch, now)),
        };
        if let Some((c, since)) = self.change {
            let stays = if c == Change::Rises { STAYS_BEFORE_RISE } else { STAYS };
            if now.duration_since(since) >= stays {
                self.shown = next;
                self.change = None;
            }
        }
        self.shown
    }

    fn estimate(&self, now: Instant, queue: Queue, weight: u64) -> Option<f64> {
        let &(first_at, first) = self.samples.front()?;
        let span = now.duration_since(first_at);
        if span < MEASURED_FROM {
            return None;
        }
        let &(middle_at, middle) = self
            .samples
            .iter()
            .find(|s| s.0.duration_since(first_at) >= span / 2)?;
        let (from, from_all) = first.work(weight);
        let (half, _) = middle.work(weight);
        let (done, all) = queue.work(weight);
        if all > from_all * 1.05 {
            return None;
        }
        let early = (half - from) / middle_at.duration_since(first_at).as_secs_f64().max(0.001);
        let late = (done - half) / now.duration_since(middle_at).as_secs_f64().max(0.001);
        if early <= 0.0 || late <= 0.0 || early > late * 2.0 || late > early * 2.0 {
            return None;
        }
        let secs = (all - done).max(0.0) * span.as_secs_f64() / (done - from);
        let passed = now.duration_since(self.began.unwrap_or(first_at)).as_secs_f64();
        (secs <= LONG_SECS || passed >= secs * LONG_AFTER).then_some(secs)
    }
}

/// [`TimeLeft`] wrapper that splits compute pipelines from the remaining graphics
/// pipelines (`B-08`, `02-larpcity 6c8b49d4e` `#1603`). Compute pipelines run first
/// and are much slower per pipeline; measuring them separately prevents projecting
/// their slow pace across tens of thousands of fast graphics pipelines.
#[derive(Default)]
pub struct ByKind {
    computes: bool,
    left: TimeLeft,
}

impl ByKind {
    /// Updates the ETA using `(computes_made, computes_waiting)` while any compute
    /// pipeline is still waiting, then resets and tracks `all` once computes drain.
    pub fn update(
        &mut self,
        now: Instant,
        computes: (u64, u64),
        all: Queue,
        weight: u64,
    ) -> Option<Left> {
        let (comp_made, comp_waiting) = computes;
        let in_computes = comp_waiting > 0;
        if self.computes != in_computes {
            *self = Self {
                computes: in_computes,
                left: TimeLeft::default(),
            };
        }
        let q = if in_computes {
            Queue {
                made: comp_made,
                of: comp_made.saturating_add(comp_waiting),
                shaders_made: 0,
                shaders_of: 0,
            }
        } else {
            all
        };
        self.left.update(now, q, weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(made: u64, of: u64) -> Queue {
        Queue { made, of, shaders_made: 0, shaders_of: 0 }
    }

    #[test]
    fn percent_and_rounding_work_across_ranges() {
        assert_eq!(q(0, 0).percent(4), 100);
        assert_eq!(q(25, 100).percent(4), 25);
        assert_eq!(
            Queue { made: 10, of: 100, shaders_made: 10, shaders_of: 20 }.percent(5),
            30
        );
        assert_eq!(Left::round(25.0), Left::UnderAMinute);
        assert_eq!(Left::round(60.0), Left::Minutes(1));
        assert_eq!(Left::round(720.0), Left::Minutes(10));
        assert_eq!(Left::Minutes(1).text(), "~1 min left");
    }

    #[test]
    fn steady_pace_estimates_eta_and_suppresses_early_or_unstable() {
        let t0 = Instant::now();
        let mut tl = TimeLeft::default();
        // < 10 s: no estimate yet.
        for s in 0..=9 {
            assert_eq!(tl.update(t0 + Duration::from_secs(s), q(s * 10, 2000), 4), None);
        }
        // Steady 10/s with ~180 s left: appears after 5 s hold.
        for s in 10..=14 {
            let _ = tl.update(t0 + Duration::from_secs(s), q(s * 10, 2000), 4);
        }
        assert_eq!(tl.update(t0 + Duration::from_secs(15), q(150, 2000), 4), Some(Left::Minutes(3)));
        // Expanding queue >5% suppresses estimate after hold.
        assert_eq!(
            tl.update(t0 + Duration::from_secs(25), q(250, 5000), 4),
            Some(Left::Minutes(3))
        );
    }

    #[test]
    fn long_estimates_wait_for_one_eighth_elapsed_and_by_kind_resets_after_computes() {
        let t0 = Instant::now();
        let mut tl = TimeLeft::default();
        // 1 pipeline/sec with 7200 left -> ~2 hr estimate; hidden until passed >= 900 s.
        for s in 0..=20 {
            assert_eq!(tl.update(t0 + Duration::from_secs(s), q(s, 7220), 4), None);
        }
        // ByKind estimates computes only while computes remain, then resets for graphics.
        let mut bk = ByKind::default();
        for s in 0..=15 {
            let _ = bk.update(t0 + Duration::from_secs(s), (s * 10, 1000 - s * 10), q(s * 10, 50_000), 4);
        }
        // ~850 computes left at 10/s = ~85 s (~1 min), NOT 50,000 / 10 = ~83 min.
        assert_eq!(
            bk.update(t0 + Duration::from_secs(16), (160, 840), q(160, 50_000), 4),
            Some(Left::Minutes(1))
        );
        // Once computes drain, ByKind resets immediately and hides stale compute ETA.
        assert_eq!(
            bk.update(t0 + Duration::from_secs(17), (1000, 0), q(1000, 50_000), 4),
            None
        );
    }

    #[test]
    fn precompile_pace_weights_sizes_orders_samples_and_persists_times() {
        assert!(shader_weight(16 * 1024) > shader_weight(4 * 1024));
        assert!(shader_weight(0) > 0.0);

        let programs: Vec<usize> = (0..100).collect();
        let meta: Vec<(usize, &[usize])> = (0..1000)
            .map(|i| (if i < 100 { 2 } else { 3 }, std::slice::from_ref(&programs[i % 100])))
            .collect();
        let first = first_of_each(&meta);
        assert_eq!(first.len(), 2 * PRECOMPILE_TRIED);
        assert!(first[..PRECOMPILE_TRIED].iter().all(|&i| i < 100));
        for &i in &first[PRECOMPILE_TRIED..] {
            assert!(i >= 100 && first[..PRECOMPILE_TRIED].contains(&(i % 100)));
        }

        let mut pace = PrecompilePace::new(
            [100, 0, 100, 0],
            [100.0 * 50.0, 0.0, 100.0 * 10.0, 0.0],
            None,
        );
        assert!(!pace.sure(4, 1.0));
        pace.begin(0, 0, 50.0, 0.0);
        pace.end(0, 2.0);
        assert!(pace.left(4, 2.0) > 0.0);

        let encoded = write_build_times(&[0.5, 1.0, 0.25, 0.125]);
        assert_eq!(read_build_times(&encoded), Some([0.5, 1.0, 0.25, 0.125]));
        assert_eq!(read_build_times(""), None);
        assert_eq!(read_build_times(&write_build_times(&[1.0, 2.0, 0.5, 1e6])), None);
    }
}

// ---------------------------------------------------------------------------
// `W37-B14` (`116-ryuki ad2ee0d` `pace.rs:1-458`):
// Two-phase offline precompile per-kind size-weighted ETA estimator.
// ---------------------------------------------------------------------------

pub(super) const PRECOMPILE_KINDS: usize = 4;
const PRECOMPILE_NAMES: [&str; PRECOMPILE_KINDS] = [
    "compute, new program",
    "compute",
    "graphics, new program",
    "graphics",
];
const PRECOMPILE_FIRST: [f64; PRECOMPILE_KINDS] = [0.006, 0.6, 0.0027, 0.02];
const PRECOMPILE_BEFORE_WEIGHS: [f64; 2] = [24.0, 2.0];
const PRECOMPILE_TRIED: usize = 16;
const PRECOMPILE_LATELY: [f64; 2] = [150.0, 150.0];
const PRECOMPILE_LONGEST: f64 = 90.0;

#[inline]
pub(super) fn shader_weight(bytes: usize) -> f64 {
    (bytes as f64 / 1024.0).max(0.5).powf(1.6)
}

struct RunningJob {
    slot: usize,
    kind: usize,
    weight: f64,
    since: f64,
}

pub(super) struct PrecompilePace {
    left: [u64; PRECOMPILE_KINDS],
    weighs: [f64; PRECOMPILE_KINDS],
    typical: [f64; PRECOMPILE_KINDS],
    spent: [f64; PRECOMPILE_KINDS],
    made: [f64; PRECOMPILE_KINDS],
    all_made: [u64; PRECOMPILE_KINDS],
    before: [f64; PRECOMPILE_KINDS],
    own: bool,
    running: Vec<RunningJob>,
}

impl PrecompilePace {
    pub(super) fn new(
        left: [u64; PRECOMPILE_KINDS],
        weighs: [f64; PRECOMPILE_KINDS],
        before: Option<[f64; PRECOMPILE_KINDS]>,
    ) -> Self {
        Self {
            left,
            weighs,
            typical: std::array::from_fn(|k| {
                if left[k] == 0 {
                    1.0
                } else {
                    weighs[k] / left[k] as f64
                }
            }),
            spent: [0.0; PRECOMPILE_KINDS],
            made: [0.0; PRECOMPILE_KINDS],
            all_made: [0; PRECOMPILE_KINDS],
            before: before.unwrap_or(PRECOMPILE_FIRST),
            own: before.is_some(),
            running: Vec::new(),
        }
    }

    pub(super) fn begin(&mut self, slot: usize, kind: usize, weight: f64, since: f64) {
        self.running.retain(|r| r.slot != slot);
        self.running.push(RunningJob { slot, kind, weight, since });
    }

    pub(super) fn end(&mut self, slot: usize, now: f64) {
        let Some(at) = self.running.iter().position(|r| r.slot == slot) else {
            return;
        };
        let RunningJob { kind, weight, since, .. } = self.running.swap_remove(at);
        let took = (now - since).max(0.0);
        let still = 1.0 - (1.0 / PRECOMPILE_LATELY[0]).min(took / PRECOMPILE_LATELY[1]);
        self.spent[kind] = self.spent[kind] * still + took;
        self.made[kind] = self.made[kind] * still + weight;
        self.all_made[kind] += 1;
        self.left[kind] = self.left[kind].saturating_sub(1);
        self.weighs[kind] = if self.left[kind] == 0 {
            0.0
        } else {
            (self.weighs[kind] - weight).max(0.0)
        };
    }

    fn slower(&self) -> f64 {
        if self.own {
            return 1.0;
        }
        let made: f64 = (0..PRECOMPILE_KINDS).map(|k| self.made[k] * self.before[k]).sum();
        let spent: f64 = self.spent.iter().sum();
        ((spent + 1.0) / (made + 1.0)).clamp(0.02, 20.0)
    }

    fn before_weighs(&self, kind: usize) -> f64 {
        PRECOMPILE_BEFORE_WEIGHS[usize::from(!self.own)] * self.typical[kind]
    }

    fn each_made(&self, kind: usize) -> f64 {
        let weighs = self.before_weighs(kind);
        (self.before[kind] * self.slower() * weighs + self.spent[kind]) / (weighs + self.made[kind])
    }

    fn each(&self, kind: usize, now: f64) -> f64 {
        let each = self.each_made(kind);
        let (more, seconds) = self
            .running
            .iter()
            .filter(|r| r.kind == kind)
            .map(|r| (r.weight, (now - r.since).min(PRECOMPILE_LONGEST)))
            .filter(|(w, s)| *s > each * w)
            .fold((0.0, 0.0), |(more, secs), (w, s)| (more + w, secs + s));
        let weighs = self.before_weighs(kind) + self.made[kind];
        (each * weighs + seconds) / (weighs + more)
    }

    pub(super) fn left(&self, workers: usize, now: f64) -> f64 {
        let left: u64 = self.left.iter().sum();
        if left == 0 {
            return 0.0;
        }
        let each: [f64; PRECOMPILE_KINDS] = std::array::from_fn(|k| self.each(k, now));
        let work: f64 = (0..PRECOMPILE_KINDS).map(|k| self.weighs[k] * each[k]).sum();
        let begun: f64 = self
            .running
            .iter()
            .map(|r| (now - r.since).clamp(0.0, 0.8 * each[r.kind] * r.weight))
            .sum();
        ((work - begun) / (workers as f64).clamp(1.0, left as f64)).max(0.0)
    }

    pub(super) fn sure(&self, workers: usize, now: f64) -> bool {
        self.own || self.all_made.iter().sum::<u64>() >= 2 * workers as u64 || now >= 12.0
    }

    pub(super) fn learned(&self) -> [f64; PRECOMPILE_KINDS] {
        std::array::from_fn(|k| self.each_made(k))
    }

    pub(super) fn made_total(&self) -> u64 {
        self.all_made.iter().sum()
    }
}

pub(super) fn first_of_each(all: &[(usize, &[usize])]) -> Vec<usize> {
    use std::collections::HashSet;
    let mut first = Vec::new();
    let mut translated: HashSet<usize> = HashSet::new();
    for kind in [0, 2, 1, 3] {
        let of_kind: Vec<usize> = (0..all.len())
            .filter(|&i| {
                all[i].0 == kind
                    && (kind % 2 == 0 || all[i].1.iter().all(|p| translated.contains(p)))
            })
            .collect();
        let n = of_kind.len().min(PRECOMPILE_TRIED);
        let chosen: Vec<usize> = (0..n).map(|k| of_kind[k * of_kind.len() / n]).collect();
        for &i in &chosen {
            translated.extend(all[i].1);
        }
        first.extend(chosen);
    }
    first
}

pub(super) fn build_times_file(dir: &std::path::Path) -> std::path::PathBuf {
    dir.join("build-times.txt")
}

pub(super) fn write_build_times(times: &[f64; PRECOMPILE_KINDS]) -> String {
    let lines: Vec<String> = times
        .iter()
        .zip(PRECOMPILE_NAMES)
        .map(|(t, name)| format!("{t:.6} s  {name}\n"))
        .collect();
    format!(
        "Seconds one pipeline took one worker here (1 KB new program weight), for precompile ETA.\n{}",
        lines.concat()
    )
}

pub(super) fn read_build_times(text: &str) -> Option<[f64; PRECOMPILE_KINDS]> {
    let times: Vec<f64> = text
        .lines()
        .filter_map(|l| l.split_once(" s  ")?.0.trim().parse().ok())
        .collect();
    let times: [f64; PRECOMPILE_KINDS] = times.try_into().ok()?;
    times
        .iter()
        .all(|t| (0.0..=PRECOMPILE_LONGEST).contains(t))
        .then_some(times)
}

pub(super) struct PrecompileSession {
    pub(super) pace: PrecompilePace,
    pub(super) began: Instant,
    pub(super) kinds: std::collections::HashMap<usize, (usize, f64)>,
    pub(super) of: u64,
}

impl PrecompileSession {
    pub(super) fn new(
        left: [u64; PRECOMPILE_KINDS],
        weighs: [f64; PRECOMPILE_KINDS],
        kinds: std::collections::HashMap<usize, (usize, f64)>,
        of: u64,
        dir: Option<&std::path::Path>,
    ) -> Self {
        let before = dir
            .map(build_times_file)
            .and_then(|f| std::fs::read_to_string(f).ok())
            .and_then(|t| read_build_times(&t));
        Self {
            pace: PrecompilePace::new(left, weighs, before),
            began: Instant::now(),
            kinds,
            of,
        }
    }

    pub(super) fn begin(&mut self, slot: usize, key_ptr: usize) {
        if let Some(&(kind, weight)) = self.kinds.get(&key_ptr) {
            let at = self.began.elapsed().as_secs_f64();
            self.pace.begin(slot, kind, weight, at);
        }
    }

    pub(super) fn end(&mut self, slot: usize) {
        let at = self.began.elapsed().as_secs_f64();
        self.pace.end(slot, at);
    }

    pub(super) fn status(&self, workers: usize) -> (u64, u64, Option<f64>) {
        let at = self.began.elapsed().as_secs_f64();
        let left = self.pace.sure(workers, at).then(|| self.pace.left(workers, at));
        (self.pace.made_total().min(self.of), self.of, left)
    }

    pub(super) fn finish(self, dir: Option<&std::path::Path>) {
        let learned = self.pace.learned();
        if let Some(d) = dir {
            let _ = std::fs::write(build_times_file(d), write_build_times(&learned));
        }
    }
}
