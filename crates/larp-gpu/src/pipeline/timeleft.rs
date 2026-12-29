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
}
