//! Meditation with the keyboard and mouse.
//!
//! Its actions are a gym set's (both triggers, A, quit) plus the script's right stick, on through the whole of
//! it (recorded live, 2026-12-15); the weights have no right stick. First both triggers are held, at any depth:
//! the aim button held is enough, without the weights' meter ([`crate::native_gym`]). Then a mark for each stick
//! drifts off its ring and the sticks bring it back: WASD is the left one, the mouse the right one.
//!
//! The right stick was fed the camera's per-frame motion, at most a fifth of a push; the left one went from
//! nothing to a whole push at once. Here both lean and come back as a thumb's do.

use std::time::{Duration, Instant};

/// The marks' feel ([`Tuning::default`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    /// Mouse counts that are the whole push.
    pub reach: f32,
    /// The time a resting mouse's push takes to fall to about a third.
    pub rest: Duration,
    /// The time the movement keys take from no push to the whole one.
    pub lean: Duration,
    /// A resting mouse keeps its up / down push once it is past this much; `None`: it springs back as left / right.
    pub hold_y: Option<f32>,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning { reach: 50.0, rest: Duration::from_millis(250), lean: Duration::from_millis(200), hold_y: None }
    }
}

/// Less than this is no push.
const LEAST: f32 = 0.02;
/// What the idle axis is held at beside a pushed one: pool's script read an exact 0 there as no stick at all.
const BESIDE: f32 = 0.005;
/// The longest step counted, after a pause.
const LONGEST: Duration = Duration::from_millis(50);

/// One stick: x + right, y + down, as the title's sources.
#[derive(Debug, Default)]
pub struct Stick {
    at: [f32; 2],
    last: Option<Instant>,
}

impl Stick {
    pub const fn new() -> Self {
        Stick { at: [0.0; 2], last: None }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// The time since the last frame; `None` on the first.
    fn since(&mut self, now: Instant) -> Option<Duration> {
        self.last.replace(now).map(|last| now.saturating_duration_since(last).min(LONGEST))
    }

    /// One frame of the mouse's counts.
    pub fn mouse(&mut self, (dx, dy): (i32, i32), now: Instant, t: &Tuning) -> [f32; 2] {
        // The first frame's counts are the camera's, from before.
        let Some(passed) = self.since(now) else { return [0.0; 2] };
        let kept = (-passed.as_secs_f32() / t.rest.as_secs_f32().max(0.001)).exp();
        let kept_y = if t.hold_y.is_some_and(|past| self.at[1].abs() > past) { 1.0 } else { kept };
        let at = [self.at[0] * kept + dx as f32 / t.reach, self.at[1] * kept_y + dy as f32 / t.reach];
        // Each way by itself when one is kept: within a circle, a push to the side would wear it down.
        self.at = if t.hold_y.is_some() { at.map(|v| v.clamp(-1.0, 1.0)) } else { within(at) };
        self.push()
    }

    /// One frame of the movement keys (each -1, 0 or 1).
    pub fn keys(&mut self, keys: [f32; 2], now: Instant, t: &Tuning) -> [f32; 2] {
        let step = self.since(now).unwrap_or_default().as_secs_f32() / t.lean.as_secs_f32().max(0.001);
        let to = within(keys);
        for (at, to) in self.at.iter_mut().zip(to) {
            *at += (to - *at).clamp(-step, step);
        }
        self.push()
    }

    fn push(&self) -> [f32; 2] {
        let [x, y] = self.at;
        if x.hypot(y) < LEAST {
            return [0.0; 2];
        }
        self.at.map(|v| if v.abs() < BESIDE { BESIDE } else { v })
    }
}

/// `at` no further than a whole push.
fn within(at: [f32; 2]) -> [f32; 2] {
    let len = at[0].hypot(at[1]);
    if len > 1.0 { at.map(|v| v / len) } else { at }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: Duration = Duration::from_millis(16);

    #[test]
    fn the_mouse_pushes_and_the_push_comes_back() {
        let (t, mut s, mut now) = (Tuning::default(), Stick::new(), Instant::now());
        assert_eq!(s.mouse((9000, 0), now, &t), [0.0; 2], "the camera's counts are dropped");
        now += FRAME;
        let half = s.mouse((t.reach as i32 / 2, 0), now, &t);
        assert!((half[0] - 0.5).abs() < 0.01, "a part of the reach is a part of the push: {half:?}");
        assert!(half[1] != 0.0 && half[1].abs() <= BESIDE);
        now += FRAME;
        let far = s.mouse((9000, 9000), now, &t);
        assert!(far[0].hypot(far[1]) <= 1.001, "never more than a whole push");
        for _ in 0..200 {
            now += FRAME;
            s.mouse((0, 0), now, &t);
        }
        assert_eq!(s.mouse((0, 0), now, &t), [0.0; 2]);
    }

    #[test]
    fn the_keys_lean_the_stick() {
        let (t, mut s, mut now) = (Tuning::default(), Stick::new(), Instant::now());
        assert_eq!(s.keys([1.0, 0.0], now, &t), [0.0; 2]);
        now += FRAME;
        let tap = s.keys([1.0, 0.0], now, &t)[0];
        assert!(tap > 0.0 && tap < 0.2, "a tap is a small push: {tap}");
        for _ in 0..20 {
            now += FRAME;
            s.keys([1.0, 1.0], now, &t);
        }
        let [x, y] = s.keys([1.0, 1.0], now, &t);
        assert!((x.hypot(y) - 1.0).abs() < 0.001 && (x - y).abs() < 0.001, "two keys are one whole push: {x} {y}");
        for _ in 0..20 {
            now += FRAME;
            s.keys([0.0, 0.0], now, &t);
        }
        assert_eq!(s.keys([0.0, 0.0], now, &t), [0.0; 2]);
    }
}
