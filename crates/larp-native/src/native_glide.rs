//! The movement keys in a minigame that wants a controller's left stick at an angle (the snap gun, the hotwire's left
//! ring): held, they move the stick, and let go, it stays where it is, as the mouse does with the right one
//! (`crate::native_input`'s position mode).
//!
//! Ported from `jfmmm/jf-pc-native-controls` `d21f5ce` (GPL-3.0-or-later).

use std::time::{Duration, Instant};

/// Whole pushes a second from the middle, or across it: only the angle wants care.
const OUT: f32 = 15.0;
/// Radians a second round the rim as a key goes down: a tap is about 5 degrees, and one of two keys let go a little
/// before the other hardly turns it.
const SLOW: f32 = 1.5;
/// The same once the keys have been held for [`RAMP`]; it grows with the square of the time.
const FAST: f32 = 14.0;
const RAMP: Duration = Duration::from_millis(200);
/// A push this far out is on the rim, and turns.
const RIM: f32 = 0.9;
/// Keys further round than this (radians, 150 degrees) go across the middle.
const ACROSS: f32 = 2.6;
/// Less than this is no push.
const LEAST: f32 = 0.02;
/// What the idle axis is held at beside a pushed one: some scripts read an exact 0 there as no stick at all.
const BESIDE: f32 = 0.005;
/// The longest step counted, after a pause.
const LONGEST: Duration = Duration::from_millis(50);

/// x + right, y + down, as the title's sources.
#[derive(Debug, Default)]
pub struct Glide {
    at: [f32; 2],
    keys: [f32; 2],
    held: Duration,
    last: Option<Instant>,
}

impl Glide {
    pub const fn new() -> Self {
        Glide { at: [0.0; 2], keys: [0.0; 2], held: Duration::ZERO, last: None }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// One frame of the movement keys (each axis -1, 0 or 1).
    pub fn step(&mut self, keys: [f32; 2], now: Instant) -> [f32; 2] {
        let passed = self.last.replace(now).map_or(Duration::ZERO, |last| now.saturating_duration_since(last).min(LONGEST));
        // Another direction starts slowly again: it is a correction.
        if keys != self.keys {
            (self.keys, self.held) = (keys, Duration::ZERO);
        }
        let len = keys[0].hypot(keys[1]);
        if len > 0.0 {
            self.held += passed;
            self.push(keys.map(|k| k / len), passed.as_secs_f32());
        }
        if self.at[0].hypot(self.at[1]) < LEAST {
            return [0.0; 2];
        }
        self.at.map(|v| if v.abs() < BESIDE { BESIDE } else { v })
    }

    /// Towards `way` (a unit vector) for `passed` seconds: round the rim once there, else straight to it.
    fn push(&mut self, way: [f32; 2], passed: f32) {
        let [x, y] = self.at;
        let turn = (x * way[1] - y * way[0]).atan2(x * way[0] + y * way[1]);
        if x.hypot(y) >= RIM && turn.abs() < ACROSS {
            let ramp = (self.held.as_secs_f32() / RAMP.as_secs_f32()).min(1.0);
            let by = (SLOW + (FAST - SLOW) * ramp * ramp) * passed;
            let (y, x) = (y.atan2(x) + turn.clamp(-by, by)).sin_cos();
            self.at = [x, y];
            return;
        }
        let (dx, dy) = (way[0] - x, way[1] - y);
        let part = (OUT * passed / dx.hypot(dy).max(f32::EPSILON)).min(1.0);
        self.at = [x + dx * part, y + dy * part];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: Duration = Duration::from_millis(16);
    const UP: [f32; 2] = [0.0, -1.0];
    const RIGHT: [f32; 2] = [1.0, 0.0];

    fn hold(g: &mut Glide, now: &mut Instant, keys: [f32; 2], frames: u32) -> [f32; 2] {
        for _ in 0..frames {
            *now += FRAME;
            g.step(keys, *now);
        }
        g.step(keys, *now)
    }

    fn degrees([x, y]: [f32; 2]) -> f32 {
        x.atan2(-y).to_degrees()
    }

    #[test]
    fn a_held_key_is_a_whole_push_its_way_and_it_stays() {
        let (mut g, mut now) = (Glide::new(), Instant::now());
        g.step([0.0; 2], now);
        let first = hold(&mut g, &mut now, UP, 1);
        assert!(first[1].abs() < 0.3, "no jump: {first:?}");
        let up = hold(&mut g, &mut now, UP, 40);
        assert!(up[1] < -0.98 && up[0] == BESIDE, "{up:?}");
        assert_eq!(hold(&mut g, &mut now, [0.0; 2], 100), up, "let go, it stays");
    }

    #[test]
    fn taps_reach_the_angles_between_the_eight() {
        let (mut g, mut now) = (Glide::new(), Instant::now());
        let mut last = degrees(hold(&mut g, &mut now, UP, 60));
        for _ in 0..8 {
            let at = hold(&mut g, &mut now, RIGHT, 3);
            hold(&mut g, &mut now, [0.0; 2], 3);
            assert!((0.98..=1.001).contains(&at[0].hypot(at[1])), "still a whole push: {at:?}");
            let turned = degrees(at) - last;
            assert!((2.0..8.0).contains(&turned), "a tap turned it {turned} degrees");
            last = degrees(at);
        }
        let right = hold(&mut g, &mut now, RIGHT, 60);
        assert!((degrees(right) - 90.0).abs() < 1.0, "held, it goes all the way and no further: {right:?}");
    }

    #[test]
    fn two_keys_are_the_diagonal_and_the_other_key_brings_it_back() {
        let (mut g, mut now) = (Glide::new(), Instant::now());
        let both = hold(&mut g, &mut now, [1.0, -1.0], 60);
        assert!((degrees(both) - 45.0).abs() < 1.0 && both[0].hypot(both[1]) <= 1.001, "{both:?}");
        g.reset();
        hold(&mut g, &mut now, UP, 60);
        let mut least = 1.0f32;
        for _ in 0..80 {
            let [x, y] = hold(&mut g, &mut now, [0.0, 1.0], 1);
            least = least.min(x.hypot(y));
        }
        assert!(least < 0.25, "through the middle: {least}");
        assert!(g.at[1] > 0.98);
    }

    #[test]
    fn the_far_side_of_a_quarter_turn_is_as_fine() {
        let (mut g, mut now) = (Glide::new(), Instant::now());
        g.step([0.0; 2], now);
        let right = degrees(hold(&mut g, &mut now, RIGHT, 40));
        // Past the right, then up again: more than a quarter turn from the key, and still a small step.
        let past = degrees(hold(&mut g, &mut now, [0.0, 1.0], 6));
        let back = degrees(hold(&mut g, &mut now, UP, 3));
        assert!(past > right + 5.0, "{right} {past}");
        assert!((2.0..8.0).contains(&(past - back)), "{past} {back}");
    }

    #[test]
    fn a_diagonal_let_go_unevenly_stays_near_it() {
        let (mut g, mut now) = (Glide::new(), Instant::now());
        g.step([0.0; 2], now);
        // W a frame before D, D two frames after W.
        hold(&mut g, &mut now, UP, 1);
        hold(&mut g, &mut now, [1.0, -1.0], 20);
        hold(&mut g, &mut now, RIGHT, 2);
        let at = degrees(hold(&mut g, &mut now, [0.0; 2], 5));
        assert!((at - 45.0).abs() < 5.0, "{at}");
    }
}
