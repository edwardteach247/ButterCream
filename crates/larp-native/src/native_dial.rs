//! A minigame that turns the left stick round (the coffee table's screws in "Building a Life"): the mouse holds
//! the stick where it was pushed, so moving it in an arc turns the stick; the movement keys turn it too.
//!
//! The keys alone jumped between eight places, and at the four straight ones the other axis was an exact 0,
//! which pool's script read as no stick at all.

use std::time::Instant;

use crate::native_meditation::{Stick, Tuning};

/// Mouse counts from the middle to the rim.
const REACH: f32 = 120.0;
/// Nearer the middle than this is no push.
const LEAST: f32 = 0.25;
/// What the idle axis is held at beside a pushed one.
const BESIDE: f32 = 0.005;

/// x + right, y + down, as the title's sources.
#[derive(Debug, Default)]
pub struct Dial {
    at: [f32; 2],
    keys: Stick,
}

impl Dial {
    pub const fn new() -> Self {
        Dial { at: [0.0; 2], keys: Stick::new() }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// One frame: the mouse's counts and the movement keys (each axis -1, 0 or 1). The keys win.
    pub fn step(&mut self, (dx, dy): (i32, i32), keys: [f32; 2], now: Instant) -> [f32; 2] {
        let keyed = self.keys.keys(keys, now, &Tuning::default());
        if keyed != [0.0; 2] {
            self.at = [0.0; 2];
            return keyed;
        }
        let at = [self.at[0] + dx as f32 / REACH, self.at[1] + dy as f32 / REACH];
        let len = at[0].hypot(at[1]);
        self.at = if len > 1.0 { at.map(|v| v / len) } else { at };
        if len < LEAST {
            return [0.0; 2];
        }
        at.map(|v| v / len).map(|v| if v.abs() < BESIDE { BESIDE } else { v })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mouse_arc_turns_the_stick_smoothly_and_rest_holds_it() {
        let (mut d, now) = (Dial::new(), Instant::now());
        let mut last = d.step((0, -300), [0.0; 2], now);
        assert!(last[1] < -0.99 && last[0] != 0.0, "up, the idle axis a hair off 0: {last:?}");
        // Down the right side, as the prompt's arc.
        for n in 1..=36 {
            let a = (n as f32 * 5.0).to_radians();
            let b = a - 5f32.to_radians();
            let step = |v: f32| (v * REACH).round() as i32;
            let now_at = d.step((step(a.sin() - b.sin()), step(b.cos() - a.cos())), [0.0; 2], now);
            assert!((now_at[0] - last[0]).hypot(now_at[1] - last[1]) < 0.2, "no jump: {last:?} {now_at:?}");
            last = now_at;
        }
        assert!(last[1] > 0.9, "ends down: {last:?}");
        assert_eq!(d.step((0, 0), [0.0; 2], now), last);
    }

    #[test]
    fn a_small_move_is_no_push_and_the_keys_win() {
        let (mut d, mut now) = (Dial::new(), Instant::now());
        assert_eq!(d.step((10, 0), [0.0; 2], now), [0.0; 2]);
        for _ in 0..30 {
            now += std::time::Duration::from_millis(16);
            d.step((0, 500), [1.0, 0.0], now);
        }
        let [x, y] = d.step((0, 500), [1.0, 0.0], now);
        assert!(x > 0.99 && y == BESIDE);
    }
}
