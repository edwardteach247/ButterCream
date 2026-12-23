//! A car scene that wants the gas held part way (early chapter 2, outside the motel: someone under the hood, the
//! prompt a ring with a pink band). On a controller the right trigger is held half in, inside the band; the gas key
//! is all or nothing, so it always went past the band.
//!
//! Told by its actions (live, 2026-12-18): only `INPUT_VEH_ACCELERATE` and `INPUT_VEH_CAR_ACCELERATE` of the
//! vehicle's are on, no brake and no steering, which driving always has.
//!
//! Here the gas key held is the gas pedal and the mouse is how far down it is, as the gym's meter: up is more gas,
//! down less. The depth is kept between presses within the scene, so once the band is found a fresh press goes back
//! to it.

/// Mouse counts from an empty bar to a full one.
pub const REACH: f32 = 200.0;

/// The trigger depth that fills the scene's ring: about a third of the trigger (live, 2026-12-18: full at 30 to 35%).
pub const RING: f32 = 0.35;

/// Where on the bar (0 to 1) the ring is full. Above it the gas goes on to the whole trigger, which only starting the
/// car wants (live: with the bar topping out at [`RING`] the car did not start).
pub const RING_AT: f32 = 0.85;

/// The trigger depth for a place on the bar: most of it is the ring's third of the trigger, the top the rest.
pub fn trigger(bar: f32) -> f32 {
    let bar = bar.clamp(0.0, 1.0);
    if bar <= RING_AT { bar / RING_AT * RING } else { RING + (bar - RING_AT) / (1.0 - RING_AT) * (1.0 - RING) }
}

#[derive(Debug, Default)]
pub struct Rev {
    /// Counts above no gas, within [`REACH`].
    at: f32,
    /// The gas key was held last frame.
    held: bool,
}

impl Rev {
    pub const fn new() -> Self {
        Rev { at: 0.0, held: false }
    }

    /// The scene is over: the next one starts at no gas.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// One frame of the scene: whether the gas key is held and the mouse's vertical counts (+ down) since the last.
    /// Returns the gas (0 to 1) while it is held.
    pub fn step(&mut self, held: bool, dy: i32) -> Option<f32> {
        let was = std::mem::replace(&mut self.held, held);
        if !held {
            return None;
        }
        // The first held frame carries every count since the last read (the camera's): not the gas.
        if was {
            self.at = (self.at - dy as f32).clamp(0.0, REACH);
        }
        Some(self.at / REACH)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mouse_sets_the_gas_while_the_key_is_held() {
        let mut r = Rev::new();
        assert_eq!(r.step(false, -50), None, "not held: no gas from us");
        assert_eq!(r.step(true, -9000), Some(0.0), "the first frame's stale counts are dropped");
        assert_eq!(r.step(true, -(REACH as i32) / 2), Some(0.5), "half way up: half gas");
        assert_eq!(r.step(true, 0), Some(0.5), "held still, it stays");
        assert_eq!(r.step(true, -5000), Some(1.0), "stops at full");
        assert_eq!(r.step(true, 5000), Some(0.0), "and at none");
    }

    #[test]
    fn most_of_the_bar_is_the_ring_and_the_top_starts_the_car() {
        assert_eq!(trigger(0.0), 0.0);
        assert!((trigger(RING_AT) - RING).abs() < 1e-6, "the ring full at its mark");
        assert!((trigger(RING_AT / 2.0) - RING / 2.0).abs() < 1e-6);
        assert!((trigger(1.0) - 1.0).abs() < 1e-6, "the whole trigger at the top");
    }

    #[test]
    fn a_fresh_press_goes_back_to_the_last_gas() {
        let mut r = Rev::new();
        r.step(true, 0);
        r.step(true, -(REACH as i32) / 4);
        assert_eq!(r.step(false, -300), None);
        assert_eq!(r.step(true, -300), Some(0.25), "counts while let go do not move it");
        r.reset();
        assert_eq!(r.step(true, 0), Some(0.0));
    }
}
