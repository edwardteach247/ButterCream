//! Cutting a container's lock with the grinder: the prompt is a ring with a pink band, and the cut goes faster with the
//! trigger held inside it. No custom bar overlay is drawn — the title's own ring shows the pressure.
//!
//! Ported from `jfmmm/jf-pc-native-controls` `229ffd0` + `7b20341` (GPL-3.0-or-later).

/// Mouse counts from the trigger let go to all the way down.
pub const REACH: f32 = 1500.0;

/// Where the first press of a cut starts.
const START: f32 = REACH / 3.0;

/// Whether the grinder is at work, by the title's active actions (names without `INPUT_`).
pub fn grinds(on: impl Fn(&str) -> bool) -> bool {
    ["ATTACK", "AIM", "LOOK_LR"].iter().all(|a| on(a)) && !["MOVE_LR", "MELEE_ATTACK", "SNAPGUN_LR"].iter().any(|a| on(a))
}

#[derive(Debug, Default)]
pub struct Grind {
    /// Counts above no pressure, within [`REACH`].
    at: f32,
    /// The attack button was held last frame.
    held: bool,
}

impl Grind {
    pub const fn new() -> Self {
        Grind { at: START, held: false }
    }

    /// The cut is over: the next one starts at [`START`].
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// One frame: whether the attack button is held and the mouse's vertical counts (+ down) since the last.
    /// Returns the trigger's depth (0 to 1) while it is held.
    pub fn step(&mut self, held: bool, dy: i32) -> Option<f32> {
        let was = std::mem::replace(&mut self.held, held);
        if !held {
            return None;
        }
        // The first held frame carries every count since the last read (the camera's): not the pressure.
        if was {
            self.at = (self.at + dy as f32).clamp(0.0, REACH);
        }
        Some(self.at / REACH)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mouse_sets_the_pressure_while_the_button_is_held() {
        let mut g = Grind::new();
        assert_eq!(g.step(false, 50), None);
        assert_eq!(g.step(true, 9000), Some(START / REACH), "a third at first, the camera's counts dropped");
        g.step(true, -9000);
        assert_eq!(g.step(true, REACH as i32 / 2), Some(0.5), "down: more");
        assert_eq!(g.step(true, -(REACH as i32) / 4), Some(0.25), "up: less, by the same for each count");
        assert_eq!(g.step(true, 0), Some(0.25), "held still, it stays");
        assert_eq!(g.step(false, 0), None);
        assert_eq!(g.step(true, -9000), Some(0.25), "a fresh press goes back to it");
        assert_eq!(g.step(true, -9000), Some(0.0));
        assert_eq!(g.step(true, 9000), Some(1.0));
        g.reset();
        assert_eq!(g.step(true, 0), Some(START / REACH));
    }

    #[test]
    fn told_from_play_and_the_snap_gun() {
        let grind = ["ATTACK", "AIM", "LOOK_LR"];
        let with = |more: &'static str| move |a: &str| grind.contains(&a) || a == more;
        assert!(grinds(with("")));
        assert!(!grinds(with("MOVE_LR")), "walking");
        assert!(!grinds(with("MELEE_ATTACK")));
        assert!(!grinds(with("SNAPGUN_LR")));
        assert!(!grinds(|a| a == "ATTACK" || a == "AIM"), "a lock pick: no look");
    }
}
