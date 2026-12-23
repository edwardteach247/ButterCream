//! The home gym's equipment (bench press, pull-ups, squats, deadlifts, kettlebell) with the mouse.
//!
//! On the pad both triggers are held together: that picks the equipment up and starts a set. The
//! trigger DEPTH is not where the weight is but which way it goes: pulled all the way the weight
//! rises (the title's dial in the corner fills), let almost off it comes down, in between it stays.
//! On the PC both triggers are mouse buttons, all or nothing, so the weight slammed.
//!
//! A controller's lift (logged live, 2026-12-10): both triggers pulled all the way in a tenth of a
//! second, HELD at 1.0 for 3 to 5 seconds while the title's dial in the corner fills, then eased off to
//! 0 over about a second and a half to bring the weight down. The dial is the weight, not the triggers:
//! it fills over time at full force, so nothing can make it follow the mouse's place directly.
//!
//! The title reads the depth in three bands: near full the weight rises, near empty it comes down,
//! in between it stays. A mouse place walked through that middle band was a dead zone (live,
//! 2026-12-10: the whole bar had to be crossed before the bench unracked, lifted or lowered); a move's
//! direction alone sent the mouse off the pad (a deadlift ran 4,500 counts up). So here the aim button
//! (right mouse) is the set and where it was pressed is the anchor: the mouse above the anchor is full
//! force, below it the weight comes down, held still it stays. The place stops at
//! [`Tuning::reach`] either way, so crossing back is always a short move on a small patch of the pad.
//! The title itself decides what up and down do for each piece of equipment (the bench unracks on the
//! first lift, the kettlebell has no rest band).
//! Below the anchor is a trigger's travel, not one value: the first part ([`Tuning::fade`]) is the floor
//! (the weight lowered under control), past it the depth fades to 0 at the reach, where the weight drops
//! as it does when a controller lets both triggers go (it falls on the player and costs stamina). A
//! single floor for every place below let a slammed mouse lower the weight gently: a perfect set every
//! time (live, 2026-12-12).
//! Released, the triggers go to 0 (the set ends, as letting both triggers go does). The left mouse
//! button reaches no binding while a gym set is up (its other bindings knocked the player out of the set, as
//! they did in pool); it is the set's tap instead, the pretend pad's A (`INPUT_SCRIPT_RDOWN`: the cardio
//! machines' spammed press, the weights' push harder), so a set plays one-handed on the mouse.
//!
//! The depth reaches the title as the pretend pad's analog triggers (`larp_hle::native::set_gym_triggers`),
//! not native input's own trigger sources: those are KBM mouse-button sources, which the title reads as
//! all or nothing (any depth was a full pull: one RMB press completed a pull-up).
//!
//! The game reads the same actions for every piece of equipment (live: `INPUT_SCRIPT_LT`,
//! `INPUT_SCRIPT_RT`, `INPUT_SCRIPT_RDOWN` (A: tap to push harder) and `INPUT_MINIGAME_QUIT` (B), the
//! mapping sets are identical), so the equipment cannot be told from the input side: the direction
//! (does moving the mouse up raise the weight?) is the same for all of it ([`Tuning::up_sign`]).

/// The set's values ([`Tuning::default`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    /// The force when the set starts, the mouse still at the anchor (both triggers barely pressed).
    pub start: f32,
    /// The force just below the anchor (the weight comes down under control).
    pub floor: f32,
    /// The part of the reach below the anchor (0 to 1) held at [`Tuning::floor`]; past it the force fades
    /// to 0 at the reach, where the weight drops.
    pub fade: f32,
    /// Mouse counts past the anchor either way that count: further is held at this, so coming back
    /// across the anchor is never more than this (the mouse stays on a small patch of the pad).
    pub reach: f32,
    /// +1 (default): above the anchor (the mouse moved UP) is full force. -1: below it is.
    pub up_sign: f32,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning { start: 0.1, floor: 0.05, fade: 0.5, reach: 120.0, up_sign: 1.0 }
    }
}

/// A set's force and the mouse's place from the anchor, between frames.
#[derive(Debug, Default)]
pub struct Gym {
    force: Option<f32>,
    /// Counts above (+) or below (-) the anchor, within [`Tuning::reach`].
    offset: f32,
}

impl Gym {
    pub const fn new() -> Self {
        Gym { force: None, offset: 0.0 }
    }

    /// The aim button is up (or no set): the next press starts again.
    pub fn reset(&mut self) {
        self.force = None;
        self.offset = 0.0;
    }

    /// Counts above (+) or below (-) the anchor, within [`Tuning::reach`].
    pub fn offset(&self) -> f32 {
        self.offset
    }

    /// One frame with the aim button held: the mouse's vertical counts `dy` (+ down) since the last.
    /// Returns the force both triggers are fed.
    pub fn step(&mut self, dy: i32, t: &Tuning) -> f32 {
        // The first held frame carries every count since the last read (the camera's): not the set's.
        // Its place is the anchor.
        let Some(f) = self.force else {
            self.force = Some(t.start);
            self.offset = 0.0;
            return t.start;
        };
        self.offset = (self.offset - t.up_sign * dy as f32).clamp(-t.reach, t.reach);
        let next = if self.offset > 0.0 {
            1.0
        } else if self.offset < 0.0 {
            let deep = -self.offset / t.reach;
            if deep <= t.fade { t.floor } else { t.floor * (1.0 - (deep - t.fade) / (1.0 - t.fade)).max(0.0) }
        } else {
            f
        };
        self.force = Some(next);
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_side_of_the_anchor_is_the_force() {
        let t = Tuning::default();
        let mut g = Gym::new();
        assert_eq!(g.step(-9000, &t), t.start, "the first frame's stale counts are dropped");
        assert_eq!(g.step(0, &t), t.start, "at the anchor: as pressed");
        assert_eq!(g.step(-1, &t), 1.0, "above it is full force");
        assert_eq!(g.step(0, &t), 1.0, "held still, it stays");
        assert_eq!(g.step(-5000, &t), 1.0);
        assert_eq!(g.offset(), t.reach, "pushed far up, the place stops at the reach");
        assert_eq!(g.step(t.reach as i32 - 1, &t), 1.0, "still above");
        assert_eq!(g.step(2, &t), t.floor, "below the anchor after one reach down at most");
        assert_eq!(g.step(5000, &t), 0.0, "slammed to the bottom of the reach: the weight drops");
        assert_eq!(g.step(-(t.reach as i32) - 1, &t), 1.0, "and back above within one reach");
    }

    #[test]
    fn below_the_anchor_is_a_travel() {
        let t = Tuning::default();
        let mut g = Gym::new();
        g.step(0, &t);
        let fade = (t.fade * t.reach) as i32;
        assert_eq!(g.step(fade, &t), t.floor, "the first part below: lowered under control");
        let half = (t.reach as i32 - fade) / 2;
        let mid = g.step(half, &t);
        assert!(mid > 0.0 && mid < t.floor, "further down: shallower ({mid})");
        assert_eq!(g.step(t.reach as i32, &t), 0.0, "the bottom: let go");
    }

    #[test]
    fn reset_restarts() {
        let t = Tuning::default();
        let mut g = Gym::new();
        g.step(0, &t);
        g.step(-200, &t);
        g.reset();
        assert_eq!(g.step(0, &t), t.start);
        assert_eq!(g.offset(), 0.0);
    }
}
