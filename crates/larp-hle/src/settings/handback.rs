//! When the F10 menu closes, the title gets no input for as long as one of the menu's own
//! actions is still held, so the press that closed it (B, Escape, F10) does not reach the game
//! as well. Only the menu's own actions count: a key Windows reports held for good, a key held
//! on purpose, or a stick resting a little off its centre does not keep the title's input off.
//! A menu action held longer than [`LONGEST`] hands the input back anyway.
//!
//! Before, the menu waited for nothing at all to be pressed (any key, any stick or trigger
//! past a quarter), so one key that never read as released kept the pad, keyboard and mouse
//! look off until the window lost focus.
//!
//! From nerr-kodachrome (kodachromez) 6823f10 "Menus hand the input back once their own actions
//! are let go", GPL-3.0-or-later (its `larp_gpu::overlay::handback`).

use std::time::{Duration, Instant};

/// The longest the title's input stays off after the menu closes.
pub(super) const LONGEST: Duration = Duration::from_secs(1);

/// Why the input went back to the title.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Back {
    /// No menu action was held at a poll.
    Released,
    /// A menu action was still held after [`LONGEST`].
    Backstop,
}

/// The menu's hand-back after it closes.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct HandBack {
    since: Option<Instant>,
}

impl HandBack {
    /// The menu closed at `now`: hold the title's input from here.
    pub(super) fn start(&mut self, now: Instant) {
        self.since = Some(now);
    }

    /// The menu opened: nothing to hand back.
    pub(super) fn cancel(&mut self) {
        self.since = None;
    }

    /// The title's input is still held back.
    #[cfg(test)]
    pub(super) fn active(&self) -> bool {
        self.since.is_some()
    }

    /// A poll at `now` with `menu_action_held`: `Ok(true)` while the title is still to get
    /// nothing, `Ok(false)` with nothing to hand back, and `Err((why, how long))` at the poll
    /// that hands the input back (that poll's input goes to the title).
    pub(super) fn poll(&mut self, menu_action_held: bool, now: Instant) -> Result<bool, (Back, Duration)> {
        let Some(since) = self.since else { return Ok(false) };
        let held_for = now.saturating_duration_since(since);
        let why = if !menu_action_held {
            Back::Released
        } else if held_for >= LONGEST {
            Back::Backstop
        } else {
            return Ok(true);
        };
        self.since = None;
        Err((why, held_for))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hands_back_at_the_first_poll_without_a_menu_action() {
        let t = Instant::now();
        let mut h = HandBack::default();
        assert_eq!(h.poll(false, t), Ok(false));
        h.start(t);
        assert!(h.active());
        // Whatever else is down (a stuck key, a drifting stick) is not a menu action.
        assert_eq!(h.poll(false, t + Duration::from_millis(8)), Err((Back::Released, Duration::from_millis(8))));
        assert!(!h.active());
        assert_eq!(h.poll(false, t + Duration::from_millis(16)), Ok(false));
    }

    #[test]
    fn a_held_menu_action_holds_until_released_or_the_backstop() {
        let t = Instant::now();
        let mut h = HandBack::default();
        h.start(t);
        assert_eq!(h.poll(true, t + Duration::from_millis(100)), Ok(true));
        assert_eq!(h.poll(true, t + Duration::from_millis(999)), Ok(true));
        assert_eq!(h.poll(true, t + LONGEST), Err((Back::Backstop, LONGEST)));
        assert_eq!(h.poll(true, t + LONGEST * 2), Ok(false));

        h.start(t);
        assert_eq!(h.poll(true, t + Duration::from_millis(50)), Ok(true));
        assert!(matches!(h.poll(false, t + Duration::from_millis(60)), Err((Back::Released, _))));
    }

    #[test]
    fn opening_again_cancels() {
        let t = Instant::now();
        let mut h = HandBack::default();
        h.start(t);
        h.cancel();
        assert!(!h.active());
        assert_eq!(h.poll(true, t), Ok(false));
    }
}
