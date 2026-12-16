//! Let the title see the pad in use drop out (`#6582`, `02-larpcity 09efe789`).
//!
//! The keyboard's stand-in pad connects whenever the host has no pad, so when
//! the last physical pad went away the title was handed another gamepad in the
//! same poll and never showed its own "controller disconnected" pause screen.
//! Now, when the pad in use goes away (after [`super::grace`]'s grace period),
//! the stand-in is held back so the title sees no gamepad and pauses play. The
//! next keyboard/mouse use brings the stand-in back; a reconnecting pad is the
//! title's to take (or takes over the stand-in via [`super::takeover`]).
//!
//! "In use" follows [`super::last_input`]: an idle pad powering off while
//! keyboard & mouse are playing changes nothing, and drops while F10 or the
//! pipeline hold owns input never trigger the hold.

use super::LastInput;

/// The host's input at one poll.
#[derive(Clone, Copy)]
pub(super) struct Seen {
    /// A host pad is connected (after [`super::grace`]).
    pub any_pad: bool,
    /// The device the player used last, this poll's input included.
    pub last: LastInput,
    /// F10 or the pipeline hold owns input.
    pub blocked: bool,
}

#[derive(Default)]
pub(super) struct DropPause {
    had_pad: bool,
    held: bool,
}

impl DropPause {
    /// One poll: whether the keyboard's stand-in pad is held back.
    pub(super) fn poll(&mut self, seen: Seen) -> bool {
        let lost = self.had_pad && !seen.any_pad;
        let found = !self.had_pad && seen.any_pad;
        self.had_pad = seen.any_pad;
        if self.held {
            if found {
                tracing::info!("input: a pad connected after the pad in use dropped out");
                self.held = false;
            } else if seen.last == LastInput::KeyboardMouse {
                tracing::info!(
                    "input: keyboard or mouse used after the pad dropped out: the keyboard's stand-in pad connects"
                );
                self.held = false;
            }
        } else if lost {
            if seen.blocked {
                tracing::info!(
                    "input: the pad in use is gone while F10 or the pipeline hold owns input: the stand-in pad connects"
                );
            } else if matches!(seen.last, LastInput::None | LastInput::KeyboardMouse) {
                tracing::info!(
                    last = ?seen.last,
                    "input: a pad is gone, but it was not the device used last: the stand-in pad connects"
                );
            } else {
                tracing::info!(
                    "input: the pad in use is gone: the title is left with no gamepad (its own controller-disconnected \
                     screen) until the keyboard, mouse or a pad"
                );
                self.held = true;
            }
        }
        self.held
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAD: Seen = Seen {
        any_pad: true,
        last: LastInput::Pad,
        blocked: false,
    };
    const GONE: Seen = Seen {
        any_pad: false,
        ..PAD
    };
    const KBM: Seen = Seen {
        any_pad: false,
        last: LastInput::KeyboardMouse,
        blocked: false,
    };

    #[test]
    fn the_pad_in_use_going_holds_the_stand_in_back_until_the_keyboard_or_mouse() {
        let mut p = DropPause::default();
        assert!(!p.poll(PAD));
        assert!((0..1000).all(|_| p.poll(GONE)));
        assert!(!p.poll(KBM));
        assert!(!p.poll(KBM));
    }

    #[test]
    fn every_kind_of_pad_counts_as_the_pad_in_use() {
        for kind in [
            LastInput::Pad,
            LastInput::PlayStationPad,
            LastInput::NintendoPad,
        ] {
            let mut p = DropPause::default();
            p.poll(Seen { last: kind, ..PAD });
            assert!(p.poll(Seen { last: kind, ..GONE }), "{kind:?}");
        }
    }

    #[test]
    fn a_pad_connecting_again_ends_it_and_another_drop_holds_again() {
        let mut p = DropPause::default();
        p.poll(PAD);
        assert!(p.poll(GONE));
        assert!(!p.poll(PAD));
        assert!(p.poll(GONE));
        assert!(!p.poll(PAD));
        p.poll(Seen {
            last: LastInput::KeyboardMouse,
            ..PAD
        });
        assert!(!p.poll(KBM));
        assert!(!p.poll(PAD));
        assert!(p.poll(GONE));
    }

    #[test]
    fn no_hold_when_the_keyboard_was_used_last_nothing_was_used_or_f10_holds_input() {
        let mut p = DropPause::default();
        p.poll(Seen {
            last: LastInput::KeyboardMouse,
            ..PAD
        });
        assert!(!p.poll(KBM));
        let mut p = DropPause::default();
        p.poll(Seen {
            last: LastInput::None,
            ..PAD
        });
        assert!(!p.poll(Seen {
            last: LastInput::None,
            ..GONE
        }));
        let mut p = DropPause::default();
        p.poll(PAD);
        assert!(!p.poll(Seen {
            blocked: true,
            ..GONE
        }));
        assert!(!p.poll(GONE));
        let mut p = DropPause::default();
        assert!(!p.poll(GONE));
    }
}
