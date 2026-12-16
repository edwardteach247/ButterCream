//! A host pad that connects while the keyboard's stand-in pad is connected
//! takes over the stand-in's device (`#6779`, `02-larpcity 61f7309b`).
//!
//! When the title took the stand-in device (`FALLBACK`) as its gamepad on a
//! keyboard press, disconnecting that device as a wireless pad powered on made
//! the title show its "controller disconnected" screen. Routing the first
//! late-connecting pad onto the stand-in device keeps the device connected and
//! passes its rumble to the pad's host slot; a second pad or a pad already
//! connected on its own device stays on its own device.

use super::{PADS, PadState};

#[derive(Default)]
pub(super) struct Takeover {
    slot: Option<usize>,
}

impl Takeover {
    /// The host slot whose pad is on the stand-in's device.
    pub(super) fn slot(&self) -> Option<usize> {
        self.slot
    }

    /// One poll: takes the pad that is on the stand-in's device out of its
    /// host slot in `pads` and returns it. `own`: per host slot, its own
    /// device was connected at the last poll; `stand_in`: the stand-in's was.
    pub(super) fn poll(
        &mut self,
        pads: &mut [Option<PadState>; PADS],
        own: [bool; PADS],
        stand_in: bool,
    ) -> Option<PadState> {
        if self.slot.is_some_and(|slot| pads[slot].is_none()) {
            tracing::info!("input: the pad on the stand-in pad's device is gone");
            self.slot = None;
        }
        if self.slot.is_none() && stand_in {
            self.slot = (0..PADS).find(|&slot| pads[slot].is_some() && !own[slot]);
            if let Some(slot) = self.slot {
                tracing::info!(
                    slot,
                    "input: a pad connected while the keyboard's stand-in pad was: it takes over the stand-in's device"
                );
            }
        }
        pads[self.slot?].take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: [Option<PadState>; PADS] = [None; PADS];
    const NO_DEVICE: [bool; PADS] = [false; PADS];

    fn pad(buttons: u32) -> Option<PadState> {
        Some(PadState {
            buttons,
            ..Default::default()
        })
    }

    #[test]
    fn a_pad_connecting_beside_the_stand_in_goes_on_its_device_until_it_leaves() {
        let mut t = Takeover::default();
        let mut pads = NONE;
        assert_eq!(t.poll(&mut pads, NO_DEVICE, true), None);
        assert_eq!(t.slot(), None);
        for buttons in [0x4, 0x8, 0] {
            let mut pads = [None, pad(buttons), None, None];
            assert_eq!(t.poll(&mut pads, NO_DEVICE, true), pad(buttons));
            assert_eq!(pads, NONE);
            assert_eq!(t.slot(), Some(1));
        }
        let mut pads = NONE;
        assert_eq!(t.poll(&mut pads, NO_DEVICE, true), None);
        assert_eq!(t.slot(), None);
    }

    #[test]
    fn a_second_pad_keeps_its_own_device() {
        let mut t = Takeover::default();
        assert_eq!(t.poll(&mut [pad(1), None, None, None], NO_DEVICE, true), pad(1));
        let mut pads = [pad(1), pad(2), None, None];
        assert_eq!(t.poll(&mut pads, NO_DEVICE, true), pad(1));
        assert_eq!(pads, [None, pad(2), None, None]);
    }

    #[test]
    fn no_takeover_without_the_stand_in_or_of_a_pad_the_title_has_seen() {
        let mut t = Takeover::default();
        let mut pads = [pad(1), None, None, None];
        assert_eq!(t.poll(&mut pads, NO_DEVICE, false), None);
        assert_eq!(pads, [pad(1), None, None, None]);

        let mut t = Takeover::default();
        assert_eq!(t.poll(&mut [None, pad(1), None, None], NO_DEVICE, true), pad(1));
        let seen = [false, false, true, false];
        assert_eq!(t.poll(&mut [None, pad(1), pad(2), None], seen, true), pad(1));
        let mut pads = [None, None, pad(2), None];
        assert_eq!(t.poll(&mut pads, seen, true), None);
        assert_eq!(pads, [None, None, pad(2), None]);

        let mut t = Takeover::default();
        assert_eq!(t.poll(&mut [None, pad(1), None, None], NO_DEVICE, true), pad(1));
        let mut pads = [None, None, pad(2), pad(3)];
        assert_eq!(t.poll(&mut pads, seen, true), pad(3));
        assert_eq!(pads, [None, None, pad(2), None]);
    }
}
