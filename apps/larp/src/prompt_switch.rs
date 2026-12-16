//! `400 ms` hold-debounced button prompt switching (`57-larp-more-better` `prompt_switch.rs`).
//!
//! Prevents rapid prompt icon flickering when a stick and mouse move together
//! or a resting device emits a transient blip: a new input device must remain
//! the latest candidate for at least [`HOLD_MS`] (400 ms) before changing the
//! displayed button prompt set.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use larp_game::prompts::Style;
use larp_hle::modules::gameinput::LastInput;

pub(crate) const HOLD_MS: u64 = 400;
const LOOK_BITS: u32 = 8;
const LOOK_MASK: u64 = (1 << LOOK_BITS) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Selection {
    Live,
    Pinned(Style),
    Stock,
}

#[allow(dead_code)]
pub(crate) fn selection(raw: Option<&str>) -> Selection {
    let raw = raw.map(|value| value.trim().to_ascii_lowercase());
    match raw.as_deref() {
        Some("xbox") => Selection::Stock,
        Some("playstation" | "ps" | "ps4" | "ps5" | "dualsense") => {
            Selection::Pinned(Style::PlayStation)
        }
        Some("nintendo" | "switch" | "pro") => Selection::Pinned(Style::Nintendo),
        Some("keys" | "keycaps" | "keyboard" | "kb" | "kbm" | "mnk") => {
            Selection::Pinned(Style::KeyCaps)
        }
        _ => Selection::Live,
    }
}

#[allow(dead_code)]
pub(crate) fn look_of(input: LastInput) -> Option<Style> {
    match input {
        LastInput::KeyboardMouse => Some(Style::KeyCaps),
        LastInput::PlayStationPad => Some(Style::PlayStation),
        LastInput::NintendoPad => Some(Style::Nintendo),
        LastInput::Pad | LastInput::None => None,
    }
}

const fn look_code(look: Option<Style>) -> u8 {
    match look {
        None | Some(Style::Xbox) => 0,
        Some(Style::KeyCaps) => 1,
        Some(Style::PlayStation) => 2,
        Some(Style::Nintendo) => 3,
    }
}

const fn look_from_code(code: u8) -> Option<Style> {
    match code {
        1 => Some(Style::KeyCaps),
        2 => Some(Style::PlayStation),
        3 => Some(Style::Nintendo),
        _ => None,
    }
}

#[allow(dead_code)]
pub(crate) struct Debounce {
    shown: AtomicU8,
    pending: AtomicU64,
}

#[allow(dead_code)]
impl Debounce {
    pub(crate) const fn new() -> Self {
        Self {
            shown: AtomicU8::new(0),
            pending: AtomicU64::new(0),
        }
    }

    pub(crate) fn start(&self, look: Option<Style>) {
        self.shown.store(look_code(look), Ordering::Relaxed);
        self.pending.store(0, Ordering::Release);
    }

    pub(crate) fn note(&self, look: Option<Style>, now_ms: u64) {
        let since = now_ms.min(u64::MAX >> LOOK_BITS) << LOOK_BITS;
        self.pending
            .store(since | u64::from(look_code(look) + 1), Ordering::Release);
    }

    pub(crate) fn pick(&self, now_ms: u64) -> Option<Style> {
        let pending = self.pending.load(Ordering::Acquire);
        let candidate = u8::try_from(pending & LOOK_MASK).unwrap_or(0);
        if candidate != 0 && now_ms.saturating_sub(pending >> LOOK_BITS) >= HOLD_MS {
            self.shown.store(candidate - 1, Ordering::Relaxed);
        }
        look_from_code(self.shown.load(Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use larp_game::prompts::Style;
    use larp_hle::modules::gameinput::LastInput;

    use super::{Debounce, HOLD_MS, Selection, look_of, selection};

    const FRAME_MS: u64 = 16;

    #[test]
    fn unset_auto_or_unknown_follows_the_last_device() {
        for raw in [None, Some("auto"), Some(" AUTO "), Some(""), Some("anything")] {
            assert_eq!(selection(raw), Selection::Live, "{raw:?}");
        }
    }

    #[test]
    fn a_named_look_pins_it() {
        assert_eq!(selection(Some("xbox")), Selection::Stock);
        assert_eq!(selection(Some(" Xbox ")), Selection::Stock);
        for raw in ["playstation", "ps", "ps4", "ps5", "PS5", "dualsense"] {
            assert_eq!(selection(Some(raw)), Selection::Pinned(Style::PlayStation), "{raw}");
        }
        for raw in ["nintendo", "switch", "pro"] {
            assert_eq!(selection(Some(raw)), Selection::Pinned(Style::Nintendo), "{raw}");
        }
        for raw in ["keys", "keycaps", "keyboard", "kb", "kbm", "mnk", "KBM"] {
            assert_eq!(selection(Some(raw)), Selection::Pinned(Style::KeyCaps), "{raw}");
        }
    }

    #[test]
    fn each_device_shows_its_own_look() {
        assert_eq!(look_of(LastInput::KeyboardMouse), Some(Style::KeyCaps));
        assert_eq!(look_of(LastInput::Pad), None);
        assert_eq!(look_of(LastInput::PlayStationPad), Some(Style::PlayStation));
        assert_eq!(look_of(LastInput::NintendoPad), Some(Style::Nintendo));
    }

    #[test]
    fn a_device_kept_in_use_for_the_hold_switches_the_look() {
        let debounce = Debounce::new();
        debounce.start(None);
        let steps = [
            (1_000, Some(Style::KeyCaps)),
            (5_000, Some(Style::PlayStation)),
            (9_000, Some(Style::Nintendo)),
            (13_000, None),
            (17_000, Some(Style::KeyCaps)),
        ];
        let mut shown = None;

        for (at, look) in steps {
            debounce.note(look, at);
            assert_eq!(debounce.pick(at + HOLD_MS - 1), shown, "before the hold at {at}");
            assert_eq!(debounce.pick(at + HOLD_MS), look, "after the hold at {at}");
            shown = look;
        }
    }

    #[test]
    fn stick_and_mouse_moving_together_keep_the_current_look() {
        for (shown, other) in [
            (None, Some(Style::KeyCaps)),
            (Some(Style::KeyCaps), None),
            (Some(Style::PlayStation), Some(Style::KeyCaps)),
        ] {
            let debounce = Debounce::new();
            debounce.start(shown);
            for frame in 0..300 {
                let at = frame * FRAME_MS;
                debounce.note(if frame % 2 == 0 { other } else { shown }, at);
                assert_eq!(debounce.pick(at), shown, "frame {frame}");
            }
        }
    }

    #[test]
    fn a_blip_shorter_than_the_hold_leaves_the_look() {
        let debounce = Debounce::new();
        debounce.start(Some(Style::KeyCaps));
        debounce.note(None, 1_000);
        assert_eq!(debounce.pick(1_000 + HOLD_MS - 1), Some(Style::KeyCaps));
        debounce.note(Some(Style::KeyCaps), 1_000 + HOLD_MS - 1);
        assert_eq!(debounce.pick(60_000), Some(Style::KeyCaps));
    }
}
