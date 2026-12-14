//! `LARP_KEY_QUARANTINE` (off by default): a key still held when one of the title's menus, its
//! pause screen or its map closes does nothing in the world until it is let go. Esc, Enter or
//! Space pressed to leave a menu then does not pause again, confirm or jump as the world comes
//! back. Mouse buttons already work this way (`mnk`'s `SWALLOWED`); this is the keys' share.
//!
//! After suren1013's PR #342 (its held-input quarantine, GPL-3.0-or-later), re-written for 1.4
//! without its flaw (it parked every held key at any change of context, so W held while getting
//! into a car, or one poll of a wrong reading, stopped the player until W was pressed again):
//! - only the close of a menu, the pause screen or the map parks keys (`mouselook::menu_or_paused`,
//!   `mapmouse`), never a change between on foot and a vehicle;
//! - only a menu open for [`MIN_OPEN`] or longer (a one-poll misreading is no menu);
//! - the move keys (`MoveUp`, `MoveDown`, `MoveLeft`, `MoveRight`, `Sprint` in bindings.ini) are
//!   never parked;
//! - a menu that opens again frees every parked key (the keys are the menu's there).
//!
//! The title reads the keys from the keyboard readings the poll gives it (both with native mouse
//! and keyboard and through the stand-in pad), and native input's own key reads ask
//! [`parked`] too.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::KeyState;

/// A menu shorter than this is no menu (a misreading for a poll or two): its close parks nothing.
const MIN_OPEN: Duration = Duration::from_millis(150);

/// `LARP_KEY_QUARANTINE=1` (or on/true/yes).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_KEY_QUARANTINE").is_ok_and(|v| switch_on(&v));
        if on {
            tracing::info!(
                "input: keys held when a menu, the pause screen or the map closes wait to be let go (LARP_KEY_QUARANTINE)"
            );
        }
        on
    })
}

fn switch_on(value: &str) -> bool {
    matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
}

/// Keys held at a menu's close, a bit per virtual key, until each is let go.
#[derive(Default)]
struct Quarantine {
    /// Since when a menu has been open (`None` in the world).
    menu_since: Option<Instant>,
    parked: [u64; 4],
}

fn bit(vk: u8) -> (usize, u64) {
    (usize::from(vk >> 6), 1u64 << (vk & 63))
}

impl Quarantine {
    /// One poll: `menu` whether a menu, the pause screen or the map is open, `held` the keys held
    /// now, `exempt` the keys never parked.
    fn step(&mut self, menu: bool, now: Instant, held: &[u8], exempt: impl Fn(u8) -> bool) {
        // A parked key let go is free again.
        let mut still = [0u64; 4];
        for &vk in held {
            if self.is_parked(vk) {
                let (i, b) = bit(vk);
                still[i] |= b;
            }
        }
        self.parked = still;
        if menu {
            if self.menu_since.is_none() {
                self.menu_since = Some(now);
                self.parked = [0; 4];
            }
            return;
        }
        if let Some(since) = self.menu_since.take()
            && now.duration_since(since) >= MIN_OPEN
        {
            for &vk in held.iter().filter(|&&vk| !exempt(vk)) {
                let (i, b) = bit(vk);
                self.parked[i] |= b;
            }
        }
    }

    fn is_parked(&self, vk: u8) -> bool {
        let (i, b) = bit(vk);
        self.parked[i] & b != 0
    }
}

/// The parked keys as the last poll left them, for reads off the poll's thread ([`parked`]).
static PARKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn state() -> std::sync::MutexGuard<'static, Quarantine> {
    static STATE: OnceLock<Mutex<Quarantine>> = OnceLock::new();
    STATE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a menu, the pause screen or the map is open now.
fn menu_open() -> bool {
    crate::mousehook::menu_or_paused() || crate::mapmouse::is_map_active()
}

/// The poll's keys with the parked ones taken out (all of them while the switch is off).
pub(super) fn filter(mut keys: Vec<KeyState>) -> Vec<KeyState> {
    if !enabled() {
        return keys;
    }
    let held: Vec<u8> = keys.iter().map(|k| k.virtual_key).collect();
    let mut q = state();
    let had = q.parked != [0; 4];
    q.step(menu_open(), Instant::now(), &held, super::mouse::movement_key);
    for (slot, v) in PARKED.iter().zip(q.parked) {
        slot.store(v, Relaxed);
    }
    if !had && q.parked != [0; 4] {
        let names: Vec<String> = held.iter().filter(|&&vk| q.is_parked(vk)).map(|vk| format!("{vk:#04x}")).collect();
        tracing::info!(keys = %names.join(" "), "input: a menu closed with keys held; they wait to be let go");
    }
    keys.retain(|k| !q.is_parked(k.virtual_key));
    keys
}

/// Whether `vk` is parked now; the generic Shift, Ctrl and Alt (0x10..=0x12) are either side's.
/// Mouse buttons are never (they have their own rule).
#[allow(dead_code)]
pub(crate) fn parked(vk: u32) -> bool {
    let sides: [u32; 2] = match vk {
        0x10 => [0xA0, 0xA1],
        0x11 => [0xA2, 0xA3],
        0x12 => [0xA4, 0xA5],
        0x07..=0xFF => [vk, vk],
        _ => return false,
    };
    sides.iter().any(|&v| {
        let (i, b) = bit(v as u8);
        PARKED[i].load(Relaxed) & b != 0
    })
}

#[cfg(test)]
mod tests {
    use super::{MIN_OPEN, Quarantine, switch_on};
    use std::time::{Duration, Instant};

    const W: u8 = 0x57;
    const SPACE: u8 = 0x20;
    const ESC: u8 = 0x1B;
    const ENTER: u8 = 0x0D;

    fn wasd(vk: u8) -> bool {
        matches!(vk, 0x57 | 0x41 | 0x53 | 0x44)
    }

    /// A menu open from `t0` for `open`, then closed with `held` down.
    fn closed_after(open: Duration, held: &[u8]) -> (Quarantine, Instant) {
        let t0 = Instant::now();
        let mut q = Quarantine::default();
        q.step(true, t0, held, wasd);
        q.step(true, t0 + open, held, wasd);
        let after = t0 + open + Duration::from_millis(8);
        q.step(false, after, held, wasd);
        (q, after)
    }

    #[test]
    fn the_switch_reads_on_and_off() {
        for on in ["1", "on", " TRUE ", "yes"] {
            assert!(switch_on(on), "{on}");
        }
        for off in ["0", "off", "", "2", "maybe"] {
            assert!(!switch_on(off), "{off}");
        }
    }

    #[test]
    fn a_key_held_through_a_menu_close_is_parked() {
        let (q, _) = closed_after(Duration::from_millis(400), &[SPACE, ESC, ENTER]);
        for vk in [SPACE, ESC, ENTER] {
            assert!(q.is_parked(vk), "{vk:#x}");
        }
    }

    #[test]
    fn the_move_keys_are_never_parked() {
        let (q, _) = closed_after(Duration::from_millis(400), &[W, 0x41, SPACE]);
        assert!(!q.is_parked(W) && !q.is_parked(0x41));
        assert!(q.is_parked(SPACE));
    }

    #[test]
    fn a_menu_shorter_than_the_hysteresis_parks_nothing() {
        let short = MIN_OPEN - Duration::from_millis(10);
        let (q, _) = closed_after(short, &[SPACE, ESC]);
        assert!(!q.is_parked(SPACE) && !q.is_parked(ESC));
        // One poll of a misread menu.
        let t0 = Instant::now();
        let mut q = Quarantine::default();
        q.step(false, t0, &[SPACE], wasd);
        q.step(true, t0 + Duration::from_millis(8), &[SPACE], wasd);
        q.step(false, t0 + Duration::from_millis(16), &[SPACE], wasd);
        assert!(!q.is_parked(SPACE));
        // Exactly the hysteresis is enough.
        let (q, _) = closed_after(MIN_OPEN, &[SPACE]);
        assert!(q.is_parked(SPACE));
    }

    #[test]
    fn letting_go_frees_the_key_and_a_new_press_counts() {
        let (mut q, t) = closed_after(Duration::from_millis(400), &[SPACE, ENTER]);
        // Still held: still parked, however long.
        q.step(false, t + Duration::from_secs(5), &[SPACE, ENTER], wasd);
        assert!(q.is_parked(SPACE) && q.is_parked(ENTER));
        // Space let go, Enter still down.
        q.step(false, t + Duration::from_secs(6), &[ENTER], wasd);
        assert!(!q.is_parked(SPACE) && q.is_parked(ENTER));
        // Space pressed again: the world's.
        q.step(false, t + Duration::from_secs(7), &[SPACE, ENTER], wasd);
        assert!(!q.is_parked(SPACE) && q.is_parked(ENTER));
    }

    #[test]
    fn only_a_menu_close_parks_keys_in_the_world() {
        // A long stretch in the world with keys going down and up parks nothing (getting into a
        // car is no menu: nothing calls it one).
        let t0 = Instant::now();
        let mut q = Quarantine::default();
        for i in 0..100u64 {
            let held: &[u8] = if i % 3 == 0 { &[SPACE, W] } else { &[ENTER] };
            q.step(false, t0 + Duration::from_millis(8 * i), held, wasd);
            assert!(!q.is_parked(SPACE) && !q.is_parked(ENTER) && !q.is_parked(W));
        }
    }

    #[test]
    fn a_key_pressed_after_the_close_is_not_parked() {
        let (mut q, t) = closed_after(Duration::from_millis(400), &[]);
        q.step(false, t + Duration::from_millis(8), &[SPACE], wasd);
        assert!(!q.is_parked(SPACE));
    }

    #[test]
    fn a_menu_that_opens_again_frees_the_parked_keys() {
        let (mut q, t) = closed_after(Duration::from_millis(400), &[ENTER]);
        assert!(q.is_parked(ENTER));
        q.step(true, t + Duration::from_millis(8), &[ENTER], wasd);
        assert!(!q.is_parked(ENTER), "the menu's own key again");
    }
}
