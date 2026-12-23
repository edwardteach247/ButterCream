//! The vehicle menu (radio, on demand, vehicle settings) on keys of its own: `VehicleMenuUp`, `VehicleMenuDown`,
//! `VehicleMenuLeft`, `VehicleMenuRight` and `VehicleMenuSelect` in the bindings file.
//!
//! The title works that menu with the right stick (`INPUT_HUD_QUICK_SELECT_STICK_*`) and turns the choice on or
//! off with a controller's A (`INPUT_HUD_QUICK_SELECT_QUICK_USE_RDOWN`, also an item's use in the weapon wheel,
//! hence a line for this menu alone). The mouse moves the stick too (`native_input`, step mode).
//!
//! A key pressed while the menu is up is the menu's alone until it is let go, also if the menu closes first: the
//! right mouse does not aim, W does not drive. A key already held as the menu opens stays what it was.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::native_input::{action_hash, key_down, key_state, our_window_in_front};
use crate::native_live::{self, Live, Standin};

/// The lines, in the order of [`Live::vehicle_menu`].
pub const LINES: [&str; 5] = ["VehicleMenuUp", "VehicleMenuDown", "VehicleMenuLeft", "VehicleMenuRight", "VehicleMenuSelect"];
const SELECT: usize = 4;
/// What turns the choice on or off.
pub const USE: &str = "INPUT_HUD_QUICK_SELECT_QUICK_USE_RDOWN";

static UP: AtomicBool = AtomicBool::new(false);

/// Whether the menu is up, from the frame's stick mode.
pub fn set_up(up: bool) {
    UP.store(up, Relaxed);
}

/// Per key: down at the last look, and the menu's press.
struct Keys {
    down: [AtomicBool; 256],
    ours: [AtomicBool; 256],
}

static KEYS: Keys = Keys::new();

/// Asks for the key itself, whatever is held with it.
const BARE: u32 = 0x1000;

/// The key without a modifier.
const fn bare(vk: u32) -> usize {
    (vk & 0xff) as usize
}

impl Keys {
    const fn new() -> Self {
        Self { down: [const { AtomicBool::new(false) }; 256], ours: [const { AtomicBool::new(false) }; 256] }
    }

    fn step(&self, live: &Live, up: bool, down: impl Fn(u32) -> bool) {
        // A press of ours ends with its key, whatever the file says by then.
        for (vk, ours) in (0u32..).zip(&self.ours) {
            if ours.load(Relaxed) && !down(vk | BARE) {
                ours.store(false, Relaxed);
            }
        }
        let keys = || live.vehicle_menu.iter().flatten().copied();
        for vk in keys() {
            if up && down(vk) && !self.down[bare(vk)].load(Relaxed) {
                self.ours[bare(vk)].store(true, Relaxed);
            }
        }
        for vk in keys() {
            self.down[bare(vk)].store(down(vk), Relaxed);
        }
    }

    fn ours(&self, vk: u32) -> bool {
        self.ours[bare(vk)].load(Relaxed)
    }

    fn held(&self, live: &Live, line: usize) -> bool {
        live.vehicle_menu[line].iter().any(|&vk| self.ours(vk))
    }

    /// The stick as the keys push it, x right and y down; `None`: no key is held.
    fn stick(&self, live: &Live) -> Option<[f32; 2]> {
        let [up, down, left, right] = [0, 1, 2, 3].map(|line| f32::from(u8::from(self.held(live, line))));
        let (x, y) = (right - left, down - up);
        // One way at a time, as the mouse.
        if y != 0.0 { Some([0.0, y]) } else { (x != 0.0).then_some([x, 0.0]) }
    }
}

/// Each frame, before any key is fed.
pub fn step() {
    let front = our_window_in_front();
    native_live::read(|live| KEYS.step(live, UP.load(Relaxed), |vk| front && if vk & BARE != 0 { key_down(vk & 0xff) } else { key_state(vk) }));
}

/// Whether the key's press is the menu's: nothing else hears it.
pub fn took(vk: u32) -> bool {
    KEYS.ours(vk)
}

pub fn stick() -> Option<[f32; 2]> {
    native_live::read(|live| KEYS.stick(live))
}

pub fn is_use(action: u32) -> bool {
    static HASH: OnceLock<u32> = OnceLock::new();
    action != 0 && action == *HASH.get_or_init(|| action_hash(USE))
}

/// Whether `standin` is the menu's select, and held; `None`: not the menu's now.
pub fn select(live: &Live, standin: Standin) -> Option<bool> {
    (UP.load(Relaxed) && is_use(standin.action)).then(|| standin.own && KEYS.held(live, SELECT))
}

/// The key the prompt of `action` shows while the menu is up.
pub fn prompt_key(live: &Live, action: u32) -> Option<u32> {
    (UP.load(Relaxed) && is_use(action)).then(|| live.vehicle_menu[SELECT].first().copied()).flatten()
}

#[cfg(test)]
mod tests {
    use super::{Keys, SELECT, USE};
    use crate::native_input::{DEFAULT_BINDINGS, action_hash, pad_source};
    use crate::native_live::parse;

    const RMB: u32 = 2;
    const W: u32 = 0x57;

    #[test]
    fn a_key_is_the_menus_only_when_pressed_in_it() {
        let live = parse("VehicleMenuUp = W\nvehiclemenuright = WheelDown\nVehicleMenuSelect = Mouse2\n", |_| None);
        let keys = Keys::new();
        let frame = |up: bool, held: &[u32]| keys.step(&live, up, |vk| held.contains(&(vk & !super::BARE)));
        // Driving as the menu opens: still driving.
        frame(false, &[W]);
        frame(true, &[W]);
        assert!(!keys.ours(W) && keys.stick(&live).is_none());
        frame(true, &[]);
        frame(true, &[W]);
        assert!(keys.ours(W));
        assert_eq!(keys.stick(&live), Some([0.0, -1.0]));
        frame(true, &[0x0b]);
        assert_eq!(keys.stick(&live), Some([1.0, 0.0]));
        // The menu closes before the button is let go: it does not start to aim.
        frame(true, &[RMB]);
        assert!(keys.held(&live, SELECT));
        frame(false, &[RMB]);
        assert!(keys.ours(RMB));
        frame(false, &[]);
        frame(false, &[RMB]);
        assert!(!keys.ours(RMB));
    }

    #[test]
    fn the_shipped_file_selects_on_space_and_leaves_the_weapon_wheel_its_key() {
        let live = parse(DEFAULT_BINDINGS, pad_source);
        assert_eq!(live.vehicle_menu[SELECT], [0x20]);
        assert!(live.vehicle_menu[..SELECT].iter().all(Vec::is_empty));
        let wheel = &live.actions[&action_hash(USE)];
        assert!(!wheel.blocked && wheel.keys == live.buttons[&0x3006]);
    }
}
