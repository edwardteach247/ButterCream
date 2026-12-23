//! The driver's middle finger on a key of its own (`MiddleFinger` in the bindings file). With nothing in the hand the
//! title makes the vehicle's attack the insult, on the same button as the gun, and people get angry at it. So with bare
//! hands the fire key does nothing here, and this key is the fire key instead, with all that is on it (the attack's own
//! actions alone are not enough). With a gun out the fire key is as it was and this one does nothing.
//!
//! A fire truck's cannon is on that button too, and the left mouse steers: the cannon has a key of its own the same way
//! (`VehicleCannon`), in anything on the ground with weapons of its own. There the fire key fires nothing.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

use larp_hle::steering::{Kind, driven};

use crate::item_use::{Native, PLAYER_PED_ID, fits, native};
use crate::native_input::{BASE, action_hash, our_window_in_front, vk_down};
use crate::native_live::{self, Live};

const IS_PED_ARMED: Native = (0x4a8_9230, 0xf5c1_568e_3496_f097);
/// The pad buttons that the fire key is on.
const RB: u32 = 0x300b;
const RT: u32 = 0x300c;
/// Anything in the hand: melee, thrown, guns.
const ARMED_WITH_ANY: u64 = 7;
const VEHICLE_PED_IS_USING: Native = (0x4bf_5050, 0xe5d1_5782_9f6b_52fe);
const VEHICLE_HAS_WEAPONS: Native = (0x4a8_1010, 0x73ec_afc5_b85f_cebb);

/// The fire keys do nothing until they are let go.
static MASKED: AtomicBool = AtomicBool::new(false);
/// The middle finger's key or the cannon's is the fire key now.
static PRESSED: AtomicBool = AtomicBool::new(false);
/// The fire key is held in a vehicle whose cannon has its own key: it does nothing.
static FIRE_TAKEN: AtomicBool = AtomicBool::new(false);
/// The cannon's key fires it: it does nothing else.
static CANNON: AtomicBool = AtomicBool::new(false);

fn attacks() -> &'static [u32; 3] {
    static ATTACKS: OnceLock<[u32; 3]> = OnceLock::new();
    ATTACKS.get_or_init(|| ["INPUT_VEH_ATTACK", "INPUT_VEH_CAR_ATTACK", "INPUT_VEH_BOAT_ATTACK"].map(action_hash))
}

/// What the fire button would do for the driver.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Found {
    /// A gun, or not known: shooting is never taken away by mistake.
    #[default]
    Other,
    /// Empty hands, in a vehicle with no weapons: the insult.
    Bare,
    /// Empty hands, in a vehicle with weapons of its own.
    Cannon,
}

fn in_hand() -> Found {
    static READY: OnceLock<bool> = OnceLock::new();
    static SAID: AtomicU8 = AtomicU8::new(u8::MAX);
    let base = BASE.load(Relaxed);
    if base == 0 || !*READY.get_or_init(|| fits(base, &[PLAYER_PED_ID, IS_PED_ARMED, VEHICLE_PED_IS_USING, VEHICLE_HAS_WEAPONS])) {
        return Found::Other;
    }
    let ped = native(base, PLAYER_PED_ID, &mut []);
    let vehicle = native(base, VEHICLE_PED_IS_USING, &mut [ped[0], ped[1], 0]);
    if ped[0] == 0 || vehicle[0] == 0 {
        return Found::Other;
    }
    let armed = native(base, IS_PED_ARMED, &mut [ped[0], ped[1], ARMED_WITH_ANY])[0] & 0xff != 0;
    let weapons = native(base, VEHICLE_HAS_WEAPONS, &mut [vehicle[0], vehicle[1]])[0] & 0xff != 0;
    let code = u8::from(armed) | u8::from(weapons) << 1;
    if SAID.swap(code, Relaxed) != code {
        tracing::info!(armed, weapons, "native input: middle finger: what the driver and the vehicle have");
    }
    match (armed, weapons) {
        (true, _) => Found::Other,
        (false, false) => Found::Bare,
        (false, true) => Found::Cannon,
    }
}

/// One key's hold. What it found when it went down stays until it is let go: the left mouse may be held to steer while
/// a gun is taken out.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Hold {
    down: bool,
    found: Found,
}

impl Hold {
    /// What it found, while held. `find` is asked as it goes down only.
    fn step(&mut self, down: bool, find: impl FnOnce() -> Found) -> Found {
        self.found = match (down, self.down) {
            (false, _) => Found::Other,
            (true, true) => self.found,
            (true, false) => find(),
        };
        self.down = down;
        self.found
    }
}

/// Each frame, before the keys are fed. The title's update thread only. With no key for one, that one is as the title
/// has it. `phone`: the phone is out, and the cannon's key may be what closes it.
pub fn step(phone: bool) {
    static HOLDS: Mutex<[Hold; 3]> = Mutex::new([Hold { down: false, found: Found::Other }; 3]);
    let (has_finger, has_cannon, fire, finger, cannon) = native_live::read(|live| {
        let down = |keys: &[u32]| keys.iter().any(|&vk| vk_down(vk));
        (!live.middle_finger.is_empty(), !live.cannon.is_empty(), attacks().iter().any(|a| live.actions.get(a).is_some_and(|a| down(&a.keys))), down(&live.middle_finger), down(&live.cannon))
    });
    let on = our_window_in_front() && larp_hle::native::mouse_captured();
    let find = || match driven() {
        Some(kind) if !kind.flies() => match in_hand() {
            // A boat's guns stay on the fire key.
            Found::Cannon if kind != Kind::Car => Found::Other,
            found => found,
        },
        _ => Found::Other,
    };
    let mut holds = HOLDS.lock().unwrap_or_else(PoisonError::into_inner);
    let fire = holds[0].step(on && fire && (has_finger || has_cannon), find);
    MASKED.store(has_finger && fire == Found::Bare, Relaxed);
    FIRE_TAKEN.store(has_cannon && fire == Found::Cannon, Relaxed);
    let finger = holds[1].step(on && finger, find) == Found::Bare;
    let cannon = holds[2].step(on && cannon, || if phone { Found::Other } else { find() }) == Found::Cannon;
    if CANNON.swap(cannon, Relaxed) != cannon {
        tracing::info!(on = cannon, "native input: vehicle cannon key");
    }
    PRESSED.store(finger || cannon, Relaxed);
}

/// The fire keys do not work `action` now.
pub fn masked(action: u32) -> bool {
    MASKED.load(Relaxed) && action != 0 && attacks().contains(&action)
}

/// The cannon's key fires it now. That key may be the aim's too, and then it does not aim.
pub fn cannon() -> bool {
    CANNON.load(Relaxed)
}

/// `vk` is the cannon's key firing it, or the fire key where the cannon has its own: it does not work `action` (0: any).
/// The fire key keeps an excavator's claw.
pub fn taken(live: &Live, action: u32, vk: u32) -> bool {
    static CLAW: OnceLock<u32> = OnceLock::new();
    (cannon() && live.cannon.contains(&vk))
        || (FIRE_TAKEN.load(Relaxed) && is_fire_key(live, vk) && action != *CLAW.get_or_init(|| action_hash("INPUT_VEH_ARTICULATED_ARM_ATTACHMENT")))
}

fn is_fire_key(live: &Live, vk: u32) -> bool {
    attacks().iter().any(|a| live.actions.get(a).is_some_and(|a| a.keys.contains(&vk)))
}

/// The middle finger's or the cannon's key presses `action` now, whatever the fire key is.
pub fn presses(action: u32) -> bool {
    PRESSED.load(Relaxed) && action != 0 && attacks().contains(&action)
}

/// The middle finger's or the cannon's key stands for `vk`, a fire key, on what is on the pad's two right buttons, and as the mouse's
/// own button (`None`).
pub fn stands_for(live: &Live, button: Option<u32>, vk: u32) -> bool {
    PRESSED.load(Relaxed)
        && button.is_none_or(|b| matches!(b, RB | RT))
        && is_fire_key(live, vk)
}

#[cfg(test)]
mod tests {
    use super::{Found, Hold};

    #[test]
    fn what_a_press_found_stays_until_it_is_let_go() {
        let mut hold = Hold::default();
        for found in [Found::Bare, Found::Cannon, Found::Other] {
            assert_eq!(hold.step(true, || found), found);
            assert_eq!(hold.step(true, || panic!("asked once")), found, "a gun taken out while held");
            assert_eq!(hold.step(false, || panic!("let go")), Found::Other);
        }
    }
}
