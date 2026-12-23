//! Steering with the mouse, as GTA 5 has it on PC. While it is on, the mouse's motion is a stick that springs back
//! when the mouse rests, and the camera follows by itself: a car's left / right, an aircraft's pitch with its roll
//! or yaw. A helicopter's pitch stays where it was put, as it flies forward only while it leans forward, and
//! so does a bike's lean, forward and back. The title leaves every kind of vehicle's actions on at once, so
//! which one it is comes from the vehicle (`larp_hle::steering`). The keys go before the mouse.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use larp_hle::steering::{Kind, Settings, driven, set_steering, settings};

use crate::native_input::action_hash;
use crate::native_live::Live;
use crate::native_meditation::{Stick, Tuning};

/// Mouse counts that are the whole push at full speed; at the default half twice as many.
const REACH: f32 = 80.0;
/// The time a resting mouse's push takes to fall to about a third.
const REST: Duration = Duration::from_millis(250);

/// A bike's lean begins this far up or down: steering moves the mouse a little that way too.
const LEANS: f32 = 0.2;

/// What the mouse steers this frame: -1 to 1, + right and + nose up (a bike's lean: back).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Push {
    car: f32,
    roll: f32,
    pitch: f32,
    yaw: f32,
    lean: f32,
}

static PUSH: [AtomicU32; 5] = [const { AtomicU32::new(0) }; 5];
/// The yaw's two keys this frame: they are pressed or not, so a part of a push is that part of the frames.
static YAW: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
/// The steering key is the aircraft's: it does nothing else.
static KEY_TAKEN: AtomicBool = AtomicBool::new(false);

fn leans(kind: Kind, s: Settings) -> bool {
    kind == Kind::Bike && s.lean
}

fn push_of(kind: Kind, [x, y]: [f32; 2], s: Settings) -> Push {
    if !kind.flies() {
        let lean = if leans(kind, s) { ((y.abs() - LEANS) / (1.0 - LEANS)).max(0.0).copysign(y) } else { 0.0 };
        return Push { car: x, lean, ..Push::default() };
    }
    let pitch = if s.invert { 0.0 - y } else { y };
    if s.yaw { Push { pitch, yaw: x, ..Push::default() } } else { Push { pitch, roll: x, ..Push::default() } }
}

/// The mouse as a stick, for one kind of vehicle.
fn tuning(kind: Kind, s: Settings) -> Tuning {
    let hold_y = if leans(kind, s) { Some(LEANS) } else { (kind == Kind::Helicopter).then_some(0.0) };
    Tuning { reach: REACH / s.speed, rest: REST, hold_y, ..Tuning::default() }
}

/// Whether the mouse steers: by its own setting, the other way round while the key is held.
const fn steers(always: bool, held: bool) -> bool {
    always != held
}

/// In an aircraft the left mouse would fire all the while it steers. On the ground and the water it keeps its other
/// uses, as in GTA 5: a boat's guns have no other key. (A fire truck's cannon has: [`crate::middle_finger`].)
fn takes_key(kind: Option<Kind>) -> bool {
    kind.is_some_and(Kind::flies)
}

/// Whether the aim is held only by the key that steers: no aiming, as a driver has none on that button. (A passenger
/// does not steer at all, see [`driven`].)
pub fn is_aim_key(steer: &[u32], aim: &[u32], down: impl Fn(u32) -> bool) -> bool {
    let mut held = aim.iter().filter(|&&vk| down(vk)).peekable();
    held.peek().is_some() && held.all(|vk| steer.contains(vk))
}

/// Each frame. `free`: nothing else has the mouse. `aiming`: the aim button is held. `held`: the key is.
/// Whether the mouse steers, and so does not look.
pub fn step(free: bool, aiming: bool, held: bool) -> bool {
    static STICK: Mutex<Stick> = Mutex::new(Stick::new());
    static WAS: AtomicBool = AtomicBool::new(false);
    static SHARE: Mutex<f32> = Mutex::new(0.0);
    let mut stick = STICK.lock().unwrap_or_else(PoisonError::into_inner);
    // Aiming out of a car or on a bike, the mouse is the gun's.
    let kind = if free { driven() } else { None }.filter(|&kind| !(aiming && !kind.flies()));
    KEY_TAKEN.store(takes_key(kind), Relaxed);
    let on = kind.filter(|&kind| steers(settings(kind).always, held));
    let push = if let Some(kind) = on {
        let s = settings(kind);
        push_of(kind, stick.mouse(larp_hle::native::mouse_delta(), Instant::now(), &tuning(kind, s)), s)
    } else {
        stick.reset();
        Push::default()
    };
    for (slot, v) in PUSH.iter().zip([push.car, push.roll, push.pitch, push.yaw, push.lean]) {
        slot.store(v.to_bits(), Relaxed);
    }
    let mut share = SHARE.lock().unwrap_or_else(PoisonError::into_inner);
    let pressed = pulse(&mut share, push.yaw.abs());
    YAW[0].store(pressed && push.yaw < 0.0, Relaxed);
    YAW[1].store(pressed && push.yaw > 0.0, Relaxed);
    set_steering(on.is_some());
    if WAS.swap(on.is_some(), Relaxed) != on.is_some() {
        tracing::info!(on = on.is_some(), ?kind, "native input: mouse steering");
    }
    on.is_some()
}

/// Whether a key that stands for `amount` of a push is down this frame: that share of the frames.
fn pulse(share: &mut f32, amount: f32) -> bool {
    if amount < 0.05 {
        *share = 0.0;
        return false;
    }
    *share += amount;
    if *share < 1.0 {
        return false;
    }
    *share -= 1.0;
    true
}

/// The mouse's share of the movement stick's left / right: what steers on the ground and the water.
pub fn car() -> f32 {
    f32::from_bits(PUSH[0].load(Relaxed))
}

/// The mouse's lean of a bike: + back.
pub fn lean() -> f32 {
    f32::from_bits(PUSH[4].load(Relaxed))
}

/// The mouse's value for an aircraft's roll or pitch axis, if it is one and the mouse steers.
pub fn axis(hash: u32) -> Option<f32> {
    static AXES: OnceLock<Vec<(u32, usize)>> = OnceLock::new();
    let axes = AXES.get_or_init(|| {
        let mut out = Vec::new();
        for set in ["FLY", "PLANE"] {
            for (n, names) in [(1, ["ROLL_LR", "ROLL_LEFT_ONLY", "ROLL_RIGHT_ONLY"]), (2, ["PITCH_UD", "PITCH_UP_ONLY", "PITCH_DOWN_ONLY"])] {
                out.extend(names.map(|name| (action_hash(&format!("INPUT_VEH_{set}_{name}")), n)));
            }
        }
        out
    });
    let n = axes.iter().find(|a| a.0 == hash)?.1;
    Some(f32::from_bits(PUSH[n].load(Relaxed))).filter(|v| *v != 0.0)
}

/// Whether the mouse presses the yaw `action` this frame.
pub fn yaws(action: u32) -> bool {
    static ACTIONS: OnceLock<[[u32; 2]; 2]> = OnceLock::new();
    let actions = ACTIONS.get_or_init(|| {
        [["INPUT_VEH_FLY_YAW_LEFT", "INPUT_VEH_PLANE_YAW_LEFT"], ["INPUT_VEH_FLY_YAW_RIGHT", "INPUT_VEH_PLANE_YAW_RIGHT"]].map(|side| side.map(action_hash))
    });
    action != 0 && actions.iter().zip(&YAW).any(|(side, down)| side.contains(&action) && down.load(Relaxed))
}

/// A race drone is flown: a helicopter to the vehicle's type, but with the look's left / right as its yaw.
static DRONE: AtomicBool = AtomicBool::new(false);

/// The drone's actions: an aircraft's roll, pitch and throttle and the look, without the yaw actions every other
/// aircraft has (live, issue #28: 21 actions on in a race, against some 250 in a helicopter).
pub fn drone_on(on: impl Fn(u32) -> bool) -> bool {
    static H: OnceLock<([u32; 4], [u32; 2])> = OnceLock::new();
    let (all, none) = H.get_or_init(|| {
        (
            ["INPUT_VEH_FLY_ROLL_LR", "INPUT_VEH_FLY_PITCH_UD", "INPUT_VEH_FLY_THROTTLE_UP", "INPUT_LOOK_LR"].map(action_hash),
            ["INPUT_VEH_FLY_YAW_LEFT", "INPUT_VEH_FLY_YAW_RIGHT"].map(action_hash),
        )
    });
    all.iter().all(|&h| on(h)) && !none.iter().any(|&h| on(h))
}

pub fn set_drone(on: bool) {
    if DRONE.swap(on, Relaxed) != on {
        tracing::info!(on, "native input: drone (the yaw keys are the look's left / right)");
    }
}

/// The yaw of the keys, or of the mouse with none held: + right.
fn yaw_of(left: bool, right: bool, mouse: f32) -> Option<f32> {
    let keys = f32::from(u8::from(right)) - f32::from(u8::from(left));
    Some(if left || right { keys } else { mouse }).filter(|_| left || right || mouse != 0.0)
}

/// The drone's yaw now, if a yaw key is held or the mouse yaws; `None` leaves the look as it is.
pub fn drone_yaw() -> Option<f32> {
    static H: OnceLock<[u32; 2]> = OnceLock::new();
    if !DRONE.load(Relaxed) {
        return None;
    }
    let [left, right] = H.get_or_init(|| ["INPUT_VEH_FLY_YAW_LEFT", "INPUT_VEH_FLY_YAW_RIGHT"].map(action_hash)).map(|h| {
        crate::native_live::read(|live| live.actions.get(&h).is_some_and(|a| a.keys.iter().any(|&vk| crate::native_input::vk_down(vk) && !masked(live, vk))))
    });
    yaw_of(left, right, f32::from_bits(PUSH[3].load(Relaxed)))
}

/// In an aircraft the steering key is not also what else is on it (the left mouse's fire).
pub fn masked(live: &Live, vk: u32) -> bool {
    KEY_TAKEN.load(Relaxed) && live.steer.contains(&vk)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drone_is_told_by_its_missing_yaw_actions() {
        let drone = ["INPUT_VEH_FLY_ROLL_LR", "INPUT_VEH_FLY_PITCH_UD", "INPUT_VEH_FLY_THROTTLE_UP", "INPUT_VEH_FLY_THROTTLE_DOWN", "INPUT_LOOK_LR", "INPUT_LOOK_UD"].map(action_hash);
        assert!(drone_on(|h| drone.contains(&h)));
        assert!(!drone_on(|h| drone.contains(&h) || h == action_hash("INPUT_VEH_FLY_YAW_LEFT")), "a helicopter");
        assert!(!drone_on(|h| h == action_hash("INPUT_LOOK_LR")), "on foot");
    }

    #[test]
    fn the_yaw_keys_go_before_the_mouse() {
        assert_eq!(yaw_of(true, false, 0.4), Some(-1.0));
        assert_eq!(yaw_of(false, true, 0.0), Some(1.0));
        assert_eq!(yaw_of(true, true, 0.4), Some(0.0));
        assert_eq!(yaw_of(false, false, 0.4), Some(0.4));
        assert_eq!(yaw_of(false, false, 0.0), None);
    }

    #[test]
    fn the_key_turns_the_setting_round() {
        assert!(steers(false, true) && steers(true, false));
        assert!(!steers(false, false) && !steers(true, true));
    }

    #[test]
    fn only_an_aircraft_takes_the_key() {
        assert!(takes_key(Some(Kind::Plane)) && takes_key(Some(Kind::Helicopter)));
        assert!(!takes_key(Some(Kind::Car)) && !takes_key(Some(Kind::Boat)) && !takes_key(Some(Kind::Bike)) && !takes_key(None));
    }

    #[test]
    fn the_aim_button_can_steer() {
        let held = |keys: &'static [u32]| move |vk: u32| keys.contains(&vk);
        assert!(is_aim_key(&[2], &[2], held(&[2])));
        assert!(!is_aim_key(&[1], &[2], held(&[1, 2])), "steering on the left mouse, aiming on the right");
        assert!(!is_aim_key(&[2], &[2, 5], held(&[2, 5])), "another aim key as well");
        assert!(!is_aim_key(&[1], &[2], held(&[1])));
    }

    #[test]
    fn each_kind_takes_its_own_axes() {
        let s = Settings::default();
        // Right, and pushed forward (up is below 0): right, and the nose down.
        let at = [0.5, -0.25];
        assert_eq!(push_of(Kind::Car, at, s), Push { car: 0.5, ..Push::default() });
        assert_eq!(push_of(Kind::Boat, at, s), Push { car: 0.5, ..Push::default() });
        let Push { car, lean, .. } = push_of(Kind::Bike, [0.5, -0.6], s);
        assert!(car == 0.5 && (lean + 0.5).abs() < 0.001, "forward: {lean}");
        assert_eq!(push_of(Kind::Bike, [0.5, 0.15], s), Push { car: 0.5, ..Push::default() }, "too little to lean");
        assert_eq!(push_of(Kind::Bike, [0.5, 1.0], s).lean, 1.0);
        assert_eq!(push_of(Kind::Bike, [0.5, 1.0], Settings { lean: false, ..s }), Push { car: 0.5, ..Push::default() });
        assert_eq!(push_of(Kind::Plane, at, s), Push { roll: 0.5, pitch: -0.25, ..Push::default() });
        let other = Settings { yaw: true, invert: true, ..s };
        assert_eq!(push_of(Kind::Helicopter, at, other), Push { yaw: 0.5, pitch: 0.25, ..Push::default() });
    }

    #[test]
    fn a_helicopter_and_a_bike_keep_their_lean() {
        let after = |kind, lean, up| {
            let (t, mut stick, mut now) = (tuning(kind, Settings { lean, ..Settings::default() }), Stick::new(), Instant::now());
            let mut frame = |counts| {
                now += Duration::from_millis(16);
                stick.mouse(counts, now, &t)
            };
            frame((0, 0));
            // Forward, then hard to the side, then five seconds of rest.
            frame((0, up));
            frame((400, 0));
            (0..300).map(|_| frame((0, 0))).last().unwrap()
        };
        let near = |[x, y]: [f32; 2], to: [f32; 2]| (x - to[0]).abs() < 0.01 && (y - to[1]).abs() < 0.01;
        assert!(near(after(Kind::Helicopter, true, -80), [0.0, -0.5]), "the roll springs back");
        assert!(near(after(Kind::Bike, true, -80), [0.0, -0.5]));
        // A little, by the way: gone.
        assert!(near(after(Kind::Bike, true, -24), [0.0, 0.0]));
        assert_eq!(after(Kind::Bike, false, -80), [0.0; 2]);
        assert_eq!(after(Kind::Plane, true, -80), [0.0; 2]);
    }

    #[test]
    fn a_part_of_the_yaw_is_that_part_of_the_frames() {
        let mut share = 0.0;
        assert_eq!((0..100).filter(|_| pulse(&mut share, 0.25)).count(), 25);
        assert!((0..10).all(|_| pulse(&mut share, 1.0)));
        assert!(!pulse(&mut share, 0.0) && share == 0.0);
    }
}
