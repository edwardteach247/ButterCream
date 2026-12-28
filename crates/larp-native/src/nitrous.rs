//! Nitrous on a key of its own (`Nitrous` in the bindings file).
//!
//! The game has no nitrous action: in a car that has nitrous, the horn (`INPUT_VEH_HORN`, a controller's left stick
//! click) fires it, and the horn key reaches it as the pretend pad's left stick click ([`crate::native_input`]). In such a
//! car, with a `Nitrous` key, both keys press that click: while only the nitrous key is held the horn is off, while only
//! the horn key is held the car's nitrous capacity is 0 (no nitrous, so the click only honks), given back once it is let
//! go. (The game's horn call, `_PLAY_VEHICLE_HORN_FOR_DURATION`, made no sound in a driven car; the horn's keyboard key
//! honks only briefly.) Anywhere else nothing changes: the horn key is the click, the nitrous key does nothing.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use crate::item_use::{Native, PLAYER_PED_ID, fits, native};
use crate::native_live::Live;

const VEHICLE_PED_IS_USING: Native = (0x4bf_5050, 0xe5d1_5782_9f6b_52fe);
const HAS_NITROUS: Native = (0x4a8_8170, 0xcac4_3a3d_f623_52dd);
/// Vehicle, on. The stick click is horn and nitrous at once in such a car: the horn is off while the nitrous key is held.
const SET_HORN_ENABLED: Native = (0x4bf_8ae0, 0xf7a6_b2f1_8929_7c3e);
/// Vehicle, capacity (a float): the car has nitrous while it is above 0.
const OVERRIDE_NITROUS_CAPACITY: Native = (0x4a8_c300, 0x2004_0cd6_e831_8d64);
/// `_HAS_NITROUS`'s work: the vehicle's entity from its handle, then its nitrous part, capacity at +0xa8.
const HAS_NITROUS_WORK: usize = 0x4aa_94d0;
const ENTITY_OF: usize = 0xd3_5050;
const NITROUS_PART: usize = 0x505_72a0;
/// Frames the capacity stays 0 after the horn key is let go, while the game sees the click go up.
const GIVE_BACK_AFTER: u32 = 3;

/// The game may see the stick click briefly after the horn key is let go: it is still the horn's.
const HORN_KEY_LINGERS_MS: u64 = 150;

/// The player's vehicle has nitrous and a `Nitrous` key is set: the split is on.
static SPLIT: AtomicBool = AtomicBool::new(false);
/// The vehicle whose horn is off, while the nitrous key is held.
static MUTED: Mutex<Option<[u64; 2]>> = Mutex::new(None);
/// The vehicle whose nitrous capacity is 0 while the horn key is held, its own capacity, frames since the key went up.
static EMPTIED: Mutex<Option<([u64; 2], f32, u32)>> = Mutex::new(None);
static CLICK: Click = Click::new();

/// Which key the pretend pad's left stick click stands for (`109-jf 3dc1924`).
/// Ready for the `larp-titledb` horn-handler callhook in Wave 8.13C (no raw RVAs in `larp-native`).
struct Click {
    nitrous: AtomicBool,
    /// The click is the horn key's until then (`u64::MAX` while it is held).
    horn_until: AtomicU64,
}

impl Click {
    const fn new() -> Self {
        Self { nitrous: AtomicBool::new(false), horn_until: AtomicU64::new(0) }
    }

    fn set(&self, horn_key: bool, nitrous_key: bool, now: u64) {
        let until = match (horn_key, nitrous_key) {
            (_, true) => 0,
            (true, false) => u64::MAX,
            (false, false) if self.horn_until.load(Relaxed) == u64::MAX => now + HORN_KEY_LINGERS_MS,
            (false, false) => self.horn_until.load(Relaxed),
        };
        self.horn_until.store(until, Relaxed);
        self.nitrous.store(nitrous_key, Relaxed);
    }

    /// `Some(true)`: horn key (honk only). `Some(false)`: nitrous key (boost). `None`: controller.
    fn horn_sounds(&self, now: u64) -> Option<bool> {
        if self.nitrous.load(Relaxed) {
            return Some(false);
        }
        (now < self.horn_until.load(Relaxed)).then_some(true)
    }
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Answer for a future `larp-titledb` + `callhook` horn-handler replacement:
/// `Some(true)` for horn key, `Some(false)` for nitrous key, `None` for controller.
pub fn horn_sounds_override() -> Option<bool> {
    CLICK.horn_sounds(now_ms())
}

/// A call to `target` at `at` (`e8` and its offset).
fn calls(base: usize, at: usize, target: usize) -> bool {
    crate::native_input::copy((base + at) as u64, 5)
        .is_some_and(|b| b[0] == 0xe8 && (at as i64 + 5 + i32::from_le_bytes([b[1], b[2], b[3], b[4]]) as i64) == target as i64)
}

/// The vehicle's nitrous capacity, read as `_HAS_NITROUS` does (no call reads it back).
fn capacity(base: usize, vehicle: [u64; 2]) -> Option<f32> {
    static FITS: OnceLock<bool> = OnceLock::new();
    let fits = *FITS.get_or_init(|| {
        let fits = calls(base, 0x4a8_819e, HAS_NITROUS_WORK)
            && calls(base, HAS_NITROUS_WORK + 0x1f, ENTITY_OF)
            && calls(base, HAS_NITROUS_WORK + 0x2f, NITROUS_PART);
        if !fits {
            tracing::warn!("native input: the title's nitrous reading is not the expected one; the horn key fires nitrous too there");
        }
        fits
    });
    if !fits {
        return None;
    }
    // SAFETY: the two calls `_HAS_NITROUS`'s work makes (checked above), with what it gives them: the handle's copy, and
    // the entity's +0x9c; the part is read only where it gives one.
    unsafe {
        let entity_of: extern "system" fn(*const [u64; 2]) -> *const u8 = std::mem::transmute(base + ENTITY_OF);
        let part_of: extern "system" fn(u32) -> *const u8 = std::mem::transmute(base + NITROUS_PART);
        let entity = entity_of(&vehicle);
        if entity.is_null() {
            return None;
        }
        let part = part_of(entity.add(0x9c).cast::<u32>().read_unaligned());
        if part.is_null() {
            return None;
        }
        Some(part.add(0xa8).cast::<f32>().read_unaligned())
    }
}

fn set_capacity(base: usize, vehicle: [u64; 2], capacity: f32) {
    native(base, OVERRIDE_NITROUS_CAPACITY, &mut [vehicle[0], vehicle[1], capacity.to_bits() as u64]);
}

fn ready(base: usize) -> bool {
    static READY: OnceLock<bool> = OnceLock::new();
    *READY.get_or_init(|| {
        let fits = fits(base, &[PLAYER_PED_ID, VEHICLE_PED_IS_USING, HAS_NITROUS, SET_HORN_ENABLED, OVERRIDE_NITROUS_CAPACITY]);
        if !fits {
            tracing::warn!("native input: the title's nitrous and horn calls are not the expected ones; nitrous stays on the horn key");
        }
        fits
    })
}

/// The pretend pad's left stick click: the horn key's, and in a car with nitrous the nitrous key's too.
pub fn stick_click(horn_key: bool, nitrous_key: bool) -> bool {
    let nitrous_key = nitrous_key && SPLIT.load(Relaxed);
    CLICK.set(horn_key, nitrous_key, now_ms());
    horn_key || nitrous_key
}

/// The nitrous key is pressed for nothing else in a car with nitrous: anything it also does on the keyboard there (its
/// `LS` line, a lean's axis) would make the game take the keyboard's horn, which only honks.
pub fn masked(live: &Live, vk: u32) -> bool {
    SPLIT.load(Relaxed) && live.nitrous.contains(&vk)
}

/// Each frame, on the input update: `horn_on` is whether the horn action is live (in a vehicle).
pub fn frame(base: usize, horn_on: bool, front: bool, horn_hash: u32) {
    let (has_key, horn_held, nitrous_held) = crate::native_live::read(|live: &Live| {
        let down = |keys: &[u32]| front && keys.iter().any(|&vk| crate::native_input::vk_down(vk));
        let horn_keys: &[u32] = live.actions.get(&horn_hash).map_or(&[], |a| &a.keys);
        // A key on both lines is the horn as on a controller: the game picks nitrous where there is some, no split.
        let shared = live.nitrous.iter().any(|vk| horn_keys.contains(vk));
        (!live.nitrous.is_empty() && !shared, down(horn_keys), down(&live.nitrous))
    });
    let vehicle = (horn_on && has_key && base != 0 && ready(base))
        .then(|| {
            let ped = native(base, PLAYER_PED_ID, &mut []);
            let vehicle = native(base, VEHICLE_PED_IS_USING, &mut [ped[0], ped[1], 0]);
            let has = native(base, HAS_NITROUS, &mut [vehicle[0], vehicle[1]])[0] & 0xff != 0;
            has.then_some([vehicle[0], vehicle[1]])
        })
        .flatten();
    if SPLIT.swap(vehicle.is_some(), Relaxed) != vehicle.is_some() {
        tracing::info!(on = vehicle.is_some(), "native input: nitrous on its own key (the horn key is the horn's keyboard key)");
    }
    // Still the player's car with nitrous, or the one just left (its capacity is given back at once).
    let mut emptied = EMPTIED.lock().unwrap_or_else(PoisonError::into_inner);
    let empty = vehicle.filter(|_| horn_held && !nitrous_held);
    match (*emptied, empty) {
        (Some((v, _, _)), Some(now)) if v == now => emptied.as_mut().unwrap().2 = 0,
        (Some((v, cap, after)), _) if empty.is_none() && Some(v) == vehicle && after + 1 < GIVE_BACK_AFTER => {
            *emptied = Some((v, cap, after + 1));
        }
        (Some((v, cap, _)), _) => {
            set_capacity(base, v, cap);
            *emptied = None;
            tracing::info!(capacity = cap, "native input: nitrous given back after the horn key");
        }
        (None, _) => {}
    }
    if emptied.is_none()
        && let Some(v) = empty
        && let Some(cap) = capacity(base, v).filter(|&cap| cap > 0.0)
    {
        set_capacity(base, v, 0.0);
        *emptied = Some((v, cap, 0));
        tracing::info!(capacity = cap, "native input: nitrous off while the horn key is held");
    }
    drop(emptied);
    let mut muted = MUTED.lock().unwrap_or_else(PoisonError::into_inner);
    let mute = vehicle.filter(|_| nitrous_held && !horn_held);
    if *muted != mute {
        if let Some(old) = muted.take() {
            native(base, SET_HORN_ENABLED, &mut [old[0], old[1], 1]);
        }
        if let Some(v) = mute {
            native(base, SET_HORN_ENABLED, &mut [v[0], v[1], 0]);
            *muted = Some(v);
        }
        tracing::info!(off = muted.is_some(), "native input: horn off while the nitrous key is held");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_horn_key_only_honks_and_the_nitrous_key_boosts() {
        let click = Click::new();
        assert_eq!(click.horn_sounds(0), None, "a controller's click: the game's own answer");
        click.set(true, false, 10);
        assert_eq!(click.horn_sounds(99_999), Some(true), "the horn key, however long it is held");
        click.set(false, false, 1000);
        click.set(false, false, 1100);
        assert_eq!(click.horn_sounds(1149), Some(true), "just let go");
        assert_eq!(click.horn_sounds(1150), None, "a controller again");
        click.set(false, true, 2000);
        assert_eq!(click.horn_sounds(2000), Some(false), "the nitrous key");
        click.set(true, true, 2010);
        assert_eq!(click.horn_sounds(2010), Some(false), "both keys");
        click.set(true, false, 2020);
        assert_eq!(click.horn_sounds(2020), Some(true), "the nitrous key let go, the horn key still held");
        click.set(false, true, 2030);
        click.set(false, false, 2040);
        assert_eq!(click.horn_sounds(2040), None, "no horn key since");
    }
}
