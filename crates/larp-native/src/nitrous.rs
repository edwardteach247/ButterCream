//! Nitrous and KERS on a key of their own (`Nitrous` in the bindings file).
//!
//! Ported from `jfmmm/jf-pc-native-controls` `3dc1924` + `fe9de29` + `d295364` (`GPL-3.0-or-later`);
//! retail `1.0.2.1` call-site RVAs live in `larp_titledb::rvadb::w24::nitrous_horn` and
//! `larp_titledb::rvadb::native_sync::nitrous_siren`.
//!
//! The game has no action for them: the horn's (`INPUT_VEH_HORN`, a controller's left stick click)
//! does both. The horn key reaches it as the pretend pad's left stick click ([`crate::native_input`]).
//! In a car with a boost, on the gas, the game's handler of that click asks whether the horn is
//! sounding already (`HORN_HANDLER_ASKS_RVA` -> `ENTITY_FLAG_RVA`, flag `0x12`): if so it goes on
//! with the horn, otherwise it boosts. That single 5-byte call is replaced through [`horn_sounds`]:
//! `true` for the horn key (honk only), `false` for the nitrous key (boost, with horn muted
//! immediately before the click is sent), and the title's own answer for a controller.
//! A police siren listens to the same click independently (tap to toggle, hold to wail); two
//! additional `.pdata`-safe 5-byte call-site replacements ([`siren_press`], [`siren_held`]) keep
//! the nitrous key from sounding the siren. In a car with no boost nothing changes.

use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use larp_titledb::rvadb::{
    native_sync::nitrous_siren as siren_rva, resolve_rva, w24::nitrous_horn as rva,
};

use crate::item_use::{Native, PLAYER_PED_ID, fits, native};
use crate::native_live::Live;

const VEHICLE_PED_IS_USING: Native = (0x4bf_5050, 0xe5d1_5782_9f6b_52fe);
/// Vehicle, on.
const SET_HORN_ENABLED: Native = (0x4bf_8ae0, 0xf7a6_b2f1_8929_7c3e);

/// The game may see the stick click briefly after its key is let go: it is still that key's.
const KEY_LINGERS_MS: u64 = 150;

/// The player's vehicle has nitrous or KERS and a `Nitrous` key is set: the split is on.
static SPLIT: AtomicBool = AtomicBool::new(false);
/// The player's vehicle while the split is on, for [`mute`].
static CAR: Mutex<Option<[u64; 2]>> = Mutex::new(None);
/// The vehicle whose horn is off, while the nitrous key is held (or lingering).
static MUTED: Mutex<Option<[u64; 2]>> = Mutex::new(None);
static CLICK: Click = Click::new();
/// Resolved `ENTITY_FLAG_RVA`, stored with `Release` before the call site is patched.
static ASKED: AtomicUsize = AtomicUsize::new(0);
/// Resolved `TRACK_PRESS_RVA` and `ACTION_HELD_RVA`, stored with `Release` before patching.
static TRACKED: AtomicUsize = AtomicUsize::new(0);
static HELD: AtomicUsize = AtomicUsize::new(0);
/// `true` once `HORN_HANDLER_ASKS_RVA` passed byte verification and was redirected to [`horn_sounds`].
static HORN_HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);

type EntityFlag = unsafe extern "win64" fn(*const u8, u32) -> u32;
type TrackPress = unsafe extern "win64" fn(*mut u8, u32, f32);
type ActionHeld = unsafe extern "win64" fn(*const u8, u32, f32, u32) -> u32;

/// Which key the pretend pad's left stick click stands for (`109-jf 3dc1924` + `fe9de29`).
struct Click {
    nitrous: AtomicBool,
    /// The click is the horn key's until then (`u64::MAX` while it is held).
    horn_until: AtomicU64,
    /// The horn & police siren are suppressed until then: nitrous key held, or just let go.
    quiet_until: AtomicU64,
}

impl Click {
    const fn new() -> Self {
        Self {
            nitrous: AtomicBool::new(false),
            horn_until: AtomicU64::new(0),
            quiet_until: AtomicU64::new(0),
        }
    }

    fn set(&self, horn_key: bool, nitrous_key: bool, now: u64) {
        let until = match (horn_key, nitrous_key) {
            (_, true) => 0,
            (true, false) => u64::MAX,
            (false, false) if self.horn_until.load(Relaxed) == u64::MAX => {
                now.saturating_add(KEY_LINGERS_MS)
            }
            (false, false) => self.horn_until.load(Relaxed),
        };
        self.horn_until.store(until, Relaxed);
        self.nitrous.store(nitrous_key, Relaxed);
        // The horn key wants its honk at once, even while the nitrous key is held.
        if horn_key {
            self.quiet_until.store(0, Relaxed);
        } else if nitrous_key {
            self.quiet_until
                .store(now.saturating_add(KEY_LINGERS_MS), Relaxed);
        }
    }

    /// Whether the horn and police siren are suppressed now (`fe9de29` + `d295364`).
    fn quiet(&self, now: u64) -> bool {
        now < self.quiet_until.load(Relaxed)
    }

    /// `Some(true)`: horn key (honk only). `Some(false)`: nitrous key (boost). `None`: controller.
    fn horn_sounds(&self, now: u64) -> Option<bool> {
        if self.nitrous.load(Relaxed) {
            return Some(false);
        }
        (now < self.horn_until.load(Relaxed)).then_some(true)
    }
}

pub(crate) fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Answer for the `larp-titledb`-registered horn-handler callhook:
/// `Some(true)` for horn key, `Some(false)` for nitrous key, `None` for controller.
pub fn horn_sounds_override() -> Option<bool> {
    CLICK.horn_sounds(now_ms())
}

pub(crate) fn image_size(base: usize) -> usize {
    if base < 0x1_0000 {
        return 0;
    }
    let Some(pe_off) = base.checked_add(0x3c) else {
        return 0;
    };
    let Some(dos) = crate::native_input::copy(pe_off as u64, 4) else {
        return 0;
    };
    let pe = u32::from_le_bytes(dos[..4].try_into().unwrap()) as usize;
    let Some(sz_off) = base.checked_add(pe).and_then(|p| p.checked_add(0x50)) else {
        return 0;
    };
    let Some(sz) = crate::native_input::copy(sz_off as u64, 4) else {
        return 0;
    };
    u32::from_le_bytes(sz[..4].try_into().unwrap()) as usize
}

fn verify_call_and_target(
    base: usize,
    size: usize,
    site_rva: usize,
    site_orig: &[u8; 5],
    target_rva: usize,
    target_entry: &[u8],
) -> Option<(usize, usize)> {
    let site = resolve_rva(base, site_rva);
    let target = resolve_rva(base, target_rva);
    if site_rva.saturating_add(site_orig.len()) > size
        || target_rva.saturating_add(target_entry.len()) > size
        || crate::native_input::copy(site as u64, site_orig.len()).as_deref()
            != Some(&site_orig[..])
        || crate::native_input::copy(target as u64, target_entry.len()).as_deref()
            != Some(target_entry)
    {
        return None;
    }
    Some((site, target))
}

/// Before the title runs: redirect the horn handler's `ENTITY_FLAG` query through [`horn_sounds`]
/// and its siren press/held calls through [`siren_press`] / [`siren_held`] using `.pdata`-safe
/// 5-byte `larp_loader::call_site` replacements (`109-jf 3dc1924` + `d295364`).
/// Fails closed if any retail byte or image-bounds check does not match.
pub fn install(base: usize) {
    if base == 0 {
        tracing::warn!("native input: null image base; nitrous/KERS split disabled");
        return;
    }
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if !crate::claim_install_once(&INSTALLED) {
        return;
    }
    let size = image_size(base);
    let Some((site, target)) = verify_call_and_target(
        base,
        size,
        rva::HORN_HANDLER_ASKS_RVA,
        &rva::HORN_HANDLER_ASKS_ORIG,
        rva::ENTITY_FLAG_RVA,
        &rva::ENTITY_FLAG_ENTRY,
    ) else {
        tracing::warn!("native input: the title's horn handler is not the expected one; nitrous/KERS split disabled");
        return;
    };
    ASKED.store(target, Release);
    // SAFETY: retail bytes verified above before title threads start; `larp_loader::call_site`
    // rewrites only the 5-byte `E8 rel32` call instruction via a `.pdata`-safe near relay,
    // and `horn_sounds` matches `ENTITY_FLAG`'s Win64 ABI verbatim.
    match unsafe {
        larp_loader::call_site(
            site,
            &rva::HORN_HANDLER_ASKS_ORIG,
            horn_sounds as *const () as usize,
        )
    } {
        Ok(()) => {
            HORN_HOOK_INSTALLED.store(true, Release);
            tracing::info!("native input: the horn key only honks in a car with nitrous or KERS");
        }
        Err(e) => {
            ASKED.store(0, Release);
            tracing::warn!(error = %e, "native input: the title's horn handler call hook failed; nitrous/KERS split disabled");
            return;
        }
    }

    let Some((press_site, press_target)) = verify_call_and_target(
        base,
        size,
        siren_rva::HANDLER_TRACKS_PRESS_RVA,
        &siren_rva::HANDLER_TRACKS_PRESS_ORIG,
        siren_rva::TRACK_PRESS_RVA,
        &siren_rva::TRACK_PRESS_ENTRY,
    ) else {
        tracing::warn!("native input: the title's siren press site is not the expected one; the nitrous key sounds it");
        return;
    };
    let Some((held_site, held_target)) = verify_call_and_target(
        base,
        size,
        siren_rva::HANDLER_ASKS_HELD_RVA,
        &siren_rva::HANDLER_ASKS_HELD_ORIG,
        siren_rva::ACTION_HELD_RVA,
        &siren_rva::ACTION_HELD_ENTRY,
    ) else {
        tracing::warn!("native input: the title's siren held site is not the expected one; the nitrous key sounds it");
        return;
    };
    TRACKED.store(press_target, Release);
    HELD.store(held_target, Release);
    // SAFETY: both retail 5-byte call sites and target prologues verified above before title
    // threads start; `siren_press` and `siren_held` match the callees' Win64 ABIs verbatim.
    let siren = unsafe {
        larp_loader::call_site(
            press_site,
            &siren_rva::HANDLER_TRACKS_PRESS_ORIG,
            siren_press as *const () as usize,
        )
        .and_then(|()| {
            larp_loader::call_site(
                held_site,
                &siren_rva::HANDLER_ASKS_HELD_ORIG,
                siren_held as *const () as usize,
            )
        })
    };
    match siren {
        Ok(()) => tracing::info!("native input: the nitrous key does not sound a siren"),
        Err(e) => tracing::warn!(
            error = %e,
            "native input: the title's siren call hook failed; the nitrous key sounds it"
        ),
    }
}

/// Clears the siren's tap/hold bits when `quiet` is true (`d295364`).
#[inline(always)]
fn suppress_siren_press_bits(bits: u8, quiet: bool) -> u8 {
    if quiet {
        bits & !siren_rva::TAPPED_OR_HELD_MASK
    } else {
        bits
    }
}

/// In `ENTITY_FLAG`'s place at `HORN_HANDLER_ASKS_RVA`, queried on the gas in a car with a running engine.
unsafe extern "win64" fn horn_sounds(entity: *const u8, flag: u32) -> u32 {
    let orig_addr = ASKED.load(Acquire);
    // SAFETY: `ASKED` stores verified retail `ENTITY_FLAG_RVA` before the call site is patched.
    let own = unsafe { std::mem::transmute::<usize, EntityFlag>(orig_addr)(entity, flag) };
    if flag == rva::HORN_SOUNDS_FLAG && SPLIT.load(Relaxed) {
        horn_sounds_override().map_or(own, u32::from)
    } else {
        own
    }
}

/// In `TRACK_PRESS_RVA`'s place at `HANDLER_TRACKS_PRESS_RVA`: the nitrous key neither taps nor
/// holds the police siren (`109-jf d295364`).
unsafe extern "win64" fn siren_press(state: *mut u8, down: u32, frame: f32) {
    let orig_addr = TRACKED.load(Acquire);
    // SAFETY: `TRACKED` stores verified retail `TRACK_PRESS_RVA` before the call site is patched;
    // the callee just updated `state + PRESS_BITS_OFF`.
    unsafe {
        std::mem::transmute::<usize, TrackPress>(orig_addr)(state, down, frame);
        if !state.is_null() {
            let slot = state.add(siren_rva::PRESS_BITS_OFF);
            *slot = suppress_siren_press_bits(*slot, CLICK.quiet(now_ms()));
        }
    }
}

/// In `ACTION_HELD_RVA`'s place at `HANDLER_ASKS_HELD_RVA` (`109-jf d295364`).
unsafe extern "win64" fn siren_held(action: *const u8, zero: u32, past: f32, flags: u32) -> u32 {
    if CLICK.quiet(now_ms()) {
        return 0;
    }
    let orig_addr = HELD.load(Acquire);
    // SAFETY: `HELD` stores verified retail `ACTION_HELD_RVA` before the call site is patched.
    unsafe { std::mem::transmute::<usize, ActionHeld>(orig_addr)(action, zero, past, flags) }
}

/// Matches the 5-byte `call rel32` instruction at RVA `at`.
fn calls(base: usize, at: usize, expected: &[u8; 5]) -> bool {
    crate::native_input::copy(resolve_rva(base, at) as u64, 5).as_deref() == Some(&expected[..])
}

/// Whether the vehicle has nitrous (`+0xa8`) or KERS (`+0xb4`), as the title checks before a boost.
fn boosts(base: usize, vehicle: [u64; 2]) -> bool {
    static FITS: OnceLock<bool> = OnceLock::new();
    let fits = *FITS.get_or_init(|| {
        let fits = calls(base, rva::HAS_NITROUS_CALL_RVA, &rva::HAS_NITROUS_CALL_ORIG)
            && calls(base, rva::HAS_NITROUS_ENTITY_CALL_RVA, &rva::HAS_NITROUS_ENTITY_CALL_ORIG)
            && calls(base, rva::HAS_NITROUS_PART_CALL_RVA, &rva::HAS_NITROUS_PART_CALL_ORIG);
        if !fits {
            tracing::warn!("native input: the title's nitrous reading is not the expected one; nitrous and KERS stay on the horn key");
        }
        fits
    });
    if !fits {
        return false;
    }
    // SAFETY: the two calls `_HAS_NITROUS`'s work makes (byte-verified above), with its own
    // arguments (handle copy and entity+0x9c); the tanks part pointer is null-checked before reading.
    unsafe {
        let entity_of: extern "win64" fn(*const [u64; 2]) -> *const u8 =
            std::mem::transmute(resolve_rva(base, rva::ENTITY_OF_RVA));
        let part_of: extern "win64" fn(u32) -> *const u8 =
            std::mem::transmute(resolve_rva(base, rva::TANKS_PART_RVA));
        let entity = entity_of(&vehicle);
        if entity.is_null() {
            return false;
        }
        let part = part_of(entity.add(0x9c).cast::<u32>().read_unaligned());
        if part.is_null() {
            return false;
        }
        rva::TANK_CAPACITY_OFFSETS
            .iter()
            .any(|&at| part.add(at).cast::<f32>().read_unaligned() > 0.0)
    }
}

fn ready(base: usize) -> bool {
    static READY: OnceLock<bool> = OnceLock::new();
    *READY.get_or_init(|| {
        let fits = fits(base, &[PLAYER_PED_ID, VEHICLE_PED_IS_USING, SET_HORN_ENABLED]);
        if !fits {
            tracing::warn!("native input: the title's vehicle and horn calls are not the expected ones; nitrous and KERS stay on the horn key");
        }
        fits
    })
}

/// The pretend pad's left stick click: the horn key's, and in a car with nitrous or KERS the
/// nitrous key's too. Every input update, BEFORE the game gets the click: the horn is turned off
/// right away so it never honks ahead of the boost (`109-jf fe9de29`).
pub fn stick_click(base: usize, horn_key: bool, nitrous_key: bool) -> bool {
    let nitrous_key = nitrous_key && SPLIT.load(Relaxed);
    CLICK.set(horn_key, nitrous_key, now_ms());
    if base != 0 {
        mute(base);
    }
    horn_key || nitrous_key
}

/// Turns the vehicle's horn off or back on when suppression state changes (`109-jf fe9de29`).
fn mute(base: usize) {
    let car = *CAR.lock().unwrap_or_else(PoisonError::into_inner);
    let mute = car.filter(|_| CLICK.quiet(now_ms()));
    let mut muted = MUTED.lock().unwrap_or_else(PoisonError::into_inner);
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

/// The nitrous key is pressed for nothing else in a car with a boost: anything it also does on the keyboard there (its
/// `LS` line, a lean's axis) would make the game take the keyboard's horn, which only honks.
pub fn masked(live: &Live, vk: u32) -> bool {
    SPLIT.load(Relaxed) && live.nitrous.contains(&vk)
}

/// Every tenth input update: whether the vehicle has a boost of its own to split off.
/// `horn_on` is whether the horn action is live (in a vehicle).
pub fn frame(base: usize, horn_on: bool, horn_hash: u32) {
    let has_key = crate::native_live::read(|live: &Live| {
        let horn_keys: &[u32] = live.actions.get(&horn_hash).map_or(&[], |a| &a.keys);
        // A key on both lines is the horn as on a controller: the game picks the boost where there is one, no split.
        let shared = live.nitrous.iter().any(|vk| horn_keys.contains(vk));
        !live.nitrous.is_empty() && !shared
    });
    let vehicle = (horn_on && has_key && base != 0 && HORN_HOOK_INSTALLED.load(Acquire) && ready(base))
        .then(|| {
            let ped = native(base, PLAYER_PED_ID, &mut []);
            let vehicle = native(base, VEHICLE_PED_IS_USING, &mut [ped[0], ped[1], 0]);
            let vehicle = [vehicle[0], vehicle[1]];
            boosts(base, vehicle).then_some(vehicle)
        })
        .flatten();
    if SPLIT.swap(vehicle.is_some(), Relaxed) != vehicle.is_some() {
        tracing::info!(on = vehicle.is_some(), "native input: nitrous / KERS on its own key, the horn key only honks");
    }
    *CAR.lock().unwrap_or_else(PoisonError::into_inner) = vehicle;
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
        assert_eq!(click.horn_sounds(2000), Some(false), "the nitrous key boosts");
        click.set(true, true, 2010);
        assert_eq!(click.horn_sounds(2010), Some(false), "both keys");
        click.set(true, false, 2020);
        assert_eq!(click.horn_sounds(2020), Some(true), "the nitrous key let go, the horn key still held");
        click.set(false, true, 2030);
        click.set(false, false, 2040);
        assert_eq!(click.horn_sounds(2040), None, "no horn key since");
    }

    #[test]
    fn the_horn_is_off_from_the_nitrous_press_to_just_after_its_release() {
        let click = Click::new();
        assert!(!click.quiet(0));
        click.set(false, true, 1000);
        assert!(click.quiet(1000), "in the same update as the press");
        click.set(false, true, 5000);
        assert!(click.quiet(5000), "however long it is held");
        click.set(false, false, 5010);
        assert!(click.quiet(5149), "the game may still see the click");
        assert!(!click.quiet(5150));
        click.set(false, true, 6000);
        click.set(true, true, 6010);
        assert!(!click.quiet(6010), "the horn key honks with the nitrous key held");
        click.set(false, true, 6020);
        click.set(false, false, 6030);
        click.set(true, false, 6040);
        assert!(!click.quiet(6040), "and right after it");
    }

    #[test]
    fn siren_press_suppression_clears_only_tap_and_hold_bits() {
        assert_eq!(suppress_siren_press_bits(0b1111_1111, true), 0b1111_1100);
        assert_eq!(suppress_siren_press_bits(0b0000_0111, true), 0b0000_0100);
        assert_eq!(suppress_siren_press_bits(0b0000_0111, false), 0b0000_0111);
    }

    #[test]
    fn install_fails_closed_on_null_base() {
        install(0);
        assert!(!HORN_HOOK_INSTALLED.load(Acquire));
        assert_eq!(horn_sounds_override(), None);
    }
}
