//! Nitrous and KERS on a key of their own (`Nitrous` in the bindings file).
//!
//! Ported from `jfmmm/jf-pc-native-controls` `3dc1924` (GPL-3.0-or-later); retail `1.0.2.1`
//! call-site RVAs live in `larp_titledb::rvadb::w24::nitrous_horn`.
//!
//! The game has no action for them: the horn's (`INPUT_VEH_HORN`, a controller's left stick click)
//! does both. The horn key reaches it as the pretend pad's left stick click ([`crate::native_input`]).
//! In a car with a boost, on the gas, the game's handler of that click asks whether the horn is
//! sounding already (`HORN_HANDLER_ASKS_RVA` -> `ENTITY_FLAG_RVA`, flag `0x12`): if so it goes on
//! with the horn, otherwise it boosts. That single call is redirected through [`horn_sounds`]:
//! `true` for the horn key (honk only), `false` for the nitrous key (boost, with horn muted), and
//! the title's own answer for a controller. In a car with no boost nothing changes.

use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use larp_titledb::rvadb::{resolve_rva, w24::nitrous_horn as rva};

use crate::item_use::{Native, PLAYER_PED_ID, fits, native};
use crate::native_live::Live;

const VEHICLE_PED_IS_USING: Native = (0x4bf_5050, 0xe5d1_5782_9f6b_52fe);
/// Vehicle, on.
const SET_HORN_ENABLED: Native = (0x4bf_8ae0, 0xf7a6_b2f1_8929_7c3e);

/// The game may see the stick click briefly after the horn key is let go: it is still the horn's.
const HORN_KEY_LINGERS_MS: u64 = 150;

/// The player's vehicle has nitrous or KERS and a `Nitrous` key is set: the split is on.
static SPLIT: AtomicBool = AtomicBool::new(false);
/// The vehicle whose horn is off, while the nitrous key is held.
static MUTED: Mutex<Option<[u64; 2]>> = Mutex::new(None);
static CLICK: Click = Click::new();
/// Resolved `ENTITY_FLAG_RVA`, stored with `Release` before the call site is patched.
static ASKED: AtomicUsize = AtomicUsize::new(0);
/// `true` once `HORN_HANDLER_ASKS_RVA` passed byte verification and was redirected to [`horn_sounds`].
static HORN_HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);

type EntityFlag = unsafe extern "win64" fn(*const u8, u32) -> u32;

/// Which key the pretend pad's left stick click stands for (`109-jf 3dc1924`).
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

/// Answer for the `larp-titledb`-registered horn-handler callhook:
/// `Some(true)` for horn key, `Some(false)` for nitrous key, `None` for controller.
pub fn horn_sounds_override() -> Option<bool> {
    CLICK.horn_sounds(now_ms())
}

fn image_size(base: usize) -> usize {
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

fn place_abs_jump_thunk(near_to: usize, target: usize) -> Option<usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const PAGE: usize = 0x1000;
    let page = larp_loader::near_data(near_to, PAGE).ok()?;
    if i32::try_from(page as i64 - (near_to as i64 + 5)).is_err() {
        return None;
    }
    let mut jump = [0u8; 14];
    jump[..6].copy_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    jump[6..14].copy_from_slice(&(target as u64).to_le_bytes());
    // SAFETY: `page` is our exclusively allocated 4 KiB slab, written RW then sealed RX.
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return None;
        }
        std::ptr::copy_nonoverlapping(jump.as_ptr(), page as *mut u8, jump.len());
        if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut old) == 0 {
            return None;
        }
        FlushInstructionCache(GetCurrentProcess(), page as *const _, jump.len());
    }
    Some(page)
}

/// Before the title runs: redirect the horn handler's `ENTITY_FLAG` query through [`horn_sounds`]
/// so the horn key only honks and the nitrous key boosts (both nitrous and KERS, `109-jf 3dc1924`).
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
    let site = resolve_rva(base, rva::HORN_HANDLER_ASKS_RVA);
    let target = resolve_rva(base, rva::ENTITY_FLAG_RVA);
    if rva::HORN_HANDLER_ASKS_RVA.saturating_add(rva::HORN_HANDLER_ASKS_ORIG.len()) > size
        || rva::ENTITY_FLAG_RVA.saturating_add(rva::ENTITY_FLAG_ENTRY.len()) > size
        || crate::native_input::copy(site as u64, rva::HORN_HANDLER_ASKS_ORIG.len()).as_deref()
            != Some(&rva::HORN_HANDLER_ASKS_ORIG[..])
        || crate::native_input::copy(target as u64, rva::ENTITY_FLAG_ENTRY.len()).as_deref()
            != Some(&rva::ENTITY_FLAG_ENTRY[..])
    {
        tracing::warn!("native input: the title's horn handler is not the expected one; nitrous/KERS split disabled");
        return;
    }
    let Some(thunk) = place_abs_jump_thunk(site, horn_sounds as *const () as usize) else {
        tracing::warn!("native input: could not allocate near thunk for horn handler; nitrous/KERS split disabled");
        return;
    };
    ASKED.store(target, Release);
    // SAFETY: retail bytes verified above before title threads start; `thunk` tail-jumps
    // to `horn_sounds`, which matches `ENTITY_FLAG`'s Win64 ABI verbatim.
    match unsafe { larp_loader::call_site(site, &rva::HORN_HANDLER_ASKS_ORIG, thunk) } {
        Ok(()) => {
            HORN_HOOK_INSTALLED.store(true, Release);
            tracing::info!("native input: the horn key only honks in a car with nitrous or KERS");
        }
        Err(e) => {
            ASKED.store(0, Release);
            tracing::warn!(error = %e, "native input: the title's horn handler call hook failed; nitrous/KERS split disabled");
        }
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

/// The pretend pad's left stick click: the horn key's, and in a car with nitrous or KERS the nitrous key's too.
pub fn stick_click(horn_key: bool, nitrous_key: bool) -> bool {
    let nitrous_key = nitrous_key && SPLIT.load(Relaxed);
    CLICK.set(horn_key, nitrous_key, now_ms());
    horn_key || nitrous_key
}

/// The nitrous key is pressed for nothing else in a car with a boost: anything it also does on the keyboard there (its
/// `LS` line, a lean's axis) would make the game take the keyboard's horn, which only honks.
pub fn masked(live: &Live, vk: u32) -> bool {
    SPLIT.load(Relaxed) && live.nitrous.contains(&vk)
}

/// Each frame, on the input update: `horn_on` is whether the horn action is live (in a vehicle).
pub fn frame(base: usize, horn_on: bool, front: bool, horn_hash: u32) {
    let (has_key, horn_held, nitrous_held) = crate::native_live::read(|live: &Live| {
        let down = |keys: &[u32]| front && keys.iter().any(|&vk| crate::native_input::vk_down(vk));
        let horn_keys: &[u32] = live.actions.get(&horn_hash).map_or(&[], |a| &a.keys);
        // A key on both lines is the horn as on a controller: the game picks the boost where there is one, no split.
        let shared = live.nitrous.iter().any(|vk| horn_keys.contains(vk));
        (!live.nitrous.is_empty() && !shared, down(horn_keys), down(&live.nitrous))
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

    #[test]
    fn install_fails_closed_on_null_base() {
        install(0);
        assert!(!HORN_HOOK_INSTALLED.load(Acquire));
        assert_eq!(horn_sounds_override(), None);
    }
}
