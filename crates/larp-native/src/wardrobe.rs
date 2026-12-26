//! The wheel's clothes on keys of their own (`ItemMask`, `ItemArmor`, `ItemGlasses`, `ItemHat`, `ItemHelmet`,
//! `ItemHeadphones` in the bindings file): on when it is off, off when it is worn.
//!
//! The same steps as the title's script takes for its wheel, recorded while it was used: a copy of what
//! the player wears with the piece put in (what it cannot be worn with goes out) or taken out, laid over
//! the character's stored look, loaded, put on, and kept as the character's outfit. The two steps that
//! take time are told to the script by calls of its own, so there the title's functions behind the
//! natives are called, with functions of ours to say they are done.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use crate::item_use::{Native, PLAYER_PED_ID, fits, native, script_guid};
use crate::native_input::{BASE, copy, rd_u32, rd_u64};
use crate::wheel_keys::{player, records};

const REQUEST_COLLECTION: Native = (0x3e8_f4a0, 0xf3c8_7e2f_9f2f_f6b1);
const RELEASE_COLLECTION: Native = (0x3e8_ee50, 0x8d7f_c247_5110_7432);
const COPY_BASE: Native = (0x3e8_36b0, 0x0190_5ce1_0f8f_2159);
const COPY_ALL: Native = (0x3e8_3710, 0xb50c_7619_ae6b_8700);
const INSERT: Native = (0x3e8_2810, 0x7022_29c7_0178_11f7);
const REMOVE: Native = (0x3e8_f0b0, 0x0154_5934_1c6a_1f83);
/// Named as if it dressed the player: it takes what does not go with a piece out of the collection.
const SETTLE: Native = (0x3e8_4630, 0x445e_49c5_5e96_bd9e);
const STORED_LOOK: Native = (0x3e8_5a00, 0x0e21_c276_1d0f_b0eb);
const KEEP: Native = (0x3e8_3650, 0xfe3b_247c_095d_e5e5);
const WEARS: Native = (0x3e8_bf70, 0xb954_8c32_bd16_dc09);
const EQUIP: Native = (0x3e8_9dc0, 0x7ad8_9f2f_8cbc_ee1d);
const ARMOR_STATS: Native = (0x4bd_2670, 0x7513_6daa_2702_537e);
const LAST_VEHICLE: Native = (0x450_1530, 0xf4f4_e615_d069_188d);
const VEHICLE_NOTE: Native = (0x3cd_a430, 0x889d_0264_bb24_9d8d);
const REMOVE_TAGGED: Native = (0x3e8_f170, 0xe046_a2b2_52af_148f);
const RADIO_STATION: Native = (0x4bf_40d0, 0x3834_62bd_52ad_0e50);
const AUDIO_FLAG: Native = (0x4bf_8680, 0x0b98_0f3a_6c92_2340);
const OWN_RADIO: Native = (0x4bf_74b0, 0x9204_cfc4_e4c4_bc4b);

/// Lays collections over each other into one and loads it: to put on, and to take off.
const FILL_ON: usize = 0x27a_4e60;
const FILL_OFF: usize = 0x277_3c10;
/// Puts a loaded collection on a ped.
const WEAR: usize = 0x277_82f0;
const ENTRIES: [(usize, [u8; 12]); 3] = [
    (FILL_ON, [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53]),
    (FILL_OFF, [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53]),
    (WEAR, [0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x80, 0, 0]),
];

/// `ci_category_wardrobe_mask`, `_armor_torso`, `_eyewear`, `_hat`: `+0xc` of an item's definition.
const MASK: u32 = 0x04d4_c7f4;
const ARMOR: u32 = 0x1d2c_5001;
const GLASSES: u32 = 0x3d13_303b;
const HAT: u32 = 0x851e_bbd3;
const HEADPHONES: u32 = 0x84c9_a47f;
/// Not a category: the helmet is no item of the player's, it comes with the bike.
const HELMET: u32 = 1;
/// The helmet the wheel offers (32-bit item hash, not an image VA), unless the vehicle has a note of another one.
const BIKE_HELMET: u32 = 0x14cfc80d;
const HELMET_NOTE: u32 = 0x0d0e_13aa;
/// What the script takes out together with a helmet.
const WITH_HELMET: u32 = 0x2558_4db6;
/// The headphones' place when they are worn.
const ON_EARS: u32 = 0xc2bb_4afa;
/// `ci_tag_clothing_weapon_wheel`. Not on all the wheel offers (no armor has it), so only a preference.
const ON_WHEEL: u32 = 0xfaaf_7f0b;
/// `base`, the only look of a piece the wheel uses, and `default`, the armor's place when it is worn.
const LOOK: u32 = 0x44e2_1c90;
const DEFAULT_PLACE: u32 = 0xe4df_46d5;
/// The character's stored look, and the outfit kept for it.
const STORED: u32 = 0x3db5_f65a;
const KEPT: u32 = 0x9d26_590d;
const NONE: u32 = 0xffff;

/// The character whose inventory this is, and the place of their wardrobe in it (`+0x40` of the item two
/// above each piece): both characters' clothes are in the table at once.
fn character(inventory: u32) -> Option<(u32, u32)> {
    match inventory {
        0xc000_0002 => Some((0xd058_819f, 0xdea7_1bfa)),
        0xc000_0003 => Some((0x072b_3ff4, 0xd07c_7f8d)),
        _ => None,
    }
}

/// Is the item in the wardrobe at `place`?
fn in_wardrobe(record: &[u8], place: u32) -> bool {
    copy(rd_u64(record, 0x30) + 0x30, 8)
        .and_then(|b| copy(rd_u64(&b, 0) + 0x40, 4))
        .is_some_and(|b| rd_u32(&b, 0) == place)
}

fn category(item: &str) -> Option<u32> {
    match item {
        "ItemMask" => Some(MASK),
        "ItemArmor" => Some(ARMOR),
        "ItemGlasses" => Some(GLASSES),
        "ItemHat" => Some(HAT),
        "ItemHelmet" => Some(HELMET),
        "ItemHeadphones" => Some(HEADPHONES),
        _ => None,
    }
}

fn ready(base: usize) -> bool {
    static READY: OnceLock<bool> = OnceLock::new();
    *READY.get_or_init(|| {
        let natives = [REQUEST_COLLECTION, RELEASE_COLLECTION, COPY_BASE, COPY_ALL, INSERT, REMOVE, SETTLE, STORED_LOOK, KEEP, WEARS];
        let ok = fits(base, &natives)
            && fits(base, &[PLAYER_PED_ID, EQUIP, ARMOR_STATS, LAST_VEHICLE, VEHICLE_NOTE, REMOVE_TAGGED])
            && fits(base, &[RADIO_STATION, AUDIO_FLAG, OWN_RADIO])
            && ENTRIES.iter().all(|(at, entry)| copy((base + at) as u64, entry.len()).is_some_and(|b| b == entry));
        if !ok {
            tracing::warn!("native input: the title's clothes calls are not the expected ones; no clothes keys");
        }
        ok
    })
}

/// The title's own callback: what it is about (none), the function, how it is copied and freed (neither).
#[repr(C, align(32))]
struct Callback(u64, Option<extern "win64" fn()>, u64, u64);

/// The title's array: room, length, items.
#[repr(C)]
struct Array {
    room: u32,
    len: u32,
    items: *const u32,
}

/// What a step that takes time came to.
static TOLD: AtomicU8 = AtomicU8::new(WAITING);
const WAITING: u8 = 0;
const DONE: u8 = 1;
const FAILED: u8 = 2;

extern "win64" fn done() {
    TOLD.store(DONE, Ordering::Release);
}

extern "win64" fn failed() {
    TOLD.store(FAILED, Ordering::Release);
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Loading,
    PuttingOn,
}

/// A piece on its way on or off.
#[derive(Debug)]
struct Change {
    step: Step,
    since: Instant,
    inventory: u32,
    ped: [u64; 2],
    category: u32,
    piece: u32,
    /// As scripts write it.
    guid: [u64; 2],
    on: bool,
    /// The collections to give back: the wanted one, and the one to wear.
    wanted: u32,
    wear: u32,
}

static CHANGE: Mutex<Option<Change>> = Mutex::new(None);
/// A step was never answered: its answer could be taken for another's, so nothing more is started.
static LOST: AtomicBool = AtomicBool::new(false);

fn collection(base: usize) -> u32 {
    native(base, REQUEST_COLLECTION, &mut [])[0] as u32
}

fn release(base: usize, collections: &[u32]) {
    for c in collections.iter().filter(|c| **c & NONE != NONE) {
        native(base, RELEASE_COLLECTION, &mut [u64::from(*c)]);
    }
}

fn wears(base: usize, ped: [u64; 2], piece: u32) -> bool {
    native(base, WEARS, &mut [ped[0], ped[1], u64::from(piece)])[0] as u8 != 0
}

/// Has the item's definition (`+0x38` of its record) the tag `wanted`?
fn tagged(record: &[u8], wanted: u32) -> bool {
    let Some(def) = copy(rd_u64(record, 0x38), 0x40) else { return false };
    let tags = (rd_u32(&def, 0x38) & 0xffff) as usize;
    copy(rd_u64(&def, 0x30), tags.min(64) * 8).is_some_and(|t| t.chunks_exact(8).any(|t| rd_u32(t, 0) == wanted))
}

/// The worn piece, else the last one taken off if it is still there, else the first.
fn choose(pieces: &[u32], worn: impl Fn(u32) -> bool, last: Option<u32>) -> Option<(u32, bool)> {
    if let Some(p) = pieces.iter().find(|p| worn(**p)) {
        return Some((*p, false));
    }
    last.filter(|l| pieces.contains(l)).or_else(|| pieces.first().copied()).map(|p| (p, true))
}

/// The helmets there can be: the one noted on the last vehicle, the usual one.
fn helmets(base: usize) -> Vec<(bool, u32, [u64; 2])> {
    let vehicle = native(base, LAST_VEHICLE, &mut []);
    let noted = if vehicle[0] == 0 { 0 } else { native(base, VEHICLE_NOTE, &mut [vehicle[0], vehicle[1], u64::from(HELMET_NOTE)])[0] as u32 };
    [noted, BIKE_HELMET].into_iter().filter(|h| *h != 0).map(|h| (false, h, [0; 2])).collect()
}

/// The pieces last taken off by a key: inventory, category, piece.
static LAST: Mutex<Vec<(u32, u32, u32)>> = Mutex::new(Vec::new());

/// A press of a clothes key.
pub fn press(item: &str) {
    let Some(category) = category(item) else { return };
    let base = BASE.load(Ordering::Relaxed);
    let mut change = CHANGE.lock().unwrap_or_else(PoisonError::into_inner);
    if base == 0 || change.is_some() || LOST.load(Ordering::Relaxed) || !ready(base) {
        return;
    }
    let Some((inventory, records)) = records(base as u64) else { return };
    let Some((character, wardrobe)) = character(inventory) else {
        tracing::info!(inventory = format_args!("{inventory:x}"), "native input: clothes key, not a character it knows");
        return;
    };
    let mut found: Vec<(bool, u32, [u64; 2])> = records
        .iter()
        .filter_map(|r| Some((r, copy(rd_u64(r, 0x38) + 8, 8)?)))
        .filter(|(r, def)| rd_u32(def, 4) == category && in_wardrobe(r, wardrobe))
        .map(|(r, def)| (!tagged(r, ON_WHEEL), rd_u32(&def, 0), script_guid(r)))
        .collect();
    found.sort_unstable();
    if category == HELMET {
        found = helmets(base);
    }
    let pieces: Vec<u32> = found.iter().map(|f| f.1).collect();
    let ped = native(base, PLAYER_PED_ID, &mut []);
    let ped = [ped[0], ped[1]];
    if ped[0] == 0 {
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    let before = last.iter().find(|l| (l.0, l.1) == (inventory, category)).map(|l| l.2);
    let Some((piece, on)) = choose(&pieces, |p| wears(base, ped, p), before) else {
        tracing::info!(item, "native input: clothes key, none of it here");
        return;
    };
    if !on {
        last.retain(|l| (l.0, l.1) != (inventory, category));
        last.push((inventory, category, piece));
    }
    let guid = found.iter().find(|f| f.1 == piece).map_or([0; 2], |f| f.2);
    *change = start(base, inventory, character, ped, (category, piece, guid), on);
    tracing::info!(item, piece = format_args!("{piece:x}"), on, of = pieces.len(), started = change.is_some(), "native input: clothes key");
}

/// Makes the collection to wear and has it loaded.
fn start(base: usize, inventory: u32, character: u32, ped: [u64; 2], (category, piece, guid): (u32, u32, [u64; 2]), on: bool) -> Option<Change> {
    let (wanted, wear) = (collection(base), collection(base));
    let give_up = || {
        release(base, &[wanted, wear]);
        None
    };
    let look = native(base, STORED_LOOK, &mut [u64::from(character), u64::from(STORED)])[0] as u32;
    if wanted & NONE == NONE || wear & NONE == NONE || look & NONE == NONE || look == 0 {
        tracing::info!(wanted, wear, look, "native input: clothes: no collection");
        return give_up();
    }
    let part = u64::from(LOOK) << 32 | u64::from(piece);
    let copied = native(base, if on { COPY_BASE } else { COPY_ALL }, &mut [ped[0], ped[1], u64::from(wanted)])[0] as u8 != 0;
    let edited = copied
        && if on {
            // It also says no to a piece that is in already; whether it is worn is looked at in the end.
            native(base, INSERT, &mut [u64::from(wanted), part]);
            true
        } else {
            if category == HELMET {
                native(base, REMOVE_TAGGED, &mut [u64::from(wanted), u64::from(WITH_HELMET)]);
            }
            native(base, REMOVE, &mut [u64::from(wanted), u64::from(piece)])[0] as u8 != 0
        };
    if !edited {
        tracing::info!(copied, "native input: clothes: the outfit could not be changed");
        return give_up();
    }
    // As the script does: for a piece put on, and for armor taken off.
    if on {
        native(base, SETTLE, &mut [u64::from(wanted), part, ped[0], ped[1], 0]);
    } else if category == ARMOR {
        native(base, SETTLE, &mut [u64::from(wanted), u64::from(LOOK) << 32, ped[0], ped[1], 0]);
    }
    let layers = [look, wanted];
    let layers = Array { room: 2, len: 2, items: layers.as_ptr() };
    let nothing = Array { room: 0, len: 0, items: std::ptr::null() };
    let (ok, not) = (Callback(0, Some(done), 0, 0), Callback(0, Some(failed), 0, 0));
    TOLD.store(WAITING, Ordering::Release);
    // SAFETY: this build's functions (`ready` compared their first bytes), on the title's update thread, with
    // collections made above and arrays and callbacks in the title's own form, which it copies.
    let loading = unsafe {
        if on {
            type Fill = unsafe extern "win64" fn(u32, *const Array, *const Array, *const Array, u8, *const Callback, *const Callback) -> u8;
            let fill: Fill = std::mem::transmute(base + FILL_ON);
            fill(wear, &layers, &nothing, &nothing, 1, &ok, &not)
        } else {
            type Fill = unsafe extern "win64" fn(u32, *const Array, *const Array, u32, u8, *const Callback, *const Callback) -> u8;
            let fill: Fill = std::mem::transmute(base + FILL_OFF);
            fill(wear, &layers, &nothing, 6, 1, &ok, &not)
        }
    };
    if loading == 0 {
        tracing::info!("native input: clothes: the outfit could not be loaded");
        return give_up();
    }
    Some(Change { step: Step::Loading, since: Instant::now(), inventory, ped, category, piece, guid, on, wanted, wear })
}

/// Each frame: goes on with a piece that is on its way.
pub fn step() {
    let mut slot = CHANGE.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(change) = slot.as_mut() else { return };
    let base = BASE.load(Ordering::Relaxed);
    let told = TOLD.load(Ordering::Acquire);
    let late = change.since.elapsed() > Duration::from_secs(10);
    if told == WAITING && !late {
        return;
    }
    let mut say = "done";
    // The same player still: a switch of character in between ends it.
    let same = native(base, PLAYER_PED_ID, &mut [])[..2] == change.ped && player(base as u64).is_some_and(|p| p.0 == change.inventory);
    if told == WAITING {
        LOST.store(true, Ordering::Relaxed);
        say = "never answered; no more clothes keys until the game is restarted";
    } else if told == FAILED || !same {
        say = "not done";
    } else if change.step == Step::Loading {
        let (ok, not) = (Callback(0, Some(done), 0, 0), Callback(0, Some(failed), 0, 0));
        TOLD.store(WAITING, Ordering::Release);
        (change.step, change.since) = (Step::PuttingOn, Instant::now());
        if let Some((_, ped)) = player(base as u64) {
            // SAFETY: as in `start`; `ped` is the player's own, alive in this frame.
            unsafe {
                let wear: unsafe extern "win64" fn(u64, u32, *const Callback, *const Callback) -> u8 = std::mem::transmute(base + WEAR);
                wear(ped, change.wear, &ok, &not);
            }
        }
        return;
    } else if wears(base, change.ped, change.piece) == change.on {
        keep(base, change);
    } else {
        say = "not worn as asked; the outfit is not kept";
    }
    tracing::info!(piece = format_args!("{:x}", change.piece), on = change.on, step = ?change.step, "native input: clothes {say}");
    if told != WAITING {
        release(base, &[change.wear, change.wanted]);
    }
    *slot = None;
}

/// What the title is told of the radio in the player's ears, without its first cell (the type of the script's object).
fn own_radio(on: bool, station: u32) -> [u64; 6] {
    /// `Radio_Genre_All`: while no station was chosen yet.
    const ANY: u32 = 0x73bb_ea9c;
    let (station, genre) = if !on || station != 0 { (station, 0) } else { (0, ANY) };
    let step: u64 = if on { 1 } else { 2 };
    [u64::from(station) << 32 | 8, u64::from(genre) << 32, step << 32, 0xffff_ffff_0000_0000, 0x0001_0001_ffff_ffff, 0x100]
}

/// The radio starts with the headphones and stops with them, as from the wheel.
fn radio(base: usize, ped: [u64; 2], on: bool) {
    let station = if on { native(base, RADIO_STATION, &mut [ped[0], ped[1]])[0] as u32 } else { 0 };
    native(base, AUDIO_FLAG, &mut [4, u64::from(on)]);
    let kind = [0u64, 0, 0xc21a_e385_e6fb_76ac, 0];
    let mut told = [0u64; 8];
    told[0] = kind.as_ptr() as u64;
    told[1..7].copy_from_slice(&own_radio(on, station));
    native(base, OWN_RADIO, &mut [told.as_ptr() as u64]);
}

/// Keeps what the player wears now as the character's outfit, as the script does.
fn keep(base: usize, change: &Change) {
    let ped = change.ped;
    if change.category == ARMOR {
        if change.on {
            native(base, ARMOR_STATS, &mut [ped[0], ped[1]]);
        } else {
            native(base, EQUIP, &mut [u64::from(change.inventory), change.guid.as_ptr() as u64, 0, u64::from(DEFAULT_PLACE)]);
        }
    }
    if change.category == HEADPHONES {
        if change.on {
            native(base, EQUIP, &mut [u64::from(change.inventory), change.guid.as_ptr() as u64, 1, u64::from(ON_EARS)]);
        }
        radio(base, ped, change.on);
    }
    let Some((character, _)) = character(change.inventory) else { return };
    let now = collection(base);
    let copied = native(base, COPY_BASE, &mut [ped[0], ped[1], u64::from(now)])[0] as u8 != 0;
    let kept = copied && native(base, KEEP, &mut [u64::from(character), u64::from(now), u64::from(KEPT)])[0] as u8 != 0;
    release(base, &[now]);
    tracing::info!(copied, kept, "native input: the outfit is kept");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_worn_piece_comes_off_and_the_same_one_goes_on_again() {
        assert_eq!(choose(&[1, 2, 3], |p| p == 2, None), Some((2, false)));
        assert_eq!(choose(&[1, 2, 3], |_| false, Some(2)), Some((2, true)));
        assert_eq!(choose(&[1, 3], |_| false, Some(2)), Some((1, true)), "it is gone");
        assert_eq!(choose(&[], |_| false, Some(2)), None);
    }

    #[test]
    fn callbacks_and_arrays_are_the_titles() {
        assert_eq!((size_of::<Callback>(), size_of::<Array>()), (32, 16));
        let ok = Callback(0, Some(done), 0, 0);
        // SAFETY: the 32 bytes of the value above.
        let raw: [u64; 4] = unsafe { std::mem::transmute_copy(&ok) };
        assert_eq!(raw, [0, done as *const () as u64, 0, 0]);
    }

    #[test]
    fn a_piece_is_of_the_wardrobe_two_above_it() {
        let (mut top, mut kit, mut piece) = ([0u8; 0x80], [0u8; 0x80], [0u8; 0x80]);
        top[0x40..0x44].copy_from_slice(&0xdea7_1bfa_u32.to_le_bytes());
        kit[0x30..0x38].copy_from_slice(&(top.as_ptr() as u64).to_le_bytes());
        piece[0x30..0x38].copy_from_slice(&(kit.as_ptr() as u64).to_le_bytes());
        assert!(in_wardrobe(&piece, 0xdea7_1bfa) && !in_wardrobe(&piece, 0xd07c_7f8d));
        assert!(!in_wardrobe(&[0; 0x80], 0xdea7_1bfa));
    }

    #[test]
    fn only_the_recorded_clothes_have_a_place() {
        assert!(["ItemMask", "ItemArmor", "ItemGlasses", "ItemHat", "ItemHelmet", "ItemHeadphones"].iter().all(|i| category(i).is_some()));
        assert!(category("ItemSmoke").is_none());
    }

    /// As recorded: on without a station, on with one, off.
    #[test]
    fn the_radio_is_told_what_the_script_tells_it() {
        let rest = [0xffff_ffff_0000_0000, 0x1_0001_ffff_ffff, 0x100];
        let all = |head: [u64; 3]| [head[0], head[1], head[2], rest[0], rest[1], rest[2]];
        assert_eq!(own_radio(true, 0), all([8, 0x73bb_ea9c_0000_0000, 0x1_0000_0000]));
        assert_eq!(own_radio(true, 0xcbca_9aa8), all([0xcbca_9aa8_0000_0008, 0, 0x1_0000_0000]));
        assert_eq!(own_radio(false, 0), all([8, 0, 0x2_0000_0000]));
    }
}
