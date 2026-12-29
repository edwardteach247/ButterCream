//! The wheel's items on keys of their own (`ItemSmoke`, `ItemPills`, `ItemAdrenaline`, `ItemBag` in the bindings file).
//!
//! The title's scripts use an item by three native calls, recorded while the wheel was used: can it
//! start, start it, take one off the stack. The same handlers are called here. Each takes the
//! title's own script lock and reads nothing of the script that calls, so the update thread may.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::native_input::{BASE, copy, rd_u32, rd_u64};
use crate::wheel_keys::records;
use larp_loader::callhook::Regs;
use larp_titledb::rvadb::{native_sync::item_use_player as rva, resolve_rva};

/// A native's handler, and its hash, which is in the handler's first bytes.
pub type Native = (usize, u64);
pub const PLAYER_PED_ID: Native = (rva::PLAYER_PED_ID_RVA, 0x6471_f11f_f69d_8a77);
const CAN_START: Native = (0x44b_cd60, 0x09d9_3418_d2e6_43b2);
const START: Native = (0x44c_40d0, 0xaba1_6e88_ddc3_1078);
const USE_STACKABLE: Native = (0x3e8_b8b0, 0x5763_0a15_eaaa_0ac4);

const ATTACHED_AT: Native = (0x3c0_98b0, 0x198c_46e3_9dec_3567);
const ITEM_OF_OBJECT: Native = (0x44b_f1c0, 0x5ebd_4f93_250c_d485);
const CARRY_BLOCKED: Native = (0x3c0_b120, 0x7f09_f265_5807_e344);
const DROP: Native = (0x44c_4bd0, 0x3dde_cb70_38c2_6dbe);
/// Where on the player the wheel's script looks for a bag. The first is the one a bag was on when it was recorded.
const BAG_PLACES: [u32; 4] = [0x831e_3be5, 0xe7d8_4dd3, 0xc984_3c43, 0xe4b1_cf68];

const SET_PED_BLACKBOARD_HASH: Native = (0x4bd_7cc0, 0x30e9_a1f2_589d_3629);
/// The name the wheel keeps the item it points at under, on the player.
const POINTED_AT: u32 = 0x865d_aadf;

/// Places of an item (`+0x40`): a tool's, which every character has some of, and a consumable's.
const TOOL: u32 = 0xc4de_1c03;
const CONSUMABLE: u32 = 0xdfb3_5a06;

/// Items by their names' hashes. What the smoke key takes while nothing was picked in the wheel:
/// cigarettes, then cigars, then the vape.
const SMOKES: [u32; 3] = [0x3c9c_3511, 0x2c94_35b6, 0xdbec_a8c0];
/// The interactions of what shares the smokes' place in the wheel, from the wheel's script.
const SMOKE_PLACE: [u32; 5] = [0x5c6e_9aa5, 0xf13d_2f21, 0x731e_643f, 0x51a9_34ce, 0x279c_7a84];
/// The pills that heal (Zombix).
pub const PILLS: &[u32] = &[0x2d06_662e];
pub const ADRENALINE: &[u32] = &[0x11b5_2f05];

/// The kind of an item's tag that names its interaction.
const INTERACTION_TAG: u32 = 0xc76b_c07d;

/// Every handler is the one expected.
pub fn fits(base: usize, natives: &[Native]) -> bool {
    natives.iter().all(|(at, hash)| copy(resolve_rva(base, *at) as u64, 0xc0).is_some_and(|b| b.windows(8).any(|w| w == hash.to_le_bytes())))
}

fn ready(base: usize) -> bool {
    static READY: OnceLock<bool> = OnceLock::new();
    *READY.get_or_init(|| {
        let fits = fits(base, &[PLAYER_PED_ID, CAN_START, START, USE_STACKABLE]);
        if !fits {
            tracing::warn!("native input: the title's item calls are not the expected ones; no item keys");
        }
        fits
    })
}

/// Whether a handler's first 0x17 bytes at `at` reference `rva::NATIVES_LOCK_RVA`
/// (`lea rdi, [rip + disp32]` at `+0x10`, past the first 14 bytes another mod's detour
/// overwrites). Never reads the `call take` target at `+0x1a` because ViceHook/Kerosene
/// replace that call with a script-context-only tick (`109-jf c182156`).
fn is_player_handler(at: usize, code: &[u8]) -> bool {
    code.len() >= 0x17
        && code[0x10..0x13] == [0x48, 0x8d, 0x3d]
        && at
            .wrapping_add(0x17)
            .wrapping_add_signed(i32::from_le_bytes([code[0x13], code[0x14], code[0x15], code[0x16]]) as isize)
            == rva::NATIVES_LOCK_RVA
}

fn player_parts_known(base: usize) -> bool {
    static KNOWN: OnceLock<bool> = OnceLock::new();
    *KNOWN.get_or_init(|| {
        let handler_ok = copy(resolve_rva(base, PLAYER_PED_ID.0) as u64, 0x17)
            .is_some_and(|code| is_player_handler(PLAYER_PED_ID.0, &code));
        let targets_ok = copy(resolve_rva(base, rva::TAKE_LOCK_RVA) as u64, rva::TAKE_LOCK_ENTRY.len()).as_deref()
            == Some(&rva::TAKE_LOCK_ENTRY[..])
            && copy(resolve_rva(base, rva::PLAYER_HANDLE_RVA) as u64, rva::PLAYER_HANDLE_ENTRY.len()).as_deref()
                == Some(&rva::PLAYER_HANDLE_ENTRY[..])
            && copy(resolve_rva(base, rva::GIVE_LOCK_RVA) as u64, rva::GIVE_LOCK_ENTRY.len()).as_deref()
                == Some(&rva::GIVE_LOCK_ENTRY[..]);
        let known = handler_ok && targets_ok;
        if !known {
            tracing::warn!("native input: PLAYER_PED_ID or its retail lock helpers do not match; calling handler directly");
        }
        known
    })
}

#[test]
fn the_player_handler_is_known_with_another_mods_hook_in_it() {
    // Retail 1.0.2.1 PLAYER_PED_ID handler entry bytes.
    const CODE: [u8; 0x47] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xce, 0x78, 0x37, 0x48, 0x8d, 0x3d, 0x49, 0x00, 0x5d, 0x06, 0x48, 0x89, 0xf9, 0xe8, 0xa1, 0x06, 0xb0, 0xfb, 0x48, 0x8d, 0x5c, 0x24, 0x20, 0x48, 0x89, 0xd9, 0xe8, 0x94, 0xe4, 0xc6, 0x00, 0xc5, 0xf8, 0x10, 0x03, 0x48, 0x8b, 0x46, 0x08, 0x48, 0x89, 0xf9, 0xc5, 0xf8, 0x11, 0x00, 0x48, 0x83, 0xc4, 0x30, 0x5b, 0x5f, 0x5e, 0xe9, 0xe9, 0x95, 0x89, 0x00];
    assert!(is_player_handler(PLAYER_PED_ID.0, &CODE));
    // A detour's 14-byte jump at the start leaves +0x10..+0x17 intact.
    let mut detoured = CODE;
    detoured[..14].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(is_player_handler(PLAYER_PED_ID.0, &detoured));
    // A third-party script hook replacing `call take` at +0x1a does not break detection.
    let mut hooked_take = detoured;
    hooked_take[0x1a..0x1f].copy_from_slice(&[0xe8, 0x11, 0x22, 0x33, 0x44]);
    assert!(is_player_handler(PLAYER_PED_ID.0, &hooked_take));
    assert!(!is_player_handler(PLAYER_PED_ID.0, &CODE[..0x16]));
}

/// The player's handle as `PLAYER_PED_ID` gives it, without calling its handler or any detoured
/// `call take` inside it: third-party script hooks expect an active script fiber, which does not
/// exist on the update thread (`109-jf c182156`).
fn player_ped_id(base: usize) -> Option<[u64; 4]> {
    if !player_parts_known(base) {
        return None;
    }
    let lock = resolve_rva(base, rva::NATIVES_LOCK_RVA);
    let mut handle = [0u64; 2];
    // SAFETY: direct retail 1.0.2.1 lock and player-handle functions verified by prologue bytes above.
    unsafe {
        let take: unsafe extern "win64" fn(usize) = std::mem::transmute(resolve_rva(base, rva::TAKE_LOCK_RVA));
        let player: unsafe extern "win64" fn(*mut [u64; 2]) = std::mem::transmute(resolve_rva(base, rva::PLAYER_HANDLE_RVA));
        let give: unsafe extern "win64" fn(usize) = std::mem::transmute(resolve_rva(base, rva::GIVE_LOCK_RVA));
        take(lock);
        player(&raw mut handle);
        give(lock);
    }
    Some([handle[0], handle[1], 0, 0])
}

/// Calls a native's handler as the script interpreter does. [`fits`] first; the title's update thread only.
pub fn native(base: usize, (at, _): Native, args: &mut [u64]) -> [u64; 4] {
    if at == PLAYER_PED_ID.0
        && let Some(result) = player_ped_id(base)
    {
        return result;
    }
    #[repr(C)]
    struct Call {
        args: *mut u64,
        result: *mut u64,
        count: i32,
    }
    let mut result = [0u64; 4];
    let mut call = Call { args: args.as_mut_ptr(), result: result.as_mut_ptr(), count: args.len() as i32 };
    // SAFETY: a native handler of this build (`fits` found its hash in it), with its own number of arguments.
    unsafe {
        let handler: unsafe extern "win64" fn(*mut Call) = std::mem::transmute(resolve_rva(base, at));
        handler(&raw mut call);
    }
    result
}

/// What the item calls are told, as the wheel's script fills it in.
fn interaction(item: u32, interaction: u32, prop: Option<u64>) -> [u64; 16] {
    let mut info = [0u64; 16];
    info[0] = u64::from(item);
    info[1] = u64::from(interaction) << 32 | 0xffff_ffff;
    info[5] = u64::from((-1.0f32).to_bits()) << 32;
    info[8] = 1;
    if let Some(prop) = prop {
        info[3] = prop;
        info[7] = 0x0001_0001_0100_0000;
    } else {
        info[2] = 0xffff_ffff_0000_0000;
        info[7] = 0x0101_0001_0100_0000;
    }
    info
}

/// The player's own stacks of consumables. Both characters' items are in the one table; the
/// player's are in the same bag as the tools that are marked with the player's inventory `id`.
fn stacks(id: u32, records: &[Vec<u8>]) -> Vec<&[u8]> {
    let Some(bag) = records.iter().find(|r| rd_u32(r, 0x40) == TOOL && rd_u32(r, 0x58) == id).map(|r| rd_u64(r, 0x30)) else {
        return Vec::new();
    };
    let own = |r: &&Vec<u8>| rd_u32(r, 0x40) == CONSUMABLE && rd_u64(r, 0x30) == bag && rd_u32(r, 0x18) > 0;
    records.iter().filter(own).map(Vec::as_slice).collect()
}

/// An item's guid as scripts write it.
pub fn script_guid(record: &[u8]) -> [u64; 2] {
    [rd_u64(record, 0x20).rotate_left(32), rd_u64(record, 0x28).rotate_left(32)]
}

/// The interaction among an item's tags: `{tag, kind}` each.
fn interaction_tag(tags: &[u8]) -> Option<u32> {
    tags.chunks_exact(8).find(|t| rd_u32(t, 4) == INTERACTION_TAG).map(|t| rd_u32(t, 0))
}

/// From an item's definition (`+0x38` of its record): its name's hash, its interaction and its prop.
fn definition(record: &[u8]) -> Option<(u32, u32, u64)> {
    let def = copy(rd_u64(record, 0x38), 0x40)?;
    let tags = (rd_u32(&def, 0x38) & 0xffff) as usize;
    let action = interaction_tag(&copy(rd_u64(&def, 0x30), tags.min(64) * 8)?)?;
    Some((rd_u32(&def, 8), action, rd_u64(&def, 0x20)))
}

/// Takes one off the stack, as the script does once the interaction has started.
fn take_one(base: usize, id: u32, item: u32, guid: [u64; 2]) -> i32 {
    // The script's object: the title reads its type's id (+0x10), then the values below.
    let kind = [0u64, 0, 0x5c1d_1191_fbc3_6cf7, 0];
    let object = [kind.as_ptr() as u64, 0x518e_5c1c, u64::from(item) << 32 | 0xa20a_bac2, guid[0], guid[1], 1, 0, 0];
    native(base, USE_STACKABLE, &mut [u64::from(id), object.as_ptr() as u64])[0] as i32
}

/// The player's consumables: each stack's record, with its [`definition`].
fn consumables(id: u32, records: &[Vec<u8>]) -> Vec<(&[u8], (u32, u32, u64))> {
    stacks(id, records).into_iter().filter_map(|r| Some((r, definition(r)?))).collect()
}

/// What is picked in the smokes' place of the wheel: `(inventory, item)`, as each character has their own.
static PICKED: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());

fn pick(picked: &mut Vec<(u32, u32)>, id: u32, item: u32) {
    picked.retain(|p| p.0 != id);
    picked.push((id, item));
}

/// What the smoke key takes: the picked one, and when there is none left the others.
fn smokes(picked: &[(u32, u32)], id: u32) -> Vec<u32> {
    picked.iter().filter(|p| p.0 == id).map(|p| p.1).chain(SMOKES).collect()
}

/// The last item the wheel pointed at, until [`follow_wheel`] has looked at it.
static POINTED: AtomicU32 = AtomicU32::new(0);

/// What a call says the wheel points at; `None`: it is about something else.
fn pointed(args: [u64; 4]) -> Option<u32> {
    (args[2] as u32 == POINTED_AT).then_some(args[3] as u32)
}

/// Before the title's `_SET_PED_BLACKBOARD_HASH (ped, name, value, time)`: the wheel's script calls it for each
/// item it points at.
unsafe extern "C" fn blackboard_set(regs: *mut Regs) {
    // SAFETY: the handler's one argument, {arguments, result, count}; the ped is two cells.
    let args = unsafe {
        let call = (*regs).rcx as *const u64;
        if *call.add(2) as i32 & i32::MAX < 4 {
            return;
        }
        *(*call as *const [u64; 4])
    };
    if let Some(item) = pointed(args) {
        POINTED.store(item, Relaxed);
    }
}

static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Before the title runs. Idempotent across repeat calls.
pub fn install(base: usize) {
    if !crate::claim_install_once(&INSTALLED) {
        return;
    }
    // SAFETY: this build (the hash is the handler's); 3 whole instructions: push rsi, push rdi, sub rsp,0x38.
    let placed = fits(base, &[SET_PED_BLACKBOARD_HASH])
        && unsafe { larp_loader::callhook::hook_entry(resolve_rva(base, SET_PED_BLACKBOARD_HASH.0), &[0x56, 0x57, 0x48, 0x83, 0xec, 0x38], blackboard_set) }.is_ok();
    if !placed {
        tracing::warn!("native input: the wheel's item call is not the expected one; the smoke key takes a cigarette");
    }
}

/// Each frame: notes which smoke the wheel pointed at. The wheel stays on that one.
pub fn follow_wheel() {
    let item = POINTED.swap(0, Relaxed);
    if item == 0 {
        return;
    }
    let Some((id, records)) = records(BASE.load(Relaxed) as u64) else { return };
    if consumables(id, &records).iter().any(|c| c.1.0 == item && SMOKE_PLACE.contains(&c.1.1)) {
        tracing::info!(item = format_args!("{item:x}"), "native input: picked for the smoke key");
        pick(&mut PICKED.lock().unwrap_or_else(PoisonError::into_inner), id, item);
    }
}

/// Smokes what is picked in the wheel.
pub fn smoke() {
    let Some((id, _)) = crate::wheel_keys::player(BASE.load(Relaxed) as u64) else { return };
    let wanted = smokes(&PICKED.lock().unwrap_or_else(PoisonError::into_inner), id);
    consume("smoke", &wanted);
}

/// Uses the first of `wanted` the player carries: smokes it, swallows it, injects it.
pub fn consume(what: &str, wanted: &[u32]) {
    let base = BASE.load(Relaxed);
    if base == 0 || !ready(base) {
        return;
    }
    let Some((id, records)) = records(base as u64) else { return };
    let carried = consumables(id, &records);
    let Some((record, (item, action, prop))) = wanted.iter().find_map(|w| carried.iter().find(|c| c.1.0 == *w)) else {
        tracing::info!(what, "native input: item key, none carried");
        return;
    };
    let ped = native(base, PLAYER_PED_ID, &mut []);
    if ped[0] == 0 {
        return;
    }
    let ask = interaction(*item, *action, None);
    let can = native(base, CAN_START, &mut [ped[0], ped[1], ask.as_ptr() as u64])[0] as u8 != 0;
    let go = interaction(*item, *action, Some(*prop));
    let started = can && native(base, START, &mut [ped[0], ped[1], go.as_ptr() as u64])[0] as u8 != 0;
    let took = started.then(|| take_one(base, id, *item, script_guid(record)));
    let had = rd_u32(record, 0x18);
    tracing::info!(what, item = format_args!("{item:x}"), had, can, started, ?took, "native input: item key used");
}

/// What the drop is told: no flags, then the thing to drop, right after them.
fn to_drop(thing: [u64; 2]) -> [u64; 32] {
    let mut told = [0u64; 32];
    (told[0], told[1], told[2]) = (thing[0] << 32, thing[0] >> 32 | thing[1] << 32, thing[1] >> 32);
    told
}

/// Drops the bag the player carries, as the wheel does.
pub fn drop_bag() {
    let base = BASE.load(Relaxed);
    if base == 0 || !fits(base, &[PLAYER_PED_ID, ATTACHED_AT, ITEM_OF_OBJECT, CARRY_BLOCKED, DROP]) {
        return;
    }
    let ped = native(base, PLAYER_PED_ID, &mut []);
    if ped[0] == 0 {
        return;
    }
    let bag = BAG_PLACES.iter().find_map(|place| {
        let thing = native(base, ATTACHED_AT, &mut [ped[0], ped[1], u64::from(*place)]);
        let item = if thing[0] == 0 { 0 } else { native(base, ITEM_OF_OBJECT, &mut [thing[0], thing[1]])[0] as u32 };
        (item != 0).then_some((*place, [thing[0], thing[1]], item))
    });
    let Some((place, thing, item)) = bag else {
        tracing::info!("native input: bag key, none carried");
        return;
    };
    let blocked = native(base, CARRY_BLOCKED, &mut [thing[0], thing[1], 0])[0] as u8 != 0;
    if !blocked {
        native(base, DROP, &mut [ped[0], ped[1], to_drop(thing).as_ptr() as u64]);
    }
    tracing::info!(place = format_args!("{place:x}"), item = format_args!("{item:x}"), blocked, "native input: bag key used");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two forms are the ones recorded from the wheel's script.
    #[test]
    fn the_calls_are_told_what_the_script_tells_them() {
        let (item, action, prop) = (PILLS[0], 0x995f_2f8d, 0xb1db_bdcb_9919_5042);
        assert_eq!(
            interaction(item, action, None)[..9],
            [0x2d06662e, 0x995f2f8dffffffff, 0xffffffff00000000, 0, 0, 0xbf80000000000000, 0, 0x101000101000000, 1]
        );
        assert_eq!(
            interaction(item, action, Some(prop))[..9],
            [0x2d06662e, 0x995f2f8dffffffff, 0, 0xb1dbbdcb99195042, 0, 0xbf80000000000000, 0, 0x1000101000000, 1]
        );
    }

    #[test]
    fn the_stack_is_the_players_own() {
        let record = |kind: u32, bag: u64, owner: u32, quantity: u32, guid: u64| {
            let mut r = vec![0u8; 0x80];
            r[0x18..0x1c].copy_from_slice(&quantity.to_le_bytes());
            r[0x20..0x28].copy_from_slice(&0x8000_0000_0000_0000_u64.to_le_bytes());
            r[0x28..0x30].copy_from_slice(&guid.to_le_bytes());
            r[0x30..0x38].copy_from_slice(&bag.to_le_bytes());
            r[0x40..0x44].copy_from_slice(&kind.to_le_bytes());
            r[0x58..0x5c].copy_from_slice(&owner.to_le_bytes());
            r
        };
        let all = [
            record(CONSUMABLE, 2, 0, 3, 7),
            record(TOOL, 2, 12, 1, 8),
            record(TOOL, 1, 13, 1, 9),
            record(CONSUMABLE, 1, 0, 5, 0xa51e_783d_ccfd_ef6b),
        ];
        let own = stacks(13, &all);
        assert_eq!(own.len(), 1);
        assert_eq!(script_guid(own[0]), [0x8000_0000, 0xccfd_ef6b_a51e_783d]);
        assert!(stacks(14, &all).is_empty(), "no bag known");
        let empty = [all[2].clone(), record(CONSUMABLE, 1, 0, 0, 1)];
        assert!(stacks(13, &empty).is_empty(), "none left");
    }

    /// The cells are recorded ones; the upper halves hold leftovers.
    #[test]
    fn the_wheel_says_what_it_points_at() {
        let ped = [0xc061_ddc1_8031_9918, 0x2_0003_6b22_1887];
        assert_eq!(pointed([ped[0], ped[1], 0x865d_aadf, 0xdbec_a8c0]), Some(0xdbec_a8c0));
        assert_eq!(pointed([ped[0], ped[1], 0x0ff8_db28, 0x192a_f530]), None);
        let call_args = [ped[0], ped[1], 0x865d_aadf, 0x2c94_35b6, 0];
        let mut call = [call_args.as_ptr() as u64, 0, 5];
        let mut regs = Regs { r11: 0, r10: 0, r9: 0, r8: 0, rdx: 0, rcx: call.as_mut_ptr() as u64, rax: 0, flags: 0, ret: 0 };
        // SAFETY: a call laid out as the title's.
        unsafe { blackboard_set(&raw mut regs) };
        assert_eq!(POINTED.swap(0, Relaxed), 0x2c94_35b6);
    }

    #[test]
    fn the_smoke_key_takes_what_this_character_picked() {
        let mut picked = Vec::new();
        assert_eq!(smokes(&picked, 1), SMOKES);
        pick(&mut picked, 1, 0x2c94_35b6);
        pick(&mut picked, 2, 0x3c9c_3511);
        pick(&mut picked, 1, 0xdbec_a8c0);
        assert_eq!(smokes(&picked, 1)[0], 0xdbec_a8c0);
        assert_eq!(smokes(&picked, 2)[0], 0x3c9c_3511);
        assert_eq!(smokes(&picked, 1)[1..], SMOKES, "when it has run out");
    }

    /// The cells are recorded ones.
    #[test]
    fn the_drop_is_told_what_the_script_tells_it() {
        let told = to_drop([0xfaa7_1f84_081f_7252, 0x0002_005f_6b22_399f]);
        assert_eq!(told[..4], [0x081f_7252_0000_0000, 0x6b22_399f_faa7_1f84, 0x2_005f, 0]);
    }

    #[test]
    fn the_interaction_is_the_tag_of_its_kind() {
        let tags: Vec<u8> = [0x30ce_1b2e_u32, 0x42d0_3bde, 0x995f_2f8d, INTERACTION_TAG].iter().flat_map(|t| t.to_le_bytes()).collect();
        assert_eq!(interaction_tag(&tags), Some(0x995f_2f8d));
        assert_eq!(interaction_tag(&tags[..8]), None);
    }
}
