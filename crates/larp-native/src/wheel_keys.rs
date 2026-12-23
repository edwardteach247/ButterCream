//! The number keys: each place of the weapon wheel on a key of its own (`WeaponSlot1` to
//! `WeaponSlot8` in the bindings file), without opening the wheel.
//!
//! The title has actions for this on PC (`INPUT_SELECT_WEAPON_*`) but no control for them, so the
//! player's carried weapons are read from the inventory and the title's own equip function is
//! called. How to find and call it is from truekeys (GPL-3.0, research by Night6767).
//!
//! - `0x5332f0 (equipped, &guid, slot, &options)`: `equipped` is the player's component 0x19
//!   + 0x10, slot 0 the right hand.
//! - Component 0x26 `+0x18` is the inventory: `+8` its id, `+0x10` a hash table (`+0x60` groups,
//!   `+0x68` their array, 0x190 bytes each: 16 control bytes, then `{guid lo, guid hi, item}`).
//! - An item: `+0x20` guid, `+0x40` the kind of place it is in, `+0x50` which place (2 and 3 the
//!   holsters, 4 and 5 the back), `+0x58` the id of the inventory that carries it (both characters'
//!   items, and what is in a trunk, are in the one table), `+0x78` -> `+0x28` -> `+0x10` the
//!   weapon's info (`+0x20` its name's hash, `+0x30` 1 melee, 2 sidearm, 3 long gun, 0 others).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::native_input::{BASE, copy, driving_or_aiming, our_window_in_front, rd_u32, rd_u64, vk_down};
use crate::native_live::{self, ITEMS};

const EQUIP: usize = 0x53_32f0;
const EQUIP_ENTRY: [u8; 7] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53];
const LOCAL_PLAYER: u64 = 0xab5_6e38;
const COMPONENT_TABLE: u64 = 0xabb_eed8;
const COMPONENT_STRIDE: u64 = 0xabb_eecc;
const COMPONENT_POOLS: u64 = 0xabb_eee8;

/// Places of an item (`+0x40`).
const CARRIED: u32 = 0x7a78_c04d;
const THROWN: u32 = 0x1d27_57a5;
const TOOL: u32 = 0xc4de_1c03;

const UNARMED: u32 = 0xa271_9263;
/// The tools' key goes through these, in this order: binoculars, flashlight, fishing rod.
const TOOLS: [u32; 3] = [BINOCULARS, FLASHLIGHT, 0x6260_cdb7];
const BINOCULARS: u32 = 0x316c_3f7e;
const FLASHLIGHT: u32 = 0x44e7_75a3;
/// `WeaponFlashlight`'s place among the keys.
const FLASHLIGHT_KEY: usize = 10;
const GRENADE: u32 = 0x34c0_6751;

type Guid = (u64, u64);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Item {
    guid: Guid,
    kind: u32,
    /// The holster or back place it is in; none while it is in the hand.
    place: u32,
    weapon: u32,
    class: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Pick {
    Unarmed,
    Item(Guid),
}

/// What the keys last stood for. A gun in the hand has no place of its own, so its key is remembered.
#[derive(Debug, PartialEq)]
struct Memory {
    /// The inventory this is about: another character's is another memory.
    inventory: u32,
    /// The guns of keys 1 to 4.
    guns: [Option<Guid>; 4],
    thrown: Option<Guid>,
    melee: Option<Guid>,
    tool: Option<Guid>,
    /// By the keys for both sidearms and both long guns.
    paired: [Option<Guid>; 2],
}

impl Memory {
    const fn new(inventory: u32) -> Self {
        Self { inventory, guns: [None; 4], thrown: None, melee: None, tool: None, paired: [None; 2] }
    }

    /// The guns on keys 1 to 4: by their places, else as they last were, else whatever is left.
    fn place_guns(&mut self, items: &[Item]) {
        let guns = |key: usize| items.iter().filter(move |i| i.kind == CARRIED && i.class == if key < 2 { 2 } else { 3 });
        let was = self.guns;
        let now: [Option<Guid>; 4] = std::array::from_fn(|key| guns(key).find(|i| i.place == key as u32 + 2).map(|i| i.guid));
        self.guns = now;
        for key in 0..4 {
            if self.guns[key].is_none() {
                let free = |guid: &Guid, taken: &[Option<Guid>; 4]| !taken.contains(&Some(*guid));
                self.guns[key] = was[key]
                    .filter(|g| free(g, &self.guns) && guns(key).any(|i| i.guid == *g))
                    .or_else(|| guns(key).map(|i| i.guid).find(|g| free(g, &self.guns) && free(g, &was)));
            }
        }
    }

    /// What key `key` (0 to 7, 8 for both sidearms, 9 for both long guns, 10 for the flashlight) takes; `None`: nothing to
    /// do. A gun's own key puts that gun away again; the others go through all they have.
    fn pick(&mut self, key: usize, items: &[Item], hand: Option<Guid>) -> Option<Pick> {
        self.place_guns(items);
        let all = |want: &dyn Fn(&Item) -> bool| {
            let mut found: Vec<&Item> = items.iter().filter(|i| want(i)).collect();
            found.sort_by_key(|i| (i.weapon != GRENADE, i.weapon, i.guid));
            found.into_iter().map(|i| i.guid).collect::<Vec<_>>()
        };
        let guid = match key {
            0..=3 => {
                if hand.is_some() && self.guns[key] == hand {
                    return Some(Pick::Unarmed);
                }
                self.guns[key]
            }
            4 => return round(&all(&|i| i.kind == THROWN), hand, &mut self.thrown),
            5 => return round(&all(&|i| i.kind == CARRIED && i.class == 1), hand, &mut self.melee),
            6 => {
                // The rod is carried as a weapon is, the other two as tools.
                let tools: Vec<Guid> = TOOLS.iter().flat_map(|tool| all(&|i| i.kind != THROWN && i.weapon == *tool)).collect();
                return round(&tools, hand, &mut self.tool);
            }
            7 => return hand.map(|_| Pick::Unarmed),
            FLASHLIGHT_KEY => {
                let light: Vec<Guid> = all(&|i| i.kind != THROWN && i.weapon == FLASHLIGHT).into_iter().take(1).collect();
                return round(&light, hand, &mut self.tool);
            }
            _ => {
                let pair = usize::from(key == 9);
                let guns: Vec<Guid> = self.guns[pair * 2..pair * 2 + 2].iter().flatten().copied().collect();
                return round(&guns, hand, &mut self.paired[pair]);
            }
        };
        guid.filter(|g| hand != Some(*g)).map(Pick::Item)
    }
}

/// A press of a key with several things on it: the next one. A thing alone on its key goes away again.
fn round(all: &[Guid], hand: Option<Guid>, last: &mut Option<Guid>) -> Option<Pick> {
    if hand.is_some() && all.len() == 1 && all.first().copied() == hand {
        return Some(Pick::Unarmed);
    }
    *last = next(all, hand, *last);
    last.map(Pick::Item)
}

/// Of several on one key: the one after the one in the hand, else the last taken, else the first.
fn next(all: &[Guid], hand: Option<Guid>, last: Option<Guid>) -> Option<Guid> {
    let at = |guid: Option<Guid>| all.iter().position(|g| Some(*g) == guid);
    match at(hand) {
        Some(n) => all.get((n + 1) % all.len()),
        None => all.get(at(last).unwrap_or(0)),
    }
    .copied()
}

fn u64_at(at: u64) -> Option<u64> {
    copy(at, 8).map(|b| rd_u64(&b, 0))
}

fn u32_at(at: u64) -> Option<u32> {
    copy(at, 4).map(|b| rd_u32(&b, 0))
}

/// The id of the player's inventory, and the player's ped.
pub fn player(base: u64) -> Option<(u32, u64)> {
    let inventory = u64_at(component(base, 0x26)? + 0x18)?;
    Some((u32_at(inventory + 8)?, u64_at(base + LOCAL_PLAYER)?))
}

/// The player's component `index`, as the title finds it: the ped's id, its row in the component
/// table, the component's pool.
fn component(base: u64, index: u64) -> Option<u64> {
    let ped = u64_at(base + LOCAL_PLAYER)?;
    let id = u64::from(u32_at(ped + 0x9c)?);
    if id & 0x3e_0000 != 0x6_0000 {
        return None;
    }
    let (table, stride) = (u64_at(base + COMPONENT_TABLE)?, u64::from(u32_at(base + COMPONENT_STRIDE)?));
    let row = copy(table + ((id & 0x1_ffff) * stride + index) * 2, 2)?;
    let row = u16::from_le_bytes([row[0], row[1]]);
    if row == u16::MAX {
        return None;
    }
    let pool = copy(u64_at(base + COMPONENT_POOLS)? + index * 16, 16)?;
    let (start, size) = (rd_u64(&pool, 0), rd_u64(&pool, 8));
    (start != 0 && size != 0 && size < 0x10_0000).then_some(start + u64::from(row) * size)
}

/// The item in the player's right hand: the first of the six 0x28-byte records of what is equipped.
fn in_hand(equipped: u64) -> Option<Guid> {
    let guid = copy(u64_at(u64_at(equipped + 0x10)? + 0x88 + 8)?, 16)?;
    Some((rd_u64(&guid, 0), rd_u64(&guid, 8))).filter(|g| *g != (0, 0))
}

/// Every item in the table, the first 0x80 bytes of each, and the id of the player's inventory.
pub fn records(base: u64) -> Option<(u32, Vec<Vec<u8>>)> {
    const GROUP: usize = 0x190;
    let inventory = u64_at(component(base, 0x26)? + 0x18)?;
    let head = copy(inventory, 0x18)?;
    let (id, table) = (rd_u32(&head, 8), rd_u64(&head, 0x10));
    let table = copy(table + 0x60, 16)?;
    let (groups, at) = (rd_u32(&table, 0) as usize, rd_u64(&table, 8));
    if !(1..=1024).contains(&groups) {
        return None;
    }
    let raw = copy(at, groups * GROUP)?;
    let mut out = Vec::new();
    for group in raw.chunks_exact(GROUP) {
        for n in (0..16).filter(|n| group[*n] & 0x80 == 0) {
            out.extend(copy(rd_u64(group, 0x10 + n * 0x18 + 0x10), 0x80));
        }
    }
    Some((id, out))
}

/// The weapons and tools the player carries, and the id of the inventory.
fn carried(base: u64) -> Option<(u32, Vec<Item>)> {
    let (id, records) = records(base)?;
    let mut out = Vec::new();
    for item in records {
        let kind = rd_u32(&item, 0x40);
        if ![CARRIED, THROWN, TOOL].contains(&kind) || rd_u32(&item, 0x58) != id {
            continue;
        }
        let info = u64_at(rd_u64(&item, 0x78) + 0x28).and_then(|d| u64_at(d + 0x10)).and_then(|i| copy(i, 0x34));
        let Some(info) = info else { continue };
        out.push(Item {
            guid: (rd_u64(&item, 0x20), rd_u64(&item, 0x28)),
            kind,
            place: rd_u32(&item, 0x50),
            weapon: rd_u32(&info, 0x20),
            class: rd_u32(&info, 0x30),
        });
    }
    Some((id, out))
}

/// Puts `pick` in the player's right hand with the title's own equip function, as its wheel does.
/// The title's update thread only.
fn equip(base: usize, equipped: u64, pick: Pick) -> u32 {
    #[repr(C, align(32))]
    struct Options([u8; 64]);
    #[repr(C, align(16))]
    struct Id([u64; 2]);
    let mut options = Options([0; 64]);
    options.0[..8].copy_from_slice(&0x3_0000_0002_u64.to_le_bytes());
    options.0[0xd..0xf].copy_from_slice(&0x0101_u16.to_le_bytes());
    let id = match pick {
        Pick::Item((lo, hi)) => Id([lo, hi]),
        Pick::Unarmed => {
            options.0[0x20..0x24].copy_from_slice(&UNARMED.to_le_bytes());
            Id([0, 0])
        }
    };
    // SAFETY: this build's function (its first bytes were compared in `install`), on its own thread, with the
    // player's component and the guid of an item the player carries now.
    unsafe {
        let call: unsafe extern "win64" fn(u64, *const Id, u32, *const Options) -> u32 = std::mem::transmute(base + EQUIP);
        call(equipped + 0x10, &id, 0, &options)
    }
}

/// The title has the function this calls.
static READY: AtomicBool = AtomicBool::new(false);
/// The weapon wheel may be opened now: its action is on (not in a cutscene, a minigame, under water).
static ALLOWED: AtomicBool = AtomicBool::new(false);

pub fn set_allowed(on: bool) {
    ALLOWED.store(on, Ordering::Relaxed);
}

/// Compares the equip function's first bytes before anything calls it.
pub fn install(base: usize) {
    crate::item_use::install(base);
    let fits = copy((base + EQUIP) as u64, EQUIP_ENTRY.len()).is_some_and(|b| b == EQUIP_ENTRY);
    READY.store(fits, Ordering::Relaxed);
    if !fits {
        tracing::warn!("native input: the title's equip function is not the expected one; no weapon keys");
    }
}

/// The binoculars are in the player's hand.
static BINOCULARS_HELD: AtomicBool = AtomicBool::new(false);

pub fn binoculars_held() -> bool {
    BINOCULARS_HELD.load(Ordering::Relaxed)
}

/// What is in the hand, looked up in the inventory only when it changes. An item not found there is looked up again
/// for a few frames (it may still be on its way into the table), then taken as something else.
#[derive(Debug, Default)]
struct Hand {
    item: Option<Guid>,
    binoculars: bool,
    tries: u8,
}

impl Hand {
    const TRIES: u8 = 30;

    /// Whether `item` is the binoculars; `weapon` finds an item's weapon, `None` when it is not there.
    fn is_binoculars(&mut self, item: Option<Guid>, weapon: impl FnOnce(Guid) -> Option<u32>) -> bool {
        if item != self.item {
            *self = Self { item, binoculars: false, tries: Self::TRIES };
        }
        if let Some(guid) = item && self.tries > 0 {
            self.tries -= 1;
            if let Some(weapon) = weapon(guid) {
                self.binoculars = weapon == BINOCULARS;
                self.tries = 0;
            }
        }
        self.binoculars
    }
}

/// Each frame, before the keys are fed: whether the binoculars are in the hand.
fn follow_hand() {
    static HAND: Mutex<Hand> = Mutex::new(Hand { item: None, binoculars: false, tries: 0 });
    if !READY.load(Ordering::Relaxed) {
        return;
    }
    let base = BASE.load(Ordering::Relaxed) as u64;
    let item = component(base, 0x19).and_then(in_hand);
    let held = HAND.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_binoculars(item, |guid| carried(base)?.1.iter().find(|i| i.guid == guid).map(|i| i.weapon));
    if BINOCULARS_HELD.swap(held, Ordering::Relaxed) != held {
        tracing::info!(on = held, "native input: binoculars in hand (the aim key does not also lock on to talk)");
    }
}

/// Each frame: a press of a slot's key takes what is in that place of the wheel.
pub fn step() {
    static WAS: Mutex<[bool; 11]> = Mutex::new([false; 11]);
    static MEMORY: Mutex<Memory> = Mutex::new(Memory::new(0));
    static ITEMS_WERE: Mutex<[bool; ITEMS.len()]> = Mutex::new([false; ITEMS.len()]);
    let front = our_window_in_front();
    let (down, items) = native_live::read(|live| {
        let held = |keys: &Vec<u32>| front && keys.iter().any(|&vk| vk_down(vk));
        (std::array::from_fn::<bool, 11, _>(|n| held(&live.slots[n])), std::array::from_fn::<bool, { ITEMS.len() }, _>(|n| held(&live.items[n])))
    });
    let was = std::mem::replace(&mut *WAS.lock().unwrap_or_else(std::sync::PoisonError::into_inner), down);
    let items_were = std::mem::replace(&mut *ITEMS_WERE.lock().unwrap_or_else(std::sync::PoisonError::into_inner), items);
    crate::item_use::follow_wheel();
    follow_hand();
    let play = larp_hle::native::mouse_captured() && !larp_hle::native::wheel_shown();
    if !play || !ALLOWED.load(Ordering::Relaxed) || !READY.load(Ordering::Relaxed) {
        return;
    }
    if let Some(n) = (0..ITEMS.len()).find(|&n| items[n] && !items_were[n]) {
        match ITEMS[n] {
            "ItemSmoke" => crate::item_use::smoke(),
            "ItemPills" => crate::item_use::consume("pills", crate::item_use::PILLS),
            "ItemAdrenaline" => crate::item_use::consume("adrenaline", crate::item_use::ADRENALINE),
            "ItemBag" => crate::item_use::drop_bag(),
            item => crate::wardrobe::press(item),
        }
    }
    let pressed = |n: &usize| down[*n] && !was[*n] && (*n != FLASHLIGHT_KEY || !driving_or_aiming());
    let Some(key) = (0..down.len()).find(pressed) else { return };
    let base = BASE.load(Ordering::Relaxed);
    let (Some(equipped), Some((id, carried))) = (component(base as u64, 0x19), carried(base as u64)) else { return };
    let hand = in_hand(equipped);
    let mut memory = MEMORY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if memory.inventory != id {
        *memory = Memory::new(id);
    }
    let pick = memory.pick(key, &carried, hand);
    let said = pick.map(|pick| equip(base, equipped, pick));
    tracing::info!(key = key + 1, ?hand, ?pick, ?said, carried = carried.len(), "native input: weapon key");
}

#[cfg(test)]
mod tests {
    use super::{BINOCULARS, CARRIED, FLASHLIGHT, GRENADE, Guid, Hand, Item, Memory, Pick, THROWN, TOOL, TOOLS};

    #[test]
    fn the_binoculars_are_known_in_the_hand() {
        let mut hand = Hand::default();
        assert!(!hand.is_binoculars(None, |_| unreachable!()));
        // Not in the table yet, then there; after that it is not looked up again.
        assert!(!hand.is_binoculars(Some(id(1)), |_| None));
        assert!(hand.is_binoculars(Some(id(1)), |_| Some(BINOCULARS)));
        assert!(hand.is_binoculars(Some(id(1)), |_| unreachable!()));
        assert!(!hand.is_binoculars(Some(id(2)), |_| Some(FLASHLIGHT)));
        assert!(!hand.is_binoculars(None, |_| unreachable!()));
        // Something that is never in the table is given up on.
        for _ in 0..Hand::TRIES {
            assert!(!hand.is_binoculars(Some(id(3)), |_| None));
        }
        assert!(!hand.is_binoculars(Some(id(3)), |_| unreachable!()));
    }

    const NOWHERE: u32 = u32::MAX;

    fn item(guid: u64, kind: u32, place: u32, class: u32) -> Item {
        Item { guid: (1, guid), kind, place, weapon: guid as u32, class }
    }

    const fn id(guid: u64) -> Guid {
        (1, guid)
    }

    fn took(guid: u64) -> Option<Pick> {
        Some(Pick::Item(id(guid)))
    }

    #[test]
    fn a_gun_keeps_its_key_while_it_is_in_the_hand() {
        let mut memory = Memory::new(1);
        let stowed = [item(10, CARRIED, 2, 2), item(11, CARRIED, 3, 2), item(20, CARRIED, 4, 3)];
        assert_eq!(memory.pick(0, &stowed, None), took(10));
        // The first is drawn: it has no place now.
        let drawn = [item(10, CARRIED, NOWHERE, 2), stowed[1], stowed[2]];
        assert_eq!(memory.pick(0, &drawn, Some(id(10))), Some(Pick::Unarmed), "put away");
        assert_eq!(memory.pick(1, &drawn, Some(id(10))), took(11));
        assert_eq!(memory.pick(2, &drawn, Some(id(10))), took(20));
        assert_eq!(memory.pick(3, &drawn, Some(id(10))), None, "no second long gun");
        assert_eq!(memory.guns, [Some(id(10)), Some(id(11)), Some(id(20)), None]);
    }

    #[test]
    fn one_key_goes_between_two_guns() {
        let mut memory = Memory::new(1);
        let guns = [item(10, CARRIED, 2, 2), item(11, CARRIED, 3, 2), item(20, CARRIED, 4, 3)];
        assert_eq!(memory.pick(8, &guns, None), took(10));
        assert_eq!(memory.pick(8, &guns, Some(id(10))), took(11));
        assert_eq!(memory.pick(8, &guns, Some(id(20))), took(11), "the last one taken");
        assert_eq!(memory.pick(8, &guns, Some(id(11))), took(10));
        assert_eq!(memory.pick(9, &guns, Some(id(10))), took(20));
        assert_eq!(memory.pick(9, &guns, Some(id(20))), Some(Pick::Unarmed), "the only one, put away");
        assert_eq!(memory.pick(8, &guns[2..], None), None, "no sidearm");
    }

    #[test]
    fn a_gun_drawn_before_any_key_still_finds_the_free_one() {
        let mut memory = Memory::new(1);
        let items = [item(11, CARRIED, NOWHERE, 2), item(10, CARRIED, 2, 2)];
        assert_eq!(memory.pick(1, &items, None), took(11));
        assert_eq!(memory.pick(0, &items, Some(id(11))), took(10));
    }

    #[test]
    fn a_gun_that_is_gone_is_forgotten() {
        let mut memory = Memory::new(1);
        memory.pick(0, &[item(10, CARRIED, 2, 2)], None);
        assert_eq!(memory.pick(0, &[], None), None);
        assert_eq!(memory.pick(0, &[item(12, CARRIED, 2, 2)], None), took(12));
    }

    #[test]
    fn the_grenades_go_round() {
        let mut memory = Memory::new(1);
        let grenade = Item { weapon: GRENADE, ..item(30, THROWN, NOWHERE, 0) };
        let items = [item(31, THROWN, NOWHERE, 0), grenade];
        assert_eq!(memory.pick(4, &items, None), took(30));
        assert_eq!(memory.pick(4, &items, Some(id(30))), took(31));
        assert_eq!(memory.pick(4, &items, None), took(31), "the last one taken");
        assert_eq!(memory.pick(4, &items, Some(id(31))), took(30), "and the first again");
        assert_eq!(memory.pick(4, &items[1..], Some(id(30))), Some(Pick::Unarmed), "the only one, put away");
    }

    #[test]
    fn the_knife_goes_away_again_and_the_tools_go_round() {
        let mut memory = Memory::new(1);
        let tool = |guid, kind, which: usize| Item { weapon: TOOLS[which], ..item(guid, kind, NOWHERE, 0) };
        // The rod is carried as a weapon is, and is no melee weapon; the last is some other tool.
        let items = [tool(5, CARRIED, 2), item(6, CARRIED, NOWHERE, 1), tool(41, TOOL, 1), tool(40, TOOL, 0), item(42, TOOL, NOWHERE, 0)];
        assert_eq!(memory.pick(5, &items, None), took(6));
        assert_eq!(memory.pick(5, &items, Some(id(6))), Some(Pick::Unarmed), "the only one, put away");
        assert_eq!(memory.pick(5, &items, None), took(6));
        assert_eq!(memory.pick(6, &items, None), took(40), "binoculars");
        assert_eq!(memory.pick(6, &items, Some(id(40))), took(41), "flashlight");
        assert_eq!(memory.pick(6, &items, Some(id(41))), took(5), "fishing rod");
        assert_eq!(memory.pick(6, &items, Some(id(5))), took(40), "and the first again");
        assert_eq!(memory.pick(6, &items, None), took(40), "the last one taken");
        assert_eq!(memory.pick(6, &items[..2], Some(id(6))), took(5), "only a rod");
        assert_eq!(memory.pick(6, &items[1..2], None), None, "no tools");
        assert_eq!(memory.pick(7, &items, Some(id(40))), Some(Pick::Unarmed));
        assert_eq!(memory.pick(7, &items, None), None);
        // The flashlight's own key, whatever else is carried.
        assert_eq!(memory.pick(10, &items, None), took(41));
        assert_eq!(memory.pick(10, &items, Some(id(40))), took(41));
        assert_eq!(memory.pick(10, &items, Some(id(41))), Some(Pick::Unarmed), "put away");
        assert_eq!(memory.pick(10, &items[..2], None), None, "no flashlight");
    }
}
