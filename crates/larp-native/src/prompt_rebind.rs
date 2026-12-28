//! Prompts of actions rebound by name (`INPUT_DIVE = none, Ctrl`): they show
//! the action's own key.
//!
//! The title keeps actions in its prompts, not buttons. To draw one it walks
//! the sources of the action's first mapping (`0x1b4e4a0`, build 1.0.2.1) and
//! gets an icon for each pad source; keys have none. So an action moved off
//! its button still shows the button's icon, which the key caps draw as the
//! button's key. After that walk, for a mapping native input gave an action's
//! own key, the icon is swapped for one whose cap shows that key (every key
//! has an icon added to the movie, `larp_game::prompts::icon_for_key`). Other actions of the same button keep theirs.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, PoisonError};

/// The walk of a mapping's sources: `rcx` = source set `{cap, count, ptr}` of
/// 12-byte entries, `rdx` = icon list, `r8b` = flag; returns the list's count.
const WALK: usize = 0x01b4_e4a0;
/// `push r15; push r14; push r13`.
const WALK_ENTRY: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
/// The icon list: up to 6 `i32` icon numbers, their count at `+0x18`.
const LIST_ROOM: i32 = 6;
const LIST_COUNT: usize = 0x18;
const MOST_ENTRIES: usize = 32;
/// The most source sets remembered; the game makes new ones as contexts load.
const MOST_SETS: usize = 4096;

type Walk = unsafe extern "win64" fn(usize, usize, usize) -> usize;
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// A rebound action's mapping.
#[derive(Clone)]
struct Rebound {
    /// The source its own keys are fed as.
    own: u32,
    /// The action's name hash.
    hash: u32,
    action: String,
    /// The controller button whose line's keys work the action, when the game's preset put it on another
    /// ([`crate::presets`]); 0: none.
    button: u32,
}

/// By the address of the mapping's source set.
static SETS: LazyLock<Mutex<HashMap<u64, Rebound>>> = LazyLock::new(Mutex::default);

/// Native input gave the mapping whose source set is at `set` the keys of the
/// action `hash`, fed as source `own`.
pub fn note(set: u64, own: u32, hash: u32, action: &str) {
    note_button(set, own, hash, action, 0);
}

/// [`note`], for an action the game's preset moved off `button`, whose line's keys it takes, fed as source `own`.
pub fn note_button(set: u64, own: u32, hash: u32, action: &str, button: u32) {
    let mut sets = SETS.lock().unwrap_or_else(PoisonError::into_inner);
    if sets.len() >= MOST_SETS {
        sets.clear();
    }
    sets.insert(
        set,
        Rebound {
            own,
            hash,
            action: action.to_owned(),
            button,
        },
    );
}

/// The actions on in the prying minigame at the story's start (live, 2026-12-17): a set
/// of plain minigame actions (`INPUT_MINIGAME_MOVE_LR` / `_UD`, `_ROTATE_LEFT_STICK_X` / `_Y` among them), none of
/// them a gym's. Its "PULL" needs
/// both triggers held, so its line keeps both pictures, unlike the gym's ([`gym_prompt`]).
pub const PRYING: [u32; 10] = [
    0xb671_62ed, 0x5909_b64b, 0x1788_c283, 0x226e_b1ef, 0x597c_337f, 0x5b52_aeaf, 0xa590_4329, 0xb291_5fe0, 0xf431_d57a, 0xf978_1997,
];

/// The source sets of [`PRYING`]'s right trigger, as the last mapping scan saw them.
static PRYING_SETS: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(Mutex::default);

pub fn note_prying(sets: HashSet<u64>) {
    *PRYING_SETS.lock().unwrap_or_else(PoisonError::into_inner) = sets;
}

/// Whether the source set at `set` is the prying minigame's.
fn prying(set: usize) -> bool {
    static SAID: std::sync::Once = std::sync::Once::new();
    let is = PRYING_SETS.lock().unwrap_or_else(PoisonError::into_inner).contains(&(set as u64));
    if is {
        SAID.call_once(|| tracing::info!("native input: pull prompt shows both buttons"));
    }
    is
}

/// The key the action's prompts show now, if its own.
fn own_key(rebound: &Rebound) -> Option<u8> {
    crate::native_live::read(|live| {
        if let Some(key) = crate::native_input::table_camera_key(live, rebound.hash) {
            return u8::try_from(key).ok();
        }
        if let Some(key) = crate::vehicle_menu::prompt_key(live, rebound.hash) {
            return u8::try_from(key).ok();
        }
        // In a shop's mirror the right mouse zooms: back shows its button's key.
        if crate::native_input::is_menu_back(rebound.hash) && crate::native_input::shop_mirror() {
            return None;
        }
        // Moved by the preset, with no line of its own: its Default button's key.
        if rebound.button != 0 && !live.actions.contains_key(&rebound.hash) {
            return live.buttons.get(&rebound.button).and_then(|keys| keys.first()).and_then(|&k| u8::try_from(k).ok());
        }
        let action = live.actions.get(&rebound.hash)?;
        let key = *action.keys.first()?;
        shows_own_key(&rebound.action, action.blocked).then_some(key as u8)
    })
}

/// Whether the prompts of the action named `action` show its own key:
/// when its line took the button's keys away (`blocked`), and, for the
/// others, outside the menus, whose prompts keep the button's key.
fn shows_own_key(action: &str, blocked: bool) -> bool {
    blocked || !(action.starts_with("INPUT_FRONTEND_") || action.starts_with("INPUT_CURSOR_"))
}

static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Places the walk's detour. Before the title runs. Idempotent across repeat calls.
pub fn install(base: usize) {
    if !crate::claim_install_once(&INSTALLED) {
        return;
    }
    let sticks: Pair = pair;
    // SAFETY: as below, with `pair`.
    if let Err(e) = unsafe { larp_loader::detour(base + PAIR, &PAIR_ENTRY, &[], sticks as usize, &PAIR_ORIGINAL) } {
        tracing::warn!(error = %e, "native input: prompts of whole sticks stay blank");
    }
    let hook: Walk = walk;
    // SAFETY: this build (native input checks its hash), no title thread runs
    // yet, three whole pushes, and `walk` has the function's signature.
    match unsafe { larp_loader::detour(base + WALK, &WALK_ENTRY, &[], hook as usize, &ORIGINAL) } {
        Ok(()) => tracing::info!("native input: prompts of rebound actions show their own key"),
        Err(e) => {
            tracing::warn!(error = %e, "native input: prompts of rebound actions keep the button's key")
        }
    }
}

/// The one picture of two actions' sources (each action's first and second): a whole stick for its two axes.
/// It knows only the pad's own stick sources, so the line of two stick actions and meditation's marks were blank.
const PAIR: usize = 0x022d_70d0;
/// `push rsi; push rdi; push rbx; sub rsp, 20h`.
const PAIR_ENTRY: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20];
type Pair = unsafe extern "win64" fn(u32, u32, u32, u32) -> i32;
static PAIR_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn pair(first: u32, first_second: u32, other: u32, other_second: u32) -> i32 {
    // SAFETY: the detour stored the original before it could be reached.
    let original: Pair = unsafe { std::mem::transmute(PAIR_ORIGINAL.load(Ordering::Acquire)) };
    let pad = crate::native_input::pictured_stick;
    if crate::native_input::dial_axis(first).is_some() && crate::native_input::dial_axis(other).is_some() {
        // SAFETY: as below, the left stick's own two sources.
        return unsafe { original(0x3010, first_second, 0x3011, other_second) };
    }
    // SAFETY: four numbers, as the title passes.
    unsafe { original(pad(first), first_second, pad(other), other_second) }
}

unsafe extern "win64" fn walk(sources: usize, list: usize, flag: usize) -> usize {
    // SAFETY: the detour stored the original before it could be reached.
    let original: Walk = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    // SAFETY: the title's icon list, which the original reads the same way.
    let count = || unsafe { ((list + LIST_COUNT) as *const i32).read() };
    let before = count();
    let rebound = SETS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&(sources as u64))
        .cloned();
    let caps = larp_game::prompts::hook::showing_key_caps();
    // A set with no source the title has a picture for is walked as the pad's (`109-jf 1dd0312` +
    // `1220ac5`). In key caps a button of it with no key to show stays blank rather than showing a
    // wrong default cap (such as left mouse for the grab).
    let pictured = pad_entries(&set_entries(sources), |source| {
        let stick = crate::native_input::pictured_stick(source);
        if stick != source {
            stick
        } else {
            match rebound.as_ref() {
                Some(r) if r.own == source && r.button != 0 => r.button,
                _ => source,
            }
        }
    })
    .filter(|entries| {
        let has_key_icon = rebound
            .as_ref()
            .filter(|r| holds(sources, r.own))
            .and_then(own_key)
            .is_some_and(|key| larp_game::prompts::icon_for_key(key).is_some());
        allow_pad_walk(caps, entries, has_key_icon)
    });
    let as_pad = pictured.as_ref().map(|entries| SourceSet {
        cap: entries.len() as u32,
        count: entries.len() as u32,
        entries: entries.as_ptr(),
    });
    static PAD_SAID: std::sync::Once = std::sync::Once::new();
    if as_pad.is_some() {
        PAD_SAID.call_once(|| tracing::info!("native input: prompts on our sources alone are pictured as the pad's"));
    }
    let walked = as_pad.as_ref().map_or(sources, |set| std::ptr::from_ref(set) as usize);
    // SAFETY: the title's own arguments, or a copy of its set that outlives the call; the walk
    // only reads the set's count and entries and keeps neither.
    let result = unsafe { original(walked, list, flag) };
    // SAFETY: the list the original has just filled; 6 numbers precede the count.
    let icons = unsafe { &mut *(list as *mut [i32; LIST_ROOM as usize]) };
    let after = count();
    // A turned left stick: once for its two axes, the whole stick's picture (in key caps, the hook shows it as the
    // mouse while the mouse turns it).
    if (0..LIST_ROOM).contains(&after) && turns(sources) {
        let icon = 17;
        if icons[..after as usize].contains(&icon) {
            return result;
        }
        icons[after as usize] = icon;
        // SAFETY: as above.
        unsafe { ((list + LIST_COUNT) as *mut i32).write(after + 1) };
        return (after + 1) as usize;
    }
    // Pool's stick actions (placing the ball, pulling the cue back): a picture of the keys.
    if caps && let Some(icon) = pool_stick_icon(sources) && (0..LIST_ROOM).contains(&after) && !added(icons, before, after).is_some_and(|a| a.contains(&icon)) {
        icons[after as usize] = icon;
        // SAFETY: as above.
        unsafe { ((list + LIST_COUNT) as *mut i32).write(after + 1) };
        return (after + 1) as usize;
    }
    // An "Axis" line's own two keys (e.g. excavator/bulldozer arm, `109-jf d430ca8`): the stick's
    // picture would be the movement keys, and the title has none for our source.
    if caps && let Some(keys) = axis_icons(sources) && let Some(new_count) = in_place(icons, before, after, &keys) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!("native input: prompts of an axis show its own two keys"));
        // SAFETY: as above.
        unsafe { ((list + LIST_COUNT) as *mut i32).write(new_count) };
        return new_count as usize;
    }
    // The address may since hold another set.
    let own = rebound
        .filter(|r| holds(sources, r.own))
        .and_then(|r| own_key(&r))
        .or_else(|| crate::native_input::camera_menu_key().filter(|_| holds(sources, crate::native_live::MENU_SOURCE)));
    let Some(key) = own else {
        if caps {
            moved_buttons(icons, before, after);
            if larp_hle::native::game_menu() && larp_hle::mouselook::menu_or_paused() != Some("shop_menu") {
                zoom_prompt(icons, after);
                return result;
            }
            // The gym's set: its line shows LT's and RT's caps for one thing (LIFT / LOWER, either): the right mouse is the
            // set, the left one does nothing. The line is drawn when the equipment opens, before the set's actions are seen on.
            if holds(sources, 0x300c) && !crate::native_input::script_menu() && !prying(sources) {
                // SAFETY: as above.
                return gym_prompt(icons, before, after, unsafe { &mut *((list + LIST_COUNT) as *mut i32) }).unwrap_or(result);
            }
        }
        return result;
    };
    let icon = larp_game::prompts::icon_for_key(key);
    let (true, Some(icon)) = (caps, icon) else {
        return result;
    };
    match swap(icons, before, after, icon as i32) {
        Some(new_count) => {
            // SAFETY: as above.
            unsafe { ((list + LIST_COUNT) as *mut i32).write(new_count) };
            new_count as usize
        }
        None => result,
    }
}

/// Whether the set at `set` holds an axis of a minigame's turned stick, which the title has no picture for.
fn turns(set: usize) -> bool {
    set_sources(set).into_iter().any(|s| crate::native_input::dial_axis(s).is_some())
}

const AXIS_BASE: u32 = 0x2020;
const AXIS_MAX: usize = 32;
const POOL_AXES: [&str; 3] = [
    "INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_LR",
    "INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_UD",
    "INPUT_MINIGAME_POOL_SHOOT_UD",
];
const DIAL_AXES: [&str; 2] = ["INPUT_MINIGAME_MOVE_LR", "INPUT_MINIGAME_MOVE_UD"];

/// Mirrors `native_input::axis_bindings` indexing (`AXIS_BASE + n`, max `AXIS_MAX`) for
/// 2-key `Axis` prompt lookup without modifying `native_input.rs`.
fn axis_source_map_from_text(text: &str, hash_of: impl Fn(&str) -> u32) -> Vec<(u32, u32)> {
    let mut hashes: Vec<u32> = Vec::new();
    for line in text.lines() {
        let line = line.split(['#', ';']).next().unwrap_or("").trim();
        let Some((name, _)) = line.split_once('=') else { continue };
        let mut words = name.split_whitespace();
        let (Some(kw), Some(action), None) = (words.next(), words.next(), words.next()) else { continue };
        if !kw.eq_ignore_ascii_case("AXIS") || !action.to_ascii_uppercase().starts_with("INPUT_") {
            continue;
        }
        let hash = hash_of(action);
        if hashes.len() < AXIS_MAX && !hashes.contains(&hash) {
            hashes.push(hash);
        }
    }
    for action in POOL_AXES.into_iter().chain(DIAL_AXES) {
        let hash = hash_of(action);
        if hashes.len() < AXIS_MAX && !hashes.contains(&hash) {
            hashes.push(hash);
        }
    }
    hashes.into_iter().zip(AXIS_BASE..).collect()
}

fn axis_line_map() -> &'static [(u32, u32)] {
    static MAP: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        let text = larp_hle::native::bindings_text().unwrap_or_default();
        axis_source_map_from_text(&text, crate::native_input::action_hash)
    })
}

/// The first two keys of the bindings' "Axis" line fed as `source`, minus (up / left) first.
/// Excludes pool's and the turned stick's axes, which keep their own pictures.
fn axis_line(source: u32) -> Option<[Option<u32>; 2]> {
    let (hash, _) = *axis_line_map().iter().find(|a| a.1 == source)?;
    let special = POOL_AXES
        .into_iter()
        .chain(DIAL_AXES)
        .any(|name| crate::native_input::action_hash(name) == hash);
    if special {
        return None;
    }
    crate::native_live::read(|live| {
        live.axes
            .get(&hash)
            .map(|(plus, minus)| [minus.first().copied(), plus.first().copied()])
    })
}

/// The pictures of the keys of the "Axis" line whose source the set at `set` holds.
fn axis_icons(set: usize) -> Option<Vec<i32>> {
    let keys = set_sources(set).into_iter().find_map(axis_line)?;
    let icon = |vk: u32| i32::try_from(larp_game::prompts::icon_for_key(u8::try_from(vk).ok()?)?).ok();
    Some(keys.into_iter().flatten().filter_map(icon).collect())
}

/// The picture for a set that holds one of pool's stick axes ([`crate::native_input::pool_prompt_icon`]).
fn pool_stick_icon(set: usize) -> Option<i32> {
    set_sources(set).into_iter().find_map(crate::native_input::pool_prompt_icon)
}

/// The first and second sources of the set at `set`.
fn set_sources(set: usize) -> Vec<u32> {
    // SAFETY: the set the title's walk has just read (as in [`holds`]).
    unsafe {
        let count = ((set + 4) as *const u32).read_unaligned() as usize;
        let entries = ((set + 8) as *const usize).read_unaligned();
        if count > MOST_ENTRIES || entries == 0 {
            return Vec::new();
        }
        (0..count).flat_map(|n| [(entries + n * 12) as *const u32, (entries + n * 12 + 4) as *const u32]).map(|at| at.read_unaligned()).collect()
    }
}

/// A line of both triggers in a pause menu is the zoom (the map's, photo mode's): the wheel's two keys.
fn zoom_prompt(icons: &mut [i32], after: i32) {
    let key = |vk: u32| u8::try_from(vk).ok().and_then(larp_game::prompts::icon_for_key).and_then(|i| i32::try_from(i).ok());
    let photo = |n: usize| crate::native_live::read(|live| live.photo[n].first().copied());
    let (mut closer, mut further) = (Some(0x0a), Some(0x0b));
    if !larp_hle::mouselook::map_active() {
        (closer, further) = (photo(0), photo(1));
    }
    let (Some(closer), Some(further)) = (closer.and_then(key), further.and_then(key)) else { return };
    both_triggers(icons, after, [key(0x02), key(0x01)], [closer, further]);
}

/// Both triggers' pictures among the first `count` (a button's own, or its mouse button's) become `to`.
fn both_triggers(icons: &mut [i32], count: i32, mouse: [Option<i32>; 2], to: [i32; 2]) {
    let Some(shown) = usize::try_from(count).ok().and_then(|n| icons.get_mut(..n)) else { return };
    let at = |button: i32, mouse: Option<i32>| shown.iter().position(|&i| i == button || Some(i) == mouse);
    if let (Some(left), Some(right)) = (at(35, mouse[0]), at(37, mouse[1])) {
        shown[left.min(right)] = to[0];
        shown[left.max(right)] = to[1];
    }
}

/// A gym set's trigger prompt: the right mouse (LT's key, the set) once; the attack icon (RT, the left mouse) is dropped.
fn gym_prompt(icons: &mut [i32], before: i32, after: i32, count: &mut i32) -> Option<usize> {
    const LT_ICON: i32 = 35;
    const RT_ICON: i32 = 37;
    let (from, to) = (usize::try_from(before).ok()?, usize::try_from(after).ok()?);
    let left_mouse = larp_game::prompts::icon_for_key(0x01).and_then(|i| i32::try_from(i).ok());
    // Drawn already in this list (a line of two actions, LT's first): RT's cap is dropped. Else, in a set, it becomes LT's.
    let shown = icons.get(..from)?.contains(&LT_ICON);
    let added = icons.get_mut(from..to)?;
    let at = added.iter().position(|i| *i == RT_ICON || Some(*i) == left_mouse)?;
    if shown || added.contains(&LT_ICON) {
        added.copy_within(at + 1.., at);
        *count = after - 1;
        return usize::try_from(after - 1).ok();
    }
    if crate::native_input::gym_active() {
        added[at] = LT_ICON;
    }
    None
}

/// A button rebound since the start: its picture shows the old key, so the
/// icons just added are swapped for the new key's.
fn moved_buttons(icons: &mut [i32], before: i32, after: i32) {
    let (Ok(from), Ok(to)) = (usize::try_from(before), usize::try_from(after)) else {
        return;
    };
    let Some(added) = icons.get_mut(from..to) else {
        return;
    };
    let keys = crate::native_input::camera_menu_tab_keys().unwrap_or_else(|| {
        crate::native_input::PROMPT_KEYS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    });
    for icon in added {
        if let Some(now) = u32::try_from(*icon)
            .ok()
            .and_then(|n| larp_game::prompts::moved_icon(n, &keys))
        {
            *icon = now as i32;
        }
    }
}

/// Whether the source set at `set` has `source` as a first or second source.
fn holds(set: usize, source: u32) -> bool {
    // SAFETY: the set the title's walk has just read.
    unsafe {
        let count = ((set + 4) as *const u32).read_unaligned() as usize;
        let entries = ((set + 8) as *const usize).read_unaligned();
        count <= MOST_ENTRIES
            && entries != 0
            && (0..count).any(|n| {
                let at = (entries + n * 12) as *const u32;
                at.read_unaligned() == source || at.add(1).read_unaligned() == source
            })
    }
}

/// A mapping's source set as the walk reads it: 12-byte entries of first source, second source and mode.
#[repr(C)]
struct SourceSet {
    cap: u32,
    count: u32,
    entries: *const [u32; 3],
}

/// The entries of the source set at `set`.
fn set_entries(set: usize) -> Vec<[u32; 3]> {
    if set == 0 {
        return Vec::new();
    }
    // SAFETY: the set the title is about to walk (as in [`holds`]).
    unsafe {
        let count = ((set + 4) as *const u32).read_unaligned() as usize;
        let entries = ((set + 8) as *const usize).read_unaligned();
        if count > MOST_ENTRIES || entries == 0 {
            return Vec::new();
        }
        (0..count).map(|n| ((entries + n * 12) as *const [u32; 3]).read_unaligned()).collect()
    }
}

/// `entries` with the pad's sources ours stand in for (`pad`), when none of them is the pad's.
/// `None` when the title has a picture for one already, or ours stand in for nothing.
fn pad_entries(entries: &[[u32; 3]], pad: impl Fn(u32) -> u32) -> Option<Vec<[u32; 3]>> {
    let pads = |source: u32| source & 0xf000 == 0x3000;
    if entries.iter().any(|e| pads(e[0]) || pads(e[1])) {
        return None;
    }
    let shown: Vec<_> = entries.iter().map(|e| [pad(e[0]), e[1], e[2]]).collect();
    shown.iter().any(|e| pads(e[0])).then_some(shown)
}

/// Whether a pad's button or trigger is among `entries`, not only its sticks.
fn has_button(entries: &[[u32; 3]]) -> bool {
    entries.iter().any(|e| (0x3000..0x3010).contains(&e[0]))
}

/// In key caps mode, a button/trigger set mapped back to its pad source stays blank when it has no
/// key icon to substitute, avoiding a misleading default cap such as left mouse (`109-jf 1220ac5`).
fn allow_pad_walk(caps: bool, entries: &[[u32; 3]], has_key_icon: bool) -> bool {
    !caps || !has_button(entries) || has_key_icon
}

/// The icons a walk added, when the counts are ones the list can hold.
fn added(icons: &[i32], before: i32, after: i32) -> Option<&[i32]> {
    icons.get(usize::try_from(before).ok()?..usize::try_from(after).ok()?)
}

/// Puts `shown` in place of what a walk added, less those the line has already, and returns the new count.
fn in_place(icons: &mut [i32], before: i32, after: i32, shown: &[i32]) -> Option<i32> {
    added(icons, before, after)?;
    let mut count = usize::try_from(before).ok()?;
    for &icon in shown {
        if !icons[..count].contains(&icon) && let Some(room) = icons.get_mut(count) {
            *room = icon;
            count += 1;
        }
    }
    i32::try_from(count).ok()
}

/// Makes what a walk added the one `icon`, and returns the new count; `None`
/// when it added nothing.
fn swap(icons: &mut [i32], before: i32, after: i32, icon: i32) -> Option<i32> {
    if added(icons, before, after)?.is_empty() {
        return None;
    }
    *icons.get_mut(usize::try_from(before).ok()?)? = icon;
    Some(before + 1)
}

#[cfg(test)]
mod tests {
    use super::{
        allow_pad_walk, axis_source_map_from_text, both_triggers, has_button, holds, in_place, pad_entries,
        shows_own_key, swap,
    };

    #[test]
    fn both_triggers_on_one_line_are_the_wheel_and_one_alone_stays() {
        let mut icons = [35, 37, 0, 0, 0, 0];
        both_triggers(&mut icons, 2, [None, None], [90, 91]);
        assert_eq!(&icons[..2], &[90, 91]);
        let mut icons = [30, 35, 0, 0, 0, 0];
        both_triggers(&mut icons, 2, [None, None], [90, 91]);
        assert_eq!(&icons[..2], &[30, 35]);
    }

    #[test]
    fn menu_prompts_keep_the_buttons_key_unless_it_was_taken_away() {
        assert!(shows_own_key("INPUT_DIVE", false));
        assert!(shows_own_key("INPUT_DIVE", true));
        // "INPUT_FRONTEND_ACCEPT = Mouse1, Enter": the button's keys stay, so its cap does.
        assert!(!shows_own_key("INPUT_FRONTEND_ACCEPT", false));
        assert!(!shows_own_key("INPUT_CURSOR_CANCEL", false));
        // "INPUT_FRONTEND_LB = none, Q": the tab key is the action's own.
        assert!(shows_own_key("INPUT_FRONTEND_LB", true));
    }

    #[test]
    fn only_what_the_walk_added_becomes_the_keys_icon() {
        let mut icons = [30, 36, 37, 0, 0, 0];
        assert_eq!(swap(&mut icons, 1, 3, 31), Some(2));
        assert_eq!(&icons[..2], &[30, 31]);
    }

    #[test]
    fn a_walk_that_added_nothing_or_overran_is_left_alone() {
        let mut icons = [36, 0, 0, 0, 0, 0];
        assert_eq!(swap(&mut icons, 1, 1, 31), None);
        assert_eq!(swap(&mut icons, 0, 7, 31), None);
        assert_eq!(swap(&mut icons, -1, 1, 31), None);
        assert_eq!(icons, [36, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn a_set_is_known_by_the_source_it_holds() {
        let entries: [u32; 6] = [0x300b, 0xf000, 0, 0x3006, 0x2200, 0];
        let set: [usize; 2] = [2 << 32 | 2, entries.as_ptr() as usize];
        let at = set.as_ptr() as usize;
        assert!(holds(at, 0x300b));
        assert!(holds(at, 0x2200));
        assert!(!holds(at, 0x1020));
    }

    #[test]
    fn a_set_of_our_sources_alone_is_pictured_as_the_pads() {
        let pad = |source| match source {
            0x2000 => 0x3010,
            0x2210 => 0x300c,
            other => other,
        };
        assert_eq!(pad_entries(&[[0x2000, 0xf000, 2]], pad), Some(vec![[0x3010, 0xf000, 2]]));
        assert_eq!(pad_entries(&[[0x2210, 0xf000, 0]], pad), Some(vec![[0x300c, 0xf000, 0]]));
        assert_eq!(pad_entries(&[[0x300c, 0x2210, 0]], pad), None);
        assert_eq!(pad_entries(&[[0x300c, 0xf000, 0], [0x2000, 0xf000, 0]], pad), None);
        assert_eq!(pad_entries(&[[0x2300, 0xf000, 0]], pad), None);
        assert_eq!(pad_entries(&[], pad), None);
        assert!(has_button(&[[0x300c, 0xf000, 0]]) && !has_button(&[[0x3010, 0xf000, 2]]));
        // Unbound button prompt stays blank under key caps, while sticks and pad mode keep walking.
        assert!(allow_pad_walk(false, &[[0x300c, 0xf000, 0]], false));
        assert!(allow_pad_walk(true, &[[0x3010, 0xf000, 2]], false));
        assert!(!allow_pad_walk(true, &[[0x300c, 0xf000, 0]], false));
        assert!(allow_pad_walk(true, &[[0x300c, 0xf000, 0]], true));
    }

    #[test]
    fn an_axis_shows_its_own_two_keys_once() {
        let mut icons = [18, 0, 0, 0, 0, 0];
        assert_eq!(in_place(&mut icons, 0, 1, &[272, 273]), Some(2));
        assert_eq!(&icons[..2], &[272, 273]);
        assert_eq!(in_place(&mut icons, 2, 2, &[272, 273]), Some(2));
        // Unbound axis clears the misleading stick icon.
        let mut icons = [18, 0, 0, 0, 0, 0];
        assert_eq!(in_place(&mut icons, 0, 1, &[]), Some(0));
        let mut icons = [1, 2, 3, 4, 5, 0];
        assert_eq!(in_place(&mut icons, 5, 5, &[272, 273]), Some(6));
        assert_eq!(icons, [1, 2, 3, 4, 5, 272]);
        assert_eq!(in_place(&mut icons, 6, 9, &[272]), None);
    }

    #[test]
    fn axis_source_map_tracks_custom_and_builtin_axes_in_order() {
        let text = "; comment\nINPUT_JUMP = Space\nAxis INPUT_VEH_ARM_UD = Ctrl, Shift\n\
                    AXIS INPUT_VEH_ARM_UD = Q, E # dup\nAXIS INPUT_FLY_PITCH = W, S\n";
        let map = axis_source_map_from_text(text, |name| match name {
            "INPUT_VEH_ARM_UD" => 1,
            "INPUT_FLY_PITCH" => 2,
            "INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_LR" => 10,
            "INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_UD" => 11,
            "INPUT_MINIGAME_POOL_SHOOT_UD" => 12,
            "INPUT_MINIGAME_MOVE_LR" => 20,
            "INPUT_MINIGAME_MOVE_UD" => 21,
            _ => 99,
        });
        assert_eq!(
            map,
            vec![
                (1, 0x2020),
                (2, 0x2021),
                (10, 0x2022),
                (11, 0x2023),
                (12, 0x2024),
                (20, 0x2025),
                (21, 0x2026),
            ]
        );
    }
}
