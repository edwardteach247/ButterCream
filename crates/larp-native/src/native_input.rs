//! Native keyboard and mouse (`LARP_NATIVE_INPUT=1`): the game's own input
//! system reads keys and mouse buttons as what they are, not as a pretend
//! controller:
//!
//! 1. The control system (`0xab77b90`) is subscribed to the keyboard/mouse
//!    device (input registry slot 0) with the game's own `0x41c9310(0)`.
//! 2. Every mapping whose source set holds a bound pad button gets its OWN
//!    copy of the set, and a per-entry state array of the same length, from
//!    the game's allocator. In the copy the button entry takes a stand-in
//!    source of the keyboard/mouse device ([`crate::native_live`], fed from
//!    the bindings file as it is now, so a rebind takes effect without a
//!    restart); stick entries take signed analog sources (movement, the
//!    weapon wheel's pointing, minigames, per-action axes). Where the
//!    game lists a mapping under the pad button, it is listed under the
//!    stand-in too.
//! 3. Mouse buttons are fed as the device's own sources 0x1000.. through its
//!    set-source `0xa75a50`.
//!
//! The stand-in pad (`larp_hle::modules::gameinput`) then leaves out what is
//! native (`larp_hle::native`). All of it runs on the game's per-frame input
//! update (`0x2232ff0`) thread, under the control system's lock.

// From NativeKeyboardandMouse build 22p (GPL-3.0-or-later,
// github.com/Night6767/NativeKeyboardandMouse). Local changes: stand-in sources read from the
// bindings file as it is now (`native_live`).
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;

#[path = "native_throttle.rs"]
pub(crate) mod native_throttle;

use crate::native_gym;
use crate::native_live::{self, STANDINS, Standin};
use crate::native_pool;

/// The one build these addresses are for.
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
pub(crate) static BASE: AtomicUsize = AtomicUsize::new(0);
/// The per-frame input update (RVA `0x2232ff0`), on the game's update thread.
const INPUT_UPDATE: usize = 0x223_2ff0;
const INPUT_UPDATE_ENTRY: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48];

/// Places native input when `LARP_NATIVE_INPUT` is enabled (default ON) and the title is the build it knows.
pub fn install(hash: &str, base: usize) {
    // The host's one decision: asked for (default ON unless `LARP_NATIVE_INPUT=0`, mouse and keyboard
    // on, not `LARP_CONTROLS=pad`). Anything below that fails leaves the host
    // untold ([`larp_hle::native::set_installed`]), so the regular path runs.
    if !larp_hle::native::requested() {
        if larp_hle::native::flag_set() {
            tracing::warn!("native input: mouse and keyboard are off (Enabled = 0 in bindings.ini); not placed");
        }
        return;
    }
    if !hash.eq_ignore_ascii_case(BUILD) {
        tracing::warn!("native input: written for build {BUILD}, this is {hash}; not placed");
        return;
    }
    BASE.store(base, Ordering::Release);
    // SAFETY: the mapped title's code bytes.
    if unsafe { std::slice::from_raw_parts((base + SUBSCRIBE) as *const u8, 4) } != SUBSCRIBE_ENTRY {
        tracing::warn!("native input: 0x41c9310 is not the expected function; not placed");
        return;
    }
    // The look hook is placed first (run.rs) and compares the entry's bytes itself; `fits` would
    // see its jump there now, so only ask whether it went in.
    if !larp_hle::mouselook::installed() {
        tracing::warn!("native input: the title's look function is not the expected one; not placed");
        return;
    }
    write_default_bindings();
    if native_bindings().is_empty() {
        tracing::warn!("native input: no bindings; not placed");
        return;
    }
    // SAFETY: this build; 6 whole instructions: push rsi, push rdi, sub rsp,0x48.
    match unsafe { larp_loader::callhook::hook_entry(base + INPUT_UPDATE, &INPUT_UPDATE_ENTRY, input_update) } {
        Ok(()) => {
            larp_hle::native::set_installed(true);
            tracing::info!("native input: on (keyboard subscribed and bound each frame on the input update)");
            crate::prompt_rebind::install(base);
            crate::photo::install(base);
            crate::wheel_keys::install(base);
            crate::nitrous::install(base);
            crate::siren::install(base);
        }
        Err(e) => tracing::warn!(error = %e, "native input: input update not hooked; off"),
    }
}

/// The shipped bindings, written as the bindings file when there is none.
pub(crate) const DEFAULT_BINDINGS: &str = include_str!("native-bindings.example.ini");

/// Lines of ours that came after the first version, added to a file that does not have them (an
/// empty one, `SteadyAim =`, stays as it is).
pub(crate) const LATER_LINES: [(&str, &str); 20] = [(
    "SteadyAim",
    "# Steady aim: while it is held, the mouse turns slower when zoomed in through sights, an optic or a scope (how
# much is in the menu, or SteadyAimSensitivity in bindings.ini). Its key does not also sprint there.
SteadyAim = Shift
",
), (
    "PhoneMouse",
    "# The phone by mouse: with the phone out, hold this and move the mouse to move the selection, or click it to
# select (as Space). Its other uses rest meanwhile; with the phone away it opens it (INPUT_PHONE).
PhoneMouse = Mouse3
",
), (
    "INPUT_PHONE_CAMERA",
    "# The WAINK app (the car scanner): middle mouse HELD, as a controller's D-pad up held; a click is the phone. Q (a
# controller's RB) held over a vehicle scans it. \"none\": the Up arrow (D-pad up) no longer opens it.
INPUT_PHONE_CAMERA = none, Mouse3
",
), (
    "VehicleMenuUp",
    "# The vehicle menu (Q held: radio, on demand, vehicle settings) on keys: its rows up / down, the choice left / right, and
# turning it on or off. The mouse moves it too. A key pressed in the menu does only this there.
VehicleMenuUp = none
VehicleMenuDown = none
VehicleMenuLeft = none
VehicleMenuRight = none
VehicleMenuSelect = Space
",
), (
    "WeaponSlot1",
    "# The weapon wheel's places on keys of their own, without the wheel. 1 to 4 take one gun out and put it away:
# sidearm 1 and 2, long gun 1 and 2. 5 to 8: explosives, melee weapon, binoculars / flashlight / fishing rod,
# bare hands. With several things on a key, each press takes the next one.
WeaponSlot1 = none
WeaponSlot2 = none
WeaponSlot3 = none
WeaponSlot4 = none
WeaponSlot5 = 4
WeaponSlot6 = 3
WeaponSlot7 = 5
WeaponSlot8 = none
",
), (
    "ItemSmoke",
    "# The wheel's items on keys of their own, without the wheel: take a smoke, mask, body armor, glasses and hat on / off,
# drop the bag, bike helmet on / off.
ItemSmoke = Shift+1
ItemMask = Shift+2
ItemArmor = Shift+3
ItemGlasses = Shift+4
ItemHat = Shift+5
ItemBag = Shift+6
ItemHelmet = Shift+7
",
), (
    "ItemPills",
    "# The wheel's medicine on keys of its own, without the wheel: the pills that heal (Zombix), an adrenaline shot.
# 0xC0 is the key left of 1, written as your keyboard's own code for it.
ItemPills = 0xC0
ItemAdrenaline = Shift+0xC0
",
), (
    "WeaponSidearms",
    "# Both sidearms on one key, and both long guns on one: each press switches between the two.
WeaponSidearms = 1
WeaponLongGuns = 2
",
), (
    "ItemHeadphones",
    "# In-ear headphones on / off, without the wheel: the radio plays in them, as from the wheel.
ItemHeadphones = Shift+8
",
), (
    "WeaponFlashlight",
    "# The flashlight in the hand on a key of its own: out, and away again. On foot and not aiming only: there the same key
# is the weapon flashlight's (INPUT_WEAPON_SPECIAL), and in a vehicle the headlights'.
WeaponFlashlight = H
",
), (
    "PhotoZoomIn",
    "# The phone camera and photo mode on keys: zoom in / out, and the filter left / right (the pad's D-pad there). Only
# while the camera is up: they do nothing else then.
PhotoZoomIn = WheelUp
PhotoZoomOut = WheelDown
PhotoFilterLeft = Left
PhotoFilterRight = Right
",
), (
    "MouseSteer",
    "# Steering with the mouse: while it is held in a vehicle, the mouse steers and the camera follows by itself (a car's
# left / right, an aircraft's pitch and roll). How fast, which way and which of the two needs the key: the menu's Steering
# tab, or the Mouse... lines in bindings.ini.
MouseSteer = Mouse1
",
), (
    "INPUT_NEXT_CAMERA",
    "# Next camera in the camera menu (\"CAMERA 1 / 2 / 3\", a controller's X): Space, not R, which is the cinematic
# camera there. With the camera menu's key held, Space does only this.
INPUT_NEXT_CAMERA = none, Space
",
), (
    "MiddleFinger",
    "# The middle finger, driving with nothing in your hands. The fire key then does nothing: the game has both on one button.
MiddleFinger = B
",
), (
    "INPUT_0xE2B557A3",
    "# The middle finger on foot: hold the aim button on someone, then this (the controller's RB there).
INPUT_0xE2B557A3 = B
",
), (
    "VehicleInteract",
    "# Talk to people from a vehicle (the controller's D-pad Up there; on foot it is the aim button).
VehicleInteract = Mouse2
",
), (
    "VehicleCannon",
    "# A fire truck's cannon (and whatever else on the ground has weapons of its own), driving with nothing in your hands. The
# fire key then fires nothing there, as it steers. Empty: the cannon is on the fire key.
VehicleCannon = T
",
), (
    "Nitrous",
    "# Nitrous, in a car that has it. The game fires it with the horn (a controller's left stick click): in such a car this
# key fires it and the horn key only honks. Empty, or the horn's key: the horn key fires it there, as on a controller.
Nitrous = Shift
",
), (
    "GymTap",
    "# The gym: in a set, the controller's A (the cardio machines' quick presses, the weights' push harder), so a set plays
# on the mouse alone. Empty: only the action's own key (E) does it.
GymTap = Mouse1
",
), (
    "ShopListUp",
    "# A shop's camera screen (tattoo parlor, barber): up / down through the styles, as the controller's D-pad. The arrows
# are that D-pad already.
ShopListUp = W
ShopListDown = S
",
)];

/// Each key the shipped lines use that a keyboard layout can have elsewhere: its scan code, and its virtual key on
/// a US keyboard. The key left of 1, the digits, the letters.
const PLACES: [(u32, u8); 37] = [
    (0x29, 0xC0),
    (0x02, b'1'), (0x03, b'2'), (0x04, b'3'), (0x05, b'4'), (0x06, b'5'), (0x07, b'6'), (0x08, b'7'), (0x09, b'8'), (0x0A, b'9'), (0x0B, b'0'),
    (0x10, b'Q'), (0x11, b'W'), (0x12, b'E'), (0x13, b'R'), (0x14, b'T'), (0x15, b'Y'), (0x16, b'U'), (0x17, b'I'), (0x18, b'O'), (0x19, b'P'),
    (0x1E, b'A'), (0x1F, b'S'), (0x20, b'D'), (0x21, b'F'), (0x22, b'G'), (0x23, b'H'), (0x24, b'J'), (0x25, b'K'), (0x26, b'L'),
    (0x2C, b'Z'), (0x2D, b'X'), (0x2E, b'C'), (0x2F, b'V'), (0x30, b'B'), (0x31, b'N'), (0x32, b'M'),
];

/// The US keys this keyboard has another key in the place of, with that key: W and Z on AZERTY, W and the comma on
/// Dvorak.
pub(crate) type Moved = Vec<(u8, u8)>;

/// `scan_to_vk`: the layout's virtual key for a scan code (`0`: not known, the US one stays).
fn moved_keys(scan_to_vk: impl Fn(u32) -> u32) -> Moved {
    let here = |(scan, us): (u32, u8)| u8::try_from(scan_to_vk(scan)).ok().filter(|vk| *vk != 0).unwrap_or(us);
    let mut moved: Moved = PLACES.iter().map(|&place| (place.1, here(place))).filter(|(us, here)| us != here).collect();
    // M for the map goes by its name, not its place, unless another key came to be M (AZERTY has a comma there).
    if !moved.iter().any(|m| m.1 == b'M') {
        moved.retain(|m| m.0 != b'M');
    }
    moved
}

fn moved_here() -> Moved {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VSC_TO_VK, MapVirtualKeyW};
    // SAFETY: a question about the keyboard layout.
    moved_keys(|scan| unsafe { MapVirtualKeyW(scan, MAPVK_VSC_TO_VK) })
}

/// One key of a shipped line (`W`, `Shift+0xC0`) as this keyboard has it, with the spaces around it.
fn key_here(key: &str, moved: &Moved) -> String {
    let name = key.rsplit('+').next().unwrap_or(key).trim();
    let us = match name.as_bytes() {
        [c] if c.is_ascii_alphanumeric() => *c,
        _ if name == "0xC0" => 0xC0,
        _ => return key.to_owned(),
    };
    let Some(&(_, vk)) = moved.iter().find(|m| m.0 == us) else { return key.to_owned() };
    let at = key.rfind(name).unwrap_or(0);
    let new = if vk.is_ascii_digit() || vk.is_ascii_uppercase() { char::from(vk).to_string() } else { format!("0x{vk:02X}") };
    format!("{}{new}{}", &key[..at], &key[at + name.len()..])
}

/// The shipped lines with their keys in the same places on this keyboard. Comments stay as they are.
pub(crate) fn for_keyboard(lines: &str, moved: &Moved) -> String {
    let line = |line: &str| -> String {
        let Some((name, value)) = line.split_once('=').filter(|_| !line.starts_with('#')) else { return line.to_owned() };
        let (keys, anchor) = value.split_at(value.find('@').unwrap_or(value.len()));
        let keys: Vec<String> = keys.split(',').map(|key| key_here(key, moved)).collect();
        format!("{name}={}{anchor}", keys.join(","))
    };
    lines.split('\n').map(line).collect::<Vec<_>>().join("\n")
}

/// Whether a bindings file has its keys by their places on this keyboard, by the walk forward key. One of an
/// earlier version, or changed by hand, has them by the US names.
pub(crate) fn by_place(text: &str, moved: &Moved) -> bool {
    let w = key_here("W", moved);
    let forward = text.lines().filter_map(|l| l.split(['#', ';']).next()?.split_once('=')).find(|(n, _)| n.trim().eq_ignore_ascii_case("MoveUp"));
    forward.and_then(|(_, keys)| keys.split(',').next()).is_some_and(|key| key.trim().eq_ignore_ascii_case(&w))
}

/// `text` with the [`LATER_LINES`] it has not; `None`: it has them all, or is no bindings file.
fn with_later_lines(text: &str, moved: &Moved) -> Option<String> {
    let names = |text: &str| -> Vec<String> {
        text.lines().filter_map(|l| Some(l.split(['#', ';']).next()?.split_once('=')?.0.trim().to_ascii_lowercase())).collect()
    };
    // A changed default of a line the file has already is asked about instead ([`crate::migrate`]).
    let there = names(text);
    let missing: String =
        LATER_LINES.iter().filter(|(name, _)| !there.contains(&name.to_ascii_lowercase())).map(|(_, lines)| format!("\n{lines}")).collect();
    // Beside keys by the US names, a letter by its place could be one of theirs.
    let letters = by_place(text, moved);
    let moved = moved.iter().copied().filter(|m| letters || m.0 == 0xC0).collect();
    let missing = for_keyboard(&missing, &moved);
    if there.is_empty() || missing.is_empty() {
        return None;
    }
    let end = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let gap = if text.ends_with('\n') { "" } else { end };
    Some(format!("{text}{gap}{}", missing.replace('\n', end)))
}

/// Renames `src` over `dst`, retrying briefly on transient Windows sharing violations (`B-17`).
fn rename_with_retry(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    let mut last = None;
    for attempt in 0..5 {
        match std::fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last = Some(e);
                if attempt < 4 {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
        }
    }
    Err(last.unwrap_or_else(|| std::io::Error::other("rename failed")))
}

/// Adds the later lines to the bindings file.
fn add_later_lines(path: &std::path::Path, moved: &Moved) {
    let Some(text) = std::fs::read_to_string(path).ok().and_then(|t| with_later_lines(&t, moved)) else { return };
    // Beside it first: a write cut short must not cost the player's keys.
    let new = path.with_extension("new");
    match std::fs::write(&new, text).and_then(|()| rename_with_retry(&new, path)) {
        Ok(()) => tracing::info!(path = %path.display(), "native input: new lines added to the bindings"),
        Err(e) => {
            let _ = std::fs::remove_file(&new);
            tracing::warn!(path = %path.display(), error = %e, "native input: new lines not added to the bindings");
        }
    }
}

fn write_default_bindings() {
    let path = larp_hle::native::bindings_file();
    let moved = moved_here();
    let shipped = for_keyboard(DEFAULT_BINDINGS, &moved);
    // The menu's defaults and resets are the DLL's own bindings, so they move with each version. The copy earlier
    // versions kept beside the file is stale after an update: it goes.
    larp_hle::native::set_default_bindings(shipped.clone());
    let old_copy = path.with_extension("ini.default");
    if old_copy.exists() {
        match std::fs::remove_file(&old_copy) {
            Ok(()) => tracing::info!(path = %old_copy.display(), "native input: old reset copy removed"),
            Err(e) => tracing::warn!(path = %old_copy.display(), error = %e, "native input: old reset copy not removed"),
        }
    }
    if path.exists() {
        add_later_lines(&path, &moved);
    } else {
        match std::fs::write(&path, shipped) {
            Ok(()) => tracing::info!(path = %path.display(), "native input: default bindings written"),
            Err(e) => tracing::warn!(path = %path.display(), error = %e, "native input: default bindings not written"),
        }
    }
    // Defaults changed since the file's version: the menu asks about them once the game shows.
    crate::migrate::offer(&path, &moved);
}

unsafe extern "C" fn input_update(_regs: *mut larp_loader::callhook::Regs) {
    subscribe_keyboard();
    native_throttle::step_frame(
        our_window_in_front(),
        larp_hle::settings::is_open() || larp_hle::settings::panel::is_open(),
    );
    if KBM_SUBSCRIBED.load(Ordering::Relaxed) {
        refresh_bindings();
        native_live::read(|live| crate::chords::step(&live.chords, key_down));
        crate::vehicle_menu::step();
        crate::middle_finger::step(PHONE_OUT.load(Ordering::Relaxed));
        feed_mouse_buttons();
        feed_movement();
        camera_view_key();
        steady_key();
        phone_mouse_key();
        crate::wheel_keys::step();
        crate::wardrobe::step();
        feed_wheel();
        feed_glide();
        feed_axes();
        feed_lean();
        feed_shop_tabs();
        feed_camera_pad();
        aim_toggle_step();
        feed_combos();
        feed_action_buttons();
        feed_menu_scroll();
        crate::phone_overlay::frame(PHONE_OUT.load(Ordering::Relaxed), our_window_in_front() && larp_hle::native::mouse_captured());
        if BIND_FRAME.fetch_add(1, Ordering::Relaxed).is_multiple_of(10) {
            bind_keyboard();
        }
    }
}

pub(crate) const CONTROLS_COUNT: usize = 0xab7_7bd4;
pub(crate) const CONTROL_SIZE: usize = 0x160;
const SOURCES_CAP: usize = 0xab7_7e80;

/// Copies `len` bytes at `at` of this process, or `None`.
pub(crate) fn copy(at: u64, len: usize) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if at < 0x1_0000 || (at >> 47) != 0 || len == 0 || len > (64 << 20) {
        return None;
    }
    let mut buf = vec![0u8; len];
    let mut done = 0usize;
    // SAFETY: a copy of our own process's memory into our buffer; a missing
    // page makes the call fail.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, buf.as_mut_ptr().cast(), len, &mut done) };
    (ok != 0 && done == len).then_some(buf)
}

pub(crate) fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
pub(crate) fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}


/// Every 10 input updates, on the game's input-update thread, under the control
/// system's lock ([`bind_keyboard`]): every mapping's SOURCE SET (mapping+0x10: {cap,
/// count, ptr to 12-byte entries {source, second, mode}}, shared between
/// mappings) that holds a bound pad source is replaced by a copy with stand-in sources,
/// in a new buffer from the game's own allocator. Active mappings (+0x41 = 1) are also
/// listed under each stand-in's source record at once, as the game's context activation
/// (`0x1d67c0`) does with `0x1d69d0`; inactive ones get listed by the game when their
/// context activates.
static BIND_FRAME: AtomicU64 = AtomicU64::new(0);
const SYSTEM_LOCK: usize = 0xab7_7b98;
const LOCK_FN: usize = 0x4b40;
const UNLOCK_FN: usize = 0x4d9_dab0;
const GAME_ALLOC: usize = 0x4d9_c140;
const MAP_FIND_INSERT: usize = 0x509_1ff0;
const LIST_APPEND: usize = 0x1d6_9d0;
/// No second source.
const NO_SOURCE: u32 = 0xf000;
/// The pad buttons and their sources: GameInput bit (what larp's stand-in pad
/// sets, for the emulation mask), source id, bindings.ini name. The pad object's
/// +0x30 word that `0x323930` turns into sources holds the title's pad bits, NOT
/// GameInput bits: L2 0x1, R2 0x2, L1 0x4 -> 0x3008, R1 0x8 -> 0x300b, Y 0x10 ->
/// 0x3004, B 0x20 -> 0x3005, A 0x40 -> 0x3006, X 0x80 -> 0x3007, Select 0x100 ->
/// 0x300e, L3 0x200 -> 0x300a, R3 0x400 -> 0x300d, Start 0x800 -> 0x300f, Up
/// 0x1000 -> 0x3000, Right 0x2000 -> 0x3001, Down 0x4000 -> 0x3002, Left 0x8000
/// -> 0x3003 (tried: Q bound as RB acted as Start, E as Y acted as B with
/// the GameInput reading). The L2/R2 bits (0x323c10) are the triggers' digital side.
const NATIVE_PAD: [(u32, u32, &str); 14] = [
    (0x4, 0x3006, "A"),
    (0x8, 0x3005, "B"),
    (0x10, 0x3007, "X"),
    (0x20, 0x3004, "Y"),
    (0x40, 0x3000, "DpadUp"),
    (0x80, 0x3002, "DpadDown"),
    (0x100, 0x3003, "DpadLeft"),
    (0x200, 0x3001, "DpadRight"),
    (0x400, 0x3008, "LB"),
    (0x800, 0x300b, "RB"),
    (0x1000, 0x300a, "LS"),
    (0x2000, 0x300d, "RS"),
    (0x1, 0x300f, "Menu"),
    (0x2, 0x300e, "View"),
];

/// Source ids for one key name of the bindings file: virtual-key codes for
/// keys (left / right Shift, Ctrl, Alt apart), the device's 0x1000.. sources
/// for mouse buttons, and our own codes for the wheel.
/// None for a name it does not know.
pub(crate) fn key_sources(name: &str) -> Vec<u32> {
    let n = name.trim().to_ascii_uppercase();
    if n.len() == 1 && n.as_bytes()[0].is_ascii_alphanumeric() {
        return vec![u32::from(n.as_bytes()[0])];
    }
    if let Some(hex) = n.strip_prefix("0X") {
        return u32::from_str_radix(hex, 16).ok().filter(|v| *v > 6 && *v < 255).into_iter().collect();
    }
    // Numpad0..Numpad9 (VK_NUMPAD0 0x60 ..; NumLock on).
    if let Some(d) = n.strip_prefix("NUMPAD").and_then(|d| d.parse::<u32>().ok()).filter(|d| *d <= 9) {
        return vec![0x60 + d];
    }
    match n.as_str() {
        "BACKSPACE" => vec![0x08],
        "TAB" => vec![0x09],
        "ENTER" => vec![0x0d],
        "SHIFT" => vec![0xa0, 0xa1],
        "CTRL" => vec![0xa2, 0xa3],
        "ALT" => vec![0xa4, 0xa5],
        "ESC" => vec![0x1b],
        "SPACE" => vec![0x20],
        "LEFT" => vec![0x25],
        "UP" => vec![0x26],
        "RIGHT" => vec![0x27],
        "DOWN" => vec![0x28],
        "MOUSE1" => vec![0x1000],
        "MOUSE2" => vec![0x1001],
        "MOUSE3" => vec![0x1002],
        "MOUSE4" => vec![0x1003],
        "MOUSE5" => vec![0x1004],
        // The scroll wheel as two virtual keys (codes Windows leaves unassigned), held for a
        // short pulse per notch in menus; bind them by action name (INPUT_SNIPER_ZOOM_IN_SECONDARY = WheelUp).
        "WHEELUP" => vec![WHEEL_UP_VK],
        "WHEELDOWN" => vec![WHEEL_DOWN_VK],
        _ => Vec::new(),
    }
}

/// From the bindings file: pad source -> (mask bit, entries as (first, second) sources).
/// A button or trigger gets (key, none) per key; a stick axis gets its analog source. Mouse
/// buttons are the KBM device's sources 0x1000.. (fed by [`feed_mouse_buttons`]).
type Native = (u32, u32, Vec<(u32, u32)>);
/// The triggers (analog sources) and the left stick's axes.
const LT_SOURCE: u32 = 0x3009;
/// The left stick's click: the sprint on foot.
const LS_SOURCE: u32 = 0x300a;
/// Pool: the spin button (Y, F by default) held, the mouse sets the cue tip. Space (A) does too while
/// the aim is held ([`TIP_ALT_SOURCE`]): F sits next to D.
const TIP_SOURCE: u32 = 0x3004;
const TIP_ALT_SOURCE: u32 = 0x3006;
const RT_SOURCE: u32 = 0x300c;
const LEFT_X: u32 = 0x3010;
const LEFT_Y: u32 = 0x3011;
const RIGHT_X: u32 = 0x3012;
const RIGHT_Y: u32 = 0x3013;
/// The weapon wheel's pointing: the mouse while the wheel key is held, as two more
/// analog sources of the KBM device (bound as second sources of the right stick).
const WHEEL_X: u32 = 0x2004;
const WHEEL_Y: u32 = 0x2005;
static WHEEL_STATE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
/// Dedicated KBM sources for camera/turret look right-stick actions, split from
/// `WHEEL_X`/`WHEEL_Y` so opening `hud_quick_select` in a vehicle freezes the
/// camera without blocking weapon-wheel selection.
const LOOK_X: u32 = 0x2006;
const LOOK_Y: u32 = 0x2007;
static LOOK_STATE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

fn is_vehicle_wheel_look_action(hash: u32) -> bool {
    static HASHES: OnceLock<[u32; 12]> = OnceLock::new();
    HASHES
        .get_or_init(|| {
            [
                "INPUT_LOOK_LR",
                "INPUT_LOOK_UD",
                "INPUT_LOOK_UP_ONLY",
                "INPUT_LOOK_DOWN_ONLY",
                "INPUT_LOOK_LEFT_ONLY",
                "INPUT_LOOK_RIGHT_ONLY",
                "INPUT_VEH_GUN_LR",
                "INPUT_VEH_GUN_UD",
                "INPUT_CINEMATIC_CAM_LR",
                "INPUT_CINEMATIC_CAM_UD",
                "INPUT_CINEMATIC_CAM_UP_ONLY",
                "INPUT_CINEMATIC_CAM_DOWN_ONLY",
            ]
            .map(action_hash)
        })
        .contains(&hash)
}

fn stick_source_for_action(hash: u32, default_src: u32) -> u32 {
    if is_vehicle_wheel_look_action(hash) {
        match default_src {
            WHEEL_X => LOOK_X,
            WHEEL_Y => LOOK_Y,
            other => other,
        }
    } else {
        default_src
    }
}

const fn look_stick_values(values: [f32; 2], lock_vehicle_look: bool) -> [f32; 2] {
    if lock_vehicle_look { [0.0, 0.0] } else { values }
}
/// The movement keys' stick, as two analog sources of the KBM device (its
/// mouse-axis ids, which this build's device update only ever feeds 0, and
/// only on a change of its own state, so these values stay ours).
const MOVE_X: u32 = 0x2000;
const MOVE_Y: u32 = 0x2001;
static MOVE_STATE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// How far each movement key is down (up, down, left, right; 0 or 1, or an analog keyboard's travel), and whether that
/// is an analog keyboard's.
fn movement_keys(front: bool) -> ([f32; 4], bool) {
    // SAFETY: plain queries.
    let held = |vk: u32| front && !crate::vehicle_menu::took(vk) && unsafe { GetAsyncKeyState(vk as i32) } < 0;
    // LAB (issue #26): an analog keyboard's travel on the movement keys; false unless the LAB setting is on.
    let analog = front && crate::analog_sdk::available();
    let key = |vk: u32| {
        let pressed = f32::from(u8::from(held(vk)));
        if analog && !crate::vehicle_menu::took(vk) { crate::analog_sdk::travel(vk).unwrap_or(pressed) } else { pressed }
    };
    (native_live::read(|live| [0, 1, 2, 3].map(|n| live.moves[n].iter().map(|&vk| key(vk)).fold(0.0, f32::max))), analog)
}

/// Each frame: the movement keys as the stick, x = right - left, y = down - up
/// (this game's stick Y is + down: W as +1 walked backwards),
/// sent through the KBM device's set-source as analog values (flags 3), while
/// the game's window is in front.
fn feed_movement() {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the game's own function at its address in this build.
    let set: extern "win64" fn(usize, *mut f32, u32, *const u32, f32) = unsafe { std::mem::transmute(base + KBM_SET_SOURCE) };
    let front = our_window_in_front();
    let ([up, down, left, right], analog) = movement_keys(front);
    larp_hle::native::set_analog_movement(analog.then_some([up, down, left, right]));
    let mut values = [right - left, down - up];
    // On a shop's camera screen W / S are the D-pad's up / down by default (`ShopListUp` / `ShopListDown`,
    // [`feed_camera_pad`]): the tattoo styles follow only that, and the stick as well would move the others twice.
    if larp_hle::native::shop_menu() {
        values[1] = 0.0;
    }
    static MEDITATION_LEFT: std::sync::Mutex<crate::native_meditation::Stick> = std::sync::Mutex::new(crate::native_meditation::Stick::new());
    {
        let mut stick = MEDITATION_LEFT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if meditation_active() {
            values = stick.keys(values, std::time::Instant::now(), &crate::native_meditation::Tuning::default());
        } else {
            stick.reset();
        }
    }
    // No key steers: the mouse does, while it has the vehicle ([`crate::native_steer`]).
    if front && values[0] == 0.0 {
        values[0] = crate::native_steer::car();
    }
    // No movement key: a controller's left stick.
    if front && values == [0.0, 0.0] {
        let pad = larp_hle::native::pad_sticks();
        values = [pad[0], pad[1]];
    }
    // Placing the cue ball (or in the aim, where W / S are the stroke) the movement keys are pool's
    // (their own axis sources, `native_live`), not a walk: live, placing the ball across the table
    // walked the player across the room behind the table's camera. Round the table they walk.
    // (pool_placing every frame, first: it must see the key held through the aim, or Space held for the
    // tip as the aim ends reads as a new press and placement sticks on, the walk blocked.)
    let placing = pool_placing();
    if POOL_AIMING.load(Ordering::Relaxed) || placing {
        values = [0.0, 0.0];
    }
    // Mini golf's swing: the putter is the left stick itself.
    if front && let Some(y) = golf_stroke() {
        // Not an exact 0 beside a pushed axis ([`POOL_PAIR_EPSILON`]).
        values = [if y == 0.0 { 0.0 } else { POOL_PAIR_EPSILON }, y];
    }
    for (n, (&source, value)) in [MOVE_X, MOVE_Y].iter().zip(values).enumerate() {
        let mut state = f32::from_bits(MOVE_STATE[n].load(Ordering::Relaxed));
        if state == value {
            continue;
        }
        let flags: u32 = 3;
        set(base + KBM_DEVICE, &mut state, source, &flags, value);
        MOVE_STATE[n].store(value.to_bits(), Ordering::Relaxed);
    }
}

/// Per-action stick axes. A bindings line "Axis INPUT_<NAME> = <plus key>, <minus key>"
/// gives that action's left-stick entries their own signed source (plus = stick right / down,
/// like D / S) instead of the WASD movement source, e.g. aircraft pitch / roll on the numpad.
/// (action hash, source 0x2020 + n); one source per line, whose keys may change.
const AXIS_BASE: u32 = 0x2020;
const AXIS_MAX: usize = 32;
static AXIS_STATE: [AtomicU32; AXIS_MAX] = [const { AtomicU32::new(0) }; AXIS_MAX];
/// Per axis source, the stick axis it replaced (0 none, 1 right X, 2 right Y, 3 left X, 4 left Y):
/// with no key held it carries the mouse pointing's value (right, while pointing is on), else the
/// controller's stick.
static AXIS_STICK: [AtomicU8; AXIS_MAX] = [const { AtomicU8::new(0) }; AXIS_MAX];
/// The mouse pointing's stick values fed last (x, y as the game reads them; 0 when off).
static POINT_FED: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// Pool's left-stick actions: placing the cue ball and the cue tip (X: LR, Y: UD) and the cue's
/// stroke (Y). Each gets an axis source of its own, whatever the bindings say ([`pool_axes`]): on the
/// shared movement source a single movement key did not move the ball, only two at once did.
const POOL_AXES: [(&str, bool); 3] = [
    ("INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_LR", false),
    ("INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_UD", true),
    ("INPUT_MINIGAME_POOL_SHOOT_UD", true),
];

/// ([`POOL_AXES`] hash, is Y), once.
fn pool_axes() -> &'static [(u32, bool)] {
    static A: OnceLock<Vec<(u32, bool)>> = OnceLock::new();
    A.get_or_init(|| POOL_AXES.iter().map(|&(name, y)| (action_hash(name), y)).collect())
}

/// The left stick of some minigames, X and Y, each on a source of its own: nothing else that reads the stick
/// (walking among them) gets the mouse, and on the shared movement source the keys did nothing (live, 2026-12-17;
/// as pool's, [`POOL_AXES`]). On by themselves they are the coffee table's screws ([`crate::native_dial`]).
fn dial_axes() -> &'static [u32; 2] {
    static A: OnceLock<[u32; 2]> = OnceLock::new();
    A.get_or_init(|| ["INPUT_MINIGAME_MOVE_LR", "INPUT_MINIGAME_MOVE_UD"].map(action_hash))
}

/// Other minigames have these on beside them (live: prying the stairs' nails the first, a script's the second):
/// there the stick is the movement keys', as ever.
fn no_dial_hashes() -> &'static [u32; 2] {
    static A: OnceLock<[u32; 2]> = OnceLock::new();
    A.get_or_init(|| ["INPUT_MINIGAME_ROTATE_LEFT_STICK_X", "INPUT_SCRIPT_LT"].map(action_hash))
}

/// Whether they are on and the mouse's (from the mapping scan), and the stick fed to them.
static DIAL_ACTIVE: AtomicBool = AtomicBool::new(false);
static DIAL_FED: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// Each frame, with the mouse's counts when nothing else has the mouse.
fn feed_dial(counts: Option<(i32, i32)>) {
    static DIAL: std::sync::Mutex<crate::native_dial::Dial> = std::sync::Mutex::new(crate::native_dial::Dial::new());
    let mut dial = DIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut value = [0.0; 2];
    if our_window_in_front() {
        let [up, down, left, right] = native_live::read(|live| [0, 1, 2, 3].map(|n| f32::from(u8::from(live.moves[n].iter().any(|&vk| vk_down(vk))))));
        value = [right - left, down - up];
    }
    if DIAL_ACTIVE.load(Ordering::Relaxed) && our_window_in_front() {
        value = dial.step(counts.unwrap_or_default(), value, std::time::Instant::now());
    } else {
        dial.reset();
    }
    for (slot, v) in DIAL_FED.iter().zip(value) {
        slot.store(v.to_bits(), Ordering::Relaxed);
    }
}

/// Left sticks that want an angle, X and Y of each: the movement keys move them ([`crate::native_glide`]). On sources of
/// their own: the snap gun's are on all the time on foot (live), beside the walk, which must not glide.
/// The first pair is the snap gun's; the others (the hotwire's left ring, prying) are on in their minigames only.
fn glide_axes() -> &'static [u32; 6] {
    static A: OnceLock<[u32; 6]> = OnceLock::new();
    A.get_or_init(|| {
        [
            "INPUT_SNAPGUN_LR",
            "INPUT_SNAPGUN_UD",
            "INPUT_LOCKPICK_LEFT_LR",
            "INPUT_LOCKPICK_LEFT_UD",
            "INPUT_MINIGAME_ROTATE_LEFT_STICK_X",
            "INPUT_MINIGAME_ROTATE_LEFT_STICK_Y",
        ]
        .map(action_hash)
    })
}

/// Per pair: whether it is on (from the mapping scan), and the stick fed to it.
static GLIDE_ACTIVE: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];
static GLIDE_FED: [[AtomicU32; 2]; 3] = [const { [const { AtomicU32::new(0) }; 2] }; 3];
/// The walk is on beside them (from the mapping scan).
static GLIDE_WALK: AtomicBool = AtomicBool::new(false);

/// Each frame, before [`feed_axes`].
fn feed_glide() {
    use crate::native_glide::Glide;
    static GLIDES: std::sync::Mutex<([Glide; 3], bool)> = std::sync::Mutex::new(([const { Glide::new() }; 3], false));
    let mut state = GLIDES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (glides, walked) = &mut *state;
    let front = our_window_in_front();
    let ([up, down, left, right], analog) = movement_keys(front);
    let keys = [right - left, down - up];
    // A controller's left stick, with no key held, has it back.
    let pad = keys == [0.0; 2] && larp_hle::native::pad_sticks()[..2].iter().any(|&v| v != 0.0);
    // The walk going off or on: what the keys did in it is no start for a minigame.
    let walk = GLIDE_WALK.load(Ordering::Relaxed);
    let turned = std::mem::replace(walked, walk) != walk;
    let now = std::time::Instant::now();
    for (n, glide) in glides.iter_mut().enumerate() {
        let value = if !front || pad || turned || !GLIDE_ACTIVE[n].load(Ordering::Relaxed) {
            glide.reset();
            [0.0; 2]
        } else if analog {
            // An analog keyboard is a stick already.
            glide.reset();
            keys
        } else {
            glide.step(keys, now)
        };
        for (slot, v) in GLIDE_FED[n].iter().zip(value) {
            slot.store(v.to_bits(), Ordering::Relaxed);
        }
    }
}

/// The glide's value for the action `hash`, if it is one of its axes.
fn glide_value(hash: u32) -> Option<f32> {
    let at = glide_axes().iter().position(|&h| h == hash)?;
    Some(f32::from_bits(GLIDE_FED[at / 2][at % 2].load(Ordering::Relaxed)))
}

/// Which of the turned stick's axes `source` is (0 X, 1 Y), if one.
pub(crate) fn dial_axis(source: u32) -> Option<usize> {
    let (hash, _) = *axis_bindings().iter().find(|a| a.1 == source)?;
    dial_axes().iter().position(|&h| h == hash)
}

/// What pool's frame feeds ([`set_pool_feed`]): the left stick the mouse sets (tip or stroke),
/// and whether the aim is up at all.
static POOL_LEFT: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
static POOL_LEFT_ON: AtomicBool = AtomicBool::new(false);
static POOL_AIMING: AtomicBool = AtomicBool::new(false);

/// Mini golf: whether a round's actions are on (from the mapping scan, [`golf_on`]), whether the putter
/// is gripped (the aim button held meanwhile), and the left stick's Y while the mouse has the putter
/// (`u32::MAX`: it does not). The title only takes the stick as the moment to strike (live, a controller's too):
/// the putter does not follow it, its power cycles by itself ([`native_pool::Putt`]).
static GOLF_ACTIVE: AtomicBool = AtomicBool::new(false);
static GOLF_AIMING: AtomicBool = AtomicBool::new(false);
static GOLF_STROKE: AtomicU32 = AtomicU32::new(u32::MAX);

/// Golf has no actions named for it: the left stick's sports pair with the menu's RS (the hole's camera) and
/// the quit button. The right stick's sports action is another sport's.
fn golf_on(on: impl Fn(u32) -> bool) -> bool {
    static H: OnceLock<([u32; 4], u32)> = OnceLock::new();
    let (all, other) = H.get_or_init(|| {
        (["INPUT_SPORTS_LEFT_AXIS_X", "INPUT_SPORTS_LEFT_AXIS_Y", "INPUT_GAME_MENU_RS", "INPUT_MINIGAME_QUIT"].map(action_hash), action_hash("INPUT_SPORTS_RIGHT_AXIS_X"))
    });
    all.iter().all(|&h| on(h)) && !on(*other)
}

fn golf_stroke() -> Option<f32> {
    let bits = GOLF_STROKE.load(Ordering::Relaxed);
    (bits != u32::MAX).then(|| f32::from_bits(bits))
}

/// The cue or the putter is up: the fire button (left mouse) is its stroke and nothing else.
fn stroke_aiming() -> bool {
    POOL_AIMING.load(Ordering::Relaxed) || GOLF_AIMING.load(Ordering::Relaxed)
}

/// The home gym ([`native_gym`]): whether a set's own actions are on (`INPUT_SCRIPT_LT`, `_RT` and
/// `INPUT_MINIGAME_QUIT` together, from the mapping scan).
static GYM_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Meditation's actions are on ([`crate::native_meditation`]): a gym set's with the script's right stick.
static MEDITATION_ACTIVE: AtomicBool = AtomicBool::new(false);

fn meditation_active() -> bool {
    MEDITATION_ACTIVE.load(Ordering::Relaxed)
}

fn meditation_hash() -> u32 {
    static H: OnceLock<u32> = OnceLock::new();
    *H.get_or_init(|| action_hash("INPUT_SCRIPT_RIGHT_AXIS_X"))
}

/// The pad source a stick source of ours stands in for, for the title's pictures: it has none for ours. Not at
/// the pool table, whose lines get theirs from [`pool_prompt_icon`].
pub(crate) fn pictured_stick(source: u32) -> u32 {
    match source {
        MOVE_X | MOVE_Y | WHEEL_X | WHEEL_Y if pointing_active(false) == Some(PointMode::Pool) => source,
        MOVE_X => LEFT_X,
        MOVE_Y => LEFT_Y,
        WHEEL_X | LOOK_X => RIGHT_X,
        WHEEL_Y | LOOK_Y => RIGHT_Y,
        _ => match axis_bindings().iter().find(|a| a.1 == source).and_then(|a| glide_axes().iter().position(|&h| h == a.0)) {
            Some(at) => [LEFT_X, LEFT_Y][at % 2],
            None => source,
        },
    }
}

/// Whether a home gym set's actions are on ([`native_gym`]).
pub fn gym_active() -> bool {
    GYM_ACTIVE.load(Ordering::Relaxed)
}

/// A script's full menu set is on (a shop's or seller's menu): it has the gym's triggers and quit too, plus the
/// shoulder buttons, which a gym set never turns on (live: both seen on through a shop's menu, neither in a set).
static SCRIPT_MENU: AtomicBool = AtomicBool::new(false);

pub fn script_menu() -> bool {
    SCRIPT_MENU.load(Ordering::Relaxed)
}

fn script_menu_hashes() -> &'static [u32; 2] {
    static H: OnceLock<[u32; 2]> = OnceLock::new();
    H.get_or_init(|| ["INPUT_SCRIPT_LB", "INPUT_SCRIPT_RB"].map(action_hash))
}

fn gym_hashes() -> &'static [u32; 3] {
    static H: OnceLock<[u32; 3]> = OnceLock::new();
    H.get_or_init(|| ["INPUT_SCRIPT_LT", "INPUT_SCRIPT_RT", "INPUT_MINIGAME_QUIT"].map(action_hash))
}

/// The car scene that wants the gas held part way ([`crate::native_rev`]): from the mapping scan.
static REV_ACTIVE: AtomicBool = AtomicBool::new(false);

/// The grinder cuts a container's lock ([`crate::native_grind`]): from the mapping scan.
static GRIND_ACTIVE: AtomicBool = AtomicBool::new(false);

/// The right trigger's button is held part way in one of these scenes: the depth is the pretend pad's,
/// its own sources stay up.
fn trigger_by_mouse() -> bool {
    REV_ACTIVE.load(Ordering::Relaxed) || GRIND_ACTIVE.load(Ordering::Relaxed)
}

/// The scene's gas is on with none of driving's brake and steering ([`crate::native_rev`]).
fn rev_on(on: impl Fn(u32) -> bool) -> bool {
    static H: OnceLock<(u32, [u32; 3])> = OnceLock::new();
    let (gas, driving) = H.get_or_init(|| (action_hash("INPUT_VEH_CAR_ACCELERATE"), ["INPUT_VEH_BRAKE", "INPUT_VEH_CAR_BRAKE", "INPUT_VEH_MOVE_LR"].map(action_hash)));
    on(*gas) && !driving.iter().any(|&h| on(h))
}

/// The keys of the scene's gas (bound by name to the vehicle's accelerate).
fn rev_key_held(live: &native_live::Live) -> bool {
    static H: OnceLock<[u32; 2]> = OnceLock::new();
    let hashes = H.get_or_init(|| ["INPUT_VEH_CAR_ACCELERATE", "INPUT_VEH_ACCELERATE"].map(action_hash));
    our_window_in_front() && hashes.iter().any(|h| live.actions.get(h).is_some_and(|a| a.keys.iter().any(|&vk| crate::chords::held(vk, key_down))))
}



/// The spin button is let go but pool's tip has not got there yet: the title is kept seeing it down ([`native_pool::Out::tip_hold`]).
static POOL_TIP_HOLD: AtomicBool = AtomicBool::new(false);

fn set_pool_feed(out: Option<native_pool::Out>) {
    POOL_AIMING.store(out.is_some(), Ordering::Relaxed);
    POOL_TIP_HOLD.store(out.is_some_and(|o| o.tip_hold), Ordering::Relaxed);
    let left = out.and_then(|o| o.left);
    for (slot, v) in POOL_LEFT.iter().zip(left.unwrap_or([0.0; 2])) {
        slot.store(v.to_bits(), Ordering::Relaxed);
    }
    POOL_LEFT_ON.store(left.is_some(), Ordering::Relaxed);
}

/// The mouse's value for the pool action `hash` (a left-stick axis of [`POOL_AXES`]), if it sets one.
fn pool_left(hash: u32) -> Option<f32> {
    if !POOL_LEFT_ON.load(Ordering::Relaxed) {
        return None;
    }
    let &(_, y) = pool_axes().iter().find(|a| a.0 == hash)?;
    Some(f32::from_bits(POOL_LEFT[usize::from(y)].load(Ordering::Relaxed)))
}

/// The prompt picture (the title's icon number, drawn as the movement keys' caps in key-cap mode:
/// 19 = left / right, 18 = up / down) for `source` if it is one of pool's stick axes: with the
/// pad's stick source gone from those actions the title's walk finds no picture for "Use ... to
/// reposition" / "to pull the cue back", and the line read "Use  to reposition".
///
/// The line "Use ... to reposition" / "... or hold ... to pull the cue back" also reads the movement
/// stick's two sources ([`MOVE_X`] / [`MOVE_Y`], the WASD keys) with no picture of their own: those
/// get one while pool's actions are on (live: the first placeholder of both lines was blank).
pub(crate) fn pool_prompt_icon(source: u32) -> Option<i32> {
    if matches!(source, MOVE_X | MOVE_Y) {
        return (pointing_active(false) == Some(PointMode::Pool)).then_some(if source == MOVE_Y { 18 } else { 19 });
    }
    let (hash, _) = *axis_bindings().iter().find(|a| a.1 == source)?;
    let &(_, y) = pool_axes().iter().find(|a| a.0 == hash)?;
    Some(if y { 18 } else { 19 })
}

/// `true` for the spin action (the cue tip's button) while its let go is held back ([`native_pool::Out::tip_hold`]).
fn pool_tip_held(action: u32) -> bool {
    static A: OnceLock<u32> = OnceLock::new();
    action != 0 && POOL_TIP_HOLD.load(Ordering::Relaxed) && action == *A.get_or_init(|| action_hash(native_live::POOL_SPACE_ACTIONS[1]))
}

/// Pool's two actions that share Space (the pad's A and Y buttons): placing the ball ([`pool_names`]
/// `.0`, outside the aim) and the cue tip (`.1`, inside it). `true` if this action's own `vk` key must
/// not count now: the one that is not wanted in the current state, so a Space press is only ever one.
fn pool_key_masked(action: u32, vk: u32, aiming: bool) -> bool {
    static A: OnceLock<[u32; 2]> = OnceLock::new();
    let [place, tip] = *A.get_or_init(|| native_live::POOL_SPACE_ACTIONS.map(action_hash));
    vk == 0x20 && action != 0 && ((action == place && aiming) || (action == tip && !aiming))
}

/// The aim on foot is on. The game turns it off while the phone is out, also for a call coming in.
static FOOT_AIM_ACTIVE: AtomicBool = AtomicBool::new(false);
/// On foot's fire (`INPUT_ATTACK`) is on: RT's keys hold the pretend pad's whole right trigger ([`feed_wheel`]).
static FOOT_FIRE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// On foot's fire and weapon draw. Their mappings keep the pad's RT alone: paired with a stand-in of ours (as an axis,
/// the pad's end counting negative) a tap was no tap. A thrown bottle went full force instead of into the bin, a
/// controller's throw started and cancelled, and a melee attack on the left mouse came only now and then.
fn foot_fire_actions() -> &'static [u32; 2] {
    static H: OnceLock<[u32; 2]> = OnceLock::new();
    H.get_or_init(|| ["INPUT_ATTACK", "INPUT_DRAW_WEAPON"].map(action_hash))
}

/// On-foot actions on the controller's RT besides fire: the grab. The left mouse holds the pretend pad's whole RT for
/// fire ([`foot_fire_actions`]), and the title gave that trigger to these too: the left mouse grabbed people instead of
/// leaving them to their own key (T). When their line says "none" (no pad-line keys), the pad's RT entry gives its place
/// to the action's own stand-in, which repeats a real controller's RT ([`pad_value`] reads the controller alone) and
/// never the pretend one.
fn fire_shielded(hash: u32, button: u32, blocked: bool) -> bool {
    static H: OnceLock<[u32; 4]> = OnceLock::new();
    let names = H.get_or_init(|| ["INPUT_MELEE_GRAPPLE", "INPUT_MELEE_GRAPPLE_HOLD_ON", "INPUT_MELEE_GRAPPLE_AUTO_GRAB", "INPUT_MELEE_GRAPPLE_RELEASE"].map(action_hash));
    blocked && button == RT_SOURCE && names.contains(&hash)
}

/// The pad source a press stand-in repeats from a real controller ([`fire_shielded`]; 0: none).
static PRESS_PAD: [AtomicU32; STANDINS] = [const { AtomicU32::new(0) }; STANDINS];

fn note_press_pad(source: u32, pad: u32) {
    let n = match source {
        0x1020..0x1040 => (source - 0x1020) as usize,
        s if s >= 0x1060 => (s - 0x1060) as usize + 32,
        _ => return,
    };
    if let Some(slot) = PRESS_PAD.get(n) {
        slot.store(pad, Ordering::Relaxed);
    }
}

/// Mapping sets whose pad RT entry went to the action's stand-in ([`fire_shielded`]): walked again, they have no pad
/// entry left, and must not be given a key stand-in of their own on top.
static SHIELDED_SETS: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

fn shielded_set(set: u64) -> bool {
    SHIELDED_SETS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains(&set)
}

fn note_shielded_set(set: u64) {
    let mut all = SHIELDED_SETS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !all.contains(&set) {
        all.push(set);
    }
}
/// Toggle aim (`AimToggle`, issue #4): the aim is latched on, and whether an aim key was down the frame before.
static AIM_LATCH: AtomicBool = AtomicBool::new(false);
static AIM_KEY_WAS: AtomicBool = AtomicBool::new(false);
/// What the aim keys read as this frame: 0 as they are, 1 up, 2 down ([`aim_toggle_step`]).
static AIM_TOGGLED: AtomicU32 = AtomicU32::new(0);
/// Toggle interact (`InteractToggle`): the same for the lock-on to talk, where the game offers it and no aim is
/// latched-able.
static INTERACT_LATCH: AtomicBool = AtomicBool::new(false);
static INTERACT_KEY_WAS: AtomicBool = AtomicBool::new(false);
static INTERACT_TOGGLED: AtomicU32 = AtomicU32::new(0);
/// The game offers the lock-on to talk (INPUT_INTERACT_LOCKON) this frame.
static LOCKON_ACTIVE: AtomicBool = AtomicBool::new(false);

fn lockon_hash() -> u32 {
    static H: OnceLock<u32> = OnceLock::new();
    *H.get_or_init(|| action_hash("INPUT_INTERACT_LOCKON"))
}

/// The lock-on's keys: its own line's, and the pad LT line's unless it took them off.
fn lockon_key(live: &native_live::Live, vk: u32) -> bool {
    let action = live.actions.get(&lockon_hash());
    action.is_some_and(|a| a.keys.contains(&vk)) || (!action.is_some_and(|a| a.blocked) && live.buttons.get(&LT_SOURCE).is_some_and(|keys| keys.contains(&vk)))
}

/// Toggle aim: where the game can aim on foot, each new press of an aim key turns the aim on or off and the keys read
/// as held while it is on; anywhere else (vehicles, menus, the phone) the latch drops and the keys are as they are.
/// `(latched, what the keys read)`, from whether it is on, the aim can be on, an aim key is down now and was before.
fn aim_latch(on: bool, can_aim: bool, down: bool, was: bool, latched: bool) -> (bool, Option<bool>) {
    if !(on && can_aim) {
        return (false, None);
    }
    let latched = if down && !was { !latched } else { latched };
    (latched, Some(latched))
}

/// Once a frame, before the feeds: the latch from the aim keys (the pad LT line's), kept for [`aim_key_down`].
fn aim_toggle_step() {
    let live_keys = native_live::read(|live| live.buttons.get(&LT_SOURCE).is_some_and(|keys| keys.iter().any(|&vk| vk_down(vk))));
    let can_aim = FOOT_AIM_ACTIVE.load(Ordering::Relaxed) && larp_hle::native::mouse_captured() && our_window_in_front();
    let was = AIM_KEY_WAS.swap(live_keys, Ordering::Relaxed);
    let (latched, reads) = aim_latch(larp_hle::native::aim_toggle(), can_aim, live_keys, was, AIM_LATCH.load(Ordering::Relaxed));
    if AIM_LATCH.swap(latched, Ordering::Relaxed) != latched {
        tracing::info!(on = latched, "native input: toggle aim");
    }
    AIM_TOGGLED.store(reads.map_or(0, |l| 1 + u32::from(l)), Ordering::Relaxed);
    // Toggle interact, where the lock-on is offered and toggle aim does not have the key.
    let lock_keys = native_live::read(|live| {
        let mut held = live.actions.get(&lockon_hash()).map_or_else(Vec::new, |a| a.keys.clone());
        held.extend(live.buttons.get(&LT_SOURCE).into_iter().flatten().copied());
        held.into_iter().any(|vk| lockon_key(live, vk) && vk_down(vk))
    });
    let can_lock = LOCKON_ACTIVE.load(Ordering::Relaxed) && reads.is_none() && !crate::wheel_keys::binoculars_held() && larp_hle::native::mouse_captured() && our_window_in_front();
    let was = INTERACT_KEY_WAS.swap(lock_keys, Ordering::Relaxed);
    let (latched, reads) = aim_latch(larp_hle::native::interact_toggle(), can_lock, lock_keys, was, INTERACT_LATCH.load(Ordering::Relaxed));
    if INTERACT_LATCH.swap(latched, Ordering::Relaxed) != latched {
        tracing::info!(on = latched, "native input: toggle interact");
    }
    INTERACT_TOGGLED.store(reads.map_or(0, |l| 1 + u32::from(l)), Ordering::Relaxed);
}

/// A key as the feeds read it: an aim key while toggle aim holds it is the latch, any other key as it is.
fn aim_key_down(live: &native_live::Live, vk: u32) -> bool {
    match AIM_TOGGLED.load(Ordering::Relaxed) {
        t @ 1..=2 if live.buttons.get(&LT_SOURCE).is_some_and(|keys| keys.contains(&vk)) => t == 2,
        _ => match INTERACT_TOGGLED.load(Ordering::Relaxed) {
            t @ 1..=2 if lockon_key(live, vk) => t == 2,
            _ => vk_down(vk),
        },
    }
}

#[cfg(test)]
mod aim_toggle_tests {
    use super::aim_latch;

    #[test]
    fn a_press_latches_a_second_unlatches_and_off_foot_drops_it() {
        // Off: the keys as they are.
        assert_eq!(aim_latch(false, true, true, false, false), (false, None));
        // Press: on, held or not.
        assert_eq!(aim_latch(true, true, true, false, false), (true, Some(true)));
        assert_eq!(aim_latch(true, true, false, true, true), (true, Some(true)));
        // Holding it does not flip it again; a new press does.
        assert_eq!(aim_latch(true, true, true, true, true), (true, Some(true)));
        assert_eq!(aim_latch(true, true, true, false, true), (false, Some(false)));
        // Where the game cannot aim (a vehicle, a menu, the phone) it drops.
        assert_eq!(aim_latch(true, false, true, true, true), (false, None));
    }
}

/// The aim key's press now held is an aim ([`aim_press`]).
static AIM_PRESS: AtomicBool = AtomicBool::new(false);

/// Whether the held aim key is an aim: from the moment the aim is on during the press, until the key is let
/// go (raising the binoculars or a gun may turn the aim off and on again).
fn aim_press(was: bool, held: bool, aim_on: bool) -> bool {
    held && (was || aim_on)
}

/// Hanging up shares the aim's key (right mouse). The game has no aim while the phone is out, but both
/// actions can be on for a moment around a call: a press that aims never hangs up.
/// `aim_key`: whether the key is the aim's too.
fn hangup_masked(action: u32, aim_key: bool, aim_press: bool) -> bool {
    static HANG_UP: OnceLock<u32> = OnceLock::new();
    aim_press && aim_key && action == *HANG_UP.get_or_init(|| action_hash("INPUT_PHONE_NOTIFICATION_REJECT"))
}

/// With the binoculars in the hand the aim key raises them and does not also lock on to talk. On a controller both are
/// LT and the game picks the binoculars; from two sources the lock-on wins near people and they never come up.
fn lockon_masked(action: u32, aim_key: bool, binoculars: bool) -> bool {
    binoculars && aim_key && action == lockon_hash()
}

/// While aiming the mouse wheel is the scope's zoom: it does not also swap the items in the hands.
fn swap_wheel_masked(action: u32, vk: u32, aiming: bool) -> bool {
    static SWAP: OnceLock<u32> = OnceLock::new();
    aiming && matches!(vk, WHEEL_UP_VK | WHEEL_DOWN_VK) && action == *SWAP.get_or_init(|| action_hash("INPUT_ITEM_HAND_SWAP"))
}

/// The accept buttons: in pool's aim the fire button (left mouse) is not one of them.
fn is_accept_action(action: u32) -> bool {
    static A: OnceLock<[u32; 3]> = OnceLock::new();
    action != 0 && A.get_or_init(|| ["INPUT_FRONTEND_ACCEPT", "INPUT_CURSOR_ACCEPT", "INPUT_GAME_MENU_ACCEPT"].map(action_hash)).contains(&action)
}

fn axis_bindings() -> &'static [(u32, u32)] {
    static A: OnceLock<Vec<(u32, u32)>> = OnceLock::new();
    A.get_or_init(|| {
        let text = larp_hle::native::bindings_text().unwrap_or_default();
        let mut hashes: Vec<u32> = Vec::new();
        for line in text.lines() {
            let line = line.split(['#', ';']).next().unwrap_or("").trim();
            let Some((name, _)) = line.split_once('=') else { continue };
            let mut words = name.split_whitespace();
            let (Some(kw), Some(action), None) = (words.next(), words.next(), words.next()) else { continue };
            if !kw.eq_ignore_ascii_case("AXIS") || !action.to_ascii_uppercase().starts_with("INPUT_") {
                continue;
            }
            let hash = action_hash(action);
            if hashes.len() < AXIS_MAX && !hashes.contains(&hash) {
                hashes.push(hash);
            }
        }
        for hash in pool_axes().iter().map(|a| a.0).chain(*dial_axes()).chain(*glide_axes()) {
            if hashes.len() < AXIS_MAX && !hashes.contains(&hash) {
                hashes.push(hash);
            }
        }
        let out: Vec<(u32, u32)> = hashes.into_iter().zip(AXIS_BASE..).collect();
        let txt: Vec<String> = out.iter().map(|(h, s)| format!("{h:#010x} -> {s:#x}")).collect();
        tracing::info!(axes = %txt.join("; "), "native input: per-action stick axes");
        out
    })
}

fn axis_source_for(hash: u32) -> Option<u32> {
    axis_bindings().iter().find(|a| a.0 == hash).map(|a| a.1)
}

/// How far off 0 the idle axis of pool's placement pair is held while the other is pushed. Live: with
/// the idle one at exactly 0 a single key moved nothing (0.001, 0.005 and 0.02 all move the ball
/// in a straight line); the title seems to read an exact 0 beside a pushed axis as no stick.
const POOL_PAIR_EPSILON: f32 = 0.005;

/// Whether a plus and a minus key of the axis `hash` is held.
fn axis_held(hash: u32, held: &dyn Fn(u32) -> bool) -> (bool, bool) {
    native_live::read(|live| {
        let any = |keys: &[u32]| keys.iter().any(|&vk| held(vk) && !crate::nitrous::masked(live, vk));
        live.axes.get(&hash).map_or((false, false), |(plus, minus)| (any(plus), any(minus)))
    })
}

/// Whether the axis `hash` (its source number `n`) is pushed by a key or the mouse now.
fn axis_pushed(hash: u32, front: bool, held: &dyn Fn(u32) -> bool) -> bool {
    let (plus, minus) = axis_held(hash, held);
    plus || minus || (front && pool_left(hash).is_some_and(|v| v != 0.0))
}

/// The other axis of pool's placement pair.
fn placement_partner(hash: u32) -> Option<u32> {
    let [lr, ud] = [action_hash(POOL_AXES[0].0), action_hash(POOL_AXES[1].0)];
    if hash == lr { Some(ud) } else if hash == ud { Some(lr) } else { None }
}

/// Each frame: every per-action axis as plus - minus (analog, flags 3), while in front.
fn feed_axes() {
    let axes = axis_bindings();
    if axes.is_empty() {
        return;
    }
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the game's own function at its address in this build.
    let set: extern "win64" fn(usize, *mut f32, u32, *const u32, f32) = unsafe { std::mem::transmute(base + KBM_SET_SOURCE) };
    let front = our_window_in_front();
    // The wheel's virtual keys too, e.g. scrolling a menu's text.
    let held = |vk: u32| front && vk_down(vk);
    for &(hash, source) in axes {
        let (plus, minus) = axis_held(hash, &held);
        let n = (source - AXIS_BASE) as usize;
        let mut value = f32::from(u8::from(plus)) - f32::from(u8::from(minus));
        let stick = AXIS_STICK[n].load(Ordering::Relaxed);
        if value == 0.0 && let Some(mouse) = pool_left(hash) {
            value = mouse;
        }
        if value == 0.0 && let Some(axis) = dial_axes().iter().position(|&h| h == hash) {
            value = f32::from_bits(DIAL_FED[axis].load(Ordering::Relaxed));
        }
        if value == 0.0 && let Some(glide) = glide_value(hash) {
            value = glide;
        }
        if value == 0.0 && front && let Some(mouse) = crate::native_steer::axis(hash) {
            value = mouse;
        }
        if value == 0.0 && (stick == 1 || stick == 2) {
            value = f32::from_bits(POINT_FED[usize::from(stick - 1)].load(Ordering::Relaxed));
        }
        if value == 0.0 && stick != 0 && front {
            // pad_sticks: left x, y, right x, y.
            value = larp_hle::native::pad_sticks()[[2, 3, 0, 1][usize::from(stick - 1)]];
        }
        // Pool's placement: a stick axis that is exactly 0 beside the other one pushed is read as no
        // stick at all, so a single key moved nothing (only two at once did, a diagonal). A pad's
        // axis is never exactly 0; this one is a hair off it.
        if value == 0.0
            && let Some(partner) = placement_partner(hash)
            && axis_pushed(partner, front, &held)
        {
            value = POOL_PAIR_EPSILON;
        }
        let mut state = f32::from_bits(AXIS_STATE[n].load(Ordering::Relaxed));
        if state == value {
            continue;
        }
        let flags: u32 = 3;
        set(base + KBM_DEVICE, &mut state, source, &flags, value);
        AXIS_STATE[n].store(value.to_bits(), Ordering::Relaxed);
    }
}

/// Each frame: the lean action's "Axis" keys, plus - minus, as the pretend pad's left stick. On a
/// lift ([`LIFT_ACTIVE`]) the movement keys move it too: W raises, S lowers, as its prompt says.
fn feed_lean() {
    let lift = LIFT_ACTIVE.load(Ordering::Relaxed);
    let front = our_window_in_front();
    let held = |vk: u32| front && vk_down(vk);
    let (plus, minus) = axis_held(action_hash(LEAN_ACTION), &held);
    let [up, down] = native_live::read(|live| [0, 1].map(|n| live.moves[n].iter().any(|&vk| held(vk))));
    let back = plus || (lift && down);
    let forward = minus || (lift && up);
    let keys = f32::from(u8::from(back)) - f32::from(u8::from(forward));
    // No key leans: the mouse may ([`crate::native_steer`]).
    let mouse = if front && !back && !forward { crate::native_steer::lean() } else { 0.0 };
    let lean = if mouse == 0.0 { keys } else { mouse };
    crate::siren::leaned(lean);
    larp_hle::native::set_lean(lean);
}

/// A scissor lift is up: the lean action on with no throttle (on a bike or in a car the throttle is
/// on too). Its raise / lower is the lean, read from a pad's left stick only (live: W / S did nothing,
/// Shift raised it, and Ctrl, a controller's B, got off the lift instead of lowering it).
static LIFT_ACTIVE: AtomicBool = AtomicBool::new(false);

fn throttle_hash() -> u32 {
    static H: OnceLock<u32> = OnceLock::new();
    *H.get_or_init(|| action_hash("INPUT_VEH_ACCELERATE"))
}

/// A shop's or the wardrobe's tabs are on (from the mapping scan): the second pair of tab actions, which no
/// other menu turns on.
static SHOP_TABS_ACTIVE: AtomicBool = AtomicBool::new(false);

/// The tab actions whose lines name the keys, left and right, then the one that tells those menus.
fn shop_tab_hashes() -> &'static [u32; 3] {
    static H: OnceLock<[u32; 3]> = OnceLock::new();
    H.get_or_init(|| ["INPUT_GAME_MENU_TAB_LEFT", "INPUT_GAME_MENU_TAB_RIGHT", "INPUT_GAME_MENU_TAB_LEFT_ALT"].map(action_hash))
}

/// Each frame: those tabs' keys, as the pretend pad's shoulder buttons. The same actions fed as keys change
/// nothing there (live; a controller's own buttons do).
fn feed_shop_tabs() {
    let up = SHOP_TABS_ACTIVE.load(Ordering::Relaxed) && our_window_in_front();
    let held = |action: u32| up && native_live::read(|live| live.actions.get(&action).is_some_and(|a| a.keys.iter().any(|&vk| vk_down(vk))));
    let [left, right, _] = *shop_tab_hashes();
    larp_hle::native::set_shop_tabs(held(left), held(right));
}

/// The close aim (down the sights / optic) is on: on foot, not in vehicles.
static CLOSE_AIM_ACTIVE: AtomicBool = AtomicBool::new(false);

fn close_aim_hash() -> u32 {
    static H: OnceLock<u32> = OnceLock::new();
    *H.get_or_init(|| action_hash("INPUT_ACCURATE_AIM"))
}

/// The horn is on: in a vehicle. Its key as a key source only taps it (a short honk however long it is
/// held, live), so it holds the pretend pad's left stick click instead, which honks as long as it is held.
static HORN_ACTIVE: AtomicBool = AtomicBool::new(false);

fn horn_hash() -> u32 {
    static H: OnceLock<u32> = OnceLock::new();
    *H.get_or_init(|| action_hash("INPUT_VEH_HORN"))
}

/// On in a vehicle, one or the other.
const DRIVING_ACTIONS: [&str; 5] =
    ["INPUT_VEH_HEADLIGHT_NEXT", "INPUT_VEH_HORN", "INPUT_VEH_ACCELERATE", "INPUT_VEH_FLY_THROTTLE_UP", "INPUT_VEH_PUSHBIKE_PEDAL"];
static DRIVING: AtomicBool = AtomicBool::new(false);

/// In a vehicle or aiming, where the flashlight's key is the headlights' or the weapon flashlight's.
pub(crate) fn driving_or_aiming() -> bool {
    let held = || native_live::read(|live| live.buttons.get(&LT_SOURCE).is_some_and(|keys| keys.iter().any(|&vk| vk_down(vk))));
    DRIVING.load(Ordering::Relaxed) || pad_value(LT_SOURCE) > 0.3 || held()
}

/// The camera menu's key (D-pad down's) is held and went down in play, the phone away.
static CAMERA_MENU: AtomicBool = AtomicBool::new(false);
/// That key is held, wherever it went down.
static DOWN_HELD: AtomicBool = AtomicBool::new(false);
const DOWN_SOURCE: u32 = 0x3002;

fn cinematic_hash() -> u32 {
    static H: OnceLock<u32> = OnceLock::new();
    *H.get_or_init(|| action_hash("INPUT_CINEMATIC_CAM"))
}

/// The pretend pad's buttons for the camera. In the camera menu: D-pad down, and Menu for the cinematic
/// camera's key. Chosen by a key source, that camera starts with the menu left up, and the title then takes no
/// key at all, Esc included (live). In the cinematic view: the keys that leave it, the vehicle or the game.
fn camera_pad(live: &native_live::Live, menu: bool, cinematic: bool, photo: bool, down: impl Fn(u32) -> bool) -> u32 {
    let button = |source: u32| live.buttons.get(&source).is_some_and(|keys| keys.iter().any(|&vk| down(vk)));
    let mut out = 0;
    if menu {
        out |= 0x80;
        if live.actions.get(&cinematic_hash()).is_some_and(|a| a.keys.iter().any(|&vk| down(vk))) {
            out |= 0x1;
        }
    }
    if photo {
        // Zoom in / out, filter left / right: the D-pad's up, down, left, right.
        for (n, bit) in [0x40, 0x80, 0x100, 0x200].into_iter().enumerate() {
            if live.photo[n].iter().any(|&vk| down(vk)) {
                out |= bit;
            }
        }
    }
    if cinematic {
        for &(bit, source, name) in &NATIVE_PAD {
            if matches!(name, "DpadDown" | "LB" | "Y" | "Menu") && button(source) {
                out |= bit;
            }
        }
    }
    out
}

/// In a shop's camera list: `ShopListUp` / `ShopListDown` as the D-pad's up / down (0x40 / 0x80), the styles' list.
fn shop_pad(live: &native_live::Live, down: impl Fn(u32) -> bool) -> u32 {
    let held = |n: usize| live.shop_list[n].iter().any(|&vk| down(vk));
    (u32::from(held(0)) * 0x40) | (u32::from(held(1)) * 0x80)
}

fn next_camera_hash() -> u32 {
    static H: OnceLock<u32> = OnceLock::new();
    *H.get_or_init(|| action_hash("INPUT_NEXT_CAMERA"))
}

/// With the camera menu's key held, the cinematic camera's key is the pad's Menu only: not its other uses
/// (R is X's too). The next camera's key (Space) is that action only, not A's jump or the handbrake.
fn camera_menu_masked(live: &native_live::Live, action: u32, vk: u32, menu: bool) -> bool {
    let has = |hash: u32| live.actions.get(&hash).is_some_and(|a| a.keys.contains(&vk));
    menu && (has(cinematic_hash()) || (action != next_camera_hash() && has(next_camera_hash())))
}

/// The key the camera menu's Menu button prompt shows: the cinematic camera's, which is that button there.
pub(crate) fn camera_menu_key() -> Option<u8> {
    if !CAMERA_MENU.load(Ordering::Relaxed) {
        return None;
    }
    native_live::read(|live| live.actions.get(&cinematic_hash())?.keys.first().and_then(|&key| u8::try_from(key).ok()))
}

/// The button keys for the prompts while the camera menu is up: its markers are on LB / RB, which there follow
/// the menu tab keys (`INPUT_FRONTEND_LB` / `_RB`, Q / E), as in any menu.
pub(crate) fn camera_menu_tab_keys() -> Option<Vec<(larp_core::pad::PadControl, Vec<u8>)>> {
    use larp_core::pad::PadControl as P;
    if !CAMERA_MENU.load(Ordering::Relaxed) {
        return None;
    }
    let tab = |name: &str| native_live::read(|live| live.actions.get(&action_hash(name))?.keys.first().and_then(|&k| u8::try_from(k).ok()));
    let mut keys = PROMPT_KEYS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    for (control, name) in [(P::LeftShoulder, "INPUT_FRONTEND_LB"), (P::RightShoulder, "INPUT_FRONTEND_RB")] {
        if let Some(key) = tab(name) {
            keys.retain(|k| k.0 != control);
            keys.push((control, vec![key]));
        }
    }
    Some(keys)
}

/// Each frame: [`camera_pad`].
fn feed_camera_pad() {
    static WAS: AtomicBool = AtomicBool::new(false);
    let front = our_window_in_front();
    let cinematic = larp_hle::vehicle::is_true_cinematic_camera_active();
    if WAS.swap(cinematic, Ordering::Relaxed) != cinematic {
        tracing::info!(on = cinematic, "native input: cinematic camera");
    }
    let buttons = native_live::read(|live| {
        let held = front && live.buttons.get(&DOWN_SOURCE).is_some_and(|keys| keys.iter().any(|&vk| vk_down(vk)));
        // Not with the phone out: its down is this button too, and has a key of its own. Only the press asks.
        let play = || larp_hle::native::mouse_captured() && !larp_hle::native::shop_menu() && !PHONE_OUT.load(Ordering::Relaxed) && !PHONE_IN_HAND.load(Ordering::Relaxed);
        let menu = held && (CAMERA_MENU.load(Ordering::Relaxed) || (!DOWN_HELD.load(Ordering::Relaxed) && play()));
        DOWN_HELD.store(held, Ordering::Relaxed);
        CAMERA_MENU.store(menu, Ordering::Relaxed);
        let shop = if front && larp_hle::native::shop_menu() { shop_pad(live, vk_down) } else { 0 };
        camera_pad(live, menu, front && cinematic, front && viewfinder(), vk_down) | shop
    });
    larp_hle::native::set_camera_pad(buttons);
}

/// Whether the window in front belongs to this process (the game's).
pub(crate) fn our_window_in_front() -> bool {
    // Every key native input reads goes through this: none while the F10 menu is up.
    if larp_hle::native::blocked() {
        return false;
    }
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    // SAFETY: plain queries.
    unsafe {
        let window = GetForegroundWindow();
        let mut pid = 0u32;
        GetWindowThreadProcessId(window, &mut pid);
        !window.is_null() && pid == windows_sys::Win32::System::Threading::GetCurrentProcessId()
    }
}

fn native_bindings() -> &'static [Native] {
    static B: OnceLock<Vec<Native>> = OnceLock::new();
    B.get_or_init(|| {
        let text = larp_hle::native::bindings_text().unwrap_or_default();
        let mut out: Vec<Native> = Vec::new();
        let mut moves = [false; 4]; // up, down, left, right: has a line
        for line in text.lines() {
            let line = line.split(['#', ';']).next().unwrap_or("").trim();
            let Some((name, keys)) = line.split_once('=') else { continue };
            let name = name.trim();
            let srcs: Vec<u32> = keys.split(',').flat_map(key_sources).collect();
            if srcs.is_empty() && pad_source(name).is_none() {
                continue;
            }
            if let Some(d) = ["MoveUp", "MoveDown", "MoveLeft", "MoveRight"].iter().position(|n| n.eq_ignore_ascii_case(name)) {
                moves[d] = true;
                continue;
            }
            let target = if name.eq_ignore_ascii_case("LT") {
                Some((larp_hle::native::NATIVE_LT, LT_SOURCE))
            } else if name.eq_ignore_ascii_case("RT") {
                Some((larp_hle::native::NATIVE_RT, RT_SOURCE))
            } else {
                NATIVE_PAD.iter().find(|p| p.2.eq_ignore_ascii_case(name)).map(|p| (p.0, p.1))
            };
            if let Some((bit, source)) = target {
                out.push((source, bit, srcs.into_iter().map(|s| (s, NO_SOURCE)).collect()));
            }
        }
        // The Menu button is placed even with no line: Esc always works it.
        if !out.is_empty() && !out.iter().any(|b| b.0 == native_live::MENU_SOURCE) {
            out.push((native_live::MENU_SOURCE, 0x1, Vec::new()));
        }
        if moves.iter().all(|&m| m) {
            // The keys as two analog sources of the KBM device ([`feed_movement`]).
            out.push((LEFT_X, larp_hle::native::NATIVE_LEFT_STICK, vec![(MOVE_X, NO_SOURCE)]));
            out.push((LEFT_Y, larp_hle::native::NATIVE_LEFT_STICK, vec![(MOVE_Y, NO_SOURCE)]));
            // The right stick's entries take the wheel's pointing (only non-zero while the
            // wheel key is held, or a delta-mode minigame's counts).
            out.push((RIGHT_X, 0, vec![(WHEEL_X, NO_SOURCE)]));
            out.push((RIGHT_Y, 0, vec![(WHEEL_Y, NO_SOURCE)]));
        } else {
            tracing::warn!("native input: MoveUp, MoveDown, MoveLeft and MoveRight each need a line with a known key; the keyboard does not move the player");
        }
        let txt: Vec<String> = out.iter().map(|(s, _, k)| format!("{s:#x}<-{k:x?}")).collect();
        tracing::info!(path = %larp_hle::native::bindings_file().display(), bindings = %txt.join(" "), "native input: native bindings (pad source <- (source, second))");
        out
    })
}

/// The KBM device's mouse button sources: Mouse1 (left) .. Mouse5, as
/// `key_sources` names them. (0x1008/0x1009 wheel, 0x100a/0x100b and
/// 0x2000/0x2001 movement are the device's own, fed 0 by its update 0x5457890.)
const MOUSE_SOURCES: [(u32, i32); 5] = [(0x1000, 0x01), (0x1001, 0x02), (0x1002, 0x04), (0x1003, 0x05), (0x1004, 0x06)];
const KBM_SET_SOURCE: usize = 0xa7_5a50;
const KBM_DEVICE: usize = 0x9ab_1bc0;
static MOUSE_STATE: [AtomicU32; 5] = [const { AtomicU32::new(0) }; 5];

/// Each frame on the input-update thread: the mouse buttons into the KBM
/// device as its own sources, through the device's own set-source function
/// `0xa75a50(device, &state, source, &flags, value)` (sends an event to the
/// device's listeners, the control system, when the value changes) - the path
/// its update feeds the wheel and movement through. Only while the game holds
/// the mouse (gameplay); in menus the menu mouse keeps clicks.
fn feed_mouse_buttons() {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the game's own function at its address in this build.
    let set: extern "win64" fn(usize, *mut f32, u32, *const u32, f32) = unsafe { std::mem::transmute(base + KBM_SET_SOURCE) };
    // Not with the F10 menu up or another window in front: the buttons are let go.
    let captured = larp_hle::native::mouse_captured() && our_window_in_front();
    // The gym's tap (`GymTap`, the left mouse): in a set the pretend pad's A (`INPUT_SCRIPT_RDOWN`, the cardio machines'
    // spammed press and the weights' push harder), so a set plays one-handed on the mouse. A pad button, not an action
    // line: the action is every script's A ([`larp_hle::native::set_gym_tap`]).
    let tap = native_live::read(|live| live.gym_tap.iter().any(|&vk| vk_down(vk)));
    larp_hle::native::set_gym_tap(captured && GYM_ACTIVE.load(Ordering::Relaxed) && tap);
    for (n, &(source, vk)) in MOUSE_SOURCES.iter().enumerate() {
        // SAFETY: a plain query.
        let mut down = captured && unsafe { GetAsyncKeyState(vk) } < 0;
        // Nor when it went down as another thing's key, with a modifier.
        down &= crate::chords::held(vk as u32, key_down);
        // Pool's aim: the left mouse is not the title's own button 0x1000 either (the power is RT's).
        down &= !(vk == 0x01 && stroke_aiming());
        // The gym's set: the left mouse does nothing and the right one is the set only (both triggers' depth).
        down &= !(vk <= 0x02 && GYM_ACTIVE.load(Ordering::Relaxed));
        // The grinder's trigger is held part way: the button is the pretend pad's only.
        down &= !(GRIND_ACTIVE.load(Ordering::Relaxed) && native_live::read(|live| live.buttons.get(&RT_SOURCE).is_some_and(|keys| keys.contains(&(vk as u32)))));
        down &= !crate::vehicle_menu::took(vk as u32);
        down &= !crate::phone_overlay::takes(vk as u32);
        down &= !native_live::read(|live| crate::native_steer::masked(live, vk as u32) || crate::nitrous::masked(live, vk as u32));
        down &= !native_live::read(|live| crate::middle_finger::taken(live, 0, vk as u32));
        down |= captured && native_live::read(|live| crate::middle_finger::stands_for(live, None, vk as u32));
        let value: f32 = if down { 1.0 } else { 0.0 };
        let held = f32::from_bits(MOUSE_STATE[n].load(Ordering::Relaxed));
        if held == value {
            continue;
        }
        // Pressed 7 / released 0xb, as the keyboard's events (0x43a1890).
        let flags: u32 = if down { 7 } else { 0xb };
        let mut state = held;
        set(base + KBM_DEVICE, &mut state, source, &flags, value);
        MOUSE_STATE[n].store(value.to_bits(), Ordering::Relaxed);
    }
}


/// The value (key + 8) of `key`'s source record, found or made by the game's
/// own find-or-insert; checked to hold `key`.
fn record_value(find_insert: extern "win64" fn(usize, *mut u8, *const u32) -> usize, base: usize, key: u32) -> Option<u64> {
    let mut out = [0u8; 0x40];
    find_insert(base + SOURCES_CAP, out.as_mut_ptr(), &key);
    let gbase = u64::from_le_bytes(out[0..8].try_into().unwrap());
    let idx = u64::from(u32::from_le_bytes(out[0xc..0x10].try_into().unwrap()));
    if gbase == 0 {
        return None;
    }
    let val = gbase + (idx >> 4) * 0x790 + (idx & 0xf) * 0x78 + 0x18;
    let k = copy(val - 8, 4)?;
    (rd_u32(&k, 0) == key).then_some(val)
}

/// Whether the record list at `list` ({cap, count, ptr}) holds mapping `m`.
fn list_has(list: u64, m: u64) -> bool {
    let Some(h) = copy(list, 0x10) else { return true }; // unreadable: never append
    let (n, p) = (rd_u32(&h, 4) as usize, rd_u64(&h, 8));
    if n == 0 {
        return false;
    }
    if n > 4096 {
        return true;
    }
    copy(p, n * 8).is_none_or(|l| (0..n).any(|q| rd_u64(&l, q * 8) == m))
}

/// The game's controller preset, from its Jump and Aim mappings ([`crate::presets`]). A new preset rebuilds
/// the game's mappings, which this walk then binds afresh.
fn note_preset(c: &[u8], count: usize, cands: &[u64]) {
    let (jump, aim) = (crate::presets::jump_hash(), crate::presets::aim_hash());
    let (mut on_jump, mut on_aim) = (None, None);
    for &m in cands {
        let Some(mb) = copy(m, 0x18 + 2) else { continue };
        let ctl = usize::from(u16::from_le_bytes([mb[0x18], mb[0x19]]));
        if ctl >= count {
            continue;
        }
        let hash = rd_u32(&c[ctl * CONTROL_SIZE..(ctl + 1) * CONTROL_SIZE], 0x128);
        let slot = if hash == jump { &mut on_jump } else if hash == aim { &mut on_aim } else { continue };
        if slot.is_some() {
            continue;
        }
        let Some(sh) = copy(rd_u64(&mb, 0x10), 0x10) else { continue };
        let (cnt, eptr) = (rd_u32(&sh, 4) as usize, rd_u64(&sh, 8));
        if cnt == 0 || cnt > 32 {
            continue;
        }
        let Some(e) = copy(eptr, cnt * 12) else { continue };
        // First and second sources: a pad button may be either once native input has bound the set.
        *slot = Some((0..cnt).flat_map(|j| [rd_u32(&e, j * 12), rd_u32(&e, j * 12 + 4)]).collect::<Vec<u32>>());
        if on_jump.is_some() && on_aim.is_some() {
            break;
        }
    }
    if let Some(preset) = crate::presets::detect(on_jump.as_deref(), on_aim.as_deref()) && crate::presets::set(preset) {
        tracing::info!(?preset, "native input: the game's controller preset; keys keep their actions on it");
    }
}

fn bind_keyboard() {
    let table = native_bindings();
    if table.is_empty() {
        return;
    }
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the game's own functions at their checked addresses (this build).
    let (lock, unlock) = unsafe { (std::mem::transmute::<usize, extern "win64" fn(usize)>(base + LOCK_FN), std::mem::transmute::<usize, extern "win64" fn(usize)>(base + UNLOCK_FN)) };
    let alloc: extern "win64" fn(usize, usize) -> usize = unsafe { std::mem::transmute(base + GAME_ALLOC) };
    let find_insert: extern "win64" fn(usize, *mut u8, *const u32) -> usize = unsafe { std::mem::transmute(base + MAP_FIND_INSERT) };
    let append: extern "win64" fn(usize, usize, usize) = unsafe { std::mem::transmute(base + LIST_APPEND) };
    lock(base + SYSTEM_LOCK);
    // Every bound key gets its source record NOW, before any set names it: the
    // game's per-source walk (0xeeae10) looks up a mapping's other sources with
    // find-or-insert while it still holds a pointer into the map; inserting a
    // key's first record there can grow the map and leave that pointer dangling
    // (seen as a crash at 0xee8e15 with no listing of ours).
    let _ = action_bindings();
    let presses = PRESSES.lock().map_or(0, |c| c.len());
    let values = VALUES.lock().map_or(0, |c| c.len());
    for key in (0..presses).map(button_src).chain((0..values).map(value_src)) {
        let mut out = [0u8; 0x40];
        find_insert(base + SOURCES_CAP, out.as_mut_ptr(), &key);
    }
    for &(_, key) in axis_bindings() {
        let mut out = [0u8; 0x40];
        find_insert(base + SOURCES_CAP, out.as_mut_ptr(), &key);
    }
    for (_, _, pairs) in table {
        for &(first, second) in pairs {
            for key in [first, second] {
                if key != NO_SOURCE {
                    let mut out = [0u8; 0x40];
                    find_insert(base + SOURCES_CAP, out.as_mut_ptr(), &key);
                }
            }
        }
    }
    for key in [LOOK_X, LOOK_Y] {
        let mut out = [0u8; 0x40];
        find_insert(base + SOURCES_CAP, out.as_mut_ptr(), &key);
    }
    let (mut sets, mut added, mut listed, mut bits) = (0u64, 0u64, 0u64, 0u32);
    // The actions on this frame, by name hash (the gym's set is told by its own actions being on).
    let mut active: std::collections::HashSet<u32> = Default::default();
    // The source sets of the prying minigame's right trigger, for its prompt.
    let mut prying: std::collections::HashSet<u64> = Default::default();
    if let Some(h) = copy((base + CONTROLS_COUNT) as u64, 12) {
        let (count, cptr) = (rd_u32(&h, 0) as usize, rd_u64(&h, 4));
        if count > 0 && count < 100_000 && let Some(c) = copy(cptr, count * CONTROL_SIZE) {
            // Every mapping: those on the controls' own lists, and those the pad sources'
            // records list (context mappings, e.g. the car's: VEH_BRAKE's
            // active mapping was not on its control's list).
            let cands = mapping_candidates(base as u64, &c, count);
            note_preset(&c, count, &cands);
            {
                for m in cands {
                    let Some(mb) = copy(m, 0x48) else { continue };
                    let ctl = usize::from(u16::from_le_bytes([mb[0x18], mb[0x19]]));
                    if ctl >= count {
                        continue;
                    }
                    let obj = &c[ctl * CONTROL_SIZE..(ctl + 1) * CONTROL_SIZE];
                    let set = rd_u64(&mb, 0x10);
                    let Some(sh) = copy(set, 0x10) else { continue };
                    let (cap, cnt, eptr) = (rd_u32(&sh, 0) as usize, rd_u32(&sh, 4) as usize, rd_u64(&sh, 8));
                    if cnt == 0 || cnt > 32 || cap < cnt {
                        continue;
                    }
                    let Some(e) = copy(eptr, cnt * 12) else { continue };
                    let entries: Vec<(u32, u32, u32)> = (0..cnt).map(|j| (rd_u32(&e, j * 12), rd_u32(&e, j * 12 + 4), rd_u32(&e, j * 12 + 8))).collect();
                    // Keys this set should also hold: per pad button entry without a second source.
                    let mut want: Vec<(u32, u32, u32)> = Vec::new(); // (first, second, mode)
                    // Sticks (both classes): the pad entry itself takes the movement / wheel
                    // source (or a key) as its SECOND source, count unchanged. 0x41c26d0 then
                    // gives the larger of the two WITH its sign, as entry 0's result
                    // (appended entries' values were dropped, and growing the result
                    // array broke the mappings). Buttons of stage mappings likewise.
                    let vt_now = rd_u64(&mb, 0).wrapping_sub(base as u64);
                    // Keys bound to this ACTION by name (INPUT_... = key in the bindings: the
                    // control's +0x128 is joaat of its name).
                    note_pointing_mapping(m, ctl as u16, rd_u32(obj, 0x128));
                    if mb[0x41] == 1 {
                        active.insert(rd_u32(obj, 0x128));
                    }
                    let hash = rd_u32(obj, 0x128);
                    // The button as it is on Default, whose keys the bindings name ([`crate::presets`]).
                    let on_default = |src: u32| crate::presets::to_default(hash, src);
                    let pries = crate::prompt_rebind::PRYING.contains(&hash) && entries.iter().any(|x| x.0 == RT_SOURCE);
                    if pries {
                        prying.insert(set);
                    }
                    let named = if hash != 0 && native_live::read(|live| live.actions.contains_key(&hash)) { hash } else { 0 };
                    // "none" in its line: no pad-line keys for this action.
                    let blocked = action_blocked(rd_u32(obj, 0x128));
                    // A blocked action with a button beside its stick (a shop's tabs) keeps the stick the pad's;
                    // its keys go with the button, below.
                    let keeps_stick = blocked && axis_source_for(hash).is_none() && entries.iter().any(|x| !is_stick(x.0) && x.1 == NO_SOURCE && table.iter().any(|t| t.0 == on_default(x.0)));
                    let has_stick = !keeps_stick && entries.iter().any(|x| is_stick(x.0) && x.1 == NO_SOURCE && table.iter().any(|t| t.0 == on_default(x.0)));
                    // Plain mappings whose user reads the entry's own result (one slot per original entry): an
                    // appended entry never reaches it, so the key goes into the pad entry itself.
                    let by_result = vt_now == CLASS_PLAIN && reads_result(hash);
                    // On foot's fire keeps the pad's RT alone ([`foot_fire_actions`]).
                    if vt_now == CLASS_THRESHOLD && foot_fire_actions().contains(&hash) {
                        continue;
                    }
                    // Its pad RT entry already went to its stand-in ([`fire_shielded`]): nothing left to bind.
                    if shielded_set(set) {
                        continue;
                    }
                    if (has_stick && vt_now == CLASS_PLAIN) || by_result || vt_now == CLASS_STEPS || vt_now == CLASS_THRESHOLD {
                        for x in &entries {
                            if let Some(t) = table.iter().find(|t| t.0 == on_default(x.0)) {
                                bits |= t.1;
                            }
                        }
                        let preserve_stick = blocked || keeps_zoom_stick(hash);
                        if patch_seconds(m, &entries, table, alloc, vt_now == CLASS_PLAIN && !by_result, named, axis_source_for(hash), preserve_stick, hash == action_hash(LEAN_ACTION), hash) {
                            sets += 1;
                            added += 1;
                        }
                        continue;
                    }
                    // (pad source, stand-in): the stand-ins this mapping holds.
                    let mut mine: Vec<(u32, u32)> = Vec::new();
                    let mut own_given = false;
                    let mut own_source = None;
                    // A stand-in for a button the preset moved this action to: (its Default button, the stand-in).
                    let mut moved = None;
                    // Pad entries that give their place to the stand-in ([`fire_shielded`]): (entry, stand-in).
                    let mut replace: Vec<(usize, u32)> = Vec::new();
                    for (j, &(src, second, mode)) in entries.iter().enumerate() {
                        if second != NO_SOURCE || is_stick(src) {
                            continue;
                        }
                        let button = on_default(src);
                        let Some((_, bit, _)) = table.iter().find(|t| t.0 == button) else { continue };
                        bits |= bit;
                        // One stand-in per button, appended with the pad entry's mode; the
                        // first carries the action's own keys too.
                        let standin = Standin { button, action: named, own: named != 0 && !own_given };
                        let Some(source) = press_source(standin) else { continue };
                        if standin.own {
                            own_given = true;
                            own_source = Some(source);
                        }
                        if button != src && moved.is_none() {
                            moved = Some((button, source));
                        }
                        mine.push((src, source));
                        if fire_shielded(hash, button, blocked) {
                            note_press_pad(source, src);
                            replace.push((j, source));
                            continue;
                        }
                        if !entries.iter().any(|x| x.0 == source || x.1 == source) && !want.iter().any(|w| w.0 == source) {
                            want.push((source, NO_SOURCE, mode));
                        }
                    }
                    // No bound button to go with: the action's own keys alone. A combined value
                    // APPENDED as an entry of its own (as a second source, W did
                    // not drive VEH_ACCELERATE, while LMB, an appended entry, did).
                    if named != 0 && !own_given && vt_now == CLASS_PLAIN && let Some(source) = press_source(Standin { button: 0, action: named, own: true }) {
                        own_source = Some(source);
                        let pad_mode = entries.iter().find(|x| x.0 >= 0x3000 && !is_stick(x.0)).map_or(0, |x| x.2);
                        if !entries.iter().any(|x| x.0 == source || x.1 == source) {
                            want.push((source, NO_SOURCE, pad_mode));
                        }
                    }
                    // Their records before any set names them or any list is read.
                    for key in mine.iter().map(|m| m.1).chain(own_source) {
                        let mut out = [0u8; 0x40];
                        find_insert(base + SOURCES_CAP, out.as_mut_ptr(), &key);
                    }
                    if !want.is_empty() || !replace.is_empty() {
                        // A mapping (0x60, built by 0x1405630)
                        // keeps one 8-byte STATE per source entry (+0x48 cap, +0x4c count,
                        // +0x50 ptr, inline at +0x58), sized to its set's count; 0xee8c00
                        // evaluates entry n with state n (0xee9340 writes state+4), so
                        // growing the SHARED set overran every user's state array into
                        // the next mapping's vtable. Now: this mapping alone gets its own
                        // set (old entries + keys) and a state array of the same length.
                        let vtable = rd_u64(&mb, 0).wrapping_sub(base as u64);
                        if vtable == CLASS_STEPS {
                            // Stage mappings (0x1405930, evaluated by 0xee9550): their stages
                            // name set entries by index, so entries are not added; each pad
                            // entry gets the key as its SECOND source instead (the game
                            // combines the two, larger wins), the count unchanged.
                            if patch_seconds(m, &entries, table, alloc, false, 0, None, false, hash == action_hash(LEAN_ACTION), hash) {
                                sets += 1;
                                added += 1;
                            }
                            continue;
                        }
                        if vtable != CLASS_PLAIN {
                            continue;
                        }
                        let total = cnt + want.len();
                        let Some(st) = copy(m + 0x48, 0x10) else { continue };
                        let (st_cnt, st_ptr) = (rd_u32(&st, 4) as usize, rd_u64(&st, 8));
                        // The per-entry RESULT array (+0x28 cap, +0x2c count, +0x30 ptr, inline
                        // at +0x38): 0x41c2690 writes entry n's source and value there, only if
                        // n < its count (0x1405720 sizes it to the set, 0x00f000ff each). It is
                        // left as it is (growing it broke the mappings).
                        let Some(rs) = copy(m + 0x28, 0x10) else { continue };
                        let rs_cnt = rd_u32(&rs, 4) as usize;
                        if st_cnt != cnt || st_cnt > 32 || rs_cnt != cnt {
                            continue;
                        }
                        let Some(old_states) = copy(st_ptr, st_cnt * 8) else { continue };
                        // New states as the constructor makes them: (u64) owner+0x10.
                        let owner = rd_u64(&mb, 0x8);
                        let Some(ow) = copy(owner + 0x10, 4) else { continue };
                        let fresh = u64::from(rd_u32(&ow, 0));
                        let states = alloc(8, total * 8);
                        let new_set = alloc(8, 0x10 + total * 12);
                        if states == 0 || new_set == 0 {
                            continue;
                        }
                        // SAFETY: `states` and `new_set` are the game's fresh allocations of
                        // the sizes asked; the mapping is the game's, written on its input
                        // thread under its lock: the state array first (pointer, capacity,
                        // count), then the set pointer, so entries never outnumber states.
                        unsafe {
                            std::ptr::copy_nonoverlapping(old_states.as_ptr(), states as *mut u8, st_cnt * 8);
                            for j in st_cnt..total {
                                ((states + j * 8) as *mut u64).write_unaligned(fresh);
                            }
                            let hdr = new_set as *mut u32;
                            hdr.write_unaligned(total as u32);
                            hdr.add(1).write_unaligned(total as u32);
                            ((new_set + 8) as *mut u64).write_unaligned((new_set + 0x10) as u64);
                            let ents = new_set + 0x10;
                            std::ptr::copy_nonoverlapping(e.as_ptr(), ents as *mut u8, cnt * 12);
                            for &(j, source) in &replace {
                                ((ents + j * 12) as *mut u32).write_unaligned(source);
                            }
                            for (j, &(first, sec, mode)) in want.iter().enumerate() {
                                let at = (ents + (cnt + j) * 12) as *mut u32;
                                at.write_unaligned(first);
                                at.add(1).write_unaligned(sec);
                                at.add(2).write_unaligned(mode);
                            }
                            std::sync::atomic::fence(Ordering::Release);
                            ((m + 0x50) as *mut u64).write_volatile(states as u64);
                            ((m + 0x48) as *mut u32).write_volatile(total as u32);
                            ((m + 0x4c) as *mut u32).write_volatile(total as u32);
                            std::sync::atomic::fence(Ordering::Release);
                            ((m + 0x10) as *mut u64).write_volatile(new_set as u64);
                        }
                        if let Some(source) = own_source {
                            note_prompt_set(new_set, source, hash);
                        } else if let Some((button, source)) = moved {
                            note_moved_prompt_set(new_set, source, hash, button);
                        }
                        if pries {
                            prying.insert(new_set as u64);
                        }
                        if !replace.is_empty() {
                            note_shielded_set(new_set as u64);
                            tracing::info!(action = %format_args!("{hash:#010x}"), "native input: grab is off the left mouse's pretend RT (its own key and a controller's RT only)");
                        }
                        sets += 1;
                        added += want.len() as u64;
                    }
                    // Mirror the game's own listing: wherever the game lists this mapping
                    // under one of its pad buttons (record list A or B), list it under that
                    // button's keys in the same list. Contexts activated before the patch
                    // (boot menus, a cutscene that just started) otherwise never hear the
                    // keys. Only mappings the game itself listed (listing 232 unlisted
                    // ones left dangling pointers).
                    if mb[0x41] == 1 {
                        for &(src, source) in &mine {
                            let Some(pval) = record_value(find_insert, base, src) else { continue };
                            for which in 0..2u64 {
                                if !list_has(pval + which * 0x10, m) {
                                    continue;
                                }
                                let Some(kval) = record_value(find_insert, base, source) else { continue };
                                if !list_has(kval + which * 0x10, m) {
                                    append(kval as usize, (kval + which * 0x10) as usize, m as usize);
                                    listed += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Mappings for bound actions the game left without one (records first, then make).
    {
        if let Some(h) = copy((base + CONTROLS_COUNT) as u64, 12) {
            let (count, cptr) = (rd_u32(&h, 0) as usize, rd_u64(&h, 4));
            if let Some(c) = (count > 0 && count < 100_000).then(|| copy(cptr, count * CONTROL_SIZE)).flatten() {
                created_mappings_pass(base as u64, &c, count, alloc, find_insert, append);
            }
        }
    }
    unlock(base + SYSTEM_LOCK);
    crate::prompt_rebind::note_prying(prying);
    let other = no_dial_hashes().iter().any(|h| active.contains(h));
    let dial = !other && dial_axes().iter().all(|h| active.contains(h));
    larp_game::prompts::hook::show_left_stick_as_mouse(dial);
    if DIAL_ACTIVE.swap(dial, Ordering::Relaxed) != dial {
        tracing::info!(on = dial, "native input: turned left stick (the mouse in an arc, or the movement keys)");
    }
    for (n, on) in GLIDE_ACTIVE.iter().enumerate() {
        let now = glide_axes()[n * 2..][..2].iter().any(|h| active.contains(h));
        if on.swap(now, Ordering::Relaxed) != now && n > 0 {
            tracing::info!(on = now, "native input: the movement keys move a minigame's left stick, which stays where they leave it");
        }
    }
    GLIDE_WALK.store(active.contains(&action_hash("INPUT_MOVE_LR")), Ordering::Relaxed);
    let script_menu = script_menu_hashes().iter().any(|h| active.contains(h));
    SCRIPT_MENU.store(script_menu, Ordering::Relaxed);
    let gym = !script_menu && gym_hashes().iter().all(|h| active.contains(h));
    if GYM_ACTIVE.swap(gym, Ordering::Relaxed) != gym {
        tracing::info!(on = gym, "native input: gym set actions (in a set the left mouse is the tap, the pretend pad's A)");
    }
    let meditation = gym && active.contains(&meditation_hash());
    if MEDITATION_ACTIVE.swap(meditation, Ordering::Relaxed) != meditation {
        tracing::info!(on = meditation, "native input: meditation (the aim button holds both triggers, WASD and the mouse are the sticks)");
    }
    let rev = rev_on(|h| active.contains(&h));
    if REV_ACTIVE.swap(rev, Ordering::Relaxed) != rev {
        tracing::info!(on = rev, "native input: car scene gas (the gas key held, the mouse is how far down)");
    }
    let grind = crate::native_grind::grinds(|a| active.contains(&action_hash(&format!("INPUT_{a}"))));
    if GRIND_ACTIVE.swap(grind, Ordering::Relaxed) != grind {
        tracing::info!(on = grind, "native input: grinder (the attack button held, the mouse is how far down)");
    }
    GOLF_ACTIVE.store(golf_on(|h| active.contains(&h)), Ordering::Relaxed);
    crate::native_steer::set_drone(crate::native_steer::drone_on(|h| active.contains(&h)));
    SHOP_TABS_ACTIVE.store(active.contains(&shop_tab_hashes()[2]), Ordering::Relaxed);
    CLOSE_AIM_ACTIVE.store(active.contains(&close_aim_hash()), Ordering::Relaxed);
    HORN_ACTIVE.store(active.contains(&horn_hash()), Ordering::Relaxed);
    crate::nitrous::frame(BASE.load(Ordering::Relaxed), active.contains(&horn_hash()), horn_hash());
    crate::wheel_keys::set_allowed(active.contains(&action_hash("INPUT_OPEN_WHEEL_MENU")));
    DRIVING.store(DRIVING_ACTIONS.iter().any(|a| active.contains(&action_hash(a))), Ordering::Relaxed);
    // The camera (phone or photo mode) is the phone out in the title's terms, but there the mouse, the left button and the
    // wheel are the camera's: no finger on a screen.
    let camera_up = camera_up(|a| active.contains(&action_hash(a)));
    PHONE_OUT.store(phone_out(|a| active.contains(&action_hash(a))), Ordering::Relaxed);
    PHONE_IN_HAND.store(phone_in_hand(|a| active.contains(&action_hash(a))), Ordering::Relaxed);
    PHONE_OPENS.store(active.contains(&action_hash("INPUT_PHONE")), Ordering::Relaxed);
    VIEWFINDER.store(camera_up, Ordering::Relaxed);
    let photo_mode = larp_hle::native::game_menu() && photo_mode_on(|a| active.contains(&action_hash(a)));
    if larp_hle::native::photo_mode() != photo_mode {
        larp_hle::native::set_photo_mode(photo_mode);
        tracing::info!(on = photo_mode, "native input: photo mode (the mouse turns its camera, the wheel zooms)");
    }
    FOOT_AIM_ACTIVE.store(active.contains(&action_hash("INPUT_AIM")), Ordering::Relaxed);
    LOCKON_ACTIVE.store(active.contains(&lockon_hash()), Ordering::Relaxed);
    let fire = active.contains(&foot_fire_actions()[0]);
    if !FOOT_FIRE_ACTIVE.swap(fire, Ordering::Relaxed) && fire {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!("native input: on foot, fire is the pretend pad's whole right trigger"));
    }
    LOOK_ON.store(active.contains(&action_hash("INPUT_LOOK_LR")), Ordering::Relaxed);
    LIFT_ACTIVE.store(active.contains(&action_hash(LEAN_ACTION)) && !active.contains(&throttle_hash()), Ordering::Relaxed);
    if bits != 0 {
        larp_hle::native::NATIVE_BUTTONS.fetch_or(bits, Ordering::Relaxed);
    }
    if sets + listed > 0 {
        tracing::info!(sets, entries = added, active_mappings_listed = listed, native_buttons = format_args!("{bits:#x}"), "native input: keyboard bindings written");
    }
}

/// Each frame (on the game's input-update thread, from the entry of `0x2232ff0`) the
/// game's own `0x41c9310(registry index 0)` = subscribe the control system to
/// the keyboard/mouse device. Idempotent in the game (an index already in one
/// of its 8 subscription slots returns at once). Only called once the game has
/// subscribed its own pad (slot 0 byte holds a registry index 1..31), so the
/// control system and its lock are built.
const SUBSCRIBE: usize = 0x41c_9310;
const SUBSCRIBE_ENTRY: [u8; 4] = [0x56, 0x57, 0x53, 0x48];
/// The control system's 8 subscription slots: 0x30 each, device index byte at +0x28 (0xff free).
const SUB_SLOTS: usize = 0xab7_a0c0;
static KBM_SUBSCRIBED: AtomicBool = AtomicBool::new(false);

fn subscribe_keyboard() {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: bytes of the mapped title's .data (always mapped).
    let slots: [u8; 8] = std::array::from_fn(|n| unsafe { ((base + SUB_SLOTS + n * 0x30 + 0x28) as *const u8).read_volatile() });
    let pad = slots.iter().any(|s| (1..0x20).contains(s));
    if pad && slots.contains(&0) {
        if !KBM_SUBSCRIBED.swap(true, Ordering::AcqRel) {
            tracing::info!(slots = ?slots, "native input: keyboard/mouse subscribed to the control system");
        }
        return;
    }
    if KBM_SUBSCRIBED.swap(false, Ordering::AcqRel) {
        tracing::info!(slots = ?slots, "native input: keyboard subscription gone (the game reset its slots); subscribing again");
    }
    // Wait until the game itself has subscribed a pad (an index 1..31 in some slot).
    if !pad {
        return;
    }
    // SAFETY: the entry was checked at install; the game's own function, on its
    // own input thread, with a registry index it range-checks itself.
    let f: extern "win64" fn(u8) = unsafe { std::mem::transmute(base + SUBSCRIBE) };
    f(0);
}

/// The keys native-bindings.ini gives each controller button, for the key
/// pictures in the title's prompts (`larp_game::prompts::use_bound_keys`);
/// `None` unless native input is on (asked for and placed: after [`install`]).
pub fn prompt_keys() -> Option<Vec<(larp_core::pad::PadControl, Vec<u8>)>> {
    if !larp_hle::native::enabled() {
        return None;
    }
    let text = larp_hle::native::bindings_text()?;
    Some(prompt_keys_in(&text))
}

/// The button keys as the file has them now, for the prompts drawn after a
/// rebind (`prompt_rebind`).
pub static PROMPT_KEYS: std::sync::Mutex<Vec<(larp_core::pad::PadControl, Vec<u8>)>> = std::sync::Mutex::new(Vec::new());

/// A button line's pad source.
pub(crate) fn pad_source(name: &str) -> Option<u32> {
    if name.eq_ignore_ascii_case("LT") {
        Some(LT_SOURCE)
    } else if name.eq_ignore_ascii_case("RT") {
        Some(RT_SOURCE)
    } else {
        NATIVE_PAD.iter().find(|p| p.2.eq_ignore_ascii_case(name)).map(|p| p.1)
    }
}

/// Reads the bindings file again once it changed.
fn refresh_bindings() {
    if !native_live::refresh(pad_source) {
        return;
    }
    if let Some(keys) = prompt_keys() {
        *PROMPT_KEYS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = keys;
    }
}

fn prompt_keys_in(text: &str) -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    use larp_core::pad::PadControl as P;
    let names: [(&str, P); 22] = [
        ("A", P::A), ("B", P::B), ("X", P::X), ("Y", P::Y), ("LB", P::LeftShoulder), ("RB", P::RightShoulder),
        ("LS", P::LeftStick), ("RS", P::RightStick), ("Menu", P::Menu), ("View", P::View), ("DpadUp", P::Up),
        ("DpadDown", P::Down), ("DpadLeft", P::Left), ("DpadRight", P::Right), ("LT", P::LeftTrigger),
        ("RT", P::RightTrigger), ("MoveUp", P::LeftStickUp), ("MoveDown", P::LeftStickDown),
        ("MoveLeft", P::LeftStickLeft), ("MoveRight", P::LeftStickRight), ("LookUp", P::RightStickUp),
        ("LookDown", P::RightStickDown),
    ];
    let mut out: Vec<(P, Vec<u8>)> = Vec::new();
    for line in text.lines() {
        let line = line.split(['#', ';']).next().unwrap_or("").trim();
        let Some((name, keys)) = line.split_once('=') else { continue };
        let Some(&(_, control)) = names.iter().find(|(n, _)| n.eq_ignore_ascii_case(name.trim())) else { continue };
        // As virtual keys for the pictures: the mouse's buttons 1/2/4/5/6, Shift/Ctrl/Alt as one key.
        let vks: Vec<u8> = keys
            .split(',')
            // Of a key with a modifier the key: a cap has one name.
            .filter_map(|k| key_sources(k.rsplit('+').next().unwrap_or(k)).first().copied())
            .map(|s| match s {
                0x1000 => 0x01,
                0x1001 => 0x02,
                0x1002 => 0x04,
                0x1003 => 0x05,
                0x1004 => 0x06,
                0xa0 => 0x10,
                0xa2 => 0x11,
                0xa4 => 0x12,
                other => other as u8,
            })
            .collect();
        if !vks.is_empty() {
            out.push((control, vks));
        }
    }
    // Esc always pauses: it is the Pause prompt's key.
    let esc = native_live::VK_ESC as u8;
    match out.iter_mut().find(|k| k.0 == P::Menu) {
        Some(menu) => menu.1.insert(0, esc),
        None => out.push((P::Menu, vec![esc])),
    }
    out
}

/// Mapping classes (vtable RVAs): plain (0x60, ctor 0x1405630, evaluated by
/// 0xee8c00) and stages (0x78, ctor 0x1405930, 0xee9550: stages from the
/// owner name set entries by index, e.g. the menus' press-and-repeat).
const CLASS_PLAIN: u64 = 0x65b_4c80;
const CLASS_STEPS: u64 = 0x65b_4e00;
/// Threshold mappings (0x50, ctor 0x575aec0, evaluated by 0xeeb2d0): fire when an entry's VALUE
/// reaches +0x4c (INPUT_ATTACK on the trigger); no per-entry arrays, result array of 1. Keys go
/// in as combined value copies in the second-source slot, as for stage mappings.
const CLASS_THRESHOLD: u64 = 0x65b_4f20;

/// Plain mappings read by their entries' own results, not by the combined value: a key appended as an entry of its own
/// is fed and still ignored (the result array keeps the original count). The on-foot middle finger: the controller's RB
/// while locked on to someone (no name found for its hash). Such a mapping takes our stand-in as its entry's first
/// source and the pad's button as its second ([`patch_seconds`]), and the stand-in's record says the controller's
/// button ([`label_as_button`]).
const BY_RESULT: [u32; 1] = [0xe2b5_57a3];

fn reads_result(hash: u32) -> bool {
    BY_RESULT.contains(&hash)
}

/// A source's record carries `(source << 8) | device` at +0x28 (the device's registry index: 0 the keyboard / mouse,
/// 1 the pad), written by the setter (0xa75a50) at each change and copied into the mapping's result. The users of
/// [`BY_RESULT`] actions ignore a keyboard / mouse one, so our stand-in `key`'s record says the controller's `button`
/// (the pad's own record says it only while the real button is down). The value stays ours (+0x34).
fn label_as_button(base: usize, key: u32, button: u32) {
    // SAFETY: the game's own functions at their checked addresses (this build); its input thread.
    let (lock, unlock) = unsafe { (std::mem::transmute::<usize, extern "win64" fn(usize)>(base + LOCK_FN), std::mem::transmute::<usize, extern "win64" fn(usize)>(base + UNLOCK_FN)) };
    let find_insert: extern "win64" fn(usize, *mut u8, *const u32) -> usize = unsafe { std::mem::transmute(base + MAP_FIND_INSERT) };
    lock(base + SYSTEM_LOCK);
    if let Some(ours) = record_value(find_insert, base, key) {
        // SAFETY: the record of a source of ours, found just now under the game's lock.
        unsafe { ((ours + 0x28) as *mut u32).write_volatile(button << 8 | 1) };
    }
    unlock(base + SYSTEM_LOCK);
}

/// A bike's lean, on the left stick's up / down.
const LEAN_ACTION: &str = "INPUT_VEH_MOVE_UD";

/// The stick sources: left (movement) and right (camera; the weapon wheel).
fn is_stick(src: u32) -> bool {
    matches!(src, LEFT_X | LEFT_Y | RIGHT_X | RIGHT_Y)
}

/// Scope zoom shares the left stick with movement, but must not inherit the keyboard's WASD axis (`109 13eab9d`).
fn keeps_zoom_stick(hash: u32) -> bool {
    static ZOOM: OnceLock<[u32; 3]> = OnceLock::new();
    ZOOM.get_or_init(|| {
        [
            "INPUT_SNIPER_ZOOM",
            "INPUT_SNIPER_ZOOM_IN_ONLY",
            "INPUT_SNIPER_ZOOM_OUT_ONLY",
        ]
        .map(action_hash)
    })
    .contains(&hash)
}

/// Scope zoom's directional pad actions use the wheel binding, not their default D-pad keys (`109 a4dec3d`).
pub(crate) fn blocks_scope_zoom_pad_keys(hash: u32) -> bool {
    static ZOOM: OnceLock<[u32; 2]> = OnceLock::new();
    ZOOM.get_or_init(|| {
        [
            "INPUT_SNIPER_ZOOM_IN_SECONDARY",
            "INPUT_SNIPER_ZOOM_OUT_SECONDARY",
        ]
        .map(action_hash)
    })
    .contains(&hash)
}

#[cfg(test)]
mod zoom_stick_tests {
    use super::{action_hash, blocks_scope_zoom_pad_keys, keeps_zoom_stick};

    #[test]
    fn scope_zoom_keeps_its_stick_without_disabling_wasd_movement() {
        for action in [
            "INPUT_SNIPER_ZOOM",
            "INPUT_SNIPER_ZOOM_IN_ONLY",
            "INPUT_SNIPER_ZOOM_OUT_ONLY",
        ] {
            assert!(keeps_zoom_stick(action_hash(action)), "{action}");
        }
        assert!(!keeps_zoom_stick(action_hash("INPUT_MOVE_UD")));
        assert!(!keeps_zoom_stick(action_hash("INPUT_MOVE_UP_ONLY")));
    }

    #[test]
    fn only_scope_zoom_secondary_actions_drop_their_pad_keys() {
        assert!(blocks_scope_zoom_pad_keys(action_hash("INPUT_SNIPER_ZOOM_IN_SECONDARY")));
        assert!(blocks_scope_zoom_pad_keys(action_hash("INPUT_SNIPER_ZOOM_OUT_SECONDARY")));
        assert!(!blocks_scope_zoom_pad_keys(action_hash("INPUT_SNIPER_ZOOM")));
        assert!(!blocks_scope_zoom_pad_keys(action_hash("INPUT_MOVE_UP_ONLY")));
    }
}

/// Tells the prompts that the source set at `set` is a mapping of `action`, which the game's preset moved off
/// `button`: they show that button's key, fed as source `own`.
fn note_moved_prompt_set(set: usize, own: u32, action: u32, button: u32) {
    crate::prompt_rebind::note_button(set as u64, own, action, &format!("{action:#010x}"), button);
}

/// Tells the prompts that the source set at `set` is a mapping of `action`,
/// which has a line of its own, fed as source `own`.
fn note_prompt_set(set: usize, own: u32, action: u32) {
    let name = action_bindings()
        .iter()
        .find(|a| a.0 == action)
        .map_or_else(|| format!("{action:#010x}"), |a| a.1.clone());
    crate::prompt_rebind::note(set as u64, own, action, &name);
}

/// A mapping gets its own copy of its set in which each bound pad entry with
/// no second source takes a SECOND source (`sticks_only`: stick entries only);
/// the count stays, so no array of the mapping changes. Stick entries take the
/// signed movement / wheel source, except a negative half (mode 1) of the left
/// stick, which takes its key (menu up did not take -1 there).
/// `true` if a copy was put in.
#[allow(clippy::too_many_arguments)]
fn patch_seconds(m: u64, entries: &[(u32, u32, u32)], table: &[Native], alloc: extern "win64" fn(usize, usize) -> usize, sticks_only: bool, action: u32, axis: Option<u32>, blocked: bool, lean: bool, hash: u32) -> bool {
    let mut changed = false;
    let mut shielded = false;
    let mut own_source = None;
    let mut moved = None;
    let new_entries: Vec<(u32, u32, u32)> = entries
        .iter()
        .map(|&(src, second, mode)| {
            if second != NO_SOURCE || (sticks_only && !is_stick(src)) {
                return (src, second, mode);
            }
            // The button as it is on Default, whose keys the bindings name ([`crate::presets`]).
            let button = crate::presets::to_default(hash, src);
            // A bike's lean wheelies only from the pad's stick alone (not with a source of
            // ours, first or second): left as it is, its keys move that stick (feed_lean).
            if lean && button == LEFT_Y {
                return (src, second, mode);
            }
            // An action with its own axis keys ("Axis INPUT_.. = plus, minus"): its
            // left-stick entries take that signed source as their own (like moveX / moveY).
            if let (Some(axis), LEFT_X | LEFT_Y | RIGHT_X | RIGHT_Y) = (axis, src) {
                // Right-stick entries too; remember which right axis (mouse pointing
                // fallback in feed_axes when no key of the axis is held).
                if let Some(slot) = AXIS_STICK.get(axis.wrapping_sub(AXIS_BASE) as usize) {
                    match button {
                        RIGHT_X => slot.store(1, Ordering::Relaxed),
                        RIGHT_Y => slot.store(2, Ordering::Relaxed),
                        LEFT_X => slot.store(3, Ordering::Relaxed),
                        LEFT_Y => slot.store(4, Ordering::Relaxed),
                        _ => {}
                    }
                }
                changed = true;
                return (axis, NO_SOURCE, mode);
            }
            // A blocked action or scope zoom keeps its pad sticks (no WASD) unless it has its own axis.
            if blocked && is_stick(src) {
                return (src, second, mode);
            }
            // Buttons of stage mappings: one stand-in for the button's keys and the action's
            // own (one second-source slot per entry).
            if !sticks_only && !is_stick(src) {
                if action == 0 && !table.iter().any(|t| t.0 == button) {
                    return (src, second, mode);
                }
                // `button` even without keys of its own: [`feed_combos`] repeats the pad's (`src`, the button the
                // action is on now).
                let Some(source) = value_source(Standin { button, action, own: action != 0 }) else { return (src, second, mode) };
                note_value_pad(source, src);
                if action != 0 {
                    own_source = Some(source);
                } else if button != src && moved.is_none() {
                    moved = Some((button, source));
                }
                changed = true;
                // An action read by its entry's own result (the on-foot middle finger): ours first, the pad's
                // button second.
                if reads_result(action) {
                    return (source, src, mode);
                }
                // The grab: ours alone, which repeats a real controller's RT and never the pretend one.
                if fire_shielded(hash, button, blocked) {
                    shielded = true;
                    return (source, NO_SOURCE, mode);
                }
                return (src, source, mode);
            }
            let Some((_, _, pairs)) = table.iter().find(|t| t.0 == button) else { return (src, second, mode) };
            let Some(&(first, _)) = pairs.first() else { return (src, second, mode) };
            // Only stick entries are left here. A stick entry takes the signed source as its OWN
            // source (as a second source it only pushes positive, and the
            // half-axis entries, menu up among them, did not take a key or -1 either): the pad's
            // stick no longer drives these mappings (0xee9030 reads a single source's half by
            // its sign).
            changed = true;
            (stick_source_for_action(hash, first), NO_SOURCE, mode)
        })
        .collect();
    if !changed {
        return false;
    }
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the game's own function at its address in this build.
    let find_insert: extern "win64" fn(usize, *mut u8, *const u32) -> usize = unsafe { std::mem::transmute(base + MAP_FIND_INSERT) };
    for key in new_entries.iter().flat_map(|e| [e.0, e.1]).filter(|k| (VALUE_BASE..VALUE_BASE + STANDINS as u32).contains(k)) {
        let mut out = [0u8; 0x40];
        find_insert(base + SOURCES_CAP, out.as_mut_ptr(), &key);
    }
    let cnt = new_entries.len();
    let new_set = alloc(8, 0x10 + cnt * 12);
    if new_set == 0 {
        return false;
    }
    // SAFETY: the game's fresh allocation of that size; the mapping is the game's, written on
    // its input thread under its lock; same count, so its arrays stay as they are.
    unsafe {
        let hdr = new_set as *mut u32;
        hdr.write_unaligned(cnt as u32);
        hdr.add(1).write_unaligned(cnt as u32);
        ((new_set + 8) as *mut u64).write_unaligned((new_set + 0x10) as u64);
        for (j, &(a, b, c)) in new_entries.iter().enumerate() {
            let at = (new_set + 0x10 + j * 12) as *mut u32;
            at.write_unaligned(a);
            at.add(1).write_unaligned(b);
            at.add(2).write_unaligned(c);
        }
        std::sync::atomic::fence(Ordering::Release);
        ((m + 0x10) as *mut u64).write_volatile(new_set as u64);
    }
    if shielded {
        note_shielded_set(new_set as u64);
        tracing::info!(action = %format_args!("{hash:#010x}"), "native input: grab is off the left mouse's pretend RT (its own key and a controller's RT only)");
    }
    if let Some(source) = own_source {
        note_prompt_set(new_set, source, action);
    } else if let Some((button, source)) = moved {
        note_moved_prompt_set(new_set, source, hash, button);
    }
    true
}

/// Minigame mouse support. The table is `native_mouse_axes.tsv` (action, axis, mode), from
/// larpcity/larp#2092 (nicolasferreiraxn, keymap_mouse_axes.tsv). Actions that read the right
/// stick while a minigame runs: `Position` (hotwire right ring 0xbd2044f6 X / 0x1aaae62a Y, Slim
/// Jim) holds the mouse as the stick's position (accumulated, unit circle, stays when
/// the mouse stops; the weapon wheel's pointing). `Delta` feeds the mouse's motion each frame
/// and keeps the camera still. The game's own context switches the mapping on and off.
/// "MousePointing = INPUT_<name or 0xhash>, ..." (bindings) adds position-mode actions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PointMode {
    Position,
    Delta,
    Step,
    /// Position, only while the aim button (LT's keys) is held.
    Reel,
    /// The mouse wheel is the stick up / down, and the camera keeps still.
    Scroll,
    /// Position, pushed only while the attack button (RT's keys) is held: a twin-stick
    /// shooter fires wherever the stick leans, so the mouse picks the way and the button fires.
    Aim,
    /// Pool (billiards): the mouse's part is [`crate::native_pool`], while the aim button is held.
    Pool,
    /// A shop's camera (the barber's mirror): the mouse holds the stick where it leaves it ([`Turner`]), and the
    /// mouse buttons are the triggers (zoom) alone ([`shop_zoom_button`]).
    Turn,
}

/// Mouse counts from the middle to the stick's edge in `Turn` mode.
const TURN_FULL: f32 = 600.0;

/// `Turn` mode: the mouse moves a held stick position, which stays where the mouse leaves it (the shops' camera
/// follows the stick's lean and goes back when it is let go, which a mouse cannot hold).
#[derive(Default)]
struct Turner {
    at: [f32; 2],
    started: bool,
}

impl Turner {
    fn feed(&mut self, (dx, dy): (i32, i32)) -> [f32; 2] {
        // The first frame only starts: its counts are from before.
        if !std::mem::replace(&mut self.started, true) {
            return [0.0; 2];
        }
        for (at, counts) in self.at.iter_mut().zip([dx, dy]) {
            *at += counts as f32 / TURN_FULL;
        }
        let len = self.at[0].hypot(self.at[1]);
        if len > 1.0 {
            self.at = self.at.map(|v| v / len);
        }
        self.at
    }
}

/// Whether a shop's camera has the mouse now: its camera screen (the tattoo parlor's turns left / right, the barber's
/// every way, the tuner's circles the car).
pub(crate) fn shop_mirror() -> bool {
    larp_hle::native::shop_menu() || pointing_active(false) == Some(PointMode::Turn)
}

/// The menus' back action.
const MENU_BACK: &str = "INPUT_GAME_MENU_CANCEL";

pub(crate) fn is_menu_back(action: u32) -> bool {
    static BACK: OnceLock<u32> = OnceLock::new();
    action == *BACK.get_or_init(|| action_hash(MENU_BACK))
}

/// In a shop's mirror the triggers zoom, held: a key on a trigger (the right mouse) is not also the way back there,
/// which keeps the controller button's own key (Ctrl).
fn shop_zoom_button(live: &native_live::Live, mirror: bool, action: u32, vk: u32) -> bool {
    mirror && is_menu_back(action) && [LT_SOURCE, RT_SOURCE].iter().any(|b| live.buttons.get(b).is_some_and(|keys| keys.contains(&vk)))
}

/// Mouse counts one move of a stepped menu takes.
const STEP_COUNTS: i32 = 90;
/// A move's push of the stick, then its rest: the title moves once per push.
const STEP_PUSH: std::time::Duration = std::time::Duration::from_millis(60);
const STEP_REST: std::time::Duration = std::time::Duration::from_millis(60);
/// A mouse still for this long starts its next move from nothing.
const STEP_PAUSE: std::time::Duration = std::time::Duration::from_millis(150);

/// `Step` mode: the mouse's motion as separate full pushes of the stick, one
/// axis at a time. Motion during a push and its rest is dropped, so no moves
/// queue up behind a quick sweep. Motion short of a move is forgotten once the
/// mouse pauses, so a leftover cannot turn a later nudge into a move.
struct Stepper {
    /// Mouse counts a move takes, its push and its rest.
    pace: (i32, std::time::Duration, std::time::Duration),
    moved: (i32, i32),
    push: [f32; 2],
    since: Option<std::time::Instant>,
    last: Option<std::time::Instant>,
}

impl Default for Stepper {
    fn default() -> Self {
        Self::paced(STEP_COUNTS, STEP_PUSH, STEP_REST)
    }
}

impl Stepper {
    const fn paced(counts: i32, push: std::time::Duration, rest: std::time::Duration) -> Self {
        Self { pace: (counts, push, rest), moved: (0, 0), push: [0.0; 2], since: None, last: None }
    }

    fn feed(&mut self, (dx, dy): (i32, i32), now: std::time::Instant) -> [f32; 2] {
        let (counts, push, rest) = self.pace;
        if let Some(since) = self.since {
            let age = now.duration_since(since);
            if age < push {
                return self.push;
            }
            if age < push + rest {
                return [0.0; 2];
            }
            self.since = None;
        }
        if (dx, dy) != (0, 0) && self.last.replace(now).is_some_and(|last| now.duration_since(last) >= STEP_PAUSE) {
            self.moved = (0, 0);
        }
        self.moved = (self.moved.0.saturating_add(dx), self.moved.1.saturating_add(dy));
        let across = self.moved.0.abs() >= self.moved.1.abs();
        let along = if across { self.moved.0 } else { self.moved.1 };
        if along.abs() < counts {
            return [0.0; 2];
        }
        let way = if along < 0 { -1.0 } else { 1.0 };
        self.push = if across { [way, 0.0] } else { [0.0, way] };
        (self.moved, self.since) = ((0, 0), Some(now));
        self.push
    }
}

/// The phone is out, on its home screen or in an app (not the camera's viewfinder): the phone's own zoom and
/// the menus' up are both on (recorded: the first comes and goes with the phone, the second is off in the viewfinder).
static PHONE_OUT: AtomicBool = AtomicBool::new(false);
/// The phone camera or photo mode is up (the shutter's action is on): the mouse is its stick, the wheel and the
/// photo keys its D-pad, and the left mouse a whole right trigger.
static VIEWFINDER: AtomicBool = AtomicBool::new(false);
/// The camera is up. Its shutter is on with the phone's home screen too, but there the action that opens the viewfinder
/// is as well (recorded: in the viewfinder that one is off).
fn camera_up(on: impl Fn(&str) -> bool) -> bool {
    on("INPUT_VIEWFINDER_TAKE_PHOTO") && !(on("INPUT_VIEWFINDER_ENTER") && on("INPUT_CELLPHONE_ZOOM"))
}
/// The phone is out with a screen to work: not its camera.
pub(crate) fn phone_out(on: impl Fn(&str) -> bool) -> bool {
    !camera_up(&on) && on("INPUT_CELLPHONE_ZOOM") && on("INPUT_GAME_MENU_UP")
}
/// The pause menu's photo mode: the one menu with the moving and the looking on beside a menu's own buttons (recorded:
/// the map has those buttons, play and the front end have the others).
fn photo_mode_on(on: impl Fn(&str) -> bool) -> bool {
    ["INPUT_LOOK_LR", "INPUT_MOVE_LR", "INPUT_MAP_MENU_ACCEPT", "INPUT_MAP_MENU_RS"].into_iter().all(on)
}

fn viewfinder() -> bool {
    VIEWFINDER.load(Ordering::Relaxed)
}
/// Whether `vk` is one of the photo keys, which in the viewfinder are the D-pad and nothing else.
fn photo_key_masked(live: &native_live::Live, vk: u32) -> bool {
    viewfinder() && live.photo.iter().any(|keys| keys.contains(&vk))
}
/// The phone is in the character's hand but not looked at, as in bed: only the menus' up (the Up arrow)
/// brings it up, the game has no "open phone" then (recorded in bed). The camera still turns, which no menu lets it.
static PHONE_IN_HAND: AtomicBool = AtomicBool::new(false);
fn phone_in_hand(on: impl Fn(&str) -> bool) -> bool {
    on("INPUT_GAME_MENU_UP") && on("INPUT_LOOK_LR") && !on("INPUT_PHONE") && !on("INPUT_CELLPHONE_ZOOM")
}
/// The `PhoneMouse` key's press now held began with the phone out, or took it out: it is the phone's until it
/// is let go.
static PHONE_HELD: AtomicBool = AtomicBool::new(false);
/// What that press does now: a place in [`PHONE_PRESSES`], else nothing.
static PHONE_PRESS: AtomicUsize = AtomicUsize::new(usize::MAX);
/// The game's "open phone" is on: a press of the phone's key takes it out.
static PHONE_OPENS: AtomicBool = AtomicBool::new(false);
/// The phone is coming out ([`PhoneComing`]): the mouse turns no camera.
static PHONE_COMING: AtomicBool = AtomicBool::new(false);
/// The phone's camera is the one shown this long after the phone is out (in a vehicle the view glides to it).
const PHONE_SETTLE: std::time::Duration = std::time::Duration::from_millis(700);

/// From the press that takes the phone out until the phone has been out for [`PHONE_SETTLE`]: the mouse moved
/// meanwhile would turn the phone's camera before the view is there, and the phone would come up facing anywhere.
#[derive(Default)]
struct PhoneComing {
    /// The opening press; `None`: no phone is coming.
    pressed: Option<std::time::Instant>,
    /// Since when the phone is out.
    out: Option<std::time::Instant>,
    /// Since when the opening press is held: held [`WAINK_HOLD`] it is the WAINK app's, whose camera the mouse aims.
    held: Option<std::time::Instant>,
}

/// The opening press held this long is a hold: the WAINK app's (`INPUT_PHONE_CAMERA`), not the phone's.
const WAINK_HOLD: std::time::Duration = std::time::Duration::from_millis(300);

impl PhoneComing {
    const fn new() -> Self {
        Self { pressed: None, out: None, held: None }
    }

    /// `down`: the key is held; `opens`: the game takes the phone out for it. Whether the phone is coming.
    /// Held, not only pressed: a press seen a frame late, or with the game's "open phone" on a frame late, counts too.
    fn feed(&mut self, down: bool, opens: bool, out: bool, now: std::time::Instant) -> bool {
        if !down {
            self.held = None;
        }
        if down && opens && !out {
            let held = *self.held.get_or_insert(now);
            if now.duration_since(held) >= WAINK_HOLD {
                // The WAINK app: the mouse aims at once.
                *self = Self { held: Some(held), ..Self::new() };
                return false;
            }
            *self = Self { pressed: Some(now), out: None, held: Some(held) };
        }
        let Some(at) = self.pressed else { return false };
        let coming = if out {
            now.duration_since(*self.out.get_or_insert(now)) < PHONE_SETTLE
        } else {
            // It never came (or went away again): give the mouse back.
            self.out.is_none() && now.duration_since(at) < PHONE_OPENING
        };
        if !coming {
            *self = Self { held: self.held, ..Self::new() };
        }
        coming
    }
}

/// The phone's actions and their controller buttons: up, down, left, right, select.
const PHONE_PRESSES: [(&str, u32); 5] = [
    ("INPUT_GAME_MENU_UP", 0x3000),
    ("INPUT_GAME_MENU_DOWN", 0x3002),
    ("INPUT_GAME_MENU_LEFT", 0x3003),
    ("INPUT_GAME_MENU_RIGHT", 0x3001),
    ("INPUT_GAME_MENU_ACCEPT", 0x3006),
];
const PHONE_SELECT: usize = 4;

/// Mouse counts one move of the phone's selection takes, unless the player set another (`PhoneMouseStep`).
const PHONE_COUNTS: i32 = 70;
/// A press of one of its buttons and the gap after it: short, as this caps how fast the selection moves.
const PHONE_PUSH: std::time::Duration = std::time::Duration::from_millis(50);
const PHONE_REST: std::time::Duration = std::time::Duration::from_millis(40);
/// A press let go within this, with no move, is a click.
const PHONE_CLICK: std::time::Duration = std::time::Duration::from_millis(500);
/// A press the phone comes out within this of is the one that took it out (the camera waits, [`PhoneComing`]).
/// Longer ago it is something else's, as with a call that comes in.
const PHONE_OPENING: std::time::Duration = std::time::Duration::from_millis(1500);

/// The phone by mouse: while the key is held the mouse's motion is presses of the arrows ([`Stepper`]); a
/// click selects. The press that takes the phone out is not the phone's: held, it is the WAINK app's
/// (`INPUT_PHONE_CAMERA`, as a controller's D-pad up held), and the mouse aims the camera at the car.
struct PhoneMouse {
    /// When the key went down; `None`: it is up.
    down: Option<std::time::Instant>,
    /// When the phone's press began; `None`: there is none.
    since: Option<std::time::Instant>,
    moved: bool,
    /// The mouse is the finger on its screen without the key ([`finger_on_phone`]): the motion is its presses.
    finger: bool,
    select: Option<std::time::Instant>,
    steps: Stepper,
    /// Mouse counts a move takes, from the next press on.
    counts: i32,
}

impl PhoneMouse {
    const fn new(counts: i32) -> Self {
        Self { down: None, since: None, moved: false, finger: false, select: None, steps: Stepper::paced(counts, PHONE_PUSH, PHONE_REST), counts }
    }

    fn held(&self) -> bool {
        self.since.is_some()
    }

    /// The place in [`PHONE_PRESSES`] of the button to hold now.
    fn feed(&mut self, down: bool, out: bool, motion: (i32, i32), now: std::time::Instant) -> Option<usize> {
        let pressed = down && self.down.is_none();
        self.down = if down { self.down.or(Some(now)) } else { None };
        if out && pressed {
            *self = Self { down: self.down, since: Some(now), finger: self.finger, ..Self::new(self.counts) };
        }
        if !down
            && let Some(since) = self.since.take()
            && out
            && !self.moved
            && now.duration_since(since) < PHONE_CLICK
        {
            self.select = Some(now);
        }
        if !out {
            (self.select, self.steps) = (None, Self::new(self.counts).steps);
            return None;
        }
        if self.select.is_some_and(|at| now.duration_since(at) < PHONE_PUSH) {
            return Some(PHONE_SELECT);
        }
        // Without the key too: a move under way ends as it should.
        let step = match self.steps.feed(if self.held() || self.finger { motion } else { (0, 0) }, now) {
            [0.0, 0.0] => return None,
            [0.0, y] => usize::from(y > 0.0),
            [x, _] => 2 + usize::from(x > 0.0),
        };
        self.moved = true;
        Some(step)
    }
}

/// "PhoneMouse = <key>, ..." (bindings), each frame before the mouse's other owners: [`PhoneMouse`].
fn phone_mouse_key() {
    static PHONE: std::sync::Mutex<PhoneMouse> = std::sync::Mutex::new(PhoneMouse::new(PHONE_COUNTS));
    let play = our_window_in_front() && larp_hle::native::mouse_captured();
    let down = play && native_live::read(|live| live.phone_mouse.iter().any(|&vk| vk_down(vk)));
    // A VISE app's own page over the phone takes the mouse as a pad ([`crate::phone_overlay`]): no finger.
    let out = play && PHONE_OUT.load(Ordering::Relaxed) && !crate::phone_overlay::on();
    static COMING: std::sync::Mutex<PhoneComing> = std::sync::Mutex::new(PhoneComing::new());
    static WAS_DOWN: AtomicBool = AtomicBool::new(false);
    let opens = PHONE_OPENS.load(Ordering::Relaxed);
    if WAS_DOWN.swap(down, Ordering::Relaxed) != down {
        tracing::info!(down, opens, out, play, "native input: phone key");
    }
    let coming = play && COMING.lock().unwrap_or_else(std::sync::PoisonError::into_inner).feed(down, opens, out, std::time::Instant::now());
    if PHONE_COMING.swap(coming, Ordering::Relaxed) != coming {
        tracing::info!(on = coming, "native input: phone coming out (the mouse turns no camera)");
    }
    overlay_trackball(play);
    let mut phone = PHONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    phone.counts = larp_hle::native::phone_step();
    phone.finger = out && larp_hle::mouselook::phone::cursor();
    let mut motion = if out && (phone.held() || phone.finger) { larp_hle::native::mouse_delta() } else { (0, 0) };
    finger_on_phone(&mut phone, &mut motion);
    let press = phone.feed(down, out, motion, std::time::Instant::now());
    // With the finger on its screen the wheel scrolls ([`feed_menu_scroll`]); where nothing does it is the arrows.
    let press = press.or((phone.finger && vk_down(WHEEL_UP_VK)).then_some(0)).or((phone.finger && vk_down(WHEEL_DOWN_VK)).then_some(1));
    // In bed the key is the Up arrow ([`phone_in_hand`]).
    let press = press.or((down && PHONE_IN_HAND.load(Ordering::Relaxed)).then_some(0));
    PHONE_HELD.store(phone.held(), Ordering::Relaxed);
    PHONE_PRESS.store(press.unwrap_or(usize::MAX), Ordering::Relaxed);
}

/// A VISE app's own page over the phone ([`crate::phone_overlay`]), the phone's mouse key held: the mouse's motion steps
/// its highlight, one D-pad press a move, as on the home screen (a trackball: the app says nowhere where its rows are).
fn overlay_trackball(play: bool) {
    static STEPS: std::sync::Mutex<Stepper> = std::sync::Mutex::new(Stepper::paced(PHONE_COUNTS, PHONE_PUSH, PHONE_REST));
    let mut steps = STEPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !(play && PHONE_OUT.load(Ordering::Relaxed) && crate::phone_overlay::trackball()) {
        *steps = Stepper::paced(larp_hle::native::phone_step(), PHONE_PUSH, PHONE_REST);
        crate::phone_overlay::set_motion(None);
        return;
    }
    let step = match steps.feed(larp_hle::native::mouse_delta(), std::time::Instant::now()) {
        [0.0, 0.0] => None,
        [0.0, y] => Some(if y > 0.0 { crate::phone_overlay::Way::Down } else { crate::phone_overlay::Way::Up }),
        [x, _] => Some(if x > 0.0 { crate::phone_overlay::Way::Right } else { crate::phone_overlay::Way::Left }),
    };
    crate::phone_overlay::set_motion(step);
}

/// The mouse is the finger on the phone's screen: its left button and wheel are the phone's, until let go.
static PHONE_FINGER: AtomicBool = AtomicBool::new(false);
/// The `PhoneMouse` key is held with the finger on the screen: the mouse turns the camera meanwhile.
static PHONE_LOOK: AtomicBool = AtomicBool::new(false);

/// `PhoneMouseMode = touch` (`larp_hle::mouselook::phone`): with the phone out the mouse moves a finger on its screen, the left
/// button taps, or drags what scrolls, and the `PhoneMouse` key held gives the mouse back to the camera. `motion` becomes the arrows that
/// lead the selection where the finger cannot set it. With no selection known it stays as it is.
fn finger_on_phone(phone: &mut PhoneMouse, motion: &mut (i32, i32)) {
    use larp_hle::mouselook::phone as touch;
    static TAP_WAS: AtomicBool = AtomicBool::new(false);
    static TRAVEL: AtomicU32 = AtomicU32::new(0);
    touch::set_out(PHONE_OUT.load(Ordering::Relaxed) && !crate::phone_overlay::on());
    let tap = vk_down(0x01) && !crate::phone_overlay::takes(0x01);
    let tapped = tap && !TAP_WAS.swap(tap, Ordering::Relaxed);
    TAP_WAS.store(tap, Ordering::Relaxed);
    // What closed the phone is not a shot as well.
    let held_on = PHONE_FINGER.load(Ordering::Relaxed) && (tap || vk_down(WHEEL_UP_VK) || vk_down(WHEEL_DOWN_VK));
    PHONE_FINGER.store(phone.finger || held_on, Ordering::Relaxed);
    let look = phone.finger && phone.held();
    PHONE_LOOK.store(look, Ordering::Relaxed);
    larp_hle::mouselook::phone_look(look);
    if !look {
        TRAVEL.store(0, Ordering::Relaxed);
    }
    if !phone.finger {
        touch::lift();
        return;
    }
    if look {
        // Moved, it was a look around and not a click.
        let step = motion.0.unsigned_abs() + motion.1.unsigned_abs();
        phone.moved |= TRAVEL.fetch_add(step, Ordering::Relaxed) + step > 12;
        *motion = (0, 0);
    }
    if tapped {
        touch::press();
    }
    if touch::tapped() {
        phone.select = Some(std::time::Instant::now());
    }
    let [x, y] = touch::steer(*motion, phone.counts, tap).unwrap_or_default();
    *motion = (x * phone.counts, y * phone.counts);
}

/// The phone has the mouse: it does not turn the camera. Nor while the phone comes out ([`PhoneComing`]).
fn phone_has_mouse() -> bool {
    PHONE_COMING.load(Ordering::Relaxed)
        || (crate::phone_overlay::on() && PHONE_OUT.load(Ordering::Relaxed))
        || ((PHONE_HELD.load(Ordering::Relaxed) || PHONE_FINGER.load(Ordering::Relaxed))
            && PHONE_OUT.load(Ordering::Relaxed)
            && !PHONE_LOOK.load(Ordering::Relaxed))
}

/// The `PhoneMouse` key is the phone's now. Out, also for a press [`phone_mouse_key`] has not seen yet: one that came
/// between it and the feeds was "open phone" and the key's other actions for a frame, on a phone that was out.
fn phone_takes_key() -> bool {
    PHONE_HELD.load(Ordering::Relaxed) || PHONE_OUT.load(Ordering::Relaxed)
}

/// The phone's press is nothing else's: closing the phone during it must not open it again.
fn phone_key_masked(live: &native_live::Live, vk: u32, held: bool) -> bool {
    (held && live.phone_mouse.contains(&vk))
        || (PHONE_FINGER.load(Ordering::Relaxed) && matches!(vk & 0xff, 0x01 | WHEEL_UP_VK | WHEEL_DOWN_VK))
}

/// Whether `standin` carries the phone's press `n`: the action's own stand-in if it has a line in the file,
/// else its button's, as the arrows and Space.
fn phone_pressed(live: &native_live::Live, standin: Standin, n: usize) -> bool {
    static HASHES: OnceLock<[u32; PHONE_PRESSES.len()]> = OnceLock::new();
    let Some(&(_, button)) = PHONE_PRESSES.get(n) else { return false };
    let hash = HASHES.get_or_init(|| PHONE_PRESSES.map(|p| action_hash(p.0)))[n];
    if live.actions.contains_key(&hash) { standin.own && standin.action == hash } else { standin.action == 0 && standin.button == button }
}

/// The table's rows as (action hash, mode); the axis column is documentation (the game's own
/// right-stick entry says which axis), so a malformed row is the only thing it can lose.
fn parse_pointing_table(text: &str) -> Vec<(u32, PointMode)> {
    text.lines()
        .filter_map(|l| {
            let l = l.split('#').next().unwrap_or("").trim();
            let mut f = l.split('\t').map(str::trim);
            let (name, axis, mode) = (f.next()?, f.next()?, f.next()?);
            if name.is_empty() || !matches!(axis, "X" | "Y") {
                return None;
            }
            let mode = match mode {
                "position" => PointMode::Position,
                "delta" => PointMode::Delta,
                "step" => PointMode::Step,
                "reel" => PointMode::Reel,
                "scroll" => PointMode::Scroll,
                "aim" => PointMode::Aim,
                "pool" => PointMode::Pool,
                "turn" => PointMode::Turn,
                _ => return None,
            };
            Some((action_hash(name), mode))
        })
        .collect()
}

fn builtin_pointing() -> &'static [(u32, PointMode)] {
    static T: OnceLock<Vec<(u32, PointMode)>> = OnceLock::new();
    T.get_or_init(|| parse_pointing_table(include_str!("native_mouse_axes.tsv")))
}

/// The mode `hash` is read in: the table's row (it wins), else the user's `MousePointing`
/// override, which is position mode.
fn mode_of(table: &[(u32, PointMode)], user: &[u32], hash: u32) -> Option<PointMode> {
    table.iter().find(|x| x.0 == hash).map(|x| x.1).or_else(|| user.contains(&hash).then_some(PointMode::Position))
}

fn pointing_mode(hash: u32) -> Option<PointMode> {
    native_live::read(|live| mode_of(builtin_pointing(), &live.pointing, hash))
}

/// Mappings of the pointing actions seen so far: (mapping, control index, mode).
static POINTING_MAPS: std::sync::Mutex<Vec<(u64, u16, PointMode)>> = std::sync::Mutex::new(Vec::new());

fn note_pointing_mapping(m: u64, ctl: u16, hash: u32) {
    if hash == 0 {
        return;
    }
    let Some(mode) = pointing_mode(hash) else { return };
    let mut maps = POINTING_MAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // A mapping's memory may be reused for another action's: the entry follows it.
    match maps.iter_mut().find(|x| x.0 == m) {
        Some(x) => *x = (m, ctl, mode),
        None => maps.push((m, ctl, mode)),
    }
}

/// Placing the cue ball now. The title keeps all of pool's actions on at the table (live: walking round it,
/// placing and aiming alike), so the placement is followed by its key: a press of the place action's keys
/// (Space and the pad's A by default, as bound) outside the aim goes in and out of it; the aim or leaving the
/// table ends it.
fn pool_placing() -> bool {
    static PLACING: AtomicBool = AtomicBool::new(false);
    static KEY_WAS: AtomicBool = AtomicBool::new(false);
    static PLACE: OnceLock<u32> = OnceLock::new();
    let place = *PLACE.get_or_init(|| action_hash(native_live::POOL_SPACE_ACTIONS[0]));
    let front = our_window_in_front();
    let key = front && native_live::read(|live| live.actions.get(&place).is_some_and(|a| !a.blocked && a.keys.iter().any(|&vk| vk_down(vk))));
    let pressed = key && !KEY_WAS.swap(key, Ordering::Relaxed);
    if !key {
        KEY_WAS.store(false, Ordering::Relaxed);
    }
    if pointing_active(false) != Some(PointMode::Pool) || POOL_AIMING.load(Ordering::Relaxed) {
        if PLACING.swap(false, Ordering::Relaxed) {
            tracing::info!(placing = false, "native input: pool ball placement (left the table or aimed)");
        }
    } else if pressed {
        let now = !PLACING.load(Ordering::Relaxed);
        PLACING.store(now, Ordering::Relaxed);
        tracing::info!(placing = now, "native input: pool ball placement");
    }
    PLACING.load(Ordering::Relaxed)
}

/// Pool's table camera (from above) is the focus camera's action, the pad's RS click, which the bindings put on
/// the right mouse (focus on animals). At the table the right mouse is the aim: a quick second click as the aim
/// ended toggled that camera. So at the table, and a moment after (the walk back from the table), the focus
/// camera's actions take the RS button's keys (C by default, rebindable on the RS line) and never a mouse button.
/// Mini golf's hole camera is the same action, and its grip the same right mouse.
/// `Some(held)` for those actions there, else `None` (as ever).
fn pool_table_camera(live: &native_live::Live, action: u32, front: bool) -> Option<bool> {
    static TABLE_AT: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    const AFTER: std::time::Duration = std::time::Duration::from_secs(3);
    if !is_focus_camera(action) {
        return None;
    }
    let now = std::time::Instant::now();
    let mut at = TABLE_AT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if at_stroke_game() {
        *at = Some(now);
    }
    if !at.is_some_and(|t| now.saturating_duration_since(t) < AFTER) {
        return None;
    }
    Some(front && table_camera_keys(live).any(vk_down))
}

fn is_focus_camera(action: u32) -> bool {
    static A: OnceLock<[u32; 2]> = OnceLock::new();
    action != 0 && A.get_or_init(|| ["INPUT_FOCUS_CAM", "INPUT_FOCUS_CAM_HOLD"].map(action_hash)).contains(&action)
}

/// At the pool table, or in a round of mini golf.
fn at_stroke_game() -> bool {
    GOLF_ACTIVE.load(Ordering::Relaxed) || pointing_active(false) == Some(PointMode::Pool)
}

/// The RS button's keys, without the mouse's buttons.
fn table_camera_keys(live: &native_live::Live) -> impl Iterator<Item = u32> + '_ {
    live.buttons.get(&0x300d).into_iter().flatten().copied().filter(|vk| !matches!(vk, 0x01 | 0x02 | 0x04 | 0x05 | 0x06))
}

/// The key the prompt of `action` shows where [`pool_table_camera`] works it.
pub(crate) fn table_camera_key(live: &native_live::Live, action: u32) -> Option<u32> {
    (is_focus_camera(action) && at_stroke_game()).then(|| table_camera_keys(live).next()).flatten()
}

/// The gym set on screen while the aim button holds it (`None`: hidden): an upright pink meter right of
/// the player, its middle line the anchor (where the aim button was pressed), filled up from it while
/// the mouse is above (lifting) and down from it while below (lowering), to `place` (-1 to 1, the reach)
/// ([`native_gym`]). Only the bar is drawn: no text, no panel. Drawn again only when the fill moves by a
/// step. `gas`: the car scene's gas instead ([`crate::native_rev`]), `place` 0 to 1 filled up from the bottom, no
/// middle line.
fn gym_bar(place: Option<f32>, gas: bool) {
    const NONE: i32 = i32::MIN;
    const STEPS: f32 = 48.0;
    static SHOWN: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(NONE);
    let step = place.map_or(NONE, |p| (p.clamp(-1.0, 1.0) * STEPS).round() as i32 + if gas { 1000 } else { 0 });
    if SHOWN.swap(step, Ordering::Relaxed) == step {
        return;
    }
    if step == NONE {
        larp_gpu::overlay::hide_low();
        return;
    }
    let fill = (step - if gas { 1000 } else { 0 }) as f32 / STEPS;
    larp_gpu::overlay::show_painted_low(std::sync::Arc::new(move |width: u32, height: u32| {
        // Styled like the title's own meters (the stamina bar, the bike's pink ring): a filled bar in
        // a thin black frame, upright, split in half by a thin black line at the anchor. The output's
        // height sets every size and the place: right of the player, its middle a little under the
        // output's.
        // Whipped ButterCream & Berry Espresso gauge colors.
        const FILL: [u8; 3] = [0xF0, 0x6E, 0x9C]; // Berry Rose
        const EMPTY: [u8; 3] = [0x34, 0x29, 0x22]; // Espresso Surface
        const LINE: [u8; 3] = [0x1A, 0x11, 0x0C]; // Dark Espresso
        let tall = ((height as f32 * 0.16) as u32).max(40) & !1;
        let thick = (height / 80).max(6);
        let line = (height / 720).max(1);
        let lower = (height as f32 * 0.074) as u32;
        let right = (height as f32 * 0.42) as u32;
        let (w, h) = (thick + 2 * line, tall + 2 * line);
        let left = (width / 2 + right).checked_sub(w / 2)?;
        let top = (height / 2 + lower).checked_sub(h / 2)?;
        let mid = line + tall / 2;
        let reach = (fill.abs() * (tall / 2) as f32).round() as u32;
        let (from, to) = if gas {
            let bottom = line + tall;
            (bottom - (fill.clamp(0.0, 1.0) * tall as f32).round() as u32, bottom)
        } else if fill >= 0.0 {
            (mid - reach, mid)
        } else {
            (mid, mid + reach)
        };
        let mut pixels = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let frame = y < line || y >= h - line || x < line || x >= w - line;
                // The gas: a line where the ring is full, above it the rest of the trigger (starting the car).
                let mark = if gas { line + tall - (crate::native_rev::RING_AT * tall as f32).round() as u32 } else { mid };
                let split = y >= mark - line / 2 && y < mark + line.div_ceil(2);
                pixels.push(if frame || split {
                    LINE
                } else if y >= from && y < to {
                    FILL
                } else {
                    EMPTY
                });
            }
        }
        let mut full = vec![[0u8; 4]; (width as usize) * (height as usize)];
        for ry in 0..h as usize {
            let dst_y = top as usize + ry;
            if dst_y >= height as usize {
                break;
            }
            for rx in 0..w as usize {
                let dst_x = left as usize + rx;
                if dst_x >= width as usize {
                    break;
                }
                let [r, g, b] = pixels[ry * w as usize + rx];
                full[dst_y * width as usize + dst_x] = [r, g, b, 0xFF];
            }
        }
        Some((width, height, full))
    }));
}

/// The strongest mode of the modes of the actions that are active: position wins.
fn strongest(active: impl Iterator<Item = PointMode>) -> Option<PointMode> {
    let rank = |m: &PointMode| match m {
        PointMode::Delta => 0,
        PointMode::Step => 1,
        PointMode::Position => 2,
        PointMode::Reel => 3,
        PointMode::Scroll => 4,
        PointMode::Aim => 2,
        PointMode::Pool => 2,
        // Over the wheel's: the mirror's up / down is a book's scroll action.
        PointMode::Turn => 5,
    };
    active.max_by_key(rank)
}

/// The mode of the pointing actions whose mapping is active now (+0x41 == 1, control index
/// unchanged), position before delta; a reel's only while `aim` is held.
fn pointing_active(aim: bool) -> Option<PointMode> {
    let maps = POINTING_MAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    strongest(
        maps.iter()
            .filter(|&&(m, ctl, _)| copy(m + 0x18, 0x30).is_some_and(|b| u16::from_le_bytes([b[0], b[1]]) == ctl && b[0x29] == 1))
            .map(|x| x.2)
            .filter(|&mode| aim || mode != PointMode::Reel),
    )
}

/// Whether leaving `was` for `now` owes the sources one explicit zero.
fn owes_zero(was: Option<PointMode>, now: Option<PointMode>) -> bool {
    was.is_some() && was != now
}

/// "CameraView = <key>, ..." (bindings): a press in play steps the camera view
/// (`larp_hle::firstperson::next_view`), which no action of the title's does. The camera
/// menu is the controller's D-pad down held, on its own line (`DpadDown`).
fn camera_view_key() {
    static WAS: AtomicBool = AtomicBool::new(false);
    let down = our_window_in_front() && native_live::read(|live| live.camera.iter().any(|&vk| vk_down(vk)));
    if down && !WAS.swap(down, Ordering::Relaxed) {
        if larp_hle::native::mouse_captured() && !larp_hle::native::shop_menu() {
            larp_hle::firstperson::next_view();
        }
    } else {
        WAS.store(down, Ordering::Relaxed);
    }
}

/// "SteadyAim = <key>, ..." (bindings): held, the mouse turns slower when zoomed in
/// (`larp_hle::mouselook`), which no action of the title's does.
fn steady_key() {
    larp_hle::native::set_steady(our_window_in_front() && native_live::read(|live| live.steady.iter().any(|&vk| vk_down(vk))));
}

/// Whether the player aims zoomed in (sights, an optic, a scope): the aim is held and the view is narrow.
fn aims_zoomed(live: &native_live::Live) -> bool {
    let held = || live.buttons.get(&LT_SOURCE).is_some_and(|keys| keys.iter().any(|&vk| vk_down(vk)));
    larp_hle::native::zoomed() && (pad_value(LT_SOURCE) > 0.3 || held())
}

/// Aiming zoomed in, the steady aim's key does not also sprint (both are Shift).
fn steady_masked(live: &native_live::Live, button: u32, vk: u32, zoomed: bool) -> bool {
    zoomed && button == LS_SOURCE && live.steady.contains(&vk)
}

/// Each frame: while the weapon wheel's key (LB's) is held in front,
/// the mouse's accumulated pointing (`larp_hle::native::wheel`, unit length)
/// as WHEEL_X / WHEEL_Y (this game's stick Y is + down), else 0.
fn feed_wheel() {
    let button_held = |source: u32| {
        let down = |vk: &u32| crate::chords::held(*vk, key_down);
        our_window_in_front() && native_live::read(|live| live.buttons.get(&source).is_some_and(|keys| keys.iter().any(down)))
    };
    // The wheel's key points only once the wheel shows: held before that (the wheel's delay, or
    // a quick take such as the fishing rod's) the mouse turns the camera as ever.
    // Let go, it stays held a moment on the slot pointed at just before (the hand that lets go nudges the mouse).
    let wheel_key = larp_hle::native::wheel_key(button_held(0x3008) && larp_hle::native::wheel_shown());
    // The wheel's quick use (A) and its tab need a pad's own LB held: with LB as a key source alone, A went back
    // to the weapons tab and took the slot there (the grenade under the smoke). The pretend pad's LB is held too.
    larp_hle::native::set_wheel_lb(wheel_key);
    let mode = pointing_active(button_held(LT_SOURCE));
    // A shop's camera list (the stick that turns it is on): only there is the mouse its camera's, so the rest of a shop's
    // screens (its tabs, the buy popup) keep the pointer and its left click.
    larp_hle::native::set_shop_camera(mode == Some(PointMode::Turn));
    // The phone camera and photo mode have a book's scroll action on, which took the mouse. It turns the camera there.
    let mode = if viewfinder() { None } else { mode };
    // Pool: the mouse is the cue's only while the aim button is held (the rest of the table, the
    // camera and the placement, is as ever).
    let pool = mode == Some(PointMode::Pool) && button_held(LT_SOURCE);
    let mode = if mode == Some(PointMode::Pool) && !pool { None } else { mode };
    static POOL: std::sync::Mutex<native_pool::Pool> = std::sync::Mutex::new(native_pool::Pool::new());
    let pool_out = if pool {
        let (dx, dy) = larp_hle::native::mouse_delta();
        let frame = native_pool::Frame { dx, dy, fire: button_held(RT_SOURCE), tip: button_held(TIP_SOURCE) || button_held(TIP_ALT_SOURCE) };
        Some(POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner).step(frame, std::time::Instant::now()))
    } else {
        POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reset();
        None
    };
    set_pool_feed(pool_out);
    // Mini golf: gripped, the mouse aims as ever (the camera); the swing has it while the fire button is held,
    // and the moment after that the shot takes.
    let golf = GOLF_ACTIVE.load(Ordering::Relaxed) && button_held(LT_SOURCE);
    GOLF_AIMING.store(golf, Ordering::Relaxed);
    static GOLF: std::sync::Mutex<native_pool::Putt> = std::sync::Mutex::new(native_pool::Putt::new());
    let putt = {
        let mut g = GOLF.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if golf {
            // Read every frame, so a press does not start with the counts from before it.
            let (_, dy) = larp_hle::native::mouse_delta();
            g.step(dy, button_held(RT_SOURCE), std::time::Instant::now())
        } else {
            g.reset();
            None
        }
    };
    GOLF_STROKE.store(putt.map_or(u32::MAX, f32::to_bits), Ordering::Relaxed);
    let putt = putt.is_some();
    // The home gym: the aim button holds the set, the mouse's vertical is the triggers' depth.
    // Meditation: the aim button is both triggers, whole, and the mouse is the right stick all the while.
    let meditation = meditation_active() && !wheel_key;
    static MEDITATION_RIGHT: std::sync::Mutex<crate::native_meditation::Stick> = std::sync::Mutex::new(crate::native_meditation::Stick::new());
    let meditation_stick = {
        let mut stick = MEDITATION_RIGHT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if meditation {
            Some(stick.mouse(larp_hle::native::mouse_delta(), std::time::Instant::now(), &crate::native_meditation::Tuning::default()))
        } else {
            stick.reset();
            None
        }
    };
    let gym = GYM_ACTIVE.load(Ordering::Relaxed) && !meditation && button_held(LT_SOURCE);
    static GYM: std::sync::Mutex<native_gym::Gym> = std::sync::Mutex::new(native_gym::Gym::new());
    {
        let mut g = GYM.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if gym {
            let (_, dy) = larp_hle::native::mouse_delta();
            let depth = g.step(dy, &native_gym::Tuning::default());
            larp_hle::native::set_gym_triggers(Some(depth));
            gym_bar(Some(g.offset() / native_gym::Tuning::default().reach), false);
        } else {
            larp_hle::native::set_gym_triggers((meditation && button_held(LT_SOURCE)).then_some(1.0));
            g.reset();
        }
    }
    // The car scene's gas ([`crate::native_rev`]): the gas key held, the mouse's vertical is how far down.
    static REV: std::sync::Mutex<crate::native_rev::Rev> = std::sync::Mutex::new(crate::native_rev::Rev::new());
    let gas = {
        let mut r = REV.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if REV_ACTIVE.load(Ordering::Relaxed) && !gym {
            let held = native_live::read(rev_key_held);
            let dy = if held { larp_hle::native::mouse_delta().1 } else { 0 };
            r.step(held, dy)
        } else {
            r.reset();
            None
        }
    };
    // The grinder ([`crate::native_grind`]): the attack button held, the mouse's vertical is how far down.
    // No custom bar overlay: the title's own ring shows the pressure (`109-jf 7b20341`).
    static GRIND: std::sync::Mutex<crate::native_grind::Grind> = std::sync::Mutex::new(crate::native_grind::Grind::new());
    let grind = {
        let mut g = GRIND.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if GRIND_ACTIVE.load(Ordering::Relaxed) && !gym {
            let held = larp_hle::native::mouse_captured() && button_held(RT_SOURCE);
            let dy = if held { larp_hle::native::mouse_delta().1 } else { 0 };
            g.step(held, dy)
        } else {
            g.reset();
            None
        }
    };
    larp_hle::native::set_gas(gas.map(crate::native_rev::trigger).or(grind));
    if gas.is_some() {
        gym_bar(gas, true);
    } else if !gym {
        gym_bar(None, false);
    }
    let rev = gas.is_some() || grind.is_some();
    // The shutter wants a whole analog trigger: the key's all-or-nothing did not take a photo. On foot's fire too
    // ([`foot_fire_actions`]), but not where the left mouse is something else (driving, a gym set, pool, the car scene, grinder).
    let foot_fire = FOOT_FIRE_ACTIVE.load(Ordering::Relaxed) && !DRIVING.load(Ordering::Relaxed) && !GYM_ACTIVE.load(Ordering::Relaxed) && !stroke_aiming() && !trigger_by_mouse();
    larp_hle::native::set_right_trigger((viewfinder() || foot_fire) && button_held(RT_SOURCE));
    // Fishing's reel is read from the aim button's press on, but the line is only out after the
    // cast (the attack button let go, within that hold): until then the mouse aims the cast.
    static CAST: AtomicBool = AtomicBool::new(false);
    static THROWING: AtomicBool = AtomicBool::new(false);
    let fishing = mode == Some(PointMode::Reel);
    let mode = if fishing {
        let attack = button_held(RT_SOURCE);
        if THROWING.swap(attack, Ordering::Relaxed) && !attack {
            CAST.store(true, Ordering::Relaxed);
        }
        if CAST.load(Ordering::Relaxed) { mode } else { None }
    } else {
        CAST.store(false, Ordering::Relaxed);
        THROWING.store(false, Ordering::Relaxed);
        mode
    };
    // The weapon wheel and position-mode minigames hold the mouse as a position.
    let reel = mode == Some(PointMode::Reel);
    let aim = mode == Some(PointMode::Aim);
    let fire = aim && button_held(RT_SOURCE);
    let pointing = reel || aim || mode == Some(PointMode::Position);
    let held = wheel_key || pointing;
    let delta = !held && !meditation && mode == Some(PointMode::Delta);
    // The photo camera: the mouse looks as in play, and is the stick as well for what reads that (the look itself
    // drops the stick's share, so nothing turns twice).
    let camera = viewfinder() && !held && !meditation && larp_hle::native::mouse_captured();
    // Photo mode: the mouse is the right stick (its camera has no look of the mouse's own), the wheel both triggers.
    let studio = larp_hle::native::photo_mode() && larp_hle::mouselook::captured() && our_window_in_front();
    static STUDIO: std::sync::Mutex<StudioLook> = std::sync::Mutex::new(StudioLook::new());
    {
        static ZOOM: AtomicU32 = AtomicU32::new(0);
        let pressed = |n: usize| native_live::read(|live| live.photo[n].iter().any(|&vk| key_state(vk)));
        let target = if studio { f32::from(i8::from(pressed(0)) - i8::from(pressed(1))) } else { 0.0 };
        let zoom = studio_zoom(f32::from_bits(ZOOM.load(Ordering::Relaxed)), target);
        ZOOM.store(zoom.to_bits(), Ordering::Relaxed);
        larp_hle::native::set_photo_zoom(if studio { zoom } else { 0.0 });
        if !studio {
            *STUDIO.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = StudioLook::new();
        }
    }
    // Stepped menus (the vehicle settings): the mouse moves the choice.
    let step = !held && mode == Some(PointMode::Step);
    crate::vehicle_menu::set_up(step);
    let turn = !held && (mode == Some(PointMode::Turn) || larp_hle::native::shop_menu());
    static TURNING: AtomicBool = AtomicBool::new(false);
    if TURNING.swap(turn, Ordering::Relaxed) != turn {
        tracing::info!(on = turn, captured = larp_hle::mouselook::captured(), orbit = larp_hle::steering::driven().is_some(), "native input: shop camera on the mouse (W / S as the D-pad, the mouse buttons zoom)");
    }
    // (The map takes the wheel itself.)
    let scroll = !held && mode == Some(PointMode::Scroll) && !larp_hle::mouselook::map_active();
    let phone = phone_has_mouse();
    // In a vehicle the mouse may steer ([`crate::native_steer`]), unless something else has it.
    let steer = {
        let free = !held && !meditation && !camera && !studio && !golf && !gym && !rev && !phone && matches!(mode, None | Some(PointMode::Scroll));
        let free = free && larp_hle::native::mouse_captured() && our_window_in_front();
        let (key, aims) = native_live::read(|live| {
            let key = live.steer.iter().any(|&vk| vk_down(vk));
            (key, key && crate::native_steer::is_aim_key(&live.steer, live.buttons.get(&LT_SOURCE).map_or(&[][..], |keys| keys), vk_down))
        });
        // The driver's steering key may be the aim's too (the right mouse): then it steers. So may the cannon's.
        crate::native_steer::step(free, button_held(LT_SOURCE) && !aims && !crate::middle_finger::cannon(), key)
    };
    // A delta minigame whose camera's look is on as well (the gas pump's): a controller's stick turns both, so the
    // mouse keeps the look too.
    let delta_only = delta && !LOOK_ON.load(Ordering::Relaxed);
    // A lockpick (position mode) or the top-down aim has the mouse as its stick: the camera stands still, as with a
    // controller (the title leaves the look on there, and the mouse nudged the view).
    let still = pointing && !reel && !wheel_key;
    larp_hle::native::set_pointing(studio || phone || steer || delta_only || step || turn || reel || scroll || pool || putt || gym || rev || meditation || still || DIAL_ACTIVE.load(Ordering::Relaxed));
    let (x, y) = larp_hle::native::wheel(held).unwrap_or((0.0, 0.0));
    // Nothing here has the mouse: its counts turned the camera, and what takes it next must not start with them.
    // (A minigame's turned left stick takes them first.)
    let free = !(held || delta || camera || studio || step || turn || pool || golf || gym || rev || meditation || steer);
    feed_dial(free.then(larp_hle::native::mouse_delta));
    // Delta mode: this frame's mouse counts x the look scale, on the right stick's sources.
    let mut values = if let Some(out) = pool_out {
        [out.aim_x, 0.0]
    } else if let Some(stick) = meditation_stick {
        stick
    } else if studio {
        STUDIO.lock().unwrap_or_else(std::sync::PoisonError::into_inner).feed(larp_hle::native::mouse_delta())
    } else if camera {
        static CAMERA_STICK: std::sync::Mutex<[f32; 2]> = std::sync::Mutex::new([0.0; 2]);
        let mut state = CAMERA_STICK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *state = photo_stick(*state, larp_hle::native::mouse_delta());
        *state
    } else if delta {
        let (dx, dy) = larp_hle::native::mouse_delta();
        [dx as f32 * DELTA_SCALE, dy as f32 * DELTA_SCALE]
    } else {
        [x, -y]
    };
    // In the title's menus the wheel is the right stick up / down, so it scrolls whatever a
    // controller's does there. (The map takes the wheel itself.)
    // Not in a shop's menu: there the mouse's up / down turns the camera.
    if (scroll || larp_hle::native::game_menu()) && !pool && !studio && !turn {
        let down = |vk| f32::from(u8::from(vk_down(vk)));
        values[1] = down(WHEEL_DOWN_VK) - down(WHEEL_UP_VK);
    }
    if aim && !fire {
        values = [0.0, 0.0];
    }
    // The mouse at rest: a controller's right stick (camera, or the wheel).
    static STEPS: std::sync::Mutex<Option<Stepper>> = std::sync::Mutex::new(None);
    {
        let mut steps = STEPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if step {
            values = steps.get_or_insert_default().feed(larp_hle::native::mouse_delta(), std::time::Instant::now());
            values = crate::vehicle_menu::stick().unwrap_or(values);
        } else {
            *steps = None;
        }
    }
    static TURNS: std::sync::Mutex<Option<Turner>> = std::sync::Mutex::new(None);
    static ORBIT: std::sync::Mutex<StudioLook> = std::sync::Mutex::new(StudioLook::orbit());
    {
        let mut turns = TURNS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut orbit = ORBIT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if turn && larp_hle::steering::driven().is_some() {
            // In a vehicle (the tuner's garage) the camera circles the car at the stick's rate, as photo mode's does:
            // a held stick would keep it spinning. (The mouse's own look stays out of it: `mouselook`.)
            values = orbit.feed(larp_hle::native::mouse_delta());
            *turns = None;
        } else if turn {
            values = turns.get_or_insert_default().feed(larp_hle::native::mouse_delta());
            *orbit = StudioLook::orbit();
        } else {
            *turns = None;
            *orbit = StudioLook::orbit();
        }
    }
    // The mouse turning the camera is a stick pushed that way to the title.
    let mut pushed = camera && values != [0.0, 0.0];
    if values == [0.0, 0.0] && !held && !delta && !camera && !step && !turn && !scroll && !fishing && !pool && !putt && !gym && !rev && !meditation && !phone && !steer && larp_hle::native::mouse_captured() && !larp_hle::native::game_menu()
        && let Some(push) = larp_hle::native::look_push()
    {
        values = push;
        pushed = true;
    }
    // A race drone yaws on the look's left / right, not on the yaw actions: their keys, then the mouse's own yaw.
    // It is a whole stick to the title, not the mouse's push: the title's turn must go through.
    let yaw = our_window_in_front().then(crate::native_steer::drone_yaw).flatten();
    if let Some(yaw) = yaw {
        values = [yaw, if pushed { 0.0 } else { values[1] }];
        pushed = false;
    }
    larp_hle::native::set_drone_yaw(yaw.is_some());
    larp_hle::native::set_push_sent(pushed);
    if values == [0.0, 0.0] && our_window_in_front() {
        let pad = larp_hle::native::pad_sticks();
        values = [pad[2], pad[3]];
    }
    // The pointing position for right-stick axis sources (feed_axes, no key held).
    let point = if pointing && (!aim || fire) { [x, -y] } else { [0.0, 0.0] };
    for (slot, v) in POINT_FED.iter().zip(point) {
        slot.store(v.to_bits(), Ordering::Relaxed);
    }
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the game's own function at its address in this build.
    let set: extern "win64" fn(usize, *mut f32, u32, *const u32, f32) = unsafe { std::mem::transmute(base + KBM_SET_SOURCE) };
    // Leaving a minigame mode: one explicit zero, whatever the sources held last.
    static LAST_MODE: std::sync::Mutex<Option<PointMode>> = std::sync::Mutex::new(None);
    let now_mode = if held {
        pointing.then_some(PointMode::Position)
    } else if step {
        Some(PointMode::Step)
    } else if turn {
        Some(PointMode::Turn)
    } else if scroll {
        Some(PointMode::Scroll)
    } else {
        (delta || pool || putt || gym || rev || meditation || steer).then_some(PointMode::Delta)
    };
    let was_mode = std::mem::replace(&mut *LAST_MODE.lock().unwrap_or_else(std::sync::PoisonError::into_inner), now_mode);
    let zero = owes_zero(was_mode, now_mode);
    let look_values = look_stick_values(values, larp_hle::native::vehicle_wheel_look_locked());
    let feed_pair = |sources: [u32; 2], states: &[AtomicU32; 2], pair: [f32; 2]| {
        for (n, (&source, value)) in sources.iter().zip(pair).enumerate() {
            let mut state = f32::from_bits(states[n].load(Ordering::Relaxed));
            if zero && state != 0.0 {
                let flags: u32 = 3;
                set(base + KBM_DEVICE, &mut state, source, &flags, 0.0);
                state = 0.0;
            }
            if state == value {
                states[n].store(value.to_bits(), Ordering::Relaxed);
                continue;
            }
            let flags: u32 = 3;
            set(base + KBM_DEVICE, &mut state, source, &flags, value);
            states[n].store(value.to_bits(), Ordering::Relaxed);
        }
    };
    feed_pair([WHEEL_X, WHEEL_Y], &WHEEL_STATE, values);
    feed_pair([LOOK_X, LOOK_Y], &LOOK_STATE, look_values);
}

// ---------------------------------------------------------------------------
// Bindings by action name: `INPUT_VEH_ACCELERATE = W` in the bindings file.
// A control's +0x128 is joaat of its name (INPUT_VEH_MOVE_UD =
// control 6, INPUT_VEH_MOVE_LR = 62), so only that action gets the keys.
// ---------------------------------------------------------------------------

/// The one-at-a-time hash (joaat) of the lower-cased name.
fn joaat(name: &str) -> u32 {
    let mut h: u32 = 0;
    for b in name.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// An action's hash from its bindings name: "INPUT_0x1234ABCD" is the hash itself (actions
/// whose name is not known), else joaat of the name.
pub(crate) fn action_hash(name: &str) -> u32 {
    let up = name.trim().to_ascii_uppercase();
    up.strip_prefix("INPUT_0X").and_then(|h| u32::from_str_radix(h, 16).ok()).unwrap_or_else(|| joaat(name.trim()))
}

/// Actions with "none" among their keys: the pad-button lines' keys are NOT given to them
/// (only their own by-name keys, if any), e.g. "INPUT_VEH_ATTACK = none, LMB" takes Q (RB) off.
static BLOCKED: OnceLock<Vec<u32>> = OnceLock::new();
/// (action hash, anchor action hash) from "@ INPUT_..." in a bindings line.
static CREATE_ANCHORS: OnceLock<Vec<(u32, u32)>> = OnceLock::new();

// ---------------------------------------------------------------------------
// CREATED MAPPINGS: an action bound by name whose control has NO mapping at all (the PC-only
// leftovers of this console build, e.g. INPUT_NEXT_WEAPON / INPUT_PREV_WEAPON) gets one, made by
// the game's own constructor (0x1405630): one entry = the
// action's button copy (0x1020+n, mode 0), owner = the context of the anchor action's mapping
// ("@ INPUT_X" in the line; default INPUT_ATTACK = on-foot weapons). It is switched active with
// that anchor mapping (0x1d6990) and listed under its source while active.
// ---------------------------------------------------------------------------

const MAPPING_CTOR: usize = 0x140_5630;
const MAPPING_SET_ACTIVE: usize = 0x1d_6990;

/// (action hash, created mapping, source, anchor hash); mapping 0 = could not be made.
static CREATED_MAPS: std::sync::Mutex<Vec<(u32, u64, u32, u32)>> = std::sync::Mutex::new(Vec::new());

fn created_mappings_pass(
    base: u64,
    c: &[u8],
    count: usize,
    alloc: extern "win64" fn(usize, usize) -> usize,
    find_insert: extern "win64" fn(usize, *mut u8, *const u32) -> usize,
    append: extern "win64" fn(usize, usize, usize),
) {
    let ctl_of = |hash: u32| (0..count).find(|&i| rd_u32(&c[i * CONTROL_SIZE..(i + 1) * CONTROL_SIZE], 0x128) == hash);
    let anchor_of = |hash: u32| CREATE_ANCHORS.get().and_then(|a| a.iter().find(|x| x.0 == hash).map(|x| x.1)).unwrap_or_else(|| joaat("INPUT_ATTACK"));
    // The anchor's mapping: (owner context, active, stamp), an active one first.
    let anchor_mapping = |anchor: u32| -> Option<(u64, bool, u8)> {
        let mut found: Option<(u64, bool, u8)> = None;
        for m in mapping_candidates(base, c, count) {
            let Some(mb) = copy(m, 0x48) else { continue };
            let ctl = usize::from(u16::from_le_bytes([mb[0x18], mb[0x19]]));
            if ctl >= count || rd_u32(&c[ctl * CONTROL_SIZE..(ctl + 1) * CONTROL_SIZE], 0x128) != anchor {
                continue;
            }
            let active = mb[0x41] == 1;
            if found.is_none() || active {
                found = Some((rd_u64(&mb, 8), active, mb[0x1a]));
            }
            if active {
                break;
            }
        }
        found
    };
    let mut made = CREATED_MAPS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Make the missing ones (once per action).
    for (hash, name) in action_bindings() {
        if made.iter().any(|x| x.0 == *hash) {
            continue;
        }
        // Only lines with an explicit "@ INPUT_ANCHOR" (without that rule, on-foot mappings were
        // also made for INPUT_CURSOR_ACCEPT / _CANCEL = Mouse1 / Mouse2, meant for menus).
        if !CREATE_ANCHORS.get().is_some_and(|a| a.iter().any(|x| x.0 == *hash)) {
            continue;
        }
        let Some(ctl) = ctl_of(*hash) else { continue };
        let obj = &c[ctl * CONTROL_SIZE..(ctl + 1) * CONTROL_SIZE];
        if rd_u32(obj, 4) != 0 {
            continue; // the game has mappings for it: the normal binding handles it
        }
        let anchor = anchor_of(*hash);
        let Some((ctx, _, stamp)) = anchor_mapping(anchor) else { continue };
        let Some(src) = press_source(Standin { button: 0, action: *hash, own: true }) else { continue };
        let mut out = [0u8; 0x40];
        find_insert(base as usize + SOURCES_CAP, out.as_mut_ptr(), &src);
        let set = alloc(8, 0x10 + 12);
        if set == 0 {
            continue;
        }
        // SAFETY: the game's fresh allocation; a one-entry set as the game lays them out.
        unsafe {
            let h = set as *mut u32;
            h.write_unaligned(1);
            h.add(1).write_unaligned(1);
            ((set + 8) as *mut u64).write_unaligned((set + 0x10) as u64);
            let e = (set + 0x10) as *mut u32;
            e.write_unaligned(src);
            e.add(1).write_unaligned(NO_SOURCE);
            e.add(2).write_unaligned(0);
        }
        // SAFETY: the game's own constructor at its address in this build.
        let ctor: extern "win64" fn(usize, usize, *const u8) -> usize = unsafe { std::mem::transmute(base as usize + MAPPING_CTOR) };
        let id = [ctl as u8, (ctl >> 8) as u8, stamp, 0];
        let m = ctor(ctx as usize, set, id.as_ptr()) as u64;
        tracing::info!(action = %name, ctl = format_args!("{ctl:#x}"), source = format_args!("{src:#x}"), mapping = format_args!("{m:#x}"), context = format_args!("{ctx:#x}"), anchor = format_args!("{anchor:#010x}"), "native input: mapping CREATED for an action the game left without one");
        made.push((*hash, m, src, anchor));
    }
    // Keep each active with its anchor, listed under its source while active.
    // SAFETY: the game's own function at its address in this build.
    let set_active: extern "win64" fn(usize, u8) = unsafe { std::mem::transmute(base as usize + MAPPING_SET_ACTIVE) };
    for &(_, m, src, anchor) in made.iter() {
        if m == 0 {
            continue;
        }
        let Some((_, anchor_active, _)) = anchor_mapping(anchor) else { continue };
        let Some(mb) = copy(m, 0x48) else { continue };
        let active = mb[0x41] == 1;
        if anchor_active != active {
            set_active(m as usize, u8::from(anchor_active));
        }
        if anchor_active && let Some(val) = record_value(find_insert, base as usize, src) && !list_has(val, m) {
            append(val as usize, val as usize, m as usize);
        }
    }
}

fn action_blocked(hash: u32) -> bool {
    let _ = action_bindings();
    hash != 0 && BLOCKED.get().is_some_and(|b| b.contains(&hash))
}

/// (name hash, name) of every `INPUT_...` line at the start.
fn action_bindings() -> &'static [(u32, String)] {
    static A: OnceLock<Vec<(u32, String)>> = OnceLock::new();
    A.get_or_init(|| {
        let text = larp_hle::native::bindings_text().unwrap_or_default();
        let mut out = Vec::new();
        let mut blocked: Vec<u32> = Vec::new();
        let mut anchors: Vec<(u32, u32)> = Vec::new();
        for line in text.lines() {
            let line = line.split(['#', ';']).next().unwrap_or("").trim();
            let Some((name, keys)) = line.split_once('=') else { continue };
            let name = name.trim();
            // The vehicle talk's own line: with keys, its action leaves the D-pad Up line (as with "none").
            if name.eq_ignore_ascii_case("VehicleInteract") {
                let hash = action_hash(native_live::VEHICLE_TALK);
                if !keys.trim().is_empty() && !blocked.contains(&hash) {
                    blocked.push(hash);
                }
                continue;
            }
            if !name.to_ascii_uppercase().starts_with("INPUT_") {
                continue;
            }
            let hash = action_hash(name);
            // "... @ INPUT_<anchor>": the context that owns the anchor action's mapping owns
            // the mapping made for this action when the game has none (CREATE_ANCHORS).
            let keys = match keys.split_once('@') {
                Some((k, anchor)) => {
                    anchors.push((hash, action_hash(anchor.trim())));
                    k
                }
                None => keys,
            };
            if keys.split(',').any(|k| k.trim().eq_ignore_ascii_case("NONE")) && !blocked.contains(&hash) {
                blocked.push(hash);
            }
            out.push((hash, name.to_ascii_uppercase()));
        }
        let txt: Vec<String> = out.iter().map(|(h, n)| format!("{n} ({h:#010x})")).collect();
        tracing::info!(actions = %txt.join("; "), blocked = format_args!("{blocked:#010x?}"), "native input: bindings by action name (blocked: no pad-line keys)");
        let _ = BLOCKED.set(blocked);
        let _ = CREATE_ANCHORS.set(anchors);
        out
    })
}

/// A key source as the virtual key GetAsyncKeyState reads (mouse buttons 1/2/4/5/6).
pub(crate) fn source_vk(s: u32) -> u32 {
    match s {
        0x1000 => 0x01,
        0x1001 => 0x02,
        0x1002 => 0x04,
        0x1003 => 0x05,
        0x1004 => 0x06,
        s if s < 0x100 => s,
        _ => 0,
    }
}

/// Stand-ins on stage and threshold mappings: one analog source each, fed by
/// [`feed_combos`].
static VALUES: std::sync::Mutex<Vec<Standin>> = std::sync::Mutex::new(Vec::new());
static VALUE_FED: [AtomicU32; STANDINS] = [const { AtomicU32::new(0) }; STANDINS];
const VALUE_BASE: u32 = 0x2200;

fn value_src(n: usize) -> u32 {
    VALUE_BASE + n as u32
}

fn value_source(standin: Standin) -> Option<u32> {
    native_live::place(&VALUES, standin).map(value_src)
}

/// The controller button each value stand-in repeats: the one its action is on in the game's preset, which is not
/// always the stand-in's `button` (that one is named as on Default). 0: its `button`.
static VALUE_PAD: [AtomicU32; STANDINS] = [const { AtomicU32::new(0) }; STANDINS];

fn note_value_pad(source: u32, pad: u32) {
    if let Some(slot) = source.checked_sub(VALUE_BASE).and_then(|n| VALUE_PAD.get(n as usize)) {
        slot.store(pad, Ordering::Relaxed);
    }
}

fn value_pad(n: usize, standin: Standin) -> u32 {
    match VALUE_PAD.get(n).map_or(0, |p| p.load(Ordering::Relaxed)) {
        0 => standin.button,
        pad => pad,
    }
}

/// LAB (issue #26): an analog keyboard's travel when `action` is a vehicle's gas (W) or brake (S) and that key is
/// part way down. Then the depth goes in as the pretend pad's trigger (`mnk` `native_pad`) and the key's own source,
/// which the title reads as all or nothing, stays up. `None` unless the LAB setting is on.
fn analog_vehicle_trigger(action: u32) -> Option<f32> {
    let travel = larp_hle::native::analog_movement()?;
    static ACTIONS: OnceLock<([u32; 9], [u32; 6])> = OnceLock::new();
    let (gas, brake) = ACTIONS.get_or_init(|| {
        (
            [
                "INPUT_VEH_ACCELERATE",
                "INPUT_VEH_CAR_ACCELERATE",
                "INPUT_VEH_BOAT_ACCELERATE",
                "INPUT_VEH_FLY_THROTTLE_UP",
                "INPUT_VEH_PLANE_THROTTLE_UP",
                "INPUT_VEH_OAR_DRIVEN_BOAT_ACCELERATE",
                "INPUT_VEH_PUSHBIKE_PEDAL",
                "INPUT_VEH_PUSHBIKE_PEDAL_ALT",
                "INPUT_VEH_UNDOCK_FROM_ACCELERATE",
            ]
            .map(action_hash),
            ["INPUT_VEH_BRAKE", "INPUT_VEH_CAR_BRAKE", "INPUT_VEH_BOAT_BRAKE", "INPUT_VEH_FLY_THROTTLE_DOWN", "INPUT_VEH_PLANE_THROTTLE_DOWN", "INPUT_VEH_UNDOCK_FROM_REVERSE"]
                .map(action_hash),
        )
    });
    let depth = if gas.contains(&action) {
        let resolved = native_throttle::resolve_throttle(travel[0], travel[1], 0.0);
        native_throttle::note_trigger(false, resolved.gas);
        resolved.gas
    } else if brake.contains(&action) {
        let resolved = native_throttle::resolve_throttle(travel[0], travel[1], 0.0);
        native_throttle::note_trigger(true, resolved.brake);
        resolved.brake
    } else {
        return None;
    };
    (depth > 0.0).then_some(depth)
}

/// What a second source is fed. With one, the title reads the entry as the two
/// ends of an axis: the pad button, first, counts negative and is ignored. So
/// the second source repeats the pad, a little stronger, and wins with a
/// positive value.
fn combo_value(keys: bool, pad: f32) -> f32 {
    (pad * 1.02).max(f32::from(u8::from(keys)))
}

/// How far a controller holds the button of pad source `source`. The buttons [`feed_camera_pad`] presses count
/// too: as strong as its key, such a button and the key cancelled out (Z opened no camera menu in a vehicle).
fn pad_value(source: u32) -> f32 {
    let (mut buttons, left, right) = larp_hle::native::pad_buttons();
    buttons |= larp_hle::native::camera_pad();
    match source {
        LT_SOURCE => left,
        RT_SOURCE => right,
        _ => f32::from(u8::from(NATIVE_PAD.iter().any(|p| p.1 == source && buttons & p.0 != 0))),
    }
}

fn feed_combos() {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the game's own function at its address in this build.
    let set: extern "win64" fn(usize, *mut f32, u32, *const u32, f32) = unsafe { std::mem::transmute(base + KBM_SET_SOURCE) };
    let front = our_window_in_front();
    let menu = !larp_hle::native::mouse_captured();
    let pool_aiming = stroke_aiming();
    let mirror = shop_mirror();
    let camera_menu = CAMERA_MENU.load(Ordering::Relaxed);
    let (phone_held, phone_press) = (phone_takes_key(), PHONE_PRESS.load(Ordering::Relaxed));
    // The gym's set: the left mouse reaches nothing, and both triggers are the depth ([`native_gym`]).
    let gym_up = GYM_ACTIVE.load(Ordering::Relaxed);
    let all = VALUES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    native_live::read(|live| {
        let zoomed = aims_zoomed(live);
        for (n, standin) in all.iter().enumerate() {
            // In menus the mouse clicks the menu: no trigger on a mouse button.
            // Pool's aim: the fire button (left mouse) is the stroke only ([`native_pool`], on the stick), not
            // melee, vehicle fire or the rest of what the left mouse works: the title leaves the aim at any of them.
            let trigger = matches!(standin.button, LT_SOURCE | RT_SOURCE);
            let down = |vk: u32| crate::middle_finger::stands_for(live, Some(standin.button), vk) || (aim_key_down(live, vk) && !crate::middle_finger::masked(standin.action) && !crate::middle_finger::taken(live, standin.action, vk) && !crate::native_steer::masked(live, vk) && !crate::nitrous::masked(live, vk) && !photo_key_masked(live, vk) && !camera_menu_masked(live, standin.action, vk, camera_menu) && !phone_key_masked(live, vk, phone_held) && !crate::phone_overlay::takes(vk) && !shop_zoom_button(live, mirror, standin.action, vk) && !steady_masked(live, standin.button, vk, zoomed) && !((pool_aiming || gym_up) && vk == 0x01) && !(gym_up && vk == 0x02 && !trigger) && !pool_key_masked(standin.action, vk, pool_aiming)) || pool_tip_held(standin.action) || crate::native_steer::yaws(standin.action);
            let held = pool_table_camera(live, standin.action, front).or_else(|| crate::vehicle_menu::select(live, *standin)).unwrap_or_else(|| standin.held(live, !menu, menu || camera_menu, down)) || phone_pressed(live, *standin, phone_press) || crate::middle_finger::presses(standin.action);
            let analog_trigger = analog_vehicle_trigger(standin.action);
            let pad = pad_value(value_pad(n, *standin));
            let mut value = if !front {
                0.0
            } else if analog_trigger.is_some() {
                pad * 1.02
            } else {
                combo_value(held, pad)
            };
            // Pool's aim: the fire button (left mouse) does not accept anything.
            if pool_aiming && is_accept_action(standin.action) {
                value = 0.0;
            }
            // The gym's set: the triggers' stand-ins stay 0; the depth goes in on the pretend pad's own analog
            // triggers ([`larp_hle::native::set_gym_triggers`]).
            if gym_up && trigger {
                value = 0.0;
            }
            // The car scene's gas / grinder: the key's stays 0, the depth is the pretend pad's right trigger.
            if standin.button == RT_SOURCE && trigger_by_mouse() {
                value = 0.0;
            }
            let mut state = f32::from_bits(VALUE_FED[n].load(Ordering::Relaxed));
            if state == value {
                // Held: the controller's label again each frame, in case the game writes its own after ours.
                if value > 0.0 && reads_result(standin.action) {
                    label_as_button(base, value_src(n), standin.button);
                }
                continue;
            }
            let flags: u32 = 3;
            set(base + KBM_DEVICE, &mut state, value_src(n), &flags, value);
            VALUE_FED[n].store(value.to_bits(), Ordering::Relaxed);
            if reads_result(standin.action) {
                label_as_button(base, value_src(n), standin.button);
            }
        }
    });
}

/// Stand-ins on plain mappings, as BUTTON-type sources of the KBM device
/// (the mouse-button range) with pressed 7 / released 0xb events and 1.0 / 0.0,
/// exactly as a mouse button arrives (W as an axis-type copy
/// 0x2200 did not drive VEH_ACCELERATE; LMB 0x1000 did).
static PRESSES: std::sync::Mutex<Vec<Standin>> = std::sync::Mutex::new(Vec::new());
static PRESS_FED: [AtomicU32; STANDINS] = [const { AtomicU32::new(0) }; STANDINS];
/// Stand-in n as a KBM source: 0x1020..0x103f for 0..31, 0x1060.. from 32.
fn button_src(n: usize) -> u32 {
    if n < 32 { 0x1020 + n as u32 } else { 0x1060 + (n - 32) as u32 }
}

fn press_source(standin: Standin) -> Option<u32> {
    native_live::place(&PRESSES, standin).map(button_src)
}

fn feed_action_buttons() {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the game's own function at its address in this build.
    let set: extern "win64" fn(usize, *mut f32, u32, *const u32, f32) = unsafe { std::mem::transmute(base + KBM_SET_SOURCE) };
    let front = our_window_in_front();
    let captured = larp_hle::native::mouse_captured();
    let pool_aiming = stroke_aiming();
    let mirror = shop_mirror();
    let camera_menu = CAMERA_MENU.load(Ordering::Relaxed);
    let (phone_held, phone_press) = (phone_takes_key(), PHONE_PRESS.load(Ordering::Relaxed));
    // The gym's set: both triggers hold the depth; the left mouse reaches nothing else ([`native_gym`]).
    let gym_up = GYM_ACTIVE.load(Ordering::Relaxed);
    let all = PRESSES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    let mut close_aim = false;
    let mut horn = false;
    let mut nitrous = false;
    native_live::read(|live| {
        nitrous = front && live.nitrous.iter().any(|&vk| vk_down(vk));
        let aim_key = |vk: u32| live.buttons.get(&LT_SOURCE).is_some_and(|keys| keys.contains(&vk));
        let aim_held = live.buttons.get(&LT_SOURCE).is_some_and(|keys| keys.iter().any(|&vk| vk_down(vk)));
        let aiming = pad_value(LT_SOURCE) > 0.3 || aim_held;
        let binoculars = crate::wheel_keys::binoculars_held();
        let aims = aim_press(AIM_PRESS.load(Ordering::Relaxed), aim_held, FOOT_AIM_ACTIVE.load(Ordering::Relaxed));
        AIM_PRESS.store(aims, Ordering::Relaxed);
        let zoomed = aims_zoomed(live);
        for (n, standin) in all.iter().enumerate() {
            // Pool's aim: the left mouse is the stroke only ([`feed_combos`]).
            let trigger = matches!(standin.button, LT_SOURCE | RT_SOURCE);
            let key = |vk: u32| crate::middle_finger::stands_for(live, Some(standin.button), vk) || (aim_key_down(live, vk) && !crate::middle_finger::masked(standin.action) && !crate::middle_finger::taken(live, standin.action, vk) && !crate::native_steer::masked(live, vk) && !crate::nitrous::masked(live, vk) && !photo_key_masked(live, vk) && !camera_menu_masked(live, standin.action, vk, camera_menu) && !phone_key_masked(live, vk, phone_held) && !crate::phone_overlay::takes(vk) && !swap_wheel_masked(standin.action, vk, aiming) && !hangup_masked(standin.action, aim_key(vk), aims) && !lockon_masked(standin.action, aim_key(vk), binoculars) && !shop_zoom_button(live, mirror, standin.action, vk) && !steady_masked(live, standin.button, vk, zoomed) && !((pool_aiming || gym_up) && vk == 0x01) && !(gym_up && vk == 0x02 && !trigger) && !pool_key_masked(standin.action, vk, pool_aiming)) || pool_tip_held(standin.action) || crate::native_steer::yaws(standin.action);
            let mut down = pool_table_camera(live, standin.action, front).or_else(|| crate::vehicle_menu::select(live, *standin)).unwrap_or_else(|| front && standin.held(live, captured, !captured || camera_menu, key)) || phone_pressed(live, *standin, phone_press) || crate::middle_finger::presses(standin.action);
            // In place of the pad's own entry ([`fire_shielded`]): a real controller's button too.
            let pad = PRESS_PAD[n].load(Ordering::Relaxed);
            down |= front && pad != 0 && pad_value(pad) > 0.5;
            let mut value: f32 = if down { 1.0 } else { 0.0 };
            // Pool's aim: the fire button (left mouse) does not accept anything.
            if pool_aiming && is_accept_action(standin.action) {
                (down, value) = (false, 0.0);
            } else if standin.button == RT_SOURCE && trigger_by_mouse() {
                // The car scene's gas / grinder: all or nothing from the key, the depth is the pretend pad's.
                (down, value) = (false, 0.0);
            } else if gym_up && trigger {
                // The gym's set: these are KBM mouse-button sources, read all or nothing (a 0.1 depth pulled the
                // whole rep); the depth is the pretend pad's analog triggers ([`larp_hle::native::set_gym_triggers`]).
                (down, value) = (false, 0.0);
            } else if aiming && standin.action == close_aim_hash() && CLOSE_AIM_ACTIVE.load(Ordering::Relaxed) {
                // As the pretend pad's stick click: from a key the zoom starts and drops at once (live).
                close_aim |= down;
                (down, value) = (false, 0.0);
            } else if standin.action == horn_hash() && HORN_ACTIVE.load(Ordering::Relaxed) {
                // As the pretend pad's left stick click: from a key the horn only taps.
                horn |= down;
                (down, value) = (false, 0.0);
            } else if analog_vehicle_trigger(standin.action).is_some() {
                // LAB: the depth is the pretend pad's trigger; this source would be a full press.
                (down, value) = (false, 0.0);
            }
            let mut state = f32::from_bits(PRESS_FED[n].load(Ordering::Relaxed));
            if state == value {
                continue;
            }
            // Pressed 7, released 0xb.
            let flags: u32 = if down { 7 } else { 0xb };
            set(base + KBM_DEVICE, &mut state, button_src(n), &flags, value);
            PRESS_FED[n].store(value.to_bits(), Ordering::Relaxed);
        }
    });
    larp_hle::native::set_close_aim(close_aim);
    larp_hle::native::set_horn(crate::nitrous::stick_click(base, horn, nitrous));
}

/// Mapping objects to patch: every control's own list, plus every mapping the
/// records of the pad sources (0x3000-0x3013) list in A or B. Deduplicated.
pub(crate) fn mapping_candidates(base: u64, c: &[u8], count: usize) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    for i in 0..count {
        let obj = &c[i * CONTROL_SIZE..(i + 1) * CONTROL_SIZE];
        let (n, mptr) = (rd_u32(obj, 4) as usize, rd_u64(obj, 8));
        if n == 0 || n > 16 {
            continue;
        }
        if let Some(list) = copy(mptr, n * 8) {
            out.extend((0..n).map(|k| rd_u64(&list, k * 8)));
        }
    }
    if let Some(h) = copy(base + SOURCES_CAP as u64, 16) {
        let (groups, gptr) = (rd_u32(&h, 0) as usize & 0x0fff_ffff, rd_u64(&h, 8));
        if let Some(m) = (groups > 0 && groups < 4096).then(|| copy(gptr, groups * 0x790)).flatten() {
            for g in 0..groups {
                let blk = &m[g * 0x790..(g + 1) * 0x790];
                for j in 0..16 {
                    let r = &blk[0x10 + j * 0x78..0x10 + (j + 1) * 0x78];
                    if blk[j] >= 0x80 || !(0x3000..=0x3013).contains(&rd_u32(r, 0)) {
                        continue;
                    }
                    for (n, p) in [(rd_u32(r, 0xc) as usize, rd_u64(r, 0x10)), (rd_u32(r, 0x1c) as usize, rd_u64(r, 0x20))] {
                        if n == 0 || n > 256 {
                            continue;
                        }
                        if let Some(l) = copy(p, n * 8) {
                            out.extend((0..n).map(|q| rd_u64(&l, q * 8)));
                        }
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out.retain(|&m| m > 0x1_0000 && (m >> 47) == 0);
    out
}

// ---------------------------------------------------------------------------
// Menu scroll wheel: the notches become pulses of the WheelUp / WheelDown virtual keys.
// ---------------------------------------------------------------------------

/// The wheel's virtual keys.
const WHEEL_UP_VK: u32 = 0x0a;
const WHEEL_DOWN_VK: u32 = 0x0b;
static WHEEL_UP_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WHEEL_DOWN_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WHEEL_PENDING: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
/// Frames left in the current pulse: > 2 held, 1..=2 released (gap), 0 idle.
static WHEEL_PULSE: AtomicU32 = AtomicU32::new(0);

/// A key as the action-button feed reads it: the wheel's virtual keys from the pulse, the
/// rest from the keyboard.
pub(crate) fn vk_down(vk: u32) -> bool {
    // The menus' and map's pointer (the layer's own) clicks and scrolls there as pad presses.
    if larp_hle::native::menu_pointer() && matches!(crate::chords::bare(vk), 0x01 | 0x02 | 0x04 | 0x05 | 0x06 | WHEEL_UP_VK | WHEEL_DOWN_VK) {
        return false;
    }
    !crate::vehicle_menu::took(vk) && key_state(vk)
}

/// The key with its modifiers, whoever its press is for.
pub(crate) fn key_state(vk: u32) -> bool {
    crate::chords::held(vk, key_down)
}

/// The key itself, whatever is held with it.
pub(crate) fn key_down(vk: u32) -> bool {
    match vk {
        WHEEL_UP_VK => WHEEL_UP_HELD.load(Ordering::Relaxed),
        WHEEL_DOWN_VK => WHEEL_DOWN_HELD.load(Ordering::Relaxed),
        // SAFETY: a plain query.
        _ => (unsafe { GetAsyncKeyState(vk as i32) }) < 0,
    }
}

/// Each frame (input update): wheel notches become pulses of the WheelUp / WheelDown virtual
/// keys, which work whatever is bound to them. Up to 10 notches queued.
fn feed_menu_scroll() {
    let mut notches = larp_hle::native::menu_scroll_notches();
    if crate::phone_overlay::on() {
        if notches != 0 {
            crate::phone_overlay::wheel(notches);
        }
        notches = 0;
    }
    if PHONE_FINGER.load(Ordering::Relaxed) && larp_hle::mouselook::phone::cursor() {
        if notches != 0 {
            larp_hle::mouselook::phone::wheel(notches);
        }
        notches = larp_hle::mouselook::phone::arrows();
    }
    // In play too (the wheel's virtual keys drive whatever is bound to them there).
    let front = our_window_in_front();
    if !front {
        WHEEL_PENDING.store(0, Ordering::Relaxed);
        WHEEL_PULSE.store(0, Ordering::Relaxed);
        WHEEL_UP_HELD.store(false, Ordering::Relaxed);
        WHEEL_DOWN_HELD.store(false, Ordering::Relaxed);
        return;
    }
    let queued = WHEEL_PENDING.load(Ordering::Relaxed);
    let held_up = WHEEL_UP_HELD.load(Ordering::Relaxed);
    let held_down = WHEEL_DOWN_HELD.load(Ordering::Relaxed);
    // The wheel turned back: what was queued the other way is dropped and the press under way
    // let go, so the new way starts at once (the scope's zoom went on the old way, then the turn
    // back only cancelled it).
    let turned = (notches > 0 && (queued < 0 || held_down)) || (notches < 0 && (queued > 0 || held_up));
    if turned && (held_up || held_down) {
        WHEEL_UP_HELD.store(false, Ordering::Relaxed);
        WHEEL_DOWN_HELD.store(false, Ordering::Relaxed);
        WHEEL_PULSE.store(0, Ordering::Relaxed);
    }
    let pending = if turned { notches.clamp(-10, 10) } else { (queued + notches).clamp(-10, 10) };
    WHEEL_PENDING.store(pending, Ordering::Relaxed);
    // Time-based pulse (state 1 = held, 2 = gap, 0 = idle): each notch is a key held
    // WHEEL_HOLD_MS, then released for WHEEL_GAP_MS. Holding it 2 input updates was too
    // short for the game's control update to see (nothing ever reacted to it).
    const WHEEL_HOLD_MS: u64 = 100;
    const WHEEL_GAP_MS: u64 = 60;
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    static WHEEL_T: AtomicU64 = AtomicU64::new(0);
    let now = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let pulse = WHEEL_PULSE.load(Ordering::Relaxed);
    let since = now.saturating_sub(WHEEL_T.load(Ordering::Relaxed));
    if pulse == 1 {
        if since >= WHEEL_HOLD_MS {
            WHEEL_UP_HELD.store(false, Ordering::Relaxed);
            WHEEL_DOWN_HELD.store(false, Ordering::Relaxed);
            WHEEL_PULSE.store(2, Ordering::Relaxed);
            WHEEL_T.store(now, Ordering::Relaxed);
        }
        return;
    }
    if pulse == 2 {
        if since < WHEEL_GAP_MS {
            return;
        }
        WHEEL_PULSE.store(0, Ordering::Relaxed);
    }
    if pending == 0 {
        return;
    }
    let up = pending > 0;
    WHEEL_PENDING.store(pending - pending.signum(), Ordering::Relaxed);
    if up {
        WHEEL_UP_HELD.store(true, Ordering::Relaxed);
    } else {
        WHEEL_DOWN_HELD.store(true, Ordering::Relaxed);
    }
    WHEEL_PULSE.store(1, Ordering::Relaxed);
    WHEEL_T.store(now, Ordering::Relaxed);
}

/// The title's camera look (`INPUT_LOOK_LR`) is on.
static LOOK_ON: AtomicBool = AtomicBool::new(false);

/// Delta-mode minigames: stick deflection per mouse count.
const DELTA_SCALE: f32 = 0.0015;

/// The phone camera pans at a stick's rate, so the mouse's counts of one frame become a deflection that clears the
/// stick's dead zone (`PHOTO_FIRST`) and grows with the speed, eased frame to frame so it does not stutter.
const PHOTO_FIRST: f32 = 0.3;
const PHOTO_PER_COUNT: f32 = 0.04;
fn photo_stick(was: [f32; 2], counts: (i32, i32)) -> [f32; 2] {
    let axis = |was: f32, counts: i32| {
        let target = if counts == 0 { 0.0 } else { (PHOTO_FIRST + counts.abs() as f32 * PHOTO_PER_COUNT).min(1.0).copysign(counts as f32) };
        let now = was * 0.6 + target * 0.4;
        if now.abs() < 0.05 { 0.0 } else { now }
    };
    [axis(was[0], counts.0), axis(was[1], counts.1)]
}

/// Photo mode's camera takes the stick alone, at a rate: the counts are a push, and those past a whole push wait for
/// the next frames, so a quick move turns as far as a slow one.
struct StudioLook {
    left: [f32; 2],
    trail: f32,
}
/// Counts a whole push of one frame stands for, the push that clears the dead zone, and the frames a move may trail.
const STUDIO_COUNTS: f32 = 30.0;
const STUDIO_FIRST: f32 = 0.25;
const STUDIO_TRAIL: f32 = 8.0;

impl StudioLook {
    const fn new() -> Self {
        Self { left: [0.0; 2], trail: STUDIO_TRAIL }
    }

    /// The tuner garage's orbit: one frame of trail only, to bridge a frame the mouse sent nothing. More reads as
    /// an elastic lag on a camera that turns at the stick's rate (a fast move's excess is dropped, as a stick's edge).
    const fn orbit() -> Self {
        Self { left: [0.0; 2], trail: 1.0 }
    }

    fn feed(&mut self, counts: (i32, i32)) -> [f32; 2] {
        let (x, y) = (self.left[0] + counts.0 as f32, self.left[1] + counts.1 as f32);
        let length = x.hypot(y);
        if length < 0.5 {
            self.left = [0.0; 2];
            return [0.0; 2];
        }
        let now = length.min(STUDIO_COUNTS);
        let rest = (length - now).min(STUDIO_COUNTS * self.trail);
        self.left = [x / length * rest, y / length * rest];
        let push = STUDIO_FIRST + (1.0 - STUDIO_FIRST) * now / STUDIO_COUNTS;
        [x / length * push, y / length * push]
    }
}

/// The zoom's trigger, eased over the wheel's notches so it does not stutter.
fn studio_zoom(was: f32, target: f32) -> f32 {
    let now = was * 0.7 + target * 0.3;
    if target == 0.0 && now.abs() < 0.08 { 0.0 } else { now }
}

#[cfg(test)]
mod studio_tests {
    use super::{StudioLook, photo_mode_on, studio_zoom};

    #[test]
    fn the_orbit_trails_one_frame_only() {
        let mut look = StudioLook::orbit();
        assert_eq!(look.feed((90, 0)), [1.0, 0.0]);
        assert_eq!(look.feed((0, 0)), [1.0, 0.0]);
        assert_eq!(look.feed((0, 0)), [0.0, 0.0]);
    }

    #[test]
    fn a_quick_move_turns_as_long_as_its_counts_and_then_stops() {
        let mut look = StudioLook::new();
        assert_eq!(look.feed((90, 0)), [1.0, 0.0]);
        assert_eq!(look.feed((0, 0)), [1.0, 0.0]);
        assert_eq!(look.feed((0, 0)), [1.0, 0.0]);
        assert_eq!(look.feed((0, 0)), [0.0, 0.0]);
        let small = look.feed((0, -1));
        assert!(small[0] == 0.0 && small[1] < -0.25 && small[1] > -0.35, "{small:?}");
    }

    #[test]
    fn the_zoom_goes_up_under_a_notch_and_back_to_nothing() {
        let up = (0..4).fold(0.0, |z, _| studio_zoom(z, 1.0));
        assert!(up > 0.7);
        assert_eq!((0..12).fold(up, |z, _| studio_zoom(z, 0.0)), 0.0);
    }

    #[test]
    fn photo_mode_is_not_the_map_nor_play() {
        let up = |set: &[&str]| photo_mode_on(|a| set.contains(&a));
        assert!(up(&["INPUT_LOOK_LR", "INPUT_MOVE_LR", "INPUT_MAP_MENU_ACCEPT", "INPUT_MAP_MENU_RS", "INPUT_GAME_MENU_UP"]));
        assert!(!up(&["INPUT_MAP_MENU_ACCEPT", "INPUT_MAP_MENU_RS"]));
        assert!(!up(&["INPUT_LOOK_LR", "INPUT_MOVE_LR"]));
    }
}

#[cfg(test)]
mod steady_tests {
    use super::{DEFAULT_BINDINGS, LATER_LINES, LS_SOURCE, Moved, PLACES, by_place, for_keyboard, moved_keys, native_live, pad_source, steady_masked, with_later_lines};

    #[test]
    fn a_file_of_an_earlier_version_gets_the_new_lines_once() {
        let us = Moved::new();
        for (_, lines) in LATER_LINES {
            assert!(DEFAULT_BINDINGS.replace("\r\n", "\n").contains(lines), "the shipped file has them in their place");
        }
        assert_eq!(with_later_lines(DEFAULT_BINDINGS, &us), None);
        let old = "LS = J\r\n# SteadyAim = K\r\nRS = C";
        let new = with_later_lines(old, &us).unwrap();
        assert!(new.starts_with("LS = J\r\n# SteadyAim = K\r\nRS = C\r\n\r\n# Steady") && new.contains("\r\nSteadyAim = Shift\r\n") && new.contains("\r\nPhoneMouse = Mouse3\r\n") && new.contains("\r\nINPUT_PHONE_CAMERA = none, Mouse3\r\n") && new.contains("\r\nWeaponSlot7 = 5\r\n") && new.contains("\r\nMiddleFinger = B\r\n") && new.contains("\r\nINPUT_0xE2B557A3 = B\r\n") && new.contains("\r\nVehicleInteract = Mouse2\r\n") && new.contains("\r\nVehicleCannon = T\r\n") && new.contains("\r\nGymTap = Mouse1\r\n") && new.ends_with("\r\nShopListUp = W\r\nShopListDown = S\r\n"), "{new}");
        assert!(!new.replace("\r\n", "").contains('\n'));
        assert_eq!(with_later_lines(&new, &us), None);
        assert_eq!(with_later_lines("LS = Shift\nsteadyaim =\nPhoneMouse =\nVehicleMenuUp =\nWeaponSlot1 =\nItemSmoke =\nItemPills =\nWeaponSidearms =\nItemHeadphones =\nWeaponFlashlight =\nPhotoZoomIn =\nMouseSteer =\nMiddleFinger =\nINPUT_0xE2B557A3 =\nVehicleInteract =\nVehicleCannon =\nNitrous =\nGymTap =\nShopListUp =\nINPUT_PHONE_CAMERA =\nINPUT_NEXT_CAMERA =\n", &us), None, "taken off by the player");
        assert_eq!(with_later_lines("", &us), None);
    }

    /// Windows' own layouts: the keys in the places of the US ones named first.
    fn layout(places: &'static str, keys: &'static [u32], left_of_1: u32) -> Moved {
        moved_keys(|scan| match places.bytes().position(|us| PLACES.contains(&(scan, us))) {
            Some(at) => keys[at],
            None if scan == 0x29 => left_of_1,
            None => PLACES.iter().find(|p| p.0 == scan).map_or(0, |p| p.1.into()),
        })
    }

    fn azerty() -> Moved {
        layout("QWAZM", &[0x41, 0x5A, 0x51, 0x57, 0xBC], 0xDE)
    }

    fn dvorak() -> Moved {
        const KEYS: [u32; 25] = [
            0xDE, 0xBC, 0xBE, 0x50, 0x59, 0x46, 0x47, 0x43, 0x52, 0x4C, 0x41, 0x4F, 0x45, 0x55, 0x49, 0x44, 0x48, 0x54, 0x4E, 0xBA, 0x51, 0x4A, 0x4B, 0x58, 0x42,
        ];
        layout("QWERTYUIOPASDFGHJKLZXCVBN", &KEYS, 0xC0)
    }

    #[test]
    fn the_shipped_keys_keep_their_places_on_other_keyboards() {
        let has = |text: &str, lines: &[&str]| {
            for line in lines {
                assert!(text.lines().any(|l| l == *line), "{line}");
            }
        };
        let fr = for_keyboard(DEFAULT_BINDINGS, &azerty());
        has(&fr, &["MoveUp = Z", "MoveDown = S", "MoveLeft = Q", "MoveRight = D", "RB = A", "DpadDown = W", "View = M", "ItemPills = 0xDE", "ItemAdrenaline = Shift+0xDE"]);
        has(&fr, &["INPUT_VEH_ACCELERATE = none, Z", "INPUT_VEH_PUSHBIKE_PEDAL = Z @ INPUT_VEH_PUSHBIKE_FRONT_BRAKE", "INPUT_PARACHUTE_DEPLOY = none, Mouse1, F", "ItemSmoke = Shift+1"]);
        let de = for_keyboard(DEFAULT_BINDINGS, &layout("YZ", &[0x5A, 0x59], 0xDC));
        has(&de, &["MoveUp = W", "DpadDown = Y", "INPUT_PLAYER_MENU = none, Z", "ItemPills = 0xDC"]);
        let dv = for_keyboard(DEFAULT_BINDINGS, &dvorak());
        has(&dv, &["MoveUp = 0xBC", "MoveDown = O", "MoveLeft = A", "MoveRight = E", "X = P", "RB = 0xDE", "DpadDown = 0xBA", "View = M", "Menu = L", "A = Space", "ItemPills = 0xC0"]);
        assert_eq!(for_keyboard(DEFAULT_BINDINGS, &moved_keys(|_| 0)), DEFAULT_BINDINGS, "not known");
        // Nothing but keys changes, and no two keys become one.
        for (moved, text) in [(azerty(), fr), (dvorak(), dv)] {
            assert_eq!(text.lines().count(), DEFAULT_BINDINGS.lines().count());
            let comments = |t: &str| t.lines().filter(|l| l.starts_with('#')).map(str::to_owned).collect::<Vec<_>>();
            assert_eq!(comments(&text), comments(DEFAULT_BINDINGS));
            let mut keys: Vec<u8> = PLACES.iter().map(|p| moved.iter().find(|m| m.0 == p.1).map_or(p.1, |m| m.1)).collect();
            keys.sort_unstable();
            keys.dedup();
            assert_eq!(keys.len(), PLACES.len());
        }
    }

    #[test]
    fn later_lines_go_by_the_keys_the_file_has() {
        let forward = |key: &str| by_place(&format!("# MoveUp = 1\nMoveUp = {key}, Up\n"), &dvorak());
        assert!(forward("0xBC") && !forward("W"));
        let new = with_later_lines("MoveUp = W\n", &azerty()).unwrap();
        assert!(new.contains("\nItemPills = 0xDE\n"), "no keyboard has the US code for it: {new}");
    }

    #[test]
    fn the_steady_aims_key_does_not_sprint_zoomed_in() {
        let live = native_live::parse(DEFAULT_BINDINGS, pad_source);
        let sprint = &live.buttons[&LS_SOURCE];
        assert!(!sprint.is_empty() && !live.steady.is_empty());
        for &vk in sprint {
            assert!(steady_masked(&live, LS_SOURCE, vk, true));
            assert!(!steady_masked(&live, LS_SOURCE, vk, false));
            assert!(!steady_masked(&live, super::RT_SOURCE, vk, true));
        }
        let moved = native_live::parse("LS = Shift\nSteadyAim = K\n", pad_source);
        assert!(!steady_masked(&moved, LS_SOURCE, moved.buttons[&LS_SOURCE][0], true));
    }
}

#[cfg(test)]
mod camera_tests {
    use super::{DEFAULT_BINDINGS, action_hash, camera_menu_masked, camera_pad, native_live, pad_source};

    #[test]
    fn the_camera_menu_and_the_cinematic_view_are_the_pads() {
        let live = native_live::parse(DEFAULT_BINDINGS, pad_source);
        let keys = |held: &'static [u32]| move |vk: u32| held.contains(&vk);
        let (z, r, f, tab, esc) = (0x5A, 0x52, 0x46, 0x09, 0x1B);
        assert_eq!(camera_pad(&live, true, false, false, keys(&[0x5A])), 0x80);
        assert_eq!(camera_pad(&live, true, false, false, keys(&[0x5A, 0x52])), 0x81);
        // The key's source stays stronger than the button pressed with it.
        larp_hle::native::set_camera_pad(0x80);
        assert!(super::combo_value(true, super::pad_value(super::DOWN_SOURCE)) > 1.0);
        larp_hle::native::set_camera_pad(0);
        // R alone is no Menu button, in play or in the view.
        assert_eq!(camera_pad(&live, false, false, false, keys(&[0x52])), 0);
        assert_eq!(camera_pad(&live, false, true, false, keys(&[0x52])), 0);
        for (vk, bit) in [(z, 0x80), (f, 0x20), (tab, 0x400), (esc, 0x1)] {
            assert_eq!(camera_pad(&live, false, true, false, |k| k == vk), bit);
            assert_eq!(camera_pad(&live, false, false, false, |k| k == vk), 0);
        }
        let (jump, next) = (action_hash("INPUT_JUMP"), super::next_camera_hash());
        assert!(camera_menu_masked(&live, jump, r, true) && !camera_menu_masked(&live, jump, r, false) && !camera_menu_masked(&live, jump, z, true));
        // Space in the camera menu: the next camera only, not the jump.
        assert!(camera_menu_masked(&live, jump, 0x20, true) && !camera_menu_masked(&live, next, 0x20, true) && !camera_menu_masked(&live, jump, 0x20, false));
    }

    /// Recorded on the phone: its home screen, the camera, another app.
    #[test]
    fn the_phones_home_screen_is_not_the_camera() {
        let up = |on: &[&str]| super::camera_up(|a| on.contains(&a));
        assert!(!up(&["INPUT_CELLPHONE_ZOOM", "INPUT_GAME_MENU_UP", "INPUT_VIEWFINDER_TAKE_PHOTO", "INPUT_VIEWFINDER_ENTER"]));
        assert!(up(&["INPUT_CELLPHONE_ZOOM", "INPUT_GAME_MENU_UP", "INPUT_VIEWFINDER_TAKE_PHOTO"]));
        assert!(!up(&["INPUT_CELLPHONE_ZOOM", "INPUT_GAME_MENU_UP"]));
    }

    #[test]
    fn the_photo_stick_clears_the_dead_zone_and_settles() {
        let pushed = super::photo_stick([0.0; 2], (10, -10));
        assert!(pushed[0] > 0.1 && pushed[1] < -0.1, "{pushed:?}");
        let mut state = pushed;
        for _ in 0..20 {
            state = super::photo_stick(state, (0, 0));
        }
        assert_eq!(state, [0.0; 2]);
    }

    #[test]
    fn the_photo_keys_are_the_dpad_in_the_viewfinder_only() {
        let live = native_live::parse(DEFAULT_BINDINGS, pad_source);
        // Wheel up / down zoom, Left / Right the filter: the D-pad's up, down, left, right.
        for (vk, bit) in [(super::WHEEL_UP_VK, 0x40), (super::WHEEL_DOWN_VK, 0x80), (0x25, 0x100), (0x27, 0x200)] {
            assert_eq!(camera_pad(&live, false, false, true, |k| k == vk), bit);
            assert_eq!(camera_pad(&live, false, false, false, |k| k == vk), 0);
        }
    }
}

#[cfg(test)]
mod phone_tests {
    use super::{DEFAULT_BINDINGS, PHONE_CLICK, PHONE_COUNTS, PHONE_OPENING, PHONE_PRESSES, PHONE_PUSH, PHONE_REST, PHONE_SELECT, PHONE_SETTLE, PhoneComing, PhoneMouse, WAINK_HOLD, Standin, native_live, pad_source, phone_in_hand, phone_key_masked, phone_pressed};
    use std::time::{Duration, Instant};

    const MS: Duration = Duration::from_millis(1);

    /// The mouse turns no camera from the press that opens the phone until the phone has been out a while.
    #[test]
    fn no_look_while_the_phone_comes_out() {
        let start = Instant::now();
        let mut coming = PhoneComing::new();
        assert!(!coming.feed(true, false, false, start), "the game would not open the phone (aiming)");
        assert!(coming.feed(true, true, false, start));
        assert!(coming.feed(true, true, false, start + 100 * MS), "held: still coming");
        assert!(coming.feed(false, true, false, start + 150 * MS), "a click");
        assert!(coming.feed(true, true, false, start + 160 * MS), "pressed again: coming");
        assert!(coming.feed(false, true, false, start + 200 * MS), "let go before it is out: still coming");
        let out = start + 300 * MS;
        assert!(coming.feed(false, false, true, out));
        assert!(coming.feed(false, false, true, out + PHONE_SETTLE - MS));
        assert!(!coming.feed(false, false, true, out + PHONE_SETTLE));
        assert!(!coming.feed(false, false, true, out + PHONE_SETTLE + MS), "settled: over");
        // A press that opens nothing frees the mouse in the end.
        assert!(coming.feed(true, true, false, start));
        assert!(!coming.feed(false, true, false, start + PHONE_OPENING));
        // A press with the phone out is not an opening one, nor one held on after it settled.
        assert!(!coming.feed(true, true, true, start));
        assert!(!coming.feed(true, true, true, start + MS));
    }

    /// The opening press held is the WAINK app's: the mouse aims its camera at once, while the phone comes and after.
    #[test]
    fn a_waink_hold_frees_the_mouse() {
        let start = Instant::now();
        let mut coming = PhoneComing::new();
        assert!(coming.feed(true, true, false, start));
        assert!(coming.feed(true, true, false, start + WAINK_HOLD - MS));
        assert!(!coming.feed(true, true, false, start + WAINK_HOLD), "held: WAINK");
        assert!(!coming.feed(true, true, false, start + WAINK_HOLD + 100 * MS), "still held");
        assert!(!coming.feed(true, false, true, start + WAINK_HOLD + 200 * MS), "out, still held");
        assert!(!coming.feed(false, false, true, start + WAINK_HOLD + 300 * MS), "let go with it out");
        // Let go and pressed again, the hold starts over.
        let again = start + 2 * PHONE_OPENING;
        assert!(!coming.feed(false, true, false, again));
        assert!(coming.feed(true, true, false, again + MS));
        assert!(coming.feed(true, true, false, again + WAINK_HOLD), "a new press");
    }

    /// The finger on the phone's screen: its steps are presses with no key held, and a tap is select.
    #[test]
    fn the_finger_needs_no_key_held() {
        let now = std::time::Instant::now();
        let mut phone = PhoneMouse::new(PHONE_COUNTS);
        assert_eq!(phone.feed(false, true, (0, PHONE_COUNTS), now), None, "no finger: the mouse is the camera's");
        phone.finger = true;
        assert_eq!(phone.feed(false, true, (0, PHONE_COUNTS), now), Some(1));
        let mut phone = PhoneMouse::new(PHONE_COUNTS);
        (phone.finger, phone.select) = (true, Some(now));
        assert_eq!(phone.feed(false, true, (0, 0), now), Some(PHONE_SELECT));
        assert_eq!(phone.feed(false, true, (0, 0), now + PHONE_PUSH), None);
    }

    #[test]
    fn a_click_selects_once() {
        let (mut phone, start) = (PhoneMouse::new(PHONE_COUNTS), Instant::now());
        assert_eq!(phone.feed(true, true, (0, 0), start), None);
        // A hand's small slip is still a click.
        assert_eq!(phone.feed(true, true, (4, -3), start + 50 * MS), None);
        let up = start + 90 * MS;
        assert_eq!(phone.feed(false, true, (0, 0), up), Some(PHONE_SELECT));
        assert!(!phone.held());
        assert_eq!(phone.feed(false, true, (0, 0), up + PHONE_PUSH - MS), Some(PHONE_SELECT));
        assert_eq!(phone.feed(false, true, (0, 0), up + PHONE_PUSH), None);
        // Held long and let go: nothing.
        phone.feed(true, true, (0, 0), up + PHONE_CLICK);
        assert_eq!(phone.feed(false, true, (0, 0), up + PHONE_CLICK * 2), None);
    }

    #[test]
    fn a_drag_moves_and_does_not_select() {
        for (n, motion) in [(0, -PHONE_COUNTS), (1, PHONE_COUNTS)].map(|(n, y)| (n, (5, y))).into_iter().chain([(2, (-PHONE_COUNTS, 5)), (3, (PHONE_COUNTS, 5))]) {
            let (mut phone, start) = (PhoneMouse::new(PHONE_COUNTS), Instant::now());
            phone.feed(true, true, (0, 0), start);
            assert_eq!(phone.feed(true, true, motion, start + MS), Some(n));
            // Let go at once: the press still lasts its time, then no select.
            assert_eq!(phone.feed(false, true, motion, start + 2 * MS), Some(n));
            assert_eq!(phone.feed(false, true, motion, start + MS + PHONE_PUSH), None);
            assert_eq!(phone.feed(false, true, motion, start + MS + PHONE_PUSH + PHONE_REST), None);
        }
    }

    #[test]
    fn the_press_that_opens_the_phone_moves_no_selection() {
        let (mut phone, start) = (PhoneMouse::new(PHONE_COUNTS), Instant::now());
        // Opened and let go: nothing.
        phone.feed(true, false, (0, 0), start);
        assert!(!phone.held(), "the game has to see the press to open it");
        assert_eq!(phone.feed(true, true, (0, 0), start + 100 * MS), None);
        assert!(!phone.held());
        assert_eq!(phone.feed(false, true, (0, 0), start + 200 * MS), None);
        // Opened and kept down (the WAINK app): the mouse moves no selection, it aims the camera.
        let start = start + 1000 * MS;
        phone.feed(true, false, (PHONE_COUNTS, 0), start);
        assert_eq!(phone.feed(true, true, (0, 0), start + 100 * MS), None);
        assert_eq!(phone.feed(true, true, (PHONE_COUNTS, 0), start + 110 * MS), None);
        assert!(!phone.held());
        assert_eq!(phone.feed(false, true, (0, 0), start + 2000 * MS), None);
        // The next press, with the phone out, is the phone's.
        let start = start + 3000 * MS;
        phone.feed(true, true, (0, 0), start);
        assert!(phone.held());
        assert_eq!(phone.feed(true, true, (PHONE_COUNTS, 0), start + 10 * MS), Some(3));
        phone.feed(false, true, (0, 0), start + 10 * MS + PHONE_PUSH + PHONE_REST);
        // Closed during its own press: the press stays the phone's to its end, and selects nothing.
        let start = start + 1000 * MS;
        phone.feed(true, true, (0, 0), start);
        assert_eq!(phone.feed(true, false, (PHONE_COUNTS, 0), start + 10 * MS), None);
        assert!(phone.held());
        assert_eq!(phone.feed(false, false, (0, 0), start + 20 * MS), None);
        assert!(!phone.held());
    }

    #[test]
    fn its_presses_reach_one_standin_each() {
        let live = native_live::parse(DEFAULT_BINDINGS, pad_source);
        for (n, (name, button)) in PHONE_PRESSES.into_iter().enumerate() {
            let action = super::action_hash(name);
            let own = Standin { button, action, own: true };
            let shared = Standin { button, action: 0, own: false };
            let lined = live.actions.contains_key(&action);
            assert_eq!((phone_pressed(&live, own, n), phone_pressed(&live, shared, n)), (lined, !lined), "{name}");
            assert!(!phone_pressed(&live, own, usize::MAX) && !phone_pressed(&live, shared, usize::MAX));
        }
        assert_eq!(live.phone_mouse, [0x04]);
        let bed = ["INPUT_GAME_MENU_UP", "INPUT_LOOK_LR"];
        assert!(phone_in_hand(|a| bed.contains(&a)));
        assert!(!phone_in_hand(|a| a == "INPUT_GAME_MENU_UP"), "a menu");
        for other in ["INPUT_PHONE", "INPUT_CELLPHONE_ZOOM"] {
            assert!(!phone_in_hand(|a| bed.contains(&a) || a == other), "{other}");
        }
        assert!(phone_key_masked(&live, 0x04, true) && !phone_key_masked(&live, 0x04, false) && !phone_key_masked(&live, 0x02, true));
    }
}

#[cfg(test)]
mod combo_tests {
    use super::combo_value;

    #[test]
    fn the_second_source_beats_the_pad_it_repeats() {
        assert_eq!(combo_value(false, 0.0), 0.0);
        assert_eq!(combo_value(true, 0.0), 1.0);
        assert!(combo_value(false, 1.0) > 1.0);
        assert!(combo_value(true, 1.0) > 1.0);
        assert!(combo_value(false, 0.4) > 0.4);
    }
}

#[cfg(test)]
mod pointing_tests {
    use super::{PointMode, STEP_COUNTS, STEP_PAUSE, STEP_PUSH, STEP_REST, Stepper, action_hash, builtin_pointing, mode_of, owes_zero, parse_pointing_table, strongest};

    #[test]
    fn a_stepped_menu_moves_once_per_movement() {
        let start = std::time::Instant::now();
        let mut steps = Stepper::default();
        // A little motion adds up; the larger axis wins.
        assert_eq!(steps.feed((0, -(STEP_COUNTS - 1)), start), [0.0, 0.0]);
        assert_eq!(steps.feed((3, -1), start), [0.0, -1.0]);
        // Held for the push, then let go; motion meanwhile is dropped.
        assert_eq!(steps.feed((900, 0), start + STEP_PUSH / 2), [0.0, -1.0]);
        assert_eq!(steps.feed((900, 0), start + STEP_PUSH), [0.0, 0.0]);
        assert_eq!(steps.feed((0, 0), start + STEP_PUSH + STEP_REST), [0.0, 0.0]);
        assert_eq!(steps.feed((STEP_COUNTS, 0), start + STEP_PUSH + STEP_REST), [1.0, 0.0]);

        // Motion left short of a move is forgotten after a pause.
        let mut steps = Stepper::default();
        assert_eq!(steps.feed((0, STEP_COUNTS - 1), start), [0.0, 0.0]);
        assert_eq!(steps.feed((0, 1), start + STEP_PAUSE), [0.0, 0.0]);
        assert_eq!(steps.feed((0, STEP_COUNTS - 1), start + STEP_PAUSE), [0.0, 1.0]);
    }

    #[test]
    fn the_table_has_its_rows() {
        let t = builtin_pointing();
        assert_eq!(t.len(), 26);
        let at = |n: &str| t.iter().find(|x| x.0 == action_hash(n)).map(|x| x.1);
        assert_eq!(at("INPUT_SHOP_MENU_STICK_LEFT"), Some(PointMode::Turn));
        assert_eq!(at("INPUT_LOCKPICK_RIGHT_LR"), Some(PointMode::Position));
        assert_eq!(at("INPUT_LOCKPICK_SINGLE_STICK_UD"), Some(PointMode::Position));
        assert_eq!(at("INPUT_SCRIPT_RIGHT_AXIS_Y"), Some(PointMode::Delta));
        assert_eq!(at("INPUT_MINIGAME_ROTATE_RIGHT_STICK_Y"), Some(PointMode::Delta));
        assert_eq!(at("INPUT_0x7E8DB55C"), Some(PointMode::Step));
        assert_eq!(at("INPUT_MINIGAME_FISHING_RIGHT_AXIS_X"), Some(PointMode::Reel));
        assert_eq!(at("INPUT_GAME_MENU_RIGHT_AXIS_Y"), Some(PointMode::Scroll));
        assert_eq!(at("INPUT_MINIGAME_TOPDOWN_AIM_UD"), Some(PointMode::Aim));
        // Pool: each of the actions its table turns on, by joaat.
        for name in ["ADJUST_AIM_LR", "SHOOT_UD", "REPOSITION_CUE_BALL_LR", "REPOSITION_CUE_BALL_UD", "SET_POWER", "SET_CUE_BALL_POSITION", "RESET_SPIN"] {
            assert_eq!(at(&format!("INPUT_MINIGAME_POOL_{name}")), Some(PointMode::Pool), "{name}");
        }
        assert_eq!(super::pool_axes().len(), 3);
        assert_eq!(action_hash("INPUT_MINIGAME_FISHING_RIGHT_AXIS_X"), 0x4fd4e558);
        assert_eq!(action_hash("INPUT_LOCKPICK_SINGLE_STICK_LR"), 0x8ca2e22a);
        assert_eq!(action_hash("INPUT_LOCKPICK_SINGLE_STICK_UD"), 0xbba2a415);
        assert_eq!(action_hash("INPUT_SCRIPT_RIGHT_AXIS_X"), 0xa6b769e9);
        assert_eq!(action_hash("INPUT_MINIGAME_ROTATE_RIGHT_STICK_X"), 0x39ce21f8);
    }

    #[test]
    fn the_users_line_adds_without_duplicates() {
        let t = builtin_pointing();
        // The old ini line's right-ring hashes are the table's LOCKPICK_RIGHT names.
        assert_eq!(action_hash("INPUT_LOCKPICK_RIGHT_LR"), 0xbd2044f6);
        assert_eq!(action_hash("INPUT_LOCKPICK_RIGHT_UD"), 0x1aaae62a);
        let user = [0xbd2044f6, 0x1aaae62a, action_hash("INPUT_LOCKPICK_SINGLE_STICK_LR"), 0x1234];
        for h in &user[..3] {
            assert_eq!(mode_of(t, &user, *h), Some(PointMode::Position));
        }
        assert_eq!(mode_of(t, &user, 0x1234), Some(PointMode::Position));
        assert_eq!(mode_of(t, &user, 0x4321), None);
        // The table's mode wins over a user's position for a delta action.
        assert_eq!(mode_of(&[(7, PointMode::Delta)], &[7], 7), Some(PointMode::Delta));
    }

    #[test]
    fn position_beats_delta() {
        use PointMode::{Delta, Position};
        assert_eq!(strongest([Delta, Position, Delta].into_iter()), Some(Position));
        assert_eq!(strongest([Position, Delta].into_iter()), Some(Position));
        assert_eq!(strongest([Delta].into_iter()), Some(Delta));
        assert_eq!(strongest(std::iter::empty()), None);
    }

    #[test]
    fn the_shops_mirror_takes_the_mouse_from_the_books_wheel() {
        use PointMode::{Scroll, Turn};
        assert_eq!(strongest([Scroll, Turn].into_iter()), Some(Turn));
    }

    #[test]
    fn the_shop_camera_stays_where_the_mouse_leaves_it() {
        let mut turns = super::Turner::default();
        assert_eq!(turns.feed((500, 0)), [0.0; 2], "the first frame's counts are from before");
        let half = turns.feed((300, 0));
        assert!((half[0] - 0.5).abs() < 1e-6 && half[1] == 0.0, "{half:?}");
        assert_eq!(turns.feed((0, 0)), half, "held with the mouse still");
        let edge = turns.feed((5000, 5000));
        assert!((edge[0].hypot(edge[1]) - 1.0).abs() < 1e-5, "{edge:?}");
        let back = turns.feed((-300, 0));
        assert!(back[0] < edge[0] && back[1] == edge[1], "{back:?}");
    }

    #[test]
    fn the_aim_key_does_not_lock_on_with_the_binoculars() {
        let lockon = action_hash("INPUT_INTERACT_LOCKON");
        assert!(super::lockon_masked(lockon, true, true));
        assert!(!super::lockon_masked(lockon, true, false), "empty hands or a gun");
        assert!(!super::lockon_masked(lockon, false, true), "a key of its own");
        assert!(!super::lockon_masked(action_hash("INPUT_AIM"), true, true));
    }

    #[test]
    fn the_aim_key_hangs_up_only_when_it_does_not_aim() {
        let hang_up = action_hash("INPUT_PHONE_NOTIFICATION_REJECT");
        assert!(super::hangup_masked(hang_up, true, true));
        assert!(!super::hangup_masked(hang_up, true, false));
        assert!(!super::hangup_masked(hang_up, false, true));
        assert!(!super::hangup_masked(action_hash("INPUT_GAME_MENU_CANCEL"), true, true));
        // An aim stays one until the key is let go.
        assert!(super::aim_press(false, true, true));
        assert!(super::aim_press(true, true, false));
        assert!(!super::aim_press(true, false, true));
        assert!(!super::aim_press(false, true, false));
    }

    #[test]
    fn the_wheel_swaps_hands_only_outside_the_aim() {
        let swap = action_hash("INPUT_ITEM_HAND_SWAP");
        assert!(super::swap_wheel_masked(swap, super::WHEEL_UP_VK, true));
        assert!(!super::swap_wheel_masked(swap, super::WHEEL_UP_VK, false));
        assert!(!super::swap_wheel_masked(swap, 0x25, true));
        assert!(!super::swap_wheel_masked(action_hash("INPUT_SNIPER_ZOOM_IN_SECONDARY"), super::WHEEL_UP_VK, true));
    }

    #[test]
    fn the_shop_styles_follow_their_own_lines() {
        let live = super::native_live::parse("MoveUp = W\nMoveDown = S\nShopListUp = I\nShopListDown = K, Down\n", |_| None);
        let only = |key: u32| move |vk: u32| vk == key;
        assert_eq!(super::shop_pad(&live, only(u32::from(b'I'))), 0x40);
        assert_eq!(super::shop_pad(&live, only(0x28)), 0x80);
        assert_eq!(super::shop_pad(&live, only(u32::from(b'W'))), 0, "the movement keys are not the styles' unless written there");
        let none = super::native_live::parse("ShopListUp =\nShopListDown =\n", |_| None);
        assert_eq!(super::shop_pad(&none, only(u32::from(b'S'))), 0);
    }

    #[test]
    fn right_mouse_is_not_back_in_the_mirror_only() {
        let live = super::native_live::parse("LT = Mouse2\nRT = Mouse1\n", |name| match name {
            "LT" => Some(super::LT_SOURCE),
            "RT" => Some(super::RT_SOURCE),
            _ => None,
        });
        let back = action_hash(super::MENU_BACK);
        assert!(super::shop_zoom_button(&live, true, back, 0x02));
        assert!(!super::shop_zoom_button(&live, false, back, 0x02));
        assert!(!super::shop_zoom_button(&live, true, back, 0xa2));
        assert!(!super::shop_zoom_button(&live, true, 0, 0x02));
    }

    #[test]
    fn one_zero_on_leaving_a_mode() {
        use PointMode::{Delta, Position};
        assert!(owes_zero(Some(Delta), None));
        assert!(owes_zero(Some(Position), None));
        assert!(owes_zero(Some(Delta), Some(Position)));
        assert!(!owes_zero(Some(Delta), Some(Delta)));
        assert!(!owes_zero(None, Some(Delta)));
        assert!(!owes_zero(None, None));
    }

    #[test]
    fn malformed_rows_are_skipped() {
        let t = parse_pointing_table("# c\n\nINPUT_A\tX\tdelta\nINPUT_B\tZ\tdelta\nINPUT_C\tX\tsideways\nINPUT_D\tY\nINPUT_E\tY\tposition # c\n");
        assert_eq!(t, [(action_hash("INPUT_A"), PointMode::Delta), (action_hash("INPUT_E"), PointMode::Position)]);
    }

    #[test]
    fn vehicle_wheel_look_sources_split_camera_from_wheel() {
        use super::{LOOK_X, LOOK_Y, RIGHT_X, RIGHT_Y, WHEEL_X, WHEEL_Y, look_stick_values, pictured_stick, stick_source_for_action};
        for name in [
            "INPUT_LOOK_LR",
            "INPUT_LOOK_LEFT_ONLY",
            "INPUT_LOOK_RIGHT_ONLY",
            "INPUT_VEH_GUN_LR",
            "INPUT_CINEMATIC_CAM_LR",
        ] {
            assert_eq!(stick_source_for_action(action_hash(name), WHEEL_X), LOOK_X, "{name}");
        }
        for name in [
            "INPUT_LOOK_UD",
            "INPUT_LOOK_UP_ONLY",
            "INPUT_LOOK_DOWN_ONLY",
            "INPUT_VEH_GUN_UD",
            "INPUT_CINEMATIC_CAM_UD",
            "INPUT_CINEMATIC_CAM_UP_ONLY",
            "INPUT_CINEMATIC_CAM_DOWN_ONLY",
        ] {
            assert_eq!(stick_source_for_action(action_hash(name), WHEEL_Y), LOOK_Y, "{name}");
        }
        for name in [
            "INPUT_HUD_QUICK_SELECT_RIGHT_AXIS_X",
            "INPUT_HUD_QUICK_SELECT_STICK_LEFT",
            "INPUT_HUD_QUICK_SELECT_STICK_RIGHT",
            "INPUT_RADIAL_MENU_NAV_LR",
        ] {
            assert_eq!(stick_source_for_action(action_hash(name), WHEEL_X), WHEEL_X, "{name}");
        }
        for name in [
            "INPUT_HUD_QUICK_SELECT_RIGHT_AXIS_Y",
            "INPUT_HUD_QUICK_SELECT_STICK_UP",
            "INPUT_HUD_QUICK_SELECT_STICK_DOWN",
            "INPUT_RADIAL_MENU_NAV_UD",
        ] {
            assert_eq!(stick_source_for_action(action_hash(name), WHEEL_Y), WHEEL_Y, "{name}");
        }
        assert_eq!(pictured_stick(LOOK_X), RIGHT_X);
        assert_eq!(pictured_stick(LOOK_Y), RIGHT_Y);
        assert_eq!(look_stick_values([0.4, -0.7], false), [0.4, -0.7]);
        assert_eq!(look_stick_values([0.4, -0.7], true), [0.0, 0.0]);
    }
}

