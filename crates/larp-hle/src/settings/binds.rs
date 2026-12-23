//! The rows of the new look's "Key bindings" tab, shown only with native
//! input on: the lines of `native-bindings.ini` (beside `settings.ini`).
//! The file is rewritten line by line, its comments kept, and native input
//! reads it again once changed. Defaults and resets are the bindings the
//! DLL ships (`crate::native::default_bindings`).

use std::path::{Path, PathBuf};

use super::i18n::{self, tr};

/// A row: the lines of the bindings file that are one thing to the player
/// (the same action on foot, in a car, in a boat).
#[derive(Clone)]
pub(super) struct Bind {
    /// The lines' names (`RB`, `INPUT_DIVE`, `Axis INPUT_...`), all given the
    /// same key; the first is the one shown.
    pub(super) lines: Vec<String>,
    pub(super) label: String,
    /// The same in English, which the search finds in every language.
    pub(super) english: String,
    /// One of [`SECTIONS`].
    pub(super) section: &'static str,
    /// Which key of an `Axis` line (0 plus, 1 minus); none for other lines.
    pub(super) axis: Option<usize>,
    /// The keys as written, "none" left out, in the order the file has them.
    pub(super) keys: Vec<String>,
    /// The keys a [`reset`] gives it back; `None`: the menu has changed nothing yet.
    pub(super) default: Option<Vec<String>>,
}

impl Bind {
    /// Whether key `n` is one its default does not have.
    pub(super) fn is_new(&self, n: usize) -> bool {
        self.default.as_ref().is_some_and(|d| !d.iter().any(|k| k.eq_ignore_ascii_case(&self.keys[n])))
    }

    /// Whether its keys are not its default's.
    pub(super) fn is_changed(&self) -> bool {
        self.default.as_ref().is_some_and(|d| d.len() != self.keys.len() || (0..self.keys.len()).any(|n| self.is_new(n)))
    }

    /// Whether it keeps its last key.
    fn needs_one(&self) -> bool {
        self.axis.is_some() || self.lines.iter().any(|l| needs_key(l))
    }

    /// The keys [`clear`] takes off it.
    pub(super) fn loses(&self) -> &[String] {
        self.keys.get(usize::from(self.needs_one())..).unwrap_or_default()
    }

    /// The same row with the same keys.
    pub(super) fn same(&self, other: &Self) -> bool {
        self.lines == other.lines && self.axis == other.axis && self.label == other.label && self.keys == other.keys && self.default == other.default
    }
}

/// The classic PC control groups, in their order, by the ids of their names (`super::i18n`).
pub(super) const SECTIONS: [&str; 8] = [
    "section-general",
    "section-foot",
    "section-combat",
    "section-vehicle",
    "section-car",
    "section-air",
    "section-parachute",
    "section-phone",
];
const GENERAL: &str = SECTIONS[0];
const MOVE: &str = SECTIONS[1];
const COMBAT: &str = SECTIONS[2];
const VEHICLE: &str = SECTIONS[3];
const CAR: &str = SECTIONS[4];
const AIR: &str = SECTIONS[5];
const CHUTE: &str = SECTIONS[6];
const PHONE: &str = SECTIONS[7];

/// The rows the menu knows, in the order shown: the id of its label, group, which key of an
/// `Axis` line (0 plus, 1 minus), and the lines that are the one row.
const ROWS: &[(&str, &str, Option<usize>, &[&str])] = &[
    ("bind-pause", GENERAL, None, &["Menu"]),
    ("bind-camera-view", GENERAL, None, &["CameraView"]),
    ("bind-cinematic-camera", GENERAL, None, &["INPUT_CINEMATIC_CAM"]),
    ("bind-next-camera", GENERAL, None, &["INPUT_NEXT_CAMERA"]),
    ("bind-focus", GENERAL, None, &["INPUT_FOCUS_CAM", "INPUT_FOCUS_CAM_HOLD", "INPUT_INTERACT_LOCKON"]),
    ("bind-special-ability", GENERAL, None, &["INPUT_SPECIAL_ABILITY"]),
    ("bind-character-selector", GENERAL, None, &["INPUT_SHOW_SWITCH_CHARACTER"]),
    ("bind-radio-foot", GENERAL, None, &["INPUT_PLAYER_MENU"]),
    ("bind-radio-toggle", GENERAL, None, &["INPUT_ON_FOOT_RADIO_ON_OFF"]),
    ("bind-radio-quieter", GENERAL, None, &["INPUT_HUD_QUICK_SELECT_AUDIO_VOLUME_DECREASE"]),
    ("bind-radio-louder", GENERAL, None, &["INPUT_HUD_QUICK_SELECT_AUDIO_VOLUME_INCREASE"]),
    ("bind-radio-tab-left", GENERAL, None, &["INPUT_HUD_QUICK_SELECT_AUDIO_SELECTION_PREV"]),
    ("bind-radio-tab-right", GENERAL, None, &["INPUT_HUD_QUICK_SELECT_AUDIO_SELECTION_NEXT"]),
    ("bind-next-character", GENERAL, None, &["INPUT_SCRIPT_RB", "INPUT_SWITCH_CHARACTER"]),
    ("bind-map", GENERAL, None, &["View"]),
    ("bind-minimap", GENERAL, None, &["DpadDown"]),
    ("bind-interact", GENERAL, None, &["INPUT_CONTEXT", "INPUT_LOOT", "INPUT_LOOT2", "INPUT_CONTEXT_Y", "INPUT_INTERACT_LOCKON_Y", "INPUT_INTERACT_LOCKON_ROB", "INPUT_SHOP_BUY", "INPUT_MINIGAME_ACTION", "INPUT_SCRIPT_RDOWN"]),
    ("bind-gadgets", GENERAL, None, &["WeaponSlot7"]),
    ("bind-flashlight", GENERAL, None, &["WeaponFlashlight"]),
    ("bind-smoke", GENERAL, None, &["ItemSmoke"]),
    ("bind-pills", GENERAL, None, &["ItemPills"]),
    ("bind-adrenaline", GENERAL, None, &["ItemAdrenaline"]),
    ("bind-mask", GENERAL, None, &["ItemMask"]),
    ("bind-armor", GENERAL, None, &["ItemArmor"]),
    ("bind-glasses", GENERAL, None, &["ItemGlasses"]),
    ("bind-hat", GENERAL, None, &["ItemHat"]),
    ("bind-drop-bag", GENERAL, None, &["ItemBag"]),
    ("bind-helmet", GENERAL, None, &["ItemHelmet"]),
    ("bind-headphones", GENERAL, None, &["ItemHeadphones"]),
    ("bind-menu-select", GENERAL, None, &["INPUT_FRONTEND_ACCEPT", "INPUT_CURSOR_ACCEPT"]),
    ("bind-menu-back", GENERAL, None, &["INPUT_FRONTEND_CANCEL", "INPUT_CURSOR_CANCEL", "INPUT_GAME_MENU_CANCEL"]),
    ("bind-menu-tab-left", GENERAL, None, &["INPUT_FRONTEND_LB", "INPUT_GAME_MENU_TAB_LEFT", "INPUT_GAME_MENU_TAB_LEFT_ALT"]),
    ("bind-menu-tab-right", GENERAL, None, &["INPUT_FRONTEND_RB", "INPUT_GAME_MENU_TAB_RIGHT", "INPUT_GAME_MENU_TAB_RIGHT_ALT"]),
    ("bind-shop-up", GENERAL, None, &["ShopListUp"]),
    ("bind-shop-down", GENERAL, None, &["ShopListDown"]),
    ("bind-gym-tap", GENERAL, None, &["GymTap"]),
    ("bind-forward", MOVE, None, &["MoveUp"]),
    ("bind-back", MOVE, None, &["MoveDown"]),
    ("bind-left", MOVE, None, &["MoveLeft"]),
    ("bind-right", MOVE, None, &["MoveRight"]),
    ("bind-sprint", MOVE, None, &["LS"]),
    ("bind-jump", MOVE, None, &["A"]),
    ("bind-enter-vehicle", MOVE, None, &["Y"]),
    ("bind-crouch", MOVE, None, &["B", "INPUT_DUCK"]),
    ("bind-look-behind", MOVE, None, &["RS"]),
    ("bind-dive", MOVE, None, &["INPUT_DIVE"]),
    ("bind-middle-finger-foot", MOVE, None, &["INPUT_0xE2B557A3"]),
    ("bind-aim", COMBAT, None, &["LT"]),
    ("bind-close-aim", COMBAT, None, &["INPUT_ACCURATE_AIM"]),
    ("bind-cover", COMBAT, None, &["RB"]),
    ("bind-detonate", COMBAT, None, &["INPUT_DETONATE"]),
    ("bind-reload", COMBAT, None, &["X", "INPUT_RELOAD"]),
    ("bind-attack", COMBAT, None, &["INPUT_MELEE_ATTACK_LIGHT", "INPUT_MELEE_ATTACK", "INPUT_MELEE_ATTACK_COMBO", "INPUT_MELEE_GRAPPLE_ATTACK_LIGHT", "INPUT_MELEE_GRAPPLE_ATTACK", "INPUT_MELEE_ATTACK_HEAVY", "INPUT_MELEE_GRAPPLE_ATTACK_HEAVY", "INPUT_MELEE_GRAPPLE_ATTACK_HOLD_ON", "INPUT_MELEE_ATTACK_HOLD_ON"]),
    ("bind-grab", COMBAT, None, &["INPUT_MELEE_GRAPPLE", "INPUT_MELEE_GRAPPLE_HOLD_ON", "INPUT_MELEE_GRAPPLE_AUTO_GRAB", "INPUT_MELEE_GRAPPLE_RELEASE"]),
    ("bind-block", COMBAT, None, &["INPUT_MELEE_BLOCK", "INPUT_MELEE_COUNTER"]),
    ("bind-fire", COMBAT, None, &["RT"]),
    ("bind-shoulder", COMBAT, None, &["INPUT_SWITCH_SHOULDER"]),
    ("bind-scope-in", COMBAT, None, &["INPUT_SNIPER_ZOOM_IN_SECONDARY"]),
    ("bind-scope-out", COMBAT, None, &["INPUT_SNIPER_ZOOM_OUT_SECONDARY"]),
    ("bind-steady-aim", COMBAT, None, &["SteadyAim"]),
    ("bind-weapon-light", COMBAT, None, &["INPUT_WEAPON_SPECIAL"]),
    ("bind-tag-target", COMBAT, None, &["INPUT_TAG_TARGET"]),
    ("bind-weapon-wheel", COMBAT, None, &["LB"]),
    ("bind-wheel-tab", COMBAT, None, &["INPUT_HUD_QUICK_SELECT_NEXT_WHEEL"]),
    ("bind-slot-previous", COMBAT, None, &["INPUT_HUD_QUICK_SELECT_PREV_ITEM"]),
    ("bind-slot-next", COMBAT, None, &["INPUT_HUD_QUICK_SELECT_NEXT_ITEM"]),
    ("bind-sidearms", COMBAT, None, &["WeaponSidearms"]),
    ("bind-long-guns", COMBAT, None, &["WeaponLongGuns"]),
    ("bind-melee-weapon", COMBAT, None, &["WeaponSlot6"]),
    ("bind-explosives", COMBAT, None, &["WeaponSlot5"]),
    ("bind-sidearm-1", COMBAT, None, &["WeaponSlot1"]),
    ("bind-sidearm-2", COMBAT, None, &["WeaponSlot2"]),
    ("bind-long-gun-1", COMBAT, None, &["WeaponSlot3"]),
    ("bind-long-gun-2", COMBAT, None, &["WeaponSlot4"]),
    ("bind-bare-hands", COMBAT, None, &["WeaponSlot8"]),
    ("bind-swap-hands", COMBAT, None, &["INPUT_ITEM_HAND_SWAP"]),
    ("bind-vehicle-settings", VEHICLE, None, &["INPUT_VEH_OPEN_VEHICLE_MENU"]),
    ("bind-vehicle-menu-up", VEHICLE, None, &["VehicleMenuUp"]),
    ("bind-vehicle-menu-down", VEHICLE, None, &["VehicleMenuDown"]),
    ("bind-vehicle-menu-left", VEHICLE, None, &["VehicleMenuLeft"]),
    ("bind-vehicle-menu-right", VEHICLE, None, &["VehicleMenuRight"]),
    ("bind-vehicle-menu-select", VEHICLE, None, &["VehicleMenuSelect"]),
    ("bind-headlights", VEHICLE, None, &["INPUT_VEH_HEADLIGHT_NEXT"]),
    ("bind-trailer", VEHICLE, None, &["INPUT_VEH_TOGGLE_HOOK_ATTACH"]),
    ("bind-arm-up", VEHICLE, Some(1), &["Axis INPUT_VEH_ARTICULATED_ARM_MOVE_UD"]),
    ("bind-arm-down", VEHICLE, Some(0), &["Axis INPUT_VEH_ARTICULATED_ARM_MOVE_UD"]),
    ("bind-claw", VEHICLE, None, &["INPUT_VEH_ARTICULATED_ARM_ATTACHMENT"]),
    ("bind-hotwire-left", VEHICLE, Some(1), &["Axis INPUT_0xBD2044F6"]),
    ("bind-hotwire-right", VEHICLE, Some(0), &["Axis INPUT_0xBD2044F6"]),
    ("bind-hotwire-up", VEHICLE, Some(1), &["Axis INPUT_0x1AAAE62A"]),
    ("bind-hotwire-down", VEHICLE, Some(0), &["Axis INPUT_0x1AAAE62A"]),
    ("bind-mouse-steer", VEHICLE, None, &["MouseSteer"]),
    ("bind-accelerate", CAR, None, &["INPUT_VEH_ACCELERATE", "INPUT_VEH_CAR_ACCELERATE", "INPUT_VEH_BOAT_ACCELERATE", "INPUT_VEH_OAR_DRIVEN_BOAT_ACCELERATE", "INPUT_VEH_UNDOCK_FROM_ACCELERATE"]),
    ("bind-brake", CAR, None, &["INPUT_VEH_BRAKE", "INPUT_VEH_CAR_BRAKE", "INPUT_VEH_BOAT_BRAKE", "INPUT_VEH_UNDOCK_FROM_REVERSE"]),
    ("bind-lean-forward", CAR, Some(1), &["Axis INPUT_VEH_MOVE_UD"]),
    ("bind-lean-back", CAR, Some(0), &["Axis INPUT_VEH_MOVE_UD"]),
    ("bind-drive-by", CAR, None, &["INPUT_VEH_ATTACK", "INPUT_VEH_CAR_ATTACK", "INPUT_VEH_BOAT_ATTACK"]),
    ("bind-middle-finger", CAR, None, &["MiddleFinger"]),
    ("bind-vehicle-talk", CAR, None, &["VehicleInteract"]),
    ("bind-cannon", CAR, None, &["VehicleCannon"]),
    ("bind-handbrake", CAR, None, &["INPUT_VEH_HANDBRAKE", "INPUT_VEH_HANDBRAKE_ALT"]),
    ("bind-horn", CAR, None, &["INPUT_VEH_HORN"]),
    ("bind-nitrous", CAR, None, &["Nitrous"]),
    ("bind-vehicle-duck", CAR, None, &["INPUT_VEH_DUCK"]),
    ("bind-bicycle-sprint", CAR, None, &["INPUT_VEH_PUSHBIKE_SPRINT", "INPUT_VEH_PUSHBIKE_SPRINT_ALT"]),
    ("bind-bicycle-brake", CAR, None, &["INPUT_VEH_PUSHBIKE_FRONT_BRAKE", "INPUT_VEH_PUSHBIKE_REAR_BRAKE"]),
    ("bind-bicycle-pedal", CAR, None, &["INPUT_VEH_PUSHBIKE_PEDAL", "INPUT_VEH_PUSHBIKE_PEDAL_ALT"]),
    ("bind-bicycle-hop", CAR, None, &["INPUT_VEH_PUSHBIKE_JUMP"]),
    ("bind-bicycle-bell", CAR, None, &["INPUT_VEH_PUSHBIKE_BELL"]),
    ("bind-throttle-up", AIR, None, &["INPUT_VEH_FLY_THROTTLE_UP", "INPUT_VEH_PLANE_THROTTLE_UP"]),
    ("bind-throttle-down", AIR, None, &["INPUT_VEH_FLY_THROTTLE_DOWN", "INPUT_VEH_PLANE_THROTTLE_DOWN"]),
    ("bind-yaw-left", AIR, None, &["INPUT_VEH_FLY_YAW_LEFT", "INPUT_VEH_PLANE_YAW_LEFT"]),
    ("bind-yaw-right", AIR, None, &["INPUT_VEH_FLY_YAW_RIGHT", "INPUT_VEH_PLANE_YAW_RIGHT"]),
    ("bind-roll-left", AIR, Some(1), &["Axis INPUT_VEH_FLY_ROLL_LR", "Axis INPUT_VEH_FLY_ROLL_LEFT_ONLY", "Axis INPUT_VEH_FLY_ROLL_RIGHT_ONLY", "Axis INPUT_VEH_PLANE_ROLL_LR", "Axis INPUT_VEH_PLANE_ROLL_LEFT_ONLY", "Axis INPUT_VEH_PLANE_ROLL_RIGHT_ONLY"]),
    ("bind-roll-right", AIR, Some(0), &["Axis INPUT_VEH_FLY_ROLL_LR", "Axis INPUT_VEH_FLY_ROLL_LEFT_ONLY", "Axis INPUT_VEH_FLY_ROLL_RIGHT_ONLY", "Axis INPUT_VEH_PLANE_ROLL_LR", "Axis INPUT_VEH_PLANE_ROLL_LEFT_ONLY", "Axis INPUT_VEH_PLANE_ROLL_RIGHT_ONLY"]),
    ("bind-pitch-forward", AIR, Some(1), &["Axis INPUT_VEH_FLY_PITCH_UD", "Axis INPUT_VEH_FLY_PITCH_UP_ONLY", "Axis INPUT_VEH_FLY_PITCH_DOWN_ONLY", "Axis INPUT_VEH_PLANE_PITCH_UD", "Axis INPUT_VEH_PLANE_PITCH_UP_ONLY", "Axis INPUT_VEH_PLANE_PITCH_DOWN_ONLY"]),
    ("bind-pitch-back", AIR, Some(0), &["Axis INPUT_VEH_FLY_PITCH_UD", "Axis INPUT_VEH_FLY_PITCH_UP_ONLY", "Axis INPUT_VEH_FLY_PITCH_DOWN_ONLY", "Axis INPUT_VEH_PLANE_PITCH_UD", "Axis INPUT_VEH_PLANE_PITCH_UP_ONLY", "Axis INPUT_VEH_PLANE_PITCH_DOWN_ONLY"]),
    ("bind-air-fire", AIR, None, &["INPUT_VEH_FLY_ATTACK", "INPUT_VEH_PLANE_ATTACK"]),
    ("bind-parachute-open", CHUTE, None, &["INPUT_PARACHUTE_DEPLOY"]),
    ("bind-parachute-detach", CHUTE, None, &["INPUT_PARACHUTE_DETACH"]),
    ("bind-parachute-left", CHUTE, None, &["INPUT_PARACHUTE_BRAKE_LEFT"]),
    ("bind-parachute-right", CHUTE, None, &["INPUT_PARACHUTE_BRAKE_RIGHT"]),
    ("bind-parachute-smoke", CHUTE, None, &["INPUT_PARACHUTE_SMOKE"]),
    ("bind-phone", PHONE, None, &["INPUT_PHONE"]),
    ("bind-waink", PHONE, None, &["INPUT_PHONE_CAMERA"]),
    ("bind-phone-mouse", PHONE, None, &["PhoneMouse"]),
    ("bind-photo-zoom-in", PHONE, None, &["PhotoZoomIn"]),
    ("bind-photo-zoom-out", PHONE, None, &["PhotoZoomOut"]),
    ("bind-photo-filter-left", PHONE, None, &["PhotoFilterLeft"]),
    ("bind-photo-filter-right", PHONE, None, &["PhotoFilterRight"]),
    ("bind-hang-up", PHONE, None, &["INPUT_PHONE_NOTIFICATION_REJECT"]),
    ("bind-phone-up", PHONE, None, &["DpadUp"]),
    (
        "bind-phone-down",
        PHONE,
        None,
        &[
            "INPUT_GAME_MENU_DOWN",
            "INPUT_FRONTEND_DOWN",
            "INPUT_FRONTEND_NAV_DOWN",
            "INPUT_FRONTEND_MAP_NAV_DOWN",
            "INPUT_HUD_QUICK_SELECT_AUDIO_DOWN",
            "INPUT_INTERACT_OPTION2",
            "INPUT_SCRIPT_PAD_DOWN",
        ],
    ),
    ("bind-phone-left", PHONE, None, &["DpadLeft"]),
    ("bind-phone-right", PHONE, None, &["DpadRight"]),
];

/// Lines with no row: the mouse wheel steps through the phone.
const HIDDEN: [&str; 2] = ["INPUT_GAME_MENU_LEFT", "INPUT_GAME_MENU_RIGHT"];

/// Esc always pauses (native input adds it to the `Menu` button), so the
/// "Pause" row neither shows it nor keeps it.
fn without_fixed_keys(line: &str, keys: &mut Vec<String>) {
    if line.eq_ignore_ascii_case("Menu") {
        keys.retain(|k| !k.eq_ignore_ascii_case("Esc"));
    }
}

/// The bindings file native input reads, when it is on.
pub(super) fn native_file() -> Option<PathBuf> {
    if !crate::native::enabled() {
        return None;
    }
    Some(crate::native::bindings_file())
}

/// A line's name and value, without its comment.
pub(super) fn parts(line: &str) -> Option<(&str, &str)> {
    let (name, value) = line.split(['#', ';']).next()?.split_once('=')?;
    Some((name.trim(), value.trim()))
}

/// A value as its keys, whether it says "none", and its `@ anchor`.
pub(super) fn value_parts(value: &str) -> (Vec<String>, bool, Option<&str>) {
    let (keys, anchor) = match value.split_once('@') {
        Some((k, a)) => (k, Some(a.trim())),
        None => (value, None),
    };
    let all: Vec<&str> = keys.split(',').map(str::trim).filter(|k| !k.is_empty()).collect();
    let none = all.iter().any(|k| k.eq_ignore_ascii_case("none"));
    let keys = all.iter().filter(|k| !k.eq_ignore_ascii_case("none")).map(|k| (*k).to_owned()).collect();
    (keys, none, anchor)
}

/// "VEH_CAR_ACCELERATE" as "Car accelerate".
fn words(action: &str) -> String {
    let rest = action.strip_prefix("INPUT_").unwrap_or(action);
    let rest = rest.strip_prefix("VEH_").unwrap_or(rest);
    let mut text = rest.replace('_', " ").to_lowercase();
    for (from, to) in [(" ud", " up / down"), (" lr", " left / right"), (" alt", " (second)"), ("hud ", "")] {
        text = text.replace(from, to);
    }
    let mut chars = text.chars();
    chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default()
}

fn section_of(action: &str) -> &'static str {
    let a = action.to_ascii_uppercase();
    let has = |words: &[&str]| words.iter().any(|w| a.contains(w));
    if has(&["FRONTEND_", "CURSOR_"]) {
        GENERAL
    } else if has(&["PARACHUTE"]) {
        CHUTE
    } else if has(&["DIVE", "SWIM"]) {
        MOVE
    } else if has(&["PUSHBIKE"]) {
        CAR
    } else if has(&["VEH_FLY", "VEH_PLANE"]) {
        AIR
    } else if has(&["VEH_"]) {
        CAR
    } else if has(&["PHONE"]) {
        PHONE
    } else if has(&["WEAPON", "QUICK_SELECT", "ATTACK", "AIM", "MELEE", "RELOAD", "SNIPER"]) {
        COMBAT
    } else {
        GENERAL
    }
}

/// What the menu calls the line `name`: its row's label, or its words.
pub(super) fn label_of(name: &str) -> String {
    let row = ROWS.iter().find(|r| r.3.iter().any(|n| n.eq_ignore_ascii_case(name)));
    row.map_or_else(|| words(name), |r| i18n::text(r.0))
}

/// The keys a row shows of its line `name`.
fn shown_keys(name: &str, value: &str, axis: Option<usize>) -> Vec<String> {
    if let Some(side) = axis {
        return axis_keys(value, side);
    }
    let (mut keys, _, _) = value_parts(value);
    without_fixed_keys(name, &mut keys);
    keys
}

/// The rows of a bindings file.
pub(super) fn parse(text: &str) -> Vec<Bind> {
    let find = |text: &str, name: &str| {
        text.lines().filter_map(parts).find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(n, v)| (n.to_owned(), v.to_owned()))
    };
    let row = |label: String, english: String, section, axis: Option<usize>, names: &[&str]| {
        let found: Vec<(String, String)> = names.iter().filter_map(|n| find(text, n)).collect();
        let (name, value) = found.first()?;
        let keys = shown_keys(name, value, axis);
        let lines = found.into_iter().map(|f| f.0).collect();
        Some(Bind { lines, label, english, section, axis, keys, default: None })
    };
    let mut out: Vec<Bind> = ROWS.iter().filter_map(|&(label, section, axis, names)| row(i18n::text(label), i18n::english(label), section, axis, names)).collect();
    // A line the tables do not know still gets a row of its own.
    let known = |name: &str| ROWS.iter().flat_map(|r| r.3).chain(&HIDDEN).any(|n| n.eq_ignore_ascii_case(name));
    for (name, _) in text.lines().filter_map(parts) {
        let upper = name.to_ascii_uppercase();
        // "= none" alone only keeps the pad's keys off an action: nothing to show.
        let unbound = find(text, name).is_some_and(|(_, v)| value_parts(&v).0.is_empty());
        if known(name) || unbound || upper.contains("INPUT_0X") {
            continue;
        }
        if let Some(action) = upper.strip_prefix("AXIS ") {
            let action = action.trim();
            for (n, sign) in [(0, "+"), (1, "-")] {
                let label = format!("{} ({sign})", words(action));
                out.extend(row(label.clone(), label, section_of(action), Some(n), &[name]));
            }
        } else if upper.starts_with("INPUT_") {
            out.extend(row(words(&upper), words(&upper), section_of(&upper), None, &[name]));
        }
    }
    out.sort_by_key(|b| SECTIONS.iter().position(|s| *s == b.section));
    out
}

/// `rows` with their defaults, from the shipped bindings a reset goes back to. A line that is not in it has none.
fn with_defaults(mut rows: Vec<Bind>, text: &str) -> Vec<Bind> {
    for row in &mut rows {
        let line = text.lines().filter_map(parts).find(|(n, _)| n.eq_ignore_ascii_case(&row.lines[0]));
        row.default = line.map(|(name, value)| shown_keys(name, value, row.axis));
    }
    rows
}

/// The rows as they stand; none with native input off.
pub(super) fn rows() -> Vec<Bind> {
    if native_file().is_none() {
        return Vec::new();
    }
    let rows = crate::native::bindings_text().map(|text| parse(&text)).unwrap_or_default();
    match crate::native::default_bindings() {
        Some(text) => with_defaults(rows, text),
        None => rows,
    }
}

/// The name the bindings file gives a virtual key (as `apps/larp` reads it).
pub(super) fn key_name(vk: u8) -> String {
    let name = match vk {
        0x01 => "Mouse1",
        0x02 => "Mouse2",
        0x04 => "Mouse3",
        0x05 => "Mouse4",
        0x06 => "Mouse5",
        0x08 => "Backspace",
        // The wheel's notches, as native input names them.
        0x0A => "WheelUp",
        0x0B => "WheelDown",
        0x09 => "Tab",
        0x0D => "Enter",
        0x10 | 0xA0 | 0xA1 => "Shift",
        0x11 | 0xA2 | 0xA3 => "Ctrl",
        0x12 | 0xA4 | 0xA5 => "Alt",
        0x1B => "Esc",
        0x20 => "Space",
        0x25 => "Left",
        0x26 => "Up",
        0x27 => "Right",
        0x28 => "Down",
        b'0'..=b'9' | b'A'..=b'Z' => return char::from(vk).to_string(),
        0x60..=0x69 => return format!("Numpad{}", vk - 0x60),
        _ => return format!("0x{vk:02X}"),
    };
    name.to_owned()
}

/// The key a name with modifiers (`Shift+2`) is about, and the modifiers with their last `+`.
pub(super) fn bare(key: &str) -> (&str, &str) {
    key.rfind('+').map_or((key, ""), |at| (key[at + 1..].trim(), &key[..=at]))
}

/// `key` (its virtual key) with the modifiers among `held`, as the bindings file has it.
pub(super) fn with_modifiers(vk: u8, held: &[u8]) -> String {
    let name = key_name(vk);
    const MODIFIERS: [(&str, [u8; 3]); 3] = [("Ctrl", [0x11, 0xA2, 0xA3]), ("Shift", [0x10, 0xA0, 0xA1]), ("Alt", [0x12, 0xA4, 0xA5])];
    if MODIFIERS.iter().any(|m| m.0 == name) {
        return name;
    }
    let with: String = MODIFIERS.iter().filter(|m| m.1.iter().any(|vk| held.contains(vk))).map(|m| format!("{}+", m.0)).collect();
    with + &name
}

/// The label the prompts' pictures of a mouse go by (`larp_game::prompts::mouse_picture`), for a key without
/// modifiers as the file names it; `None`: it has no picture.
pub(super) fn picture_label(key: &str) -> Option<&'static str> {
    Some(match key.trim().to_ascii_uppercase().as_str() {
        "MOUSE1" => "LMB",
        "MOUSE2" => "RMB",
        "MOUSE3" => "MMB",
        "MOUSE4" => "M4",
        "MOUSE5" => "M5",
        "WHEELUP" => "Wh\u{2191}",
        "WHEELDOWN" => "Wh\u{2193}",
        _ => return None,
    })
}

/// What a key cap shows for a key as the file names it.
pub(super) fn cap_text(key: &str) -> String {
    let (alone, with) = bare(key);
    if !with.is_empty() {
        return format!("{with}{}", cap_text(alone));
    }
    let upper = key.trim().to_ascii_uppercase();
    let shown = match upper.as_str() {
        "MOUSE1" => "LMB",
        "MOUSE2" => "RMB",
        "MOUSE3" => "MMB",
        "MOUSE4" => "Mouse 4",
        "MOUSE5" => "Mouse 5",
        "WHEELUP" => "Wheel \u{2191}",
        "WHEELDOWN" => "Wheel \u{2193}",
        "UP" => "\u{2191}",
        "DOWN" => "\u{2193}",
        "LEFT" => "\u{2190}",
        "RIGHT" => "\u{2192}",
        "ESC" => "Esc",
        _ => "",
    };
    if !shown.is_empty() {
        return shown.to_owned();
    }
    if let Some(n) = upper.strip_prefix("NUMPAD") {
        return format!("Num {n}");
    }
    if let Some(vk) = upper.strip_prefix("0X").and_then(|h| u8::from_str_radix(h, 16).ok()) {
        let mark = match vk {
            0x14 => "Caps",
            0x21 => "PgUp",
            0x22 => "PgDn",
            0x23 => "End",
            0x24 => "Home",
            0x2D => "Ins",
            0x2E => "Del",
            0x70..=0x7B => return format!("F{}", vk - 0x6F),
            0xBA => ";",
            0xBB => "=",
            0xBC => ",",
            0xBD => "-",
            0xBE => ".",
            0xBF => "/",
            0xC0 => "`",
            0xDB => "[",
            0xDC => "\\",
            0xDD => "]",
            0xDE => "'",
            _ => return key.to_owned(),
        };
        return mark.to_owned();
    }
    key.to_owned()
}

/// [`cap_text`] for a sentence: no line ends inside it.
pub(super) fn key_text(key: &str) -> String {
    cap_text(key).replace(' ', "\u{A0}")
}

/// A change to a row's keys, by their places in [`Bind::keys`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum Change<'a> {
    /// This key at this place; one past the last adds it.
    Put(usize, &'a str),
    Drop(usize),
    /// All off; where a key is needed ([`needs_key`]) the first stays.
    Clear,
}

/// Whether the line takes no "unbound": movement needs all four keys, and an axis both of its own.
fn needs_key(line: &str) -> bool {
    let line = line.to_ascii_uppercase();
    line.starts_with("MOVE") || line.starts_with("AXIS ")
}

/// The keys of one side of an `Axis` line: the plus key and the minus key, then more of each in turn.
fn axis_keys(value: &str, side: usize) -> Vec<String> {
    value.split(',').map(str::trim).skip(side).step_by(2).filter(|k| !k.is_empty() && !k.eq_ignore_ascii_case("none")).map(str::to_owned).collect()
}

/// `keys` with `change`, no key twice.
fn changed(mut keys: Vec<String>, change: Change, needs_key: bool) -> Vec<String> {
    match change {
        Change::Put(at, key) => {
            // The lines of a row may differ in how many they have.
            match keys.get_mut(at) {
                Some(old) => *old = key.to_owned(),
                None => keys.push(key.to_owned()),
            }
        }
        Change::Drop(at) if at < keys.len() && !(needs_key && keys.len() == 1) => {
            keys.remove(at);
        }
        Change::Drop(_) => {}
        Change::Clear => keys.truncate(usize::from(needs_key)),
    }
    let mut out: Vec<String> = Vec::new();
    for key in keys {
        if !out.iter().any(|k| k.eq_ignore_ascii_case(&key)) {
            out.push(key);
        }
    }
    out
}

/// The value of the line named `line` after `change`.
fn new_value(value: &str, line: &str, axis: Option<usize>, change: Change) -> String {
    if let Some(side) = axis {
        let mut sides = [axis_keys(value, 0), axis_keys(value, 1)];
        sides[side] = changed(std::mem::take(&mut sides[side]), change, true);
        let pairs = sides[0].len().max(sides[1].len()).max(1);
        let at = |n: usize, side: usize| sides[side].get(n).map_or("none", String::as_str);
        return (0..pairs).map(|n| format!("{}, {}", at(n, 0), at(n, 1))).collect::<Vec<_>>().join(", ");
    }
    let (mut keys, mut none, anchor) = value_parts(value);
    without_fixed_keys(line, &mut keys);
    keys = changed(keys, change, needs_key(line));
    // An action whose first key is chosen here is off its button's keys ("none"), and so is one
    // with no key left; in the menus it stays on the button's too.
    let action = line.to_ascii_uppercase();
    let menus = ["INPUT_FRONTEND_", "INPUT_CURSOR_", "INPUT_GAME_MENU_"].iter().any(|m| action.starts_with(m));
    if action.starts_with("INPUT_") && !menus && (keys.is_empty() || matches!(change, Change::Put(0, _))) {
        none = true;
    } else if keys.is_empty() {
        none = false;
    }
    let mut all = if none { vec!["none".to_owned()] } else { Vec::new() };
    all.extend(keys);
    let mut out = all.join(", ");
    if let Some(a) = anchor {
        out.push_str(" @ ");
        out.push_str(a);
    }
    out
}

/// A line's comment (`;` or `#` as `parts` reads them), with the blanks
/// before it; empty when there is none.
fn comment_of(line: &str) -> &str {
    match line.find(['#', ';']) {
        Some(at) => &line[line[..at].trim_end().len()..],
        None => "",
    }
}

/// `text` with the value of the line named `name` replaced.
pub(super) fn with_value(text: &str, name: &str, value: &str) -> String {
    let end = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out: Vec<String> = text
        .lines()
        .map(|line| match parts(line) {
            Some((n, _)) if n.eq_ignore_ascii_case(name) => format!("{n} = {value}{}", comment_of(line)),
            _ => line.to_owned(),
        })
        .collect();
    out.push(String::new());
    out.join(end)
}

/// Rewrites each line of `row` in the file with `value_of` its name and
/// present value.
fn rewrite(path: &Path, row: &Bind, value_of: impl Fn(&str, &str) -> Option<String>) -> Result<(), String> {
    let before = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut text = before.clone();
    for line in &row.lines {
        let old = text.lines().filter_map(parts).find(|(n, _)| n.eq_ignore_ascii_case(line)).map(|(_, v)| v.to_owned());
        if let Some(value) = old.and_then(|old| value_of(line, &old)) {
            text = with_value(&text, line, &value);
        }
    }
    // Not saved if the file changed since it was read (a hand edit or the launcher meanwhile).
    super::save_checked(path, Some(&before), &text).map_err(|e| e.to_string())
}

/// The row the menu began waiting a key for: its lines and axis, to know it
/// again when the key comes (the file may have been edited by hand meanwhile,
/// and the waiting row is only an index into the rows read then).
static WAITING_ROW: std::sync::Mutex<Option<(Vec<String>, Option<usize>)>> = std::sync::Mutex::new(None);

/// Notes `row` as the one a key is being waited for.
pub(super) fn expect_key_for(row: &Bind) {
    if let Ok(mut w) = WAITING_ROW.lock() {
        *w = Some((row.lines.clone(), row.axis));
    }
}

/// Whether `row` is the one noted by `expect_key_for` (any row, when none
/// was noted).
fn is_expected(expected: Option<&(Vec<String>, Option<usize>)>, row: &Bind) -> bool {
    expected.is_none_or(|(lines, axis)| *lines == row.lines && *axis == row.axis)
}

/// What the menu says after a change.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Note {
    pub(super) text: String,
    /// After it, standing out: what else is on the new key.
    pub(super) also: Option<String>,
}

impl Note {
    /// All of it on one line.
    pub(super) fn line(&self) -> String {
        [&self.text].into_iter().chain(&self.also).map(String::as_str).collect::<Vec<_>>().join(" ")
    }
}

impl From<String> for Note {
    fn from(text: String) -> Self {
        Self { text, also: None }
    }
}

/// What the menu says after `row` was given the key `vk` (`None`: unbound).
pub(super) fn bind(row: &Bind, vk: Option<u8>) -> Note {
    match vk {
        Some(vk) => put(row, 0, &key_name(vk)),
        None => clear(row).into(),
    }
}

/// `row` takes the key named `name` at `place` of its keys, one past the last to add it. What the menu says then.
pub(super) fn put(row: &Bind, place: usize, name: &str) -> Note {
    // Walking takes a key alone.
    let name = if row.lines.iter().any(|l| l.to_ascii_uppercase().starts_with("MOVE")) { bare(name).0 } else { name };
    if let Err(said) = change(row, Change::Put(place, name)) {
        return said.into();
    }
    println!("settings       menu: {} -> {name} (key {})", row.lines.join(", "), place + 1);
    let others: Vec<String> = rows()
        .into_iter()
        .filter(|b| (b.lines != row.lines || b.axis != row.axis) && b.keys.iter().any(|k| k.eq_ignore_ascii_case(name)))
        .map(|b| b.label)
        .collect();
    let more = others.len().saturating_sub(3);
    let named = i18n::list(&others[..others.len() - more]);
    let also = match (others.len(), more) {
        (0, _) => None,
        (_, 0) => Some(tr!("note-also", others = named)),
        _ => Some(tr!("note-also-more", others = named, count = more)),
    };
    Note { text: tr!("note-bound", action = row.label.as_str(), key = key_text(name)), also }
}

/// `row` loses the key at `place` of its keys.
pub(super) fn drop_key(row: &Bind, place: usize) -> String {
    let Some(key) = row.keys.get(place) else { return tr!("note-no-key-there", action = row.label.as_str()) };
    if row.keys.len() == 1 {
        return clear(row);
    }
    match change(row, Change::Drop(place)) {
        Ok(()) => tr!("note-dropped", action = row.label.as_str(), key = key_text(key)),
        Err(said) => said,
    }
}

/// `row` loses its keys, all but the first where it needs one.
pub(super) fn clear(row: &Bind) -> String {
    let needed = row.needs_one();
    if needed && row.keys.len() <= 1 {
        return tr!("note-needs-key", action = row.label.as_str());
    }
    match change(row, Change::Clear) {
        Ok(()) if needed => tr!("note-only", action = row.label.as_str(), key = key_text(&row.keys[0])),
        Ok(()) => tr!("note-unbound", action = row.label.as_str()),
        Err(said) => said,
    }
}

/// Writes `what` to the lines of `row`; `Err`: what the menu says instead.
fn change(row: &Bind, what: Change) -> Result<(), String> {
    let path = native_file().ok_or_else(String::new)?;
    let expected = WAITING_ROW.lock().ok().and_then(|mut w| w.take());
    if !is_expected(expected.as_ref(), row) {
        return Err(tr!("note-file-changed"));
    }
    rewrite(&path, row, |line, old| Some(new_value(old, line, row.axis, what))).map_err(|e| tr!("note-not-saved", error = e))
}

/// `row` back to its lines in the shipped bindings.
pub(super) fn reset(row: &Bind) -> Option<String> {
    let path = native_file()?;
    let text = crate::native::default_bindings()?;
    let default = |line: &str, _: &str| {
        text.lines().filter_map(parts).find(|(n, _)| n.eq_ignore_ascii_case(line)).map(|(_, v)| v.to_owned())
    };
    Some(match rewrite(&path, row, default) {
        Ok(()) => tr!("note-to-default", action = row.label.as_str()),
        Err(e) => tr!("note-not-saved", error = e),
    })
}

/// The whole file back to the shipped bindings.
pub(super) fn reset_all() -> Option<String> {
    let path = native_file()?;
    let text = crate::native::default_bindings()?;
    let previous = super::read_settings(&path).ok()?;
    if previous.as_deref() == Some(text) {
        return None;
    }
    Some(match super::save_checked(&path, previous.as_deref(), text) {
        Ok(()) => tr!("note-all-to-default"),
        Err(e) => tr!("note-not-saved", error = e.to_string()),
    })
}

/// Every id the tables here have.
#[cfg(test)]
pub(super) fn ids() -> Vec<&'static str> {
    ROWS.iter().map(|r| r.0).chain(SECTIONS).collect()
}

#[cfg(test)]
mod tests {
    use super::{Bind, Change, bare, cap_text, is_expected, new_value, parse, with_defaults, with_modifiers, with_value};

    const FILE: &str = "# notes\r\nA = Space, Enter\r\nINPUT_DIVE = none, Ctrl\r\nINPUT_DUCK = Ctrl @ INPUT_JUMP\r\nAxis INPUT_VEH_FLY_ROLL_LR = Numpad6, Numpad4\r\nINPUT_0x1234 = 1\r\nINPUT_FRONTEND_ACCEPT = Mouse1\r\nINPUT_SOMETHING_NEW = K\r\n";

    /// Not a key: the actions the mouse holds a position for.
    const NOT_KEYS: [&str; 2] = ["MousePointing", crate::settings::keychanges::VERSION_LINE];

    #[test]
    fn every_shipped_key_has_a_named_row() {
        let missing: Vec<&str> = include_str!("../../../larp-native/src/native-bindings.example.ini")
            .lines()
            .filter_map(super::parts)
            .filter(|(name, value)| !value.eq_ignore_ascii_case("none") && !NOT_KEYS.contains(name) && !super::HIDDEN.contains(name))
            .filter(|(name, _)| {
                let sides = |side| super::ROWS.iter().any(|r| r.2 == side && r.3.iter().any(|n| n.eq_ignore_ascii_case(name)));
                !(if name.starts_with("Axis ") { sides(Some(0)) && sides(Some(1)) } else { sides(None) })
            })
            .map(|(name, _)| name)
            .collect();
        assert!(missing.is_empty(), "no row in the menu for {missing:?}");
    }

    #[test]
    fn the_lines_become_rows_in_their_sections() {
        let rows = parse(FILE);
        let labels: Vec<&str> = rows.iter().map(|r| r.label.as_str()).collect();
        assert_eq!(labels, ["Menu select", "Something new", "Jump", "Crouch / Stealth", "Dive", "Roll left", "Roll right"]);
        assert_eq!(rows[3].keys, ["Ctrl"]);
        assert_eq!(rows[5].keys, ["Numpad4"]);
    }

    #[test]
    fn esc_is_not_the_players_to_bind() {
        let rows = parse("Menu = Esc, P\nDpadDown = Z, Down\n");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].keys, ["P"]);
        assert_eq!((rows[1].label.as_str(), rows[1].keys.clone()), ("Minimap  (hold for camera menu)", vec!["Z".to_owned(), "Down".to_owned()]));
        assert_eq!(new_value("Esc, P", "Menu", None, Change::Put(0, "J")), "J");
        assert_eq!(new_value("Esc, P", "Menu", None, Change::Clear), "");
    }

    #[test]
    fn lines_that_are_one_thing_are_one_row() {
        let file = "B = Ctrl, Backspace\nINPUT_DUCK = Ctrl @ INPUT_JUMP\n";
        let rows = parse(file);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].lines, ["B", "INPUT_DUCK"]);
        assert_eq!(rows[0].keys, ["Ctrl", "Backspace"]);
    }

    #[test]
    fn a_new_key_keeps_what_its_kind_of_line_needs() {
        assert_eq!(new_value("Space, Enter", "A", None, Change::Put(0, "J")), "J, Enter");
        assert_eq!(new_value("Space, Enter", "A", None, Change::Put(0, "Enter")), "Enter");
        assert_eq!(new_value("Ctrl @ INPUT_JUMP", "INPUT_DUCK", None, Change::Put(0, "Z")), "none, Z @ INPUT_JUMP");
        assert_eq!(new_value("none, Ctrl", "INPUT_DIVE", None, Change::Clear), "none");
        assert_eq!(new_value("Mouse3", "INPUT_GAME_MENU_CANCEL", None, Change::Clear), "");
        assert_eq!(new_value("Numpad6, Numpad4", "Axis INPUT_VEH_FLY_ROLL_LR", Some(1), Change::Put(0, "K")), "Numpad6, K");
        assert_eq!(new_value("Mouse1", "INPUT_FRONTEND_ACCEPT", None, Change::Put(0, "Enter")), "Enter");
    }

    #[test]
    fn a_second_key_is_added_changed_and_taken_off_alone() {
        use Change::{Clear, Drop, Put};
        let of = |value: &str, line: &str, change| new_value(value, line, None, change);
        assert_eq!(of("none, Ctrl", "INPUT_DIVE", Put(1, "J")), "none, Ctrl, J");
        assert_eq!(of("none, Ctrl, J", "INPUT_DIVE", Put(0, "K")), "none, K, J");
        assert_eq!(of("none, Ctrl, J", "INPUT_DIVE", Put(1, "K")), "none, Ctrl, K");
        assert_eq!(of("none, Ctrl, J", "INPUT_DIVE", Drop(0)), "none, J");
        assert_eq!(of("none, Ctrl", "INPUT_DIVE", Drop(0)), "none");
        // Its button's keys stay an action's when one is only added.
        assert_eq!(of("Ctrl @ INPUT_JUMP", "INPUT_DUCK", Put(1, "J")), "Ctrl, J @ INPUT_JUMP");
        assert_eq!(of("none, Ctrl", "INPUT_DIVE", Put(1, "ctrl")), "none, Ctrl");
        assert_eq!(of("W", "MoveUp", Put(1, "Up")), "W, Up");
        assert_eq!(of("W, Up", "MoveUp", Drop(0)), "Up");
        assert_eq!(of("W, Up", "MoveUp", Clear), "W");
        assert_eq!(of("W", "MoveUp", Drop(0)), "W");
    }

    #[test]
    fn each_side_of_an_axis_has_its_own_second_key() {
        let of = |value: &str, side, change| new_value(value, "Axis INPUT_VEH_MOVE_UD", Some(side), change);
        let two = of("Ctrl, Shift", 1, Change::Put(1, "Numpad8"));
        assert_eq!(two, "Ctrl, Shift, none, Numpad8");
        let rows = parse(&format!("Axis INPUT_VEH_MOVE_UD = {two}\n"));
        assert_eq!((rows[0].label.as_str(), rows[0].keys.join(" ")), ("Lean forward", "Shift Numpad8".to_owned()));
        assert_eq!(rows[1].keys, ["Ctrl"]);
        assert_eq!(of(&two, 0, Change::Put(1, "J")), "Ctrl, Shift, J, Numpad8");
        assert_eq!(of(&two, 1, Change::Drop(0)), "Ctrl, Numpad8");
        assert_eq!(of(&two, 1, Change::Clear), "Ctrl, Shift");
        assert_eq!(of("Ctrl, Shift", 0, Change::Clear), "Ctrl, Shift");
        assert_eq!(of("none, Shift", 0, Change::Put(0, "J")), "J, Shift");
    }

    #[test]
    fn a_key_is_only_given_to_the_row_it_was_waited_for() {
        let rows = parse("A = Space\nB = Ctrl\n");
        let [a, b]: [Bind; 2] = rows.try_into().ok().unwrap();
        let waited = (a.lines.clone(), a.axis);
        assert!(is_expected(Some(&waited), &a));
        assert!(!is_expected(Some(&waited), &b));
        assert!(is_expected(None, &b));
    }

    #[test]
    fn a_row_knows_its_default() {
        let file = "Menu = Esc, J\nA = Space\nB = Ctrl, k\nX = none\nMoveUp = W\nAxis INPUT_VEH_FLY_ROLL_LR = Numpad6, K\nINPUT_NEW = L\n";
        let before = "Menu = Esc, P\nA = Space ; jump\nB = K, Ctrl\nX = R\nMoveUp = W\nAxis INPUT_VEH_FLY_ROLL_LR = Numpad6, Numpad4\n";
        let rows = with_defaults(parse(file), before);
        let row = |line: &str, axis| rows.iter().find(|r| r.lines[0] == line && r.axis == axis).unwrap();
        let roll = "Axis INPUT_VEH_FLY_ROLL_LR";
        let changed = [row("Menu", None), row("X", None), row(roll, Some(1))];
        assert!(changed.iter().all(|r| r.is_changed()));
        assert_eq!(row("Menu", None).default.as_deref(), Some(&["P".to_owned()][..]));
        assert!(row("Menu", None).is_new(0) && row(roll, Some(1)).is_new(0));
        for same in [row("A", None), row("B", None), row(roll, Some(0)), row("INPUT_NEW", None)] {
            assert!(!same.is_changed() && !same.is_new(0), "{}", same.lines[0]);
        }
        assert_eq!(row("B", None).loses(), ["Ctrl", "k"]);
        assert!([row("X", None), row("MoveUp", None), row(roll, Some(0))].iter().all(|r| r.loses().is_empty()));
        assert!(!parse(file)[0].is_changed(), "never changed by the menu");
    }

    #[test]
    fn a_comment_on_the_line_is_kept() {
        let file = "A = Space ; jump\nB = Ctrl # duck\nX = R;reload\nY = Y\n";
        assert_eq!(with_value(file, "A", "J"), "A = J ; jump\nB = Ctrl # duck\nX = R;reload\nY = Y\n");
        assert_eq!(with_value(file, "B", "Z, Enter"), "A = Space ; jump\nB = Z, Enter # duck\nX = R;reload\nY = Y\n");
        assert_eq!(with_value(file, "X", "T"), "A = Space ; jump\nB = Ctrl # duck\nX = T;reload\nY = Y\n");
        assert_eq!(with_value(file, "Y", "U"), "A = Space ; jump\nB = Ctrl # duck\nX = R;reload\nY = U\n");
    }

    #[test]
    fn a_key_has_its_modifiers_before_it() {
        assert_eq!(with_modifiers(b'2', &[0x10, 0xA1, b'2']), "Shift+2");
        assert_eq!(with_modifiers(5, &[0xA4, 0xA2]), "Ctrl+Alt+Mouse4");
        assert_eq!(with_modifiers(b'2', b"W"), "2");
        assert_eq!(with_modifiers(0x10, &[0x10, 0x11]), "Shift", "a modifier alone");
        assert_eq!((cap_text("Shift+Mouse1").as_str(), bare("Ctrl+Alt+K"), bare("K")), ("Shift+LMB", ("K", "Ctrl+Alt+"), ("K", "")));
        let rows = parse("WeaponSlot2 = 2\nItemMask = Shift+2\n");
        assert_eq!(rows.iter().map(|r| (r.label.as_str(), r.keys.join(" "))).collect::<Vec<_>>(), [("Mask on / off", "Shift+2".to_owned()), ("Sidearm 2 toggle", "2".to_owned())]);
    }

    #[test]
    fn only_the_named_line_changes() {
        let out = with_value(FILE, "INPUT_DIVE", "none, Z");
        assert_eq!(out, FILE.replace("none, Ctrl", "none, Z"));
    }
}
