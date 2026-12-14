//! F10 > Pad (`crate::settings::menu`): the pad's buttons as the player binds them, its vibration strength and a
//! stick dead zone, kept in pad.ini beside the settings file; and what the pad is and how full its battery is, for
//! the menu and the F3 panel (`larp_gpu::overlay::perf::set_pad`).
//!
//! The binds are a permutation of the pad's fourteen buttons (a bind swaps two): no button is ever lost, and the
//! layer's own menu keeps reading the buttons as they are on the pad (only what the title gets is bound).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PADS, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP, VIEW, X,
    Y,
};

/// The bindable buttons: their bit, their key in pad.ini, their Xbox name and their PlayStation name.
pub const BUTTONS: [(u32, &str, &str, &str); 14] = [
    (A, "a", "A", "Cross"),
    (B, "b", "B", "Circle"),
    (X, "x", "X", "Square"),
    (Y, "y", "Y", "Triangle"),
    (LEFT_SHOULDER, "lb", "LB", "L1"),
    (RIGHT_SHOULDER, "rb", "RB", "R1"),
    (LEFT_STICK, "ls", "LS (click)", "L3"),
    (RIGHT_STICK, "rs", "RS (click)", "R3"),
    (VIEW, "view", "View", "Create / Share"),
    (MENU, "menu", "Menu", "Options"),
    (UP, "up", "D-pad up", "D-pad up"),
    (DOWN, "down", "D-pad down", "D-pad down"),
    (LEFT, "left", "D-pad left", "D-pad left"),
    (RIGHT, "right", "D-pad right", "D-pad right"),
];
const ALL_BITS: u32 = A | B | X | Y | LEFT_SHOULDER | RIGHT_SHOULDER | LEFT_STICK | RIGHT_STICK | VIEW | MENU | UP | DOWN | LEFT | RIGHT;

/// The names the menu shows: as the pad is (auto), or as the player picked.
pub const LAYOUTS: [&str; 3] = ["auto", "xbox", "playstation"];
/// Vibration strengths offered, in percent.
pub const VIBRATIONS: [u32; 9] = [0, 25, 50, 75, 100, 125, 150, 175, 200];
/// Stick dead zones offered, in percent (0: the title's own only).
pub const DEAD_ZONES: [u32; 7] = [0, 5, 10, 15, 20, 25, 30];

/// For each button (by [`BUTTONS`] index, the button the title gets), the index of the pad's button that presses
/// it, four bits each. The identity at the start.
static MAP: AtomicU64 = AtomicU64::new(IDENTITY);
const IDENTITY: u64 = {
    let mut m = 0u64;
    let mut i = 0;
    while i < 14 {
        m |= (i as u64) << (i * 4);
        i += 1;
    }
    m
};
static LAYOUT: AtomicU32 = AtomicU32::new(0);
static VIBRATION: AtomicU32 = AtomicU32::new(100);
static DEAD_ZONE: AtomicU32 = AtomicU32::new(0);
/// pad.ini, beside the settings file ([`load`]).
static FILE: OnceLock<PathBuf> = OnceLock::new();

fn source_of(map: u64, target: usize) -> usize {
    ((map >> (target * 4)) & 0xF) as usize
}

/// The pad's button that presses button `target` for the title (both [`BUTTONS`] indices).
pub fn bound(target: usize) -> usize {
    source_of(MAP.load(Ordering::Relaxed), target)
}

/// Button `target` pressed by the pad's button `source` from now on; the button that `source` pressed before gets
/// `target`'s old one (a swap, so every button stays reachable).
pub fn bind(target: usize, source: usize) {
    let mut map = MAP.load(Ordering::Relaxed);
    let old = source_of(map, target);
    if let Some(other) = (0..BUTTONS.len()).find(|&t| t != target && source_of(map, t) == source) {
        map = (map & !(0xF << (other * 4))) | ((old as u64) << (other * 4));
    }
    map = (map & !(0xF << (target * 4))) | ((source as u64) << (target * 4));
    MAP.store(map, Ordering::Relaxed);
}

pub fn reset() {
    MAP.store(IDENTITY, Ordering::Relaxed);
    LAYOUT.store(0, Ordering::Relaxed);
    VIBRATION.store(100, Ordering::Relaxed);
    DEAD_ZONE.store(0, Ordering::Relaxed);
}

pub fn layout() -> usize {
    LAYOUT.load(Ordering::Relaxed) as usize % LAYOUTS.len()
}
pub fn set_layout(i: usize) {
    LAYOUT.store((i % LAYOUTS.len()) as u32, Ordering::Relaxed);
}
pub fn vibration() -> u32 {
    VIBRATION.load(Ordering::Relaxed)
}
pub fn set_vibration(percent: u32) {
    VIBRATION.store(percent.min(200), Ordering::Relaxed);
}
pub fn dead_zone() -> u32 {
    DEAD_ZONE.load(Ordering::Relaxed)
}
pub fn set_dead_zone(percent: u32) {
    DEAD_ZONE.store(percent.min(30), Ordering::Relaxed);
}

/// A motor level the title asked for, at the player's strength.
pub(super) fn scaled(level: f32) -> f32 {
    level * vibration() as f32 / 100.0
}

/// Whether the menu names the buttons as a PlayStation pad's.
pub fn playstation_names() -> bool {
    match layout() {
        1 => false,
        2 => true,
        _ => info().kind == Kind::PlayStation,
    }
}

/// A button's name as the menu shows it.
pub fn name(i: usize) -> &'static str {
    if playstation_names() { BUTTONS[i].3 } else { BUTTONS[i].2 }
}

/// The buttons as the title is to get them, and the sticks past the dead zone.
pub(super) fn apply(mut pads: [Option<PadState>; PADS]) -> [Option<PadState>; PADS] {
    start_battery_watch();
    let map = MAP.load(Ordering::Relaxed);
    let dead = dead_zone() as f32 / 100.0;
    if map == IDENTITY && dead == 0.0 {
        return pads;
    }
    for pad in pads.iter_mut().flatten() {
        if map != IDENTITY {
            pad.buttons = remap(map, pad.buttons);
        }
        if dead > 0.0 {
            (pad.left_x, pad.left_y) = past_dead_zone(pad.left_x, pad.left_y, dead);
            (pad.right_x, pad.right_y) = past_dead_zone(pad.right_x, pad.right_y, dead);
        }
    }
    pads
}

fn remap(map: u64, buttons: u32) -> u32 {
    let mut out = buttons & !ALL_BITS;
    for (target, &(bit, ..)) in BUTTONS.iter().enumerate() {
        if buttons & BUTTONS[source_of(map, target)].0 != 0 {
            out |= bit;
        }
    }
    out
}

/// A stick inside `dead` (0 to 1) at rest, outside it scaled so the edge of the dead zone is 0 and the rim stays 1.
fn past_dead_zone(x: f32, y: f32, dead: f32) -> (f32, f32) {
    let m = x.hypot(y);
    if m <= dead {
        return (0.0, 0.0);
    }
    let k = ((m - dead) / (1.0 - dead)).min(1.0) / m;
    (x * k, y * k)
}

/// The pad's buttons held at the menu's last poll (as on the pad), for binding.
static MENU_RAW: AtomicU32 = AtomicU32::new(0);
pub(super) fn set_menu_raw(buttons: u32) {
    MENU_RAW.store(buttons, Ordering::Relaxed);
}
pub fn menu_raw() -> u32 {
    MENU_RAW.load(Ordering::Relaxed)
}
/// The [`BUTTONS`] index of a button held in `buttons`, the first in that order.
pub fn button_in(buttons: u32) -> Option<usize> {
    BUTTONS.iter().position(|&(bit, ..)| buttons & bit != 0)
}

/// Reads pad.ini beside the settings file at `settings`; no file, the defaults.
pub fn load(settings: &Path) {
    let path = settings.with_file_name("pad.ini");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let mut map = IDENTITY;
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with(';') || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else { continue };
            let (key, value) = (key.trim().to_ascii_lowercase(), value.trim().to_ascii_lowercase());
            match key.as_str() {
                "layout" => {
                    if let Some(i) = LAYOUTS.iter().position(|&l| l == value) {
                        set_layout(i);
                    }
                }
                "vibration" => {
                    if let Ok(v) = value.trim_end_matches('%').parse() {
                        set_vibration(v);
                    }
                }
                "dead_zone" => {
                    if let Ok(v) = value.trim_end_matches('%').parse() {
                        set_dead_zone(v);
                    }
                }
                _ => {
                    let target = BUTTONS.iter().position(|b| b.1 == key);
                    let source = BUTTONS.iter().position(|b| b.1 == value);
                    if let (Some(t), Some(s)) = (target, source) {
                        map = (map & !(0xF << (t * 4))) | ((s as u64) << (t * 4));
                    }
                }
            }
        }
        // A file edited by hand into something that is not a permutation: the binds are left as they were.
        let mut seen = 0u32;
        for t in 0..BUTTONS.len() {
            seen |= 1 << source_of(map, t);
        }
        if seen == (1 << BUTTONS.len()) - 1 {
            MAP.store(map, Ordering::Relaxed);
        } else {
            tracing::warn!(path = %path.display(), "pad.ini: two buttons bound to one; binds left as on the pad");
        }
        println!("settings       pad binds, vibration and dead zone from {}", path.display());
    }
    let _ = FILE.set(path);
}

/// Writes pad.ini; its name, or why it was not written.
pub fn save() -> Result<String, String> {
    let Some(path) = FILE.get() else { return Err("pad.ini".to_owned()) };
    let mut text = String::from("; jaxe: F10 > Pad. <button the game gets> = <button on the pad>.\n");
    text.push_str(&format!("layout = {}\n", LAYOUTS[layout()]));
    text.push_str(&format!("vibration = {}\n", vibration()));
    text.push_str(&format!("dead_zone = {}\n", dead_zone()));
    for (t, b) in BUTTONS.iter().enumerate() {
        text.push_str(&format!("{} = {}\n", b.1, BUTTONS[bound(t)].1));
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(path, text).map(|()| name).map_err(|e| e.to_string())
}

/// What the pad is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    None,
    Xbox,
    PlayStation,
    Other,
}

/// How the pad is powered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Power {
    #[default]
    Unknown,
    Battery,
    Charging,
    Full,
    Wired,
}

#[derive(Clone, Debug, Default)]
pub struct Info {
    pub kind: Kind,
    pub name: String,
    /// Percent, `None` when the pad does not say.
    pub percent: Option<u8>,
    pub power: Power,
    /// XInput only says empty, low, medium or full: the percent is that level's.
    pub approx: bool,
}

/// What SDL said of each slot's pad (`sdl`'s thread): its name, SDL's type, power state and percent.
static SDL_PADS: Mutex<[Option<(String, i32, i32, i32)>; PADS]> = Mutex::new([const { None }; PADS]);
/// The PlayStation pad's battery from its HID reports (`playstation`): percent, then the [`Power`] above it; `MAX`
/// for none.
static PS_BATTERY: AtomicU32 = AtomicU32::new(u32::MAX);
/// The pad's state, as [`info`] gives it.
static INFO: Mutex<Option<Info>> = Mutex::new(None);

pub(super) fn set_sdl_pad(slot: usize, pad: Option<(String, i32, i32, i32)>) {
    if let Some(s) = super::lock(&SDL_PADS).get_mut(slot) {
        *s = pad;
    }
}

/// The battery in a Sony HID input report, if the report has it.
pub(super) fn ps_report(dualsense: bool, report: &[u8], bluetooth: bool) {
    let at = match (dualsense, report.first(), bluetooth) {
        (true, Some(0x01), false) => 53,
        (true, Some(0x31), true) => 54,
        (false, Some(0x01), false) => 30,
        (false, Some(0x11), _) => 32,
        _ => return,
    };
    let Some(&status) = report.get(at) else { return };
    let level = u32::from(status & 0x0F);
    let (percent, power) = if dualsense {
        match status >> 4 {
            0 => ((level * 10 + 5).min(100), Power::Battery),
            1 => ((level * 10 + 5).min(100), Power::Charging),
            2 => (100, Power::Full),
            _ => return,
        }
    } else if status & 0x10 != 0 {
        if level >= 10 { (100, Power::Full) } else { (level * 10 + 5, Power::Charging) }
    } else {
        ((level * 10 + 5).min(100), Power::Battery)
    };
    PS_BATTERY.store(percent | (power as u32) << 8, Ordering::Relaxed);
}

/// The pad and its battery, as last looked at (every few seconds).
pub fn info() -> Info {
    super::lock(&INFO).clone().unwrap_or_default()
}

/// Looks at the pad every five seconds from the first poll on, for the menu and the F3 panel.
fn start_battery_watch() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("gameinput: battery".to_owned()).spawn(|| {
        loop {
            let now = look();
            larp_gpu::overlay::perf::set_pad(hud_value(&now));
            *super::lock(&INFO) = Some(now);
            std::thread::sleep(Duration::from_secs(5));
        }
    });
    if let Err(e) = spawned {
        tracing::warn!("pad battery: no thread ({e})");
    }
}

fn power_from(raw: u32) -> Power {
    match raw {
        1 => Power::Battery,
        2 => Power::Charging,
        3 => Power::Full,
        4 => Power::Wired,
        _ => Power::Unknown,
    }
}

fn look() -> Info {
    // A PlayStation pad jaxe reads itself (its HID reports) comes first.
    if super::playstation::present() {
        let raw = PS_BATTERY.load(Ordering::Relaxed);
        let (percent, power) = if raw == u32::MAX { (None, Power::Unknown) } else { (Some((raw & 0xFF) as u8), power_from(raw >> 8)) };
        return Info { kind: Kind::PlayStation, name: "PlayStation".to_owned(), percent, power, approx: false };
    }
    PS_BATTERY.store(u32::MAX, Ordering::Relaxed);
    let sdl = super::lock(&SDL_PADS).iter().flatten().next().cloned();
    if let Some((name, kind, state, percent)) = sdl {
        let kind = match kind {
            2 | 3 => Kind::Xbox,
            4..=6 => Kind::PlayStation,
            _ => Kind::Other,
        };
        // SDL_PowerState: 1 on battery, 2 no battery (wired), 3 charging, 4 charged.
        let power = match state {
            1 => Power::Battery,
            2 => Power::Wired,
            3 => Power::Charging,
            4 => Power::Full,
            _ => Power::Unknown,
        };
        let percent = u8::try_from(percent).ok().filter(|p| *p <= 100);
        if percent.is_some() || power != Power::Unknown || kind != Kind::Xbox {
            return Info { kind, name, percent, power, approx: false };
        }
        // An Xbox pad SDL has no figure for: XInput's level below.
        return match xinput() {
            Some(i) => Info { name, ..i },
            None => Info { kind, name, percent, power, approx: false },
        };
    }
    xinput().unwrap_or_default()
}

/// The first XInput pad's battery level.
fn xinput() -> Option<Info> {
    use windows_sys::Win32::UI::Input::XboxController::{
        BATTERY_DEVTYPE_GAMEPAD, BATTERY_TYPE_DISCONNECTED, BATTERY_TYPE_WIRED, XINPUT_BATTERY_INFORMATION,
        XINPUT_STATE, XInputGetBatteryInformation, XInputGetState,
    };
    for slot in 0..4u32 {
        let mut state = XINPUT_STATE::default();
        // SAFETY: room for the state.
        if unsafe { XInputGetState(slot, &mut state) } != 0 {
            continue;
        }
        let mut b = XINPUT_BATTERY_INFORMATION::default();
        // SAFETY: room for the answer.
        let asked = unsafe { XInputGetBatteryInformation(slot, BATTERY_DEVTYPE_GAMEPAD, &mut b) } == 0;
        let (percent, power) = match (asked, b.BatteryType) {
            (false, _) | (_, BATTERY_TYPE_DISCONNECTED) | (_, 0xFF) => (None, Power::Unknown),
            (_, BATTERY_TYPE_WIRED) => (None, Power::Wired),
            (_, _) => (Some([5u8, 30, 65, 100][usize::from(b.BatteryLevel.min(3))]), Power::Battery),
        };
        return Some(Info { kind: Kind::Xbox, name: "Xbox".to_owned(), percent, power, approx: true });
    }
    None
}

/// The F3 panel's PAD line, as `perf::set_pad` takes it: `MAX` for no pad; else the percent (255 none), the power
/// above it, the kind above that and 1 << 16 for an approximate level.
fn hud_value(i: &Info) -> u32 {
    if i.kind == Kind::None {
        return u32::MAX;
    }
    let power = match i.power {
        Power::Unknown => 0,
        Power::Battery => 1,
        Power::Charging => 2,
        Power::Full => 3,
        Power::Wired => 4,
    };
    let kind = match i.kind {
        Kind::Xbox => 1,
        Kind::PlayStation => 2,
        _ => 3,
    };
    u32::from(i.percent.unwrap_or(255)) | power << 8 | kind << 12 | u32::from(i.approx) << 16
}

/// The pad as one line for the menu: `Xbox  85%  charging`.
pub fn describe(i: &Info) -> String {
    let t = larp_core::i18n::text;
    if i.kind == Kind::None {
        return t("menu.pad.none").to_owned();
    }
    let mut out = match i.kind {
        Kind::Xbox => "Xbox".to_owned(),
        Kind::PlayStation => "PlayStation".to_owned(),
        _ => i.name.clone(),
    };
    if let Some(p) = i.percent {
        out.push_str(&format!("  {}{p}%", if i.approx { "~" } else { "" }));
    }
    let power = match i.power {
        Power::Charging => Some("menu.pad.charging"),
        Power::Full => Some("menu.pad.full"),
        Power::Wired => Some("menu.pad.wired"),
        _ => None,
    };
    if let Some(key) = power {
        out.push_str("  ");
        out.push_str(t(key));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bind_swaps_so_every_button_stays() {
        let map = IDENTITY;
        assert_eq!(remap(map, A | UP), A | UP);
        MAP.store(IDENTITY, Ordering::Relaxed);
        // The game's A from the pad's B: the game's B from the pad's A.
        bind(0, 1);
        let map = MAP.load(Ordering::Relaxed);
        assert_eq!(remap(map, B), A);
        assert_eq!(remap(map, A), B);
        assert_eq!(remap(map, X | 0x10_0000), X | 0x10_0000);
        MAP.store(IDENTITY, Ordering::Relaxed);
    }

    #[test]
    fn dead_zone_keeps_the_rim() {
        assert_eq!(past_dead_zone(0.05, 0.0, 0.1), (0.0, 0.0));
        let (x, _) = past_dead_zone(1.0, 0.0, 0.1);
        assert!((x - 1.0).abs() < 1e-6);
        let (x, _) = past_dead_zone(0.55, 0.0, 0.1);
        assert!((x - 0.5).abs() < 1e-6);
    }

    #[test]
    fn sony_battery() {
        let mut r = vec![0u8; 64];
        r[0] = 0x01;
        r[53] = 0x15; // charging, level 5
        ps_report(true, &r, false);
        let raw = PS_BATTERY.load(Ordering::Relaxed);
        assert_eq!((raw & 0xFF, raw >> 8), (55, Power::Charging as u32));
    }
}
