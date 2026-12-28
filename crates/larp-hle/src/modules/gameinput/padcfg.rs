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
    A, B, DOWN, EDGE_FN_L, EDGE_FN_R, EDGE_LEFT_PADDLE, EDGE_RIGHT_PADDLE, LEFT, LEFT_SHOULDER,
    LEFT_STICK, MENU, PADS, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP, VIEW, X, Y,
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

/// DualSense Edge (`PID 0x0DF2`) extended buttons configurable to any title button.
pub const EDGE_BINDINGS: [(u32, &str, &str); 4] = [
    (EDGE_LEFT_PADDLE, "edge_lpaddle", "Left Paddle (L4)"),
    (EDGE_RIGHT_PADDLE, "edge_rpaddle", "Right Paddle (R4)"),
    (EDGE_FN_L, "edge_fnl", "Fn Left"),
    (EDGE_FN_R, "edge_fnr", "Fn Right"),
];
const EDGE_UNBOUND: u32 = 0xFFFF_FFFF;

/// Controller remap profile mode (`FN2-INP.1`).
/// `Global` maps to top-level `pad.ini` keys (100% backward-compatible with legacy
/// single-map files). `[on_foot]`, `[vehicle]`, and `[aiming]` sections override
/// specific button or DualSense Edge paddle bindings for that context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ControlMode {
    #[default]
    Global = 0,
    OnFoot = 1,
    Vehicle = 2,
    Aiming = 3,
}

impl ControlMode {
    const ALL: [Self; 4] = [Self::Global, Self::OnFoot, Self::Vehicle, Self::Aiming];

    fn section(self) -> Option<&'static str> {
        match self {
            Self::Global => None,
            Self::OnFoot => Some("on_foot"),
            Self::Vehicle => Some("vehicle"),
            Self::Aiming => Some("aiming"),
        }
    }

    fn from_section(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "global" | "default" => Some(Self::Global),
            "on_foot" | "onfoot" | "foot" => Some(Self::OnFoot),
            "vehicle" | "driving" | "car" => Some(Self::Vehicle),
            "aiming" | "aim" | "ads" => Some(Self::Aiming),
            _ => None,
        }
    }
}

/// For each mode and button (by [`BUTTONS`] index, the button the title gets), the index of the
/// pad's button that presses it, four bits each. The identity at the start.
static MODE_MAPS: [AtomicU64; 4] = [
    AtomicU64::new(IDENTITY),
    AtomicU64::new(IDENTITY),
    AtomicU64::new(IDENTITY),
    AtomicU64::new(IDENTITY),
];
/// Whether `[on_foot]` / `[vehicle]` / `[aiming]` overrides `Global`.
static MODE_ACTIVE: [AtomicBool; 4] = [
    AtomicBool::new(true),
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
];
/// Per-mode DualSense Edge bindings (4 bytes: `BUTTONS` index `0..14`, or `0xFF` = unbound).
static EDGE_MAPS: [AtomicU32; 4] = [
    AtomicU32::new(EDGE_UNBOUND),
    AtomicU32::new(EDGE_UNBOUND),
    AtomicU32::new(EDGE_UNBOUND),
    AtomicU32::new(EDGE_UNBOUND),
];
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
/// Per-stick dead zones (percent, 0..=30; `u32::MAX` falls back to legacy `DEAD_ZONE`; `Q-1.2`).
static LEFT_DEAD_ZONE: AtomicU32 = AtomicU32::new(u32::MAX);
static RIGHT_DEAD_ZONE: AtomicU32 = AtomicU32::new(u32::MAX);
/// Per-stick sensitivity (percent, 50..=200; default 100%).
static LEFT_SENS: AtomicU32 = AtomicU32::new(100);
static RIGHT_SENS: AtomicU32 = AtomicU32::new(100);
/// Stick response curve (`0` = linear, `1` = soft 1.5x, `2` = aggressive 2.0x).
static STICK_CURVE: AtomicU32 = AtomicU32::new(0);
/// Optional auto-sprint (`LARP_AUTO_SPRINT=1`, default OFF; `Q-1.2`).
static AUTO_SPRINT: AtomicBool = AtomicBool::new(false);
/// Last 1 Hz `controls.ini` hot-reload poll timestamp (millis).
static CONTROLS_RELOAD_MS: AtomicU64 = AtomicU64::new(0);
/// Last observed `controls.ini` modification time for zero-I/O 1 Hz hot-reload skips (`Q-1.2`).
static CONTROLS_INI_MTIME: Mutex<Option<std::time::SystemTime>> = Mutex::new(None);
/// pad.ini, beside the settings file ([`load`]).
static FILE: OnceLock<PathBuf> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum StickCurve {
    Linear = 0,
    Soft = 1,
    Aggressive = 2,
}

impl StickCurve {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Soft,
            2 => Self::Aggressive,
            _ => Self::Linear,
        }
    }

    pub const fn exponent(self) -> f32 {
        match self {
            Self::Linear => 1.0,
            Self::Soft => 1.5,
            Self::Aggressive => 2.0,
        }
    }
}

pub fn set_left_dead_zone(percent: u32) {
    LEFT_DEAD_ZONE.store(percent.min(30), Ordering::Relaxed);
}

pub fn set_right_dead_zone(percent: u32) {
    RIGHT_DEAD_ZONE.store(percent.min(30), Ordering::Relaxed);
}

pub fn set_left_sensitivity(percent: u32) {
    LEFT_SENS.store(percent.clamp(50, 200), Ordering::Relaxed);
}

pub fn set_right_sensitivity(percent: u32) {
    RIGHT_SENS.store(percent.clamp(50, 200), Ordering::Relaxed);
}

pub fn set_stick_curve(curve: StickCurve) {
    STICK_CURVE.store(curve as u32, Ordering::Relaxed);
}

pub fn set_auto_sprint(on: bool) {
    AUTO_SPRINT.store(on, Ordering::Relaxed);
}

pub fn auto_sprint() -> bool {
    AUTO_SPRINT.load(Ordering::Relaxed)
}

/// Applies the aircraft bumper-yaw / TKL flight preset inside `[vehicle]` (`Q-1.1`):
/// swaps LB/RB with D-pad left/right without mutating `[on_foot]`.
pub fn apply_flight_bumper_yaw_preset() {
    let idx = ControlMode::Vehicle as usize;
    let mut map = MODE_MAPS[idx].load(Ordering::Relaxed);
    let swap = |m: u64, t: usize, s: usize| -> u64 {
        let mut out = m;
        let old_src_t = source_of(m, t);
        let pos_s = (0..BUTTONS.len()).find(|&k| source_of(m, k) == s).unwrap_or(s);
        out = (out & !(0xF << (t * 4))) | ((s as u64) << (t * 4));
        out = (out & !(0xF << (pos_s * 4))) | ((old_src_t as u64) << (pos_s * 4));
        out
    };
    if let (Some(lb), Some(rb), Some(dl), Some(dr)) = (
        BUTTONS.iter().position(|b| b.1 == "lb"),
        BUTTONS.iter().position(|b| b.1 == "rb"),
        BUTTONS.iter().position(|b| b.1 == "left"),
        BUTTONS.iter().position(|b| b.1 == "right"),
    ) {
        map = swap(map, dl, lb);
        map = swap(map, dr, rb);
        MODE_MAPS[idx].store(map, Ordering::Relaxed);
        MODE_ACTIVE[idx].store(true, Ordering::Relaxed);
    }
}

/// Throttled 1 Hz `controls.ini` hot-reload gate (`Q-1.2`): returns `true` at most once per 1000 ms.
pub fn should_poll_controls_ini_1hz(now_ms: u64) -> bool {
    let last = CONTROLS_RELOAD_MS.load(Ordering::Relaxed);
    if last != 0 && now_ms.saturating_sub(last) < 1000 {
        return false;
    }
    CONTROLS_RELOAD_MS
        .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
}

/// Applies per-stick deadzone, response curve, and sensitivity while keeping the rim clamped to `1.0`.
fn shape_stick(x: f32, y: f32, dead: f32, sens: f32, curve: StickCurve) -> (f32, f32) {
    let (dx, dy) = if dead > 0.0 { past_dead_zone(x, y, dead) } else { (x, y) };
    let mag = dx.hypot(dy);
    if mag <= 0.0 {
        return (0.0, 0.0);
    }
    let exp = curve.exponent();
    let curved = if (exp - 1.0).abs() > 1e-4 { mag.min(1.0).powf(exp) } else { mag };
    let scaled = (curved * sens).min(1.0);
    let k = scaled / mag;
    (dx * k, dy * k)
}

fn source_of(map: u64, target: usize) -> usize {
    ((map >> (target * 4)) & 0xF) as usize
}

fn edge_target_of(packed: u32, paddle: usize) -> Option<usize> {
    let b = ((packed >> (paddle * 8)) & 0xFF) as usize;
    (b < BUTTONS.len()).then_some(b)
}

fn set_edge_target(packed: u32, paddle: usize, target: Option<usize>) -> u32 {
    let shift = paddle * 8;
    let byte = target.filter(|&t| t < BUTTONS.len()).map_or(0xFFu32, |t| t as u32);
    (packed & !(0xFF << shift)) | (byte << shift)
}

fn edge_index_for_key(key: &str) -> Option<usize> {
    match key {
        "edge_lpaddle" | "left_paddle" | "edge_lb" | "l4" => Some(0),
        "edge_rpaddle" | "right_paddle" | "edge_rb" | "r4" => Some(1),
        "edge_fnl" | "fn_left" | "fnl" => Some(2),
        "edge_fnr" | "fn_right" | "fnr" => Some(3),
        _ => None,
    }
}

fn is_permutation(map: u64) -> bool {
    let mut seen = 0u32;
    for t in 0..BUTTONS.len() {
        let s = source_of(map, t);
        if s >= BUTTONS.len() {
            return false;
        }
        seen |= 1 << s;
    }
    seen == (1 << BUTTONS.len()) - 1
}

fn effective_map(mode: ControlMode) -> u64 {
    let idx = mode as usize;
    if idx != 0 && MODE_ACTIVE[idx].load(Ordering::Relaxed) {
        MODE_MAPS[idx].load(Ordering::Relaxed)
    } else {
        MODE_MAPS[0].load(Ordering::Relaxed)
    }
}

fn effective_edge_map(mode: ControlMode) -> u32 {
    let global = EDGE_MAPS[0].load(Ordering::Relaxed);
    if mode == ControlMode::Global {
        return global;
    }
    let local = EDGE_MAPS[mode as usize].load(Ordering::Relaxed);
    let mut out = local;
    for i in 0..EDGE_BINDINGS.len() {
        if edge_target_of(local, i).is_none() {
            out = set_edge_target(out, i, edge_target_of(global, i));
        }
    }
    out
}

/// Active gameplay mode for per-mode controller remaps.
pub fn active_mode(pad_left_trigger: f32) -> ControlMode {
    if crate::vehicle::seat() != crate::vehicle::Seat::None {
        ControlMode::Vehicle
    } else if super::mouse::right_mouse_held() || pad_left_trigger > 0.5 {
        ControlMode::Aiming
    } else {
        ControlMode::OnFoot
    }
}

/// The pad's button that presses button `target` for the title in `mode`.
pub fn bound_in(mode: ControlMode, target: usize) -> usize {
    source_of(effective_map(mode), target)
}

/// The pad's button that presses button `target` for the title (both [`BUTTONS`] indices).
pub fn bound(target: usize) -> usize {
    bound_in(ControlMode::Global, target)
}

/// Button `target` pressed by the pad's button `source` in `mode` (a swap so every button
/// stays reachable). Editing a non-global mode copies `Global` first if not active yet.
pub fn bind_in(mode: ControlMode, target: usize, source: usize) {
    let idx = mode as usize;
    let mut map = if idx != 0 && !MODE_ACTIVE[idx].load(Ordering::Relaxed) {
        MODE_MAPS[0].load(Ordering::Relaxed)
    } else {
        MODE_MAPS[idx].load(Ordering::Relaxed)
    };
    let old = source_of(map, target);
    if let Some(other) = (0..BUTTONS.len()).find(|&t| t != target && source_of(map, t) == source) {
        map = (map & !(0xF << (other * 4))) | ((old as u64) << (other * 4));
    }
    map = (map & !(0xF << (target * 4))) | ((source as u64) << (target * 4));
    MODE_MAPS[idx].store(map, Ordering::Relaxed);
    if idx != 0 {
        MODE_ACTIVE[idx].store(true, Ordering::Relaxed);
    }
}

/// Button `target` pressed by the pad's button `source` from now on; the button that `source` pressed before gets
/// `target`'s old one (a swap, so every button stays reachable).
pub fn bind(target: usize, source: usize) {
    bind_in(ControlMode::Global, target, source);
}

/// Returns the title button bound to DualSense Edge button `paddle` (`0..4`) in `mode`.
pub fn edge_bound_in(mode: ControlMode, paddle: usize) -> Option<usize> {
    if paddle >= EDGE_BINDINGS.len() {
        return None;
    }
    edge_target_of(effective_edge_map(mode), paddle)
}

/// Parses a DualSense Edge button target name (`"none"` / `"unbound"` / `"off"` or any [`BUTTONS`] key).
pub fn parse_edge_target(value: &str) -> Option<Option<usize>> {
    let v = value.trim().to_ascii_lowercase();
    if matches!(v.as_str(), "" | "none" | "unbound" | "off") {
        Some(None)
    } else {
        BUTTONS.iter().position(|b| b.1 == v).map(Some)
    }
}

/// Sets a DualSense Edge global binding (`paddle`: `0` = L4, `1` = R4, `2` = FnL, `3` = FnR) by name.
/// Unknown names leave the current binding unchanged and return `false`.
pub fn set_edge_binding_name(paddle: usize, value: &str) -> bool {
    if paddle >= EDGE_BINDINGS.len() {
        return false;
    }
    let Some(target) = parse_edge_target(value) else {
        return false;
    };
    bind_edge_in(ControlMode::Global, paddle, target);
    true
}

/// Sets DualSense Edge Fn Left (`LARP_EDGE_FNL`) globally from a button name (`"none"` or [`BUTTONS`] key).
pub fn set_edge_fnl(value: &str) -> bool {
    set_edge_binding_name(2, value)
}

/// Sets DualSense Edge Fn Right (`LARP_EDGE_FNR`) globally from a button name (`"none"` or [`BUTTONS`] key).
pub fn set_edge_fnr(value: &str) -> bool {
    set_edge_binding_name(3, value)
}

/// Binds DualSense Edge button `paddle` (`0..4`: L4, R4, FnL, FnR) to `target_button` in `mode`.
pub fn bind_edge_in(mode: ControlMode, paddle: usize, target_button: Option<usize>) {
    if paddle >= EDGE_BINDINGS.len() {
        return;
    }
    let idx = mode as usize;
    let updated = set_edge_target(EDGE_MAPS[idx].load(Ordering::Relaxed), paddle, target_button);
    EDGE_MAPS[idx].store(updated, Ordering::Relaxed);
}

/// Clears a mode-specific override so it inherits `Global` again.
pub fn reset_mode(mode: ControlMode) {
    let idx = mode as usize;
    MODE_MAPS[idx].store(IDENTITY, Ordering::Relaxed);
    EDGE_MAPS[idx].store(EDGE_UNBOUND, Ordering::Relaxed);
    if idx != 0 {
        MODE_ACTIVE[idx].store(false, Ordering::Relaxed);
    }
}

pub fn reset() {
    for mode in ControlMode::ALL {
        reset_mode(mode);
    }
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

/// Applies stick tuning & flight-preset overrides from a `controls.ini` / `pad.ini` key-value pair.
fn apply_tuning_kv(key: &str, value: &str) -> bool {
    let on = matches!(value, "1" | "on" | "true" | "yes");
    match key {
        "left_dead_zone" => {
            if let Ok(v) = value.trim_end_matches('%').parse::<u32>() {
                set_left_dead_zone(v);
                return true;
            }
        }
        "right_dead_zone" => {
            if let Ok(v) = value.trim_end_matches('%').parse::<u32>() {
                set_right_dead_zone(v);
                return true;
            }
        }
        "left_sensitivity" => {
            if let Ok(v) = value.trim_end_matches('%').parse::<u32>() {
                set_left_sensitivity(v);
                return true;
            }
        }
        "right_sensitivity" => {
            if let Ok(v) = value.trim_end_matches('%').parse::<u32>() {
                set_right_sensitivity(v);
                return true;
            }
        }
        "stick_curve" => {
            let curve = match value {
                "soft" | "1" => StickCurve::Soft,
                "aggressive" | "fast" | "2" => StickCurve::Aggressive,
                _ => StickCurve::Linear,
            };
            set_stick_curve(curve);
            return true;
        }
        "auto_sprint" => {
            set_auto_sprint(on);
            return true;
        }
        "flight_bumper_yaw" => {
            if on {
                apply_flight_bumper_yaw_preset();
            }
            return true;
        }
        _ => {}
    }
    false
}

/// Polls `controls.ini` at most once per second and applies any live stick-tuning or
/// `flight_bumper_yaw` changes when its mtime changes (`Q-1.2` / `Q-1.1`).
fn maybe_hot_reload_controls_ini(now_ms: u64) {
    if !should_poll_controls_ini_1hz(now_ms) {
        return;
    }
    let path = super::mouse::default_controls_save_path();
    let Ok(meta) = std::fs::metadata(&path) else {
        return;
    };
    let mtime = meta.modified().ok();
    let mut prev = super::lock(&CONTROLS_INI_MTIME);
    if *prev == mtime {
        return;
    }
    *prev = mtime;
    drop(prev);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') || line.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let _ = apply_tuning_kv(&k.trim().to_ascii_lowercase(), &v.trim().to_ascii_lowercase());
        }
    }
}

/// The buttons as the title is to get them, DualSense Edge paddle bindings,
/// and the sticks past the dead zone.
pub(super) fn apply(mut pads: [Option<PadState>; PADS]) -> [Option<PadState>; PADS] {
    start_battery_watch();
    maybe_hot_reload_controls_ini(super::now() / 1000);
    let max_lt = pads
        .iter()
        .flatten()
        .map(|p| p.left_trigger)
        .fold(0.0f32, f32::max);
    let mode = active_mode(max_lt);
    let map = effective_map(mode);
    let edge = effective_edge_map(mode);
    let base_dead = dead_zone();
    let l_dead = {
        let v = LEFT_DEAD_ZONE.load(Ordering::Relaxed);
        (if v == u32::MAX { base_dead } else { v }) as f32 / 100.0
    };
    let r_dead = {
        let v = RIGHT_DEAD_ZONE.load(Ordering::Relaxed);
        (if v == u32::MAX { base_dead } else { v }) as f32 / 100.0
    };
    let l_sens = LEFT_SENS.load(Ordering::Relaxed) as f32 / 100.0;
    let r_sens = RIGHT_SENS.load(Ordering::Relaxed) as f32 / 100.0;
    let curve = StickCurve::from_u32(STICK_CURVE.load(Ordering::Relaxed));
    let auto_sp = AUTO_SPRINT.load(Ordering::Relaxed);
    if map == IDENTITY
        && edge == EDGE_UNBOUND
        && l_dead == 0.0
        && r_dead == 0.0
        && (l_sens - 1.0).abs() < 1e-4
        && (r_sens - 1.0).abs() < 1e-4
        && curve == StickCurve::Linear
        && !auto_sp
    {
        return pads;
    }
    for pad in pads.iter_mut().flatten() {
        pad.buttons = apply_buttons(map, edge, pad.buttons);
        if l_dead > 0.0 || (l_sens - 1.0).abs() >= 1e-4 || curve != StickCurve::Linear {
            (pad.left_x, pad.left_y) = shape_stick(pad.left_x, pad.left_y, l_dead, l_sens, curve);
        }
        if r_dead > 0.0 || (r_sens - 1.0).abs() >= 1e-4 || curve != StickCurve::Linear {
            (pad.right_x, pad.right_y) = shape_stick(pad.right_x, pad.right_y, r_dead, r_sens, curve);
        }
        if auto_sp && mode == ControlMode::OnFoot && pad.left_x.hypot(pad.left_y) > 0.90 {
            pad.buttons |= LEFT_STICK;
        }
    }
    pads
}

fn apply_buttons(map: u64, edge: u32, buttons: u32) -> u32 {
    let mut out = if map != IDENTITY { remap(map, buttons) } else { buttons };
    if edge != EDGE_UNBOUND {
        for (idx, &(raw_bit, ..)) in EDGE_BINDINGS.iter().enumerate() {
            if buttons & raw_bit != 0
                && let Some(target) = edge_target_of(edge, idx)
            {
                out |= BUTTONS[target].0;
            }
        }
    }
    out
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedPadCfg {
    layout: Option<usize>,
    vibration: Option<u32>,
    dead_zone: Option<u32>,
    maps: [u64; 4],
    mode_has_binds: [bool; 4],
    edge_maps: [u32; 4],
    bad_modes: Vec<ControlMode>,
}

fn parse_pad_ini(text: &str) -> ParsedPadCfg {
    let mut cfg = ParsedPadCfg {
        layout: None,
        vibration: None,
        dead_zone: None,
        maps: [IDENTITY; 4],
        mode_has_binds: [false; 4],
        edge_maps: [EDGE_UNBOUND; 4],
        bad_modes: Vec::new(),
    };
    let mut section = ControlMode::Global;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            if let Some(mode) = ControlMode::from_section(rest) {
                section = mode;
            }
            continue;
        }
        let Some((key, value)) = line.split_once('=') else { continue };
        let (key, value) = (key.trim().to_ascii_lowercase(), value.trim().to_ascii_lowercase());
        if section == ControlMode::Global {
            match key.as_str() {
                "layout" => {
                    if let Some(i) = LAYOUTS.iter().position(|&l| l == value) {
                        cfg.layout = Some(i);
                    }
                    continue;
                }
                "vibration" => {
                    if let Ok(v) = value.trim_end_matches('%').parse::<u32>() {
                        cfg.vibration = Some(v.min(200));
                    }
                    continue;
                }
                "dead_zone" => {
                    if let Ok(v) = value.trim_end_matches('%').parse::<u32>() {
                        cfg.dead_zone = Some(v.min(30));
                    }
                    continue;
                }
                _ => {
                    if apply_tuning_kv(&key, &value) {
                        continue;
                    }
                }
            }
        }
        let idx = section as usize;
        if let Some(edge_idx) = edge_index_for_key(&key) {
            let target = parse_edge_target(&value).flatten();
            cfg.edge_maps[idx] = set_edge_target(cfg.edge_maps[idx], edge_idx, target);
            continue;
        }
        let target = BUTTONS.iter().position(|b| b.1 == key);
        let source = BUTTONS.iter().position(|b| b.1 == value);
        if let (Some(t), Some(s)) = (target, source) {
            cfg.maps[idx] = (cfg.maps[idx] & !(0xF << (t * 4))) | ((s as u64) << (t * 4));
            cfg.mode_has_binds[idx] = true;
        }
    }
    for mode in ControlMode::ALL {
        let idx = mode as usize;
        if cfg.mode_has_binds[idx] && !is_permutation(cfg.maps[idx]) {
            cfg.bad_modes.push(mode);
            cfg.maps[idx] = IDENTITY;
            cfg.mode_has_binds[idx] = false;
        }
    }
    cfg
}

/// Reads pad.ini beside the settings file at `settings`; no file, the defaults.
pub fn load(settings: &Path) {
    let path = settings.with_file_name("pad.ini");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let parsed = parse_pad_ini(&text);
        if let Some(i) = parsed.layout {
            set_layout(i);
        }
        if let Some(v) = parsed.vibration {
            set_vibration(v);
        }
        if let Some(d) = parsed.dead_zone {
            set_dead_zone(d);
        }
        for mode in &parsed.bad_modes {
            tracing::warn!(
                path = %path.display(),
                ?mode,
                "pad.ini: two buttons bound to one; binds left as on the pad"
            );
        }
        MODE_MAPS[0].store(parsed.maps[0], Ordering::Relaxed);
        EDGE_MAPS[0].store(parsed.edge_maps[0], Ordering::Relaxed);
        for mode in [ControlMode::OnFoot, ControlMode::Vehicle, ControlMode::Aiming] {
            let idx = mode as usize;
            MODE_MAPS[idx].store(parsed.maps[idx], Ordering::Relaxed);
            MODE_ACTIVE[idx].store(parsed.mode_has_binds[idx], Ordering::Relaxed);
            EDGE_MAPS[idx].store(parsed.edge_maps[idx], Ordering::Relaxed);
        }
        println!("settings       pad binds, vibration and dead zone from {}", path.display());
    }
    if let Ok(v) = std::env::var("LARP_EDGE_FNL")
        && !v.trim().is_empty()
    {
        set_edge_fnl(&v);
    }
    if let Ok(v) = std::env::var("LARP_EDGE_FNR")
        && !v.trim().is_empty()
    {
        set_edge_fnr(&v);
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
    let global_edge = EDGE_MAPS[0].load(Ordering::Relaxed);
    for (i, &(_, key, _)) in EDGE_BINDINGS.iter().enumerate() {
        if let Some(target) = edge_target_of(global_edge, i) {
            text.push_str(&format!("{key} = {}\n", BUTTONS[target].1));
        }
    }
    for mode in [ControlMode::OnFoot, ControlMode::Vehicle, ControlMode::Aiming] {
        let idx = mode as usize;
        let has_map = MODE_ACTIVE[idx].load(Ordering::Relaxed);
        let edge = EDGE_MAPS[idx].load(Ordering::Relaxed);
        if !has_map && edge == EDGE_UNBOUND {
            continue;
        }
        if let Some(sec) = mode.section() {
            text.push_str(&format!("\n[{sec}]\n"));
            if has_map {
                let map = MODE_MAPS[idx].load(Ordering::Relaxed);
                for (t, b) in BUTTONS.iter().enumerate() {
                    text.push_str(&format!("{} = {}\n", b.1, BUTTONS[source_of(map, t)].1));
                }
            }
            for (i, &(_, key, _)) in EDGE_BINDINGS.iter().enumerate() {
                if let Some(target) = edge_target_of(edge, i) {
                    text.push_str(&format!("{key} = {}\n", BUTTONS[target].1));
                }
            }
        }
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
        MODE_MAPS[0].store(IDENTITY, Ordering::Relaxed);
        // The game's A from the pad's B: the game's B from the pad's A.
        bind(0, 1);
        let map = MODE_MAPS[0].load(Ordering::Relaxed);
        assert_eq!(remap(map, B), A);
        assert_eq!(remap(map, A), B);
        assert_eq!(remap(map, X | 0x10_0000), X | 0x10_0000);
        MODE_MAPS[0].store(IDENTITY, Ordering::Relaxed);
    }

    #[test]
    fn legacy_single_map_and_per_mode_edge_bindings_are_backward_compatible() {
        // Legacy flat pad.ini (no section headers) parses cleanly into Global only.
        let legacy = "layout = playstation\nvibration = 75%\ndead_zone = 10\na = b\nb = a\n";
        let parsed = parse_pad_ini(legacy);
        assert_eq!(parsed.layout, Some(2));
        assert_eq!(parsed.vibration, Some(75));
        assert_eq!(parsed.dead_zone, Some(10));
        assert!(parsed.bad_modes.is_empty());
        assert!(parsed.mode_has_binds[ControlMode::Global as usize]);
        assert!(!parsed.mode_has_binds[ControlMode::Vehicle as usize]);
        assert_eq!(remap(parsed.maps[0], B), A);
        assert_eq!(remap(parsed.maps[0], A), B);

        // Multi-section pad.ini with per-mode overrides and DualSense Edge paddles.
        let multi = "\
edge_lpaddle = a
edge_rpaddle = b
[vehicle]
a = rb
rb = a
edge_lpaddle = x
[aiming]
edge_fnl = ls
edge_fnr = rs
";
        let p = parse_pad_ini(multi);
        assert!(p.bad_modes.is_empty());
        assert!(!p.mode_has_binds[ControlMode::Global as usize]);
        assert!(p.mode_has_binds[ControlMode::Vehicle as usize]);
        assert_eq!(edge_target_of(p.edge_maps[0], 0), Some(0)); // A
        assert_eq!(edge_target_of(p.edge_maps[0], 1), Some(1)); // B
        assert_eq!(edge_target_of(p.edge_maps[ControlMode::Vehicle as usize], 0), Some(2)); // X
        assert_eq!(edge_target_of(p.edge_maps[ControlMode::Aiming as usize], 2), Some(6)); // LS
        assert_eq!(edge_target_of(p.edge_maps[ControlMode::Aiming as usize], 3), Some(7)); // RS
        // Pressing Left Paddle emits bound target button cleanly without dropping swapped buttons.
        assert_eq!(
            apply_buttons(p.maps[ControlMode::Vehicle as usize], p.edge_maps[ControlMode::Vehicle as usize], EDGE_LEFT_PADDLE | RIGHT_SHOULDER),
            A | X | EDGE_LEFT_PADDLE
        );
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

    #[test]
    fn per_stick_curve_sensitivity_and_1hz_reload_gate() {
        let (lin_x, _) = shape_stick(0.5, 0.0, 0.0, 1.0, StickCurve::Linear);
        let (soft_x, _) = shape_stick(0.5, 0.0, 0.0, 1.0, StickCurve::Soft);
        let (agg_x, _) = shape_stick(0.5, 0.0, 0.0, 1.0, StickCurve::Aggressive);
        assert!(agg_x < soft_x && soft_x < lin_x);
        let (clamped_x, _) = shape_stick(1.0, 0.0, 0.0, 1.5, StickCurve::Linear);
        assert!((clamped_x - 1.0).abs() < 1e-5);
        CONTROLS_RELOAD_MS.store(0, Ordering::Relaxed);
        assert!(should_poll_controls_ini_1hz(1000));
        assert!(!should_poll_controls_ini_1hz(1500));
        assert!(should_poll_controls_ini_1hz(2000));

        // Verify live tuning KV parser & flight bumper yaw preset (`Q-1.1`, `Q-1.2`).
        assert!(apply_tuning_kv("left_dead_zone", "12"));
        assert!(apply_tuning_kv("right_dead_zone", "8%"));
        assert!(apply_tuning_kv("left_sensitivity", "125"));
        assert!(apply_tuning_kv("right_sensitivity", "90"));
        assert!(apply_tuning_kv("stick_curve", "soft"));
        assert_eq!(LEFT_DEAD_ZONE.load(Ordering::Relaxed), 12);
        assert_eq!(RIGHT_DEAD_ZONE.load(Ordering::Relaxed), 8);
        assert_eq!(LEFT_SENS.load(Ordering::Relaxed), 125);
        assert_eq!(RIGHT_SENS.load(Ordering::Relaxed), 90);
        assert_eq!(STICK_CURVE.load(Ordering::Relaxed), StickCurve::Soft as u32);
        reset_mode(ControlMode::Vehicle);
        assert!(apply_tuning_kv("flight_bumper_yaw", "1"));
        assert!(MODE_ACTIVE[ControlMode::Vehicle as usize].load(Ordering::Relaxed));
        reset_mode(ControlMode::Vehicle);
    }

    #[test]
    fn edge_fnl_fnr_name_setters_bind_clear_and_reject_unknown() {
        let prev = EDGE_MAPS[0].load(Ordering::Relaxed);
        assert!(set_edge_fnl("ls"));
        assert!(set_edge_fnr("rs"));
        assert_eq!(edge_bound_in(ControlMode::Global, 2), Some(6));
        assert_eq!(edge_bound_in(ControlMode::Global, 3), Some(7));
        assert!(!set_edge_fnl("bogus_button"));
        assert_eq!(edge_bound_in(ControlMode::Global, 2), Some(6));
        assert!(set_edge_fnl("none"));
        assert!(set_edge_fnr("off"));
        assert_eq!(edge_bound_in(ControlMode::Global, 2), None);
        assert_eq!(edge_bound_in(ControlMode::Global, 3), None);
        EDGE_MAPS[0].store(prev, Ordering::Relaxed);
    }
}
