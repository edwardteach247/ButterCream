//! Lightweight settings store backing `settings::panel` (`F2` native-controls UI)
//! without mutating ButterCream's existing `modules::gameinput::mouse` INI path.
//!
//! Reads and atomically writes `bindings.ini` inside `crate::native::config_dir()`,
//! and pushes live changes straight into `crate::mouselook`, `crate::mouselook::phone`,
//! `crate::steering`, and `crate::native`.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use windows_sys::Win32::UI::WindowsAndMessaging as wm;

use crate::steering::{self, DEFAULT_SPEED, KINDS, SLOWEST, Settings as SteerSettings};

pub(crate) const DEFAULT_AIM_SENSITIVITY: f32 = 0.0022;
const STEER_LINES: [&str; KINDS.len()] = [
    "MouseCar",
    "MouseBoat",
    "MouseBike",
    "MousePlane",
    "MouseHelicopter",
];

static IO_LOCK: Mutex<()> = Mutex::new(());

fn file_path() -> PathBuf {
    crate::native::config_dir().join("bindings.ini")
}

fn read_text() -> String {
    std::fs::read(file_path())
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default()
}

fn lookup_raw<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|line| {
        let stripped = line.split([';', '#']).next()?.trim();
        let (k, v) = stripped.split_once('=')?;
        k.trim().eq_ignore_ascii_case(key).then(|| v.trim())
    })
}

fn parse_bool(raw: &str, default: bool) -> bool {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => default,
    }
}

fn parse_rgb(text: &str) -> Option<u32> {
    let hex = text.trim().trim_start_matches('#');
    if hex.len() != 6 {
        return None;
    }
    u32::from_str_radix(hex, 16).ok()
}

fn mutate_key(key: &str, aliases: &[&str], value: &str) -> Result<PathBuf, String> {
    let _guard = IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = file_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let before = std::fs::read_to_string(&path).unwrap_or_default();
    let mut found = false;
    let mut lines: Vec<String> = before
        .lines()
        .map(|line| {
            let trimmed = line.split([';', '#']).next().unwrap_or("").trim();
            if let Some((k, _)) = trimmed.split_once('=') {
                let k = k.trim();
                if k.eq_ignore_ascii_case(key)
                    || aliases.iter().any(|a| k.eq_ignore_ascii_case(a))
                {
                    if !found {
                        found = true;
                        return format!("{key} = {value}");
                    }
                    return String::new();
                }
            }
            line.to_owned()
        })
        .filter(|l| !l.is_empty() || before.contains("\n\n"))
        .collect();
    if !found {
        lines.push(format!("{key} = {value}"));
    }
    let after = lines.join("\r\n") + "\r\n";
    write_atomic(&path, &after).map_err(|e| e.to_string())?;
    sync_live_from(&after);
    Ok(path)
}

fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    let tmp = path.with_extension("ini.tmp");
    std::fs::write(&tmp, text.as_bytes())?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

/// Applies all values currently stored in `bindings.ini` to the live atomics.
pub fn reload_live() {
    let text = read_text();
    sync_live_from(&text);
}

fn sync_live_from(text: &str) {
    let scope = lookup_raw(text, "ScopeSensitivity")
        .and_then(|v| (!v.eq_ignore_ascii_case("same")).then(|| v.parse::<f32>().ok()).flatten())
        .filter(|v| v.is_finite());
    let steady = lookup_raw(text, "SteadyAimSensitivity")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(crate::mouselook::DEFAULT_STEADY);
    crate::mouselook::set_scope(scope, steady);

    let step = lookup_raw(text, "PhoneMouseStep")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(crate::mouselook::DEFAULT_PHONE_STEP)
        .clamp(5.0, 120.0);
    crate::mouselook::set_phone_step(step);

    let touch = lookup_raw(text, "PhoneMouseMode")
        .is_none_or(|v| !v.eq_ignore_ascii_case("trackball"));
    crate::mouselook::phone::set_touch(touch);

    let dot = lookup_raw(text, "PhoneDotColor")
        .and_then(parse_rgb)
        .unwrap_or(crate::mouselook::phone::DEFAULT_COLOUR);
    crate::mouselook::phone::set_colour(dot);

    let opacity = lookup_raw(text, "PhoneDotOpacity")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(crate::mouselook::phone::DEFAULT_OPACITY)
        .clamp(0.1, 1.0);
    crate::mouselook::phone::set_opacity(opacity);

    let aim_tog = lookup_raw(text, "AimToggle").is_some_and(|v| parse_bool(v, false));
    crate::native::set_aim_toggle(aim_tog);

    let interact_tog = lookup_raw(text, "InteractToggle").is_some_and(|v| parse_bool(v, false));
    crate::native::set_interact_toggle(interact_tog);

    let analog = lookup_raw(text, "LabAnalog").is_some_and(|v| parse_bool(v, false));
    crate::native::set_lab_analog(analog);

    let mut all = [SteerSettings::default(); KINDS.len()];
    for (n, line) in STEER_LINES.iter().enumerate() {
        let always = lookup_raw(text, line)
            .is_some_and(|v| v.eq_ignore_ascii_case("vehicle") || parse_bool(v, false));
        let speed = lookup_raw(text, &format!("{line}Speed"))
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(DEFAULT_SPEED)
            .clamp(SLOWEST, 1.0);
        let lean = lookup_raw(text, &format!("{line}Lean"))
            .map_or(true, |v| parse_bool(v, true));
        let yaw = lookup_raw(text, &format!("{line}Axes"))
            .is_some_and(|v| v.eq_ignore_ascii_case("yaw"));
        let invert = lookup_raw(text, &format!("{line}Invert"))
            .is_some_and(|v| parse_bool(v, false));
        let returns = lookup_raw(text, &format!("{line}CameraReturns"))
            .map_or(true, |v| parse_bool(v, true));
        all[n] = SteerSettings { always, speed, yaw, invert, lean, returns };
    }
    steering::set(all);
}

pub(crate) fn panel_button(message: u32, wparam: usize, _lparam: isize) -> Option<(u8, bool)> {
    let message = match message {
        wm::WM_LBUTTONDBLCLK => wm::WM_LBUTTONDOWN,
        wm::WM_RBUTTONDBLCLK => wm::WM_RBUTTONDOWN,
        wm::WM_MBUTTONDBLCLK => wm::WM_MBUTTONDOWN,
        wm::WM_XBUTTONDBLCLK => wm::WM_XBUTTONDOWN,
        other => other,
    };
    Some(match message {
        wm::WM_LBUTTONDOWN => (0x01, true),
        wm::WM_LBUTTONUP => (0x01, false),
        wm::WM_RBUTTONDOWN => (0x02, true),
        wm::WM_RBUTTONUP => (0x02, false),
        wm::WM_MBUTTONDOWN => (0x04, true),
        wm::WM_MBUTTONUP => (0x04, false),
        wm::WM_XBUTTONDOWN | wm::WM_XBUTTONUP => {
            let x = ((wparam >> 16) & 0xffff) as u16;
            let vk = if x == 2 { 0x06 } else { 0x05 };
            (vk, message == wm::WM_XBUTTONDOWN)
        }
        _ => return None,
    })
}

pub(crate) fn aim_sensitivity() -> f32 {
    let text = read_text();
    lookup_raw(&text, "AimSensitivity")
        .or_else(|| lookup_raw(&text, "MouseSensitivity"))
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_AIM_SENSITIVITY)
}

pub(crate) fn set_aim_sensitivity(rad: f32) -> Result<PathBuf, String> {
    let clamped = if rad.is_finite() { rad } else { DEFAULT_AIM_SENSITIVITY }.clamp(0.00005, 0.05);
    mutate_key("AimSensitivity", &["MouseSensitivity"], &clamped.to_string())
}

pub(crate) fn scope_sensitivity() -> Option<f32> {
    let text = read_text();
    lookup_raw(&text, "ScopeSensitivity")
        .and_then(|v| (!v.eq_ignore_ascii_case("same")).then(|| v.parse::<f32>().ok()).flatten())
        .filter(|v| v.is_finite())
}

pub(crate) fn set_scope_sensitivity(rad: Option<f32>) -> Result<PathBuf, String> {
    let value = rad
        .filter(|r| r.is_finite())
        .map_or_else(|| "same".to_owned(), |r| r.clamp(0.00005, 0.05).to_string());
    mutate_key("ScopeSensitivity", &[], &value)
}

pub(crate) fn steady_aim() -> f32 {
    let text = read_text();
    lookup_raw(&text, "SteadyAimSensitivity")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(crate::mouselook::DEFAULT_STEADY)
}

pub(crate) fn set_steady_aim(share: f32) -> Result<PathBuf, String> {
    let share = if share.is_finite() { share } else { crate::mouselook::DEFAULT_STEADY }.clamp(0.05, 1.0);
    mutate_key("SteadyAimSensitivity", &[], &format!("{share:.2}"))
}

pub(crate) fn steer() -> [SteerSettings; KINDS.len()] {
    let text = read_text();
    sync_live_from(&text);
    std::array::from_fn(|n| steering::settings(KINDS[n]))
}

pub(crate) fn set_steer_always(n: usize, on: bool) -> Result<PathBuf, String> {
    mutate_key(STEER_LINES[n], &[], if on { "vehicle" } else { "camera" })
}

pub(crate) fn set_steer_speed(n: usize, speed: f32) -> Result<PathBuf, String> {
    let speed = if speed.is_finite() { speed } else { DEFAULT_SPEED }.clamp(SLOWEST, 1.0);
    mutate_key(&format!("{}Speed", STEER_LINES[n]), &[], &format!("{speed:.2}"))
}

pub(crate) fn set_steer_lean(n: usize, lean: bool) -> Result<PathBuf, String> {
    mutate_key(&format!("{}Lean", STEER_LINES[n]), &[], if lean { "1" } else { "0" })
}

pub(crate) fn set_steer_yaw(n: usize, yaw: bool) -> Result<PathBuf, String> {
    mutate_key(&format!("{}Axes", STEER_LINES[n]), &[], if yaw { "yaw" } else { "roll" })
}

pub(crate) fn set_steer_invert(n: usize, invert: bool) -> Result<PathBuf, String> {
    mutate_key(&format!("{}Invert", STEER_LINES[n]), &[], if invert { "1" } else { "0" })
}

pub(crate) fn set_steer_returns(n: usize, returns: bool) -> Result<PathBuf, String> {
    mutate_key(&format!("{}CameraReturns", STEER_LINES[n]), &[], if returns { "1" } else { "0" })
}

pub(crate) fn phone_step() -> f32 {
    let text = read_text();
    lookup_raw(&text, "PhoneMouseStep")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(crate::mouselook::DEFAULT_PHONE_STEP)
}

pub(crate) fn set_phone_step(counts: f32) -> Result<PathBuf, String> {
    let counts = if counts.is_finite() { counts } else { crate::mouselook::DEFAULT_PHONE_STEP }.clamp(5.0, 120.0);
    mutate_key("PhoneMouseStep", &[], &format!("{counts:.0}"))
}

pub(crate) fn phone_touch() -> bool {
    let text = read_text();
    lookup_raw(&text, "PhoneMouseMode").is_none_or(|v| !v.eq_ignore_ascii_case("trackball"))
}

pub(crate) fn set_phone_touch(on: bool) -> Result<PathBuf, String> {
    mutate_key("PhoneMouseMode", &[], if on { "touch" } else { "trackball" })
}

pub(crate) fn phone_dot() -> u32 {
    let text = read_text();
    lookup_raw(&text, "PhoneDotColor")
        .and_then(parse_rgb)
        .unwrap_or(crate::mouselook::phone::DEFAULT_COLOUR)
}

pub(crate) fn set_phone_dot(rgb: u32) -> Result<PathBuf, String> {
    mutate_key("PhoneDotColor", &[], &format!("{:06X}", rgb & 0x00ff_ffff))
}

pub(crate) fn phone_opacity() -> f32 {
    let text = read_text();
    lookup_raw(&text, "PhoneDotOpacity")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(crate::mouselook::phone::DEFAULT_OPACITY)
}

pub(crate) fn set_phone_opacity(share: f32) -> Result<PathBuf, String> {
    let share = if share.is_finite() { share } else { crate::mouselook::phone::DEFAULT_OPACITY }.clamp(0.1, 1.0);
    mutate_key("PhoneDotOpacity", &[], &format!("{share:.2}"))
}

pub(crate) fn invert_y() -> bool {
    let text = read_text();
    lookup_raw(&text, "InvertY").is_some_and(|v| parse_bool(v, false))
}

pub(crate) fn set_invert_y(on: bool) -> Result<PathBuf, String> {
    mutate_key("InvertY", &[], if on { "1" } else { "0" })
}

pub(crate) fn aim_toggle() -> bool {
    let text = read_text();
    lookup_raw(&text, "AimToggle").is_some_and(|v| parse_bool(v, false))
}

pub(crate) fn set_aim_toggle(on: bool) -> Result<PathBuf, String> {
    mutate_key("AimToggle", &[], if on { "1" } else { "0" })
}

pub(crate) fn interact_toggle() -> bool {
    let text = read_text();
    lookup_raw(&text, "InteractToggle").is_some_and(|v| parse_bool(v, false))
}

pub(crate) fn set_interact_toggle(on: bool) -> Result<PathBuf, String> {
    mutate_key("InteractToggle", &[], if on { "1" } else { "0" })
}

pub(crate) fn lab_analog() -> bool {
    let text = read_text();
    lookup_raw(&text, "LabAnalog").is_some_and(|v| parse_bool(v, false))
}

pub(crate) fn set_lab_analog(on: bool) -> Result<PathBuf, String> {
    mutate_key("LabAnalog", &[], if on { "1" } else { "0" })
}
