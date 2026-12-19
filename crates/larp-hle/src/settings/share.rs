//! Shareable INI export and import helper for the F10 settings menu.
//!
//! Adapted from `57-larp-more-better` (`af6892c`). Machine-specific keys
//! (folders, paths, DLLs, device names, memory budgets) and path-like values
//! are excluded on both export and import. Unknown keys are ignored and
//! invalid values are skipped; bulk imports of untested/reset/start-only
//! in-block settings are saved to `settings.ini` and deferred to the next start.
//!
//! Note: the native Windows `IFileOpenDialog` picker and F10 menu UI buttons
//! are intentionally deferred (requires `Win32_UI_Shell` in `Cargo.toml` and
//! `menu.rs`/`look.rs` hooks).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use larp_game::settings::{Page, SETTINGS, When};

use crate::modules::gameinput::mouse::{self, AutoCenterMode, ControlsMode, KeyboardLayout};

use super::extra::{self, STARTS, Store};
use super::{Pick, State, file, menu, ours, parse as parse_choice, save, state};

/// Default export filename written beside `settings.ini`.
pub const FILE_NAME: &str = "larp-settings-export.ini";
const FORMAT: &str = "larp-settings";
const VERSION: u32 = 1;
const MAX_BYTES: u64 = 1 << 20;
const MAX_TOKEN_LEN: usize = 256;

const HEADER: &str = "larp-settings";
const SETTINGS_SECTION: &str = "settings";
const MENU_SECTION: &str = "menu";
const CONTROLS_SECTION: &str = "controls";

/// Machine-specific layer keys and GPU/host memory budgets never shared across PCs.
const EXCLUDED: &[&str] = &[
    "pipeline_cache_dir",
    "keep_graphics_pipelines",
    "stream_budget",
    "card_budget",
];

/// Returns whether `key` is machine-specific and must be excluded from sharing.
pub fn excluded(key: &str) -> bool {
    let k = key.to_ascii_lowercase();
    EXCLUDED.contains(&k.as_str())
        || k.ends_with("_dir")
        || k.ends_with("_id")
        || ["path", "folder", "dll", "device", "guid", "serial"]
            .iter()
            .any(|w| k.contains(w))
}

fn looks_like_path(value: &str) -> bool {
    value.contains(":\\")
        || value.contains(":/")
        || value.starts_with("\\\\")
        || value.starts_with('/')
        || value.contains('\\')
}

fn has_control_chars(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn parse_flag(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// One `key = value` entry of an exported settings document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub section: &'static str,
    pub key: String,
    pub value: String,
}

fn entry(section: &'static str, key: &str, value: impl Into<String>) -> Entry {
    Entry {
        section,
        key: key.to_owned(),
        value: value.into(),
    }
}

fn not_kept(key: &str) -> bool {
    matches!(key, "graphics_preset" | "panel_shown")
}

/// Snapshots the live menu state into shareable entries (excluding machine-specific keys).
pub(super) fn snapshot(s: &State) -> Vec<Entry> {
    let mut out = Vec::new();
    for o in &s.opts {
        let text = o.wanted.map_or("default", |i| o.def.choices[i].text);
        out.push(entry(SETTINGS_SECTION, o.def.key, text));
    }
    // ButterCreme uses only the fullscreen F10 menu; never export Classic F10.
    if menu::value(s, "style").is_some() {
        out.push(entry(MENU_SECTION, "style", "new"));
    }
    out.push(entry(MENU_SECTION, "see", menu::see(s).to_string()));
    if menu::value(s, "console").is_some() {
        out.push(entry(
            MENU_SECTION,
            "console",
            if menu::series_s(s) { "series-s" } else { "series-x" },
        ));
    }
    for (i, start) in STARTS.iter().enumerate() {
        if start.store == Store::Menu && !not_kept(start.key) {
            out.push(entry(MENU_SECTION, start.key, start.values[extra::current(s, i)].0));
        }
    }
    out.push(entry(
        CONTROLS_SECTION,
        "enabled",
        if mouse::live_enabled() { "1" } else { "0" },
    ));
    out.push(entry(
        CONTROLS_SECTION,
        "sensitivity",
        format!("{:.2}", mouse::look_sensitivity()),
    ));
    out.push(entry(
        CONTROLS_SECTION,
        "invert_y",
        if mouse::look_invert_y() { "1" } else { "0" },
    ));
    out.push(entry(
        CONTROLS_SECTION,
        "wheel_invert",
        if mouse::wheel_invert() { "1" } else { "0" },
    ));
    out.push(entry(
        CONTROLS_SECTION,
        "vehicle_auto_center",
        mouse::vehicle_auto_center_mode().ini_value(),
    ));
    out.push(entry(
        CONTROLS_SECTION,
        "keyboard_layout",
        mouse::keyboard_layout().as_str(),
    ));
    out.retain(|e| !excluded(&e.key));
    out
}

/// Renders exported entries into a versioned INI document.
pub fn render(entries: &[Entry]) -> String {
    let mut out = String::from(
        "; ButterCreme settings export (F10 menu).\n\
         ; Never included: folders, paths, DLLs, device names, memory budgets.\n\
         ; Unknown keys are ignored and invalid values are skipped on import.\n\n",
    );
    out.push_str(&format!("[{HEADER}]\nformat = {FORMAT}\nversion = {VERSION}\n"));
    for section in [SETTINGS_SECTION, MENU_SECTION, CONTROLS_SECTION] {
        let mut any = false;
        for e in entries.iter().filter(|e| e.section == section) {
            if !any {
                out.push_str(&format!("\n[{section}]\n"));
                any = true;
            }
            out.push_str(&format!("{} = {}\n", e.key, e.value));
        }
    }
    out
}

/// A parsed line from an exported INI document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    pub number: usize,
    pub section: String,
    pub key: String,
    pub value: String,
}

/// Parses and header-validates an exported settings INI string.
pub fn parse(text: &str) -> Result<Vec<Line>, String> {
    let cleaned = text.replace('\0', "").replace("\r\n", "\n").replace('\r', "\n");
    let text = cleaned.trim_start_matches('\u{feff}');
    let mut section = String::new();
    let mut lines = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let t = raw
            .trim_start_matches('\u{feff}')
            .split([';', '#'])
            .next()
            .unwrap_or("")
            .trim();
        if t.is_empty() {
            continue;
        }
        if let Some(name) = t.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            let sec = name.trim().to_ascii_lowercase();
            if !sec.is_empty() && sec.len() <= MAX_TOKEN_LEN && !has_control_chars(&sec) {
                section = sec;
            }
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let key = k.trim().trim_start_matches('\u{feff}').to_ascii_lowercase();
            let value = v.trim().to_owned();
            if key.is_empty() || key.len() > MAX_TOKEN_LEN || value.len() > MAX_TOKEN_LEN {
                continue;
            }
            if has_control_chars(&key) || has_control_chars(&value) {
                continue;
            }
            lines.push(Line {
                number: i + 1,
                section: section.clone(),
                key,
                value,
            });
        }
    }
    let header = |key: &str| {
        lines
            .iter()
            .rev()
            .find(|l| l.section == HEADER && l.key == key)
            .map(|l| l.value.as_str())
    };
    let version = header("version")
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|_| header("format").is_none_or(|f| f.eq_ignore_ascii_case(FORMAT)))
        .ok_or_else(|| "not a settings export (missing [larp-settings] version)".to_owned())?;
    if version == 0 || version > VERSION {
        return Err(format!(
            "settings export version {version} is not supported (max {VERSION})"
        ));
    }
    Ok(lines)
}

/// A validated `[menu]` update in an import [`Plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MenuSet {
    Style { classic: bool },
    See(u8),
    Console { series_s: bool },
}

/// Validated `[controls]` scalar updates in an import [`Plan`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ControlsSet {
    pub enabled: Option<bool>,
    pub sensitivity: Option<f32>,
    pub invert_y: Option<bool>,
    pub wheel_invert: Option<bool>,
    pub vehicle_auto_center: Option<AutoCenterMode>,
    pub keyboard_layout: Option<KeyboardLayout>,
}

/// Validated import plan; nothing has been mutated yet.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub settings: Vec<(usize, Pick)>,
    pub menu: Vec<MenuSet>,
    pub starts: Vec<(usize, usize)>,
    pub controls: ControlsSet,
    pub skipped: Vec<(String, String)>,
    pub ignored: Vec<String>,
}

fn not_a_value(plan: &mut Plan, name: &str, value: &str) {
    plan.skipped
        .push((name.to_owned(), format!("`{value}` is not a valid value")));
}

fn last_line_wins(lines: &[Line]) -> Vec<&Line> {
    let mut seen = HashSet::new();
    let mut kept: Vec<&Line> = lines
        .iter()
        .rev()
        .filter(|l| seen.insert((l.section.as_str(), l.key.as_str())))
        .collect();
    kept.reverse();
    kept
}

/// Validates parsed lines against known settings, menu entries, and controls.
pub fn plan(lines: &[Line]) -> Plan {
    let mut plan = Plan::default();
    for l in last_line_wins(lines) {
        if l.section == HEADER {
            continue;
        }
        let name = format!("{}.{}", l.section, l.key);
        if excluded(&l.key) {
            plan.skipped
                .push((name, "machine-specific, never imported".to_owned()));
            continue;
        }
        if looks_like_path(&l.value) {
            plan.skipped.push((name, "a path, never imported".to_owned()));
            continue;
        }
        match l.section.as_str() {
            SETTINGS_SECTION => match SETTINGS.iter().position(|d| d.key == l.key) {
                None => plan.ignored.push(name),
                Some(i) => match parse_choice(&SETTINGS[i], &l.value) {
                    Some(pick) => plan.settings.push((i, pick)),
                    None => not_a_value(&mut plan, &name, &l.value),
                },
            },
            MENU_SECTION => match l.key.as_str() {
                "style" => match l.value.to_ascii_lowercase().as_str() {
                    "classic" => plan.skipped.push((
                        name,
                        "Classic F10 menu is removed; keeping fullscreen ButterCreme F10".to_owned(),
                    )),
                    "new" => plan.menu.push(MenuSet::Style { classic: false }),
                    _ => not_a_value(&mut plan, &name, &l.value),
                },
                "see" => match l.value.parse::<u8>().ok().filter(|v| menu::SEES.contains(v)) {
                    Some(v) => plan.menu.push(MenuSet::See(v)),
                    None => not_a_value(&mut plan, &name, &l.value),
                },
                "console" => match l.value.to_ascii_lowercase().as_str() {
                    "series-s" => plan.menu.push(MenuSet::Console { series_s: true }),
                    "series-x" => plan.menu.push(MenuSet::Console { series_s: false }),
                    _ => not_a_value(&mut plan, &name, &l.value),
                },
                key => match STARTS
                    .iter()
                    .position(|st| st.key == key && st.store == Store::Menu && !not_kept(key))
                {
                    None => plan.ignored.push(name),
                    Some(i) => match STARTS[i]
                        .values
                        .iter()
                        .position(|v| v.0.eq_ignore_ascii_case(&l.value))
                    {
                        Some(v) => plan.starts.push((i, v)),
                        None => not_a_value(&mut plan, &name, &l.value),
                    },
                },
            },
            CONTROLS_SECTION => match l.key.as_str() {
                "enabled" => match parse_flag(&l.value) {
                    Some(v) => plan.controls.enabled = Some(v),
                    None => not_a_value(&mut plan, &name, &l.value),
                },
                "invert_y" => match parse_flag(&l.value) {
                    Some(v) => plan.controls.invert_y = Some(v),
                    None => not_a_value(&mut plan, &name, &l.value),
                },
                "wheel_invert" => match parse_flag(&l.value) {
                    Some(v) => plan.controls.wheel_invert = Some(v),
                    None => not_a_value(&mut plan, &name, &l.value),
                },
                "sensitivity" => match l
                    .value
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && (0.05..=20.0).contains(v))
                {
                    Some(v) => plan.controls.sensitivity = Some(v),
                    None => not_a_value(&mut plan, &name, &l.value),
                },
                "vehicle_auto_center" => match AutoCenterMode::parse(&l.value) {
                    Some(m) => plan.controls.vehicle_auto_center = Some(m),
                    None => not_a_value(&mut plan, &name, &l.value),
                },
                "keyboard_layout" => match KeyboardLayout::parse(&l.value) {
                    Some(layout) => plan.controls.keyboard_layout = Some(layout),
                    None => not_a_value(&mut plan, &name, &l.value),
                },
                _ => plan.ignored.push(name),
            },
            _ => plan.ignored.push(name),
        }
    }
    plan
}

/// Summary of an applied import plan.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub applied: usize,
    pub skipped: Vec<(String, String)>,
    pub ignored: usize,
    pub restart: bool,
    pub conflicts: Vec<larp_gpu::overlay::panels::ConflictKind>,
}

impl Outcome {
    /// Human-readable one-line summary of the import result.
    pub fn note(&self) -> String {
        let suffix = if self.restart {
            " Some changes apply after restart."
        } else {
            ""
        };
        let conflict_note = if self.conflicts.is_empty() {
            String::new()
        } else {
            format!(" {} conflict(s) detected.", self.conflicts.len())
        };
        format!(
            "Imported {} setting(s) ({} skipped, {} ignored).{suffix}{conflict_note}",
            self.applied,
            self.skipped.len(),
            self.ignored
        )
    }
}

fn eval_conflict_inputs(
    upscaler: Option<&str>,
    ray_reconstruction: Option<&str>,
    frame_rate: Option<&str>,
    frame_generation: Option<&str>,
) -> (bool, bool, Option<u32>, u32) {
    let upscaler_is_dlss = matches!(upscaler, Some("dlss" | "dlss-rr"));
    let upscaler_is_fsr = matches!(upscaler, Some("fsr"));
    // AMD FSR Ray Regeneration (`ray_reconstruction = fsr` with `upscaler = fsr`) is valid;
    // flag a mismatch when RR is active without a matching denoiser upscaler.
    let rr_mismatch_candidate = match ray_reconstruction {
        Some("off") | None => false,
        Some("fsr") => !upscaler_is_fsr,
        Some(_) => true,
    };
    let fps_cap = frame_rate.and_then(|s| s.trim().parse::<u32>().ok());
    let fg_factor = match frame_generation {
        Some("2x") => 2,
        Some("3x") => 3,
        Some("4x") => 4,
        Some("5x") => 5,
        Some("6x") => 6,
        _ => 1,
    };
    (rr_mismatch_candidate, upscaler_is_dlss, fps_cap, fg_factor)
}

fn state_conflict_inputs(s: &State) -> (bool, bool, Option<u32>, u32) {
    let pick_text = |key: &str| -> Option<&str> {
        let opt = s.opts.iter().find(|o| o.def.key == key)?;
        opt.wanted.map(|idx| opt.def.choices[idx].text)
    };
    eval_conflict_inputs(
        pick_text("upscaler"),
        pick_text("ray_reconstruction"),
        pick_text("frame_rate"),
        pick_text("frame_generation"),
    )
}

fn start_needs_restart(key: &str) -> bool {
    key != "display_mode" && key != "depth_of_field" && key != "mixed_input" && !key.starts_with("panel_")
}

fn defer_bulk_import(def: &larp_game::settings::Setting, when: When) -> bool {
    matches!(when, When::Start(_))
        || (def.target.in_block() && (def.page == Page::Untested || matches!(when, When::Reset)))
}

/// Applies a validated [`Plan`] to `State`, writing `settings.ini` once atomically,
/// recording changed settings for 5 s Undo (`panels::push_undo_toast`), and surfacing
/// any settings conflicts (`panels::detect_conflicts` / `show_first_conflict_banner`).
pub(super) fn apply(s: &mut State, mut plan: Plan) -> Outcome {
    let mut applied = 0;
    let mut restart = false;
    let mut dirty_file = false;
    let mut previous: Vec<(String, String)> = Vec::new();
    for (i, pick) in std::mem::take(&mut plan.settings) {
        let Some(opt) = s.opts.get(i) else {
            plan.skipped
                .push((format!("{SETTINGS_SECTION}#{i}"), "setting index out of range".to_owned()));
            continue;
        };
        let def = opt.def;
        if let Some(choice_idx) = pick
            && choice_idx >= def.choices.len()
        {
            plan.skipped.push((
                format!("{SETTINGS_SECTION}.{}", def.key),
                "choice index out of range".to_owned(),
            ));
            continue;
        }
        if let Some(var) = def.env.filter(|_| opt.env.is_some()) {
            plan.skipped.push((
                format!("{SETTINGS_SECTION}.{}", def.key),
                format!("fixed by {var} in the environment"),
            ));
            continue;
        }
        let changed = opt.wanted != pick;
        let when = opt.when(s.live);
        if changed {
            let prev_text = opt.wanted.map_or("default", |idx| def.choices[idx].text);
            previous.push((def.key.to_owned(), prev_text.to_owned()));
            let text = pick.map_or("default", |idx| def.choices[idx].text);
            s.file.set(def.key, text, def.page);
            if s.sync.active() {
                s.sync.record(def.key, text);
            }
            dirty_file = true;
            let opt = &mut s.opts[i];
            opt.wanted = pick;
            if defer_bulk_import(def, when) {
                restart = true;
            } else if !def.target.in_block() {
                opt.running = pick;
                ours(def.target, pick.map(|idx| def.choices[idx].value));
            } else {
                opt.queued = Some(pick);
                super::QUEUED.store(true, std::sync::atomic::Ordering::Release);
            }
            applied += 1;
        }
    }
    if dirty_file
        && s.writable
        && let Err(e) = save(&s.path, &s.file.text())
    {
        plan.skipped
            .push((format!("{SETTINGS_SECTION}.*"), format!("settings.ini not saved ({e})")));
    }
    for set in std::mem::take(&mut plan.menu) {
        match set {
            MenuSet::Style { .. } => {
                // Always keep fullscreen ButterCreme F10; never switch to Classic F10.
                menu::set_value(s, "style", Some("new"));
                applied += 1;
            }
            MenuSet::See(v) => {
                if menu::see(s) != v {
                    menu::set_see(s, v);
                    applied += 1;
                }
            }
            MenuSet::Console { series_s } => {
                if menu::console_fixed() {
                    plan.skipped.push((
                        format!("{MENU_SECTION}.console"),
                        "fixed on the command line".to_owned(),
                    ));
                    continue;
                }
                if menu::series_s(s) != series_s {
                    menu::switch_console(s);
                    restart = true;
                    applied += 1;
                }
            }
        }
    }
    for (i, v) in std::mem::take(&mut plan.starts) {
        let key = STARTS[i].key;
        if extra::fixed(i) {
            plan.skipped.push((
                format!("{MENU_SECTION}.{key}"),
                "fixed by the environment or command line".to_owned(),
            ));
            continue;
        }
        if extra::current(s, i) != v {
            extra::set(s, i, v);
            restart |= start_needs_restart(key);
            applied += 1;
        }
    }
    let c = std::mem::take(&mut plan.controls);
    if let Some(enabled) = c.enabled {
        if mouse::controls_mode() == ControlsMode::Pad {
            plan.skipped.push((
                format!("{CONTROLS_SECTION}.enabled"),
                "fixed by LARP_CONTROLS=pad".to_owned(),
            ));
        } else if let Err(e) = mouse::set_live_enabled(enabled) {
            plan.skipped.push((format!("{CONTROLS_SECTION}.enabled"), e));
        } else {
            applied += 1;
        }
    }
    if let Some(sens) = c.sensitivity {
        match mouse::set_sensitivity(sens) {
            Ok(_) => applied += 1,
            Err(e) => plan.skipped.push((format!("{CONTROLS_SECTION}.sensitivity"), e)),
        }
    }
    if let Some(inv) = c.invert_y {
        match mouse::set_invert_y(inv) {
            Ok(_) => applied += 1,
            Err(e) => plan.skipped.push((format!("{CONTROLS_SECTION}.invert_y"), e)),
        }
    }
    if let Some(inv) = c.wheel_invert {
        match mouse::set_wheel_invert(inv) {
            Ok(_) => applied += 1,
            Err(e) => plan.skipped.push((format!("{CONTROLS_SECTION}.wheel_invert"), e)),
        }
    }
    if let Some(mode) = c.vehicle_auto_center {
        match mouse::set_vehicle_auto_center_mode(mode) {
            Ok(_) => applied += 1,
            Err(e) => plan
                .skipped
                .push((format!("{CONTROLS_SECTION}.vehicle_auto_center"), e)),
        }
    }
    if let Some(layout) = c.keyboard_layout {
        match mouse::set_keyboard_layout(layout) {
            Ok(_) => applied += 1,
            Err(e) => plan
                .skipped
                .push((format!("{CONTROLS_SECTION}.keyboard_layout"), e)),
        }
    }
    let (rr_on, upscaler_is_dlss, fps_cap, fg_factor) = state_conflict_inputs(s);
    let conflicts = larp_gpu::overlay::panels::detect_conflicts(
        rr_on,
        upscaler_is_dlss,
        fps_cap,
        fg_factor,
    );
    if !conflicts.is_empty() {
        for &c in &conflicts {
            tracing::warn!(conflict = c.title(), why = c.why(), "settings import conflict detected");
        }
        let _ = larp_gpu::overlay::panels::show_first_conflict_banner(
            rr_on,
            upscaler_is_dlss,
            fps_cap,
            fg_factor,
        );
    } else if !previous.is_empty() {
        larp_gpu::overlay::panels::push_undo_toast(
            format!("Imported {} setting(s)", previous.len()),
            previous,
        );
    }
    Outcome {
        applied,
        skipped: plan.skipped,
        ignored: plan.ignored.len(),
        restart,
        conflicts,
    }
}

/// Reverts the most recent imported settings batch if its 5 s Undo toast is still active
/// (`W11E+-1-wire`), returning the number of restored settings.
pub fn revert_last_import() -> Result<usize, String> {
    let Some(entry) = larp_gpu::overlay::panels::take_undo_toast() else {
        return Ok(0);
    };
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return Err("settings are not initialized".to_owned());
    };
    let mut restored = 0usize;
    let mut dirty = false;
    for (key, prev_value) in entry.previous {
        let Some(i) = SETTINGS.iter().position(|d| d.key == key) else {
            continue;
        };
        let Some(pick) = parse_choice(&SETTINGS[i], &prev_value) else {
            continue;
        };
        let def = s.opts[i].def;
        let when = s.opts[i].when(s.live);
        if s.opts[i].wanted != pick {
            let text = pick.map_or("default", |idx| def.choices[idx].text);
            s.file.set(def.key, text, def.page);
            if s.sync.active() {
                s.sync.record(def.key, text);
            }
            dirty = true;
            let opt = &mut s.opts[i];
            opt.wanted = pick;
            if !defer_bulk_import(def, when) {
                if !def.target.in_block() {
                    opt.running = pick;
                    ours(def.target, pick.map(|idx| def.choices[idx].value));
                } else {
                    opt.queued = Some(pick);
                    super::QUEUED.store(true, std::sync::atomic::Ordering::Release);
                }
            }
            restored += 1;
        }
    }
    if dirty && s.writable {
        save(&s.path, &s.file.text()).map_err(|e| e.to_string())?;
    }
    Ok(restored)
}

/// Returns `path` normalized to an absolute path without a Windows `\\?\` prefix.
pub fn absolute_clean(path: &Path) -> PathBuf {
    let path = if path.as_os_str().is_empty() {
        Path::new(".")
    } else {
        path
    };
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let text = abs.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = text.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        abs
    }
}

/// Exports the active settings state to `path` (or beside `settings.ini` when `None`).
pub fn export_to(path: Option<&Path>) -> Result<(PathBuf, usize), String> {
    let guard = state();
    let Some(s) = guard.as_ref() else {
        return Err("settings are not initialized".to_owned());
    };
    let entries = snapshot(s);
    let dest = path.map_or_else(|| s.path.with_file_name(FILE_NAME), Path::to_path_buf);
    save(&dest, &render(&entries)).map_err(|e| e.to_string())?;
    Ok((absolute_clean(&dest), entries.len()))
}

/// Reads and imports a shareable settings INI file into the active settings state.
pub fn import_from(path: &Path) -> Result<Outcome, String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() > MAX_BYTES {
        return Err("file exceeds maximum settings export size".to_owned());
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let (decoded, _) = file::decode(&bytes);
    let lines = parse(&decoded)?;
    let parsed_plan = plan(&lines);
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return Err("settings are not initialized".to_owned());
    };
    Ok(apply(s, parsed_plan))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excluded_and_path_values_are_rejected_and_last_line_wins() {
        assert!(excluded("pipeline_cache_dir"));
        assert!(excluded("card_budget"));
        assert!(excluded("custom_dll_path"));
        assert!(!excluded("frame_rate"));

        let text = "\u{feff}[larp-settings]\r\nformat = larp-settings\r\nversion = 1\r\n\
                    [settings]\r\n\
                    frame_rate = 30\r\n\
                    frame_rate = 60\r\n\
                    pipeline_cache_dir = cache\r\n\
                    tessellation = C:\\evil\\path\r\n\
                    future_unknown_key = yes\r\n\
                    [menu]\r\n\
                    style = classic\r\n\
                    style = new\r\n\
                    see = 40\r\n";
        let lines = parse(text).expect("valid export");
        let p = plan(&lines);
        assert_eq!(p.settings.len(), 1);
        assert_eq!(SETTINGS[p.settings[0].0].key, "frame_rate");
        assert_eq!(p.menu, vec![MenuSet::Style { classic: false }, MenuSet::See(40)]);
        assert_eq!(p.ignored, vec!["settings.future_unknown_key"]);
        assert_eq!(p.skipped.len(), 2);
    }

    #[test]
    fn render_round_trips_through_parse() {
        let entries = vec![
            entry(SETTINGS_SECTION, "frame_rate", "60"),
            entry(MENU_SECTION, "see", "20"),
            entry(CONTROLS_SECTION, "sensitivity", "1.25"),
        ];
        let rendered = render(&entries);
        let lines = parse(&rendered).expect("rendered output parses");
        let p = plan(&lines);
        assert_eq!(p.settings.len(), 1);
        assert_eq!(p.menu, vec![MenuSet::See(20)]);
        assert_eq!(p.controls.sensitivity, Some(1.25));
    }

    #[test]
    fn parse_rejects_missing_or_future_version() {
        assert!(parse("[settings]\nframe_rate = 60\n").is_err());
        assert!(parse("[larp-settings]\nformat = larp-settings\nversion = 0\n").is_err());
        assert!(parse("[larp-settings]\nformat = larp-settings\nversion = 99\n").is_err());
        assert!(parse("[larp-settings]\nformat = other\nversion = 1\n").is_err());
    }

    #[test]
    fn classic_f10_is_never_imported_and_conflicts_are_detected() {
        use larp_gpu::overlay::panels::{ConflictKind, detect_conflicts};

        let text = "[larp-settings]\nformat = larp-settings\nversion = 1\n[menu]\nstyle = classic\n";
        let lines = parse(text).expect("valid export");
        let p = plan(&lines);
        assert!(p.menu.is_empty(), "style = classic must never queue Classic F10");
        assert_eq!(p.skipped.len(), 1);
        assert_eq!(p.skipped[0].0, "menu.style");

        // Conflict evaluation flags 60 FPS + 3x FG and wronggpu/auto RR without DLSS,
        // while allowing AMD FSR + FSR Ray Regeneration.
        let (rr, dlss, cap, fg) = eval_conflict_inputs(Some("off"), Some("wronggpu"), Some("60"), Some("4x"));
        assert_eq!(
            detect_conflicts(rr, dlss, cap, fg),
            vec![ConflictKind::RayReconstructionRequiresDlss, ConflictKind::Fixed60HighFg]
        );
        let (rr_fsr, dlss_fsr, cap_fsr, fg_fsr) =
            eval_conflict_inputs(Some("fsr"), Some("fsr"), Some("120"), Some("2x"));
        assert!(detect_conflicts(rr_fsr, dlss_fsr, cap_fsr, fg_fsr).is_empty());
    }
}
