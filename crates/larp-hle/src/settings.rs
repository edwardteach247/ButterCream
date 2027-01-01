//! The layer's settings for the title (`larp_game::settings`): the
//! settings file beside the saves, the values it gives put into the
//! title's settings blocks at the title's own points, and the menu over
//! the game that changes them (F10, [`input`]).
//!
//! How a value reaches the title: at the entry of every
//! `frame_settings_mgr_apply` ([`applying`]), the block the title is about
//! to make current gets every value of ours, so the boot apply has them
//! before anything reads them. What this run puts in is fixed at the start
//! for an option that takes effect at the next start. An option that takes
//! effect while the title runs is changed the way the title's menu pages
//! change a setting: at the entry of the condition of the settings
//! manager's update ([`asking`]), which the title asks every frame, a copy
//! of the current block with the new value goes to the manager's set. The set keeps it as
//! pending, which the update then commits through the apply, or, for a
//! field of the title's restart list, as restart-pending with a frame
//! reset asked for, which the render thread commits at its next frame
//! boundary before it makes the renderer's resources again
//! (`larp_game::settings::When::Reset`).

pub mod binds;
pub(crate) mod extra;
mod file;
pub mod gamesettings;
mod handback;
pub mod i18n;
pub mod keychanges;
mod look;
mod menu;
pub(crate) use menu::request_bug_bundle_hotkey;
pub mod panel;
pub mod pause;
pub mod share;
mod sync;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use larp_game::hooks::SettingsManager;
use larp_game::settings::{BLOCK_SIZE, Kind, Page, SETTINGS, Setting, Target, When, size, size_of};

pub use look::{
    cancel_mouse_drag_on_message, clear_search, force_refresh, handle_search_char,
    is_mouse_drag_active, on_mouse_down, on_mouse_move, on_mouse_up, on_mouse_wheel,
    search_active, take_force_refresh, toggle_search,
};
pub use menu::{
    BACK, CONFIRM, DOWN, FIRST_PERSON, LEFT, NEXT_PAGE, PREV_PAGE, RESET, RESET_ALL, RIGHT, TOGGLE, UP,
    WindowKeyRoute, alt_f4_passthrough, from_pad, guard_rebind_key, guard_rebind_vk, input,
    input_with_keys, is_alt_f4, is_open, is_reserved_program_key, is_reserved_program_vk,
    route_window_key,
};

/// Atomic compare-and-swap INI writer used by `settings::{binds, keychanges}` (`jf-pc-native-controls`).
pub(super) fn read_settings(path: &Path) -> std::io::Result<Option<String>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(String::from_utf8_lossy(&bytes).into_owned())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Atomic compare-and-swap INI writer used by `settings::{binds, keychanges}` (`jf-pc-native-controls`).
pub(super) fn save_checked(path: &Path, previous: Option<&str>, text: &str) -> std::io::Result<()> {
    use std::io::Write as _;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let new = path.with_extension(format!("ini.{}.{id}.new", std::process::id()));
    let mut file = std::fs::File::create_new(&new)?;
    let result = (|| {
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        let current = match std::fs::read(path) {
            Ok(bytes) => Some(String::from_utf8_lossy(&bytes).into_owned()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        if let Some(prev) = previous
            && current.as_deref() != Some(prev)
        {
            return Err(std::io::Error::other("bindings file changed while saving"));
        }
        for attempt in 0..8 {
            match std::fs::rename(&new, path) {
                Ok(()) => return Ok(()),
                Err(_) if attempt < 7 => std::thread::sleep(std::time::Duration::from_millis(25)),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    result
}

/// An option's value: one of its choices, or `None`, the title's own (the
/// layer's, for one of the layer's options).
type Pick = Option<usize>;

struct Opt {
    def: &'static Setting,
    /// The file's value.
    wanted: Pick,
    /// What this run puts into the title: the file's value at the start for
    /// an option that takes effect at the next start, the last one given to
    /// the title for one that takes effect at once.
    running: Pick,
    /// A change of an option that takes effect at once, waiting for the
    /// manager's next update.
    queued: Option<Pick>,
    /// The title's own value as its blocks carry it where ours is not in
    /// them (read at its first apply for every option).
    title: Option<f64>,
    /// The environment's value, when a variable fixes the option: its text
    /// and the number.
    env: Option<(String, f64)>,
    /// Modified while the F10 menu is open and queued to apply in one batch on close.
    staged: bool,
}

impl Opt {
    /// The number this run writes, if any.
    fn written(&self) -> Option<f64> {
        self.env
            .as_ref()
            .map(|e| e.1)
            .or_else(|| self.running.map(|i| self.def.choices[i].value))
    }

    /// When a change takes effect in this run. One of the layer's own
    /// options does not go through the title's settings manager.
    fn when(&self, live: bool) -> When {
        match self.def.when {
            _ if matches!(self.def.target, Target::HudPlacement | Target::HudScale)
                && std::env::var("LARP_EXPERIMENTAL_VIRTUAL_HUD").as_deref() == Ok("1") =>
            {
                if larp_gpu::hud_layout::live() {
                    When::Reset
                } else {
                    When::Start("the experimental HUD frame reset is unavailable")
                }
            }
            When::Now | When::Reset if self.def.key == "tree_tessellation_enabled" => {
                When::Start("toggling tree tessellation live can corrupt foliage; takes effect at the next start")
            }
            When::Now | When::Reset if !live && self.def.target.in_block() => {
                When::Start("no hook of the condition of the settings manager's update")
            }
            When::Reset
                if matches!(self.def.target, Target::OutputSize { .. })
                    && !LIVE_OUTPUT_HOOK_READY.load(Ordering::Acquire) =>
            {
                When::Start("live resolution switching is unavailable on this build")
            }
            When::Reset
                if matches!(self.def.target, Target::Upscaler | Target::UpscalerScale | Target::FsrVersion)
                    && !larp_gpu::dlss::live() =>
            {
                When::Start("neither DLSS nor FSR is there, or no hook of the title's frame reset")
            }
            w => w,
        }
    }

    fn text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => self.def.choices[i].text.to_owned(),
            None if self.def.key == "tree_tessellation_enabled" => "default (off)".to_owned(),
            None if let Some(ours) = self.def.target.layer_default() => format!("default ({ours})"),
            None => match self.title {
                Some(v) => format!("title ({})", self.number(v)),
                None => "title".to_owned(),
            },
        }
    }

    /// Display text for the F10 overlay menu (localised, unlike [`Self::text`]).
    fn display_text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => display_choice(self.def.target, self.def.choices[i].text),
            None if self.def.key == "tree_tessellation_enabled" => {
                let default_word = larp_core::i18n::text("menu.value.default");
                format!("{default_word} ({})", display_choice(self.def.target, "off"))
            }
            None if let Some(ours) = self.def.target.layer_default() => {
                let default_word = larp_core::i18n::text("menu.value.default");
                let ours_label = match self.def.target {
                    Target::Upscaler | Target::FrameGenerator => {
                        larp_core::i18n::text("menu.default.dlss_or_fsr").to_owned()
                    }
                    Target::HdrPaperWhite if larp_gpu::hdr::hdr_active() => {
                        format!("{} nits", larp_gpu::hdr::paper_white().round() as u32)
                    }
                    _ => display_choice(self.def.target, ours),
                };
                format!("{default_word} ({ours_label})")
            }
            None => {
                let title_word = larp_core::i18n::text("menu.value.title");
                match self.title {
                    Some(v) => format!("{title_word} ({})", self.number(v)),
                    None => title_word.to_owned(),
                }
            }
        }
    }

    /// A number as its choice's text if one has it.
    fn number(&self, v: f64) -> String {
        if let Some(c) = self.def.choices.iter().find(|c| (c.value - v).abs() < 1e-4) {
            return c.text.to_owned();
        }
        if let Target::OutputSize { .. } = self.def.target {
            let (w, h) = size_of(v);
            return format!("{w}x{h}");
        }
        let t = format!("{v:.3}");
        t.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

struct State {
    path: PathBuf,
    file: file::File,
    /// The file read at the start (or was not there): the menu's changes may be written to it (`03-gimzzy` `e64c728`).
    writable: bool,
    opts: Vec<Opt>,
    menu: menu::Menu,
    /// The title's settings manager as the hooks found it, and whether its
    /// update is hooked (changes at once).
    manager: Option<&'static SettingsManager>,
    live: bool,
    /// The last block seen by the apply hook, before any later F10 edits.
    applied: Option<AppliedDraw>,
    /// Two-way Launcher <-> F10 sync log (`LARP_LAUNCHER_SYNC=1`, `f10-sync.json`).
    sync: sync::SyncLog,
    /// `heat_haze` (`W8E-3` / `LARP_HEAT_HAZE`) in `settings.ini`: `None` = default (`on`).
    heat_haze_wanted: Option<bool>,
    /// Effective `heat_haze` kept state latched for this run (`ask_heat_haze`).
    heat_haze_running: bool,
    /// Non-`None` when `LARP_HEAT_HAZE` fixes the option from the environment.
    heat_haze_env: Option<bool>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// A change waits for the manager's update: the one thing the update's
/// hook reads while none does.
static QUEUED: AtomicBool = AtomicBool::new(false);
/// Whether the F10 settings menu overlay is currently open (lock-free read).
static MENU_OPEN: AtomicBool = AtomicBool::new(false);
/// Full-resolution ray-traced reflections (`LARP_REFLECTION_RESOLUTION=full` or F10).
static FULL_REFLECTIONS: AtomicBool = AtomicBool::new(false);
/// Opt-in GI High layer-0 (car paint) full-size reflections (`full_size_reflections`, default off).
static FULL_SIZE_REFLECTIONS: AtomicBool = AtomicBool::new(false);
static FULL_SIZE_REFLECTIONS_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub mod full_size_reflections_state {
    pub const NOT_ASKED: u8 = 0;
    pub const ACTIVE: u8 = 1;
    pub const OTHER_BUILD: u8 = 2;
    pub const DIFFERS: u8 = 3;
    pub const SUPERSEDED: u8 = 4;
}

/// Whether ray-traced reflections should be patched to full render resolution at start.
pub fn full_reflections() -> bool {
    FULL_REFLECTIONS.load(Ordering::Relaxed)
}

/// Whether opt-in full-size car paint reflections at GI High are enabled.
pub fn full_size_reflections() -> bool {
    FULL_SIZE_REFLECTIONS.load(Ordering::Relaxed)
}

/// Updates the runtime install status shown in the F10 menu for `full_size_reflections`.
pub fn set_full_size_reflections_state(state: u8) {
    FULL_SIZE_REFLECTIONS_STATE.store(state, Ordering::Relaxed);
}

fn full_size_reflections_status() -> String {
    use full_size_reflections_state as s;
    match (FULL_SIZE_REFLECTIONS_STATE.load(Ordering::Relaxed), full_size_reflections()) {
        (s::ACTIVE, true) => "active at global illumination quality High",
        (s::ACTIVE, false) => "off from the next start",
        (s::SUPERSEDED, _) => "already covered by Reflection resolution = full",
        (s::OTHER_BUILD, _) => "not for this game build (1.0.2.1 only)",
        (s::DIFFERS, _) => "left out: the game's code is not as expected (see the log)",
        (_, true) => "on from the next start",
        _ => "",
    }
    .to_owned()
}

/// Parses a `settings.ini` `heat_haze` value (`default`, `on`/`1`, `off`/`0`).
pub(super) fn parse_heat_haze_ini(raw: &str) -> Option<Option<bool>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "default" => Some(None),
        "1" | "on" | "true" | "yes" => Some(Some(true)),
        "0" | "off" | "false" | "no" => Some(Some(false)),
        _ => None,
    }
}

fn parse_heat_haze_env(raw: Option<&str>) -> Option<bool> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

/// Human-readable active settings summary for `bug_bundle::set_summary_provider`.
pub fn bug_bundle_summary() -> Vec<String> {
    let mut lines = vec![format!("Console: {}", larp_gpu::console::current().name())];
    let guard = state();
    let Some(s) = guard.as_ref() else {
        return lines;
    };
    let mut active: Vec<String> = s
        .opts
        .iter()
        .filter_map(|o| {
            if let Some((text, _)) = &o.env {
                Some(format!("{}={text} (env)", o.def.key))
            } else {
                o.running.map(|i| format!("{}={}", o.def.key, o.def.choices[i].text))
            }
        })
        .collect();
    if !s.heat_haze_running {
        active.push(if s.heat_haze_env.is_some() {
            "heat_haze=off (env)".to_owned()
        } else {
            "heat_haze=off".to_owned()
        });
    }
    if active.is_empty() {
        lines.push("Settings: all defaults".to_owned());
    } else {
        lines.push(format!("Settings: {}", active.join(", ")));
    }
    lines
}

pub(super) fn menu_open() -> bool {
    MENU_OPEN.load(Ordering::Relaxed)
}

pub(super) fn set_menu_open(open: bool) {
    MENU_OPEN.store(open, Ordering::Relaxed);
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The choice of `s` whose text is `value` (any case) or whose number it
/// is; `Some(None)` for `default`, `None` if it is neither.
fn parse(s: &Setting, value: &str) -> Option<Pick> {
    if value.eq_ignore_ascii_case("default") {
        return Some(None);
    }
    if s.target == Target::FsrVersion && value.eq_ignore_ascii_case("cyboman") {
        return s.choices.iter().position(|c| c.text == "cyboman_exact").map(Some);
    }
    if let Some(i) = s
        .choices
        .iter()
        .position(|c| c.text.eq_ignore_ascii_case(value))
    {
        return Some(Some(i));
    }
    let n = value.parse::<f64>().ok()?;
    s.choices
        .iter()
        .position(|c| (c.value - n).abs() < 1e-4)
        .map(Some)
}

/// The environment's value for `s`, if a variable fixes it.
fn env(s: &Setting) -> Option<(String, f64)> {
    let var = s.env?;
    let text = if matches!(s.target, Target::OutputSize { .. }) {
        ["LARP_NATIVE_OUTPUT", "LARP_NATIVE_SIZE", var]
            .into_iter()
            .find_map(|name| std::env::var(name).ok())?
    } else if s.target == Target::Hdr {
        ["LARP_HDR", "DARNER_HDR"].into_iter().find_map(|name| std::env::var(name).ok())?
    } else if s.target == Target::HdrPaperWhite {
        ["LARP_HDR_PAPER_WHITE", "DARNER_HDR_PAPER_WHITE"]
            .into_iter()
            .find_map(|name| std::env::var(name).ok())?
    } else if s.target == Target::HdrMaxNits {
        ["LARP_HDR_MAX_NITS", "DARNER_HDR_MAX_NITS"]
            .into_iter()
            .find_map(|name| std::env::var(name).ok())?
    } else {
        std::env::var(var).ok()?
    };
    let value = match s.target {
        Target::UpscalerScale => {
            let min_scale = if ultra_high_fps_test_enabled() { 0.15 } else { 0.33 };
            let trimmed = text.trim();
            // `01-vodka 081d84d` (`#4642`, `W16E-4`): accept saved upscaler mode names
            // in `LARP_UPSCALER_SCALE` alongside numeric scales.
            let named = match trimmed.to_ascii_lowercase().as_str() {
                "ultra_performance" | "ultra performance" | "ultra-performance" => Some(0.3333),
                "performance" => Some(0.5),
                "balanced" => Some(0.58),
                "quality" => Some(0.6667),
                "native" | "dlaa" => Some(1.0),
                _ => None,
            };
            named.or_else(|| {
                trimmed
                    .parse::<f64>()
                    .ok()
                    .filter(|v| (min_scale..=1.0).contains(v))
            })
        }
        Target::Field { .. } => {
            if s.env == Some("LARP_FRAME_RATE") {
                parse_frame_rate_value(&text)
            } else {
                text.trim()
                    .parse::<u32>()
                    .ok()
                    .filter(|r| (1..=1000).contains(r))
                    .map(f64::from)
            }
        }
        // One of the option's own values, by its text, or its number; off
        // also leaves the title's upscaler unhooked
        // (`larp_gpu::dlss::wanted`).
        Target::Upscaler | Target::FrameGenerator => match text.trim() {
            "0" if s.target == Target::Upscaler => Some(0.0),
            "1" => Some(1.0),
            "2" => Some(2.0),
            "3" => Some(3.0),
            "4" => Some(4.0),
            "5" => Some(5.0),
            "6" => Some(6.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::FsrVersion => match text.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(0.0),
            "3" | "fsr3" => Some(3.0),
            "4" | "fsr4" => Some(4.0),
            "cyboman" | "cyboman_exact" => Some(5.0),
            "cyboman_lite_exact" => Some(6.0),
            other
                if (other.starts_with("3.") || other.starts_with("4."))
                    && other
                        .split('.')
                        .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit())) =>
            {
                Some(0.0)
            }
            _ => None,
        },
        // A strength from 0 to 1, or off.
        Target::Sharpening => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (0.0..=1.0).contains(v)),
        },
        Target::Exposure => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (-2.0..=2.0).contains(v)),
        },
        Target::Hdr => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => Some(0.0),
            "1" | "on" | "true" | "yes" => Some(1.0),
            _ => None,
        },
        Target::HdrPaperWhite => text.trim().parse::<f64>().ok().filter(|v| (80.0..=2000.0).contains(v)),
        Target::HdrMinNits => match text.trim() {
            t if t.eq_ignore_ascii_case("auto") => Some(-1.0),
            t => t.parse::<f64>().ok().filter(|v| (0.0..=0.1).contains(v)),
        },
        Target::HdrMaxNits => match text.trim() {
            t if t.eq_ignore_ascii_case("auto") || t == "0" => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (200.0..=10_000.0).contains(v)),
        },
        Target::HdrFullFrameNits => match text.trim() {
            t if t.eq_ignore_ascii_case("auto") || t == "0" => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (100.0..=10_000.0).contains(v)),
        },
        Target::HdrTonemap { field: 0 } => match text.trim().to_ascii_lowercase().as_str() {
            "off" | "0" => Some(-1.0),
            t => larp_gpu::tonemap::tone_mapper_of(t).map(f64::from),
        },
        Target::HdrTonemap { field: 1 } => match text.trim() {
            t if t.eq_ignore_ascii_case("display") || t.eq_ignore_ascii_case("auto") || t == "0" => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (200.0..=4000.0).contains(v)),
        },
        Target::HdrTonemap { .. } => text.trim().parse::<f64>().ok().filter(|v| v.is_finite()),
        // One of the option's own values, by its text.
        Target::HudPlacement | Target::HudScale | Target::Reflex | Target::RayTracing | Target::Graphics => {
            s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(text.trim())).map(|c| c.value)
        }
        // The same, or the variable's numbers: 0 none, 1 or 2 one picture
        // to each frame, 3 two, 4 three.
        Target::FrameGeneration => match text.trim() {
            "0" => Some(0.0),
            "1" | "2" => Some(1.0),
            "3" => Some(2.0),
            "4" => Some(3.0),
            "5" => Some(4.0),
            "6" => Some(5.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        // One of the title's sizes, by its text (`2560x1440`).
        Target::OutputSize { .. } => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(text.trim())).map(|c| c.value),
        // The levels down, 0 to 3 (0 or 1 for a switch), or one of the
        // option's own values.
        Target::TextureDetail | Target::FirstPerson => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            "2" if s.target == Target::TextureDetail => Some(2.0),
            "3" if s.target == Target::TextureDetail => Some(3.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::TextureCache => match text.trim() {
            t if t.eq_ignore_ascii_case("auto") => None,
            t if t.eq_ignore_ascii_case("no cap")
                || t.eq_ignore_ascii_case("none")
                || t.eq_ignore_ascii_case("unlimited") =>
            {
                Some(-1.0)
            }
            t => s
                .choices
                .iter()
                .find(|c| c.text.eq_ignore_ascii_case(t))
                .map(|c| c.value)
                .or_else(|| t.parse::<u64>().ok().map(|mb| mb as f64)),
        },
        Target::ReflectionResolution => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::DistantRtShadows
        | Target::Fsr4Int8
        | Target::AntiLag2
        | Target::ExitGame
        | Target::FullSizeReflections => {
            match text.trim().to_ascii_lowercase().as_str() {
                "0" | "off" | "false" | "no" => Some(0.0),
                "1" | "on" | "true" | "yes" => Some(1.0),
                _ => None,
            }
        }
        Target::Fov(_) => text.trim().parse::<f64>().ok().filter(|v| (80.0..=120.0).contains(v)),
        Target::DrawScale => {
            let trimmed = text.trim();
            if let Some(pct) = trimmed.strip_suffix('%') {
                pct.trim().parse::<f64>().ok().map(|v| v / 100.0).filter(|v| (0.20..=1.50).contains(v))
            } else {
                trimmed.parse::<f64>().ok().and_then(|v| {
                    let s = if v > 10.0 { v / 100.0 } else { v };
                    (0.20..=1.50).contains(&s).then_some(s)
                })
            }
        }
        Target::CrowdDensity | Target::TrafficDensity => {
            let trimmed = text.trim();
            if let Some(pct) = trimmed.strip_suffix('%') {
                pct.trim().parse::<f64>().ok().map(|v| v / 100.0).filter(|v| (0.0..=1.50).contains(v))
            } else {
                trimmed.parse::<f64>().ok().and_then(|v| {
                    let s = if v > 10.0 { v / 100.0 } else { v };
                    (0.0..=1.50).contains(&s).then_some(s)
                })
            }
        }
        Target::DsTriggerStrength => text
            .trim()
            .trim_end_matches('%')
            .parse::<f64>()
            .ok()
            .filter(|v| (25.0..=100.0).contains(v)),
        Target::FrameCap => match text.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" => Some(0.0),
            "auto" => Some(-1.0),
            t => t.parse::<f64>().ok().filter(|v| (30.0..=360.0).contains(v)),
        },
        Target::FramePacing => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "cap" | "off" => Some(0.0),
            "1" | "smooth" | "on" => Some(1.0),
            _ => None,
        },
        Target::Monitor => match text.trim().to_ascii_lowercase().as_str() {
            "primary" | "0" => Some(0.0),
            t => t.parse::<u32>().ok().filter(|n| (1..=8).contains(n)).map(f64::from),
        },
        Target::RayReconstruction => larp_gpu::rr::Backend::parse(&text).map(|b| f64::from(b as u8)),
        Target::NvapiCvv | Target::WrongGpuSr | Target::MfgUnlock | Target::MfgUnlocker | Target::KeyIcons => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => Some(0.0),
            "1" | "on" | "true" | "yes" => Some(1.0),
            _ => None,
        },
        Target::Language => {
            let trimmed = text.trim();
            if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("system") {
                Some(-1.0)
            } else {
                larp_core::i18n::language_tag(trimmed)
                    .and_then(|tag| s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(tag)))
                    .map(|c| c.value)
            }
        }
    };
    match value {
        Some(v) => Some((text.trim().to_owned(), v)),
        None => {
            tracing::warn!("settings: {var}={text} is not a value this option takes, not used");
            None
        }
    }
}

const MAX_SETTINGS_WARN_VRAM_UNDER: u64 = 10 << 30;
const MAX_SETTINGS_WARN_MIN_PIXELS: u64 = 2560 * 1440;

fn max_settings_enabled() -> bool {
    std::env::var("LARP_MAX_SETTINGS").is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

/// Pure predicate: returns `true` when explicit `LARP_MAX_SETTINGS=1` (PCMR Max)
/// targets `>= 1440p` on a `< 10 GiB` GPU, where non-streamed pools alone reach
/// `~5.0-5.2 GiB` and can trigger severe WDDM PCIe eviction / `0x887A0006` TDR (`BNT-146`).
#[inline]
const fn max_settings_low_vram_warning_needed(
    max_settings: bool,
    vram_bytes: Option<u64>,
    width: u32,
    height: u32,
) -> bool {
    if !max_settings {
        return false;
    }
    let Some(vram) = vram_bytes else {
        return false;
    };
    let pixels = (width as u64).saturating_mul(height as u64);
    vram > 0 && vram < MAX_SETTINGS_WARN_VRAM_UNDER && pixels >= MAX_SETTINGS_WARN_MIN_PIXELS
}

/// Emits a one-shot startup warning when `LARP_MAX_SETTINGS=1` is opted into on
/// a `< 10 GiB` GPU at `>= 1440p` (honors user opt-in without silently downgrading knobs).
fn maybe_warn_max_settings_low_vram(width: u32, height: u32) {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !max_settings_enabled() || WARNED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let vram = larp_gpu::probe_max_vram_bytes();
    if max_settings_low_vram_warning_needed(true, vram, width, height)
        && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        let vram_mb = vram.unwrap_or(0) >> 20;
        tracing::warn!(
            vram_mb,
            width,
            height,
            "settings: LARP_MAX_SETTINGS=1 at >=1440p on a <10 GiB GPU ({vram_mb} MiB) exceeds safe VRAM headroom (non-streamed pools alone reach ~5.0-5.2 GiB, risking severe WDDM PCIe paging and 0x887A0006 TDR; honor opt-in, consider 1080p or LARP_GRAPHICS=ultra)"
        );
    }
}

fn max_setting_choice(key: &str) -> Option<&'static str> {
    Some(match key {
        "ray_tracing" | "texture_detail" | "reflection_resolution" => "full",
        "upscaler_mode" => "native",
        "frame_rate" => "uncapped",
        "desired_fps" => "144",
        "scaling_mode" => "1/1",
        "texture_cache" => "no cap",
        "draw_scale" | "crowd_density" | "traffic_density" => "150%",
        // Full RT shadows replace raster backups: `+0x4A0 = 1` (1280 smallest), `+0x4B8 = 0`.
        "directional_shadow_quality" | "local_shadow_quality" => {
            larp_game::settings::rt_shadow_raster_backup(key)?.0
        }
        // `+0x59C` and `+0x5BC` cap at `high` (2); raw `3` degrades or is out of range.
        "shadow_alpha_shadow_quality" | "terrain_virtual_texture_quality" => "high",
        // BVH supports level 4 (`ultra+`) for PCMR Max.
        "bvh_quality" => "ultra+",
        "ambient_lighting_quality"
        | "global_illumination_quality"
        | "hair_display_quality"
        | "lighting_quality"
        | "mirror_quality"
        | "particle_quality"
        | "particle_lighting_quality"
        | "reflection_quality"
        | "subsurface_scatter_quality"
        | "tessellation"
        | "texture_quality"
        | "volumetrics_quality"
        | "volumetrics_raymarch_quality"
        | "water_quality"
        | "alpha_transmission"
        | "decal_quality"
        | "deepsurface_quality"
        | "fur_display_quality"
        | "hair_gpu_memory_budget"
        | "hair_simulation_quality"
        | "texture_streaming_quality"
        | "ped_max_texture_quality"
        | "ped_prop_max_texture_quality"
        | "pom_quality"
        | "rt_directional_shadows"
        | "rt_local_shadows"
        | "shadow_grass_shadows"
        | "shadow_soft_shadows"
        | "tree_quality"
        | "imposter_quality"
        | "vehicle_max_texture_quality"
        | "volumetrics_lighting_quality"
        | "water_lighting_quality"
        | "water_simulation_quality"
        | "water_surface_wave_sim_quality"
        | "water_tessellation_quality"
        | "weapon_max_texture_quality"
        | "timecycle_quality"
        | "ai_behavior_quality"
        | "ai_components_quality"
        | "ai_motion_quality"
        | "ai_timeslicing_quality"
        | "physics_quality" => "ultra",
        "graphics_quality_preset" => "3",
        "directional_screen_space_shadow_quality"
        | "world_height_shadow_quality" => "1",
        "async_compute_enabled"
        | "damage_models_enabled"
        | "rt_lod_light_shadows"
        | "rt_dynamic_shadows"
        | "shadow_alpha_tinted_shadows"
        | "shadow_long_shadows"
        | "shadow_particle_shadows"
        | "transfer_queues_enabled"
        // Applied at startup only (matches `When::Start`); explicit opt-in via `LARP_MAX_SETTINGS=1`.
        | "tree_tessellation_enabled"
        | "volumetrics_raymarch_resolution_unclamped"
        | "water_reflection_ssr"
        | "map_msaa" => "on",
        "vrs_enabled" => "off",
        "decoration_resolution_shift"
        | "lens_flares_screen_res_div_exponent"
        | "small_cull_threshold" => "0",
        "vehicle_lod_bias" => "-1",
        "grass_lod"
        | "lod_scale"
        | "tex_lod_scale_global"
        | "tex_lod_scale_mat_low"
        | "tex_lod_scale_buildings"
        | "tex_lod_scale_objects"
        | "tex_lod_scale_hd"
        | "tex_lod_scale_orphan_hd" => "4",
        "tex_lod_scale_mat_high" => "1",
        "tex_lod_scale_mat_med" => "2",
        "tex_lod_scale_lod" => "8",
        "tex_lod_scale_slod1" => "16",
        "tex_lod_scale_slod2" => "32",
        "tex_lod_scale_slod3" => "64",
        "tex_lod_scale_slod4" => "128",
        "max_tex_upgrades_per_frame" => return max_tex_upgrades_choice(),
        "ssro_sample_count" | "vehicle_hd_count" => "8",
        "water_reflection_res_x" => "2048",
        "water_reflection_res_y" => "1024",
        _ => return None,
    })
}

/// VRAM-stepped `max_tex_upgrades_per_frame` choice (`W22C-3(c)`, `20-tequila a58164b5`):
/// replaces the hardcoded `"40"` ceiling with `20` (>=15 GiB, <70% target), `10`
/// (>=11 GiB, <80% target), or `None` (title cap) with a 4% hysteresis band.
const TEX_UPG_MIN_VRAM: u64 = 11 << 30;
const TEX_UPG_AMPLE_VRAM: u64 = 15 << 30;
const TEX_UPG_AMPLE_USE_PCT: u64 = 70;
const TEX_UPG_CALM_USE_PCT: u64 = 80;
const TEX_UPG_HYSTERESIS_PCT: u64 = 4;

fn tex_upgrade_step(was: u8, budget: u64, used: u64, target: u64) -> u8 {
    if target == 0 || budget < TEX_UPG_MIN_VRAM {
        return 0;
    }
    let under = |limit: u64, held: bool| {
        let thresh = if held { limit } else { limit - TEX_UPG_HYSTERESIS_PCT };
        u128::from(used).saturating_mul(100) < u128::from(target).saturating_mul(u128::from(thresh))
    };
    if budget >= TEX_UPG_AMPLE_VRAM && under(TEX_UPG_AMPLE_USE_PCT, was >= 20) {
        20
    } else if under(TEX_UPG_CALM_USE_PCT, was >= 10) {
        10
    } else {
        0
    }
}

fn max_tex_upgrades_choice() -> Option<&'static str> {
    static STEP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let Some((budget, used, target)) = larp_gpu::cardmem::vram_budget_and_used() else {
        // Pre-DXGI startup: keep conservative `"10"` instead of hardcoded `"40"`.
        return Some("10");
    };
    let was = STEP.load(Ordering::Relaxed);
    let next = tex_upgrade_step(was, budget, used, target);
    if next != was {
        STEP.store(next, Ordering::Relaxed);
    }
    match next {
        20 => Some("20"),
        10 => Some("10"),
        _ => None,
    }
}

fn ultra_high_fps_test_enabled() -> bool {
    std::env::var("LARP_ULTRA_HIGH_FPS_TEST").is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

/// Test-only CPU-ceiling / ultra-high-FPS override table (`LARP_ULTRA_HIGH_FPS_TEST=1`).
/// Keeps ray tracing ACTIVE in `reduced` mode (RTGI + RT reflections + BVH/TLAS/BLAS ON,
/// RT shadows off) while minimizing non-RT pixel/shading/shadow/water/volumetric GPU load
/// so GPU-bound cards expose the true CPU frame-rate ceiling.
fn ultra_high_fps_test_choice(key: &str) -> Option<&'static str> {
    Some(match key {
        "ray_tracing" => "reduced",
        "distant_rt_shadows" => "off",
        "reflection_resolution" => "half",
        "frame_rate" => "uncapped",
        "desired_fps" => "144",
        "bvh_quality"
        | "global_illumination_quality"
        | "reflection_quality"
        | "lighting_quality"
        | "directional_shadow_quality"
        | "local_shadow_quality"
        | "mirror_quality"
        | "particle_quality"
        | "subsurface_scatter_quality"
        | "tessellation"
        | "volumetrics_quality"
        | "volumetrics_lighting_quality"
        | "water_quality"
        | "water_lighting_quality"
        | "water_simulation_quality"
        | "water_surface_wave_sim_quality"
        | "water_tessellation_quality"
        | "alpha_transmission"
        | "decal_quality"
        | "deepsurface_quality"
        | "fur_display_quality"
        | "hair_simulation_quality"
        | "pom_quality"
        | "shadow_alpha_shadow_quality"
        | "shadow_grass_shadows"
        | "shadow_soft_shadows"
        | "timecycle_quality" => "low",
        "shadow_alpha_tinted_shadows"
        | "shadow_long_shadows"
        | "shadow_particle_shadows"
        // Startup-only `When::Start` override kept off in the ultra-high-FPS profile.
        | "tree_tessellation_enabled"
        | "volumetrics_raymarch_resolution_unclamped"
        | "water_reflection_ssr"
        | "map_msaa" => "off",
        "vrs_enabled" => "on",
        "directional_screen_space_shadow_quality" | "world_height_shadow_quality" => "0",
        "ssro_sample_count" => "1",
        "decoration_resolution_shift" => "3",
        "lens_flares_screen_res_div_exponent" => "4",
        "water_reflection_res_x" => "256",
        "water_reflection_res_y" => "128",
        _ => return None,
    })
}

fn ultra_high_fps_test_env(s: &Setting) -> Option<(String, f64)> {
    if !ultra_high_fps_test_enabled() {
        return None;
    }
    let choice_text = ultra_high_fps_test_choice(s.key)?;
    s.choices
        .iter()
        .find(|c| c.text.eq_ignore_ascii_case(choice_text))
        .map(|c| (c.text.to_owned(), c.value))
}

fn max_setting_env(s: &Setting) -> Option<(String, f64)> {
    if !max_settings_enabled() {
        return None;
    }
    let choice_text = max_setting_choice(s.key)?;
    s.choices
        .iter()
        .find(|c| c.text.eq_ignore_ascii_case(choice_text))
        .map(|c| (c.text.to_owned(), c.value))
}

/// Gives the layer the value of one of its own options that takes effect
/// while the title runs (`None`: its default); nothing for the others.
fn ours(target: Target, value: Option<f64>) {
    use larp_gpu::reflex::{self, Mode};
    match target {
        Target::Reflex => reflex::set_optional(match value {
            Some(0.0) => Some(Mode::Off),
            Some(1.0) => Some(Mode::On),
            Some(2.0) => Some(Mode::Boost),
            _ => None,
        }),
        Target::AntiLag2 => larp_gpu::antilag::set(value == Some(1.0)),
        Target::FrameGeneration => {
            larp_gpu::dlssfg::ask(value.unwrap_or(0.0) as u32);
        }
        Target::Upscaler => larp_gpu::dlss::ask_upscaler(value.map(|v| v as u32)),
        Target::FsrVersion => larp_gpu::fsr::ask_version(match value.map(|v| v as u32) {
            Some(3) => larp_gpu::fsr::VersionChoice::Fsr3,
            Some(4) => larp_gpu::fsr::VersionChoice::Fsr4,
            Some(5) => larp_gpu::fsr::VersionChoice::Cyboman(larp_gpu::ffx::CybomanVariant::Exact),
            Some(6) => larp_gpu::fsr::VersionChoice::Cyboman(larp_gpu::ffx::CybomanVariant::LiteExact),
            _ => larp_gpu::fsr::VersionChoice::Auto,
        }),
        Target::UpscalerScale => larp_gpu::dlss::ask_scale(value.unwrap_or(0.5)),
        Target::Sharpening => larp_gpu::sharpen::ask(value.unwrap_or(0.0)),
        Target::Exposure => larp_gpu::planes::ask_exposure(value.unwrap_or(0.0)),
        Target::Hdr => {
            let on = value.is_some_and(|v| v >= 0.5);
            larp_gpu::hdr::ask_hdr(on);
            HDR_REFRESH.store(hdr_refresh_state_for(on), Ordering::Release);
        }
        Target::HdrPaperWhite => larp_gpu::hdr::ask_paper_white(value.map(|v| v as f32)),
        Target::HdrMinNits => larp_gpu::hdr::ask_min_nits(value.filter(|&v| v >= 0.0).map(|v| v as f32)),
        Target::HdrMaxNits => larp_gpu::hdr::ask_max_nits(value.unwrap_or(0.0) as f32),
        Target::HdrFullFrameNits => larp_gpu::hdr::ask_full_frame_nits(value.filter(|&v| v > 0.0).map(|v| v as f32)),
        Target::HdrTonemap { field } => larp_gpu::tonemap::ask(field, value),
        Target::HudPlacement => larp_gpu::hud_layout::ask_placement(value.unwrap_or(0.0)),
        Target::HudScale => larp_gpu::hud_layout::ask_scale(value.unwrap_or(1.0)),
        Target::FrameGenerator => larp_gpu::dlssfg::ask_generator(value.map(|v| v as u32)),
        Target::TextureDetail => larp_gpu::cardmem::ask_texture_drop(value.unwrap_or(0.0) as u32),
        Target::TextureCache => {
            let cap = match value {
                None => None,
                Some(v) if v < 0.0 => Some(u64::MAX),
                Some(v) => Some(v as u64),
            };
            larp_gpu::mips::set_kept_mips_cap(cap);
        }
        Target::RayTracing => {
            let next = value.map_or(2, |v| v as u8);
            if RT_MODE.swap(next, Ordering::Relaxed) != next {
                RT_DIRTY.store(true, Ordering::Release);
                QUEUED.store(true, Ordering::Release);
            }
        }
        Target::DistantRtShadows => larp_gpu::pipeline::set_distant_rt_shadows(value != Some(0.0)),
        Target::ReflectionResolution => FULL_REFLECTIONS.store(value == Some(1.0), Ordering::Relaxed),
        Target::FullSizeReflections => FULL_SIZE_REFLECTIONS.store(value.is_some_and(|v| v >= 0.5), Ordering::Relaxed),
        Target::Fsr4Int8 => larp_gpu::ffx::set_fsr4_int8(value == Some(1.0)),
        Target::RayReconstruction => {
            let backend = value.map(|v| larp_gpu::rr::Backend::from_code(v.round() as u8));
            larp_gpu::rr::ask_backend(backend);
        }
        Target::WrongGpuSr => larp_gpu::rr::wronggpu_sr::ask(value.map(|v| v >= 0.5)),
        Target::Graphics => {
            let next = value == Some(1.0);
            if GFX_ULTRA.swap(next, Ordering::Relaxed) != next {
                GFX_DIRTY.store(true, Ordering::Release);
                QUEUED.store(true, Ordering::Release);
            }
        }
        Target::KeyIcons => larp_game::prompts::hook::set_icons(value != Some(0.0)),
        Target::NvapiCvv => larp_gpu::nvapi::ask(value.is_some_and(|v| v >= 0.5)),
        Target::MfgUnlock => larp_gpu::mfg_unlock::set(value == Some(1.0)),
        Target::MfgUnlocker => larp_gpu::mfg_unlocker::start(value.map(|v| v == 1.0)),
        Target::FirstPerson => crate::firstperson::set(value == Some(1.0)),
        Target::Fov(view) => crate::fov::set(view, value.map(|v| v as f32)),
        Target::DrawScale => {}
        Target::CrowdDensity => crate::population::set_crowd(value.map(|v| v as f32)),
        Target::TrafficDensity => crate::population::set_traffic(value.map(|v| v as f32)),
        Target::ExitGame => crate::exitgame::set(value == Some(1.0)),
        Target::DsTriggerStrength => {
            crate::modules::gameinput::set_ds_trigger_strength(value.unwrap_or(100.0).round() as u8);
        }
        Target::FrameCap => {
            let text = match value {
                None => None,
                Some(v) if v < 0.0 => Some("auto".to_owned()),
                Some(v) if v == 0.0 => Some("off".to_owned()),
                Some(v) => Some(format!("{v:.0}")),
            };
            larp_gpu::framecap::ask_cap(text);
        }
        Target::FramePacing => larp_gpu::framecap::ask_smooth(value == Some(1.0)),
        Target::Monitor => larp_gpu::monitor::ask(value.unwrap_or(0.0) as u32),
        Target::Language => {
            const LANG_TAGS: [&str; 14] = [
                "en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW", "es", "pt-BR", "it", "ja", "ko",
                "ru", "vi",
            ];
            let tag = match value {
                Some(v) if v >= 0.0 => LANG_TAGS.get(v as usize).copied(),
                _ => None,
            };
            larp_core::i18n::set_language(tag);
        }
        Target::Field { .. } | Target::OutputSize { .. } => {}
    }
}

fn display_choice(target: Target, text: &str) -> String {
    if target == Target::Language {
        return larp_core::i18n::language_name(text).unwrap_or(text).to_owned();
    }
    let key = match text {
        "off" => Some("menu.choice.off"),
        "on" => Some("menu.choice.on"),
        "low" => Some("menu.choice.low"),
        "medium" => Some("menu.choice.medium"),
        "high" => Some("menu.choice.high"),
        "ultra" => Some("menu.choice.ultra"),
        "native" => Some("menu.choice.native"),
        "ultra quality" => Some("menu.choice.ultra_quality"),
        "quality" => Some("menu.choice.quality"),
        "balanced" => Some("menu.choice.balanced"),
        "performance" => Some("menu.choice.performance"),
        "ultra performance" => Some("menu.choice.ultra_performance"),
        "boost" => Some("menu.choice.boost"),
        "full" => Some("menu.choice.full"),
        "1 level down" => Some("menu.choice.1_level_down"),
        "2 levels down" => Some("menu.choice.2_levels_down"),
        "auto" => Some("menu.choice.auto"),
        "fsr3" => Some("menu.choice.fsr3"),
        "fsr4" => Some("menu.choice.fsr4"),
        "cyboman_exact" => Some("menu.choice.cyboman_exact"),
        "cyboman_lite_exact" => Some("menu.choice.cyboman_lite_exact"),
        _ => None,
    };
    key.map_or_else(|| text.to_owned(), |k| larp_core::i18n::text(k).to_owned())
}

/// How one of the layer's own options stands, where it can say: a line
/// for the menu, empty with nothing to say.
fn ours_status(target: Target) -> String {
    match target {
        Target::Reflex => larp_gpu::reflex::status(),
        Target::AntiLag2 => larp_gpu::antilag::status(),
        Target::FrameGeneration => larp_gpu::dlssfg::status(),
        Target::Upscaler | Target::UpscalerScale => larp_gpu::dlss::status(),
        Target::FsrVersion => {
            let mut base = larp_gpu::dlss::status();
            if let Some(problem) = larp_gpu::fsr::cyboman_status() {
                let note = larp_core::i18n::format("status.fsr_cyboman_unavailable", &[&problem]);
                if !base.contains(&note) {
                    if !base.is_empty() {
                        base.push(' ');
                    }
                    base.push_str(&note);
                }
            }
            base
        }
        Target::Sharpening => larp_gpu::sharpen::status(),
        Target::Exposure => larp_gpu::planes::exposure_status(),
        Target::Hdr | Target::HdrPaperWhite | Target::HdrMinNits | Target::HdrMaxNits | Target::HdrFullFrameNits => {
            larp_gpu::hdr::status()
        }
        Target::HdrTonemap { .. } => larp_gpu::tonemap::status(),
        Target::HudPlacement | Target::HudScale => String::new(),
        Target::FrameGenerator => larp_gpu::dlssfg::status(),
        Target::TextureDetail => larp_gpu::cardmem::texture_drop_status(),
        Target::TextureCache => String::new(),
        Target::NvapiCvv => larp_gpu::nvapi::status(),
        Target::RayReconstruction => larp_gpu::rr::status(),
        Target::WrongGpuSr => larp_gpu::rr::wronggpu_sr::status(),
        Target::MfgUnlock => larp_gpu::mfg_unlock::status(),
        Target::MfgUnlocker => larp_gpu::mfg_unlocker::status(),
        Target::FullSizeReflections => full_size_reflections_status(),
        Target::CrowdDensity => crate::population::crowd_status(),
        Target::TrafficDensity => crate::population::traffic_status(),
        Target::RayTracing => {
            if RT_MODE.load(Ordering::Relaxed) != 2 {
                "takes effect at the next start".to_owned()
            } else {
                String::new()
            }
        }
        Target::Language
        | Target::FirstPerson
        | Target::Fov(_)
        | Target::DrawScale
        | Target::ExitGame
        | Target::DsTriggerStrength
        | Target::FrameCap
        | Target::FramePacing
        | Target::Monitor
        | Target::DistantRtShadows
        | Target::ReflectionResolution
        | Target::Fsr4Int8
        | Target::Graphics
        | Target::KeyIcons
        | Target::Field { .. }
        | Target::OutputSize { .. } => String::new(),
    }
}

pub use extra::{
    RAW_REFLECTIONS_MIN_VRAM_BYTES, raw_reflections_active, raw_reflections_vram_ok, set_by_menu,
    shader_heap_is,
};

/// Cached `raw_reflections` menu choice (`menu_style.ini`, default `false` = off; opt-in
/// via F10 or `LARP_RR_RAW=1` — stock spatial filter + DLSS-RR avoids BNT-204/205 floor sparkle).
static RAW_REFLECTIONS: AtomicBool = AtomicBool::new(false);

/// Whether `raw_reflections` is enabled in the settings menu (default `false`).
pub fn raw_reflections() -> bool {
    RAW_REFLECTIONS.load(Ordering::Relaxed)
}

/// Syncs `raw_reflections` from `menu_style.ini` beside `settings`.
pub fn sync_raw_reflections(settings: &Path) -> bool {
    let on = matches!(
        menu_value(settings, "raw_reflections")
            .as_deref()
            .map(str::trim)
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("1" | "on" | "true" | "yes")
    );
    RAW_REFLECTIONS.store(on, Ordering::Relaxed);
    on
}

static MENU_BASE_PATH: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Resolves the effective `settings.ini` path from `LARP_SETTINGS_PATH` (when set
/// and valid) so managed launcher presets can isolate `settings.ini` per preset
/// while keeping `menu_style.ini`, `native-input/`, and `padcfg` in the shared
/// title directory.
pub fn resolve_settings_path(default_path: &Path, env_override: Option<&str>) -> PathBuf {
    let Some(raw) = env_override
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.contains('\0'))
    else {
        return default_path.to_path_buf();
    };
    PathBuf::from(raw)
}

pub fn effective_settings_path(default_path: &Path) -> PathBuf {
    let raw = std::env::var("LARP_SETTINGS_PATH").ok();
    resolve_settings_path(default_path, raw.as_deref())
}

/// Shared `window_geom.ini` path beside `menu_style.ini`, or `None` before
/// `settings::load` initializes the title settings directory.
pub fn window_geom_path() -> Option<PathBuf> {
    if let Some(base) = MENU_BASE_PATH.get() {
        return Some(base.with_file_name("window_geom.ini"));
    }
    let guard = state();
    guard
        .as_ref()
        .map(|s| menu_path(&s.path).with_file_name("window_geom.ini"))
}

/// Syncs the F10 `display_mode` row and requests an immediate repaint when
/// `Alt+Enter` toggles borderless mode live (`NS3-7.2`).
pub fn on_display_mode_changed(borderless: bool) {
    let value = if borderless { "borderless" } else { "windowed" };
    let mut guard = state();
    if let Some(s) = guard.as_mut() {
        menu::set_value(s, "display_mode", Some(value));
        s.sync.record("display_mode", value);
    }
    drop(guard);
    look::force_refresh();
}

/// Routes mouse, wheel, `Ctrl+F`, `Esc`, and search-bar character window
/// messages to the painted F10 menu when open (`NS3-7.2`).
pub fn handle_menu_window_message(
    hwnd: *mut std::ffi::c_void,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    if !is_open() {
        return false;
    }
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_CHAR: u32 = 0x0102;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const VK_CONTROL: i32 = 0x11;
    const VK_ESCAPE: usize = 0x1B;
    const VK_F: usize = 0x46;

    match message {
        WM_KEYDOWN => {
            if wparam == VK_F {
                // SAFETY: reads synchronous modifier state for the current thread.
                let ctrl = unsafe {
                    (windows_sys::Win32::UI::Input::KeyboardAndMouse::GetKeyState(VK_CONTROL)
                        as u16)
                        & 0x8000
                        != 0
                };
                if ctrl {
                    return look::toggle_search();
                }
            } else if wparam == VK_ESCAPE && look::search_active() {
                return look::clear_search();
            }
            false
        }
        WM_CHAR => {
            if !look::search_active() {
                return false;
            }
            let Some(ch) = char::from_u32(wparam as u32) else {
                return false;
            };
            // Swallow Ctrl+F ACK control byte without mutating query.
            if ch == '\u{0006}' {
                return true;
            }
            look::handle_search_char(ch)
        }
        WM_MOUSEWHEEL => {
            let delta = ((wparam >> 16) & 0xFFFF) as u16 as i16;
            look::on_mouse_wheel(delta)
        }
        WM_LBUTTONDOWN | WM_MOUSEMOVE | WM_LBUTTONUP => {
            if hwnd.is_null() {
                return false;
            }
            let mut rc = windows_sys::Win32::Foundation::RECT::default();
            // SAFETY: queries client bounds for the live presentation window.
            if unsafe {
                windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect(hwnd, &mut rc)
            } == 0
            {
                return false;
            }
            let w = rc.right.saturating_sub(rc.left);
            let h = rc.bottom.saturating_sub(rc.top);
            if w <= 0 || h <= 0 {
                return false;
            }
            let x = (lparam & 0xFFFF) as u16 as i16 as f32;
            let y = ((lparam >> 16) & 0xFFFF) as u16 as i16 as f32;
            match message {
                WM_LBUTTONDOWN => look::on_mouse_down(x, y, w as u32, h as u32),
                WM_MOUSEMOVE => look::on_mouse_move(x, y, w as u32, h as u32),
                _ => look::on_mouse_up(x, y, w as u32, h as u32),
            }
        }
        _ => false,
    }
}

/// The menu's own file beside the shared title settings directory (`menu::menu_file`).
fn menu_path(settings: &Path) -> PathBuf {
    MENU_BASE_PATH
        .get()
        .map(PathBuf::as_path)
        .unwrap_or(settings)
        .with_file_name("menu_style.ini")
}

/// The menu's own file as key and value.
fn menu_values(settings: &Path) -> std::collections::BTreeMap<String, String> {
    let text = std::fs::read_to_string(menu_path(settings)).unwrap_or_default();
    text.lines()
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            Some((k.trim().to_owned(), v.trim().to_owned()))
        })
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .collect()
}

/// A value of the menu's own file beside `settings`.
pub fn menu_value(settings: &Path, key: &str) -> Option<String> {
    menu_values(settings).remove(key)
}

/// The console chosen in the settings menu for the next start: true for
/// Series S, false for Series X, none if not chosen.
pub fn chosen_console(settings: &Path) -> Option<bool> {
    match menu_value(settings, "console")?.as_str() {
        "series-s" => Some(true),
        "series-x" => Some(false),
        _ => None,
    }
}

static CONSOLE_FROM_COMMAND_LINE: AtomicBool = AtomicBool::new(false);

/// Whether the command line chose the console (the menu's choice is then
/// not used).
pub fn console_from_command_line(given: bool) {
    CONSOLE_FROM_COMMAND_LINE.store(given, Ordering::Relaxed);
}

/// Writes the file's text, through an exclusive staged file put in its place.
fn save(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    save_ini_with(path, text, |temp, dest| std::fs::rename(temp, dest))
}

/// Publishes a complete INI file through a per-writer exclusive temp file
/// (`create_new`), retrying brief Windows sharing/access locks on publication
/// (`02-larpcity bdb142d2`).
pub(crate) fn save_ini_with(
    path: &Path,
    text: &str,
    mut publish: impl FnMut(&Path, &Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::io::{ErrorKind, Write};

    let mut attempt = 0u64;
    let (temp, mut file) = loop {
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".{}.{attempt}.new", std::process::id()));
        let temp = PathBuf::from(name);
        match std::fs::File::create_new(&temp) {
            Ok(file) => break (temp, file),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => attempt += 1,
            Err(error) => return Err(error),
        }
    };
    // Flush data + metadata before rename so a BSOD/power cut cannot leave a NUL-filled INI (`A-24`).
    let written = file.write_all(text.as_bytes()).and_then(|()| file.sync_all());
    drop(file);
    let result = written.and_then(|()| {
        // Bound retry latency on the input path while tolerating transient AV/indexer locks.
        const RETRY_MS: [u64; 3] = [1, 2, 4];
        let mut delays = RETRY_MS.into_iter();
        loop {
            let Err(error) = publish(&temp, path) else { return Ok(()) };
            if !cfg!(windows) || !matches!(error.raw_os_error(), Some(5 | 32 | 33)) {
                return Err(error);
            }
            let Some(delay) = delays.next() else { return Err(error) };
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
    });
    if result.is_err() || !cfg!(windows) {
        let _ = std::fs::remove_file(temp);
    }
    result
}

/// Reads the settings file at `path`, writing it with its defaults first
/// if there is none, and says in the log what it changes. Call before the
/// title runs.
/// Returns the explicitly requested output resolution `(width, height)` from
/// `LARP_RESOLUTION` or `settings.ini`, or `None` when left at default.
pub fn requested_resolution() -> Option<(u32, u32)> {
    let guard = state();
    let s = guard.as_ref()?;
    for o in &s.opts {
        if matches!(o.def.target, Target::OutputSize { .. }) {
            let val = o
                .env
                .as_ref()
                .map(|(_, v)| *v)
                .or_else(|| o.running.map(|i| o.def.choices[i].value));
            if let Some(v) = val {
                return Some(size_of(v));
            }
        }
    }
    None
}

/// Whether hardware ray tracing is expected to stay active based on the live
/// user preset and detected adapter capability (`false` on no-RT GPUs or
/// `LARP_RAY_TRACING=0`).
pub fn rt_expected_active() -> bool {
    effective_rt_mode(RT_MODE.load(Ordering::Relaxed), larp_gpu::hw_rt_expected_off()) != 0
}

/// Whether a Low graphics preset (`LARP_GRAPHICS=low`, `LARP_ULTRA_HIGH_FPS_TEST=1`,
/// or `graphics_quality_preset = 0`) is active at startup.
pub fn low_preset() -> bool {
    if ultra_high_fps_test_enabled() {
        return true;
    }
    if std::env::var("LARP_GRAPHICS")
        .ok()
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("low"))
    {
        return true;
    }
    let guard = state();
    let Some(s) = guard.as_ref() else {
        return false;
    };
    s.opts.iter().any(|o| {
        o.def.key == "graphics_quality_preset"
            && o.env
                .as_ref()
                .map(|(_, v)| *v)
                .or_else(|| o.running.map(|i| o.def.choices[i].value))
                .is_some_and(|v| v < 0.5)
    })
}

pub fn load(default_path: PathBuf) {
    let path = effective_settings_path(&default_path);
    if path != default_path {
        let _ = MENU_BASE_PATH.set(default_path.clone());
        println!(
            "settings       isolated settings file: {} (menu_style.ini shared in {})",
            path.display(),
            default_path.parent().unwrap_or(&default_path).display()
        );
    }
    sync_raw_reflections(&path);
    // False when the file is there but did not read: the menu then writes nothing over it.
    let mut writable = true;
    let text = match std::fs::read(&path) {
        Ok(bytes) => {
            let (text, exact) = file::decode(&bytes);
            if !exact {
                tracing::warn!(
                    "settings: {} is not UTF-8 or UTF-16; read with its other characters replaced",
                    path.display()
                );
            }
            text
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let text = file::default_text();
            match save(&path, &text) {
                Ok(()) => println!(
                    "settings       {} written with its defaults",
                    path.display()
                ),
                Err(e) => tracing::warn!(
                    "settings: {} not written ({e}), the defaults are used",
                    path.display()
                ),
            }
            text
        }
        Err(e) => {
            tracing::warn!(
                "settings: {} not read ({e}), the defaults are used and the menu does not write it",
                path.display()
            );
            writable = false;
            String::new()
        }
    };
    let file = file::File::parse(&text);
    let sync_log = sync::SyncLog::new(&default_path, sync::enabled());
    let mut from_direct_env = Vec::with_capacity(SETTINGS.len());
    let mut opts: Vec<Opt> = SETTINGS
        .iter()
        .map(|def| {
            let direct = env(def);
            from_direct_env.push(direct.is_some());
            Opt {
                def,
                wanted: None,
                running: None,
                queued: None,
                title: None,
                env: direct
                    .or_else(|| max_setting_env(def))
                    .or_else(|| ultra_high_fps_test_env(def)),
                staged: false,
            }
        })
        .collect();
    for line in file.strays() {
        tracing::warn!(
            "settings: {} line {line}: not a `key = value` line, ignored",
            path.display()
        );
    }
    let mut heat_haze_wanted: Option<bool> = None;
    let mut heat_haze_env = parse_heat_haze_env(std::env::var("LARP_HEAT_HAZE").ok().as_deref());
    for e in file.entries() {
        if e.key == "heat_haze" {
            match parse_heat_haze_ini(e.value) {
                Some(pick) => heat_haze_wanted = pick,
                None => tracing::warn!(
                    "settings: {} line {}: `{}` is not a value of heat_haze (default, off, on), ignored",
                    path.display(),
                    e.line,
                    e.value
                ),
            }
            continue;
        }
        let Some(o) = opts.iter_mut().find(|o| o.def.key == e.key) else {
            tracing::warn!(
                "settings: {} line {}: unknown key `{}`, ignored",
                path.display(),
                e.line,
                e.key
            );
            continue;
        };
        match parse(o.def, e.value) {
            Some(pick) => o.wanted = pick,
            None => tracing::warn!(
                "settings: {} line {}: `{}` is not a value of {} ({}), ignored",
                path.display(),
                e.line,
                e.value,
                e.key,
                file::values(o.def)
            ),
        }
    }
    if sync_log.active()
        && let Some(env_val) = heat_haze_env.take()
    {
        heat_haze_wanted = Some(env_val);
    }
    let heat_haze_running = heat_haze_env.unwrap_or_else(|| heat_haze_wanted.unwrap_or(true));
    larp_gpu::ask_heat_haze(heat_haze_running);
    let mut fg_requested = 0u32;
    let mut upscaler_choice: Option<u32> = None;
    for (o, direct_env) in opts.iter_mut().zip(from_direct_env.into_iter()) {
        // When two-way Launcher <-> F10 sync is active (`LARP_LAUNCHER_SYNC=1`),
        // launcher-passed env vars seed the option cleanly without locking it read-only in F10.
        // Derived preset env values (`max_setting_env` / `ultra_high_fps_test_env`) do NOT set
        // the underlying process var (so e.g. `texture_cache` stays live-editable) and yield to
        // explicit overrides written into `settings.ini` (e.g. a custom preset forked from max).
        let is_locked_boot_env = direct_env
            && matches!(
                o.def.env,
                Some(
                    "LARP_KEPT_MIPS_MB"
                        | "LARP_FRAME_CAP"
                        | "LARP_FRAME_PACING"
                        | "LARP_MONITOR"
                        | "LARP_STRETCH"
                )
            );
        if sync_log.active()
            && !is_locked_boot_env
            && let Some((ref text, val)) = o.env
        {
            if direct_env || o.wanted.is_none() {
                if let Some(pick) = parse(o.def, text).or_else(|| {
                    o.def
                        .choices
                        .iter()
                        .position(|c| (c.value - val).abs() < 1e-4)
                        .map(Some)
                }) {
                    o.wanted = pick;
                }
            }
            o.env = None;
        }
        o.running = o.wanted;
        if o.def.target != Target::Language || o.written().is_some() {
            let written = o.written();
            match o.def.target {
                Target::FrameGeneration => fg_requested = written.unwrap_or(0.0) as u32,
                Target::Upscaler => upscaler_choice = written.map(|v| v as u32),
                _ => {}
            }
            ours(o.def.target, written);
        }
    }
    if fg_requested > 0 && upscaler_choice == Some(larp_gpu::dlss::OWN) {
        tracing::warn!(
            frame_generation = format!("{}x", fg_requested + 1),
            "settings: frame generation is set while upscaler=off; DLSS/FSR/MVFG frame generation requires an active upscaler (depth + motion-vector inputs) and will remain paused until an upscaler is enabled"
        );
    }
    // `W23D-5(d)` made the 16x16 (`4,608 B`) reflection cache unconditional on every host,
    // so toggling `host_ultra_gi_reflections` here would only churn `created-rules.idx`
    // and disable `emit/replay.rs` fast-path for `full` / `ultra` / `full_size_reflections`.
    let mut set: Vec<String> = opts
        .iter()
        .filter(|o| o.wanted.is_some())
        .map(|o| format!("{}={}", o.def.key, o.text(o.wanted)))
        .collect();
    if let Some(kept) = heat_haze_wanted {
        set.push(format!("heat_haze={}", if kept { "on" } else { "off" }));
    }
    let mut fixed: Vec<String> = opts
        .iter()
        .filter_map(|o| {
            o.env
                .as_ref()
                .map(|(t, _)| {
                    let src = o.def.env.unwrap_or_else(|| {
                        if max_settings_enabled() {
                            "LARP_MAX_SETTINGS"
                        } else {
                            "LARP_ULTRA_HIGH_FPS_TEST"
                        }
                    });
                    format!("{}={t} ({src})", o.def.key)
                })
        })
        .collect();
    if let Some(kept) = heat_haze_env {
        fixed.push(format!("heat_haze={} (LARP_HEAT_HAZE)", if kept { "on" } else { "off" }));
    }
    println!(
        "settings       {}: {}{}",
        path.display(),
        if set.is_empty() {
            "every option at default (the title's own values)".to_owned()
        } else {
            format!(
                "{} of {} options set: {}",
                set.len(),
                opts.len(),
                set.join(", ")
            )
        },
        if fixed.is_empty() {
            String::new()
        } else {
            format!("; fixed by the environment: {}", fixed.join(", "))
        }
    );
    for o in opts.iter().filter(|o| matches!(o.def.target, Target::OutputSize { .. })) {
        if let Some(value) = o.written() {
            let (width, height) = size_of(value);
            larp_gpu::set_present_size(width, height);
            larp_gpu::overlay::perf::set_game_resolution(width, height);
            maybe_warn_max_settings_low_vram(width, height);
        }
        let given = match (&o.env, o.running) {
            (Some((_, v)), _) => format!("{} from {}", o.number(*v), o.def.env.unwrap_or_default()),
            (None, Some(i)) => format!("{} from {}", o.def.choices[i].text, path.display()),
            (None, None) => "the title's own, its saved setting".to_owned(),
        };
        println!("resolution     the title's output size this run: {given}");
    }
    HDR_REFRESH.store(
        if larp_gpu::hdr::hdr_enabled() {
            HDR_REFRESH_ARMED
        } else {
            HDR_REFRESH_DONE
        },
        Ordering::Release,
    );
    *state() = Some(State {
        path,
        file,
        writable,
        opts,
        menu: menu::Menu::default(),
        manager: None,
        live: false,
        applied: None,
        sync: sync_log,
        heat_haze_wanted,
        heat_haze_running,
        heat_haze_env,
    });
}

/// The title's settings manager is hooked: its apply always, its update's
/// condition if `live` (else every change waits for the next start).
pub fn hooked(manager: &'static SettingsManager, live: bool) {
    if let Some(s) = state().as_mut() {
        s.manager = Some(manager);
        s.live = live;
    }
    #[cfg(feature = "diagnostics")]
    if live {
        let _ = count::TABLE.set(manager);
        larp_gpu::on_report(count::report);
    }
}

/// Diagnostics: what the hooks of the manager's update and of its condition
/// saw since the last report, so a run's log says whether a change made in
/// the menu was given, held by a flag of the manager ([`asking`] gives
/// nothing while either is set), and committed by an update.
#[cfg(feature = "diagnostics")]
mod count {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use larp_game::hooks::SettingsManager;

    /// The manager's offsets, read at every entry without the state's lock.
    pub(super) static TABLE: OnceLock<&'static SettingsManager> = OnceLock::new();
    /// Updates entered, and times the update's condition was asked.
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static ASKED: AtomicU64 = AtomicU64::new(0);
    /// Of them, with the pending flag set and with the restart flag set at
    /// entry, whether or not a change of ours waited.
    static PENDING: AtomicU64 = AtomicU64::new(0);
    static RESTART: AtomicU64 = AtomicU64::new(0);
    /// Of them, with a change of ours waiting, and of those held by a flag.
    static WAITING: AtomicU64 = AtomicU64::new(0);
    static HELD: AtomicU64 = AtomicU64::new(0);
    /// Sets of ours given, and of those the title took as no change.
    static GIVEN: AtomicU64 = AtomicU64::new(0);
    static UNCHANGED: AtomicU64 = AtomicU64::new(0);

    /// At the update's entry.
    ///
    /// # Safety
    /// As [`super::updating`].
    pub(super) unsafe fn entered(manager: usize) {
        CALLS.fetch_add(1, Relaxed);
        let Some(m) = TABLE.get() else { return };
        // SAFETY: the manager's flag bytes (the caller; offsets of the table).
        let (pending, restart) = unsafe {
            (
                ((manager + m.pending_flag_at) as *const u8).read() != 0,
                ((manager + m.restart_flag_at) as *const u8).read() != 0,
            )
        };
        PENDING.fetch_add(u64::from(pending), Relaxed);
        RESTART.fetch_add(u64::from(restart), Relaxed);
    }

    pub(super) fn asked() {
        ASKED.fetch_add(1, Relaxed);
    }

    pub(super) fn waiting() {
        WAITING.fetch_add(1, Relaxed);
    }

    pub(super) fn held() {
        HELD.fetch_add(1, Relaxed);
    }

    pub(super) fn given(changed: bool) {
        GIVEN.fetch_add(1, Relaxed);
        UNCHANGED.fetch_add(u64::from(!changed), Relaxed);
    }

    /// The report's line: when the update ran or a change of ours waits.
    pub(super) fn report() {
        let take = |c: &AtomicU64| c.swap(0, Relaxed);
        let (calls, asked) = (take(&CALLS), take(&ASKED));
        let (pending, restart) = (take(&PENDING), take(&RESTART));
        let (waiting, held) = (take(&WAITING), take(&HELD));
        let (given, unchanged) = (take(&GIVEN), take(&UNCHANGED));
        let queued = super::QUEUED.load(Relaxed);
        if calls == 0 && given == 0 && !queued {
            return;
        }
        tracing::debug!(
            "settings manager's update since the last report: {calls} calls, at entry the pending flag set in \
             {pending} and the restart flag in {restart}; its condition asked {asked} times, {waiting} with a \
             change of ours waiting, {held} of them held by a flag; {given} sets given ({unchanged} taken as no \
             change); a change of ours waiting now: {}",
            if queued { "yes" } else { "no" }
        );
    }
}

/// Reads a field of a settings block.
///
/// # Safety
/// `block` must be a settings block of [`BLOCK_SIZE`] bytes.
unsafe fn read(block: *const u8, at: usize, kind: Kind) -> f64 {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => f64::from(p.read()),
            Kind::U32 => f64::from(p.cast::<u32>().read_unaligned()),
            Kind::I32 => f64::from(p.cast::<i32>().read_unaligned()),
            Kind::F32 => f64::from(p.cast::<f32>().read_unaligned()),
        }
    }
}

/// Writes a field of a settings block.
///
/// # Safety
/// As [`read`], and the block writable.
unsafe fn write(block: *mut u8, at: usize, kind: Kind, v: f64) {
    let v = larp_game::settings::clamp_field_value(at, kind, v);
    // Note: `internal_sharpen` (`+0x5B0`) is written directly to the `0x6F8` settings block;
    // mirroring to raw global `0x0AB4_6804` is intentionally omitted until its storage width is verified.
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => p.write(u8::from(v != 0.0)),
            Kind::U32 => p.cast::<u32>().write_unaligned(v as u32),
            Kind::I32 => p.cast::<i32>().write_unaligned(v as i32),
            Kind::F32 => p.cast::<f32>().write_unaligned(v as f32),
        }
    }
}

/// The value an option has in a settings block; `None` for one of the
/// layer's own options.
///
/// # Safety
/// As [`read`].
unsafe fn get(block: *const u8, target: Target) -> Option<f64> {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => Some(read(block, at, kind)),
            Target::OutputSize { width_at, height_at } => Some(size(
                read(block, width_at, Kind::U32) as u32,
                read(block, height_at, Kind::U32) as u32,
            )),
            Target::UpscalerScale
            | Target::Reflex
            | Target::AntiLag2
            | Target::Upscaler
            | Target::FsrVersion
            | Target::Sharpening
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::Hdr
            | Target::HdrPaperWhite
            | Target::HdrMinNits
            | Target::HdrMaxNits
            | Target::HdrFullFrameNits
            | Target::HdrTonemap { .. }
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::TextureCache
            | Target::RayTracing
            | Target::DistantRtShadows
            | Target::ReflectionResolution
            | Target::FullSizeReflections
            | Target::Fsr4Int8
            | Target::RayReconstruction
            | Target::WrongGpuSr
            | Target::Graphics
            | Target::KeyIcons
            | Target::NvapiCvv
            | Target::MfgUnlock
            | Target::MfgUnlocker
            | Target::FirstPerson
            | Target::Fov(_)
            | Target::DrawScale
            | Target::CrowdDensity
            | Target::TrafficDensity
            | Target::ExitGame
            | Target::DsTriggerStrength
            | Target::FrameCap
            | Target::FramePacing
            | Target::Monitor
            | Target::Language => None,
        }
    }
}

static FORCE_TWO_PLANE_UI_4K: AtomicBool = AtomicBool::new(false);
static LIVE_OUTPUT_HOOK_READY: AtomicBool = AtomicBool::new(false);
static LAST_APPLIED_OUTPUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIVE_OUTPUT_HOOKS: std::sync::OnceLock<(fn(u32, u32), fn(u32, u32))> = std::sync::OnceLock::new();

/// Registers the build-specific hooks that resize the title's UI pool / output
/// override cave before and after a live `resolution` frame reset.
pub fn set_live_output_hooks(prepare: fn(u32, u32), applied: fn(u32, u32)) {
    let _ = LIVE_OUTPUT_HOOKS.set((prepare, applied));
    LIVE_OUTPUT_HOOK_READY.store(true, Ordering::Release);
}

fn note_applied_output(width: u32, height: u32, first: bool) {
    if width == 0 || height == 0 {
        return;
    }
    let packed = u64::from(width) | (u64::from(height) << 32);
    let prev = LAST_APPLIED_OUTPUT.swap(packed, Ordering::AcqRel);
    larp_gpu::overlay::perf::set_game_resolution(width, height);
    if !first && prev != packed {
        if let Some((_, applied)) = LIVE_OUTPUT_HOOKS.get() {
            applied(width, height);
        }
        larp_gpu::set_present_size(width, height);
        larp_gpu::dlss::render_pools_ready(width, height);
        tracing::info!(width, height, "resolution: applied live output size change");
    }
}

/// Records that the 128 MiB 2-plane UI pool and `SETTINGS_CAVE` (`+0x638 = 1`)
/// are installed for `3840x2160`, so `put(Target::OutputSize)` keeps `+0x638 = 1`
/// instead of resetting it to `0` (`GH #78/#83` RX 6700 XT 1-plane `0x887A0006`).
pub fn set_force_two_plane_ui_4k(on: bool) {
    FORCE_TWO_PLANE_UI_4K.store(on, Ordering::Release);
}

fn output_size_two_plane_flag((w, h): (u32, u32), force_4k: bool) -> bool {
    (w, h) != (3840, 2160) || force_4k
}

/// Puts an option's value into a settings block; nothing for one of the
/// layer's own options.
///
/// # Safety
/// As [`write`].
unsafe fn put(block: *mut u8, target: Target, v: f64) {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => write(block, at, kind, v),
            Target::OutputSize { width_at, height_at } => {
                let (w, h) = size_of(v);
                if w > 0 && h > 0 {
                    larp_gpu::overlay::perf::set_game_resolution(w, h);
                }
                write(block, width_at, Kind::U32, f64::from(w));
                write(block, height_at, Kind::U32, f64::from(h));
                // When rendering below 4K (e.g. 2560x1440 or 1920x1080), enable
                // the title's legacy 4K UI layout flag (+0x638) and size (+0x63C/+0x640) so
                // HUD/menus scale properly and match the patched UI memory pool (Issues #7, #14).
                // At 4K explicitly turn the separate UI plane off so Series S at 4K matches the
                // 64 MiB two-buffer pool instead of asserting at +0x247AF2D, unless the 128 MiB
                // 2-plane UI pool + cave were installed for Series X 4K (HDR/FG/Warp/AMD >=3840px).
                if !output_size_two_plane_flag((w, h), FORCE_TWO_PLANE_UI_4K.load(Ordering::Acquire)) {
                    write(block, 0x638, Kind::Bool, 0.0);
                } else {
                    write(block, 0x638, Kind::Bool, 1.0);
                    let legacy = if std::env::var("LARP_EXPERIMENTAL_VIRTUAL_HUD").as_deref() == Ok("1") {
                        larp_gpu::hud_layout::active_virtual_size()
                            .or_else(|| larp_gpu::hud_layout::selected_virtual_size((w, h)))
                            .unwrap_or((3840, 2160))
                    } else {
                        (3840, 2160)
                    };
                    write(block, 0x63C, Kind::U32, f64::from(legacy.0));
                    write(block, 0x640, Kind::U32, f64::from(legacy.1));
                }
            }
            Target::UpscalerScale
            | Target::Reflex
            | Target::AntiLag2
            | Target::Upscaler
            | Target::FsrVersion
            | Target::Sharpening
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::Hdr
            | Target::HdrPaperWhite
            | Target::HdrMinNits
            | Target::HdrMaxNits
            | Target::HdrFullFrameNits
            | Target::HdrTonemap { .. }
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::TextureCache
            | Target::RayTracing
            | Target::DistantRtShadows
            | Target::ReflectionResolution
            | Target::FullSizeReflections
            | Target::Fsr4Int8
            | Target::RayReconstruction
            | Target::WrongGpuSr
            | Target::Graphics
            | Target::KeyIcons
            | Target::NvapiCvv
            | Target::MfgUnlock
            | Target::MfgUnlocker
            | Target::FirstPerson
            | Target::Fov(_)
            | Target::DrawScale
            | Target::CrowdDensity
            | Target::TrafficDensity
            | Target::ExitGame
            | Target::DsTriggerStrength
            | Target::FrameCap
            | Target::FramePacing
            | Target::Monitor
            | Target::Language => {}
        }
    }
}

/// At the entry of `frame_settings_mgr_apply(manager, block, flag)`: our
/// values into `block`, which the title is about to make current; the
/// title's own values read from it first where ours are not in it.
///
/// # Safety
/// `block` must be the title's settings block, [`BLOCK_SIZE`] bytes,
/// writable, and not read by another thread meanwhile.
/// Default ON to preserve camera jitter for DLSS, FSR, DittoSR, and temporal shadow/alpha
/// accumulation (matching `larp-more-better` v0.8.0 / `vodka` v0.9.0-rc.2).
/// Set `LARP_KEEP_GAME_TAA=0` (`false`/`off`/`no`) to restore the legacy `taa = 0` bypass.
fn parse_keep_game_taa(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

fn keep_game_taa() -> bool {
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| parse_keep_game_taa(std::env::var("LARP_KEEP_GAME_TAA").ok().as_deref()))
}

fn effective_block_value(
    key: &str,
    explicit: Option<f64>,
    external_upscaler_active: bool,
    keep_taa: bool,
) -> Option<f64> {
    if key == "tree_tessellation_enabled" && explicit.is_none() {
        static NOTE: std::sync::Once = std::sync::Once::new();
        NOTE.call_once(|| {
            println!(
                "settings       tree_tessellation_enabled defaulted to off (set tree_tessellation_enabled = on in settings.ini or F10 and restart to enable)"
            );
        });
        return Some(0.0);
    }
    if explicit.is_some() {
        return explicit;
    }
    if key == "taa" && external_upscaler_active && !keep_taa {
        return Some(0.0);
    }
    None
}

// The settings manager and the world have separate copies of object
// distance. Record the final f32s, including per-field overrides and floors.
#[derive(Clone, Copy, Debug, PartialEq)]
struct AppliedDraw {
    lod_scale: f32,
    grass_lod: f32,
    small_cull_threshold: f32,
}

impl AppliedDraw {
    /// # Safety
    /// A readable settings block of BLOCK_SIZE bytes.
    unsafe fn read(block: *const u8) -> Self {
        let field = |key: &str| {
            let def = SETTINGS.iter().find(|s| s.key == key).expect("draw field");
            // SAFETY: the caller's block and a field from the settings table.
            unsafe { get(block, def.target).expect("draw field in block") as f32 }
        };
        Self {
            lod_scale: field("lod_scale"),
            grass_lod: field("grass_lod"),
            small_cull_threshold: field("small_cull_threshold"),
        }
    }

    fn restore(self, opts: &[Opt], world: &mut f32) {
        // Releasing an override can leave the block byte-identical. Check
        // ownership now, even when that edit never triggered another apply.
        let owned = opts.iter().any(|o| {
            matches!(o.def.key, "draw_scale" | "lod_scale") && o.written().is_some()
        });
        if owned && *world == 1.0 && self.lod_scale != *world
            && self.lod_scale > 0.0 && self.lod_scale <= 4.0
        {
            *world = self.lod_scale;
        }
    }
}

static CHECK_DRAW: AtomicBool = AtomicBool::new(false);

/// The title just initialized its world LOD independently of the settings
/// manager. A second set of the same block would be discarded as unchanged.
///
/// # Safety
/// `world` is the first float owned exclusively by this initializer.
pub unsafe fn lod_initialized(world: *mut f32) {
    if world.is_null() {
        return;
    }
    let guard = state();
    let Some(s) = guard.as_ref() else { return };
    // SAFETY: the caller owns this float until the initializer returns.
    let world = unsafe { &mut *world };
    let before = *world;
    if let Some(draw) = s.applied {
        draw.restore(&s.opts, world);
    }
    tracing::info!("settings: LOD init world_lod={before} -> {world}, last apply={:?}", s.applied);
    CHECK_DRAW.store(true, Ordering::Release);
}

fn is_draw_scale_controlled(key: &str) -> bool {
    matches!(key, "lod_scale" | "grass_lod" | "small_cull_threshold")
}

fn draw_scale_value(opts: &[Opt]) -> Option<f64> {
    if std::env::var_os("LARP_BENCH").is_some_and(|v| !v.is_empty())
        && std::env::var_os("LARP_DRAW_SCALE").is_none_or(|v| v.is_empty())
    {
        return None;
    }
    opts.iter()
        .find(|o| o.def.target == Target::DrawScale)
        .and_then(Opt::written)
}

/// Scales un-overridden draw-distance fields (`lod_scale`, `grass_lod`, and inverse
/// `small_cull_threshold` for `< 1.0`) from their captured base `o.title`, or restores
/// `o.title` when `scale` is `None` (`larpcity` #2563 / `vodka`).
///
/// # Safety
/// `block` must be a writable settings block of [`BLOCK_SIZE`] bytes.
unsafe fn apply_draw_scale(block: *mut u8, opts: &[Opt], scale: Option<f64>) {
    for o in opts {
        if !is_draw_scale_controlled(o.def.key) || o.written().is_some() {
            continue;
        }
        let Some(base) = o.title else {
            continue;
        };
        let val = match scale {
            None => base,
            Some(s) => match o.def.key {
                "lod_scale" => {
                    if base > 0.0 {
                        (base * s).clamp(0.15, 4.0)
                    } else {
                        base
                    }
                }
                "grass_lod" => {
                    if base > 0.0 {
                        (base * s).clamp(0.10, 4.0)
                    } else {
                        base
                    }
                }
                "small_cull_threshold" => {
                    if s < 1.0 {
                        if base > 0.0 {
                            (base / s).min(4.0)
                        } else {
                            ((1.0 - s) * 2.5).clamp(0.0, 4.0)
                        }
                    } else {
                        base
                    }
                }
                _ => base,
            },
        };
        // SAFETY: `o.def.target` is a valid `Target::Field` within `BLOCK_SIZE` bytes of `block`.
        unsafe { put(block, o.def.target, val) };
    }
}

/// Parses the render scale's choice value as a fraction (`"2/3"` -> `(2, 3)`),
/// for the title's own upscaler (`02-larpcity #5288`).
fn render_scale(def: &Setting, value: Option<f64>) -> Option<(u32, u32)> {
    let v = value?;
    let text = def.choices.iter().find(|c| (c.value - v).abs() < 1e-4)?.text;
    let (n, d) = text.split_once('/')?;
    Some((n.trim().parse().ok()?, d.trim().parse().ok()?))
}

pub unsafe fn applying(block: *mut u8) {
    LAST_HW_RT_OFF.store(larp_gpu::hw_rt_expected_off(), Ordering::Release);
    // In-game "Vibration & Haptics Strength" slider (`0..=10` at `block+0x230`, #17).
    // SAFETY: the title's 0x6F8-byte settings block.
    let feedback_strength = unsafe { block.add(0x230).cast::<u32>().read_unaligned() };
    crate::modules::gameinput::set_feedback_strength(feedback_strength);
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let first = s.applied.is_none();
    let external_upscaler =
        larp_gpu::dlss::external_active() || larp_gpu::dlss::external_requested();
    let keep_taa = keep_game_taa();
    let draw_scale = draw_scale_value(&s.opts);
    let mut ours = Vec::new();
    for o in &mut s.opts {
        if o.def.key == "scaling_mode" {
            larp_gpu::dlss::ask_own_scale(render_scale(o.def, o.written()));
        }
        // SAFETY: the caller's block.
        let Some(was) = (unsafe { get(block, o.def.target) }) else {
            continue;
        };
        match effective_block_value(
            o.def.key,
            floor(o.def.key, ultra(o.def).or_else(|| o.written()), was),
            external_upscaler,
            keep_taa,
        ) {
            None => {
                if first
                    || o.title.is_none()
                    || !(draw_scale.is_some() && is_draw_scale_controlled(o.def.key))
                {
                    o.title = Some(was);
                }
                if o.def.env == Some("LARP_FRAME_RATE") {
                    larp_gpu::reflex::set_frame_cap(was);
                }
                if matches!(o.def.target, Target::OutputSize { .. }) {
                    let (w, h) = size_of(was);
                    if w > 0 && h > 0 {
                        larp_gpu::overlay::perf::set_game_resolution(w, h);
                    }
                }
            }
            Some(v) => {
                if first {
                    o.title = Some(was);
                }
                // SAFETY: as above, and writable (the caller).
                unsafe { put(block, o.def.target, v) };
                if first {
                    ours.push(format!(
                        "{} {} (the title's {})",
                        o.def.key,
                        o.number(v),
                        o.number(was)
                    ));
                }
                if o.def.env == Some("LARP_FRAME_RATE") {
                    larp_gpu::frame::set_cap_fps(v.round() as u32);
                    larp_gpu::reflex::set_frame_cap(v);
                }
                if o.def.env == Some("LARP_FRAME_RATE") && o.env.is_some() && was != v {
                    println!(
                        "frame rate     the title's settings held a cap of {was} frames a second: made {v} (LARP_FRAME_RATE)"
                    );
                }
            }
        }
    }
    // On Xbox Series profiles the title's default `video.vSync` (sync_interval, +0x664) is 2
    // (half-refresh 30 FPS). When the user raises frame_rate above 30 without explicitly pinning
    // sync_interval, drop sync_interval to 1 so the title does not quantize frames to 30 FPS /
    // 15 FPS base with 2x FG (16-darlinglucia ea217f1).
    let frame_rate_over_30 = s
        .opts
        .iter()
        .find(|o| o.def.key == "frame_rate")
        .and_then(Opt::written)
        .is_some_and(|v| v.round() as u32 > 30);
    if let Some(sync_opt) = s.opts.iter().find(|o| o.def.key == "sync_interval") {
        // SAFETY: caller guarantees `block` is a writable `BLOCK_SIZE` settings block.
        if let SyncIntervalChange::Dropped { was } = unsafe {
            sync_interval_for_frame_rate(
                block,
                sync_opt.def.target,
                frame_rate_over_30,
                sync_opt.written().is_some(),
                sync_opt.title,
            )
        } && first
        {
            ours.push(format!("sync_interval 1 (the title's {})", was as u32));
        }
    }
    if let Some(scale) = draw_scale {
        // SAFETY: `block` is writable (`BLOCK_SIZE` bytes) per caller contract.
        unsafe { apply_draw_scale(block, &s.opts, Some(scale)) };
        if first {
            ours.push(format!("draw_scale {}%", (scale * 100.0).round() as u32));
        }
    }
    // SAFETY: all distance fields in the caller's block are final now.
    let draw = unsafe { AppliedDraw::read(block) };
    let applied_output = s
        .opts
        .iter()
        .find(|o| matches!(o.def.target, Target::OutputSize { .. }))
        // SAFETY: `block` is a readable `BLOCK_SIZE` settings block.
        .and_then(|o| unsafe { get(block, o.def.target) })
        .map(size_of);
    if s.applied.replace(draw) != Some(draw) {
        tracing::info!("settings: draw apply {draw:?}");
        CHECK_DRAW.store(true, Ordering::Release);
    }
    // SAFETY: the caller supplies the complete writable settings block.
    unsafe { apply_motion_blur_floor(block) };
    if first {
        println!(
            "settings       the title's first settings apply: {}",
            if ours.is_empty() {
                "nothing of ours in it".to_owned()
            } else {
                format!("ours put in: {}", ours.join(", "))
            }
        );
    }
    drop(guard);
    // Run live-output hooks after releasing `STATE` so callbacks such as
    // `prepare_live_output` -> `low_preset()` never self-deadlock.
    if let Some((w, h)) = applied_output {
        note_applied_output(w, h, first);
    }
}

/// At the entry of `frame_settings_mgr_update(manager)`, in a diagnostics
/// build: counted.
///
/// # Safety
/// `manager` must be the title's settings manager.
#[cfg(feature = "diagnostics")]
pub unsafe fn updating(manager: usize) {
    // SAFETY: the caller's.
    unsafe { count::entered(manager) };
}

/// At the entry of `frame_settings_mgr_needs_update(manager)`: a change
/// waiting to take effect in this run goes to the manager's set in a copy
/// of its current block, unless the manager holds a pending or a
/// restart-pending block of its own (then at a later frame).
///
/// The place is the title's: the manager's update is a node of a job
/// graph the title begins every frame, and this function is the node's
/// condition. With the settings file idle and nothing pending it answers
/// no and the update is not entered, which is every frame of the world;
/// the update itself is no place to hand a change over. The condition is
/// asked every frame, after the frame before's run of the graph was waited
/// for and before this one's update can be queued, so the set races with
/// no update, and its answer then has the pending flag the set raised:
/// the update commits the change in the same frame. A change of the
/// restart list needs no update (`larp_game::settings::When::Reset`).
///
/// # Safety
/// `manager` must be the title's settings manager, at the entry of its
/// update's condition.
/// Startup 1-frame HDR calibration refresh (`01-vodka 1c0235c`): once HDR output
/// is active and the 3D world has continuously drawn for [`HDR_REFRESH_SETTLE`],
/// nudges `hdr_peak_brightness` by 1 nit for a single frame and restores the exact
/// configured value on the following frame so the title commits its live HDR
/// calibration uniforms (`hdrPeakBrightness`, `hdrBlackLevels`, `hdrIntensity`).
const HDR_REFRESH_ARMED: u8 = 0;
const HDR_REFRESH_RESTORE: u8 = 1;
const HDR_REFRESH_DONE: u8 = 2;
const HDR_REFRESH_SETTLE: std::time::Duration = std::time::Duration::from_secs(1);
static HDR_REFRESH: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(HDR_REFRESH_DONE);

fn hdr_refresh_state_for(enabled: bool) -> u8 {
    if enabled {
        HDR_REFRESH_ARMED
    } else {
        HDR_REFRESH_DONE
    }
}

/// Ensures the title's saved `settings/settings.xml` starts with
/// `<asyncComputeEnabled value="true" />` so a prior session cannot persist
/// `false` and cause sun-shadow flicker across reloads (`46-ravana` parity).
/// `LARP_SETTINGS_ASYNC_START=0` opts out.
pub fn mend_async_compute_xml(storage: &Path, game: &Path) {
    let opt_out = std::env::var("LARP_SETTINGS_ASYNC_START")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
    if opt_out {
        return;
    }
    let path = storage.join("settings").join("settings.xml");
    let Some(text) = std::fs::read_to_string(&path).ok().and_then(|t| mended_async_compute_xml(&t))
    else {
        return;
    };
    if !game.as_os_str().is_empty() && path.starts_with(game) {
        tracing::warn!(file = %path.display(), "settings.xml guard: refusing to write inside game directory");
        return;
    }
    let temp = path.with_extension("xml.mending");
    let res = std::fs::write(&temp, text).and_then(|()| std::fs::rename(&temp, &path));
    match res {
        Ok(()) => tracing::info!(
            file = %path.display(),
            "settings.xml: restored asyncComputeEnabled=\"true\" (LARP_SETTINGS_ASYNC_START=0 disables)"
        ),
        Err(err) => {
            let _ = std::fs::remove_file(&temp);
            tracing::warn!(file = %path.display(), %err, "settings.xml: failed restoring asyncComputeEnabled=\"true\"");
        }
    }
}

fn mended_async_compute_xml(text: &str) -> Option<String> {
    const OFF_SPACED: &str = r#"<asyncComputeEnabled value="false" />"#;
    const OFF_COMPACT: &str = r#"<asyncComputeEnabled value="false"/>"#;
    const ON_SPACED: &str = r#"<asyncComputeEnabled value="true" />"#;
    const ON_COMPACT: &str = r#"<asyncComputeEnabled value="true"/>"#;
    let has_spaced = text.contains(OFF_SPACED);
    let has_compact = text.contains(OFF_COMPACT);
    if !has_spaced && !has_compact {
        return None;
    }
    let mut out = if has_spaced {
        text.replace(OFF_SPACED, ON_SPACED)
    } else {
        text.to_owned()
    };
    if has_compact {
        out = out.replace(OFF_COMPACT, ON_COMPACT);
    }
    Some(out)
}

fn hdr_refresh_due(state: u8, active: bool, world_for: Option<std::time::Duration>) -> bool {
    match state {
        HDR_REFRESH_RESTORE => true,
        HDR_REFRESH_ARMED => active && world_for.is_some_and(|d| d >= HDR_REFRESH_SETTLE),
        _ => false,
    }
}

fn hdr_refresh_nudge(target: f64) -> f64 {
    if target >= 500.0 {
        target - 1.0
    } else {
        target + 1.0
    }
}

pub unsafe fn asking(manager: usize, world_lod: *const f32) {
    crate::tequila_retail::FasterStartup::tick(
        larp_gpu::frame::current(),
        larp_gpu::hdr::world_drawn_for().is_some(),
    );
    if CHECK_DRAW.load(Ordering::Acquire) && larp_gpu::hdr::world_drawn_for().is_some() {
        let guard = state();
        if let Some(s) = guard.as_ref()
            && let Some(m) = s.manager
            && s.applied.is_some()
        {
            CHECK_DRAW.store(false, Ordering::Release);
            // SAFETY: current is stable at the condition, as for the copy below.
            let current = unsafe { AppliedDraw::read((manager + m.current_at) as *const u8) };
            // SAFETY: the checked image's world scale at the same boundary.
            let live = if world_lod.is_null() {
                None
            } else {
                Some(unsafe { world_lod.read() })
            };
            tracing::info!("settings: world draw current={current:?} world_lod={live:?}");
        }
    }
    #[cfg(feature = "diagnostics")]
    count::asked();
    let queued = QUEUED.load(Ordering::Acquire);
    let hw_rt_off_sync = larp_gpu::hw_rt_expected_off() && !LAST_HW_RT_OFF.load(Ordering::Relaxed);
    let hdr_state = HDR_REFRESH.load(Ordering::Acquire);
    let hdr_due = if hdr_state == HDR_REFRESH_DONE {
        false
    } else {
        hdr_refresh_due(hdr_state, larp_gpu::hdr::active(), larp_gpu::hdr::world_drawn_for())
    };
    if !queued && !hdr_due && !hw_rt_off_sync {
        return;
    }
    #[cfg(feature = "diagnostics")]
    count::waiting();
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let Some(m) = s.manager else { return };
    let apply_hw_rt_off = s.applied.is_some() && hw_rt_off_sync;
    if !queued && !hdr_due && !apply_hw_rt_off {
        return;
    }
    // SAFETY: the manager's flag bytes (the caller; offsets of the table).
    let busy = unsafe {
        ((manager + m.pending_flag_at) as *const u8).read() != 0
            || ((manager + m.restart_flag_at) as *const u8).read() != 0
    };
    if busy {
        #[cfg(feature = "diagnostics")]
        count::held();
        return;
    }
    if apply_hw_rt_off {
        LAST_HW_RT_OFF.store(true, Ordering::Release);
    }
    // Aligned as the title's own blocks; a copy the title only reads.
    let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
    let block = copy.as_mut_ptr().cast::<u8>();
    // SAFETY: the manager's current block, BLOCK_SIZE bytes; written only
    // on this thread (by the apply).
    unsafe {
        std::ptr::copy_nonoverlapping((manager + m.current_at) as *const u8, block, BLOCK_SIZE)
    };
    let mut given = Vec::new();
    let mut pending_output: Option<(u32, u32)> = None;
    let rt_changed = RT_DIRTY.swap(false, Ordering::AcqRel) || apply_hw_rt_off;
    let gfx_changed = GFX_DIRTY.swap(false, Ordering::AcqRel)
        || (apply_hw_rt_off && GFX_ULTRA.load(Ordering::Relaxed));
    let external_upscaler =
        larp_gpu::dlss::external_active() || larp_gpu::dlss::external_requested();
    let keep_taa = keep_game_taa();
    let mut recalc_draw_scale = false;
    let mut frame_rate_queued = false;
    let mut sync_interval_queued = false;
    let mut hdr_peak_queued = false;
    let mut hdr_calib_queued = false;
    let mut motion_blur_changed = false;
    let mut motion_blur_turned_on = false;
    let mut motion_blur_param_queued = false;
    let prev_motion_blur_off = s
        .opts
        .iter()
        .find(|o| o.def.key == "motion_blur")
        .and_then(|o| o.running.map(|i| o.def.choices[i].value).or(o.title))
        .is_some_and(|v| v <= 0.0);
    for o in &mut s.opts {
        let Some(pick) = o.queued.take() else {
            continue;
        };
        o.running = pick;
        frame_rate_queued |= o.def.key == "frame_rate";
        sync_interval_queued |= o.def.key == "sync_interval";
        if o.def.key == "motion_blur" {
            motion_blur_changed = true;
            let next_val = pick.map(|i| o.def.choices[i].value).or(o.title);
            motion_blur_turned_on = prev_motion_blur_off && next_val.is_some_and(|v| v > 0.0);
        } else if matches!(o.def.key, "motion_blur_limit" | "motion_blur_scale") {
            motion_blur_param_queued = true;
        }
        if o.def.key == "hdr_peak_brightness" {
            hdr_peak_queued = true;
            hdr_calib_queued = true;
        } else if matches!(o.def.key, "hdr_black_level" | "hdr_brightness") {
            hdr_calib_queued = true;
        }
        if o.def.key == "scaling_mode" {
            larp_gpu::dlss::ask_own_scale(render_scale(o.def, o.written()));
        }
        if o.def.target == Target::DrawScale {
            recalc_draw_scale = true;
            given.push(format!(
                "draw_scale={}",
                pick.map_or("default", |i| o.def.choices[i].text)
            ));
        } else if o.def.target.in_block()
            && let Some(title) = o.title
            && let Some(v) = effective_block_value(
                o.def.key,
                floor(o.def.key, ultra(o.def).or_else(|| pick.map(|i| o.def.choices[i].value)), title),
                external_upscaler,
                keep_taa,
            )
            .or(Some(title))
        {
            // SAFETY: our copy, BLOCK_SIZE bytes.
            unsafe { put(block, o.def.target, v) };
            if matches!(o.def.target, Target::OutputSize { .. }) {
                let (w, h) = size_of(v);
                if w > 0 && h > 0 {
                    pending_output = Some((w, h));
                }
            }
            if o.def.env == Some("LARP_FRAME_RATE") {
                larp_gpu::frame::set_cap_fps(v.round() as u32);
                larp_gpu::reflex::set_frame_cap(v);
            }
            if is_draw_scale_controlled(o.def.key) && pick.is_none() {
                recalc_draw_scale = true;
            }
            given.push(format!("{}={}", o.def.key, o.number(v)));
        }
    }
    let mut next_hdr_state: Option<u8> = None;
    if hdr_calib_queued
        && hdr_state == HDR_REFRESH_ARMED
        && larp_gpu::hdr::active()
        && larp_gpu::hdr::world_drawn_for().is_some()
    {
        HDR_REFRESH.store(HDR_REFRESH_DONE, Ordering::Release);
    } else if s.applied.is_some() && hdr_due {
        if hdr_state == HDR_REFRESH_RESTORE {
            for key in ["hdr_peak_brightness", "hdr_black_level", "hdr_brightness"] {
                if key == "hdr_peak_brightness" && hdr_peak_queued {
                    continue;
                }
                if let Some(o) = s.opts.iter().find(|o| o.def.key == key)
                    && let Some(v) = o.written().or(o.title)
                {
                    // SAFETY: our copy, BLOCK_SIZE bytes.
                    unsafe { put(block, o.def.target, v) };
                }
            }
            given.push("hdr_startup_refresh=restore".to_owned());
            next_hdr_state = Some(HDR_REFRESH_DONE);
        } else if hdr_state == HDR_REFRESH_ARMED
            && !queued
            && let Some(peak) = s.opts.iter().find(|o| o.def.key == "hdr_peak_brightness")
        {
            // SAFETY: our copy, BLOCK_SIZE bytes.
            let cur = unsafe { get(block, peak.def.target) }.unwrap_or(1000.0);
            let target = peak.written().or(peak.title).unwrap_or(cur);
            let nudged = hdr_refresh_nudge(target);
            // SAFETY: our copy, BLOCK_SIZE bytes.
            unsafe { put(block, peak.def.target, nudged) };
            for key in ["hdr_black_level", "hdr_brightness"] {
                if let Some(o) = s.opts.iter().find(|o| o.def.key == key)
                    && let Some(v) = o.written()
                {
                    // SAFETY: our copy, BLOCK_SIZE bytes.
                    unsafe { put(block, o.def.target, v) };
                }
            }
            given.push(format!("hdr_startup_refresh=nudge({})", nudged as u32));
            next_hdr_state = Some(HDR_REFRESH_RESTORE);
        }
    }
    if recalc_draw_scale {
        let scale = draw_scale_value(&s.opts);
        // SAFETY: our copy, BLOCK_SIZE bytes.
        unsafe { apply_draw_scale(block, &s.opts, scale) };
    }
    let gfx_ultra = GFX_ULTRA.load(Ordering::Relaxed);
    if rt_changed || gfx_changed {
        for o in &s.opts {
            if !o.def.target.in_block() || matches!(o.def.when, When::Start(_)) {
                continue;
            }
            let affected = setting_affected_by_mode_change(
                o.def.key,
                o.def.page,
                rt_changed,
                gfx_changed,
                gfx_ultra,
            );
            if affected && let Some(title) = o.title {
                let v = floor(o.def.key, ultra(o.def).or_else(|| o.written()), title).unwrap_or(title);
                // SAFETY: our copy, BLOCK_SIZE bytes.
                unsafe { put(block, o.def.target, v) };
                given.push(format!("{}={}", o.def.key, o.number(v)));
            }
        }
    }
    if !sync_interval_queued {
        let frame_rate_over_30 = s
            .opts
            .iter()
            .find(|o| o.def.key == "frame_rate")
            .and_then(Opt::written)
            .is_some_and(|v| v.round() as u32 > 30);
        if (frame_rate_over_30 || frame_rate_queued)
            && let Some(sync_opt) = s.opts.iter().find(|o| o.def.key == "sync_interval")
        {
            // SAFETY: `copy` is our writable `BLOCK_SIZE` buffer.
            match unsafe {
                sync_interval_for_frame_rate(
                    block,
                    sync_opt.def.target,
                    frame_rate_over_30,
                    sync_opt.written().is_some(),
                    sync_opt.title,
                )
            } {
                SyncIntervalChange::Dropped { .. } => given.push("sync_interval=1".to_owned()),
                SyncIntervalChange::Restored { to } => {
                    given.push(format!("sync_interval={}", sync_opt.number(to)));
                }
                SyncIntervalChange::Unchanged => {}
            }
        }
    }
    let motion_blur_desired_off = s
        .opts
        .iter()
        .find(|o| o.def.key == "motion_blur")
        .and_then(|o| o.running.map(|i| o.def.choices[i].value).or(o.title))
        .is_some_and(|v| v <= 0.0);
    if motion_blur_turned_on && !motion_blur_zero_allowed() {
        for key in ["motion_blur_limit", "motion_blur_scale"] {
            if let Some(o) = s.opts.iter().find(|o| o.def.key == key)
                && let Some(v) = o.written().or(o.title)
            {
                // SAFETY: our copy, BLOCK_SIZE bytes.
                unsafe { put(block, o.def.target, v) };
                given.push(format!("{}={}", o.def.key, o.number(v)));
            }
        }
    }
    if !given.is_empty() || motion_blur_changed || motion_blur_param_queued {
        // SAFETY: our copy, BLOCK_SIZE bytes.
        unsafe { apply_motion_blur_floor_with(block, motion_blur_desired_off, motion_blur_zero_allowed()) };
    }
    if queued {
        QUEUED.store(false, Ordering::Release);
    }
    drop(guard);
    if given.is_empty() {
        return;
    }
    // Prepare UI pool / output cave outside `STATE` so callbacks never
    // self-deadlock on `larp_hle::settings::low_preset()`.
    if let Some((w, h)) = pending_output
        && let Some((prepare, _)) = LIVE_OUTPUT_HOOKS.get()
    {
        prepare(w, h);
    }
    // SAFETY: the manager's vtable and its set slot (the table); the set
    // reads the copy (frame_settings_copy into its pending block) and does
    // not keep it.
    let changed = unsafe {
        let vtable = *(manager as *const usize);
        let set: extern "system" fn(usize, usize) -> u8 =
            std::mem::transmute(*((vtable + m.set_slot) as *const usize));
        set(manager, block as usize)
    };
    if let Some(next) = next_hdr_state {
        if next == HDR_REFRESH_RESTORE {
            if changed & 1 != 0 {
                HDR_REFRESH.store(HDR_REFRESH_RESTORE, Ordering::Release);
                tracing::debug!("settings: startup 1-frame HDR refresh nudge sent");
            } else {
                HDR_REFRESH.store(HDR_REFRESH_DONE, Ordering::Release);
            }
        } else {
            HDR_REFRESH.store(HDR_REFRESH_DONE, Ordering::Release);
            tracing::info!("settings: startup 1-frame HDR calibration refresh completed");
        }
    }
    #[cfg(feature = "diagnostics")]
    count::given(changed & 1 != 0);
    println!(
        "settings       given at once to the title's settings manager ({}): {}{}",
        thread(),
        given.join(", "),
        if changed & 1 != 0 {
            ""
        } else {
            "; it took no change"
        }
    );
    drop(copy);
}

/// The calling thread, for the log.
fn thread() -> String {
    // SAFETY: a plain query.
    let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    format!("thread {id}")
}

/// Outcome of adjusting `sync_interval` (`+0x664`) alongside `frame_rate`.
#[derive(Debug, PartialEq)]
enum SyncIntervalChange {
    Unchanged,
    Dropped { was: f64 },
    Restored { to: f64 },
}

/// Drops Xbox Series profiles' default `sync_interval = 2` (30 FPS) to `1`
/// whenever `frame_rate` is raised above `30` without `sync_interval` being
/// explicitly pinned, and restores `title_sync` if `frame_rate` returns to `<= 30`.
unsafe fn sync_interval_for_frame_rate(
    block: *mut u8,
    target: Target,
    frame_rate_over_30: bool,
    sync_interval_pinned: bool,
    title_sync: Option<f64>,
) -> SyncIntervalChange {
    if sync_interval_pinned {
        return SyncIntervalChange::Unchanged;
    }
    // SAFETY: caller guarantees `block` is a writable `BLOCK_SIZE` settings block.
    let Some(cur) = (unsafe { get(block, target) }) else {
        return SyncIntervalChange::Unchanged;
    };
    if frame_rate_over_30 {
        if cur > 1.0 {
            // SAFETY: as above.
            unsafe { put(block, target, 1.0) };
            return SyncIntervalChange::Dropped { was: cur };
        }
    } else if let Some(orig) = title_sync
        && orig > 1.0
        && cur < orig
    {
        // SAFETY: as above.
        unsafe { put(block, target, orig) };
        return SyncIntervalChange::Restored { to: orig };
    }
    SyncIntervalChange::Unchanged
}

fn setting_affected_by_mode_change(
    key: &str,
    page: Page,
    rt_changed: bool,
    gfx_changed: bool,
    gfx_ultra: bool,
) -> bool {
    (rt_changed && key.starts_with("rt_"))
        || (rt_changed && gfx_ultra && larp_game::settings::rt_shadow_raster_backup(key).is_some())
        || (gfx_changed && page == Page::Untested)
}

fn motion_blur_zero_allowed() -> bool {
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var_os("LARP_MOTION_BLUR_ZERO").is_some_and(|v| v == "1"))
}

/// Zero-motion-blur workaround: the title's own motion-blur pass breaks when
/// turned completely off (`motion_blur = 0` / `limit = 0` / `scale = 0`), so
/// keep its working path at the minimum blur unless `LARP_MOTION_BLUR_ZERO=1`.
/// When `force_floor` is true (user has `motion_blur = off`), keeps the safe
/// minimum even if `limit` or `scale` was adjusted independently.
unsafe fn apply_motion_blur_floor_with(block: *mut u8, force_floor: bool, zero_allowed: bool) {
    if zero_allowed {
        return;
    }
    static TARGETS: std::sync::OnceLock<Option<[Target; 3]>> = std::sync::OnceLock::new();
    let Some([on, limit, scale]) = *TARGETS.get_or_init(|| {
        let target = |key| SETTINGS.iter().find(|d| d.key == key).map(|d| d.target);
        Some([
            target("motion_blur")?,
            target("motion_blur_limit")?,
            target("motion_blur_scale")?,
        ])
    }) else {
        return;
    };
    // SAFETY: these settings name fields in the caller's settings block.
    let values = unsafe { (get(block, on), get(block, limit), get(block, scale)) };
    if let (Some(o), Some(l), Some(s)) = values
        && (force_floor || !(o > 0.0 && l > 0.0 && s > 0.0))
    {
        // SAFETY: the fields read above are writable for this call.
        unsafe {
            put(block, on, 1.0);
            put(block, limit, 1.0);
            put(block, scale, 0.1);
        }
    }
}

unsafe fn apply_motion_blur_floor(block: *mut u8) {
    // SAFETY: caller supplies a writable `BLOCK_SIZE` settings block.
    unsafe { apply_motion_blur_floor_with(block, false, motion_blur_zero_allowed()) };
}

/// Parses a frame-rate cap value from `LARP_FRAME_RATE` (`1..=1000`, or
/// `uncapped` / `unlimited` / `0` mapped to `1000`).
fn parse_frame_rate_value(raw: &str) -> Option<f64> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("uncapped")
        || t.eq_ignore_ascii_case("unlimited")
        || t == "0"
    {
        return Some(1000.0);
    }
    t.parse::<u32>()
        .ok()
        .filter(|r| (1..=1000).contains(r))
        .map(f64::from)
}

/// Ray tracing preset (`ray_tracing`, `LARP_RAY_TRACING`):
/// `0` off (all `rt_*` forced to 0), `1` reduced (`rt_*_shadows` forced to 0), `2` full (default).
static RT_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
static RT_DIRTY: AtomicBool = AtomicBool::new(false);
static LAST_HW_RT_OFF: AtomicBool = AtomicBool::new(false);
static GFX_ULTRA: AtomicBool = AtomicBool::new(false);
static GFX_DIRTY: AtomicBool = AtomicBool::new(false);

/// Forces effective RT mode to `0` (`off`) whenever hardware ray tracing is off
/// (`LARP_HW_RT=0` or RDNA 2 default-off) so the title switches off RT passes and
/// keeps raster shadow backups intact; preserves `user_mode` identically when HW RT is on.
#[inline]
const fn effective_rt_mode(user_mode: u8, hw_rt_off: bool) -> u8 {
    if hw_rt_off { 0 } else { user_mode }
}

#[inline]
fn rt_mode_now() -> u8 {
    effective_rt_mode(RT_MODE.load(Ordering::Relaxed), larp_gpu::hw_rt_expected_off())
}

/// `graphics = ultra` (`LARP_GRAPHICS=ultra`): holds every quality setting of the
/// title that has an `ultra` level at `ultra`, `shadow_alpha_shadow_quality` and
/// `terrain_virtual_texture_quality` at their `high` max, and its `rt_*` switches `on`.
/// Intentionally keeps `bvh_quality` at `ultra` (3), leaving `ultra+` (4), native 4K,
/// 150% densities, and `no cap` texture cache for `LARP_MAX_SETTINGS=1` (PCMR Max).
/// When full RT shadows are active (`rt_mode == 2`), redundant raster backup
/// shadows drop to their minimum (`+0x4A0 = 1`, `+0x4B8 = 0`).
fn ultra_for(def: &Setting, gfx_ultra: bool, rt_mode: u8) -> Option<f64> {
    if !gfx_ultra || def.page != Page::Untested {
        return None;
    }
    if rt_mode == 2
        && let Some((_, val)) = larp_game::settings::rt_shadow_raster_backup(def.key)
    {
        return Some(val);
    }
    if def.key == "bvh_quality" {
        return def.choices.iter().find(|c| c.text == "ultra").map(|c| c.value);
    }
    let top = def.choices.last()?;
    (top.text == "ultra"
        || (rt_mode != 0 && def.key.starts_with("rt_") && top.text == "on")
        || matches!(
            def.key,
            "shadow_alpha_shadow_quality" | "terrain_virtual_texture_quality"
        ))
        .then_some(top.value)
}

fn ultra(def: &Setting) -> Option<f64> {
    ultra_for(def, GFX_ULTRA.load(Ordering::Relaxed), rt_mode_now())
}

/// Applies the ray-tracing mode override for an explicit effective `rt_mode`
/// (`0` off, `1` reduced, `2` full). `rt_directional_shadows` respects `low`
/// (`0.0`) when `rt_mode == 2` so stock Series X shadows remain selectable.
fn floor_for(key: &str, written: Option<f64>, _title: f64, rt_mode: u8) -> Option<f64> {
    match rt_mode {
        0 if key.starts_with("rt_") => return Some(0.0),
        1 if key.starts_with("rt_") && key.ends_with("_shadows") => return Some(0.0),
        _ => {}
    }
    written
}

/// Applies the ray-tracing mode override.
fn floor(key: &str, written: Option<f64>, title: f64) -> Option<f64> {
    floor_for(key, written, title, rt_mode_now())
}

#[cfg(test)]
mod floor_tests {
    use super::*;

    #[test]
    fn rt_sun_shadows_allows_low_when_full_and_clamps_off_or_reduced() {
        assert_eq!(floor_for("rt_directional_shadows", None, 0.0, 2), None);
        assert_eq!(floor_for("rt_directional_shadows", None, 1.0, 2), None);
        assert_eq!(floor_for("rt_directional_shadows", None, 2.0, 2), None);
        assert_eq!(floor_for("rt_directional_shadows", Some(0.0), 3.0, 2), Some(0.0));
        assert_eq!(floor_for("rt_directional_shadows", Some(1.0), 0.0, 2), Some(1.0));
        assert_eq!(floor_for("rt_directional_shadows", Some(2.0), 0.0, 2), Some(2.0));
        assert_eq!(floor_for("rt_directional_shadows", Some(3.0), 0.0, 2), Some(3.0));
        assert_eq!(floor_for("rt_local_shadows", None, 0.0, 2), None);
        assert_eq!(floor_for("rt_dynamic_shadows", None, 1.0, 2), None);
        assert_eq!(floor_for("rt_dynamic_shadows", Some(1.0), 0.0, 2), Some(1.0));
        assert_eq!(floor_for("rt_dynamic_shadows", Some(0.0), 1.0, 2), Some(0.0));
        assert_eq!(floor_for("rt_directional_shadows", None, 2.0, 1), Some(0.0));
        assert_eq!(floor_for("rt_directional_shadows", Some(3.0), 2.0, 1), Some(0.0));
        assert_eq!(floor_for("rt_local_shadows", None, 2.0, 1), Some(0.0));
        assert_eq!(floor_for("rt_directional_shadows", None, 2.0, 0), Some(0.0));
        assert_eq!(floor_for("rt_directional_shadows", Some(3.0), 2.0, 0), Some(0.0));
    }

    #[test]
    fn hw_rt_off_forces_rt_mode_zero_skips_floor_and_keeps_raster_backups() {
        assert_eq!(effective_rt_mode(2, true), 0);
        assert_eq!(effective_rt_mode(1, true), 0);
        assert_eq!(effective_rt_mode(0, true), 0);
        assert_eq!(effective_rt_mode(2, false), 2);
        assert_eq!(effective_rt_mode(1, false), 1);
        assert_eq!(effective_rt_mode(0, false), 0);

        let off_mode = effective_rt_mode(2, true);
        assert_eq!(floor_for("rt_directional_shadows", None, 0.0, off_mode), Some(0.0));
        assert_eq!(floor_for("rt_directional_shadows", Some(3.0), 2.0, off_mode), Some(0.0));
        assert_eq!(floor_for("rt_local_shadows", Some(2.0), 2.0, off_mode), Some(0.0));
        assert_eq!(floor_for("rt_lod_light_shadows", None, 1.0, off_mode), Some(0.0));
        assert_eq!(floor_for("rt_dynamic_shadows", Some(1.0), 1.0, off_mode), Some(0.0));

        // HW RT ON leaves stock Low (0.0) untouched while passing explicit overrides through.
        let on_mode = effective_rt_mode(2, false);
        assert_eq!(floor_for("rt_directional_shadows", None, 0.0, on_mode), None);
        assert_eq!(floor_for("rt_directional_shadows", Some(0.0), 2.0, on_mode), Some(0.0));
        assert_eq!(floor_for("rt_directional_shadows", Some(1.0), 0.0, on_mode), Some(1.0));
        assert_eq!(floor_for("rt_directional_shadows", Some(3.0), 0.0, on_mode), Some(3.0));

        // Raster backups are demoted only when full RT shadows are active (`rt_mode == 2`).
        let find = |key: &str| SETTINGS.iter().find(|s| s.key == key).expect(key);
        let dir = find("directional_shadow_quality");
        let loc = find("local_shadow_quality");
        let dyn_rt = find("rt_dynamic_shadows");
        assert_eq!(ultra_for(dir, true, on_mode), Some(1.0));
        assert_eq!(ultra_for(loc, true, on_mode), Some(0.0));
        assert_eq!(ultra_for(dyn_rt, true, on_mode), Some(1.0));
        assert_eq!(ultra_for(dir, true, off_mode), dir.choices.last().map(|c| c.value));
        assert_eq!(ultra_for(loc, true, off_mode), loc.choices.last().map(|c| c.value));
        assert_eq!(ultra_for(dyn_rt, true, off_mode), None);
        assert_eq!(ultra_for(dir, false, off_mode), None);
        assert_eq!(ultra_for(loc, false, off_mode), None);
    }

    #[test]
    fn frame_rate_parser_accepts_custom_caps_and_uncapped() {
        assert_eq!(parse_frame_rate_value("30"), Some(30.0));
        assert_eq!(parse_frame_rate_value("75"), Some(75.0));
        assert_eq!(parse_frame_rate_value("144"), Some(144.0));
        assert_eq!(parse_frame_rate_value("240"), Some(240.0));
        assert_eq!(parse_frame_rate_value("1000"), Some(1000.0));
        assert_eq!(parse_frame_rate_value("uncapped"), Some(1000.0));
        assert_eq!(parse_frame_rate_value(" unlimited "), Some(1000.0));
        assert_eq!(parse_frame_rate_value("0"), Some(1000.0));
        assert_eq!(parse_frame_rate_value("1001"), None);
        assert_eq!(parse_frame_rate_value("abc"), None);
    }

    #[test]
    fn max_setting_keys_and_choices_exist_in_settings() {
        // Every setting matched by `max_setting_choice` must resolve to a valid choice.
        let mut matched = 0usize;
        for s in SETTINGS {
            if let Some(want) = max_setting_choice(s.key) {
                matched += 1;
                assert!(
                    s.choices.iter().any(|c| c.text.eq_ignore_ascii_case(want)),
                    "max_setting_choice({:?}) = {:?} is not in SETTINGS choices",
                    s.key,
                    want
                );
            }
        }
        assert!(matched > 50, "expected max_setting_choice to cover settings table");
        // Verify PCMR Max cranked choices & fixed keys.
        assert_eq!(max_setting_choice("upscaler_mode"), Some("native"));
        assert_eq!(max_setting_choice("frame_rate"), Some("uncapped"));
        assert_eq!(max_setting_choice("desired_fps"), Some("144"));
        assert_eq!(max_setting_choice("scaling_mode"), Some("1/1"));
        assert_eq!(max_setting_choice("texture_cache"), Some("no cap"));
        assert_eq!(max_setting_choice("draw_scale"), Some("150%"));
        assert_eq!(max_setting_choice("crowd_density"), Some("150%"));
        assert_eq!(max_setting_choice("traffic_density"), Some("150%"));
        assert_eq!(max_setting_choice("bvh_quality"), Some("ultra+"));
        assert_eq!(max_setting_choice("ambient_lighting_quality"), Some("ultra"));
        assert_eq!(max_setting_choice("particle_lighting_quality"), Some("ultra"));
        assert_eq!(max_setting_choice("volumetrics_raymarch_quality"), Some("ultra"));
        assert_eq!(max_setting_choice("hair_display_quality"), Some("ultra"));
        assert_eq!(max_setting_choice("terrain_virtual_texture_quality"), Some("high"));
        assert_eq!(max_setting_choice("ai_behavior_quality"), Some("ultra"));
        assert_eq!(max_setting_choice("ai_components_quality"), Some("ultra"));
        assert_eq!(max_setting_choice("ai_motion_quality"), Some("ultra"));
        assert_eq!(max_setting_choice("ai_timeslicing_quality"), Some("ultra"));
        assert_eq!(max_setting_choice("physics_quality"), Some("ultra"));
        assert_eq!(max_setting_choice("vehicle_lod_bias"), Some("-1"));
        assert_eq!(max_setting_choice("manual_mip_bias"), None);
        assert_eq!(max_setting_choice("upscaler_scale"), None);
        assert_eq!(max_setting_choice("directional_shadow_quality"), Some("low"));
        assert_eq!(max_setting_choice("local_shadow_quality"), Some("low"));
        assert_eq!(max_setting_choice("rt_directional_shadows"), Some("ultra"));
        assert_eq!(max_setting_choice("shadow_alpha_shadow_quality"), Some("high"));
        assert_eq!(max_setting_choice("directional_screen_space_shadow_quality"), Some("1"));
        assert_eq!(max_setting_choice("world_height_shadow_quality"), Some("1"));
        // Verify default upscaler_mode remains performance (0.5) out of the box.
        assert_eq!(Target::UpscalerScale.layer_default(), Some("performance"));
    }

    #[test]
    fn ultra_mode_keeps_bvh_ultra_and_caps_terrain_vt_and_alpha_shadows_high() {
        let find = |key: &str| SETTINGS.iter().find(|s| s.key == key).unwrap_or_else(|| panic!("missing {key}"));
        assert_eq!(ultra_for(find("bvh_quality"), true, 2), Some(3.0));
        assert_eq!(ultra_for(find("rt_directional_shadows"), true, 2), Some(3.0));
        assert_eq!(floor_for("rt_directional_shadows", ultra_for(find("rt_directional_shadows"), true, 1), 0.0, 1), Some(0.0));
        assert_eq!(ultra_for(find("terrain_virtual_texture_quality"), true, 2), Some(2.0));
        assert_eq!(ultra_for(find("shadow_alpha_shadow_quality"), true, 2), Some(2.0));
        assert_eq!(ultra_for(find("ambient_lighting_quality"), true, 2), Some(3.0));
        assert_eq!(ultra_for(find("particle_lighting_quality"), true, 2), Some(3.0));
        assert_eq!(ultra_for(find("volumetrics_raymarch_quality"), true, 2), Some(3.0));
        assert_eq!(ultra_for(find("hair_display_quality"), true, 2), Some(3.0));
        assert_eq!(ultra_for(find("ai_behavior_quality"), true, 2), Some(3.0));
        assert_eq!(ultra_for(find("physics_quality"), true, 2), Some(3.0));
        assert_eq!(ultra_for(find("draw_scale"), true, 2), None);
        assert_eq!(ultra_for(find("upscaler_mode"), true, 2), None);
        assert_eq!(ultra_for(find("texture_cache"), true, 2), None);
    }

    #[test]
    fn max_settings_warns_only_on_sub_10gb_at_1440p_and_above() {
        let g8 = Some(7_891u64 << 20);
        let g12 = Some(12_084u64 << 20);
        assert!(max_settings_low_vram_warning_needed(true, g8, 2560, 1440));
        assert!(max_settings_low_vram_warning_needed(true, g8, 3840, 2160));
        assert!(!max_settings_low_vram_warning_needed(false, g8, 2560, 1440));
        assert!(!max_settings_low_vram_warning_needed(true, g12, 2560, 1440));
        assert!(!max_settings_low_vram_warning_needed(true, g8, 1920, 1080));
        assert!(!max_settings_low_vram_warning_needed(true, g8, 1280, 720));
        assert!(!max_settings_low_vram_warning_needed(true, None, 2560, 1440));
        assert!(!max_settings_low_vram_warning_needed(true, Some(0), 2560, 1440));
    }

    #[test]
    fn peg3_rt_shadow_presets_and_write_clamps() {
        let find = |key: &str| SETTINGS.iter().find(|s| s.key == key).unwrap_or_else(|| panic!("missing {key}"));
        let dir = find("directional_shadow_quality");
        let local = find("local_shadow_quality");
        let alpha = find("shadow_alpha_shadow_quality");

        // Full RT shadows (`rt_mode == 2`) drop raster backups; non-RT keeps ultra (3).
        assert_eq!(ultra_for(dir, true, 2), Some(1.0));
        assert_eq!(ultra_for(local, true, 2), Some(0.0));
        assert_eq!(ultra_for(alpha, true, 2), Some(2.0));
        assert_eq!(ultra_for(dir, true, 1), Some(3.0));
        assert_eq!(ultra_for(local, true, 1), Some(3.0));
        assert_eq!(ultra_for(dir, true, 0), Some(3.0));
        assert_eq!(ultra_for(local, true, 0), Some(3.0));
        assert_eq!(ultra_for(dir, false, 2), None);

        // `put`/`write` clamps out-of-range values and reads/writes `+0x2C8` and `+0x5B0`.
        let mut block = vec![0u8; BLOCK_SIZE];
        let ptr = block.as_mut_ptr();
        unsafe {
            put(ptr, alpha.target, 3.0);
            assert_eq!(get(ptr, alpha.target), Some(2.0));
            put(ptr, find("directional_screen_space_shadow_quality").target, 3.0);
            assert_eq!(get(ptr, find("directional_screen_space_shadow_quality").target), Some(1.0));
            put(ptr, find("world_height_shadow_quality").target, -0.5);
            assert_eq!(get(ptr, find("world_height_shadow_quality").target), Some(0.0));
            put(ptr, find("hair_display_quality").target, 9.0);
            assert_eq!(get(ptr, find("hair_display_quality").target), Some(3.0));
            put(ptr, find("terrain_virtual_texture_quality").target, 3.0);
            assert_eq!(get(ptr, find("terrain_virtual_texture_quality").target), Some(2.0));
            put(ptr, find("sharpen_intensity").target, 0.75);
            assert_eq!(get(ptr, find("sharpen_intensity").target), Some(0.75));
            put(ptr, find("internal_sharpen").target, 1.0);
            assert_eq!(get(ptr, find("internal_sharpen").target), Some(1.0));
        }
    }

    #[test]
    fn ultra_high_fps_test_keys_and_choices_exist_in_settings() {
        let mut matched = 0usize;
        for s in SETTINGS {
            if let Some(want) = ultra_high_fps_test_choice(s.key) {
                matched += 1;
                assert!(
                    s.choices.iter().any(|c| c.text.eq_ignore_ascii_case(want)),
                    "ultra_high_fps_test_choice({:?}) = {:?} is not in SETTINGS choices",
                    s.key,
                    want
                );
            }
        }
        assert!(matched >= 35, "expected ultra_high_fps_test_choice to cover low-GPU overrides");
        // Must reduce RT without disabling it.
        assert_eq!(ultra_high_fps_test_choice("ray_tracing"), Some("reduced"));
        assert_eq!(ultra_high_fps_test_choice("frame_rate"), Some("uncapped"));
    }

    #[test]
    fn sync_interval_follows_frame_rate_when_unpinned() {
        let target = SETTINGS
            .iter()
            .find(|s| s.key == "sync_interval")
            .expect("sync_interval setting")
            .target;
        let mut block = vec![0u8; 0x700];
        let ptr = block.as_mut_ptr();

        // Series S default: sync_interval = 2 (30 FPS half-refresh).
        unsafe { put(ptr, target, 2.0) };
        assert_eq!(
            unsafe { sync_interval_for_frame_rate(ptr, target, true, false, Some(2.0)) },
            SyncIntervalChange::Dropped { was: 2.0 }
        );
        assert_eq!(unsafe { get(ptr, target) }, Some(1.0));

        // Lowering frame_rate back to <= 30 restores title's sync_interval = 2.
        assert_eq!(
            unsafe { sync_interval_for_frame_rate(ptr, target, false, false, Some(2.0)) },
            SyncIntervalChange::Restored { to: 2.0 }
        );
        assert_eq!(unsafe { get(ptr, target) }, Some(2.0));

        // User-pinned sync_interval is never overridden.
        assert_eq!(
            unsafe { sync_interval_for_frame_rate(ptr, target, true, true, Some(2.0)) },
            SyncIntervalChange::Unchanged
        );
        assert_eq!(unsafe { get(ptr, target) }, Some(2.0));
    }

    #[test]
    fn heat_haze_ini_and_env_parsing() {
        assert_eq!(parse_heat_haze_ini("default"), Some(None));
        assert_eq!(parse_heat_haze_ini("on"), Some(Some(true)));
        assert_eq!(parse_heat_haze_ini("1"), Some(Some(true)));
        assert_eq!(parse_heat_haze_ini("off"), Some(Some(false)));
        assert_eq!(parse_heat_haze_ini("0"), Some(Some(false)));
        assert_eq!(parse_heat_haze_ini("nope"), None);
        assert_eq!(parse_heat_haze_env(None), None);
        assert_eq!(parse_heat_haze_env(Some("0")), Some(false));
        assert_eq!(parse_heat_haze_env(Some("off")), Some(false));
        assert_eq!(parse_heat_haze_env(Some("1")), Some(true));
        assert_eq!(parse_heat_haze_env(Some("on")), Some(true));
        assert_eq!(parse_heat_haze_env(Some("garbage")), None);
        assert!(file::default_text().contains("heat_haze = default"));
    }

    #[test]
    fn hdr_startup_refresh_waits_for_active_world_and_nudges_by_one_nit() {
        use std::time::Duration;
        assert!(!hdr_refresh_due(HDR_REFRESH_DONE, true, Some(Duration::from_secs(5))));
        assert!(!hdr_refresh_due(HDR_REFRESH_ARMED, false, Some(Duration::from_secs(5))));
        assert!(!hdr_refresh_due(HDR_REFRESH_ARMED, true, None));
        assert!(!hdr_refresh_due(HDR_REFRESH_ARMED, true, Some(Duration::from_millis(500))));
        assert!(hdr_refresh_due(HDR_REFRESH_ARMED, true, Some(HDR_REFRESH_SETTLE)));
        assert!(hdr_refresh_due(HDR_REFRESH_RESTORE, false, None));
        assert_eq!(hdr_refresh_nudge(1000.0), 999.0);
        assert_eq!(hdr_refresh_nudge(400.0), 401.0);
        assert_eq!(hdr_refresh_state_for(true), HDR_REFRESH_ARMED);
        assert_eq!(hdr_refresh_state_for(false), HDR_REFRESH_DONE);
    }

    #[test]
    fn settings_xml_mends_async_compute_false_variants_only() {
        let spaced = "<advancedGraphics>\n  <asyncComputeEnabled value=\"false\" />\n</advancedGraphics>";
        assert_eq!(
            mended_async_compute_xml(spaced).as_deref(),
            Some("<advancedGraphics>\n  <asyncComputeEnabled value=\"true\" />\n</advancedGraphics>")
        );
        let compact = "<advancedGraphics><asyncComputeEnabled value=\"false\"/></advancedGraphics>";
        assert_eq!(
            mended_async_compute_xml(compact).as_deref(),
            Some("<advancedGraphics><asyncComputeEnabled value=\"true\"/></advancedGraphics>")
        );
        assert_eq!(mended_async_compute_xml("<a><asyncComputeEnabled value=\"true\" /></a>"), None);
        assert_eq!(mended_async_compute_xml("<a><vrsEnabled value=\"false\" /></a>"), None);
    }

    #[test]
    fn fsr_version_and_full_size_reflections_parsing() {
        let def = SETTINGS.iter().find(|s| s.target == Target::FsrVersion).unwrap();
        assert_eq!(parse(def, "default"), Some(None));
        assert_eq!(parse(def, "fsr3"), Some(Some(0)));
        assert_eq!(parse(def, "3"), Some(Some(0)));
        assert_eq!(parse(def, "fsr4"), Some(Some(1)));
        assert_eq!(parse(def, "4"), Some(Some(1)));
        assert_eq!(parse(def, "cyboman"), Some(Some(2)));
        assert_eq!(parse(def, "cyboman_exact"), Some(Some(2)));
        assert_eq!(parse(def, "cyboman_lite_exact"), Some(Some(3)));
        assert_eq!(parse(def, "cyboman_lossy"), None);

        let refl = SETTINGS.iter().find(|s| s.target == Target::FullSizeReflections).unwrap();
        assert_eq!(parse(refl, "default"), Some(None));
        assert_eq!(parse(refl, "off"), Some(Some(0)));
        assert_eq!(parse(refl, "on"), Some(Some(1)));
        set_full_size_reflections_state(full_size_reflections_state::NOT_ASKED);
        FULL_SIZE_REFLECTIONS.store(false, Ordering::Relaxed);
        assert_eq!(full_size_reflections_status(), "");
        FULL_SIZE_REFLECTIONS.store(true, Ordering::Relaxed);
        assert_eq!(full_size_reflections_status(), "on from the next start");
        set_full_size_reflections_state(full_size_reflections_state::ACTIVE);
        assert_eq!(full_size_reflections_status(), "active at global illumination quality High");
        set_full_size_reflections_state(full_size_reflections_state::SUPERSEDED);
        assert!(full_size_reflections_status().contains("Reflection resolution"));
        set_full_size_reflections_state(full_size_reflections_state::NOT_ASKED);
        FULL_SIZE_REFLECTIONS.store(false, Ordering::Relaxed);
    }

    #[test]
    fn tree_tessellation_defers_to_start_and_defaults_off() {
        let def = SETTINGS
            .iter()
            .find(|s| s.key == "tree_tessellation_enabled")
            .expect("tree_tessellation_enabled exists");
        let opt = Opt {
            def,
            wanted: None,
            running: None,
            queued: None,
            title: Some(1.0),
            env: None,
            staged: false,
        };
        assert!(matches!(opt.when(true), When::Start(_)));
        assert!(matches!(opt.when(false), When::Start(_)));
        assert_eq!(opt.text(None), "default (off)");
        assert_eq!(effective_block_value(def.key, None, false, false), Some(0.0));
        assert_eq!(effective_block_value(def.key, Some(1.0), false, false), Some(1.0));
    }

    #[test]
    fn keep_game_taa_defaults_on_to_preserve_upscaler_jitter() {
        assert!(super::parse_keep_game_taa(None));
        assert!(super::parse_keep_game_taa(Some("1")));
        assert!(super::parse_keep_game_taa(Some("true")));
        assert!(!super::parse_keep_game_taa(Some("0")));
        assert!(!super::parse_keep_game_taa(Some("off")));
        assert!(!super::parse_keep_game_taa(Some("FALSE")));
        assert_eq!(effective_block_value("taa", None, true, true), None);
        assert_eq!(effective_block_value("taa", None, true, false), Some(0.0));
        assert_eq!(effective_block_value("taa", Some(0.0), true, true), Some(0.0));
        assert_eq!(effective_block_value("taa", None, false, false), None);
    }

    #[test]
    #[cfg(windows)]
    fn ini_publication_retries_only_transient_locks_and_reuses_the_staged_file() {
        let path = std::env::temp_dir().join(format!("larp-ini-retry-{}.ini", std::process::id()));
        for (code, failures, expected) in [(5, 1, 2), (32, 2, 3), (33, 8, 4), (183, 1, 1)] {
            let mut attempts = 0;
            let mut staged = None;
            let result = super::save_ini_with(&path, "ready", |temp, destination| {
                assert_eq!(staged.get_or_insert_with(|| temp.to_owned()), temp);
                assert_eq!(std::fs::read_to_string(temp).unwrap(), "ready");
                attempts += 1;
                if attempts <= failures {
                    return Err(std::io::Error::from_raw_os_error(code));
                }
                std::fs::rename(temp, destination)
            });
            assert_eq!(attempts, expected);
            assert!(!staged.unwrap().exists());
            if failures < expected {
                result.unwrap();
                std::fs::remove_file(&path).unwrap();
            } else {
                assert_eq!(result.unwrap_err().raw_os_error(), Some(code));
                assert!(!path.exists());
            }
        }
    }

    #[test]
    fn world_init_restores_only_the_applied_object_distance() {
        let choice_index = |def: &Setting, text: &str| {
            def.choices.iter().position(|c| c.text == text)
        };
        let mut opts: Vec<Opt> = SETTINGS
            .iter()
            .map(|def| Opt {
                def,
                wanted: None,
                running: None,
                queued: None,
                title: is_draw_scale_controlled(def.key)
                    .then_some(if def.key == "small_cull_threshold" { 0.0 } else { 1.0 }),
                env: None,
                staged: false,
            })
            .collect();
        let mut block = [0u8; BLOCK_SIZE];
        for (choice, expected_lod, expected_grass, expected_cull) in [
            ("50%", 0.5, 0.5, 1.25),
            ("40%", 0.4, 0.4, 1.5),
        ] {
            let scale = opts.iter_mut().find(|o| o.def.key == "draw_scale").unwrap();
            scale.running = choice_index(scale.def, choice);
            let scale_val = scale.written();
            // SAFETY: a full block with the same fields as the title's.
            let draw = unsafe {
                apply_draw_scale(block.as_mut_ptr(), &opts, scale_val);
                AppliedDraw::read(block.as_ptr())
            };
            assert_eq!(
                (draw.lod_scale, draw.grass_lod, draw.small_cull_threshold),
                (expected_lod, expected_grass, expected_cull)
            );
            let mut lanes = [1.0; 4];
            draw.restore(&opts, &mut lanes[0]);
            assert_eq!(lanes, [expected_lod, 1.0, 1.0, 1.0]);
        }

        let scale = opts.iter_mut().find(|o| o.def.key == "draw_scale").unwrap();
        scale.running = None;
        // SAFETY: the same block, initially carrying a previous override.
        let default = unsafe { AppliedDraw::read(block.as_ptr()) };
        let mut live = 1.0;
        default.restore(&opts, &mut live);
        assert_eq!(live, 1.0);
        let lod = opts.iter_mut().find(|o| o.def.key == "lod_scale").unwrap();
        lod.running = choice_index(lod.def, "4");
        // SAFETY: the explicit field is in this block and wins over scaling.
        let explicit = unsafe {
            put(block.as_mut_ptr(), lod.def.target, lod.written().unwrap());
            apply_draw_scale(block.as_mut_ptr(), &opts, Some(0.5));
            AppliedDraw::read(block.as_ptr())
        };
        explicit.restore(&opts, &mut live);
        assert_eq!(live, 4.0);
        live = 0.75;
        explicit.restore(&opts, &mut live);
        assert_eq!(live, 0.75);
        opts.iter_mut().find(|o| o.def.key == "lod_scale").unwrap().running = None;
        live = 1.0;
        explicit.restore(&opts, &mut live);
        assert_eq!(live, 1.0);
    }

    #[test]
    fn world_init_honors_an_environment_scale_and_rejects_invalid_lod() {
        let mut opts: Vec<Opt> = SETTINGS
            .iter()
            .map(|def| Opt {
                def,
                wanted: None,
                running: None,
                queued: None,
                title: None,
                env: None,
                staged: false,
            })
            .collect();
        let scale = opts.iter_mut().find(|o| o.def.key == "draw_scale").unwrap();
        scale.env = Some(("75%".into(), 0.75));
        for (lod_scale, expected) in [(0.75, 0.75), (0.0, 1.0), (f32::NAN, 1.0), (5.0, 1.0)] {
            let draw = AppliedDraw { lod_scale, grass_lod: 1.0, small_cull_threshold: 0.0 };
            let mut live = 1.0;
            draw.restore(&opts, &mut live);
            assert_eq!(live, expected);
        }
    }

    #[test]
    fn saving_settings_preserves_other_staged_writes_and_cleans_up_failures() {
        let root = std::env::temp_dir().join(format!("larp-settings-staging-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("settings.ini");
        let staged = root.join("settings.ini.new");
        std::fs::write(&staged, "another writer").unwrap();
        super::save(&path, "first").unwrap();
        super::save(&path, "second").unwrap();
        let other = std::fs::read_to_string(&staged).ok();
        let contents = std::fs::read_to_string(&path).unwrap();
        let blocked = root.join("blocked.ini");
        std::fs::create_dir(&blocked).unwrap();
        let error = super::save(&blocked, "ignored");
        let entries = std::fs::read_dir(&root).unwrap().count();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(other.as_deref(), Some("another writer"));
        assert_eq!(contents, "second");
        assert!(error.is_err());
        assert_eq!(entries, 3);
    }

    #[test]
    fn sub_720p_16x9_resolutions_parse_from_settings_choices() {
        let res = SETTINGS.iter().find(|s| s.key == "resolution").expect("resolution");
        for (text, w, h) in [
            ("1024x576", 1024, 576),
            ("960x540", 960, 540),
        ] {
            let idx = super::parse(res, text)
                .flatten()
                .unwrap_or_else(|| panic!("{text} failed to parse"));
            assert_eq!(size_of(res.choices[idx].value), (w, h));
        }
    }

    #[test]
    fn resolve_settings_path_isolates_override_and_rejects_invalid() {
        let base = Path::new(r"C:\bc\data\7952987A\settings.ini");
        assert_eq!(super::resolve_settings_path(base, None), base);
        assert_eq!(super::resolve_settings_path(base, Some("")), base);
        assert_eq!(super::resolve_settings_path(base, Some("   ")), base);
        assert_eq!(super::resolve_settings_path(base, Some("bad\0path.ini")), base);
        let iso = r"C:\bc\data\runtime\std-seriess\settings.ini";
        assert_eq!(
            super::resolve_settings_path(base, Some(&format!("  {iso}  "))),
            PathBuf::from(iso)
        );
    }

    #[test]
    fn rt_change_refreshes_ultra_raster_shadow_backups() {
        assert!(super::setting_affected_by_mode_change(
            "rt_directional_shadows",
            Page::Untested,
            true,
            false,
            false
        ));
        assert!(super::setting_affected_by_mode_change(
            "directional_shadow_quality",
            Page::Untested,
            true,
            false,
            true
        ));
        assert!(super::setting_affected_by_mode_change(
            "local_shadow_quality",
            Page::Untested,
            true,
            false,
            true
        ));
        assert!(!super::setting_affected_by_mode_change(
            "directional_shadow_quality",
            Page::Untested,
            true,
            false,
            false
        ));
        assert!(super::setting_affected_by_mode_change(
            "ambient_lighting_quality",
            Page::Untested,
            false,
            true,
            true
        ));
    }

    #[test]
    fn motion_blur_floor_forces_safe_minimum_when_off_without_breaking_zero_opt_in() {
        let target = |key| SETTINGS.iter().find(|d| d.key == key).unwrap().target;
        let (on, limit, scale) = (
            target("motion_blur"),
            target("motion_blur_limit"),
            target("motion_blur_scale"),
        );
        let mut block = vec![0u8; BLOCK_SIZE];
        let ptr = block.as_mut_ptr();
        unsafe {
            put(ptr, on, 1.0);
            put(ptr, limit, 16.0);
            put(ptr, scale, 0.75);
            // Force floor while motion_blur = off even when limit/scale are non-zero.
            super::apply_motion_blur_floor_with(ptr, true, false);
            assert_eq!(get(ptr, on), Some(1.0));
            assert_eq!(get(ptr, limit), Some(1.0));
            assert_eq!(get(ptr, scale), Some(0.1_f32 as f64));
            // Respect LARP_MOTION_BLUR_ZERO=1 opt-in.
            put(ptr, on, 0.0);
            put(ptr, limit, 0.0);
            put(ptr, scale, 0.0);
            super::apply_motion_blur_floor_with(ptr, true, true);
            assert_eq!(get(ptr, on), Some(0.0));
            assert_eq!(get(ptr, limit), Some(0.0));
            assert_eq!(get(ptr, scale), Some(0.0));
        }
    }

    #[test]
    fn vram_stepped_tex_upgrades_respects_tiers_and_hysteresis() {
        const GIB: u64 = 1 << 30;
        let t16 = 100 * 140 * (1 << 20); // exact multiple of 100 (~13.7 GiB)
        let t12 = 100 * 100 * (1 << 20); // exact multiple of 100 (~9.8 GiB)
        // < 11 GiB -> title cap (0).
        assert_eq!(super::tex_upgrade_step(0, 8 * GIB, 4 * GIB, 7 * GIB), 0);
        // >= 15 GiB: rises to 20 below 66% (70-4), holds until 70%, drops to 10 below 80%.
        assert_eq!(super::tex_upgrade_step(0, 16 * GIB, t16 * 65 / 100, t16), 20);
        assert_eq!(super::tex_upgrade_step(0, 16 * GIB, t16 * 66 / 100, t16), 10);
        assert_eq!(super::tex_upgrade_step(20, 16 * GIB, t16 * 69 / 100, t16), 20);
        assert_eq!(super::tex_upgrade_step(20, 16 * GIB, t16 * 70 / 100, t16), 10);
        // 11..15 GiB: rises to 10 below 76% (80-4), holds until 80%, drops to 0 at >= 80%.
        assert_eq!(super::tex_upgrade_step(0, 12 * GIB, t12 * 75 / 100, t12), 10);
        assert_eq!(super::tex_upgrade_step(0, 12 * GIB, t12 * 76 / 100, t12), 0);
        assert_eq!(super::tex_upgrade_step(10, 12 * GIB, t12 * 79 / 100, t12), 10);
        assert_eq!(super::tex_upgrade_step(10, 12 * GIB, t12 * 80 / 100, t12), 0);
    }

    #[test]
    fn output_size_two_plane_flag_preserves_forced_4k_two_plane() {
        assert!(!super::output_size_two_plane_flag((3840, 2160), false));
        assert!(super::output_size_two_plane_flag((3840, 2160), true));
        assert!(super::output_size_two_plane_flag((3840, 1200), false));
        assert!(super::output_size_two_plane_flag((2560, 1440), false));
        assert!(super::output_size_two_plane_flag((1920, 1080), false));
    }

    #[test]
    fn save_ini_with_syncs_complete_file_and_cleans_temp_on_publish_error() {
        let dir = std::env::temp_dir().join(format!("larp-settings-sync-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.ini");

        super::save_ini_with(&path, "[picture]\nhdr = on\n", |tmp, dest| std::fs::rename(tmp, dest))
            .unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[picture]\nhdr = on\n");

        let err = super::save_ini_with(&path, "[picture]\nhdr = off\n", |_, _| {
            Err(std::io::Error::other("simulated publish failure"))
        });
        assert!(err.is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[picture]\nhdr = on\n");
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".new"))
            .collect();
        assert!(leftovers.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
