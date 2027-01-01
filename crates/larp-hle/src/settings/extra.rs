//! The new look's rows for what the layer reads at its start from
//! elsewhere than the settings file: the start options kept in the menu's
//! own file (read by `larp run` before the title starts, the environment
//! and the command line going first), the mouse and camera lines of
//! `controls.ini` (read by `crate::modules::gameinput`), and NVIDIA's
//! shader heap (read at the start, set by `larp nv-profile` as
//! Administrator).

use std::path::PathBuf;
use std::sync::Mutex;

use super::State;
use super::menu;

/// Where a start option is kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Store {
    /// The menu's own file, by its key.
    Menu,
    /// `controls.ini`, by its key.
    Controls,
    /// `settings.ini` (`[picture]`), e.g. `heat_haze` (`W8E-3`).
    SettingsIni,
}

/// A row the layer takes at its next start.
pub(super) struct Start {
    pub(super) key: &'static str,
    pub(super) store: Store,
    /// Its values as kept and the message key of each one's name (or the
    /// name itself when it has no key); the first is the default.
    pub(super) values: &'static [(&'static str, &'static str)],
    /// The variable or option of the command line that goes first.
    pub(super) first: Option<&'static str>,
}

const OFF_ON: &[(&str, &str)] = &[("0", "menu.choice.off"), ("1", "menu.choice.on")];
const ON_OFF: &[(&str, &str)] = &[("1", "menu.choice.on"), ("0", "menu.choice.off")];
const EDGE_BUTTON_CHOICES: &[(&str, &str)] = &[
    ("none", "menu.choice.off"),
    ("a", "A / Cross"),
    ("b", "B / Circle"),
    ("x", "X / Square"),
    ("y", "Y / Triangle"),
    ("lb", "LB / L1"),
    ("rb", "RB / R1"),
    ("ls", "LS / L3"),
    ("rs", "RS / R3"),
    ("view", "View / Share"),
    ("menu", "Menu / Options"),
    ("up", "D-pad up"),
    ("down", "D-pad down"),
    ("left", "D-pad left"),
    ("right", "D-pad right"),
];

/// Every start option, by its key in `LAYOUT` (`+key`).
pub(super) const STARTS: &[Start] = &[
    Start {
        key: "vehicle_auto_center",
        store: Store::Controls,
        values: &[("1", "menu.choice.on"), ("auto", "menu.choice.auto"), ("0", "menu.choice.off")],
        first: Some("LARP_VEHICLE_AUTO_CENTER"),
    },
    Start {
        key: "sensitivity",
        store: Store::Controls,
        values: &[("1", "1"), ("0.25", "0.25"), ("0.5", "0.5"), ("0.75", "0.75"), ("1.25", "1.25"), ("1.5", "1.5"), ("2", "2"), ("3", "3")],
        first: Some("LARP_MOUSE_SENS"),
    },
    Start { key: "invert_y", store: Store::Controls, values: OFF_ON, first: Some("LARP_MOUSE_INVERT_Y") },
    Start { key: "wheel_invert", store: Store::Controls, values: OFF_ON, first: Some("LARP_WHEEL_SCROLL_INVERT") },
    Start { key: "mouse_linear_look", store: Store::Controls, values: ON_OFF, first: Some("LARP_MOUSE_LINEAR_LOOK") },
    Start {
        key: "prompts",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("xbox", "Xbox"), ("playstation", "PlayStation"), ("nintendo", "Nintendo"), ("keys", "look.prompts.keys")],
        first: Some("LARP_PROMPTS"),
    },
    Start { key: "ds_triggers", store: Store::Menu, values: OFF_ON, first: Some("LARP_DS_TRIGGERS") },
    Start {
        key: "perf_overlay",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("1", "Compact"), ("2", "Full")],
        first: Some("LARP_PERF_OVERLAY"),
    },
    Start {
        key: "panel_style",
        store: Store::Menu,
        values: &[("sleek", "Sleek bar"), ("classic", "Classic text")],
        first: Some("LARP_PANEL_STYLE"),
    },
    Start {
        key: "panel_corner",
        store: Store::Menu,
        values: &[
            ("top-left", "Top left"),
            ("top-right", "Top right"),
            ("bottom-left", "Bottom left"),
            ("bottom-right", "Bottom right"),
        ],
        first: Some("LARP_PANEL_CORNER"),
    },
    Start {
        key: "panel_scale",
        store: Store::Menu,
        values: &[("100", "100%"), ("75", "75%"), ("125", "125%"), ("150", "150%")],
        first: Some("LARP_PANEL_SCALE"),
    },
    Start {
        key: "panel_opacity",
        store: Store::Menu,
        values: &[("50", "50%"), ("0", "0%"), ("25", "25%"), ("75", "75%"), ("90", "90%")],
        first: Some("LARP_PANEL_OPACITY"),
    },
    Start {
        key: "panel_color",
        store: Store::Menu,
        values: &[
            ("buttercream", "ButterCream"),
            ("black", "Black"),
            ("plum", "Plum"),
            ("graphite", "Graphite"),
            ("navy", "Navy"),
            ("petrol", "Petrol"),
            ("forest", "Forest"),
            ("wine", "Wine"),
            ("violet", "Violet"),
            ("brown", "Brown"),
            ("midnight", "Midnight"),
        ],
        first: Some("LARP_PANEL_COLOR"),
    },
    Start { key: "panel_small_detail", store: Store::Menu, values: ON_OFF, first: Some("LARP_PANEL_SMALL_DETAIL") },
    Start { key: "panel_advanced_info", store: Store::Menu, values: OFF_ON, first: Some("LARP_PANEL_ADVANCED_INFO") },
    Start {
        key: "shot_debug_info",
        store: Store::Menu,
        values: &[
            ("compact", "Compact"),
            ("f9", "Live F9 Box"),
            ("off", "Off"),
        ],
        first: Some("LARP_SHOT_DEBUG_INFO"),
    },
    Start {
        key: "overlay_theme",
        store: Store::Menu,
        values: &[
            ("buttercream", "ButterCream"),
            ("buttercream_bright", "Bright ButterCream"),
            ("buttercream_dark", "Dark ButterCream"),
            ("tokyo_hc", "Tokyo (High Contrast)"),
            ("vice_city", "Vice City"),
            ("matrix", "Matrix Green"),
            ("velvet", "Red Velvet"),
            ("midnight", "Vice Night"),
            ("obsidian", "Obsidian"),
            ("frosting", "Light Frosting"),
        ],
        first: Some("LARP_OVERLAY_THEME"),
    },
    Start { key: "advisor", store: Store::Menu, values: ON_OFF, first: Some("LARP_NO_ADVISOR") },
    Start {
        key: "display_mode",
        store: Store::Menu,
        values: &[("windowed", "look.display.windowed"), ("borderless", "look.display.borderless")],
        first: Some("LARP_DISPLAY_MODE"),
    },
    Start { key: "stretch", store: Store::Menu, values: OFF_ON, first: Some("LARP_STRETCH") },
    Start {
        key: "stream_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("2000", "2000 MB"), ("3000", "3000 MB"), ("4000", "4000 MB"), ("5000", "5000 MB"), ("6000", "6000 MB")],
        first: Some("--stream-budget"),
    },
    Start {
        key: "card_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("4096", "4096 MB"), ("6144", "6144 MB"), ("8192", "8192 MB"), ("10240", "10240 MB"), ("12288", "12288 MB")],
        first: Some("--card-budget"),
    },
    Start { key: "dlss_nr", store: Store::Menu, values: OFF_ON, first: Some("LARP_DLSS_NR") },
    Start {
        key: "dlss_nr_scale",
        store: Store::Menu,
        values: &[
            ("67", "67% (Default)"),
            ("50", "50% (Fastest)"),
            ("75", "75% (Sharp)"),
            ("100", "100% (Native)"),
        ],
        first: Some("LARP_DLSS_NR_SCALE"),
    },
    Start {
        key: "dlss_nr_style",
        store: Store::Menu,
        values: &[
            ("natural", "Natural"),
            ("standard", "Standard"),
            ("cinematic", "Cinematic"),
        ],
        first: Some("LARP_DLSS_NR_STYLE"),
    },
    Start {
        key: "dlss_nr_intensity",
        store: Store::Menu,
        values: &[
            ("1.00", "100%"),
            ("0.80", "80%"),
            ("0.60", "60%"),
            ("0.40", "40%"),
            ("0.20", "20%"),
        ],
        first: Some("LARP_DLSS_NR_INTENSITY"),
    },
    Start {
        key: "heat_haze",
        store: Store::SettingsIni,
        values: ON_OFF,
        first: Some("LARP_HEAT_HAZE"),
    },
    Start {
        key: "legacy_bary_mode",
        store: Store::Menu,
        values: &[("fast", "Fast (Zero-GS)"), ("exact", "Accurate (Exact)")],
        first: Some("LARP_LEGACY_BARY"),
    },
    Start {
        key: "legacy_skip_shadow_mesh",
        store: Store::Menu,
        values: &[("off", "Off (Stock)"), ("far", "Far Cascades (2+3)"), ("mid", "Mid+Far (1+2+3)")],
        first: Some("LARP_SKIP_SHADOW_MESH"),
    },
    Start {
        key: "legacy_skip_grass",
        store: Store::Menu,
        values: OFF_ON,
        first: Some("LARP_LEGACY_SKIP_GRASS"),
    },
    Start {
        key: "legacy_nan_scrub",
        store: Store::Menu,
        values: OFF_ON,
        first: Some("LARP_NAN_SCRUB"),
    },
    Start {
        key: "native_input",
        store: Store::Menu,
        values: ON_OFF,
        first: Some("LARP_NATIVE_INPUT"),
    },
    Start {
        key: "upscaler_sharpener",
        store: Store::Menu,
        values: &[("rcas", "RCAS"), ("cas", "CAS"), ("nis", "NIS")],
        first: Some("LARP_SHARPEN_MODE"),
    },
    Start {
        key: "raw_reflections",
        store: Store::Menu,
        values: OFF_ON,
        first: Some("LARP_RR_RAW"),
    },
    Start {
        key: "texture_sharpness",
        store: Store::Menu,
        values: &[("sharp", "Sharp"), ("soft", "Soft"), ("off", "Off")],
        first: Some("LARP_TEXTURE_SHARPNESS"),
    },
    Start {
        key: "color_filter",
        store: Store::Menu,
        values: &[
            ("0", "0%"),
            ("10", "10%"),
            ("20", "20%"),
            ("30", "30%"),
            ("40", "40%"),
            ("50", "50%"),
            ("60", "60%"),
            ("70", "70%"),
            ("80", "80%"),
            ("90", "90%"),
            ("100", "100%"),
        ],
        first: Some("LARP_COLOR_FILTER"),
    },
    Start {
        key: "phone_touch",
        store: Store::Menu,
        values: OFF_ON,
        first: Some("LARP_PHONE_TOUCH"),
    },
    Start { key: "dark_edges", store: Store::Menu, values: ON_OFF, first: Some("LARP_DARK_EDGES") },
    Start { key: "depth_of_field", store: Store::Menu, values: ON_OFF, first: Some("LARP_DEPTH_OF_FIELD") },
    Start { key: "no_aim_vignette", store: Store::Menu, values: OFF_ON, first: Some("LARP_NO_AIM_VIGNETTE") },
    Start { key: "screenfx_vignette", store: Store::Menu, values: ON_OFF, first: Some("LARP_SCREENFX_VIGNETTE") },
    Start { key: "screenfx_grain", store: Store::Menu, values: ON_OFF, first: Some("LARP_SCREENFX_GRAIN") },
    Start { key: "screenfx_flares", store: Store::Menu, values: ON_OFF, first: Some("LARP_SCREENFX_FLARES") },
    Start { key: "screenfx_ca", store: Store::Menu, values: ON_OFF, first: Some("LARP_SCREENFX_CA") },
    Start {
        key: "luma_sharpen",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("0.25", "0.25"), ("0.5", "0.50"), ("0.75", "0.75"), ("1", "1.00"), ("1.5", "1.50"), ("2", "2.00")],
        first: Some("LARP_LUMASHARPEN"),
    },
    Start {
        key: "vibrance",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("-0.5", "-0.50"), ("-0.25", "-0.25"), ("0.15", "+0.15"), ("0.25", "+0.25"), ("0.5", "+0.50"), ("0.75", "+0.75"), ("1", "+1.00")],
        first: Some("LARP_VIBRANCE"),
    },
    Start { key: "vsync", store: Store::Menu, values: OFF_ON, first: Some("LARP_VSYNC") },
    Start { key: "present_vsync", store: Store::Menu, values: OFF_ON, first: Some("LARP_PRESENT_VSYNC") },
    Start { key: "no_tearing", store: Store::Menu, values: OFF_ON, first: Some("LARP_NO_TEARING") },
    Start { key: "ds_speaker", store: Store::Menu, values: OFF_ON, first: Some("LARP_DS_SPEAKER") },
    Start {
        key: "ds_speaker_route",
        store: Store::Menu,
        values: &[("both", "Pad + Main"), ("pad_only", "Pad only"), ("main_only", "Main only")],
        first: Some("LARP_DS_SPEAKER_ROUTE"),
    },
    Start { key: "ds_haptics", store: Store::Menu, values: ON_OFF, first: Some("LARP_DS_HAPTICS") },
    Start { key: "ds_bt_haptics", store: Store::Menu, values: ON_OFF, first: Some("LARP_DS_BT_HAPTICS") },
    Start {
        key: "controls_mode",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("pad", "Controller"), ("mnk", "Mouse & KB")],
        first: Some("LARP_CONTROLS"),
    },
    Start {
        key: "dlss_rr_preset",
        store: Store::Menu,
        values: &[("default", "Default"), ("d", "Preset D"), ("e", "Preset E"), ("f", "Preset F")],
        first: Some("LARP_DLSS_RR_PRESET"),
    },
    Start {
        key: "dlss_rr_scale",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("0.5", "50%"), ("0.67", "67%"), ("0.75", "75%"), ("1", "100%")],
        first: Some("LARP_DLSS_RR_SCALE"),
    },
    Start { key: "aniso_16", store: Store::Menu, values: OFF_ON, first: Some("LARP_ANISO_16") },
    Start { key: "rain_fix", store: Store::Menu, values: OFF_ON, first: Some("LARP_RAIN_FIX") },
    Start { key: "weather_fix", store: Store::Menu, values: OFF_ON, first: Some("LARP_WEATHER_FIX") },
    Start { key: "frame_warp", store: Store::Menu, values: OFF_ON, first: Some("LARP_FRAME_WARP") },
    Start {
        key: "frame_warp_max_deg",
        store: Store::Menu,
        values: &[("6", "6°"), ("2", "2°"), ("4", "4°"), ("8", "8°"), ("12", "12°")],
        first: Some("LARP_FRAME_WARP_MAX_DEG"),
    },
    Start { key: "no_letterbox", store: Store::Menu, values: OFF_ON, first: Some("LARP_NO_LETTERBOX") },
    Start {
        key: "uw_cutscenes",
        store: Store::Menu,
        values: &[("original", "Original (16:9)"), ("fill", "Fill (zoom)")],
        first: Some("LARP_UW_CUTSCENES"),
    },
    Start { key: "uw_map", store: Store::Menu, values: OFF_ON, first: Some("LARP_UW_MAP") },
    Start { key: "ds_hid", store: Store::Menu, values: ON_OFF, first: Some("LARP_DS_HID") },
    Start { key: "gamepad_hide_cursor", store: Store::Menu, values: ON_OFF, first: Some("LARP_GAMEPAD_HIDE_CURSOR") },
    Start {
        key: "kb_throttle_ramp",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("smooth", "Smooth (160 ms)"), ("80", "80 ms"), ("160", "160 ms"), ("250", "250 ms"), ("400", "400 ms")],
        first: Some("LARP_KB_THROTTLE_RAMP"),
    },
    Start { key: "mnk_enabled", store: Store::Menu, values: ON_OFF, first: Some("LARP_MNK") },
    Start { key: "ds_wanted_lightbar", store: Store::Menu, values: OFF_ON, first: Some("LARP_DS_WANTED_LIGHTBAR") },
    Start { key: "xbox_view_tap_hold", store: Store::Menu, values: OFF_ON, first: Some("LARP_XBOX_VIEW_TAP_HOLD") },
    Start { key: "auto_sprint", store: Store::Menu, values: OFF_ON, first: Some("LARP_AUTO_SPRINT") },
    Start {
        key: "menu_key",
        store: Store::Menu,
        values: &[("f10", "F10"), ("f12", "F12"), ("home", "Home"), ("insert", "Insert"), ("end", "End"), ("pageup", "Page Up"), ("pagedown", "Page Down")],
        first: Some("LARP_MENU_KEY"),
    },
    Start {
        key: "panel_key",
        store: Store::Menu,
        values: &[("f9", "F9"), ("f12", "F12"), ("home", "Home"), ("insert", "Insert"), ("end", "End"), ("pageup", "Page Up"), ("pagedown", "Page Down")],
        first: Some("LARP_PANEL_KEY"),
    },
    Start {
        key: "first_person_key",
        store: Store::Menu,
        values: &[("f7", "F7"), ("f8", "F8"), ("f12", "F12"), ("home", "Home"), ("insert", "Insert"), ("end", "End"), ("pageup", "Page Up"), ("pagedown", "Page Down")],
        first: Some("LARP_FIRST_PERSON_KEY"),
    },
    Start {
        key: "edge_fnl",
        store: Store::Menu,
        values: EDGE_BUTTON_CHOICES,
        first: Some("LARP_EDGE_FNL"),
    },
    Start {
        key: "edge_fnr",
        store: Store::Menu,
        values: EDGE_BUTTON_CHOICES,
        first: Some("LARP_EDGE_FNR"),
    },
    Start {
        key: "menu_scale",
        store: Store::Menu,
        values: &[("100", "100%"), ("75", "75%"), ("85", "85%"), ("115", "115%"), ("125", "125%"), ("150", "150%")],
        first: Some("LARP_MENU_SCALE"),
    },
    Start { key: "hide_pipeline_banner", store: Store::Menu, values: OFF_ON, first: Some("LARP_HIDE_PIPELINE_BANNER") },
];

pub(super) fn start(key: &str) -> Option<usize> {
    STARTS.iter().position(|s| s.key == key)
}

/// Minimum dedicated VRAM required for Beer raw reflections (`+380 MB`) to
/// stay auto-enabled without explicit `LARP_RR_RAW=1` (`BNT-187`). Reuses
/// [`larp_gpu::LOW_VRAM_GUARD_BYTES`] (`7 GiB`).
pub const RAW_REFLECTIONS_MIN_VRAM_BYTES: u64 = larp_gpu::LOW_VRAM_GUARD_BYTES;

/// Returns whether Beer raw reflections fit the adapter's dedicated VRAM
/// unless explicitly forced on via `LARP_RR_RAW=1|on|true|yes`.
pub fn raw_reflections_vram_ok(vram_bytes: Option<u64>, env_override: Option<&str>) -> bool {
    larp_gpu::low_vram_guard_ok(vram_bytes, env_override)
}

/// Evaluates whether `Raw Reflections` should run: default OFF (`menu_on=false`) because
/// Beer's disabled title spatial filter (`spatial_store=0`) introduces glossy-floor 1-spp
/// sparkle under DLSS-RR (`BNT-204`/`BNT-205`, +6.7% FPS when off). Auto-gated strictly
/// to active DLSS + Ray Reconstruction; opt-in via F10 or `LARP_RR_RAW=1`.
pub fn raw_reflections_active(
    dlss_on: bool,
    rr_on: bool,
    env_override: Option<&str>,
    menu_on: bool,
) -> bool {
    if !dlss_on || !rr_on {
        return false;
    }
    if let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        return match raw.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => menu_on,
        };
    }
    menu_on
}

/// Human-readable live gating status shown in the F10 info pane for `raw_reflections`.
pub(super) fn raw_reflections_status_note(s: &State) -> String {
    let dlss_on = s
        .opts
        .iter()
        .find(|o| o.def.key == "upscaler")
        .is_some_and(|o| {
            o.env
                .as_ref()
                .map(|(_, v)| *v == 1.0)
                .unwrap_or_else(|| o.wanted.is_some_and(|i| o.def.choices[i].text.eq_ignore_ascii_case("dlss")))
        });
    let rr_on = s
        .opts
        .iter()
        .find(|o| o.def.key == "ray_reconstruction")
        .is_some_and(|o| {
            o.env
                .as_ref()
                .map(|(_, v)| *v != 0.0)
                .unwrap_or_else(|| o.wanted.is_some_and(|i| !o.def.choices[i].text.eq_ignore_ascii_case("off")))
        });
    let env_override = std::env::var("LARP_RR_RAW").ok();
    let menu_on = start("raw_reflections").is_some_and(|idx| current(s, idx) == 1);
    let vram_bytes = larp_gpu::probe_max_vram_bytes();
    if !dlss_on || !rr_on {
        "Gated\tInactive until both DLSS and Ray Reconstruction are active.".to_owned()
    } else if !raw_reflections_vram_ok(vram_bytes, env_override.as_deref()) {
        "Gated\tAuto-disabled on <=6 GiB VRAM GPUs to prevent OOM/TDR (+380 MB); set LARP_RR_RAW=1 to force.".to_owned()
    } else if raw_reflections_active(dlss_on, rr_on, env_override.as_deref(), menu_on) {
        "Active\tOpt-in full-res raw RT reflections fed directly to DLSS Ray Reconstruction (may sparkle on glossy concrete, BNT-204/205); set Off or LARP_RR_RAW=0 for stock filter.".to_owned()
    } else {
        "Off (default)\tStock title spatial reflection filter feeds DLSS Ray Reconstruction (cleanest & fastest); set On or LARP_RR_RAW=1 to opt in.".to_owned()
    }
}

/// Human-readable live status badge and detail note for official signed DLSS 5 Neural Rendering.
pub(super) fn dlss_nr_status_row() -> (String, String, larp_gpu::dlssnr::StatusKind) {
    use larp_gpu::dlssnr::StatusKind;
    let st = larp_gpu::dlssnr::status();
    let (short, heading) = match st.state {
        StatusKind::Active => (format!("Active ({})", st.scale_label), "Active"),
        StatusKind::OffReady => ("Off (Ready)".to_owned(), "Ready"),
        StatusKind::UnavailableNonNvidia => ("NVIDIA RTX 50 Only".to_owned(), "Unavailable"),
        StatusKind::UnavailableArch => ("Requires RTX 50".to_owned(), "Unavailable"),
        StatusKind::UnavailableDriver => ("Driver 610.88+ Req.".to_owned(), "Unavailable"),
        StatusKind::UnavailableMissingDll => ("DLL Missing".to_owned(), "Unavailable"),
        StatusKind::SkippedFgConflict => ("Paused (FG Conflict)".to_owned(), "Skipped"),
        StatusKind::DisabledOom => ("Disabled (VRAM OOM)".to_owned(), "Disabled"),
        StatusKind::Backoff => ("Backoff (Retrying)".to_owned(), "Backoff"),
    };
    let note = if st.detail.is_empty() {
        heading.to_owned()
    } else {
        format!("{heading}\t{}", st.detail)
    };
    (short, note, st.state)
}

/// A value's name as shown.
pub(super) fn name(text: &'static str) -> &'static str {
    larp_core::i18n::lookup(text).unwrap_or(text)
}

/// The `controls.ini` the layer reads: the first of its places that is
/// there (as `crate::modules::gameinput` looks), else one beside larp.exe.
fn controls_path() -> PathBuf {
    let mut places = Vec::new();
    if let Ok(p) = std::env::var("LARP_CONTROLS_INI")
        && !p.trim().is_empty()
    {
        places.push(PathBuf::from(p.trim()));
    }
    let exe = std::env::current_exe().ok();
    if let Some(root) = exe.as_deref().and_then(|e| e.parent()).and_then(|p| p.parent()) {
        places.push(root.join("controls.ini"));
        places.push(root.join("data").join("7952987A").join("controls.ini"));
    }
    let beside = exe.as_deref().and_then(|e| e.parent()).map(|b| b.join("controls.ini"));
    places.extend(beside.clone());
    if let Ok(cwd) = std::env::current_dir() {
        places.push(cwd.join("controls.ini"));
    }
    places.into_iter().find(|p| p.is_file()).or(beside).unwrap_or_else(|| PathBuf::from("controls.ini"))
}

fn controls_value(key: &str) -> Option<String> {
    let text = std::fs::read_to_string(controls_path()).ok()?;
    text.lines().find_map(|l| {
        let t = l.split([';', '#']).next()?.trim();
        let (k, v) = t.split_once('=')?;
        k.trim().eq_ignore_ascii_case(key).then(|| v.trim().to_owned())
    })
}

/// Persists a `controls.ini` key for callers outside `settings/` (e.g., F8 `vehicle_auto_center`, `Q-0.7`).
#[cfg(not(test))]
pub(crate) fn persist_controls_value(key: &str, to: &str) -> std::io::Result<()> {
    set_controls_value(key, to)
}

/// `key = to` in `controls.ini`, its other lines kept.
fn set_controls_value(key: &str, to: &str) -> std::io::Result<()> {
    let path = controls_path();
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let mut found = false;
    let mut out: Vec<String> = text
        .lines()
        .map(|l| {
            let k = l.split([';', '#']).next().unwrap_or("").split_once('=').map(|(k, _)| k.trim().to_owned());
            if k.is_some_and(|k| k.eq_ignore_ascii_case(key)) {
                found = true;
                format!("{key} = {to}")
            } else {
                l.to_owned()
            }
        })
        .collect();
    if !found {
        out.push(format!("{key} = {to}"));
    }
    std::fs::write(path, out.join("\r\n") + "\r\n")
}

/// The index of a start option's value as kept (0, the default, when not kept).
pub(super) fn current(s: &State, i: usize) -> usize {
    let o = &STARTS[i];
    if o.key == "dlss_nr" {
        return usize::from(larp_gpu::dlssnr::enabled());
    }
    if o.key == "dlss_nr_scale" {
        return match larp_gpu::dlssnr::nr_scale_quarters() {
            Some(2) => 1,
            Some(3) => 2,
            Some(4) => 3,
            _ => 0,
        };
    }
    if o.key == "dlss_nr_style" {
        return match larp_gpu::dlssnr::style() {
            larp_gpu::dlssnr::STYLE_STANDARD => 1,
            larp_gpu::dlssnr::STYLE_CINEMATIC => 2,
            _ => 0,
        };
    }
    if o.key == "dlss_nr_intensity" {
        let cur = larp_gpu::dlssnr::intensity();
        return o
            .values
            .iter()
            .enumerate()
            .filter_map(|(idx, (raw, _))| raw.parse::<f32>().ok().map(|v| (idx, (v - cur).abs())))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(idx, _)| idx);
    }
    if o.key == "heat_haze" {
        let kept = s.heat_haze_env.or(s.heat_haze_wanted).unwrap_or(true);
        return usize::from(!kept);
    }
    let kept = match o.store {
        Store::Menu => menu::value(s, o.key),
        Store::Controls => controls_value(o.key),
        Store::SettingsIni => None,
    }
    .or_else(|| {
        if !super::sync::enabled() {
            return None;
        }
        let var = o.first.filter(|f| !f.starts_with("--"))?;
        let raw = std::env::var(var).ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        if o.key == "advisor" {
            return Some(if trimmed == "1" { "0" } else { "1" }.to_owned());
        }
        Some(trimmed.to_ascii_lowercase())
    });
    kept.and_then(|k| o.values.iter().position(|(v, _)| *v == k)).unwrap_or(0)
}

/// Whether what goes first (the environment, the command line) fixes the option.
pub(super) fn fixed(i: usize) -> bool {
    match STARTS[i].first {
        Some(first) if first.starts_with("--") => std::env::args().any(|a| a == first || a.starts_with(&format!("{first}="))),
        Some(var) => {
            !super::sync::enabled()
                && std::env::var_os(var).is_some_and(|v| !v.is_empty())
                && !SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).contains(&var)
        }
        None => false,
    }
}

/// The variables `larp run` set from the menu's file (not fixed by the user).
static SET_BY_MENU: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Notes that `var` was set from the menu's file at the start.
pub fn set_by_menu(var: &'static str) {
    SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).push(var);
}

/// Whether a `STARTS` row has a change waiting for the next start.
pub(super) fn pending(s: &State, i: usize) -> bool {
    // `FN2-INP.3`: `heat_haze` is live (zero restart / zero shader-cache invalidation).
    let _ = (s, i);
    false
}

/// A start option set to its value `to` and kept.
pub(super) fn set(s: &mut State, i: usize, to: usize) {
    let o = &STARTS[i];
    let value = o.values[to].0;
    if o.store == Store::SettingsIni && o.key == "heat_haze" {
        let kept = value == "1";
        let ini_val = if kept { "on" } else { "off" };
        s.heat_haze_wanted = Some(kept);
        s.heat_haze_running = kept;
        larp_gpu::ask_heat_haze(kept);
        s.file.set("heat_haze", ini_val, larp_game::settings::Page::Picture);
        s.sync.record("heat_haze", ini_val);
        let saved = if !s.writable {
            format!("not written to {}: it did not read at the start", s.path.display())
        } else {
            match super::save(&s.path, &s.file.text()) {
                Ok(()) => format!("written to {}", s.path.display()),
                Err(e) => format!("not written to {} ({e})", s.path.display()),
            }
        };
        println!("settings       menu: heat_haze (live) -> {ini_val}; {saved}");
        return;
    }
    match o.store {
        Store::Menu => menu::set_value(
            s,
            o.key,
            (o.key == "display_mode" || (to != 0 && !value.is_empty())).then_some(value),
        ),
        Store::Controls => {
            if o.key == "mouse_linear_look" {
                let _ = crate::modules::gameinput::mouse::set_linear_look(value == "1");
            } else if let Err(e) = set_controls_value(o.key, value) {
                println!("settings       menu: controls.ini not written ({e})");
            }
        }
        Store::SettingsIni => return,
    }
    s.sync.record(o.key, value);
    if matches!(o.key, "dark_edges" | "depth_of_field") {
        larp_gpu::postfx::notify_live_fx(o.key, value == "1");
        println!("settings       menu: {} (live) -> {}", o.key, name(o.values[to].1));
        return;
    }
    if o.key == "dlss_nr" {
        larp_gpu::dlssnr::set_live_enabled(value == "1");
        println!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return;
    }
    if o.key == "dlss_nr_scale" {
        larp_gpu::dlssnr::ask_scale_quarters(larp_gpu::dlssnr::parse_nr_scale_quarters(Some(value)));
        println!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return;
    }
    if o.key == "dlss_nr_style" {
        larp_gpu::dlssnr::ask_style(larp_gpu::dlssnr::parse_style(Some(value)));
        println!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return;
    }
    if o.key == "dlss_nr_intensity" {
        larp_gpu::dlssnr::ask_intensity(value.parse::<f64>().ok());
        println!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return;
    }
    if o.key == "overlay_theme" {
        larp_gpu::overlay::set_theme(value);
        println!("settings       menu: overlay_theme -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "panel_style" {
        larp_gpu::overlay::perf::set_panel_style(value);
        println!("settings       menu: panel_style -> {}", name(o.values[to].1));
        return;
    }
    if matches!(
        o.key,
        "panel_corner"
            | "panel_scale"
            | "panel_opacity"
            | "panel_color"
            | "panel_small_detail"
            | "panel_advanced_info"
    ) {
        larp_gpu::overlay::panels::set(o.key, value);
        if o.key == "panel_corner" {
            let (r, b) = larp_gpu::overlay::panels::sides();
            larp_gpu::overlay::perf::set_corner(r, b);
        }
        println!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return;
    }
    if o.key == "perf_overlay" {
        let mode = value.parse::<u8>().unwrap_or(0).min(2);
        larp_gpu::overlay::perf::set_mode(mode);
        println!("settings       menu: perf_overlay -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "screenfx_vignette" {
        crate::screenfx::set(crate::screenfx::Effect::Vignette, value == "0");
        println!("settings       menu: screenfx_vignette -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "screenfx_grain" {
        crate::screenfx::set(crate::screenfx::Effect::FilmGrain, value == "0");
        println!("settings       menu: screenfx_grain -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "screenfx_flares" {
        crate::screenfx::set(crate::screenfx::Effect::LensFlares, value == "0");
        println!("settings       menu: screenfx_flares -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "screenfx_ca" {
        crate::screenfx::set(crate::screenfx::Effect::ChromaticAberration, value == "0");
        println!("settings       menu: screenfx_ca -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "ds_bt_haptics" {
        crate::modules::gameinput::set_bt_haptics(value == "1");
        println!("settings       menu: ds_bt_haptics -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "ds_wanted_lightbar" {
        crate::modules::gameinput::set_wanted_lightbar(value == "1");
        println!("settings       menu: ds_wanted_lightbar -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "xbox_view_tap_hold" {
        crate::modules::gameinput::set_xbox_view_tap_hold(value == "1");
        println!("settings       menu: xbox_view_tap_hold -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "auto_sprint" {
        crate::modules::gameinput::padcfg::set_auto_sprint(value == "1");
        println!("settings       menu: auto_sprint -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "menu_key" {
        crate::modules::gameinput::set_menu_key(value);
        println!("settings       menu: menu_key -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "panel_key" {
        crate::modules::gameinput::set_panel_key(value);
        println!("settings       menu: panel_key -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "first_person_key" {
        crate::modules::gameinput::set_first_person_key(value);
        println!("settings       menu: first_person_key -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "edge_fnl" {
        crate::modules::gameinput::padcfg::set_edge_fnl(value);
        println!("settings       menu: edge_fnl -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "edge_fnr" {
        crate::modules::gameinput::padcfg::set_edge_fnr(value);
        println!("settings       menu: edge_fnr -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "menu_scale" {
        super::look::set_menu_scale(value.parse::<f32>().unwrap_or(100.0) / 100.0);
        println!("settings       menu: menu_scale -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "hide_pipeline_banner" {
        larp_gpu::overlay::set_hide_pipeline_banner(value == "1");
        println!("settings       menu: hide_pipeline_banner -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "shot_debug_info" {
        larp_gpu::screenshot::set_debug_info_mode(value);
        println!("settings       menu: shot_debug_info -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "display_mode" {
        // Also at once, as Alt+Enter does, and refresh F10 painted size cleanly (`W22E-3`).
        let now = larp_gpu::set_borderless(value == "borderless");
        super::look::force_refresh();
        println!("settings       menu: display_mode -> {}{}", name(o.values[to].1), if now { "" } else { " at the next start" });
        return;
    }
    if o.key == "prompts" {
        #[cfg(windows)]
        {
            use larp_game::prompts::{PromptMode, Style};
            let mode = match value {
                "xbox" => PromptMode::Fixed(Style::Xbox),
                "playstation" => PromptMode::Fixed(Style::PlayStation),
                "nintendo" => PromptMode::Fixed(Style::Nintendo),
                "keys" => PromptMode::Fixed(Style::KeyCaps),
                _ => PromptMode::Auto,
            };
            larp_game::prompts::hook::set_mode(mode);
        }
        println!("settings       menu: prompts -> {}", name(o.values[to].1));
        return;
    }
    println!("settings       menu: {} at the next start -> {}", o.key, name(o.values[to].1));
}

// ---------------------------------------------------------------- restart

/// Starts larp again cleanly through `lifecycle::end_title` + `relaunch_without_env`
/// (`27-cnf-kittygasm ae21fca`), flushing saves/playtime/pipeline cache and waiting for
/// this process to exit before the new instance starts.
pub(super) fn restart() -> bool {
    if std::env::current_exe().is_err() {
        return false;
    }
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let removed: Vec<&'static str> = SET_BY_MENU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .collect();
    println!("settings       menu: restarting cleanly");
    crate::modules::lifecycle::end_title(
        "F10 menu restart",
        Box::new(move || crate::modules::lifecycle::relaunch_without_env(args, removed)),
    );
    true
}

/// Ends the title cleanly from the F10 menu (`27-cnf-kittygasm ae21fca`).
#[allow(dead_code)]
pub(super) fn quit() {
    println!("settings       menu: quitting cleanly");
    crate::modules::lifecycle::end_title("F10 menu quit", Box::new(|| {}));
}

// ------------------------------------------------------------ shader heap

/// NVIDIA's shader heap for larp.exe as read at the start: none if it
/// could not be read (no NVIDIA driver), else the profile's size in MiB
/// (none: the driver's default, 512).
static HEAP: Mutex<Option<Option<u32>>> = Mutex::new(None);

/// The shader heap as `larp run` read it at the start.
pub fn shader_heap_is(read: Option<Option<u32>>) {
    *HEAP.lock().unwrap_or_else(|e| e.into_inner()) = read;
}

pub(super) fn heap() -> Option<Option<u32>> {
    *HEAP.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sizes `larp nv-profile` sets.
pub(super) const HEAPS: [u32; 2] = [1024, 2048];

/// The heap's size asked of `larp nv-profile` in this run, if any.
static ASKED: Mutex<Option<u32>> = Mutex::new(None);

pub(super) fn asked() -> Option<u32> {
    *ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteW(
        hwnd: *mut std::ffi::c_void,
        verb: *const u16,
        file: *const u16,
        params: *const u16,
        dir: *const u16,
        show: i32,
    ) -> isize;
}

/// Runs `larp nv-profile --mb <mb>` as Administrator (Windows asks first)
/// for larp.exe and the title's executable. True if it was started.
pub(super) fn set_heap(mb: u32) -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let mut params = format!("nv-profile --mb {mb}");
    // `larp run <title exe> ...`: the title's executable by its name.
    if let Some(title) = std::env::args().nth(2).as_deref().and_then(|a| std::path::Path::new(a).file_name().map(|n| n.to_string_lossy().into_owned()))
        && title.to_ascii_lowercase().ends_with(".exe")
    {
        params.push_str(&format!(" --exe \"{title}\""));
    }
    let wide = |t: &str| t.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (verb, file, params) = (wide("runas"), wide(&exe.to_string_lossy()), wide(&params));
    // SAFETY: zero-ended strings that live through the call; no window.
    let r = unsafe { ShellExecuteW(std::ptr::null_mut(), verb.as_ptr(), file.as_ptr(), params.as_ptr(), std::ptr::null(), 0) };
    let started = r > 32;
    if started {
        *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(mb);
    }
    println!("settings       menu: shader heap {mb} MiB {}", if started { "asked as Administrator" } else { "not asked (refused)" });
    started
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_start_option_has_a_default_first_and_distinct_values() {
        for o in STARTS {
            let mut seen: Vec<&str> = Vec::new();
            for (v, _) in o.values {
                assert!(!seen.contains(v), "{}: {v} twice", o.key);
                seen.push(v);
            }
        }
    }

    #[test]
    fn raw_reflections_is_default_off_opt_in_gated_to_dlss_plus_rr() {
        let rr = &STARTS[start("raw_reflections").expect("raw_reflections in STARTS")];
        assert_eq!(rr.values[0].0, "0");
        assert_eq!(rr.first, Some("LARP_RR_RAW"));

        assert!(!raw_reflections_active(false, false, None, true));
        assert!(!raw_reflections_active(true, false, None, true));
        assert!(!raw_reflections_active(false, true, None, true));
        assert!(raw_reflections_active(true, true, None, true));
        assert!(!raw_reflections_active(true, true, None, false));
        assert!(!raw_reflections_active(true, true, Some("0"), true));
        assert!(!raw_reflections_active(true, true, Some("off"), true));
        assert!(!raw_reflections_active(true, true, Some("auto"), false));
        assert!(raw_reflections_active(true, true, Some("auto"), true));
        assert!(raw_reflections_active(true, true, Some("1"), false));
        // BNT-187: auto-gate <=6 GiB GPUs off unless explicitly forced on.
        assert!(!raw_reflections_vram_ok(Some(6 << 30), None));
        assert!(!raw_reflections_vram_ok(Some(6 << 30), Some("auto")));
        assert!(!raw_reflections_vram_ok(Some(5_900 * (1 << 20)), None));
        assert!(raw_reflections_vram_ok(Some(6 << 30), Some("1")));
        assert!(raw_reflections_vram_ok(Some(6 << 30), Some("on")));
        assert!(raw_reflections_vram_ok(Some((7 << 30) + (700 << 20)), None));
        assert!(raw_reflections_vram_ok(Some(12 << 30), None));
        assert!(raw_reflections_vram_ok(None, None));
        assert!(raw_reflections_vram_ok(Some(0), None));

        let sharp = &STARTS[start("upscaler_sharpener").expect("upscaler_sharpener")];
        assert_eq!(sharp.values.iter().map(|v| v.0).collect::<Vec<_>>(), vec!["rcas", "cas", "nis"]);

        let cf = &STARTS[start("color_filter").expect("color_filter")];
        assert_eq!(cf.values[0], ("0", "0%"));
        assert_eq!(cf.values.last().copied(), Some(("100", "100%")));
        assert_eq!(cf.values.len(), 11);

        let ts = &STARTS[start("texture_sharpness").expect("texture_sharpness")];
        assert_eq!(ts.values.iter().map(|v| v.0).collect::<Vec<_>>(), vec!["sharp", "soft", "off"]);
    }

    #[test]
    fn starts_match_settings_schema_and_restart_forwarding() {
        use larp_game::settings::{
            SETTINGS_SCHEMA, SettingStore, map_menu_ini_value, restart_forwarded_env_vars,
            setting_def,
        };
        use std::collections::HashSet;

        let forwarded: HashSet<&str> = restart_forwarded_env_vars()
            .into_iter()
            .map(|e| e.key)
            .collect();

        let mut start_keys = HashSet::new();
        for o in STARTS {
            assert!(start_keys.insert(o.key), "duplicate STARTS key: {}", o.key);
            let def = setting_def(o.key)
                .unwrap_or_else(|| panic!("STARTS key `{}` missing from SETTINGS_SCHEMA", o.key));
            let expected_store = match o.store {
                Store::Menu => SettingStore::MenuStyle,
                Store::Controls => SettingStore::ControlsIni,
                Store::SettingsIni => SettingStore::SettingsIni,
            };
            assert_eq!(def.store, expected_store, "store mismatch for {}", o.key);
            let expected_env = o.first.filter(|f| !f.starts_with("--")).unwrap_or("");
            assert_eq!(def.env, expected_env, "env mismatch for {}", o.key);
            assert!(!def.consumer_id.is_empty(), "empty consumer_id for {}", o.key);

            if o.store == Store::Menu && !expected_env.is_empty() {
                assert!(
                    forwarded.contains(o.key),
                    "Store::Menu key `{}` ({expected_env}) is NOT forwarded by restart_forwarded_env_vars()",
                    o.key
                );
                let any_mapped = o
                    .values
                    .iter()
                    .any(|(raw, _)| map_menu_ini_value(o.key, raw).is_some());
                assert!(
                    any_mapped,
                    "map_menu_ini_value(`{}`) returned None for every declared value",
                    o.key
                );
                assert_eq!(
                    map_menu_ini_value(o.key, "__invalid_sentinel__"),
                    None,
                    "map_menu_ini_value(`{}`) accepted invalid sentinel",
                    o.key
                );
            }
        }

        // Bidirectional check: every MenuStyle / ControlsIni schema entry must exist in STARTS.
        for def in SETTINGS_SCHEMA {
            if matches!(
                def.store,
                SettingStore::MenuStyle | SettingStore::ControlsIni
            ) {
                assert!(
                    start_keys.contains(def.key),
                    "SETTINGS_SCHEMA entry `{}` ({:?}) missing from extra::STARTS",
                    def.key,
                    def.store
                );
            }
        }

        // Explicit verification of the 6 previously drifted Store::Menu keys.
        for key in [
            "panel_advanced_info",
            "upscaler_sharpener",
            "raw_reflections",
            "texture_sharpness",
            "color_filter",
            "phone_touch",
        ] {
            assert!(start_keys.contains(key), "missing {key} in STARTS");
            assert!(forwarded.contains(key), "missing {key} in restart_forwarded_env_vars()");
        }
    }
}
