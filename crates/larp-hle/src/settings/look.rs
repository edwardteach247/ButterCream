//! The settings menu's new look, as Darner's F1 menu draws it: the whole
//! picture in a plum gradient, the tabs along the top, the rows of the tab
//! on the left and what the row picked does on the right. The rows, their
//! values and what changing them does are the menu's (`super::menu`); this
//! file says which tab and section a row is in and how it all looks.
//!
//! Painted on the processor with GDI (Bahnschrift and Verdana) into a
//! picture the size of the output only when something changes, and blended
//! over the game by each pixel's alpha (`larp_gpu::overlay`): the
//! background 20% see-through, the text and the controls solid. The layout
//! is that of a 1920 x 1080 reference, scaled and kept in a 16:9 area in
//! the middle (exclusive full-screen ButterCream painted UI).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use larp_game::settings::{Page, When};

use super::State;
use super::menu::{self, BACK, CONFIRM, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RESET, RESET_ALL, RIGHT, UP};

/// Where the cursor is in the new look.
#[derive(Default)]
pub(super) struct Place {
    tab: usize,
    /// Per tab: the row picked (an index into the tab's rows).
    row: Vec<usize>,
    /// Asking whether to reset the tab's options to their defaults.
    ask_reset: bool,
    /// Asking whether to apply or discard staged changes on F10 close (`Esc`/`B`).
    pub(super) ask_close: bool,
    /// Choosing a value of the row from its list (Enter opened it): the
    /// value the cursor is on.
    pub(super) choosing: Option<usize>,
    /// The last input came from a pad: its buttons are shown at the foot.
    pub(super) pad: bool,
    /// In-game F10 search bar focus (`Ctrl+F`) and active filter query.
    pub(super) search_focused: bool,
    pub(super) search_query: String,
    /// Active mouse slider drag target row index inside the current tab.
    drag_row: Option<usize>,
}

/// A row of a tab: an option (an index into the state's) or a menu/host item.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Item {
    Opt(usize),
    Console,
    See,
    /// The size of the new look's text.
    Text,
    /// NVIDIA's shader heap.
    Heap,
    /// One of `super::extra::STARTS`.
    Start(usize),
    /// Captures a diagnostic bug report ZIP (`bug_bundle::request`, `F12` / `Ctrl+F12`).
    BugBundle,
    /// Read-only automatic LegacyCompat wall status badge (hidden when inactive).
    LegacyStatus,
    /// Read-only live status row for official signed DLSS 5 Neural Rendering.
    DlssNrStatus,
    /// Starts the game again (two presses).
    Restart,
    /// Closes the game cleanly (two presses).
    Quit,
}

struct Section {
    title: &'static str,
    items: Vec<Item>,
}

struct Tab {
    name: &'static str,
    sections: Vec<Section>,
}

/// 4 authored tabs; `Graphics` (index 2) is inserted automatically from
/// `Page::Untested` settings grouped into 5 tiered sections, giving 5 clean
/// single-purpose tabs (`Performance`, `Display`, `Graphics`, `Controls`, `System`).
const LAYOUT: &[(&str, &[(&str, &[&str])])] = &[
    (
        "Performance",
        &[
            ("Upscaling", &["upscaler", "fsr_version", "upscaler_mode", "scaling_mode", "upscaler_sharpening", "+upscaler_sharpener", "fsr4_int8", "ray_reconstruction", "+dlss_rr_preset", "+dlss_rr_scale", "+raw_reflections", "wronggpu_sr", "taa"]),
            ("Neural Rendering (DLSS 5)", &["*dlss_nr_status", "+dlss_nr", "+dlss_nr_scale", "+dlss_nr_style", "+dlss_nr_intensity"]),
            ("Frames & Latency", &["frame_rate", "frame_cap", "frame_pacing", "+vsync", "+present_vsync", "+no_tearing", "frame_generation", "frame_generator", "dlss_mfg_unlock", "mfg_unlocker", "reflex", "anti_lag2", "+frame_warp", "+frame_warp_max_deg", "sync_interval"]),
            ("Detail & Density", &["texture_detail", "+texture_sharpness", "+aniso_16", "draw_scale", "crowd_density", "traffic_density", "ray_tracing", "distant_rt_shadows", "reflection_resolution", "full_size_reflections", "graphics"]),
            ("Memory & Budgets", &["+stream_budget", "+card_budget", "*heap", "texture_cache", "nvapi_cvv"]),
        ],
    ),
    (
        "Display",
        &[
            ("Window & Output", &["*console", "+display_mode", "monitor", "resolution", "+stretch", "+no_letterbox", "+uw_cutscenes", "+uw_map"]),
            ("Image & HDR", &["gamma", "exposure", "+color_filter", "+luma_sharpen", "+vibrance", "+heat_haze", "+dark_edges", "+depth_of_field", "+no_aim_vignette", "+screenfx_vignette", "+screenfx_grain", "+screenfx_flares", "+screenfx_ca", "+rain_fix", "+weather_fix", "hdr", "hdr_peak_brightness", "hdr_black_level", "hdr_brightness", "hdr_paper_white", "hdr_max_nits", "hdr_full_frame_nits", "hdr_min_nits", "hdr_tonemap", "hdr_peak_nits", "hdr_game_nits", "hdr_black_floor", "hdr_highlights", "hdr_shadows", "hdr_contrast", "hdr_saturation", "hdr_vignette"]),
            ("Camera & Motion", &["first_person", "+first_person_key", "fov_third_on_foot", "fov_third_vehicle", "fov_first_on_foot", "fov_first_vehicle", "motion_blur", "motion_blur_limit", "motion_blur_scale"]),
            ("HUD", &["hud_scale", "hud_placement"]),
        ],
    ),
    (
        "Controls",
        &[
            ("Mouse", &["+mnk_enabled", "+sensitivity", "+invert_y", "+wheel_invert", "+mouse_linear_look", "+vehicle_auto_center", "+kb_throttle_ramp", "+gamepad_hide_cursor"]),
            ("Controller & Prompts", &["+controls_mode", "+prompts", "key_icons", "+ds_hid", "+ds_triggers", "ds_trigger_strength", "+ds_haptics", "+ds_bt_haptics", "+ds_speaker", "+ds_speaker_route", "+ds_wanted_lightbar", "+xbox_view_tap_hold", "+auto_sprint", "+edge_fnl", "+edge_fnr"]),
            ("Native PC Controls (JF)", &["+native_input", "+phone_touch"]),
        ],
    ),
    (
        "System",
        &[
            ("Performance Panel (F9)", &["+perf_overlay", "+panel_style", "+panel_corner", "+panel_scale", "+panel_opacity", "+panel_color", "+panel_small_detail", "+panel_advanced_info", "+hide_pipeline_banner", "+shot_debug_info", "+advisor"]),
            ("Menu & Language", &["language", "+overlay_theme", "+menu_scale", "+menu_key", "+panel_key", "*see", "*text"]),
            ("Legacy GPU Compatibility", &["*legacy_status", "+legacy_bary_mode", "+legacy_skip_shadow_mesh", "+legacy_skip_grass", "+legacy_nan_scrub"]),
            ("Session", &["exit_game", "*bug_bundle", "*restart", "*quit"]),
        ],
    ),
];

/// Sections inside the unified `Graphics` page for `Page::Untested` settings.
const GRAPHICS_SECTIONS: [&str; 5] = [
    "Lighting & Reflections",
    "Shadows & Ray Tracing",
    "Water & Volumetrics",
    "World & Detail",
    "Advanced & LOD Distance",
];

/// Confirmed no-op title settings (no reader in the title binary).
fn hidden_untested(key: &str) -> bool {
    matches!(key, "desired_fps" | "graphics_quality_preset" | "texture_quality")
}

/// GPU vendor filter: hides NVIDIA-only controls on non-NVIDIA cards and
/// AMD-only controls on NVIDIA cards (`larp_gpu::vendor::vendor()`).
fn hidden_for_vendor(key: &str, vendor_id: u32) -> bool {
    const AMD: u32 = larp_gpu::vendor::AMD;
    const NVIDIA: u32 = larp_gpu::vendor::NVIDIA;
    if vendor_id == 0 {
        return false;
    }
    let nvidia_only = matches!(
        key,
        "reflex"
            | "dlss_mfg_unlock"
            | "mfg_unlocker"
            | "*heap"
            | "nvapi_cvv"
            | "*dlss_nr_status"
            | "+dlss_nr"
            | "+dlss_nr_scale"
            | "+dlss_nr_style"
            | "+dlss_nr_intensity"
    );
    let amd_only = matches!(key, "anti_lag2" | "fsr4_int8" | "ray_reconstruction" | "wronggpu_sr");
    (nvidia_only && vendor_id != NVIDIA) || (amd_only && vendor_id != AMD)
}

fn graphics_section(key: &str) -> usize {
    if key.starts_with("texture_distance_")
        || key.starts_with("tex_")
        || matches!(
            key,
            "manual_mip_bias"
                | "texture_upgrades_a_frame"
                | "texture_streaming_quality"
                | "decoration_resolution_shift"
                | "small_cull_threshold"
                | "async_compute_enabled"
                | "transfer_queues_enabled"
                | "vrs_enabled"
                | "map_msaa"
                | "lens_flares_screen_res_div_exponent"
                | "ssro_sample_count"
        )
    {
        4
    } else if key.contains("shadow") || key.starts_with("rt_") || key.starts_with("bvh") {
        1
    } else if key.starts_with("water") || key.starts_with("volumetrics") {
        2
    } else if key.contains("lod")
        || key.contains("texture")
        || key.starts_with("grass")
        || key.starts_with("tree")
        || key.starts_with("vehicle")
        || key.starts_with("ped")
        || key.starts_with("weapon")
        || key.starts_with("hair")
        || key.starts_with("fur")
        || key.starts_with("decal")
        || key.starts_with("damage")
        || key.starts_with("imposter")
        || key.starts_with("deepsurface")
        || key.starts_with("tessellation")
        || key.starts_with("pom_")
        || key.starts_with("timecycle")
        || key.starts_with("ai_")
        || key.starts_with("physics_")
    {
        3
    } else {
        0
    }
}

/// The 5 tabs with every relevant option placed cleanly in one of them.
fn tabs(s: &State) -> Vec<Tab> {
    let vendor_id = larp_gpu::vendor::vendor();
    let find = |key: &str| s.opts.iter().position(|o| o.def.key == key);
    let mut placed = vec![false; s.opts.len()];
    let mut tabs: Vec<Tab> = LAYOUT
        .iter()
        .map(|(name, sections)| Tab {
            name,
            sections: sections
                .iter()
                .map(|(title, keys)| Section {
                    title,
                    items: keys
                        .iter()
                        .filter_map(|&k| {
                            if let Some(o) = find(k) {
                                placed[o] = true;
                            }
                            if hidden_for_vendor(k, vendor_id) {
                                return None;
                            }
                            if k == "*see" {
                                return Some(Item::See);
                            }
                            if k == "*text" {
                                return Some(Item::Text);
                            }
                            if k == "*heap" {
                                return Some(Item::Heap);
                            }
                            if k == "*legacy_status" {
                                return larp_gpu::legacy::is_active().then_some(Item::LegacyStatus);
                            }
                            if k == "*dlss_nr_status" {
                                return Some(Item::DlssNrStatus);
                            }
                            if k == "*bug_bundle" {
                                return Some(Item::BugBundle);
                            }
                            if k == "*restart" {
                                return Some(Item::Restart);
                            }
                            if k == "*quit" {
                                return Some(Item::Quit);
                            }
                            if let Some(key) = k.strip_prefix('+') {
                                if key.starts_with("legacy_") && !larp_gpu::legacy::is_active() {
                                    return None;
                                }
                                return super::extra::start(key).map(Item::Start);
                            }
                            if k == "*console" {
                                return Some(Item::Console);
                            }
                            let o = find(k).filter(|&o| s.opts[o].def.page == Page::Picture)?;
                            Some(Item::Opt(o))
                        })
                        .collect(),
                })
                .collect(),
        })
        .collect();
    // Tested options not explicitly listed: under "Other" in Display.
    let other: Vec<Item> = (0..s.opts.len())
        .filter(|&o| !placed[o] && s.opts[o].def.page == Page::Picture && !hidden_for_vendor(s.opts[o].def.key, vendor_id))
        .map(Item::Opt)
        .collect();
    if !other.is_empty() {
        tabs[1].sections.push(Section { title: "look.section.other", items: other });
    }
    // Unified Graphics tab inserted at index 2 (between Display and Controls).
    let mut gfx_sections: Vec<Section> = GRAPHICS_SECTIONS
        .iter()
        .map(|&title| Section { title, items: Vec::new() })
        .collect();
    for (o, opt) in s.opts.iter().enumerate() {
        if opt.def.page == Page::Untested && !hidden_untested(opt.def.key) {
            gfx_sections[graphics_section(opt.def.key)].items.push(Item::Opt(o));
        }
    }
    gfx_sections.retain(|sec| !sec.items.is_empty());
    if !gfx_sections.is_empty() {
        tabs.insert(2, Tab { name: "Graphics", sections: gfx_sections });
    }
    for t in &mut tabs {
        t.sections.retain(|s| !s.items.is_empty());
    }
    tabs.retain(|t| !t.sections.is_empty());
    tabs
}

fn rows(tab: &Tab) -> Vec<Item> {
    tab.sections.iter().flat_map(|s| s.items.iter().copied()).collect()
}

/// Returns `(label, raw_key)` lowercase search haystacks for an F10 menu row.
fn item_search_fields(s: &State, item: Item) -> (String, String) {
    match item {
        Item::Opt(o) => (
            menu::setting_label(s.opts[o].def).to_ascii_lowercase(),
            s.opts[o].def.key.to_ascii_lowercase(),
        ),
        Item::Start(i) => {
            let key = super::extra::STARTS[i].key;
            (start_label(key).to_ascii_lowercase(), key.to_ascii_lowercase())
        }
        Item::Console => (t("look.console.label").to_ascii_lowercase(), "console".to_owned()),
        Item::See => (t("look.see.label").to_ascii_lowercase(), "see".to_owned()),
        Item::Text => (t("look.text.label").to_ascii_lowercase(), "text".to_owned()),
        Item::Heap => (t("look.heap.label").to_ascii_lowercase(), "heap".to_owned()),
        Item::BugBundle => ("save bug report bundle".to_owned(), "bug_bundle".to_owned()),
        Item::LegacyStatus => ("legacy gpu wall status".to_owned(), "legacy_status".to_owned()),
        Item::DlssNrStatus => ("dlss 5 status".to_owned(), "dlss_nr_status".to_owned()),
        Item::Restart => (t("look.restart.label").to_ascii_lowercase(), "restart".to_owned()),
        Item::Quit => (t("look.quit.label").to_ascii_lowercase(), "quit".to_owned()),
    }
}

/// Returns `true` when `query` matches either an item's display label or key (case-insensitive).
fn query_matches_fields(query: &str, label: &str, key: &str) -> bool {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return true;
    }
    let l = label.to_ascii_lowercase();
    let k = key.to_ascii_lowercase();
    q.split_whitespace().all(|tok| l.contains(tok) || k.contains(tok))
}

fn item_matches_query(s: &State, item: Item, query: &str) -> bool {
    let (label, key) = item_search_fields(s, item);
    query_matches_fields(query, &label, &key)
}

/// Returns the active tabs filtered by `query`. When `query` is non-empty, merges
/// all matching sections across tabs into a single `"Search"` tab.
fn filtered_tabs(s: &State, query: &str) -> Vec<Tab> {
    let all = tabs(s);
    if query.trim().is_empty() {
        return all;
    }
    let mut sections = Vec::new();
    for tab in all {
        for mut section in tab.sections {
            section.items.retain(|&item| item_matches_query(s, item, query));
            if !section.items.is_empty() {
                sections.push(section);
            }
        }
    }
    vec![Tab { name: "Search", sections }]
}

fn active_tabs(s: &State) -> Vec<Tab> {
    filtered_tabs(s, &s.menu.look.search_query)
}

fn t(key: &str) -> &str {
    larp_core::i18n::lookup(key).unwrap_or(key)
}

fn start_label(key: &str) -> String {
    let loc = format!("look.start.{key}.label");
    if let Some(found) = larp_core::i18n::lookup(&loc) {
        return found.to_owned();
    }
    match key {
        "panel_style" => "F9 bar style",
        "panel_corner" => "F9 panel corner",
        "panel_scale" => "F9 panel scale",
        "panel_opacity" => "F9 panel opacity",
        "panel_color" => "F9 panel color",
        "panel_small_detail" => "F9 bar detail",
        "panel_advanced_info" => "F9 advanced info",
        "overlay_theme" => "Menu & overlay theme",
        "dlss_nr" => "DLSS 5 Neural Rendering (F6)",
        "dlss_nr_scale" => "DLSS 5 working scale",
        "dlss_nr_style" => "DLSS 5 style preset",
        "dlss_nr_intensity" => "DLSS 5 intensity",
        "mouse_linear_look" => "No stick acceleration for mouse",
        "heat_haze" => "Heat haze shimmer",
        "legacy_bary_mode" => "Legacy barycentrics",
        "legacy_skip_shadow_mesh" => "Skip shadow cascades",
        "legacy_skip_grass" => "Skip grass meshes",
        "legacy_nan_scrub" => "Pascal NaN scrub",
        "upscaler_sharpener" => "Upscaler sharpener",
        "raw_reflections" => "Raw Reflections",
        "texture_sharpness" => "Texture sharpness",
        "color_filter" => "Color filter (yellow-cast)",
        "native_input" => "Native PC Controls (F2)",
        "phone_touch" => "Phone Touch Mouse",
        "dark_edges" => "Dark screen edges",
        "depth_of_field" => "Depth of field",
        "no_aim_vignette" => "Disable aim vignette",
        "screenfx_vignette" => "ScreenFX vignette (live)",
        "screenfx_grain" => "Film grain (live)",
        "screenfx_flares" => "Lens flares (live)",
        "screenfx_ca" => "Chromatic aberration (live)",
        "luma_sharpen" => "LumaSharpen strength",
        "vibrance" => "Vibrance",
        "vsync" => "VSync (native)",
        "present_vsync" => "VSync (incl. DLSS-G)",
        "no_tearing" => "Disable tearing",
        "ds_speaker" => "DualSense speaker (Default OFF)",
        "ds_hid" => "Native PlayStation HID",
        "ds_speaker_route" => "DualSense speaker routing",
        "ds_haptics" => "DualSense USB haptics",
        "ds_bt_haptics" => "DualSense BT haptics",
        "controls_mode" => "Input mode",
        "dlss_rr_preset" => "DLSS Ray Recon preset",
        "dlss_rr_scale" => "DLSS Ray Recon scale",
        "aniso_16" => "16x anisotropic filtering",
        "rain_fix" => "Rain intensity fix (Default OFF)",
        "weather_fix" => "Dynamic weather fix (Default OFF)",
        "frame_warp" => "Frame Warp (opt-in)",
        "frame_warp_max_deg" => "Frame Warp max angle",
        "no_letterbox" => "Remove cutscene letterbox",
        "uw_cutscenes" => "Ultrawide cutscene framing",
        "uw_map" => "Ultrawide world map",
        "gamepad_hide_cursor" => "Hide cursor on gamepad",
        "kb_throttle_ramp" => "KB throttle ramp",
        "mnk_enabled" => "Mouse & keyboard input",
        "ds_wanted_lightbar" => "DualSense wanted lightbar",
        "xbox_view_tap_hold" => "Xbox View tap-map / hold-menu",
        "auto_sprint" => "Auto-sprint (left stick)",
        "menu_key" => "Settings menu hotkey",
        "panel_key" => "Perf overlay hotkey",
        "first_person_key" => "First-person toggle key",
        "edge_fnl" => "DualSense Edge Fn Left",
        "edge_fnr" => "DualSense Edge Fn Right",
        "menu_scale" => "F10 menu scale",
        "hide_pipeline_banner" => "Hide shader compile banner",
        "shot_debug_info" => "F12 debug overlay",
        _ => key,
    }
    .to_owned()
}

fn start_about(key: &str) -> String {
    let loc = format!("look.start.{key}.about");
    if let Some(found) = larp_core::i18n::lookup(&loc) {
        return found.to_owned();
    }
    match key {
        "panel_style" => "Switches the compact F9 overlay between the dark-glass painted telemetry pill bar and the classic monospace text bar.",
        "panel_corner" => "Chooses which corner of the screen the F9 performance panel sits in. Takes effect immediately.",
        "panel_scale" => "Scales the F9 performance bar size and typography. Takes effect immediately.",
        "panel_opacity" => "Adjusts the backdrop opacity behind the painted F9 performance bar. Takes effect immediately.",
        "panel_color" => "Selects the tinted dark-glass palette for the painted F9 performance bar. Takes effect immediately.",
        "panel_small_detail" => "Shows or hides the frame time and 1% low readout next to FPS on the compact F9 bar. Takes effect immediately.",
        "panel_advanced_info" => "Shows or hides the detailed VRAM pool type breakdown in the full F9 performance panel. Takes effect immediately.",
        "overlay_theme" => "Switches the color palette across the F10 settings menu, the F9 performance panel, and the shader compile banner live.",
        "upscaler_sharpener" => "Selects the upscaler sharpening filter: RCAS (default), CAS, or NIS (LARP_SHARPEN_MODE; NIS currently falls back to RCAS until the NIS pass lands). Takes effect at the next start.",
        "raw_reflections" => "Default OFF (opt-in for DLSS Ray Reconstruction). When off, the title's spatial reflection filter feeds DLSS-RR for cleaner glossy concrete floors and +6.7% FPS (BNT-204/205). Enable here or via LARP_RR_RAW=1 to test raw Beer reflections.",
        "texture_sharpness" => "Controls upscaler texture LOD bias (Sharp keeps full detail, Soft softens shimmering grating/fabric by one level, Off disables bias). Aligned with W17B-2 road normal mip-bias (LARP_TEXTURE_SHARPNESS).",
        "color_filter" => "Linear-light yellow-cast reduction (#3069): 0% leaves the picture unchanged; 100% applies maximum reduction (LARP_COLOR_FILTER).",
        "native_input" => "Default ON jf-pc-native-controls integration: native RAGE per-action bindings, prompt rebinding, minigames (gym/pool/golf/meditation/lockpick/fishing), GTA V PC mouse steering, weapon hotkeys, phone touch, and F2 Berry Espresso key-rebind panel (Shift+F2 toggles Live Bottleneck Advisor while active; LARP_NATIVE_INPUT=0 disables). Takes effect on restart; keeps DualSense/Switch/XInput pads live.",
        "phone_touch" => "Standalone phone touchscreen emulation by mouse (tap, drag/inertia scroll, swipe, RMB back, MMB peek). Works with ButterCream's existing KBM or controllers without enabling full native KBM. Takes effect on restart.",
        "dlss_nr" => "Official signed NVIDIA NGX Feature 18 (nvngx_dlssnr.dll) for RTX 50 Blackwell GPUs with driver 610.88+. Default Off; reclaims 0 B VRAM when Off. Toggle live with F6; pairs with Streamline Frame Generation.",
        "dlss_nr_scale" => "Sets the internal working resolution for official DLSS 5 Neural Rendering (67% default, 50% fastest, 75% sharp, 100% native). Applies live; reclaims 0 B VRAM when Off. Pairs with Streamline Frame Generation.",
        "dlss_nr_style" => "Selects the official NVIDIA NGX Feature 18 style preset (Natural default, Standard, Cinematic). Applies live; requires RTX 50 Blackwell, driver 610.88+, and signed nvngx_dlssnr.dll.",
        "dlss_nr_intensity" => "Adjusts blend strength for official DLSS 5 Neural Rendering (100% default down to 20%). Applies live with F6 support and 0 B VRAM when Off.",
        "mouse_linear_look" => "Removes console stick turn-speed ramp while mouse and keyboard are active; controllers keep the title's ramp. Works immediately.",
        "heat_haze" => "Atmospheric heat-haze shimmer distortion. Toggles live with zero shader-cache invalidation (LARP_HEAT_HAZE).",
        "legacy_bary_mode" => "Chooses zero-GS Fast barycentrics (default, highest FPS) or Accurate exact weights (`LARP_LEGACY_BARY=exact`) on GPUs lacking SV_Barycentrics. Uses an isolated -compat cache scope. Takes effect at the next start.",
        "legacy_skip_shadow_mesh" => "Opt-in shadow cascade mesh skip (`LARP_SKIP_SHADOW_MESH=far|mid`; Off keeps full stock shadows) for extra FPS on GTX 1060/1070/1080 GPUs. Takes effect at the next start.",
        "legacy_skip_grass" => "Opt-in grass mesh draw skip (`LARP_LEGACY_SKIP_GRASS=1`; Off keeps full foliage) for extra FPS on GTX 1060/1070/1080 GPUs. Takes effect at the next start.",
        "legacy_nan_scrub" => "Opt-in Pascal driver NaN scrub guard (`LARP_NAN_SCRUB=1`; Off keeps stock shader output). Uses an isolated -compat cache scope. Takes effect at the next start.",
        "dark_edges" => "Dark vignette border edges around the screen (LARP_DARK_EDGES).",
        "depth_of_field" => "Depth-of-field blur effect (LARP_DEPTH_OF_FIELD).",
        "no_aim_vignette" => "Removes the dark vignette while aiming down sights (LARP_NO_AIM_VIGNETTE). Takes effect at next start.",
        "uw_cutscenes" => "Selects ultrawide cutscene zoom framing (Original 16:9 or Fill zoom; LARP_UW_CUTSCENES). Takes effect at next start.",
        "ds_hid" => "Reads PlayStation controllers via native HID when enabled (disable to delegate to SDL3; LARP_DS_HID). Takes effect at next start.",
        "screenfx_vignette" => "Live zero-cache screen vignette toggle (LARP_SCREENFX_VIGNETTE). Separate from HDR gradient vignette.",
        "screenfx_grain" => "Live zero-cache film grain toggle (LARP_SCREENFX_GRAIN).",
        "screenfx_flares" => "Live zero-cache lens flare toggle (LARP_SCREENFX_FLARES).",
        "screenfx_ca" => "Live zero-cache chromatic aberration toggle (LARP_SCREENFX_CA).",
        "luma_sharpen" => "Opt-in post-composite luma sharpening (LARP_LUMASHARPEN). Takes effect at next start.",
        "vibrance" => "Opt-in post-composite color vibrance boost/reduction (LARP_VIBRANCE). Takes effect at next start.",
        "vsync" => "Synchronize native frames to display refresh (LARP_VSYNC). Takes effect at next start.",
        "present_vsync" => "Synchronize both native and DLSS-G frames to display refresh (LARP_PRESENT_VSYNC). Takes effect at next start.",
        "no_tearing" => "Disable DXGI tearing / immediate present (LARP_NO_TEARING). Takes effect at next start.",
        "ds_speaker" => "DualSense/Edge controller speaker output (Default OFF, W22E-4; LARP_DS_SPEAKER). Audio always plays on main speakers when Off.",
        "ds_speaker_route" => "Choose whether DualSense speaker sounds route to both outputs, pad only, or main speakers only (LARP_DS_SPEAKER_ROUTE).",
        "ds_haptics" => "DualSense USB audio haptics (LARP_DS_HAPTICS).",
        "ds_bt_haptics" => "DualSense Bluetooth HID 0x32 audio haptics (LARP_DS_BT_HAPTICS). Applies live.",
        "controls_mode" => "Select auto-detect, controller-only, or mouse & keyboard input mode (LARP_CONTROLS).",
        "dlss_rr_preset" => "Unified DLSS Ray Reconstruction preset (Default/D/E/F; deprecated SR A-E retired; LARP_DLSS_RR_PRESET).",
        "dlss_rr_scale" => "Unified DLSS Ray Reconstruction internal scale override (LARP_DLSS_RR_SCALE).",
        "aniso_16" => "Force 16x anisotropic texture filtering on runtime samplers (LARP_ANISO_16; zero shader-cache rebuild). Takes effect at next start.",
        "rain_fix" => "Opt-in rain strength fix (STRICTLY Default OFF). Warning: can alter Hurricane/story-weather mood transitions; enable only if desired (LARP_RAIN_FIX).",
        "weather_fix" => "Opt-in dynamic weather/season fix (STRICTLY Default OFF). Warning: may affect Hurricane/story-weather scripts or TDR stability (LARP_WEATHER_FIX).",
        "frame_warp" => "Opt-in late-stage rotational frame warp reprojection (LARP_FRAME_WARP).",
        "frame_warp_max_deg" => "Maximum yaw/pitch degrees for Frame Warp reprojection (LARP_FRAME_WARP_MAX_DEG).",
        "no_letterbox" => "Remove black letterbox bars in ultrawide cutscenes (LARP_NO_LETTERBOX).",
        "uw_map" => "Extend world map view across ultrawide displays (LARP_UW_MAP).",
        "gamepad_hide_cursor" => "Hide mouse cursor automatically when gamepad input arrives (LARP_GAMEPAD_HIDE_CURSOR).",
        "kb_throttle_ramp" => "Smooth keyboard throttle/brake ramp duration in ms for smoother driving (LARP_KB_THROTTLE_RAMP).",
        "mnk_enabled" => "Enable/disable mouse & keyboard title reads (LARP_MNK=0 blocks keyboard reads cleanly).",
        "ds_wanted_lightbar" => "Opt-in DualSense lightbar police flash indicator when wanted (LARP_DS_WANTED_LIGHTBAR, default OFF).",
        "xbox_view_tap_hold" => "Opt-in Xbox View tap (<400 ms) for map and hold (>=400 ms) for menu (LARP_XBOX_VIEW_TAP_HOLD, default OFF).",
        "auto_sprint" => "Opt-in auto-sprint when pushing the left stick past 90% on foot (LARP_AUTO_SPRINT, default OFF).",
        "menu_key" => "Remap the ButterCream settings menu key (LARP_MENU_KEY; F11 is reserved for profiling/HDR).",
        "panel_key" => "Remap the F9 performance overlay key (LARP_PANEL_KEY; F11 is reserved for profiling/HDR).",
        "first_person_key" => "Remap the first-person view toggle key (LARP_FIRST_PERSON_KEY, default F7; F11 is reserved for profiling/HDR).",
        "edge_fnl" => "Bind DualSense Edge Fn Left button to a title button live (LARP_EDGE_FNL; overrides pad.ini when set).",
        "edge_fnr" => "Bind DualSense Edge Fn Right button to a title button live (LARP_EDGE_FNR; overrides pad.ini when set).",
        "menu_scale" => "Scale the F10 settings menu layout live (75%..150%; LARP_MENU_SCALE).",
        "hide_pipeline_banner" => "Hide the top shader-compile progress banner while keeping loading-gate 1% low accuracy (LARP_HIDE_PIPELINE_BANNER).",
        "shot_debug_info" => "Embeds camera pose, player position, FPS, VRAM, build, and integrity telemetry on F12 screenshots (Compact card, live F9 box, or Off; LARP_SHOT_DEBUG_INFO). Visual-guard checkpoints and Photo Mode always stay clean.",
        _ => "",
    }
    .to_owned()
}

fn visible_indices(def: &larp_game::settings::Setting) -> Vec<usize> {
    (0..=def.choices.len()).filter(|&idx| !menu::hidden(def, idx)).collect()
}

fn backend_status_for(
    def: &larp_game::settings::Setting,
    raw_idx: usize,
) -> Option<larp_gpu::vendor::BackendStatus> {
    let value = raw_idx.checked_sub(1).map(|i| def.choices[i].value);
    match def.target {
        larp_game::settings::Target::Upscaler => Some(larp_gpu::dlss::choice_status(value)),
        larp_game::settings::Target::FrameGenerator => Some(larp_gpu::dlssfg::choice_status(value)),
        _ => None,
    }
}

/// Returns whether choice `raw_idx` of `opt` can currently be selected, or why not.
fn choice_rejection(def: &larp_game::settings::Setting, raw_idx: usize) -> Option<String> {
    backend_status_for(def, raw_idx).and_then(|st| (!st.usable).then_some(st.reason))
}

/// Steps `now` left or right across `vis`, skipping backend choices that are
/// not installed or locked to another GPU manufacturer. Returns `(next, skip_note)`.
fn step_usable_choice(
    def: &larp_game::settings::Setting,
    vis: &[usize],
    now: usize,
    back: bool,
) -> (usize, Option<String>) {
    let pos = vis.iter().position(|&idx| idx == now).unwrap_or(0);
    let len = vis.len();
    if len <= 1 {
        return (now, None);
    }
    let mut skipped_reason: Option<String> = None;
    for step in 1..=len {
        let next_pos = if back { (pos + len - (step % len)) % len } else { (pos + step) % len };
        let candidate = vis[next_pos];
        if let Some(reason) = choice_rejection(def, candidate) {
            if skipped_reason.is_none() {
                skipped_reason = Some(reason);
            }
            continue;
        }
        return (candidate, skipped_reason);
    }
    (now, skipped_reason)
}

/// The new look's share of a press: `act`, the actions pressed or repeating.
/// How many values a row has and the index of the one it has, in the order
/// the help lists them; none for a row whose value is not chosen here.
fn values_of(s: &State, item: &Item) -> Option<(usize, usize)> {
    match *item {
        Item::Opt(o) if s.opts[o].env.is_none() => {
            let vis = visible_indices(s.opts[o].def);
            let cur = menu::index(s.opts[o].wanted);
            let pos = vis.iter().position(|&idx| idx == cur).unwrap_or(0);
            Some((vis.len(), pos))
        }
        Item::Text => Some((TEXTS.len(), TEXTS.iter().position(|t| t.0 == text_size(s).0).unwrap_or(0))),
        Item::Heap => {
            let now = super::extra::asked().or(super::extra::heap().flatten());
            Some((super::extra::HEAPS.len(), super::extra::HEAPS.iter().position(|&mb| Some(mb) == now).unwrap_or(0)))
        }
        Item::Start(i) if !super::extra::fixed(i) => Some((super::extra::STARTS[i].values.len(), super::extra::current(s, i))),
        Item::See => Some((menu::SEES.len(), menu::SEES.iter().position(|&v| v == menu::see(s)).unwrap_or(0))),
        Item::Console if !menu::console_fixed() => Some((2, usize::from(menu::series_s(s)))),
        _ => None,
    }
}

/// The row given its value `to`, an index as [`values_of`] counts.
fn set_to(s: &mut State, item: Item, to: usize) {
    match item {
        Item::Opt(o) => {
            let vis = visible_indices(s.opts[o].def);
            if let Some(&raw_idx) = vis.get(to) {
                if let Some(why) = choice_rejection(s.opts[o].def, raw_idx) {
                    s.menu.note = Some(why);
                    return;
                }
                if menu::index(s.opts[o].wanted) != raw_idx {
                    menu::change(s, o, menu::pick(raw_idx));
                }
            }
        }
        Item::Text => menu::set_value(s, "text", (to != 0).then_some(TEXTS[to].0)),
        Item::Heap => {
            let mb = super::extra::HEAPS[to];
            let now = super::extra::asked().or(super::extra::heap().flatten());
            if Some(mb) != now && !super::extra::set_heap(mb) {
                s.menu.note = Some(t("look.heap.refused").to_owned());
            }
        }
        Item::Start(i) => {
            if super::extra::current(s, i) != to {
                super::extra::set(s, i, to);
            }
        }
        Item::See => menu::set_see(s, menu::SEES[to]),
        Item::Console => {
            if (to == 1) != menu::series_s(s) {
                menu::switch_console(s);
            }
        }
        Item::BugBundle | Item::LegacyStatus | Item::DlssNrStatus | Item::Restart | Item::Quit => {}
    }
}

fn reset_upscaler_mode_target(native_ok: bool) -> &'static str {
    if native_ok { "native" } else { "quality" }
}

/// The new look's share of a press: `act`, the actions pressed or repeating.
pub(super) fn act_on(s: &mut State, act: u32, repeat_for: std::time::Duration) {
    let tabs = active_tabs(s);
    let n = tabs.len().max(1);
    s.menu.look.row.resize(n, 0);
    s.menu.look.tab = s.menu.look.tab.min(n - 1);
    let tab = s.menu.look.tab;
    let list = rows(&tabs[tab]);
    let at = if list.is_empty() {
        0
    } else {
        s.menu.look.row[tab].min(list.len() - 1)
    };
    let armed_restart = s.menu.note.as_deref() == Some(t("look.restart.again"));
    let armed_quit = s.menu.note.as_deref() == Some(t("look.quit.again"));
    s.menu.note = None;
    // Esc/B clears active search focus/query before closing F10.
    if act & BACK != 0
        && !s.menu.look.ask_close
        && !s.menu.look.ask_reset
        && s.menu.look.choosing.is_none()
        && (s.menu.look.search_focused || !s.menu.look.search_query.is_empty())
    {
        s.menu.look.search_focused = false;
        s.menu.look.search_query.clear();
        s.menu.look.drag_row = None;
        MOUSE_DRAG_ACTIVE.store(false, Ordering::Release);
        return;
    }
    // Staged changes confirmation on close: A/Enter applies, X/Space discards, B/Esc stays.
    if s.menu.look.ask_close {
        if act & CONFIRM != 0 {
            menu::close(s);
        } else if act & RESET != 0 {
            menu::close_discard(s);
        } else if act & BACK != 0 {
            s.menu.look.ask_close = false;
        }
        return;
    }
    // Reset the tab? Yes or no, nothing else.
    if s.menu.look.ask_reset {
        if act & CONFIRM != 0 {
            for item in &list {
                if let Item::Opt(o) = *item
                    && s.opts[o].env.is_none()
                {
                    let def = s.opts[o].def;
                    // Preserve the player's FPS cap on Reset All (Darner 964a891a);
                    // reset upscaler to off and upscaler_mode to native when supported
                    // (or quality when Native / DLAA is unavailable, avoiding +0x2219650).
                    let pick_opt = match def.key {
                        "frame_rate" => None,
                        "upscaler" => Some(def.choices.iter().position(|c| c.text == "off")),
                        "upscaler_mode" => {
                            let target = reset_upscaler_mode_target(larp_gpu::dlss::native_available());
                            Some(def.choices.iter().position(|c| c.text == target))
                        }
                        _ => Some(None),
                    };
                    if let Some(pick) = pick_opt {
                        menu::change(s, o, pick);
                    }
                }
            }
            s.menu.look.ask_reset = false;
        } else if act & BACK != 0 {
            s.menu.look.ask_reset = false;
        }
        return;
    }
    // Choosing from the row's list: up and down move, Enter takes (unless unavailable), back leaves.
    if let Some(k) = s.menu.look.choosing {
        let Some((n, _)) = list.get(at).and_then(|i| values_of(s, i)) else {
            s.menu.look.choosing = None;
            return;
        };
        if act & UP != 0 {
            s.menu.look.choosing = Some((k + n - 1) % n);
        } else if act & DOWN != 0 {
            s.menu.look.choosing = Some((k + 1) % n);
        } else if act & CONFIRM != 0 {
            if let Item::Opt(o) = list[at]
                && let vis = visible_indices(s.opts[o].def)
                && let Some(&raw_idx) = vis.get(k)
                && let Some(why) = choice_rejection(s.opts[o].def, raw_idx)
            {
                s.menu.note = Some(why);
                return;
            }
            s.menu.look.choosing = None;
            set_to(s, list[at], k);
        } else if act & BACK != 0 {
            s.menu.look.choosing = None;
        }
        return;
    }
    if act & UP != 0 {
        if !list.is_empty() {
            s.menu.look.row[tab] = (at + list.len() - 1) % list.len();
        }
    } else if act & DOWN != 0 {
        if !list.is_empty() {
            s.menu.look.row[tab] = (at + 1) % list.len();
        }
    } else if act & PREV_PAGE != 0 {
        s.menu.look.tab = (tab + n - 1) % n;
    } else if act & NEXT_PAGE != 0 {
        s.menu.look.tab = (tab + 1) % n;
    } else if act & RESET_ALL != 0 {
        s.menu.look.ask_reset = true;
    } else if act & CONFIRM != 0
        && let Some((n, now)) = list.get(at).and_then(|i| values_of(s, i))
        && n > 2
    {
        s.menu.look.choosing = Some(now);
    } else if act & (LEFT | RIGHT | CONFIRM | RESET) != 0 {
        let back = act & LEFT != 0;
        match list.get(at) {
            Some(Item::LegacyStatus | Item::DlssNrStatus) => {}
            Some(Item::BugBundle) => {
                if act & CONFIRM != 0 {
                    menu::trigger_bug_bundle(s, true);
                }
            }
            Some(Item::Restart) => {
                if act & CONFIRM != 0 {
                    if !armed_restart {
                        s.menu.note = Some(t("look.restart.again").to_owned());
                    } else if !super::extra::restart() {
                        s.menu.note = Some(t("look.restart.failed").to_owned());
                    }
                }
            }
            Some(Item::Quit) => {
                if act & CONFIRM != 0 {
                    if !armed_quit {
                        s.menu.note = Some(t("look.quit.again").to_owned());
                    } else {
                        super::extra::quit();
                    }
                }
            }
            Some(Item::Text) => {
                let now = TEXTS.iter().position(|t| t.0 == text_size(s).0).unwrap_or(0);
                let n = TEXTS.len();
                let to = if act & RESET != 0 { 0 } else if back { (now + n - 1) % n } else { (now + 1) % n };
                menu::set_value(s, "text", (to != 0).then_some(TEXTS[to].0));
            }
            Some(Item::Heap) => {
                if act & RESET == 0 {
                    let now = super::extra::asked().or(super::extra::heap().flatten());
                    let to = match now {
                        Some(1024) if !back => 2048,
                        Some(2048) if back => 1024,
                        Some(mb @ (1024 | 2048)) => mb,
                        _ => if back { 2048 } else { 1024 },
                    };
                    if Some(to) != now && !super::extra::set_heap(to) {
                        s.menu.note = Some(t("look.heap.refused").to_owned());
                    }
                }
            }
            Some(&Item::Start(i)) if super::extra::fixed(i) => {
                s.menu.note = Some(t("look.start.fixed").to_owned());
            }
            Some(&Item::Start(i)) => {
                let n = super::extra::STARTS[i].values.len();
                let now = super::extra::current(s, i);
                let to = if act & RESET != 0 { 0 } else if back { (now + n - 1) % n } else { (now + 1) % n };
                super::extra::set(s, i, to);
            }
            Some(Item::See) => {
                let now = menu::SEES.iter().position(|&v| v == menu::see(s)).unwrap_or(2);
                let count = menu::SEES.len();
                let to = if act & RESET != 0 {
                    menu::SEE_DEFAULT
                } else {
                    menu::SEES[if back { (now + count - 1) % count } else { (now + 1) % count }]
                };
                menu::set_see(s, to);
            }
            Some(Item::Console) if menu::console_fixed() => {
                s.menu.note = Some(t("look.console.cli").to_owned());
            }
            Some(Item::Console) => {
                if act & RESET == 0 || menu::series_s(s) {
                    menu::switch_console(s);
                }
            }
            Some(&Item::Opt(o)) => match s.opts[o].def.env.filter(|_| s.opts[o].env.is_some()) {
                Some(var) => s.menu.note = Some(larp_core::i18n::format("menu.note.fixed_by_env", &[&var])),
                None if act & RESET != 0 => menu::change(s, o, None),
                None if matches!(
                    s.opts[o].def.target,
                    larp_game::settings::Target::Upscaler | larp_game::settings::Target::FrameGenerator
                ) =>
                {
                    let vis = visible_indices(s.opts[o].def);
                    let now = menu::index(s.opts[o].wanted);
                    let (next, skipped) = step_usable_choice(s.opts[o].def, &vis, now, back);
                    if let Some(why) = skipped {
                        s.menu.note = Some(why);
                    }
                    menu::change(s, o, menu::pick(next));
                }
                None => {
                    let now = menu::index(s.opts[o].wanted);
                    let steps = menu::repeat_steps(s.opts[o].def, repeat_for);
                    let next = menu::step_choice_by(s.opts[o].def, now, back, steps);
                    menu::change(s, o, menu::pick(next));
                }
            },
            None => {}
        }
    } else if act & BACK != 0 {
        if menu::staged_count(s) > 0 {
            s.menu.look.ask_close = true;
        } else {
            menu::close(s);
        }
    }
}

/// Status color token routed through [`LookPalette`] for read-only status rows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StatusTone {
    Ok,
    Ready,
    Warn,
    Danger,
}

/// A row's control at the right of the list.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Control {
    /// Off or on, as a switch.
    Switch(bool),
    /// One of a list: the value, its place ("2 / 5") and both arrows.
    Choice,
    /// Read-only live status text colored by [`LookPalette`] status tokens.
    Status(StatusTone),
}

/// A line of the list as it is laid out.
#[derive(Clone)]
enum Line {
    Heading(String),
    Row { label: String, value: String, values: Vec<String>, control: Control, dim: bool, pending: bool },
}

/// One selectable choice rendered in the right-hand Options list.
#[derive(Clone)]
struct OptionChoice {
    text: String,
    current: bool,
    usable: bool,
    badge: Option<String>,
    reason: Option<String>,
}

impl OptionChoice {
    fn plain(text: String, current: bool) -> Self {
        Self {
            text,
            current,
            usable: true,
            badge: None,
            reason: None,
        }
    }
}

/// What the picture shows, read from the state under its lock, so that the
/// painting (at the present) needs nothing of it.
#[derive(Clone)]
struct View {
    chinese: bool,
    title: String,
    tabs: Vec<String>,
    tab: usize,
    lines: Vec<Line>,
    picked: usize,
    help_title: String,
    help_text: String,
    options: Vec<OptionChoice>,
    /// The option the cursor is on while a value is chosen from the list.
    pub(super) choosing: Option<usize>,
    notes: Vec<String>,
    foot_note: Option<String>,
    pad: bool,
    ask_reset: bool,
    ask_close: bool,
    staged: usize,
    see: u8,
    /// The text's own scale (letters and button prompts, not the layout).
    text: f32,
    /// Optional lock-free header VRAM usage / target bar snapshot (`#5092`).
    vram: Option<larp_gpu::cardmem_observed::HeaderVram>,
    /// Active F10 search bar state.
    search_query: String,
    search_focused: bool,
    match_count: usize,
    words: Words,
}

/// The look's own words in the language shown.
#[derive(Clone)]
struct Words {
    options: String,
    buttons: [(String, char); 5],
    reset_title: String,
    reset_text: String,
    yes: String,
    no: String,
}

fn upper(text: &str, chinese: bool) -> String {
    if chinese { text.to_owned() } else { larp_core::i18n::upper(text) }
}

/// The sizes of the new look's text: kept value, message key, scale (as Darner's).
const TEXTS: [(&str, &str, f32); 4] =
    [("small", "look.text.small", 1.0), ("medium", "look.text.medium", 1.12), ("large", "look.text.large", 1.25), ("xlarge", "look.text.xlarge", 1.4)];

fn text_size(s: &State) -> (&'static str, &'static str, f32) {
    let kept = menu::value(s, "text");
    TEXTS.iter().copied().find(|t| Some(t.0) == kept.as_deref()).unwrap_or(TEXTS[0])
}

fn heap_name(mb: Option<u32>) -> String {
    match mb {
        Some(mb) => format!("{mb} MiB"),
        None => format!("512 MiB ({})", t("look.heap.driver_default")),
    }
}

fn console_name(series_s: bool) -> &'static str {
    if series_s { "Xbox Series S" } else { "Xbox Series X" }
}

fn view(s: &State) -> View {
    let chinese = larp_core::i18n::language().starts_with("zh");
    let tabs = active_tabs(s);
    let tab = s.menu.look.tab.min(tabs.len() - 1);
    let list = rows(&tabs[tab]);
    let match_count = list.len();
    let at = s.menu.look.row.get(tab).copied().unwrap_or(0).min(list.len().saturating_sub(1));
    let console_words = [console_name(false).to_owned(), console_name(true).to_owned()];
    let mut lines = Vec::new();
    let mut picked = 0;
    let mut n = 0;
    let mut pending_any = false;
    for section in &tabs[tab].sections {
        lines.push(Line::Heading(upper(t(section.title), chinese)));
        for item in &section.items {
            if n == at {
                picked = lines.len();
            }
            n += 1;
            lines.push(match *item {
                Item::LegacyStatus => {
                    let status = larp_gpu::legacy::status_summary();
                    Line::Row {
                        label: "Legacy GPU Wall".to_owned(),
                        value: status.clone(),
                        values: vec![status],
                        control: Control::Choice,
                        dim: true,
                        pending: false,
                    }
                }
                Item::DlssNrStatus => {
                    let (status, _, state) = super::extra::dlss_nr_status_row();
                    let tone = match state {
                        larp_gpu::dlssnr::StatusKind::Active => StatusTone::Ok,
                        larp_gpu::dlssnr::StatusKind::OffReady => StatusTone::Ready,
                        larp_gpu::dlssnr::StatusKind::DisabledOom => StatusTone::Danger,
                        larp_gpu::dlssnr::StatusKind::UnavailableNonNvidia
                        | larp_gpu::dlssnr::StatusKind::UnavailableArch
                        | larp_gpu::dlssnr::StatusKind::UnavailableDriver
                        | larp_gpu::dlssnr::StatusKind::UnavailableMissingDll
                        | larp_gpu::dlssnr::StatusKind::SkippedFgConflict
                        | larp_gpu::dlssnr::StatusKind::Backoff => StatusTone::Warn,
                    };
                    Line::Row {
                        label: "DLSS 5 Status".to_owned(),
                        value: status.clone(),
                        values: vec![status],
                        control: Control::Status(tone),
                        dim: false,
                        pending: false,
                    }
                }
                Item::BugBundle => Line::Row {
                    label: larp_core::i18n::lookup("look.bug_bundle.label")
                        .unwrap_or("Save bug report bundle")
                        .to_owned(),
                    value: larp_core::i18n::lookup("look.bug_bundle.value")
                        .unwrap_or("Create ZIP")
                        .to_owned(),
                    values: vec![
                        larp_core::i18n::lookup("look.bug_bundle.value")
                            .unwrap_or("Create ZIP")
                            .to_owned(),
                    ],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Restart => Line::Row {
                    label: t("look.restart.label").to_owned(),
                    value: t("look.restart.value").to_owned(),
                    values: vec![t("look.restart.value").to_owned()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Quit => Line::Row {
                    label: t("look.quit.label").to_owned(),
                    value: t("look.quit.value").to_owned(),
                    values: vec![t("look.quit.value").to_owned()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Text => Line::Row {
                    label: t("look.text.label").to_owned(),
                    value: t(text_size(s).1).to_owned(),
                    values: TEXTS.iter().map(|x| t(x.1).to_owned()).collect(),
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Heap => {
                    let read = super::extra::heap();
                    let pending = super::extra::asked().is_some_and(|a| Some(Some(a)) != read);
                    pending_any |= pending;
                    let shown = super::extra::asked().map(Some).or(read);
                    Line::Row {
                        label: t("look.heap.label").to_owned(),
                        value: shown.map_or_else(|| t("look.heap.unknown").to_owned(), heap_name),
                        values: super::extra::HEAPS.iter().map(|&mb| heap_name(Some(mb))).collect(),
                        control: Control::Choice,
                        dim: read.is_none(),
                        pending,
                    }
                }
                Item::Start(i) => {
                    let o = &super::extra::STARTS[i];
                    let at = super::extra::current(s, i);
                    let fixed = super::extra::fixed(i);
                    let pending = super::extra::pending(s, i);
                    pending_any |= pending;
                    let values: Vec<String> = o.values.iter().map(|v| super::extra::name(v.1).to_owned()).collect();
                    let off_on = o.values.len() == 2 && o.values.iter().all(|v| v.1.starts_with("menu.choice.o"));
                    Line::Row {
                        label: start_label(o.key),
                        value: values[at].clone(),
                        control: if off_on { Control::Switch(o.values[at].0 == "1") } else { Control::Choice },
                        values,
                        dim: fixed,
                        pending,
                    }
                }
                Item::See => Line::Row {
                    label: t("look.see.label").to_owned(),
                    value: format!("{} %", menu::see(s)),
                    values: menu::SEES.iter().map(|v| format!("{v} %")).collect(),
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Item::Console => {
                    let chosen = menu::series_s(s);
                    let running = crate::console::current() == crate::console::Console::SeriesS;
                    let pending = !menu::console_fixed() && chosen != running;
                    pending_any |= pending;
                    Line::Row {
                        label: t("look.console.label").to_owned(),
                        value: console_words[usize::from(chosen)].clone(),
                        values: console_words.to_vec(),
                        control: Control::Choice,
                        dim: menu::console_fixed(),
                        pending,
                    }
                }
                Item::Opt(o) => {
                    let opt = &s.opts[o];
                    let label = menu::setting_label(opt.def).to_owned();
                    match &opt.env {
                        Some((text, _)) => Line::Row {
                            label,
                            value: text.clone(),
                            values: vec![text.clone()],
                            control: Control::Choice,
                            dim: true,
                            pending: false,
                        },
                        None => {
                            let values: Vec<String> = std::iter::once(opt.display_text(None))
                                .chain((0..opt.def.choices.len()).map(|i| opt.display_text(Some(i))))
                                .collect();
                            let texts: Vec<&str> = opt.def.choices.iter().map(|c| c.text).collect();
                            let control = match opt.wanted {
                                Some(i) if texts == ["off", "on"] => Control::Switch(i == 1),
                                _ => Control::Choice,
                            };
                            let pending = opt.staged
                                || (opt.wanted != opt.running
                                    && (matches!(opt.when(s.live), When::Start(_))
                                        || opt.def.target == larp_game::settings::Target::FrameGenerator));
                            pending_any |= pending;
                            let values: Vec<String> = values.into_iter().enumerate().map(|(j, v)| with_size(s, opt, j.checked_sub(1), v)).collect();
                            let value = with_size(s, opt, opt.wanted, opt.display_text(opt.wanted));
                            Line::Row { label, value, values, control, dim: unused(s, opt), pending }
                        }
                    }
                }
            });
        }
    }
    let (help_title, help_text, options, mut notes) = match list.get(at) {
        Some(Item::LegacyStatus) => (
            "Legacy GPU Wall Status".to_owned(),
            "Automatically active only on SM 6.6+ GPUs lacking native mesh shaders, SV_Barycentrics, DXR 1.1, or native 16-bit ops. Always inactive (0 rows, 0 VRAM, unchanged cache) on RTX 20-50, RX 6000-9000, and Intel Arc.".to_owned(),
            Vec::new(),
            vec!["Read-only hardware capability summary.".to_owned()],
        ),
        Some(Item::DlssNrStatus) => {
            let (_, note, _) = super::extra::dlss_nr_status_row();
            (
                "DLSS 5 Neural Rendering Status".to_owned(),
                "Live status for official signed NVIDIA NGX Feature 18 (nvngx_dlssnr.dll). Requires RTX 50 Blackwell GPU and driver 610.88+. Reclaims 0 B VRAM when Off. Toggle live with F6; pairs with Streamline Frame Generation.".to_owned(),
                Vec::new(),
                vec![note],
            )
        }
        Some(Item::BugBundle) => (
            larp_core::i18n::lookup("look.bug_bundle.label")
                .unwrap_or("Save bug report bundle")
                .to_owned(),
            larp_core::i18n::lookup("look.bug_bundle.about")
                .unwrap_or(
                    "Captures a privacy-scrubbed diagnostic ZIP (screenshot + 4-frame burst, player/camera/weather metadata, last 5 min logs & perf ring, settings, latest save) under bug-reports/. Shortcut: F12 (or Ctrl+F12). Disabled in benchmarks.",
                )
                .to_owned(),
            Vec::new(),
            Vec::new(),
        ),
        Some(Item::Restart) => (
            t("look.restart.label").to_owned(),
            t("look.restart.about").to_owned(),
            Vec::new(),
            Vec::new(),
        ),
        Some(Item::Quit) => (
            t("look.quit.label").to_owned(),
            t("look.quit.about").to_owned(),
            Vec::new(),
            Vec::new(),
        ),
        Some(Item::Text) => (
            t("look.text.label").to_owned(),
            t("look.text.about").to_owned(),
            TEXTS.iter().map(|x| OptionChoice::plain(t(x.1).to_owned(), x.0 == text_size(s).0)).collect(),
            Vec::new(),
        ),
        Some(Item::Heap) => {
            let read = super::extra::heap();
            let mut notes = vec![t("look.heap.admin").to_owned()];
            if read.is_none() {
                notes.push(t("look.heap.unknown").to_owned());
            }
            if let Some(a) = super::extra::asked() {
                notes.push(format!("\t{}", larp_core::i18n::format("look.heap.asked", &[&heap_name(Some(a))])));
            }
            (
                t("look.heap.label").to_owned(),
                t("look.heap.about").to_owned(),
                super::extra::HEAPS.iter().map(|&mb| OptionChoice::plain(heap_name(Some(mb)), read == Some(Some(mb)))).collect(),
                notes,
            )
        }
        Some(&Item::Start(i)) => {
            let o = &super::extra::STARTS[i];
            let at = super::extra::current(s, i);
            let live_start = matches!(
                o.key,
                "display_mode"
                    | "prompts"
                    | "overlay_theme"
                    | "mouse_linear_look"
                    | "dlss_nr"
                    | "dlss_nr_scale"
                    | "dlss_nr_style"
                    | "dlss_nr_intensity"
            ) || o.key.starts_with("panel_");
            let mut notes = if live_start { Vec::new() } else { vec![t("look.console.next").to_owned()] };
            if super::extra::fixed(i) {
                notes.push(larp_core::i18n::format("look.start.fixed_by", &[&o.first.unwrap_or("")]));
            }
            if o.key == "raw_reflections" {
                notes.push(super::extra::raw_reflections_status_note(s));
            }
            if o.key == "dlss_nr" || o.key.starts_with("dlss_nr_") {
                let (_, note, _) = super::extra::dlss_nr_status_row();
                notes.push(note);
            }
            (
                start_label(o.key),
                start_about(o.key),
                o.values.iter().enumerate().map(|(j, v)| OptionChoice::plain(super::extra::name(v.1).to_owned(), j == at)).collect(),
                notes,
            )
        }
        Some(Item::See) => (
            t("look.see.label").to_owned(),
            t("look.see.about").to_owned(),
            menu::SEES.iter().map(|&v| OptionChoice::plain(format!("{v} %"), v == menu::see(s))).collect(),
            Vec::new(),
        ),
        Some(Item::Console) => {
            let chosen = menu::series_s(s);
            let running = crate::console::current() == crate::console::Console::SeriesS;
            let mut notes = vec![t("look.console.next").to_owned()];
            if menu::console_fixed() {
                notes.push(t("look.console.cli").to_owned());
            }
            notes.push(format!("\t{}", larp_core::i18n::format("menu.status.this_run", &[&console_name(running)])));
            (
                t("look.console.label").to_owned(),
                t("look.console.about").to_owned(),
                vec![
                    OptionChoice::plain(console_words[0].clone(), !chosen),
                    OptionChoice::plain(console_words[1].clone(), chosen),
                ],
                notes,
            )
        }
        Some(&Item::Opt(o)) => {
            let opt = &s.opts[o];
            // The default named for whose it is: the game's or the layer's.
            let layer = opt.def.target.layer_default().is_some();
            let short = larp_core::i18n::text(if layer { "menu.value.default" } else { "menu.value.title" });
            let shown = opt.display_text(None);
            let whose = t(if layer { "look.default.layer_name" } else { "look.default.title_name" });
            // "Default (Larp): DLSS ...", the value known after a colon.
            let detail = shown.strip_prefix(short).map(str::trim).and_then(|d| d.strip_prefix('(')).and_then(|d| d.strip_suffix(')'));
            let default_text = match detail {
                Some(d) if !d.is_empty() => format!("{whose}: {d}"),
                _ => whose.to_owned(),
            };
            let vis = visible_indices(opt.def);
            let mut options = Vec::with_capacity(vis.len());
            for &raw_idx in &vis {
                let text = if raw_idx == 0 {
                    with_size(s, opt, None, default_text.clone())
                } else {
                    with_size(s, opt, Some(raw_idx - 1), opt.display_text(Some(raw_idx - 1)))
                };
                let current = menu::index(opt.wanted) == raw_idx;
                let choice = match backend_status_for(opt.def, raw_idx) {
                    Some(st) => OptionChoice {
                        text,
                        current,
                        usable: st.usable,
                        badge: Some(st.badge.to_owned()),
                        reason: Some(st.reason),
                    },
                    None => OptionChoice::plain(text, current),
                };
                options.push(choice);
            }
            let mut notes = Vec::new();
            // Immediate availability / GPU-lock feedback for the highlighted chooser option or active row.
            let active_or_chosen = s
                .menu
                .look
                .choosing
                .and_then(|k| options.get(k))
                .or_else(|| options.iter().find(|c| c.current));
            if let Some(ch) = active_or_chosen
                && let Some(reason) = &ch.reason
            {
                if !ch.usable {
                    notes.push(reason.clone());
                } else if s.menu.look.choosing.is_some() {
                    notes.push(format!("\t{reason}"));
                }
            }
            if matches!(opt.def.key, "scaling_mode" | "upscaler_mode") {
                let (w, h) = output_size(s);
                notes.push(larp_core::i18n::format("look.res.output", &[&format!("{w} × {h}")]));
                if unused(s, opt) {
                    notes.push(t(if opt.def.key == "scaling_mode" { "look.res.unused_upscaler" } else { "look.res.needs_upscaler" }).to_owned());
                }
            }
            if matches!(opt.def.target, larp_game::settings::Target::HdrTonemap { .. })
                && !larp_gpu::tonemap::shaders_read()
            {
                notes.push("HDR tone mapper shaders were not loaded at start (HDR off or tone mapper started off). Restart after enabling HDR and picking a tone mapper.".to_owned());
            }
            if opt.def.key == "frame_generator" {
                let selected_idx = s
                    .menu
                    .look
                    .choosing
                    .and_then(|k| vis.get(k).copied())
                    .unwrap_or_else(|| menu::index(opt.wanted));
                let needs_restart = selected_idx
                    .checked_sub(1)
                    .and_then(|idx| opt.def.choices.get(idx))
                    .is_some_and(|c| matches!(c.text, "skodar" | "xess"));
                if needs_restart {
                    notes.push("Switching to or from Skodar / XeSS frame generation requires restarting the game.".to_owned());
                }
            }
            match (&opt.env, opt.def.env) {
                (Some((text, _)), Some(var)) => notes.push(larp_core::i18n::format("menu.effect.env", &[&var, text])),
                _ => {
                    let when = opt.when(s.live);
                    let soon = matches!(when, When::Now | When::Reset);
                    let running = if opt.wanted != opt.running
                        && (!soon || opt.def.target == larp_game::settings::Target::FrameGenerator)
                    {
                        larp_core::i18n::format("menu.status.this_run", &[&opt.display_text(opt.running)])
                    } else {
                        super::ours_status(opt.def.target)
                    };
                    // A line after a tab: plain help under the pink note, in white.
                    notes.push(format!("{}\t{running}", super::file::when_localized(when)));
                }
            }
            if opt.env.is_none() {
                // What the first value, the default, is.
                let key = if opt.def.target.layer_default().is_some() { "look.default.layer" } else { "look.default.title" };
                notes.push(format!("	{}", t(key)));
            }
            if s.manager.is_none() && opt.def.target.in_block() {
                notes.push(t("menu.status.no_hooks").to_owned());
            }
            (menu::setting_label(opt.def).to_owned(), menu::setting_about(opt.def).to_owned(), options, notes)
        }
        None if !s.menu.look.search_query.trim().is_empty() => (
            "Search".to_owned(),
            format!(
                "No settings match \"{}\". Press Esc or clear the search box to show all tabs.",
                s.menu.look.search_query.trim()
            ),
            Vec::new(),
            Vec::new(),
        ),
        None => (String::new(), String::new(), Vec::new(), Vec::new()),
    };
    if tabs[tab].sections.iter().any(|s| s.title == "look.section.untested") {
        notes.push(format!("\t{}", t("menu.page_about.untested")));
    }
    let staged = menu::staged_count(s);
    let choosing_warn = s
        .menu
        .look
        .choosing
        .and_then(|k| options.get(k))
        .filter(|ch| !ch.usable)
        .and_then(|ch| ch.reason.clone());
    let foot_note = match (&s.menu.note, choosing_warn) {
        (Some(note), _) => Some(note.clone()),
        (None, Some(warn)) => Some(warn),
        (None, None) if staged > 0 => Some(format!("{staged} staged change(s) — close menu to apply in one batch")),
        (None, None) if pending_any => Some(t("look.pending_restart").to_owned()),
        (None, None) => None,
    };
    View {
        chinese,
        title: t("look.title").to_owned(),
        tabs: tabs.iter().map(|t_| upper(t(t_.name), chinese)).collect(),
        tab,
        lines,
        picked,
        help_title: upper(&help_title, chinese),
        help_text,
        options,
        choosing: s.menu.look.choosing,
        notes,
        foot_note,
        pad: s.menu.look.pad,
        ask_reset: s.menu.look.ask_reset,
        ask_close: s.menu.look.ask_close,
        staged,
        see: menu::see(s),
        text: text_size(s).2,
        vram: larp_gpu::cardmem_observed::header_vram(),
        search_query: s.menu.look.search_query.clone(),
        search_focused: s.menu.look.search_focused,
        match_count,
        words: Words {
            options: t("look.options").to_owned(),
            buttons: [
                (upper(t("look.foot.reset_all"), chinese), 'Y'),
                (upper(t("look.foot.reset_default"), chinese), 'X'),
                (upper(t("look.foot.switch_tab"), chinese), 'T'),
                (upper(t("look.foot.select"), chinese), 'A'),
                (upper(t("look.foot.back"), chinese), 'B'),
            ],
            reset_title: upper(t("look.reset.title"), chinese),
            reset_text: t("look.reset.text").to_owned(),
            yes: upper(t("look.reset.yes"), chinese),
            no: upper(t("look.reset.no"), chinese),
        },
    }
}

fn opt_of<'a>(s: &'a State, key: &str) -> Option<&'a super::Opt> {
    s.opts.iter().find(|o| o.def.key == key)
}

/// The value an option has in the file (the environment's first), if any.
fn value_of(opt: &super::Opt) -> Option<f64> {
    match &opt.env {
        Some((_, v)) => Some(*v),
        None => opt.wanted.map(|i| opt.def.choices[i].value),
    }
}

/// The output size chosen (at the next start), else the console's default.
fn output_size(s: &State) -> (u32, u32) {
    match opt_of(s, "resolution").and_then(value_of) {
        Some(v) => larp_game::settings::size_of(v),
        None if crate::console::current() == crate::console::Console::SeriesS => (1920, 1080),
        None => (3840, 2160),
    }
}

/// Whether DLSS or FSR upscales (the default is the layer's DLSS or FSR).
fn upscaler_on(s: &State) -> bool {
    opt_of(s, "upscaler").and_then(value_of).is_none_or(|v| v != 0.0)
}

/// Whether the option does nothing as the others stand.
fn unused(s: &State, opt: &super::Opt) -> bool {
    match opt.def.key {
        "scaling_mode" => upscaler_on(s),
        "upscaler_mode" => !upscaler_on(s),
        _ => false,
    }
}

/// The render size of a value of the render scale or of the upscaler's mode,
/// after its name: "2/3 · 1280 × 720".
fn with_size(s: &State, opt: &super::Opt, pick: Option<usize>, text: String) -> String {
    let (w, h) = output_size(s);
    let size = match opt.def.key {
        "scaling_mode" => {
            let i = match pick {
                Some(i) => Some(i),
                None => opt.title.map(|v| v as usize),
            };
            i.and_then(|i| opt.def.choices.get(i)).and_then(|c| {
                let (a, b) = c.text.split_once('/')?;
                let (a, b): (f64, f64) = (a.parse().ok()?, b.parse().ok()?);
                Some(((w as f64 * a / b).round() as u32, (h as f64 * a / b).round() as u32))
            })
        }
        "upscaler_mode" => {
            let r = match &opt.env {
                Some((_, v)) => *v,
                None => pick.map_or(0.5, |i| opt.def.choices[i].value),
            };
            let longest = f64::from(w.max(h).max(1));
            let eff = r.min(4096.0 / longest);
            if eff >= 1.0 {
                Some((w.max(1), h.max(1)))
            } else {
                let side = |x: u32| {
                    let lines = (f64::from(x) * eff / 16.0 + 0.5).floor() as u32;
                    lines.min(x / 16).max(1) * 16
                };
                Some((side(w), side(h)))
            }
        }
        _ => None,
    };
    match size {
        Some((a, b)) => format!("{text} · {a} × {b}"),
        None => text,
    }
}

/// Shows the menu as it stands in the new look, from the next present on.
/// False if it cannot be (the caller shows the classic panel).
pub(super) fn show(s: &State) -> bool {
    if s.opts.is_empty() {
        return false;
    }
    let v = view(s);
    // A first painting here, small, tells whether GDI paints at all.
    if paint(&v, 320, 180).is_none() {
        return false;
    }
    larp_gpu::overlay::show_painted(Arc::new(move |w, h| paint(&v, w, h)));
    true
}

// ---------------------------------------------------------------- painting

type Rgb = (u8, u8, u8);

/// Theme-driven painted F10 palette derived live from [`larp_gpu::overlay::palette()`].
#[derive(Clone, Copy)]
struct LookPalette {
    bg_tl: Rgb,
    bg_bl: Rgb,
    bg_tr: Rgb,
    bg_br: Rgb,
    modal_bg: Rgb,
    card_bg: Rgb,
    card_border: Rgb,
    fg: Rgb,
    fg_muted: Rgb,
    dim: Rgb,
    accent: Rgb,
    accent_light: Rgb,
    accent_2: Rgb,
    accent_fg: Rgb,
    ok: Rgb,
    warn: Rgb,
    danger: Rgb,
    track: Rgb,
    switch_off: Rgb,
    switch_off_picked: Rgb,
    knob: Rgb,
}

impl LookPalette {
    fn from_overlay(p: larp_gpu::overlay::OverlayPalette) -> Self {
        let rgb = |c: [u8; 3]| (c[0], c[1], c[2]);
        let bg = rgb(p.bg);
        let bg_elev = rgb(p.bg_elevated);
        let surf = rgb(p.surface);
        let surf_hov = rgb(p.surface_hover);
        let fg = rgb(p.fg);
        let fg_muted = rgb(p.fg_muted);
        let accent = rgb(p.accent);
        let accent_2 = rgb(p.accent_2);
        let accent_fg = rgb(p.accent_fg);
        let is_light = (u16::from(p.bg[0]) + u16::from(p.bg[1]) + u16::from(p.bg[2])) > 384;
        Self {
            bg_tl: bg_elev,
            bg_bl: bg,
            bg_tr: mix_rgb(surf_hov, accent_2, if is_light { 0.08 } else { 0.14 }),
            bg_br: surf,
            modal_bg: bg_elev,
            card_bg: bg_elev,
            card_border: rgb(p.border_strong),
            fg,
            fg_muted,
            dim: rgb(p.fg_subtle),
            accent,
            accent_light: if is_light {
                mix_rgb(accent, accent_2, 0.25)
            } else {
                mix_rgb(accent, fg, 0.35)
            },
            accent_2,
            accent_fg,
            ok: rgb(p.ok),
            warn: rgb(p.warn),
            danger: rgb(p.danger),
            track: surf,
            switch_off: mix_rgb(surf_hov, rgb(p.border_strong), 0.55),
            switch_off_picked: mix_rgb(rgb(p.border_strong), accent_fg, 0.28),
            knob: if is_light { bg_elev } else { fg },
        }
    }
}

/// Draws the original anti-aliased vector ButterCream Cupcake emblem centered at `(cx, cy)` with radius `r`.
fn draw_cupcake_icon(c: &mut Canvas, cx: f32, cy: f32, r: f32, lp: &LookPalette) {
    // Circular dark-espresso badge frame with thin gold ring so the emblem pops on any backdrop.
    c.disc(cx, cy, r, (0x12, 0x0E, 0x0C));
    c.ring(cx, cy, r - r * 0.06, (r * 0.11).max(1.4), lp.accent);

    // 1. Fluted trapezoid wrapper cup (lower half of icon).
    let cup_top = cy + r * 0.06;
    let cup_bot = cy + r * 0.66;
    let top_hw = r * 0.50;
    let bot_hw = r * 0.34;
    let cup_base: Rgb = (0x66, 0x51, 0x42);
    let cup_rib: Rgb = (0x8C, 0x6A, 0x50);
    c.shape((cx - top_hw, cup_top, cx + top_hw, cup_bot), cup_base, 1.0, true, |px, py| {
        let t = ((py - cup_top) / (cup_bot - cup_top).max(1.0)).clamp(0.0, 1.0);
        let hw = top_hw + (bot_hw - top_hw) * t;
        (px - cx).abs().sub_or_zero(hw).max(cup_top - py).max(py - cup_bot)
    });
    // Vertical caramel pleat ribs inside the wrapper cup.
    for rib in [-0.26f32, 0.0, 0.26] {
        let tx = cx + rib * r;
        let bx = cx + rib * r * 0.70;
        c.line((tx, cup_top + r * 0.05), (bx, cup_bot - r * 0.05), (r * 0.075).max(1.0), cup_rib);
    }

    // 2. Layered whipped ButterCream frosting swirls (base gold swirl + upper vanilla cream swirl).
    let swirl_y = cy - r * 0.06;
    c.capsule(cx - r * 0.56, swirl_y - r * 0.16, r * 1.12, r * 0.34, lp.accent);
    c.capsule(cx - r * 0.42, swirl_y - r * 0.36, r * 0.84, r * 0.30, lp.accent_light);
    c.disc(cx, swirl_y - r * 0.32, r * 0.24, (0xFF, 0xF5, 0xE4));

    // 3. Glossy Berry Frosting cherry perched on top + tiny cream specular highlight.
    let cherry_y = cy - r * 0.56;
    c.disc(cx, cherry_y, r * 0.18, lp.accent_2);
    c.disc(cx - r * 0.06, cherry_y - r * 0.06, (r * 0.055).max(1.0), (0xFF, 0xFA, 0xF4));
}

trait SubOrZero {
    fn sub_or_zero(self, rhs: Self) -> Self;
}

impl SubOrZero for f32 {
    #[inline]
    fn sub_or_zero(self, rhs: Self) -> Self {
        self - rhs
    }
}

const TITLE_FACE: &str = "Bahnschrift SemiBold Condensed";
const HEAD_FACE: &str = "Bahnschrift SemiBold Condensed";
const BODY_FACE: &str = "Verdana";
const CHINESE_FACE: &str = "Microsoft YaHei UI";

#[repr(C)]
struct BitmapInfoHeader {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bit_count: u16,
    compression: u32,
    size_image: u32,
    x_pels_per_meter: i32,
    y_pels_per_meter: i32,
    clr_used: u32,
    clr_important: u32,
}

#[repr(C)]
struct BitmapInfo {
    header: BitmapInfoHeader,
    colors: [u32; 1],
}

#[repr(C)]
struct GdiSize {
    cx: i32,
    cy: i32,
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
    fn DeleteDC(hdc: *mut c_void) -> i32;
    fn CreateDIBSection(
        hdc: *mut c_void,
        info: *const BitmapInfo,
        usage: u32,
        bits: *mut *mut c_void,
        section: *mut c_void,
        offset: u32,
    ) -> *mut c_void;
    fn SelectObject(hdc: *mut c_void, object: *mut c_void) -> *mut c_void;
    fn DeleteObject(object: *mut c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn CreateFontW(
        height: i32,
        width: i32,
        escapement: i32,
        orientation: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strikeout: u32,
        charset: u32,
        out_precision: u32,
        clip_precision: u32,
        quality: u32,
        pitch_and_family: u32,
        face: *const u16,
    ) -> *mut c_void;
    fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
    fn SetTextColor(hdc: *mut c_void, color: u32) -> u32;
    fn TextOutW(hdc: *mut c_void, x: i32, y: i32, text: *const u16, count: i32) -> i32;
    fn GetTextExtentPoint32W(hdc: *mut c_void, text: *const u16, count: i32, size: *mut GdiSize) -> i32;
    fn GdiFlush() -> i32;
}

const TRANSPARENT: i32 = 1;
const ANTIALIASED_QUALITY: u32 = 4;
const DEFAULT_CHARSET: u32 = 1;

type Font = (&'static str, u32, i32);

/// A DIB section to paint on: shapes into its pixels, text with GDI as it
/// comes (GDI leaves the alpha byte of the pixels it touched at 0, which
/// [`Canvas::finish`] makes solid).
struct Canvas {
    dc: *mut c_void,
    bitmap: *mut c_void,
    old: *mut c_void,
    bits: *mut u8,
    w: i32,
    h: i32,
    fonts: HashMap<Font, *mut c_void>,
    chinese: bool,
}

impl Canvas {
    fn new(w: u32, h: u32, chinese: bool) -> Option<Canvas> {
        let info = BitmapInfo {
            header: BitmapInfoHeader {
                size: size_of::<BitmapInfoHeader>() as u32,
                width: w as i32,
                height: -(h as i32),
                planes: 1,
                bit_count: 32,
                compression: 0,
                size_image: 0,
                x_pels_per_meter: 0,
                y_pels_per_meter: 0,
                clr_used: 0,
                clr_important: 0,
            },
            colors: [0],
        };
        // SAFETY: a DC and a DIB section of our own, released in `drop`.
        unsafe {
            let dc = CreateCompatibleDC(std::ptr::null_mut());
            if dc.is_null() {
                return None;
            }
            let mut bits: *mut c_void = std::ptr::null_mut();
            let bitmap = CreateDIBSection(dc, &info, 0, &mut bits, std::ptr::null_mut(), 0);
            if bitmap.is_null() || bits.is_null() {
                DeleteDC(dc);
                return None;
            }
            let old = SelectObject(dc, bitmap);
            SetBkMode(dc, TRANSPARENT);
            Some(Canvas { dc, bitmap, old, bits: bits.cast(), w: w as i32, h: h as i32, fonts: HashMap::new(), chinese })
        }
    }

    fn px(&mut self) -> &mut [u8] {
        // SAFETY: the DIB section's pixels, 4 bytes each, ours while the canvas lives; GDI's
        // drawing so far is finished first.
        unsafe {
            GdiFlush();
            std::slice::from_raw_parts_mut(self.bits, (self.w * self.h * 4) as usize)
        }
    }

    fn font(&mut self, (face, px, weight): Font) -> *mut c_void {
        let face = if self.chinese { CHINESE_FACE } else { face };
        *self.fonts.entry((face, px, weight)).or_insert_with(|| {
            let name: Vec<u16> = face.encode_utf16().chain([0]).collect();
            // SAFETY: a font of our own, deleted in `drop`.
            unsafe { CreateFontW(-(px as i32), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, 0, 0, ANTIALIASED_QUALITY, 0, name.as_ptr()) }
        })
    }

    fn width(&mut self, text: &str, font: Font) -> f32 {
        let f = self.font(font);
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut size = GdiSize { cx: 0, cy: 0 };
        // SAFETY: our DC and font; the text and size are ours.
        unsafe {
            SelectObject(self.dc, f);
            GetTextExtentPoint32W(self.dc, wide.as_ptr(), wide.len() as i32, &mut size);
        }
        size.cx as f32
    }

    /// Text at `x` with its middle at `mid`.
    fn text(&mut self, x: f32, mid: f32, text: &str, font: Font, (r, g, b): Rgb) {
        let f = self.font(font);
        let wide: Vec<u16> = text.encode_utf16().collect();
        let top = mid - font.1 as f32 * if font.0 == BODY_FACE { 0.70 } else { 0.62 };
        // SAFETY: our DC and font; the text is ours.
        unsafe {
            SelectObject(self.dc, f);
            SetTextColor(self.dc, u32::from(r) | u32::from(g) << 8 | u32::from(b) << 16);
            TextOutW(self.dc, x.round() as i32, top.round() as i32, wide.as_ptr(), wide.len() as i32);
        }
    }

    fn text_right(&mut self, right: f32, mid: f32, text: &str, font: Font, rgb: Rgb) {
        let w = self.width(text, font);
        self.text(right - w, mid, text, font, rgb);
    }

    /// `text` cut with "…" to fit `room`.
    fn fitted(&mut self, text: &str, font: Font, room: f32) -> String {
        if self.width(text, font) <= room {
            return text.to_owned();
        }
        let chars: Vec<char> = text.chars().collect();
        for n in (0..chars.len()).rev() {
            let cut = chars[..n].iter().collect::<String>().trim_end().to_owned() + "…";
            if self.width(&cut, font) <= room {
                return cut;
            }
        }
        String::new()
    }

    /// `text` broken into lines no wider than `room`.
    fn wrap(&mut self, text: &str, font: Font, room: f32) -> Vec<String> {
        let mut lines = Vec::new();
        let mut line = String::new();
        let cjk = text.chars().any(|c| larp_core::i18n::char_width(c) > 1);
        let pieces: Vec<String> =
            if cjk { text.chars().map(String::from).collect() } else { text.split_whitespace().map(|w| format!("{w} ")).collect() };
        for p in pieces {
            let next = format!("{line}{p}");
            if !line.is_empty() && self.width(next.trim_end(), font) > room {
                lines.push(line.trim_end().to_owned());
                line = p;
            } else {
                line = next;
            }
        }
        if !line.trim().is_empty() {
            lines.push(line.trim_end().to_owned());
        }
        lines
    }

    /// `rgb` over pixel `(x, y)` by `a`; `solid`: the pixel becomes as solid as that much of it.
    fn put(px: &mut [u8], w: i32, h: i32, x: i32, y: i32, (r, g, b): Rgb, a: f32, solid: bool) {
        if x < 0 || y < 0 || x >= w || y >= h || a <= 0.0 {
            return;
        }
        let a = a.min(1.0);
        let i = (y * w + x) as usize * 4;
        let p = &mut px[i..i + 4];
        if a == 1.0 {
            Self::fill(p, (r, g, b), solid);
            return;
        }
        p[0] = mix(p[0], b, a);
        p[1] = mix(p[1], g, a);
        p[2] = mix(p[2], r, a);
        if solid {
            let old = if p[3] == 0 { 255.0 } else { f32::from(p[3]) };
            p[3] = (old + (255.0 - old) * a).round().clamp(1.0, 255.0) as u8;
        }
    }

    /// Fills 4-byte BGRA pixels with `rgb` (and opaque alpha when `solid`),
    /// matching [`Canvas::put`] at `a == 1.0` without per-pixel float mixing (`#5165`).
    fn fill(px: &mut [u8], (r, g, b): Rgb, solid: bool) {
        for p in px.chunks_exact_mut(4) {
            p[..3].copy_from_slice(&[b, g, r]);
            if solid {
                p[3] = 255;
            }
        }
    }

    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, rgb: Rgb, a: f32, solid: bool) {
        let (w, h) = (self.w, self.h);
        let px = self.px();
        let (left, right) = ((x0.floor() as i32).max(0), (x1.ceil() as i32).min(w));
        let (inner_left, inner_right) = ((x0.ceil() as i32).max(left), (x1.floor() as i32).min(right));
        for y in (y0.floor() as i32).max(0)..(y1.ceil() as i32).min(h) {
            let cy = (y1.min(y as f32 + 1.0) - y0.max(y as f32)).clamp(0.0, 1.0);
            let mut x = left;
            while x < right {
                if x == inner_left && inner_left < inner_right && a * cy >= 1.0 {
                    let at = (y * w) as usize * 4;
                    Self::fill(
                        &mut px[at + inner_left as usize * 4..at + inner_right as usize * 4],
                        rgb,
                        solid,
                    );
                    x = inner_right;
                    continue;
                }
                let cx = (x1.min(x as f32 + 1.0) - x0.max(x as f32)).clamp(0.0, 1.0);
                Self::put(px, w, h, x, y, rgb, a * cx * cy, solid);
                x += 1;
            }
        }
    }

    fn gradient(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, left: Rgb, right: Rgb) {
        let (w, h) = (self.w, self.h);
        let px = self.px();
        let span = (x1 - x0).max(1.0);
        for x in (x0.floor() as i32).max(0)..(x1.ceil() as i32).min(w) {
            let t = ((x as f32 + 0.5 - x0) / span).clamp(0.0, 1.0);
            let cx = (x1.min(x as f32 + 1.0) - x0.max(x as f32)).clamp(0.0, 1.0);
            let c = mix_rgb(left, right, t);
            for y in (y0.floor() as i32).max(0)..(y1.ceil() as i32).min(h) {
                let cy = (y1.min(y as f32 + 1.0) - y0.max(y as f32)).clamp(0.0, 1.0);
                Self::put(px, w, h, x, y, c, cx * cy, true);
            }
        }
    }

    fn outline(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, t: f32, rgb: Rgb, a: f32) {
        self.rect(x0, y0, x1, y0 + t, rgb, a, true);
        self.rect(x0, y1 - t, x1, y1, rgb, a, true);
        self.rect(x0, y0 + t, x0 + t, y1 - t, rgb, a, true);
        self.rect(x1 - t, y0 + t, x1, y1 - t, rgb, a, true);
    }

    /// A shape by its signed distance (negative inside) over its box, smoothed at the edge.
    fn shape(&mut self, (x0, y0, x1, y1): (f32, f32, f32, f32), rgb: Rgb, a: f32, solid: bool, d: impl Fn(f32, f32) -> f32) {
        let (w, h) = (self.w, self.h);
        let px = self.px();
        for y in (y0.floor() as i32 - 1).max(0)..(y1.ceil() as i32 + 1).min(h) {
            for x in (x0.floor() as i32 - 1).max(0)..(x1.ceil() as i32 + 1).min(w) {
                let cover = (0.5 - d(x as f32 + 0.5, y as f32 + 0.5)).clamp(0.0, 1.0);
                if cover > 0.0 {
                    Self::put(px, w, h, x, y, rgb, a * cover, solid);
                }
            }
        }
    }

    fn capsule(&mut self, x: f32, y: f32, w: f32, h: f32, rgb: Rgb) {
        let r = h / 2.0;
        let (ax, bx, cy) = (x + r, x + w - r, y + r);
        self.shape((x, y, x + w, y + h), rgb, 1.0, true, |px, py| {
            let qx = px.clamp(ax, bx);
            ((px - qx).powi(2) + (py - cy).powi(2)).sqrt() - r
        });
    }

    fn disc(&mut self, cx: f32, cy: f32, r: f32, rgb: Rgb) {
        self.shape((cx - r, cy - r, cx + r, cy + r), rgb, 1.0, true, |px, py| ((px - cx).powi(2) + (py - cy).powi(2)).sqrt() - r);
    }

    fn ring(&mut self, cx: f32, cy: f32, r: f32, t: f32, rgb: Rgb) {
        self.shape((cx - r - t, cy - r - t, cx + r + t, cy + r + t), rgb, 1.0, true, |px, py| {
            (((px - cx).powi(2) + (py - cy).powi(2)).sqrt() - r).abs() - t / 2.0
        });
    }

    fn line(&mut self, (ax, ay): (f32, f32), (bx, by): (f32, f32), t: f32, rgb: Rgb) {
        let (dx, dy) = (bx - ax, by - ay);
        let len2 = (dx * dx + dy * dy).max(1e-6);
        let r = t / 2.0;
        let b = (ax.min(bx) - r, ay.min(by) - r, ax.max(bx) + r, ay.max(by) + r);
        self.shape(b, rgb, 1.0, true, |px, py| {
            let s = (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0);
            ((px - ax - s * dx).powi(2) + (py - ay - s * dy).powi(2)).sqrt() - r
        });
    }

    /// A chevron pointing left or right, its middle at `(x, y)`, `h` high.
    fn chevron(&mut self, x: f32, y: f32, h: f32, right: bool, rgb: Rgb) {
        let w = h * 0.45 * if right { 1.0 } else { -1.0 };
        let t = (h * 0.13).max(1.4);
        self.line((x - w / 2.0, y - h / 2.0), (x + w / 2.0, y), t, rgb);
        self.line((x + w / 2.0, y), (x - w / 2.0, y + h / 2.0), t, rgb);
    }

    /// The picture as RGBA: GDI's letters (alpha left at 0) made solid.
    fn finish(mut self) -> Vec<[u8; 4]> {
        to_rgba(self.px())
    }
}

/// Branchless word-at-a-time BGRA -> RGBA conversion (`#5165`: 0-alpha GDI
/// glyphs promoted to 255), with byte fallback for unaligned test slices.
fn to_rgba(px: &[u8]) -> Vec<[u8; 4]> {
    fn rgba(bgra: u32) -> [u8; 4] {
        let rgba = (bgra & 0xFF00_FF00) | (bgra >> 16 & 0xFF) | (bgra & 0xFF) << 16;
        (rgba | (u32::from(rgba >> 24 == 0) * 0xFF00_0000)).to_le_bytes()
    }
    // SAFETY: any 4 initialised bytes are a valid `u32`.
    let (head, words, tail) = unsafe { px.align_to::<u32>() };
    if head.is_empty() && tail.is_empty() {
        words.iter().map(|&w| rgba(u32::from_le(w))).collect()
    } else {
        px.chunks_exact(4)
            .map(|p| rgba(u32::from_le_bytes([p[0], p[1], p[2], p[3]])))
            .collect()
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        // SAFETY: objects created by `new` and `font`, deselected before deletion.
        unsafe {
            SelectObject(self.dc, self.old);
            for &f in self.fonts.values() {
                DeleteObject(f);
            }
            DeleteObject(self.bitmap);
            DeleteDC(self.dc);
        }
    }
}

fn mix(a: u8, b: u8, t: f32) -> u8 {
    (f32::from(a) + (f32::from(b) - f32::from(a)) * t).round().clamp(0.0, 255.0) as u8
}

fn mix_rgb(a: Rgb, b: Rgb, t: f32) -> Rgb {
    (mix(a.0, b.0, t), mix(a.1, b.1, t), mix(a.2, b.2, t))
}

/// The reference's measures scaled into the picture: `k` reference pixels to one, and the
/// 16:9 area's corner.
#[derive(Clone, Copy)]
struct Geo {
    k: f32,
    ox: f32,
    oy: f32,
    /// The text's own scale ([`TEXTS`]).
    text: f32,
}

impl Geo {
    fn x(&self, v: f32) -> f32 {
        self.ox + v * self.k
    }
    fn y(&self, v: f32) -> f32 {
        self.oy + v * self.k
    }
    fn s(&self, v: f32) -> f32 {
        v * self.k
    }
    fn px(&self, v: f32) -> u32 {
        (v * self.k * self.text).round().max(8.0) as u32
    }
}

/// A row's control at the right of the list, its middle at `mid`.
#[allow(clippy::too_many_arguments)]
fn draw_control(
    c: &mut Canvas,
    geo: Geo,
    lp: &LookPalette,
    control: Control,
    value: &str,
    values: &[String],
    mid: f32,
    arrow_right: f32,
    picked: bool,
    dim: bool,
    font: Font,
    label_end: f32,
    yes_no: (&str, &str),
) {
    let ink = if picked { lp.accent_fg } else if dim { lp.dim } else { lp.fg };
    let chevron_h = geo.s(17.0);
    match control {
        Control::Switch(on) => {
            // The word, then the switch at the right.
            let (x, wd, ht) = (geo.x(875.0), geo.s(61.0), geo.s(28.0));
            let track = if on {
                if picked { lp.accent_2 } else { lp.accent }
            } else if picked {
                lp.switch_off_picked
            } else {
                lp.switch_off
            };
            c.capsule(x, mid - ht / 2.0, wd, ht, track);
            let r = ht / 2.0 - geo.s(3.0);
            let cx = if on { x + wd - ht / 2.0 } else { x + ht / 2.0 };
            c.disc(cx, mid, r, lp.knob);
            c.text_right(geo.x(855.0), mid, if on { yes_no.0 } else { yes_no.1 }, font, ink);
        }
        Control::Choice => {
            // As Darner's: the value, its place in the list ("1 / 4"), then both arrows at the right.
            let left = geo.x(arrow_right - 36.0);
            let right = geo.x(arrow_right);
            let at = values.iter().position(|v| v == value);
            let mut end = geo.x(855.0);
            if let (Some(i), true) = (at, values.len() > 1) {
                let count = format!("{}  /  {}", i + 1, values.len());
                c.text_right(end, mid, &count, font, ink);
                end -= c.width(&count, font) + geo.s(26.0);
            }
            let room = (end - label_end - geo.s(40.0)).max(geo.s(200.0));
            let shown = c.fitted(value, font, room);
            c.text_right(end, mid, &shown, font, ink);
            if values.len() > 1 {
                c.chevron(left, mid, chevron_h, false, ink);
                c.chevron(right, mid, chevron_h, true, ink);
            }
            if values.len() >= 8
                && let Some(i) = at
            {
                let frac = (i as f32 / (values.len() - 1) as f32).clamp(0.0, 1.0);
                let (bx0, bx1) = (geo.x(SLIDER_DRAG_X0), geo.x(SLIDER_DRAG_X1));
                let by0 = mid + geo.s(21.0);
                let by1 = by0 + geo.s(3.5).max(2.5);
                let track_col = if picked { lp.accent_fg } else { lp.track };
                let fill_col = if picked { lp.accent_fg } else { lp.accent };
                c.rect(bx0, by0, bx1, by1, track_col, if picked { 0.25 } else { 0.90 }, true);
                if frac > 0.0 {
                    c.rect(bx0, by0, bx0 + (bx1 - bx0) * frac, by1, fill_col, 1.0, true);
                }
            }
        }
        Control::Status(tone) => {
            let status_ink = if picked {
                lp.accent_fg
            } else {
                match tone {
                    StatusTone::Ok => lp.ok,
                    StatusTone::Ready => lp.accent,
                    StatusTone::Warn => lp.warn,
                    StatusTone::Danger => lp.danger,
                }
            };
            let end = geo.x(925.0);
            let room = (end - label_end - geo.s(40.0)).max(geo.s(200.0));
            let shown = c.fitted(value, font, room);
            c.text_right(end, mid, &shown, font, status_ink);
        }
    }
}

/// A button's word and its key at the foot, ending at `right`. Where it begins.
#[allow(clippy::too_many_arguments)]
fn foot_button(c: &mut Canvas, geo: Geo, lp: &LookPalette, right: f32, mid: f32, word: &str, key: char, pad: bool, px: u32) -> f32 {
    let r = geo.s(17.0) * geo.text;
    let gap = geo.s(14.0) * geo.text;
    let key_font = (HEAD_FACE, geo.px(19.0), 400);
    let boxed = |c: &mut Canvas, k: &str| {
        let kw = c.width(k, key_font);
        let key_w = kw + geo.s(22.0);
        c.outline(right - key_w, mid - r, right, mid + r, geo.s(2.0).max(1.0), lp.accent, 0.9);
        c.text(right - key_w + geo.s(11.0), mid, k, key_font, lp.fg);
        key_w
    };
    let key_w = if key == 'T' {
        boxed(c, if pad { "LB / RB" } else { "Q / E" })
    } else if pad {
        let cx = right - r;
        c.ring(cx, mid, r - geo.s(1.0), geo.s(2.2), lp.accent);
        let k = key.to_string();
        let kf = (HEAD_FACE, geo.px(22.0), 400);
        let kw = c.width(&k, kf);
        c.text(cx - kw / 2.0, mid, &k, kf, lp.fg);
        2.0 * r
    } else {
        boxed(
            c,
            match key {
                'A' => "ENTER",
                'X' => "SPACE",
                'Y' => "F",
                _ => "ESC",
            },
        )
    };
    let font = (HEAD_FACE, px, 400);
    let ww = c.width(word, font);
    let x = right - key_w - gap - ww;
    c.text(x, mid, word, font, lp.fg);
    x
}

/// Paints the 4-corner gradient background into `px` (BGRA, `w` x `h`), copying
/// rows whose endpoints match the previous row (`#5165`).
fn background(px: &mut [u8], w: u32, h: u32, alpha: u8, lp: &LookPalette) {
    let (fw, fh) = ((w.max(2) - 1) as f32, (h.max(2) - 1) as f32);
    let row = w as usize * 4;
    let mut above = None;
    for y in 0..h as usize {
        let t = y as f32 / fh;
        let ends = (mix_rgb(lp.bg_tl, lp.bg_bl, t), mix_rgb(lp.bg_tr, lp.bg_br, t));
        if above == Some(ends) {
            px.copy_within((y - 1) * row..y * row, y * row);
            continue;
        }
        above = Some(ends);
        let (l, r) = ends;
        for x in 0..w as usize {
            let col = mix_rgb(l, r, x as f32 / fw);
            let i = y * row + x * 4;
            px[i..i + 4].copy_from_slice(&[col.2, col.1, col.0, alpha]);
        }
    }
}

/// Paints the full-screen opaque reset confirmation without painting the menu underneath (`#5165`).
fn paint_reset(c: &mut Canvas, v: &View, geo: Geo, lp: &LookPalette, w: u32, h: u32) {
    let help_font = (BODY_FACE, geo.px(25.0), 400);
    let (foot_mid, foot_px) = (geo.y(1036.0), geo.px(30.0));
    c.rect(0.0, 0.0, w as f32, h as f32, lp.modal_bg, 1.0, true);
    let big = (HEAD_FACE, geo.px(80.0), 400);
    let mut yy = 448.0;
    for l in c.wrap(&v.words.reset_title, big, geo.s(900.0)) {
        c.text(geo.x(480.0), geo.y(yy), &l, big, lp.fg);
        yy += 86.0;
    }
    let ly = yy - 86.0 + 53.0;
    c.gradient(
        geo.x(480.0),
        geo.y(ly),
        geo.x(1130.0),
        geo.y(ly) + geo.s(3.0).max(2.0),
        lp.accent,
        lp.accent_2,
    );
    let mut ty = ly + 45.0;
    for l in c.wrap(&v.words.reset_text, help_font, geo.s(620.0)) {
        c.text(geo.x(480.0), geo.y(ty), &l, help_font, lp.fg_muted);
        ty += 39.0;
    }
    let mut right = geo.x(1884.0);
    right = foot_button(c, geo, lp, right, foot_mid, &v.words.no, 'B', v.pad, foot_px);
    right -= geo.s(36.0);
    foot_button(c, geo, lp, right, foot_mid, &v.words.yes, 'A', v.pad, foot_px);
}

/// Paints the full-screen opaque Apply / Discard / Stay modal when closing F10 with staged changes.
fn paint_close(c: &mut Canvas, v: &View, geo: Geo, lp: &LookPalette, w: u32, h: u32) {
    let help_font = (BODY_FACE, geo.px(25.0), 400);
    let (foot_mid, foot_px) = (geo.y(1036.0), geo.px(30.0));
    c.rect(0.0, 0.0, w as f32, h as f32, lp.modal_bg, 1.0, true);
    let big = (HEAD_FACE, geo.px(80.0), 400);
    let title = "APPLY STAGED CHANGES?";
    let body = format!(
        "{} setting change(s) are staged and ready to apply in a single batch.",
        v.staged.max(1)
    );
    let mut yy = 448.0;
    for l in c.wrap(title, big, geo.s(960.0)) {
        c.text(geo.x(480.0), geo.y(yy), &l, big, lp.fg);
        yy += 86.0;
    }
    let ly = yy - 86.0 + 53.0;
    c.gradient(
        geo.x(480.0),
        geo.y(ly),
        geo.x(1130.0),
        geo.y(ly) + geo.s(3.0).max(2.0),
        lp.accent,
        lp.accent_2,
    );
    let mut ty = ly + 45.0;
    for l in c.wrap(&body, help_font, geo.s(660.0)) {
        c.text(geo.x(480.0), geo.y(ty), &l, help_font, lp.fg_muted);
        ty += 39.0;
    }
    let mut right = geo.x(1884.0);
    right = foot_button(c, geo, lp, right, foot_mid, "STAY", 'B', v.pad, foot_px);
    right -= geo.s(36.0);
    right = foot_button(c, geo, lp, right, foot_mid, "DISCARD", 'X', v.pad, foot_px);
    right -= geo.s(36.0);
    foot_button(c, geo, lp, right, foot_mid, "APPLY", 'A', v.pad, foot_px);
}

/// Compact top-right VRAM target/budget bar (`#5092`) in Whipped ButterCream & Berry Espresso.
fn paint_header_vram(c: &mut Canvas, geo: Geo, lp: &LookPalette, vram: larp_gpu::cardmem_observed::HeaderVram) {
    use larp_gpu::cardmem_observed::VramTone;
    let fill_rgb = match vram.tone() {
        VramTone::Normal => lp.ok,
        VramTone::Tight => lp.warn,
        VramTone::OverBudget => lp.danger,
    };
    let (x0, y0, x1, y1) = (geo.x(1410.0), geo.y(22.0), geo.x(1884.0), geo.y(66.0));
    c.rect(x0, y0, x1, y1, lp.bg_bl, 0.78, true);
    c.outline(x0, y0, x1, y1, geo.s(1.2).max(1.0), lp.card_border, 1.0);
    let lf = (BODY_FACE, geo.px(18.0), 600);
    let rf = (BODY_FACE, geo.px(18.0), 400);
    let row_mid = geo.y(36.0);
    c.text(x0 + geo.s(12.0), row_mid, "VRAM", lf, lp.fg);
    let readout = vram.readout();
    let rw = c.width(&readout, rf);
    c.text(x1 - geo.s(12.0) - rw, row_mid, &readout, rf, lp.fg);
    let (bx0, by0, bx1, by1) = (x0 + geo.s(12.0), geo.y(51.0), x1 - geo.s(12.0), geo.y(59.0));
    c.rect(bx0, by0, bx1, by1, lp.track, 1.0, true);
    let frac = vram.fill_fraction();
    if frac > 0.0 {
        let fx1 = (bx0 + (bx1 - bx0) * frac).min(bx1);
        c.rect(bx0, by0, fx1, by1, fill_rgb, 1.0, true);
    }
    if let Some(tf) = vram.target_fraction()
        && tf > 0.0
        && tf < 0.999
    {
        let tx = bx0 + (bx1 - bx0) * tf;
        let tw = geo.s(2.5).max(2.0);
        c.rect(tx - tw / 2.0, by0 - geo.s(2.0), tx + tw / 2.0, by1 + geo.s(2.0), lp.accent, 1.0, true);
    }
}

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Shared 1920x1080 reference layout constants for painting and mouse hit-testing.
const TAB_Y0: f32 = 77.0;
const TAB_Y1: f32 = 112.0;
const TAB_ROOM0: f32 = 76.0;
const TAB_ROOM1: f32 = 985.0;
const SEARCH_X0: f32 = 33.0;
const SEARCH_X1: f32 = 970.0;
const SEARCH_Y0: f32 = 123.0;
const SEARCH_Y1: f32 = 160.0;
const LIST_TOP: f32 = 171.0;
const LIST_BOTTOM: f32 = 850.0;
const LIST_X0: f32 = 33.0;
const LIST_X1: f32 = 970.0;
const LIST_ROW_H: f32 = 68.0;
const LIST_HEADING_GAP: f32 = 30.0;
const ARROW_RIGHT: f32 = 925.0;
const ARROW_LEFT_HIT: f32 = ARROW_RIGHT - 56.0;
const ARROW_RIGHT_HIT: f32 = ARROW_RIGHT - 18.0;
const SLIDER_DRAG_X0: f32 = 620.0;
const SLIDER_DRAG_X1: f32 = 855.0;
const SEARCH_QUERY_MAX_CHARS: usize = 64;

/// Live F10 menu layout scale (`LARP_MENU_SCALE`, 0.75..=1.50; default 1.00; `Q-1.3`).
static MENU_SCALE_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
/// Set when `Alt+Enter` / `display_mode` changes output size so F10 repaints immediately (`W22E-3`).
static FORCE_REFRESH: AtomicBool = AtomicBool::new(false);
/// Tracks active F10 mouse slider drag state (cleared cleanly on cancel/focus loss/resize; `W22E-4`).
static MOUSE_DRAG_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Hit-test target inside the painted F10 menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitTarget {
    SearchBar,
    Tab(usize),
    Row(usize),
    RowDec(usize),
    RowInc(usize),
    /// Horizontal drag/scrub track (`norm` in `0..=1000`).
    RowTrack { row: usize, norm: u16 },
    Outside,
}

#[derive(Clone)]
struct HitRow {
    item_idx: usize,
    y0: f32,
    y1: f32,
    choice_count: usize,
    is_switch: bool,
}

#[derive(Clone)]
struct CachedHitLayout {
    geo: Geo,
    search_rect: [f32; 4],
    tabs: Vec<(usize, [f32; 4])>,
    rows: Vec<HitRow>,
}

static HIT_LAYOUT: Mutex<Option<CachedHitLayout>> = Mutex::new(None);

fn compute_geo(w: u32, h: u32, scale: f32, text: f32) -> Geo {
    let scale = scale.clamp(0.75, 1.50);
    let k = (w as f32 / 1920.0).min(h as f32 / 1080.0) * scale;
    let ox = ((w as f32 - 1920.0 * k) / 2.0).clamp(-(w as f32 * 0.25), w as f32 * 0.25);
    let oy = ((h as f32 - 1080.0 * k) / 2.0).clamp(-(h as f32 * 0.25), h as f32 * 0.25);
    Geo { k, ox, oy, text }
}

fn compute_list_layout(lines: &[Line], picked: usize) -> (Vec<(f32, f32)>, f32, f32) {
    let mut ys: Vec<(f32, f32)> = Vec::with_capacity(lines.len());
    let mut y = LIST_TOP;
    for (i, l) in lines.iter().enumerate() {
        if matches!(l, Line::Heading(_)) && i > 0 {
            y += LIST_HEADING_GAP;
        }
        ys.push((y, y + LIST_ROW_H));
        y += LIST_ROW_H;
    }
    let content_end = y;
    let mut scroll: f32 = 0.0;
    if let Some(&(_, end)) = ys.get(picked) {
        let first = if picked > 0 && matches!(lines[picked - 1], Line::Heading(_)) {
            picked - 1
        } else {
            picked
        };
        if end > LIST_BOTTOM {
            scroll = end - LIST_BOTTOM;
        }
        if ys[first].0 - scroll < LIST_TOP {
            scroll = ys[first].0 - LIST_TOP;
        }
    }
    scroll = scroll.clamp(0.0, (content_end - LIST_BOTTOM).max(0.0));
    (ys, content_end, scroll)
}

fn in_rect(x: f32, y: f32, r: [f32; 4]) -> bool {
    x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3]
}

fn hit_test_in(layout: &CachedHitLayout, x: f32, y: f32) -> HitTarget {
    if in_rect(x, y, layout.search_rect) {
        return HitTarget::SearchBar;
    }
    for &(tab_idx, rect) in &layout.tabs {
        if in_rect(x, y, rect) {
            return HitTarget::Tab(tab_idx);
        }
    }
    let rx0 = layout.geo.x(LIST_X0);
    let rx1 = layout.geo.x(LIST_X1);
    if x < rx0 || x > rx1 {
        return HitTarget::Outside;
    }
    let rx = (x - layout.geo.ox) / layout.geo.k.max(1e-5);
    for row in &layout.rows {
        if y >= row.y0 && y <= row.y1 {
            if !row.is_switch && row.choice_count > 1 {
                if rx >= ARROW_LEFT_HIT && rx < ARROW_RIGHT_HIT {
                    return HitTarget::RowDec(row.item_idx);
                }
                if rx >= ARROW_RIGHT_HIT && rx <= LIST_X1 {
                    return HitTarget::RowInc(row.item_idx);
                }
                if row.choice_count >= 3 && rx >= SLIDER_DRAG_X0 && rx <= SLIDER_DRAG_X1 {
                    let frac = ((rx - SLIDER_DRAG_X0) / (SLIDER_DRAG_X1 - SLIDER_DRAG_X0)).clamp(0.0, 1.0);
                    return HitTarget::RowTrack {
                        row: row.item_idx,
                        norm: (frac * 1000.0).round() as u16,
                    };
                }
            }
            return HitTarget::Row(row.item_idx);
        }
    }
    HitTarget::Outside
}

/// Hit-tests screen coordinates `(x, y)` against the latest painted F10 menu layout.
pub fn hit_test(x: f32, y: f32) -> HitTarget {
    let guard = HIT_LAYOUT.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map_or(HitTarget::Outside, |l| hit_test_in(l, x, y))
}

/// Computes normalized `0.0..=1.0` slider position at screen X coordinate `x`.
pub fn slider_fraction_at(x: f32, w: u32, h: u32) -> f32 {
    let geo = compute_geo(w, h, menu_scale_factor(), 1.0);
    let rx = (x - geo.ox) / geo.k.max(1e-5);
    ((rx - SLIDER_DRAG_X0) / (SLIDER_DRAG_X1 - SLIDER_DRAG_X0)).clamp(0.0, 1.0)
}

/// Returns `true` when an F10 mouse slider drag is currently active.
pub fn is_mouse_drag_active() -> bool {
    MOUSE_DRAG_ACTIVE.load(Ordering::Acquire)
}

/// Returns `true` when the F10 search bar is focused or holds a non-empty query.
pub fn search_active() -> bool {
    super::state()
        .as_ref()
        .is_some_and(|s| s.menu.look.search_focused || !s.menu.look.search_query.is_empty())
}

fn apply_slider_fraction(s: &mut State, row: usize, frac: f32) -> bool {
    let tabs = active_tabs(s);
    let tab = s.menu.look.tab.min(tabs.len().saturating_sub(1));
    let list = rows(&tabs[tab]);
    let Some(&item) = list.get(row) else {
        return false;
    };
    let Some((count, current)) = values_of(s, &item) else {
        return false;
    };
    if count <= 1 {
        return false;
    }
    let target = ((frac.clamp(0.0, 1.0) * (count - 1) as f32).round() as usize).min(count - 1);
    if target == current {
        return false;
    }
    if let Item::Opt(o) = item {
        if s.opts[o].env.is_some() {
            return false;
        }
        let vis = visible_indices(s.opts[o].def);
        if let Some(&raw_idx) = vis.get(target)
            && let Some(why) = choice_rejection(s.opts[o].def, raw_idx)
        {
            s.menu.note = Some(why);
            return true;
        }
    }
    set_to(s, item, target);
    true
}

/// Handles a left mouse press inside the F10 menu (ready for `settings.rs`/`mouse.rs` wiring).
pub fn on_mouse_down(x: f32, y: f32, w: u32, h: u32) -> bool {
    let target = hit_test(x, y);
    let mut guard = super::state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    let changed = match target {
        HitTarget::SearchBar => {
            s.menu.look.search_focused = true;
            s.menu.look.choosing = None;
            true
        }
        HitTarget::Tab(idx) => {
            let tabs = active_tabs(s);
            if idx < tabs.len() {
                s.menu.look.tab = idx;
                s.menu.look.search_focused = false;
                s.menu.look.choosing = None;
                true
            } else {
                false
            }
        }
        HitTarget::RowDec(row) => {
            let tabs = active_tabs(s);
            let tab = s.menu.look.tab.min(tabs.len().saturating_sub(1));
            s.menu.look.row.resize(tabs.len(), 0);
            s.menu.look.row[tab] = row;
            s.menu.look.search_focused = false;
            act_on(s, LEFT, std::time::Duration::ZERO);
            true
        }
        HitTarget::RowInc(row) => {
            let tabs = active_tabs(s);
            let tab = s.menu.look.tab.min(tabs.len().saturating_sub(1));
            s.menu.look.row.resize(tabs.len(), 0);
            s.menu.look.row[tab] = row;
            s.menu.look.search_focused = false;
            act_on(s, RIGHT, std::time::Duration::ZERO);
            true
        }
        HitTarget::RowTrack { row, norm } => {
            let tabs = active_tabs(s);
            let tab = s.menu.look.tab.min(tabs.len().saturating_sub(1));
            s.menu.look.row.resize(tabs.len(), 0);
            s.menu.look.row[tab] = row;
            s.menu.look.search_focused = false;
            s.menu.look.choosing = None;
            s.menu.look.drag_row = Some(row);
            MOUSE_DRAG_ACTIVE.store(true, Ordering::Release);
            let _ = apply_slider_fraction(s, row, f32::from(norm) / 1000.0);
            let _ = (w, h);
            true
        }
        HitTarget::Row(row) => {
            let tabs = active_tabs(s);
            let tab = s.menu.look.tab.min(tabs.len().saturating_sub(1));
            s.menu.look.row.resize(tabs.len(), 0);
            s.menu.look.row[tab] = row;
            s.menu.look.search_focused = false;
            act_on(s, CONFIRM, std::time::Duration::ZERO);
            true
        }
        HitTarget::Outside => {
            if s.menu.look.search_focused {
                s.menu.look.search_focused = false;
                true
            } else {
                false
            }
        }
    };
    if changed {
        FORCE_REFRESH.store(true, Ordering::Release);
        show(s);
    }
    changed
}

/// Handles mouse movement inside the F10 menu, scrubbing active slider drags.
pub fn on_mouse_move(x: f32, y: f32, w: u32, h: u32) -> bool {
    let mut guard = super::state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    if MOUSE_DRAG_ACTIVE.load(Ordering::Acquire) {
        if let Some(row) = s.menu.look.drag_row {
            let frac = slider_fraction_at(x, w, h);
            if apply_slider_fraction(s, row, frac) {
                FORCE_REFRESH.store(true, Ordering::Release);
                show(s);
                return true;
            }
        }
        return false;
    }
    s.menu.look.drag_row = None;
    if s.menu.look.choosing.is_some() || s.menu.look.ask_close || s.menu.look.ask_reset {
        return false;
    }
    let target = hit_test(x, y);
    let hover_row = match target {
        HitTarget::Row(r) | HitTarget::RowDec(r) | HitTarget::RowInc(r) | HitTarget::RowTrack { row: r, .. } => Some(r),
        _ => None,
    };
    if let Some(row) = hover_row {
        let tabs = active_tabs(s);
        let tab = s.menu.look.tab.min(tabs.len().saturating_sub(1));
        s.menu.look.row.resize(tabs.len(), 0);
        if s.menu.look.row[tab] != row {
            s.menu.look.row[tab] = row;
            FORCE_REFRESH.store(true, Ordering::Release);
            show(s);
            return true;
        }
    }
    false
}

/// Finishes any active F10 mouse slider drag.
pub fn on_mouse_up(_x: f32, _y: f32, _w: u32, _h: u32) -> bool {
    let was_dragging = MOUSE_DRAG_ACTIVE.swap(false, Ordering::AcqRel);
    if let Some(s) = super::state().as_mut() {
        s.menu.look.drag_row = None;
    }
    was_dragging
}

/// Handles mouse-wheel scrolling over the F10 menu list (positive delta scrolls up).
pub fn on_mouse_wheel(delta: i16) -> bool {
    if delta == 0 {
        return false;
    }
    let mut guard = super::state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    let act = if delta > 0 { UP } else { DOWN };
    act_on(s, act, std::time::Duration::ZERO);
    FORCE_REFRESH.store(true, Ordering::Release);
    show(s);
    true
}

/// Applies a search-bar keystroke character (`\u{8}` backspace, `\u{1b}` clear, `\r`/`\n` unfocus).
fn apply_search_char(place: &mut Place, ch: char) -> bool {
    match ch {
        '\u{1b}' => {
            if place.search_focused || !place.search_query.is_empty() {
                place.search_focused = false;
                place.search_query.clear();
                place.tab = 0;
                place.row.clear();
                return true;
            }
            false
        }
        '\u{8}' => {
            if place.search_query.pop().is_some() {
                place.tab = 0;
                place.row.clear();
                true
            } else {
                false
            }
        }
        '\r' | '\n' => {
            if place.search_focused {
                place.search_focused = false;
                true
            } else {
                false
            }
        }
        c if !c.is_control() => {
            if place.search_query.chars().count() < SEARCH_QUERY_MAX_CHARS {
                place.search_focused = true;
                place.search_query.push(c);
                place.tab = 0;
                place.row.clear();
                true
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Toggles F10 search bar focus (`Ctrl+F`).
pub fn toggle_search() -> bool {
    let mut guard = super::state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    s.menu.look.search_focused = !s.menu.look.search_focused;
    s.menu.look.choosing = None;
    FORCE_REFRESH.store(true, Ordering::Release);
    show(s);
    true
}

/// Clears any active F10 search query and unfocuses the search bar.
pub fn clear_search() -> bool {
    let mut guard = super::state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    let changed = apply_search_char(&mut s.menu.look, '\u{1b}');
    if changed {
        FORCE_REFRESH.store(true, Ordering::Release);
        show(s);
    }
    changed
}

/// Handles a typed character when F10 search is focused (or `Ctrl+F` opened it).
pub fn handle_search_char(ch: char) -> bool {
    let mut guard = super::state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    let changed = apply_search_char(&mut s.menu.look, ch);
    if changed {
        FORCE_REFRESH.store(true, Ordering::Release);
        show(s);
    }
    changed
}

/// Renders the Whipped ButterCream search filter bar between the tab bar and row list.
fn paint_search_bar(c: &mut Canvas, geo: Geo, lp: &LookPalette, v: &View) {
    let (x0, y0, x1, y1) = (geo.x(SEARCH_X0), geo.y(SEARCH_Y0), geo.x(SEARCH_X1), geo.y(SEARCH_Y1));
    let active = v.search_focused || !v.search_query.is_empty();
    let bg = if active { lp.card_bg } else { lp.track };
    let border = if active { lp.accent } else { lp.card_border };
    c.rect(x0, y0, x1, y1, bg, if active { 0.94 } else { 0.78 }, true);
    c.outline(x0, y0, x1, y1, geo.s(if active { 1.6 } else { 1.1 }).max(1.0), border, 0.95);
    if active {
        c.rect(x0, y0, x0 + geo.s(3.5).max(2.0), y1, lp.accent_2, 1.0, true);
    }
    let mid = (y0 + y1) * 0.5;
    let f = (BODY_FACE, geo.px(20.0), 400);
    let hint_f = (BODY_FACE, geo.px(18.0), 400);
    let right_note = if !v.search_query.is_empty() {
        format!("{} match{} · Esc", v.match_count, if v.match_count == 1 { "" } else { "es" })
    } else if v.search_focused {
        "Type to filter · Esc".to_owned()
    } else {
        "Ctrl+F".to_owned()
    };
    let nw = c.width(&right_note, hint_f);
    let note_col = if !v.search_query.is_empty() { lp.accent } else { lp.fg_muted };
    c.text(x1 - geo.s(12.0) - nw, mid, &right_note, hint_f, note_col);
    let text_room = (x1 - x0 - nw - geo.s(38.0)).max(geo.s(80.0));
    let (shown, ink) = if v.search_query.is_empty() {
        ("Search settings...", lp.fg_muted)
    } else {
        (v.search_query.as_str(), lp.fg)
    };
    let fitted = c.fitted(shown, f, text_room);
    c.text(x0 + geo.s(14.0), mid, &fitted, f, ink);
}

pub fn set_menu_scale(scale: f32) {
    let clamped = if scale.is_finite() { scale.clamp(0.75, 1.50) } else { 1.0 };
    MENU_SCALE_BITS.store(clamped.to_bits(), Ordering::Release);
    FORCE_REFRESH.store(true, Ordering::Release);
}

pub fn menu_scale_factor() -> f32 {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if let Ok(raw) = std::env::var("LARP_MENU_SCALE")
            && let Ok(pct) = raw.trim().parse::<f32>()
            && pct.is_finite()
        {
            let factor = if pct > 3.0 { pct / 100.0 } else { pct };
            MENU_SCALE_BITS.store(factor.clamp(0.75, 1.50).to_bits(), Ordering::Release);
        }
    });
    f32::from_bits(MENU_SCALE_BITS.load(Ordering::Acquire))
}

/// Signals that F10 painted UI should refresh on the next frame (e.g., after `Alt+Enter` / `display_mode`).
pub fn force_refresh() {
    FORCE_REFRESH.store(true, Ordering::Release);
}

/// Consumes whether an F10 repaint was requested (e.g., by `Alt+Enter`, `display_mode`, or `set_menu_scale`; `Q-1.3`).
pub fn take_force_refresh() -> bool {
    FORCE_REFRESH.swap(false, Ordering::AcqRel)
}

/// Releases any active F10 mouse drag on `WM_CANCELMODE`, `WM_KILLFOCUS`, `WM_CAPTURECHANGED`, or `WM_SIZE` (`W22E-4`).
pub fn cancel_mouse_drag_on_message(message: u32) -> bool {
    // WM_SIZE=0x0005, WM_KILLFOCUS=0x0008, WM_CANCELMODE=0x001F, WM_CAPTURECHANGED=0x0215
    if matches!(message, 0x0005 | 0x0008 | 0x001F | 0x0215) {
        MOUSE_DRAG_ACTIVE.store(false, Ordering::Release);
        if message == 0x0005 {
            FORCE_REFRESH.store(true, Ordering::Release);
        }
        return true;
    }
    false
}

/// The picture of `v` for an output `w` x `h`.
fn paint(v: &View, w: u32, h: u32) -> Option<(u32, u32, Vec<[u8; 4]>)> {
    if w < 64 || h < 36 {
        return None;
    }
    let _ = take_force_refresh();
    let lp = LookPalette::from_overlay(larp_gpu::overlay::palette());
    let mut c = Canvas::new(w, h, v.chinese)?;
    let geo = compute_geo(w, h, menu_scale_factor(), v.text);
    if v.ask_reset {
        paint_reset(&mut c, v, geo, &lp, w, h);
        return Some((w, h, c.finish()));
    }
    if v.ask_close {
        paint_close(&mut c, v, geo, &lp, w, h);
        return Some((w, h, c.finish()));
    }
    // Warm Espresso -> Mocha gradient backdrop (theme-driven, see-through).
    background(c.px(), w, h, (255.0 * (1.0 - f32::from(v.see) / 100.0)).round() as u8, &lp);
    // Signature 3px top horizontal accent -> accent_2 gradient rule across the full screen.
    c.gradient(0.0, 0.0, w as f32, geo.s(3.0).max(2.0), lp.accent, lp.accent_2);
    let line_t = geo.s(1.5).max(1.0);
    let tab_font = (TITLE_FACE, geo.px(27.0), 400);
    let heading_font = (HEAD_FACE, geo.px(35.0), 400);
    let label_font = (BODY_FACE, geo.px(24.0), 400);
    let help_font = (BODY_FACE, geo.px(25.0), 400);
    let help_strong = (BODY_FACE, geo.px(25.0), 600);

    // Header: mini anti-aliased ButterCream Cupcake emblem + two-tone title ("BUTTERCREAM" gold + rest vanilla).
    draw_cupcake_icon(&mut c, geo.x(50.0), geo.y(45.0), geo.s(18.0), &lp);
    let title_font = (TITLE_FACE, geo.px(37.0), 400);
    if let Some((brand, rest)) = v.title.split_once(' ') {
        c.text(geo.x(76.0), geo.y(45.0), brand, title_font, lp.accent);
        let bw = c.width(brand, title_font);
        c.text(geo.x(76.0) + bw, geo.y(45.0), &format!(" {rest}"), title_font, lp.fg);
    } else {
        c.text(geo.x(76.0), geo.y(45.0), &v.title, title_font, lp.accent);
    }
    if let Some(vram) = v.vram {
        paint_header_vram(&mut c, geo, &lp, vram);
    }
    // Tab bar: slanted translucent blocks, active tab in ButterCream Gold with Deep Espresso ink.
    let (ty0, ty1) = (geo.y(TAB_Y0), geo.y(TAB_Y1));
    let tmid = (ty0 + ty1) / 2.0;
    let (key_l, key_r) = if v.pad { ("LB", "RB") } else { ("Q", "E") };
    let (room0, room1) = (geo.x(TAB_ROOM0), geo.x(TAB_ROOM1));
    let (pad_x, gap, slant, fade) = (geo.s(15.0), geo.s(6.0), geo.s(6.0), geo.s(56.0));
    let widths: Vec<f32> = v.tabs.iter().map(|n| c.width(n, tab_font) + 2.0 * pad_x).collect();
    let mut starts = Vec::with_capacity(widths.len());
    let mut x = 0.0;
    for wd in &widths {
        starts.push(x);
        x += wd + gap;
    }
    let row_len = (x - gap).max(0.0);
    let room = room1 - room0;
    let tab_sel = v.tab.min(widths.len().saturating_sub(1));
    let shown_end = widths.get(tab_sel).map_or(0.0, |wd| {
        starts[tab_sel] + wd + if tab_sel + 1 < widths.len() { fade } else { 0.0 }
    });
    let shift = (shown_end - room).max(0.0).min((row_len - room).max(0.0));
    // The strip's ground before the tabs: what hidden parts and the fade go back to.
    let (sx0, sx1) = (0u32, ((room1 + slant * 2.0 + geo.s(400.0)) as u32).min(w));
    let (sy0, sy1) = ((ty0.floor() as u32).saturating_sub(1), (ty1.ceil() as u32 + 1).min(h));
    let ground: Vec<[u8; 4]> = {
        let bits = c.px();
        (sy0..sy1)
            .flat_map(|y| (sx0..sx1).map(move |x| (x, y)))
            .map(|(x, y)| {
                let i = ((y * w + x) * 4) as usize;
                [bits[i], bits[i + 1], bits[i + 2], bits[i + 3]]
            })
            .collect()
    };
    let mut hit_tabs: Vec<(usize, [f32; 4])> = Vec::with_capacity(v.tabs.len());
    for (i, name) in v.tabs.iter().enumerate() {
        let x0 = room0 + starts[i] - shift;
        let x1 = x0 + widths[i];
        if x1 <= room0 - slant || x0 >= room1 + slant {
            continue;
        }
        hit_tabs.push((i, [x0.max(room0), ty0, x1.min(room1), ty1]));
        let active = i == v.tab;
        let (hh, s) = (ty1 - ty0, slant);
        // Both sides lean as "/": the bottom further left than the top.
        c.shape(
            (x0 - s, ty0, x1 + s, ty1),
            if active { lp.accent } else { lp.fg },
            if active { 1.0 } else { 0.14 },
            !active,
            |px, py| {
                let off = s * ((py - ty0) / hh - 0.5);
                (x0 - off - px).max(px - (x1 - off)).max(ty0 - py).max(py - ty1)
            },
        );
        let tw = c.width(name, tab_font);
        c.text(x0 + (widths[i] - tw) / 2.0, tmid, name, tab_font, if active { lp.accent_fg } else { lp.fg });
    }
    // Past the ends: the ground again; just inside an end with more hidden past it, a fade to it.
    let (hidden_l, hidden_r) = (shift > 0.5, row_len - shift > room + 0.5);
    {
        let out = c.px();
        for y in sy0..sy1 {
            for x in sx0..sx1 {
                let fx = x as f32 + 0.5;
                let back = if fx < room0 || fx > room1 {
                    1.0
                } else if hidden_r && fx > room1 - fade {
                    (fx - (room1 - fade)) / fade
                } else if hidden_l && fx < room0 + fade {
                    ((room0 + fade) - fx) / fade
                } else {
                    0.0
                };
                if back > 0.0 {
                    let g = ground[((y - sy0) * (sx1 - sx0) + (x - sx0)) as usize];
                    let (i, k) = (((y * w + x) * 4) as usize, back.min(1.0));
                    for b in 0..3 {
                        out[i + b] = (f32::from(out[i + b]) * (1.0 - k) + f32::from(g[b]) * k).round() as u8;
                    }
                    // GDI's letters leave the alpha at 0: the ground's is kept.
                    out[i + 3] = g[3].max(out[i + 3]);
                }
            }
        }
    }
    let right_key = (room0 + row_len.min(room) + geo.s(35.0)).min(room1 + geo.s(35.0));
    for (kname, kx) in [(key_l, geo.x(48.0)), (key_r, right_key)] {
        let kf = (HEAD_FACE, geo.px(19.0), 700);
        let kw = c.width(kname, kf);
        let (bw, bh) = ((kw + geo.s(12.0)).max(geo.s(30.0)), geo.s(22.0));
        c.rect(kx - bw / 2.0, tmid - bh / 2.0, kx + bw / 2.0, tmid + bh / 2.0, lp.accent, 1.0, true);
        c.text(kx - kw / 2.0, tmid, kname, kf, lp.accent_fg);
    }

    paint_search_bar(&mut c, geo, &lp, v);

    // The list: rows always 68 high (the list scrolls), a heading 68 high with 30 before it.
    let (top, bottom) = (LIST_TOP, LIST_BOTTOM);
    let (ys, content_end, scroll) = compute_list_layout(&v.lines, v.picked);
    let (lx0, lx1) = (LIST_X0, LIST_X1);
    let arrow_right = ARROW_RIGHT;
    let yes_no = (t("menu.choice.on"), t("menu.choice.off"));
    let mut counter = (0, 0);
    let mut hit_rows: Vec<HitRow> = Vec::new();
    let mut item_idx = 0usize;
    for (i, (l, &(y0, y1))) in v.lines.iter().zip(&ys).enumerate() {
        let this_item = if matches!(l, Line::Row { .. }) {
            let idx = item_idx;
            item_idx += 1;
            counter.1 += 1;
            if i == v.picked {
                counter.0 = counter.1;
            }
            Some(idx)
        } else {
            None
        };
        let (y0, y1) = (y0 - scroll, y1 - scroll);
        if y0 < top - 0.5 || y1 > bottom + 0.5 {
            continue;
        }
        // A heading is not left at the foot without its first row.
        if matches!(l, Line::Heading(_)) && ys.get(i + 1).is_some_and(|&(_, next)| next - scroll > bottom + 0.5) {
            continue;
        }
        let mid = geo.y((y0 + y1) / 2.0);
        match l {
            Line::Heading(title) => c.text(geo.x(lx0), geo.y(y0 + 35.0), title, heading_font, lp.accent),
            Line::Row { label, value, values, control, dim, pending } => {
                if let Some(idx) = this_item {
                    hit_rows.push(HitRow {
                        item_idx: idx,
                        y0: geo.y(y0),
                        y1: geo.y(y1),
                        choice_count: values.len(),
                        is_switch: matches!(control, Control::Switch(_)),
                    });
                }
                let picked = i == v.picked;
                let ink = if picked { lp.accent_fg } else if *dim { lp.dim } else { lp.fg };
                if picked {
                    c.gradient(geo.x(lx0), geo.y(y0 + 2.0), geo.x(lx1), geo.y(y1 - 2.0), lp.accent, lp.accent_light);
                    c.rect(geo.x(lx0), geo.y(y0 + 2.0), geo.x(lx0 + 4.0), geo.y(y1 - 2.0), lp.accent_2, 1.0, true);
                } else {
                    c.rect(geo.x(lx0), geo.y(y1) - line_t, geo.x(950.0), geo.y(y1), lp.card_border, 0.32, false);
                }
                if *pending {
                    c.disc(geo.x(lx0 + 11.0), mid, geo.s(3.8), lp.accent_2);
                }
                let label = c.fitted(label, label_font, geo.s(510.0));
                c.text(geo.x(lx0 + 20.0), mid, &label, label_font, ink);
                let label_end = geo.x(lx0 + 20.0) + c.width(&label, label_font);
                draw_control(&mut c, geo, &lp, *control, value, values, mid, arrow_right, picked, *dim, label_font, label_end, yes_no);
            }
        }
    }
    // Skip overwriting cached hit boxes during `show()`'s tiny 320x180 GDI probe.
    if w >= 640 && h >= 360 {
        *HIT_LAYOUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(CachedHitLayout {
            geo,
            search_rect: [geo.x(SEARCH_X0), geo.y(SEARCH_Y0), geo.x(SEARCH_X1), geo.y(SEARCH_Y1)],
            tabs: hit_tabs,
            rows: hit_rows,
        });
    }
    // Where the row picked is in the list, under it at the left: "17 / 24".
    if counter.0 > 0 {
        let (cf, cy) = ((BODY_FACE, geo.px(23.0), 400), geo.y(879.0));
        let here = counter.0.to_string();
        let rest = format!("  /  {}", counter.1);
        c.text(geo.x(lx0), cy, &here, cf, lp.accent);
        let hw = c.width(&here, cf);
        c.text(geo.x(lx0) + hw, cy, &rest, cf, lp.fg_muted);
    }
    // More above or below: a thin light bar at the list's right, as long as the part shown.
    let total = content_end - top;
    if total > bottom - top + 0.5 {
        let (bx0, bx1) = (geo.x(978.0), geo.x(985.0));
        let shown = (bottom - top) / total;
        let t0 = top + (bottom - top) * (scroll / total);
        let t1 = (t0 + (bottom - top) * shown).min(bottom);
        c.rect(bx0, geo.y(t0), bx1, geo.y(t1), lp.accent, 0.45, true);
    }

    // Right-side structured help card: subtle translucent Mocha card + 1px Caramel Edge outline + 2px Gold->Berry divider.
    let (hx0, hx1): (f32, f32) = (1182.0, 1869.0);
    c.rect(geo.x(hx0 - 26.0), geo.y(top - 12.0), geo.x(hx1 + 22.0), geo.y(978.0), lp.card_bg, 0.45, false);
    c.outline(geo.x(hx0 - 26.0), geo.y(top - 12.0), geo.x(hx1 + 22.0), geo.y(978.0), geo.s(1.5).max(1.0), lp.card_border, 0.65);
    let mut hy = top;
    c.text(geo.x(hx0), geo.y(hy + 35.0), &v.help_title, heading_font, lp.fg);
    c.gradient(
        geo.x(hx0),
        geo.y(hy + 63.0),
        geo.x(hx1),
        geo.y(hy + 63.0) + geo.s(2.0).max(1.5),
        lp.accent,
        lp.accent_2,
    );
    hy += 109.0;
    let step = 39.0;
    for l in c.wrap(&v.help_text, help_font, geo.s(hx1 - hx0)) {
        c.text(geo.x(hx0), geo.y(hy), &l, help_font, lp.fg_muted);
        hy += step;
    }
    if v.options.len() > 1 {
        hy += 18.0;
        c.text(geo.x(hx0), geo.y(hy), &v.words.options, help_strong, lp.fg);
        hy += 40.0;
        let badge_font = (BODY_FACE, geo.px(21.0), 600);
        for (n, opt) in v.options.iter().enumerate() {
            if hy > 955.0 {
                break;
            }
            if v.choosing == Some(n) {
                let bar_color = if opt.usable { lp.accent } else { lp.warn };
                let strip_color = if opt.usable { lp.accent_2 } else { (0xF2, 0x6D, 0x7D) };
                c.rect(geo.x(hx0), geo.y(hy - 19.0), geo.x(hx1), geo.y(hy + 19.0), bar_color, 0.22, true);
                c.rect(geo.x(hx0), geo.y(hy - 19.0), geo.x(hx0 + 6.0), geo.y(hy + 19.0), strip_color, 1.0, true);
            }
            let badge_reserve = if let Some(badge) = &opt.badge {
                let tag = format!("[{badge}]");
                let bw = c.width(&tag, badge_font);
                let badge_ink = if !opt.usable {
                    (0xF2, 0x6D, 0x7D)
                } else if badge.contains("Restart") {
                    lp.warn
                } else if badge == "Auto" {
                    lp.fg_muted
                } else {
                    (0x6E, 0xE7, 0xA8)
                };
                c.text(geo.x(hx1 - 8.0) - bw, geo.y(hy), &tag, badge_font, badge_ink);
                bw + geo.s(18.0)
            } else {
                0.0
            };
            let max_text_w = (geo.s(hx1 - hx0 - 34.0) - badge_reserve).max(geo.s(120.0));
            let label = c.fitted(&opt.text, if opt.current { help_strong } else { help_font }, max_text_w);
            let ink = if opt.current {
                lp.accent
            } else if !opt.usable {
                lp.dim
            } else {
                lp.fg
            };
            c.text(
                geo.x(hx0 + 26.0),
                geo.y(hy),
                &label,
                if opt.current { help_strong } else { help_font },
                ink,
            );
            hy += 38.0;
        }
    }
    if !v.notes.is_empty() {
        hy += 18.0;
        for note in &v.notes {
            // A line after a tab: plain help under the accented warning.
            let (warn, plain) = note.split_once('\t').unwrap_or((note.as_str(), ""));
            for (part, ink, f) in [(warn, lp.accent_2, (BODY_FACE, geo.px(23.0), 400)), (plain, lp.fg_muted, help_font)] {
                for l in c.wrap(part, f, geo.s(hx1 - hx0)) {
                    if hy > 970.0 {
                        break;
                    }
                    c.text(geo.x(hx0), geo.y(hy), &l, f, ink);
                    hy += step;
                }
            }
        }
    }

    // The foot: what the menu says, and the buttons.
    let foot_mid = geo.y(1036.0);
    let foot_px = geo.px(30.0);
    let mut right = geo.x(1884.0);
    for (word, key) in v.words.buttons.iter().rev() {
        right = foot_button(&mut c, geo, &lp, right, foot_mid, word, *key, v.pad, foot_px);
        right -= geo.s(36.0);
    }
    if let Some(note) = &v.foot_note {
        let f = (BODY_FACE, geo.px(24.0), 400);
        let beside = right - geo.x(33.0);
        let (mid, room) = if c.width(note, f) <= beside { (foot_mid, beside) } else { (geo.y(990.0), geo.s(1851.0)) };
        let note = c.fitted(note, f, room);
        c.text(geo.x(33.0), mid, &note, f, lp.warn);
    }

    Some((w, h, c.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_sections_and_vendor_filter() {
        assert_eq!(graphics_section("shadow_soft_shadows"), 1);
        assert_eq!(graphics_section("rt_local_shadows"), 1);
        assert_eq!(graphics_section("water_quality"), 2);
        assert_eq!(graphics_section("tex_lod_scale_hd"), 4);
        assert_eq!(graphics_section("grass_quality"), 3);
        assert_eq!(graphics_section("ai_behavior_quality"), 3);
        assert_eq!(graphics_section("physics_quality"), 3);
        assert_eq!(graphics_section("lighting_quality"), 0);
        assert!(hidden_untested("desired_fps"));
        assert!(!hidden_untested("shadow_soft_shadows"));
        assert!(!hidden_untested("sharpen_intensity"));

        assert!(hidden_for_vendor("reflex", larp_gpu::vendor::AMD));
        assert!(!hidden_for_vendor("reflex", larp_gpu::vendor::NVIDIA));
        assert!(hidden_for_vendor("anti_lag2", larp_gpu::vendor::NVIDIA));
        assert!(hidden_for_vendor("anti_lag2", larp_gpu::vendor::INTEL));
        assert!(!hidden_for_vendor("anti_lag2", larp_gpu::vendor::AMD));
        assert!(!hidden_for_vendor("reflex", 0));
        assert!(!hidden_for_vendor("anti_lag2", 0));

        for k in ["*dlss_nr_status", "+dlss_nr", "+dlss_nr_scale", "+dlss_nr_style", "+dlss_nr_intensity"] {
            assert!(!hidden_for_vendor(k, larp_gpu::vendor::NVIDIA), "{k} on NVIDIA");
            assert!(hidden_for_vendor(k, larp_gpu::vendor::AMD), "{k} on AMD");
            assert!(hidden_for_vendor(k, larp_gpu::vendor::INTEL), "{k} on Intel");
            assert!(!hidden_for_vendor(k, 0), "{k} on unknown");
        }
    }

    #[test]
    fn close_modal_paints_over_menu() {
        let _guard = LOOK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut v = sample(false);
        v.ask_close = true;
        v.staged = 3;
        let (w, h, px) = paint(&v, 640, 360).expect("painted close modal");
        assert_eq!(px.len(), (w * h) as usize);
        assert!(px.iter().all(|p| p[3] == 255));
    }

    #[test]
    fn finish_gives_rgba_with_gdi_letters_solid() {
        let mut c = Canvas::new(3, 1, false).unwrap();
        c.px().copy_from_slice(&[1, 2, 3, 0, 10, 20, 30, 204, 7, 8, 9, 255]);
        assert_eq!(c.finish(), [[3, 2, 1, 255], [30, 20, 10, 204], [9, 8, 7, 255]]);
        let mut bytes = vec![0u8; 13];
        bytes[1..].copy_from_slice(&[1, 2, 3, 0, 10, 20, 30, 204, 7, 8, 9, 255]);
        let off = &bytes[1..];
        assert_ne!(off.as_ptr() as usize % 4, 0);
        assert_eq!(to_rgba(off), [[3, 2, 1, 255], [30, 20, 10, 204], [9, 8, 7, 255]]);
    }

    #[test]
    fn the_reset_question_paints_over_all_of_the_menu() {
        let _guard = LOOK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (_, _, px) = paint(&sample(true), 640, 360).unwrap();
        assert!(px.iter().all(|p| p[3] == 255));
    }

    fn sample(ask_reset: bool) -> View {
        let row = |label: &str, control| Line::Row {
            label: label.into(),
            value: "b".into(),
            values: vec!["a".into(), "b".into()],
            control,
            dim: false,
            pending: true,
        };
        View {
            chinese: false,
            title: "BUTTERCREAM SETTINGS".into(),
            tabs: (0..7).map(|i| format!("TAB NUMBER {i}")).collect(),
            tab: 5,
            lines: vec![Line::Heading("H".into()), row("one", Control::Choice), row("two", Control::Switch(true))],
            picked: 1,
            help_title: "T".into(),
            help_text: "some help text that wraps".into(),
            options: vec![OptionChoice::plain("a".into(), true), OptionChoice::plain("b".into(), false)],
            choosing: None,
            notes: vec!["note\tplain".into()],
            foot_note: Some("pending".into()),
            pad: false,
            ask_reset,
            ask_close: false,
            staged: 0,
            see: 20,
            text: 1.0,
            vram: None,
            search_query: String::new(),
            search_focused: false,
            match_count: 2,
            words: Words {
                options: "Options".into(),
                buttons: [('Y', "RESET ALL"), ('X', "RESET"), ('T', "TAB"), ('A', "SELECT"), ('B', "BACK")].map(|(k, w)| (w.to_owned(), k)),
                reset_title: "RESET?".into(),
                reset_text: "text".into(),
                yes: "YES".into(),
                no: "NO".into(),
            },
        }
    }

    #[test]
    fn paints() {
        let _guard = LOOK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for ask in [false, true] {
            let (w, h, px) = paint(&sample(ask), 1280, 720).expect("painted");
            assert_eq!(px.len(), (w * h) as usize);
            assert!(px.iter().any(|p| p[3] == 255));
        }
        // The background is see-through.
        let (_, _, px) = paint(&sample(false), 1280, 720).unwrap();
        assert!(px.iter().any(|p| p[3] == 204));
    }

    /// A picture of the look in `LARP_MENU_SHOT` (a .ppm file), to compare with Darner's.
    #[test]
    #[ignore = "writes a picture; run with LARP_MENU_SHOT"]
    fn look_picture() {
        let Some(path) = std::env::var_os("LARP_MENU_SHOT") else { return };
        let (w, h, px) = paint(&sample(false), 1920, 1080).unwrap();
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        for p in px {
            ppm.extend_from_slice(&p[..3]);
        }
        std::fs::write(path, ppm).unwrap();
    }

    /// Writes multi-theme ButterCream F10 preview PPMs into `LARP_BRAND_SHOT_DIR` for visual QA.
    #[test]
    #[ignore = "writes preview PPMs; run with LARP_BRAND_SHOT_DIR"]
    fn brand_ui_gallery() {
        let Some(dir) = std::env::var_os("LARP_BRAND_SHOT_DIR") else { return };
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let mut realistic = View {
            chinese: false,
            title: "BUTTERCREAM SETTINGS".into(),
            tabs: vec![
                "GRAPHICS".into(),
                "PERFORMANCE".into(),
                "DISPLAY".into(),
                "CONTROLS".into(),
                "SYSTEM".into(),
            ],
            tab: 0,
            lines: vec![
                Line::Heading("RAY TRACING & LIGHTING".into()),
                Line::Row {
                    label: "Ray tracing quality".into(),
                    value: "Full".into(),
                    values: vec!["Off".into(), "Medium".into(), "Full".into()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Line::Row {
                    label: "DLSS Super Resolution".into(),
                    value: "Quality (0.67x)".into(),
                    values: vec!["Off".into(), "Performance".into(), "Quality (0.67x)".into()],
                    control: Control::Choice,
                    dim: false,
                    pending: true,
                },
                Line::Row {
                    label: "NVIDIA Reflex Low Latency".into(),
                    value: "On".into(),
                    values: vec!["Off".into(), "On".into()],
                    control: Control::Switch(true),
                    dim: false,
                    pending: false,
                },
                Line::Row {
                    label: "RT Local Shadows".into(),
                    value: "Off".into(),
                    values: vec!["Off".into(), "On".into()],
                    control: Control::Switch(false),
                    dim: false,
                    pending: true,
                },
                Line::Heading("WORLD & STREAMING".into()),
                Line::Row {
                    label: "Menu theme".into(),
                    value: "ButterCream".into(),
                    values: vec![
                        "ButterCream".into(),
                        "Red Velvet".into(),
                        "Vice Night".into(),
                        "Obsidian".into(),
                        "Light Frosting".into(),
                    ],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
                Line::Row {
                    label: "Field of View (On Foot)".into(),
                    value: "+10 deg".into(),
                    values: vec!["0".into(), "+10 deg".into()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                },
            ],
            picked: 2,
            help_title: "DLSS SUPER RESOLUTION".into(),
            help_text: "Renders the 3D scene at a lower internal resolution and reconstructs crisp native output with AI temporal upscaling. Staged changes apply together when you close F10.".into(),
            options: vec![
                OptionChoice::plain("Off (Native)".into(), false),
                OptionChoice::plain("Performance (0.50x)".into(), false),
                OptionChoice::plain("Quality (0.67x)".into(), true),
            ],
            choosing: None,
            notes: vec![
                "Staged\tApplies in a single batch when you close this menu.".into(),
            ],
            foot_note: Some("2 staged changes pending — close F10 to Apply or Discard".into()),
            pad: false,
            ask_reset: false,
            ask_close: false,
            staged: 2,
            see: 12,
            text: 1.0,
            vram: Some(larp_gpu::cardmem_observed::HeaderVram::from_figures(
                8 * (1u64 << 30),
                12 * (1u64 << 30),
                11 * (1u64 << 30),
                true,
            )),
            search_query: String::new(),
            search_focused: false,
            match_count: 6,
            words: Words {
                options: "Options".into(),
                buttons: [
                    ('Y', "RESET ALL"),
                    ('X', "RESET"),
                    ('T', "TAB"),
                    ('A', "SELECT"),
                    ('B', "BACK"),
                ]
                .map(|(k, w)| (w.to_owned(), k)),
                reset_title: "RESET ALL?".into(),
                reset_text: "Restore default ButterCream settings.".into(),
                yes: "YES".into(),
                no: "NO".into(),
            },
        };
        let write_ppm = |name: &str, v: &View| {
            let (w, h, px) = paint(v, 1920, 1080).unwrap();
            let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
            // Composite semi-transparent pixels over a dark night-city synthetic backdrop so alpha looks true-to-game.
            for (idx, p) in px.iter().enumerate() {
                let x = (idx as u32) % w;
                let y = (idx as u32) / w;
                let bg = [
                    (28 + (x * 40 / w)) as u8,
                    (24 + (y * 36 / h)) as u8,
                    (42 + ((w - x) * 45 / w)) as u8,
                ];
                let a = f32::from(p[3]) / 255.0;
                for ch in 0..3 {
                    let out = (f32::from(p[ch]) * a + f32::from(bg[ch]) * (1.0 - a)).round() as u8;
                    ppm.push(out);
                }
            }
            std::fs::write(dir.join(name), ppm).unwrap();
        };

        larp_gpu::overlay::set_theme("buttercream");
        write_ppm("01-f10-painted-buttercream.ppm", &realistic);

        larp_gpu::overlay::set_theme("frosting");
        write_ppm("03-f10-painted-frosting.ppm", &realistic);

        larp_gpu::overlay::set_theme("velvet");
        write_ppm("04-f10-painted-velvet.ppm", &realistic);

        larp_gpu::overlay::set_theme("buttercream");
        realistic.ask_close = true;
        write_ppm("02-f10-painted-close-modal.ppm", &realistic);
    }

    #[test]
    fn unavailable_upscaler_or_fg_choice_is_rejected_with_immediate_reason() {
        let up_def = larp_game::settings::SETTINGS
            .iter()
            .find(|s| s.key == "upscaler")
            .expect("upscaler setting");
        let fsr_idx = up_def.choices.iter().position(|c| c.text == "fsr").unwrap() + 1;
        let off_idx = up_def.choices.iter().position(|c| c.text == "off").unwrap() + 1;

        assert!(choice_rejection(up_def, off_idx).is_none());
        let st = backend_status_for(up_def, fsr_idx).expect("fsr backend status");
        if !st.usable {
            assert!(choice_rejection(up_def, fsr_idx).is_some());
            assert!(!st.reason.is_empty());
        }

        let fg_def = larp_game::settings::SETTINGS
            .iter()
            .find(|s| s.key == "frame_generator")
            .expect("frame_generator setting");
        let mvfg_idx = fg_def.choices.iter().position(|c| c.text == "mvfg").unwrap() + 1;
        let mvfg_st = backend_status_for(fg_def, mvfg_idx).expect("mvfg status");
        assert!(mvfg_st.usable);
        assert_eq!(mvfg_st.badge, "Built-in");
    }

    #[test]
    fn header_vram_bar_paints_brand_status_tokens() {
        let _guard = LOOK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gib = 1u64 << 30;
        let lp = LookPalette::from_overlay(larp_gpu::overlay::OverlayPalette::BUTTERCREAM);
        assert_eq!(lp.ok, (0x6E, 0xE7, 0xA8));
        assert_eq!(lp.warn, (0xF5, 0xB9, 0x42));
        assert_eq!(lp.danger, (0xF2, 0x6D, 0x7D));
        assert_eq!(lp.accent, (0xF4, 0xC9, 0x7A));
        assert_eq!(lp.accent_fg, (0x1A, 0x11, 0x0C));
        assert_eq!(lp.fg, (0xFF, 0xF5, 0xE4));

        larp_gpu::overlay::set_theme("buttercream");
        for (used, rgb) in [
            (5 * gib, [0x6E, 0xE7, 0xA8]),
            (10 * gib, [0xF5, 0xB9, 0x42]),
            (12 * gib, [0xF2, 0x6D, 0x7D]),
        ] {
            let mut v = sample(false);
            v.vram = Some(larp_gpu::cardmem_observed::HeaderVram::from_figures(
                used, 12 * gib, 11 * gib, true,
            ));
            let (_, _, px) = paint(&v, 1920, 1080).expect("painted with vram bar");
            assert!(
                px.iter().any(|p| p[0] == rgb[0] && p[1] == rgb[1] && p[2] == rgb[2]),
                "missing expected VRAM status token {rgb:?}"
            );
        }
    }

    #[test]
    fn w17e_settings_keys_are_placed_in_layout() {
        let keys: Vec<&str> = LAYOUT
            .iter()
            .flat_map(|(_, secs)| secs.iter().flat_map(|(_, ks)| ks.iter().copied()))
            .collect();
        for required in [
            "+upscaler_sharpener",
            "+raw_reflections",
            "+texture_sharpness",
            "+color_filter",
            "+perf_overlay",
            "full_size_reflections",
            "hdr_vignette",
            "*dlss_nr_status",
            "+dlss_nr",
            "+dlss_nr_scale",
            "+dlss_nr_style",
            "+dlss_nr_intensity",
        ] {
            assert!(keys.contains(&required), "missing F10 LAYOUT entry: {required}");
        }
    }

    #[test]
    fn reset_upscaler_mode_target_matches_native_availability() {
        assert_eq!(reset_upscaler_mode_target(true), "native");
        assert_eq!(reset_upscaler_mode_target(false), "quality");
    }

    #[test]
    fn menu_drag_cancel_and_scale_bounds() {
        let _guard = LOOK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        MOUSE_DRAG_ACTIVE.store(true, Ordering::Release);
        assert!(cancel_mouse_drag_on_message(0x001F)); // WM_CANCELMODE
        assert!(!MOUSE_DRAG_ACTIVE.load(Ordering::Acquire));
        MOUSE_DRAG_ACTIVE.store(true, Ordering::Release);
        assert!(cancel_mouse_drag_on_message(0x0008)); // WM_KILLFOCUS
        assert!(cancel_mouse_drag_on_message(0x0215)); // WM_CAPTURECHANGED
        assert!(cancel_mouse_drag_on_message(0x0005)); // WM_SIZE
        assert!(!cancel_mouse_drag_on_message(0x0200)); // WM_MOUSEMOVE
        set_menu_scale(2.5);
        assert!((menu_scale_factor() - 1.50).abs() < 1e-4);
        assert!(take_force_refresh());
        assert!(!take_force_refresh());
        assert!(paint(&sample(false), 1280, 720).is_some());
        set_menu_scale(0.1);
        assert!((menu_scale_factor() - 0.75).abs() < 1e-4);
        set_menu_scale(1.0);
        let _ = take_force_refresh();
    }

    static LOOK_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn mouse_hit_test_and_slider_drag_state_lifecycle() {
        let _guard = LOOK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_menu_scale(1.0);
        let mut v = sample(false);
        // Add a multi-choice slider row (10 values) to verify RowTrack hit-testing & paint.
        v.lines.push(Line::Row {
            label: "Exposure".into(),
            value: "5".into(),
            values: (0..10).map(|i| i.to_string()).collect(),
            control: Control::Choice,
            dim: false,
            pending: false,
        });
        v.tab = 0;
        let (w, h, _px) = paint(&v, 1920, 1080).expect("painted");
        let geo = compute_geo(w, h, 1.0, 1.0);

        // Search bar hit box sits cleanly between tabs and first list row.
        assert_eq!(hit_test(geo.x(200.0), geo.y(140.0)), HitTarget::SearchBar);
        assert_eq!(hit_test(geo.x(150.0), geo.y(95.0)), HitTarget::Tab(0));
        // Row 0 ("one", 2 choices) left/right chevron & row body.
        let r0_y = geo.y(LIST_TOP + LIST_ROW_H * 1.5);
        assert_eq!(hit_test(geo.x(200.0), r0_y), HitTarget::Row(0));
        assert_eq!(hit_test(geo.x(ARROW_LEFT_HIT + 4.0), r0_y), HitTarget::RowDec(0));
        assert_eq!(hit_test(geo.x(ARROW_RIGHT_HIT + 4.0), r0_y), HitTarget::RowInc(0));
        // Row 2 ("Exposure", 10 choices) track scrub region.
        let r2_y = geo.y(LIST_TOP + LIST_ROW_H * 3.5);
        let mid_x = geo.x((SLIDER_DRAG_X0 + SLIDER_DRAG_X1) * 0.5);
        assert_eq!(
            hit_test(mid_x, r2_y),
            HitTarget::RowTrack { row: 2, norm: 500 }
        );
        assert!((slider_fraction_at(geo.x(SLIDER_DRAG_X0), w, h) - 0.0).abs() < 1e-4);
        assert!((slider_fraction_at(geo.x(SLIDER_DRAG_X1), w, h) - 1.0).abs() < 1e-4);

        // Drag state clears on both mouse-up and Win32 cancel messages.
        MOUSE_DRAG_ACTIVE.store(true, Ordering::Release);
        assert!(is_mouse_drag_active());
        assert!(on_mouse_up(mid_x, r2_y, w, h));
        assert!(!is_mouse_drag_active());
        MOUSE_DRAG_ACTIVE.store(true, Ordering::Release);
        assert!(cancel_mouse_drag_on_message(0x001F));
        assert!(!is_mouse_drag_active());
        assert_eq!(hit_test(geo.x(1700.0), geo.y(500.0)), HitTarget::Outside);
    }

    #[test]
    fn search_filter_matches_labels_and_keys_and_esc_clears() {
        let _guard = LOOK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_menu_scale(1.0);
        assert!(query_matches_fields("", "Shadow Quality", "shadow_quality"));
        assert!(query_matches_fields("dlss super", "DLSS Super Resolution", "upscaler"));
        assert!(query_matches_fields("color_filter", "Color filter (yellow-cast)", "color_filter"));
        assert!(!query_matches_fields("reflex", "Shadow Quality", "shadow_quality"));

        let mut place = Place::default();
        assert!(apply_search_char(&mut place, 'd'));
        assert!(apply_search_char(&mut place, 'l'));
        assert!(place.search_focused);
        assert_eq!(place.search_query, "dl");
        assert!(apply_search_char(&mut place, '\u{8}'));
        assert_eq!(place.search_query, "d");
        assert!(apply_search_char(&mut place, '\r'));
        assert!(!place.search_focused);
        assert_eq!(place.search_query, "d");
        assert!(apply_search_char(&mut place, '\u{1b}'));
        assert!(!place.search_focused);
        assert!(place.search_query.is_empty());

        // Active search bar paints cleanly using Whipped ButterCream brand tokens.
        larp_gpu::overlay::set_theme("buttercream");
        let mut v = sample(false);
        v.search_focused = true;
        v.search_query = "dlss".into();
        v.match_count = 1;
        let (_, _, px) = paint(&v, 1280, 720).expect("painted with search bar");
        // Berry Rose focus accent strip (#F06E9C) and Vanilla Ink (#FFF5E4) present.
        assert!(px.iter().any(|p| p[0] == 0xF0 && p[1] == 0x6E && p[2] == 0x9C));
        assert!(px.iter().any(|p| p[0] == 0xFF && p[1] == 0xF5 && p[2] == 0xE4));
    }
}
