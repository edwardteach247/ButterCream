//! The settings menu over the game: toggled with F10, driven by a pad's
//! d-pad or left stick, A and B and the shoulders, or by the keyboard's
//! arrows, Enter, Escape, Tab and the page keys (`crate::modules::gameinput`
//! gives the buttons held at each of its polls). While it is open, and
//! until everything is let go after it closes, the title is given no pad
//! or keyboard input. Drawn by `larp_gpu::overlay`.

use std::time::{Duration, Instant};

use larp_game::settings::{Page, Target, When};
use larp_gpu::overlay::{self, Band, Panel, Row, Span, Tone};

use crate::modules::gameinput::{mouse, padcfg};

use super::handback::HandBack;
use super::{Pick, QUEUED, State, file, save, state};

/// The menu's actions, as bits of what is held.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const CONFIRM: u32 = 0x10;
pub const BACK: u32 = 0x20;
pub const PREV_PAGE: u32 = 0x40;
pub const NEXT_PAGE: u32 = 0x80;
pub const TOGGLE: u32 = 0x100;
/// Not the menu's: F7 switches the `first_person` option, menu open or not.
pub const FIRST_PERSON: u32 = 0x200;
/// The row picked back to its default (X on a pad, Space).
pub const RESET: u32 = 0x400;
/// Every option of the tab back to its default, asked first (Y on a pad, F).
pub const RESET_ALL: u32 = 0x800;

static OPEN_REQUESTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Schedules an open on the next input poll (used by native pause menu `<Settings> PC`).
pub(super) fn request_open() {
    OPEN_REQUESTED.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether the last press came from a pad (the new look shows its buttons).
pub fn from_pad(pad: bool) {
    if let Some(s) = state().as_mut() {
        s.menu.look.pad = pad;
    }
}

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A direction held repeats after this, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);

const COLUMNS: u16 = 76;
/// Options shown at once; the list scrolls past them.
const VISIBLE: usize = 14;
const LABEL_AT: u16 = 2;
const VALUE_AT: u16 = 34;
const SLIDER_VAL_AT: u16 = 28;
const SLIDER_START: u16 = 39;
const SLIDER_END: u16 = 58;
const SLIDER_RESET: &str = "[Reset]";
const WHEN_AT: u16 = 60;
/// Rows of the selected option's description.
const ABOUT_ROWS: usize = 2;
/// Rows of when its change takes effect.
const EFFECT_ROWS: usize = 2;

const PAGE_COUNT: usize = 4;
const TAB_PICTURE: usize = 0;
const TAB_CONTROLS: usize = 1;
const TAB_PAD: usize = 2;
const TAB_UNTESTED: usize = 3;

/// Look sensitivity multiplier presets offered in `F10 -> Controls`.
const SENS_STEPS: &[f32] = &[
    0.20, 0.35, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00,
];
const SMOOTH_STEER_STEPS: &[Option<f32>] = &[None, Some(80.0), Some(120.0), Some(180.0), Some(250.0)];
const SOFT_TRIGGER_STEPS: &[f32] = &[0.25, 0.35, 0.45, 0.55, 0.65, 0.75];

/// Rows of the `Controls` tab: MnK options, rebindable actions, and Reset.
#[derive(Clone, Copy, Debug)]
enum ControlRow {
    Enabled,
    Sensitivity,
    InvertY,
    WheelInvert,
    ScopeZoom,
    KeyboardLayout,
    SmoothSteering,
    SoftTriggerScale,
    VehicleAutoCenter,
    Bind(usize),
    ResetDefaults,
}

fn control_rows() -> Vec<ControlRow> {
    let mut rows = vec![
        ControlRow::Enabled,
        ControlRow::Sensitivity,
        ControlRow::InvertY,
        ControlRow::WheelInvert,
        ControlRow::ScopeZoom,
        ControlRow::KeyboardLayout,
        ControlRow::SmoothSteering,
        ControlRow::SoftTriggerScale,
        ControlRow::VehicleAutoCenter,
    ];
    for i in 0..mouse::CONTROLS.len() {
        rows.push(ControlRow::Bind(i));
    }
    rows.push(ControlRow::ResetDefaults);
    rows
}

#[derive(Clone, Copy, Debug)]
enum PadRow {
    Info,
    Layout,
    Vibration,
    TestVibration,
    DeadZone,
    Bind(usize),
    Reset,
}

#[derive(Clone, Copy, Debug)]
struct PadBind {
    target: usize,
    wait_release: bool,
    since: Instant,
}

#[derive(Clone, Copy, Debug)]
struct Rebind {
    control_idx: usize,
    /// Wait for the Enter/A press that started rebinding to be released first.
    wait_release: bool,
}

#[derive(Default)]
pub(super) struct Menu {
    open: bool,
    page: usize,
    /// Per page: the option the cursor is on and the first one shown.
    cursor: [usize; PAGE_COUNT],
    top: [usize; PAGE_COUNT],
    /// While a value is being chosen: its index in the option's picks
    /// (0 the default on settings pages).
    edit: Option<usize>,
    /// While waiting for the user to press a key to rebind.
    rebind: Option<Rebind>,
    /// While waiting for the user to press a controller button in `F10 -> Pad`.
    pad_bind: Option<PadBind>,
    /// Ignore navigation keys until all keys are released after a rebind finishes.
    rebind_swallow: bool,
    /// What was held at the last poll.
    held: u32,
    /// The direction repeating, when it repeats next, and when the hold began (for slider acceleration).
    repeat: Option<(u32, Instant, Instant)>,
    /// Closed: holds input only while a menu action stays held (immune to stuck OS keys / drifting sticks).
    handback: HandBack,
    /// A line for the next panel (a confirmation or refused change).
    pub(super) note: Option<String>,
    /// The menu's own file (style, console, see-through and the start
    /// options), as key and value; `None` until read.
    values: Option<std::collections::BTreeMap<String, String>>,
    /// Interactive mouse-drag state for classic `Band::Slider` rows (`skuza-oss/vodka` `ad61e45`).
    slider_held: bool,
    /// Active drag `(page_list_row_idx, opt_idx)` while left mouse button is held on a slider.
    slider_drag: Option<(usize, usize)>,
    /// Where the cursor is in the new look.
    pub(super) look: super::look::Place,
}

fn is_slider_option(opt: &super::Opt) -> bool {
    opt.env.is_none()
        && matches!(
            opt.def.target,
            Target::Fov(_)
                | Target::Exposure
                | Target::HdrPaperWhite
                | Target::DrawScale
                | Target::CrowdDensity
                | Target::TrafficDensity
        )
        && !opt.def.choices.is_empty()
}

fn slider_cursor_norm() -> Option<[f32; 2]> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{POINT, RECT};
        use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        let mut pid = 0u32;
        let mut point = POINT::default();
        let mut rect = RECT::default();
        // SAFETY: stack-owned output structs querying the foreground window of this process.
        unsafe {
            let hwnd = wm::GetForegroundWindow();
            if hwnd.is_null()
                || wm::GetWindowThreadProcessId(hwnd, &mut pid) == 0
                || pid != std::process::id()
                || wm::GetClientRect(hwnd, &mut rect) == 0
                || rect.right <= 0
                || rect.bottom <= 0
                || wm::GetCursorPos(&mut point) == 0
                || ScreenToClient(hwnd, &mut point) == 0
            {
                return None;
            }
        }
        Some([point.x as f32 / rect.right as f32, point.y as f32 / rect.bottom as f32])
    }
    #[cfg(not(windows))]
    {
        None
    }
}

fn poll_classic_slider_mouse(s: &mut State) -> bool {
    if !classic(s) || !matches!(s.menu.page, TAB_PICTURE | TAB_UNTESTED) || !mouse::live_enabled() {
        s.menu.slider_drag = None;
        return false;
    }
    #[cfg(windows)]
    let down = {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_LBUTTON};
        // SAFETY: read held bit of left mouse button.
        unsafe { GetAsyncKeyState(i32::from(VK_LBUTTON)) < 0 }
    };
    #[cfg(not(windows))]
    let down = false;
    let was_held = std::mem::replace(&mut s.menu.slider_held, down);
    let dragging = s.menu.slider_drag.is_some();
    if !dragging && (!down || was_held) {
        return false;
    }
    let output = {
        let sz = larp_gpu::overlay::perf::output_size();
        if sz.0 > 0 && sz.1 > 0 { sz } else { (1920, 1080) }
    };
    let Some((slider_slot, column)) =
        slider_cursor_norm().and_then(|p| overlay::menu_slider_column(output, p, dragging))
    else {
        if let Some((_, opt_idx)) = s.menu.slider_drag.take() {
            s.menu.edit = None;
            let opt = &s.opts[opt_idx];
            super::ours(opt.def.target, opt.written());
            return true;
        }
        return false;
    };
    apply_slider_mouse(s, slider_slot, column, down)
}

fn apply_slider_mouse(s: &mut State, slider_slot: usize, column: f32, down: bool) -> bool {
    let page = s.menu.page;
    let list = on_page(s, page);
    let top = s.menu.top[page];
    let (row_idx, opt_idx) = match s.menu.slider_drag {
        Some(pair) => pair,
        None => {
            let mut seen = 0usize;
            let mut found = None;
            for slot in 0..VISIBLE {
                if let Some(&o) = list.get(top + slot)
                    && o != STYLE_ROW
                    && is_slider_option(&s.opts[o])
                {
                    if seen == slider_slot {
                        found = Some((top + slot, o));
                        break;
                    }
                    seen += 1;
                }
            }
            let Some(pair) = found else { return false };
            pair
        }
    };
    let (start, end) = (f32::from(SLIDER_START), f32::from(SLIDER_END));
    let on_reset = (f32::from(WHEN_AT)..f32::from(WHEN_AT) + SLIDER_RESET.len() as f32).contains(&column);
    if s.menu.slider_drag.is_none() && !on_reset && !(start..=end).contains(&column) {
        return false;
    }
    s.menu.cursor[page] = row_idx;
    s.menu.note = None;
    if s.menu.slider_drag.is_none() && on_reset {
        s.menu.edit = None;
        change(s, opt_idx, None);
        return true;
    }
    let last = s.opts[opt_idx].def.choices.len();
    let frac = ((column - start) / (end - start)).clamp(0.0, 1.0);
    let idx = (frac * last as f32).round() as usize;
    let changed = s.menu.edit != Some(idx) || s.menu.slider_drag.is_none();
    if down {
        s.menu.slider_drag = Some((row_idx, opt_idx));
        s.menu.edit = Some(idx);
        let def = s.opts[opt_idx].def;
        if !def.target.in_block() {
            super::ours(def.target, pick(idx).map(|i| def.choices[i].value));
        }
    } else {
        s.menu.slider_drag = None;
        s.menu.edit = None;
        change(s, opt_idx, pick(idx));
    }
    changed || !down
}

/// The menu's own file as it stands: read once, then as changed.
fn values(s: &State) -> std::collections::BTreeMap<String, String> {
    s.menu.values.clone().unwrap_or_else(|| super::menu_values(&s.path))
}

/// A value of the menu's own file.
pub(super) fn value(s: &State, key: &str) -> Option<String> {
    match &s.menu.values {
        Some(v) => v.get(key).cloned(),
        None => super::menu_values(&s.path).remove(key),
    }
}

/// A value of the menu's own file set (`None`: taken out) and the file written.
pub(super) fn set_value(s: &mut State, key: &str, to: Option<&str>) {
    let mut v = values(s);
    match to {
        Some(to) => v.insert(key.to_owned(), to.to_owned()),
        None => v.remove(key),
    };
    let text: String = v.iter().map(|(k, x)| format!("{k} = {x}\n")).collect();
    s.menu.values = Some(v);
    if let Err(e) = save(&super::menu_path(&s.path), &text) {
        println!("settings       menu: menu file not written ({e})");
    }
}

/// Whether the classic panel is shown: it is unless the menu file asks for the new look.
pub(super) fn classic(s: &State) -> bool {
    value(s, "style").as_deref() != Some("new")
}

/// The console chosen for the next start (true: Series S).
pub(super) fn series_s(s: &State) -> bool {
    match value(s, "console").as_deref() {
        Some("series-s") => true,
        Some("series-x") => false,
        _ => crate::console::current() == crate::console::Console::SeriesS,
    }
}

/// Whether the command line fixed the console.
pub(super) fn console_fixed() -> bool {
    super::CONSOLE_FROM_COMMAND_LINE.load(std::sync::atomic::Ordering::Relaxed)
}

/// The see-through choices of the new look's background, in percent.
pub(super) const SEES: [u8; 9] = [0, 10, 20, 30, 40, 50, 60, 70, 80];
/// Darner's: a fifth of the game shows through.
pub(super) const SEE_DEFAULT: u8 = 20;

/// How much of the game shows through the new look, in percent.
pub(super) fn see(s: &State) -> u8 {
    value(s, "see").and_then(|v| v.parse().ok()).filter(|v| SEES.contains(v)).unwrap_or(SEE_DEFAULT)
}

/// The see-through set to `to` and kept in the menu's file.
pub(super) fn set_see(s: &mut State, to: u8) {
    set_value(s, "see", Some(&to.to_string()));
}

/// The other console for the next start.
pub(super) fn switch_console(s: &mut State) {
    let to = !series_s(s);
    set_value(s, "console", Some(if to { "series-s" } else { "series-x" }));
    println!("settings       menu: console at the next start -> {}", if to { "Series S" } else { "Series X" });
}

/// The other style, kept in its file.
pub(super) fn switch_style(s: &mut State) {
    let to = !classic(s);
    set_value(s, "style", Some(if to { "classic" } else { "new" }));
}

/// The options of a settings page (`TAB_PICTURE` or `TAB_UNTESTED`), by index.
fn on_page(s: &State, page: usize) -> Vec<usize> {
    let target = match page {
        TAB_PICTURE => Page::Picture,
        TAB_UNTESTED => Page::Untested,
        _ => return Vec::new(),
    };
    let mut list: Vec<usize> = (0..s.opts.len())
        .filter(|&i| s.opts[i].def.page == target)
        .collect();
    // The first page ends with the menu's style: the way to the new look.
    if page == TAB_PICTURE {
        list.push(STYLE_ROW);
    }
    list
}

/// The menu's style as a row of the classic panel (not one of the options).
const STYLE_ROW: usize = usize::MAX;

/// Where `pick` stands in an option's picks: the default first.
pub(super) fn index(pick: Pick) -> usize {
    pick.map_or(0, |i| i + 1)
}

pub(super) fn pick(index: usize) -> Pick {
    index.checked_sub(1)
}

/// Choice indices hidden on the current console (e.g. `native` / DLAA on Series S,
/// which triggers the title's `+0x2219650` assertion).
pub(super) fn hidden(def: &larp_game::settings::Setting, index: usize) -> bool {
    matches!(def.target, Target::UpscalerScale)
        && pick(index).is_some_and(|i| def.choices[i].value >= 0.98)
        && larp_gpu::console::current() == larp_gpu::console::Console::SeriesS
}

pub(super) fn step_choice(def: &larp_game::settings::Setting, cur: usize, back: bool) -> usize {
    let n = def.choices.len() + 1;
    let mut next = cur;
    for _ in 0..n {
        next = if back { (next + n - 1) % n } else { (next + 1) % n };
        if !hidden(def, next) {
            return next;
        }
    }
    cur
}

/// Whether the menu is shown (the map's mouse stays out of the way while it is).
pub fn is_open() -> bool {
    super::menu_open()
}

fn nearest_sens_idx(sens: f32) -> usize {
    SENS_STEPS
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            ((*a - sens).abs())
                .partial_cmp(&((*b - sens).abs()))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map_or(4, |(i, _)| i)
}

/// Legacy signature kept for callers/tests without raw key list.
#[allow(dead_code)]
pub fn input(held: u32, anything: bool) -> bool {
    input_with_keys(held, anything, &[])
}

/// The menu's share of a poll of the input: `held` actions, `anything` pressed,
/// and `raw_vks` (currently held keyboard virtual keys for live key rebinding).
/// Returns true if the title is to get no input from this poll.
pub fn input_with_keys(held: u32, anything: bool, raw_vks: &[u8]) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    // Sync native 1P/3P prompt toggles back into the menu state without rewriting settings.ini.
    if let Some(native_on) = crate::firstperson::take_native_sync()
        && let Some(o) = s.opts.iter().position(|o| o.def.target == Target::FirstPerson)
    {
        let pick = Some(usize::from(native_on));
        s.opts[o].wanted = pick;
        s.opts[o].running = pick;
        if s.menu.open {
            show(s);
        }
    }
    // While listening for a physical controller button press in `F10 -> Pad`.
    if s.menu.open
        && let Some(mut pb) = s.menu.pad_bind
    {
        let raw = padcfg::menu_raw();
        if raw_vks.contains(&0x1B) || pb.since.elapsed() >= Duration::from_secs(10) {
            s.menu.pad_bind = None;
            s.menu.rebind_swallow = true;
            s.menu.held = held;
            s.menu.note = Some(larp_core::i18n::text("menu.pad.bind.cancelled").to_owned());
            show(s);
            return true;
        }
        if pb.wait_release {
            if raw == 0 {
                pb.wait_release = false;
                s.menu.pad_bind = Some(pb);
            }
            s.menu.held = held;
            return true;
        }
        if let Some(source) = padcfg::button_in(raw) {
            padcfg::bind(pb.target, source);
            s.menu.pad_bind = None;
            s.menu.rebind_swallow = true;
            s.menu.held = held;
            let what = padcfg::name(pb.target);
            let on = padcfg::name(source);
            s.menu.note = Some(pad_note(what, on));
            tracing::info!(game = what, pad = on, "F10 > Pad: bound");
            show(s);
        }
        return true;
    }
    // While listening for a keybind press, capture the next keyboard key.
    if s.menu.open
        && let Some(mut rb) = s.menu.rebind
    {
        if rb.wait_release {
            let _ = mouse::take_rebind_mouse_vk();
            if (held & CONFIRM) == 0 && raw_vks.is_empty() {
                rb.wait_release = false;
                s.menu.rebind = Some(rb);
            }
            s.menu.held = held;
            return true;
        }
        // Prefer a side/middle mouse button click or non-modifier keyboard key
        // if multiple keys are held at once, while still allowing standalone
        // Shift / Ctrl / Alt bindings.
        let is_modifier = |vk: u8| matches!(vk, 0x10..=0x12 | 0xA0..=0xA5);
        let key_vk = mouse::take_rebind_mouse_vk()
            .or_else(|| {
                raw_vks
                    .iter()
                    .copied()
                    .find(|&vk| vk != 0x79 && !is_modifier(vk))
            })
            .or_else(|| raw_vks.iter().copied().find(|&vk| vk != 0x79));
        if let Some(vk) = key_vk {
            s.menu.rebind = None;
            mouse::set_capturing_rebind(false);
            s.menu.rebind_swallow = true;
            s.menu.held = held;
            let meta = mouse::CONTROLS[rb.control_idx];
            if vk == 0x1B {
                s.menu.note = Some("Rebind cancelled.".to_owned());
            } else if vk == 0x2E {
                match mouse::clear_control(meta.key) {
                    Ok(path) => {
                        s.menu.note = Some(format!(
                            "Cleared {} (saved to {}).",
                            meta.label,
                            path.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    Err(e) => {
                        s.menu.note = Some(format!("Cleared {} (save failed: {e}).", meta.label));
                    }
                }
            } else {
                match mouse::rebind_control(meta.key, vk) {
                    Ok((name, path)) => {
                        println!(
                            "controls       rebound {} -> {} (written to {})",
                            meta.key,
                            name,
                            path.display()
                        );
                        s.menu.note = Some(format!(
                            "Bound {} -> {name} (saved to {}).",
                            meta.label,
                            path.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    Err(e) => {
                        s.menu.note = Some(format!(
                            "Bound {} live, but could not save controls.ini ({e}).",
                            meta.label
                        ));
                    }
                }
            }
            show(s);
        }
        return true;
    }

    if s.menu.open && s.menu.rebind_swallow {
        if !anything {
            s.menu.rebind_swallow = false;
            s.menu.held = 0;
        } else {
            s.menu.held = held;
        }
        return true;
    }

    let pressed = held & !s.menu.held;
    s.menu.held = held;
    if pressed & FIRST_PERSON != 0
        && let Some(o) = s.opts.iter().position(|o| o.def.target == Target::FirstPerson)
    {
        // Its choices are off, on.
        change(s, o, Some(usize::from(!crate::firstperson::on())));
        if s.menu.open {
            show(s);
        }
    }
    let requested_open = OPEN_REQUESTED.swap(false, std::sync::atomic::Ordering::AcqRel);
    if (pressed & TOGGLE != 0) || (requested_open && !s.menu.open) {
        if s.menu.open {
            close(s);
        } else {
            s.menu.open = true;
            super::set_menu_open(true);
            s.menu.handback.cancel();
            crate::modules::gameinput::on_settings_opened();
            show(s);
        }
        return true;
    }
    if !s.menu.open {
        let _ = anything;
        let menu_action_held = held != 0;
        return match s.menu.handback.poll(menu_action_held, Instant::now()) {
            Ok(still_held) => still_held,
            Err(_) => false,
        };
    }
    let now = Instant::now();
    let mut act = pressed;
    let mut repeat_for = Duration::ZERO;
    match s.menu.repeat {
        _ if pressed & DIRECTIONS != 0 => {
            let d = pressed & DIRECTIONS;
            s.menu.repeat = Some((d & d.wrapping_neg(), now + REPEAT_AFTER, now));
        }
        Some((d, _, _)) if held & d == 0 => s.menu.repeat = None,
        Some((d, at, since)) if now >= at => {
            act |= d;
            repeat_for = now.saturating_duration_since(since);
            s.menu.repeat = Some((d, now + REPEAT_EVERY, since));
        }
        _ => {}
    }
    if act != 0 {
        act_on(s, act, repeat_for);
        if s.menu.open {
            show(s);
        }
    } else if poll_classic_slider_mouse(s) && s.menu.open {
        show(s);
    }
    true
}

/// `LARP_F10_STAGED` (default ON; `0`/`off` applies every F10 edit immediately).
fn staged_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_F10_STAGED").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// Heavy/frame-resetting options are staged while F10 is open and applied in a
/// single batch when F10 closes; instant visual previews still update live.
pub(super) fn defer_until_close(def: &larp_game::settings::Setting) -> bool {
    if !staged_enabled() || matches!(def.when, When::Start(_)) {
        return false;
    }
    match def.target {
        Target::Exposure
        | Target::Sharpening
        | Target::HdrPaperWhite
        | Target::HdrMinNits
        | Target::HdrMaxNits
        | Target::HdrFullFrameNits
        | Target::HdrTonemap { .. }
        | Target::HudPlacement
        | Target::HudScale
        | Target::Language
        | Target::FirstPerson
        | Target::Fov(_)
        | Target::DrawScale
        | Target::CrowdDensity
        | Target::TrafficDensity
        | Target::DsTriggerStrength => false,
        Target::Field { .. } if def.key == "gamma" => false,
        _ => true,
    }
}

/// Number of deferred changes currently staged while the F10 menu is open.
pub(super) fn staged_count(s: &State) -> usize {
    s.opts.iter().filter(|o| o.staged).count()
}

/// Discards all deferred changes staged while F10 was open.
pub(super) fn discard_staged(s: &mut State) -> usize {
    let mut discarded = 0usize;
    for opt in &mut s.opts {
        if !opt.staged {
            continue;
        }
        opt.staged = false;
        opt.wanted = opt.running;
        let text = opt.running.map_or("default", |i| opt.def.choices[i].text);
        s.file.set(opt.def.key, text, opt.def.page);
        discarded += 1;
    }
    if discarded > 0 {
        println!("settings       menu: discarded {discarded} staged change(s)");
    }
    discarded
}

/// Flushes every deferred staged F10 change in a single `settings.ini` write and
/// at most one title settings batch / frame reset, recording each change to `f10-sync.json`.
pub(super) fn apply_staged(s: &mut State) -> usize {
    let staged_indices: Vec<usize> = s
        .opts
        .iter()
        .enumerate()
        .filter_map(|(i, o)| o.staged.then_some(i))
        .collect();
    if staged_indices.is_empty() {
        return 0;
    }
    let saved = if !s.writable {
        format!("not written to {}: it did not read at the start", s.path.display())
    } else {
        match save(&s.path, &s.file.text()) {
            Ok(()) => format!("written to {}", s.path.display()),
            Err(e) => format!("not written to {} ({e})", s.path.display()),
        }
    };
    let mut any_queued = false;
    let mut upscaler_changed = false;
    let mut applied = 0usize;
    for i in staged_indices {
        let (def, to, was, when) = {
            let opt = &mut s.opts[i];
            opt.staged = false;
            if opt.wanted == opt.running {
                continue;
            }
            (opt.def, opt.wanted, opt.text(opt.running), opt.when(s.live))
        };
        applied += 1;
        let text = to.map_or("default", |idx| def.choices[idx].text);
        s.sync.record(def.key, text);
        match when {
            When::Now | When::Reset if !def.target.in_block() && def.target != Target::DrawScale => {
                s.opts[i].running = to;
                super::ours(def.target, to.map(|idx| def.choices[idx].value));
                if def.target == Target::Upscaler {
                    upscaler_changed = true;
                }
            }
            When::Now | When::Reset => {
                s.opts[i].queued = Some(to);
                any_queued = true;
            }
            When::Start(_) => {}
        }
        println!(
            "settings       menu: {} {} -> {}, applied on close; {saved}",
            def.key,
            was,
            s.opts[i].text(to)
        );
    }
    if upscaler_changed
        && s.live
        && let Some(taa) = s.opts.iter_mut().find(|opt| opt.def.key == "taa")
        && taa.wanted.is_none()
        && taa.running.is_none()
        && taa.env.is_none()
    {
        taa.queued = Some(None);
        any_queued = true;
    }
    if any_queued {
        QUEUED.store(true, std::sync::atomic::Ordering::Release);
    }
    applied
}

fn finish_close(s: &mut State) {
    s.menu.open = false;
    s.menu.look.choosing = None;
    s.menu.look.ask_close = false;
    super::set_menu_open(false);
    s.menu.edit = None;
    s.menu.slider_drag = None;
    s.menu.slider_held = false;
    s.menu.rebind = None;
    s.menu.pad_bind = None;
    s.menu.rebind_swallow = false;
    mouse::set_capturing_rebind(false);
    s.menu.repeat = None;
    s.menu.note = None;
    s.menu.handback.start(Instant::now());
    overlay::hide();
}

/// Closes F10 and flushes any staged changes in one batch.
pub(super) fn close(s: &mut State) {
    apply_staged(s);
    finish_close(s);
}

/// Closes F10 and discards all staged changes without touching the running game.
pub(super) fn close_discard(s: &mut State) {
    discard_staged(s);
    finish_close(s);
}

fn keep_cursor_in_view(s: &mut State) {
    let page = s.menu.page;
    let at = s.menu.cursor[page];
    let top = &mut s.menu.top[page];
    if at < *top {
        *top = at;
    } else if at >= *top + VISIBLE {
        *top = at + 1 - VISIBLE;
    }
}

/// Accelerated step multiplier for held slider/calibration scrubbing (`03-gimzzy` `2973dff`).
pub(super) fn repeat_steps(def: &larp_game::settings::Setting, repeat_for: Duration) -> usize {
    if def.choices.len() < 8 {
        return 1;
    }
    match repeat_for.as_millis() {
        0..750 => 1,
        750..1500 => 2,
        1500..2500 => 4,
        _ => 6,
    }
}

pub(super) fn step_choice_by(
    def: &larp_game::settings::Setting,
    cur: usize,
    back: bool,
    steps: usize,
) -> usize {
    let mut at = cur;
    for _ in 0..steps.max(1) {
        let next = step_choice(def, at, back);
        // On multi-step hold-scrubbing, stop cleanly at the ends instead of wrapping.
        if steps > 1 && ((back && next > at) || (!back && next < at)) {
            break;
        }
        at = next;
    }
    at
}

fn act_on(s: &mut State, act: u32, repeat_for: Duration) {
    if !classic(s) {
        super::look::act_on(s, act, repeat_for);
        return;
    }
    let page = s.menu.page;
    if page == TAB_CONTROLS {
        act_on_controls(s, act);
        return;
    }
    if page == TAB_PAD {
        act_on_pad(s, act);
        return;
    }
    let list = on_page(s, page);
    let at = s.menu.cursor[page].min(list.len().saturating_sub(1));
    let Some(&o) = list.get(at) else { return };
    s.menu.note = None;
    if o == STYLE_ROW && act & CONFIRM != 0 {
        switch_style(s);
        return;
    }
    if let Some(e) = s.menu.edit.filter(|_| o != STYLE_ROW) {
        let def = s.opts[o].def;
        let steps = repeat_steps(def, repeat_for);
        if act & (UP | LEFT) != 0 {
            s.menu.edit = Some(step_choice_by(def, e, true, steps));
        } else if act & (DOWN | RIGHT) != 0 {
            s.menu.edit = Some(step_choice_by(def, e, false, steps));
        } else if act & CONFIRM != 0 {
            s.menu.edit = None;
            change(s, o, pick(e));
        } else if act & BACK != 0 {
            s.menu.edit = None;
        }
        return;
    }
    if act & UP != 0 {
        s.menu.cursor[page] = (at + list.len() - 1) % list.len();
    } else if act & DOWN != 0 {
        s.menu.cursor[page] = (at + 1) % list.len();
    } else if act & (LEFT | PREV_PAGE) != 0 {
        s.menu.page = (page + PAGE_COUNT - 1) % PAGE_COUNT;
    } else if act & (RIGHT | NEXT_PAGE) != 0 {
        s.menu.page = (page + 1) % PAGE_COUNT;
    } else if act & CONFIRM != 0 && o != STYLE_ROW {
        match s.opts[o].def.env.filter(|_| s.opts[o].env.is_some()) {
            Some(var) => {
                s.menu.note = Some(larp_core::i18n::format("menu.note.fixed_by_env", &[&var]));
            }
            None => s.menu.edit = Some(index(s.opts[o].wanted)),
        }
    } else if act & BACK != 0 {
        close(s);
        return;
    }
    keep_cursor_in_view(s);
}

fn control_choice_count(row: ControlRow) -> usize {
    match row {
        ControlRow::Enabled
        | ControlRow::InvertY
        | ControlRow::WheelInvert
        | ControlRow::ScopeZoom => 2,
        ControlRow::VehicleAutoCenter | ControlRow::ResetDefaults => 3,
        ControlRow::KeyboardLayout => 4,
        ControlRow::SmoothSteering => SMOOTH_STEER_STEPS.len(),
        ControlRow::SoftTriggerScale => SOFT_TRIGGER_STEPS.len(),
        ControlRow::Sensitivity => SENS_STEPS.len(),
        ControlRow::Bind(_) => 0,
    }
}

fn control_current_edit_idx(row: ControlRow) -> usize {
    match row {
        ControlRow::Enabled => usize::from(mouse::live_enabled()),
        ControlRow::Sensitivity => nearest_sens_idx(mouse::look_sensitivity()),
        ControlRow::InvertY => usize::from(mouse::look_invert_y()),
        ControlRow::WheelInvert => usize::from(mouse::wheel_invert()),
        ControlRow::ScopeZoom => usize::from(mouse::scope_zoom()),
        ControlRow::KeyboardLayout => mouse::keyboard_layout() as usize,
        ControlRow::SmoothSteering => match mouse::smooth_steering_display() {
            None => 0,
            Some(ms) => SMOOTH_STEER_STEPS
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.map(|v| (i, (v - ms).abs())))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map_or(2, |(i, _)| i),
        },
        ControlRow::SoftTriggerScale => {
            let cur = mouse::soft_trigger_scale();
            SOFT_TRIGGER_STEPS
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    ((*a - cur).abs())
                        .partial_cmp(&((*b - cur).abs()))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map_or(2, |(i, _)| i)
        }
        ControlRow::VehicleAutoCenter => match mouse::vehicle_auto_center_mode() {
            mouse::AutoCenterMode::Off => 0,
            mouse::AutoCenterMode::Auto => 1,
            mouse::AutoCenterMode::On => 2,
        },
        ControlRow::ResetDefaults => 0, // 0 = cancel, 1 = Standard, 2 = Standard FPS
        ControlRow::Bind(_) => 0,
    }
}

fn control_edit_choice_text(row: ControlRow, idx: usize) -> String {
    match row {
        ControlRow::Enabled
        | ControlRow::InvertY
        | ControlRow::WheelInvert
        | ControlRow::ScopeZoom => {
            if idx == 0 {
                "off".to_owned()
            } else {
                "on".to_owned()
            }
        }
        ControlRow::KeyboardLayout => mouse::KeyboardLayout::from_u8(idx as u8).as_str().to_owned(),
        ControlRow::SmoothSteering => match SMOOTH_STEER_STEPS[idx.min(SMOOTH_STEER_STEPS.len() - 1)] {
            None => "off".to_owned(),
            Some(ms) => format!("{}ms", ms.round() as u32),
        },
        ControlRow::SoftTriggerScale => {
            let s = SOFT_TRIGGER_STEPS[idx.min(SOFT_TRIGGER_STEPS.len() - 1)];
            format!("{}%", (s * 100.0).round() as u32)
        }
        ControlRow::VehicleAutoCenter => match idx {
            0 => "off".to_owned(),
            1 => "auto (1.5s)".to_owned(),
            _ => "on".to_owned(),
        },
        ControlRow::Sensitivity => format!("{:.2}", SENS_STEPS[idx.min(SENS_STEPS.len() - 1)]),
        ControlRow::ResetDefaults => match idx {
            1 => "Standard (the game)".to_owned(),
            2 => "Standard FPS".to_owned(),
            _ => "cancel".to_owned(),
        },
        ControlRow::Bind(_) => String::new(),
    }
}

fn apply_control_edit(s: &mut State, row: ControlRow, idx: usize) {
    let res = match row {
        ControlRow::Enabled => {
            let on = idx != 0;
            mouse::set_live_enabled(on).map(|p| {
                format!(
                    "Mouse & keyboard -> {} ({})",
                    if on { "on" } else { "off" },
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
        }
        ControlRow::Sensitivity => {
            let sens = SENS_STEPS[idx.min(SENS_STEPS.len() - 1)];
            mouse::set_sensitivity(sens).map(|p| {
                format!(
                    "Mouse sensitivity -> {sens:.2} ({})",
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
        }
        ControlRow::InvertY => {
            let on = idx != 0;
            mouse::set_invert_y(on).map(|p| {
                format!(
                    "Invert mouse Y -> {} ({})",
                    if on { "on" } else { "off" },
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
        }
        ControlRow::WheelInvert => {
            let on = idx != 0;
            mouse::set_wheel_invert(on).map(|p| {
                format!(
                    "Invert wheel scroll -> {} ({})",
                    if on { "on" } else { "off" },
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
        }
        ControlRow::ScopeZoom => {
            let on = idx != 0;
            mouse::set_scope_zoom(on).map(|p| {
                format!(
                    "Sniper scope scroll zoom -> {} ({})",
                    if on { "on" } else { "off" },
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
        }
        ControlRow::KeyboardLayout => {
            let layout = mouse::KeyboardLayout::from_u8(idx as u8);
            mouse::set_keyboard_layout(layout).map(|p| {
                format!(
                    "Keyboard layout -> {} ({})",
                    layout.as_str(),
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
        }
        ControlRow::SmoothSteering => {
            let ms = SMOOTH_STEER_STEPS[idx.min(SMOOTH_STEER_STEPS.len() - 1)];
            let label = ms.map_or_else(|| "off".to_owned(), |v| format!("{}ms", v.round() as u32));
            mouse::set_smooth_steering_setting(ms).map(|p| {
                format!(
                    "Smooth keyboard steering -> {label} ({})",
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
        }
        ControlRow::SoftTriggerScale => {
            let scale = SOFT_TRIGGER_STEPS[idx.min(SOFT_TRIGGER_STEPS.len() - 1)];
            mouse::set_soft_trigger_scale(scale).map(|p| {
                format!(
                    "Soft trigger scale -> {}% ({})",
                    (scale * 100.0).round() as u32,
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
        }
        ControlRow::VehicleAutoCenter => {
            let mode = match idx {
                0 => mouse::AutoCenterMode::Off,
                1 => mouse::AutoCenterMode::Auto,
                _ => mouse::AutoCenterMode::On,
            };
            mouse::set_vehicle_auto_center_mode(mode).map(|p| {
                format!(
                    "Vehicle auto-center -> {} ({})",
                    mode.as_str(),
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
        }
        ControlRow::ResetDefaults => match idx {
            1 => mouse::reset_defaults().map(|p| {
                format!(
                    "Reset all controls to the game Standard PC defaults ({}).",
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            }),
            2 => mouse::reset_standard_fps().map(|p| {
                format!(
                    "Applied Standard FPS preset (crouch=Shift, sprint=Ctrl; {}).",
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            }),
            _ => return,
        },
        ControlRow::Bind(_) => return,
    };
    match res {
        Ok(msg) => {
            println!("controls       menu: {msg}");
            s.menu.note = Some(msg);
        }
        Err(e) => {
            s.menu.note = Some(format!(
                "Applied live, but failed to save controls.ini ({e})."
            ));
        }
    }
}

fn act_on_controls(s: &mut State, act: u32) {
    let rows = control_rows();
    let at = s.menu.cursor[TAB_CONTROLS].min(rows.len().saturating_sub(1));
    let Some(&cur) = rows.get(at) else { return };
    s.menu.note = None;

    if let Some(e) = s.menu.edit {
        let n = control_choice_count(cur);
        if act & (UP | LEFT) != 0 {
            s.menu.edit = Some((e + n - 1) % n);
        } else if act & (DOWN | RIGHT) != 0 {
            s.menu.edit = Some((e + 1) % n);
        } else if act & CONFIRM != 0 {
            s.menu.edit = None;
            apply_control_edit(s, cur, e);
        } else if act & BACK != 0 {
            s.menu.edit = None;
        }
        return;
    }

    if act & UP != 0 {
        s.menu.cursor[TAB_CONTROLS] = (at + rows.len() - 1) % rows.len();
    } else if act & DOWN != 0 {
        s.menu.cursor[TAB_CONTROLS] = (at + 1) % rows.len();
    } else if act & (LEFT | PREV_PAGE) != 0 {
        s.menu.page = (TAB_CONTROLS + PAGE_COUNT - 1) % PAGE_COUNT;
    } else if act & (RIGHT | NEXT_PAGE) != 0 {
        s.menu.page = (TAB_CONTROLS + 1) % PAGE_COUNT;
    } else if act & CONFIRM != 0 {
        match cur {
            ControlRow::Enabled if mouse::controls_mode() == mouse::ControlsMode::Pad => {
                s.menu.note = Some(
                    "Fixed by LARP_CONTROLS=pad in the environment: not changed here.".to_owned(),
                );
            }
            ControlRow::Bind(control_idx) => {
                mouse::set_capturing_rebind(true);
                s.menu.rebind = Some(Rebind {
                    control_idx,
                    wait_release: true,
                });
                s.menu.note = Some(
                    "Press any keyboard key or Mouse3/4/5 (Esc cancels, Del clears).".to_owned(),
                );
            }
            _ => {
                s.menu.edit = Some(control_current_edit_idx(cur));
            }
        }
    } else if act & BACK != 0 {
        close(s);
        return;
    }
    keep_cursor_in_view(s);
}

/// The file's value of option `o` becomes `to`: written to the file at
/// once, and given to the title at once or at the next start.
pub(super) fn change(s: &mut State, o: usize, to: Pick) {
    let opt = &mut s.opts[o];
    if hidden(opt.def, index(to)) {
        return;
    }
    if opt.wanted == to {
        return;
    }
    let (was, def) = (opt.text(opt.wanted), opt.def);
    let when_now = opt.when(s.live);
    opt.wanted = to;
    let text = to.map_or("default", |i| def.choices[i].text);
    s.file.set(def.key, text, def.page);
    if s.menu.open && defer_until_close(def) && matches!(when_now, When::Now | When::Reset) {
        let opt = &mut s.opts[o];
        opt.staged = opt.wanted != opt.running;
        return;
    }
    s.opts[o].staged = false;
    s.sync.record(def.key, text);
    let saved = if !s.writable {
        // What was read is empty: written, it would replace every other value in the file.
        format!("not written to {}: it did not read at the start", s.path.display())
    } else {
        match save(&s.path, &s.file.text()) {
            Ok(()) => format!("written to {}", s.path.display()),
            Err(e) => format!("not written to {} ({e})", s.path.display()),
        }
    };
    let opt = &mut s.opts[o];
    let when = match when_now {
        w @ (When::Now | When::Reset) if !def.target.in_block() && def.target != Target::DrawScale => {
            opt.running = to;
            super::ours(def.target, to.map(|i| def.choices[i].value));
            if w == When::Now {
                "at once, by the layer"
            } else {
                "at the title's frame reset, which the layer asks for"
            }
            .to_owned()
        }
        w @ (When::Now | When::Reset) => {
            opt.queued = Some(to);
            QUEUED.store(true, std::sync::atomic::Ordering::Release);
            if w == When::Now {
                "at once"
            } else {
                "at once, by the title's frame reset"
            }
            .to_owned()
        }
        When::Start(why) => format!("at the next start ({why})"),
    };
    println!(
        "settings       menu: {} {} -> {}, {when}; {saved}",
        def.key,
        was,
        opt.text(to)
    );
    if def.target == Target::Upscaler
        && s.live
        && let Some(taa) = s.opts.iter_mut().find(|opt| opt.def.key == "taa")
        && taa.wanted.is_none()
        && taa.running.is_none()
        && taa.env.is_none()
    {
        taa.queued = Some(None);
        QUEUED.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Words / characters of `text` in lines of at most `width` display columns.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    let mut col = 0usize;
    let mut is_first_word = true;
    for word in text.split_whitespace() {
        let word_w = larp_core::i18n::display_width(word);
        let need_space = usize::from(!is_first_word && col > 0);
        if col > 0 && col + need_space + word_w <= width {
            let line = lines.last_mut().expect("one line at least");
            if need_space > 0 {
                line.push(' ');
                col += 1;
            }
            line.push_str(word);
            col += word_w;
        } else if word_w <= width {
            if col > 0 {
                lines.push(String::new());
            }
            let line = lines.last_mut().expect("one line at least");
            line.push_str(word);
            col = word_w;
        } else {
            // Long CJK run or unspaced token: break on char boundaries by display width.
            if col > 0 && need_space > 0 {
                let first_cw = word.chars().next().map_or(1, larp_core::i18n::char_width);
                if col + 1 + first_cw <= width {
                    lines.last_mut().expect("one line at least").push(' ');
                    col += 1;
                } else {
                    lines.push(String::new());
                    col = 0;
                }
            }
            for ch in word.chars() {
                let cw = larp_core::i18n::char_width(ch);
                if col > 0 && col + cw > width {
                    lines.push(String::new());
                    col = 0;
                }
                lines.last_mut().expect("one line at least").push(ch);
                col += cw;
            }
        }
        is_first_word = false;
    }
    lines
}

fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
    Span {
        column,
        text: text.into(),
        tone,
    }
}

fn row(band: Band, spans: Vec<Span>) -> Row {
    Row { band, spans }
}

fn rule() -> Row {
    row(Band::Rule, Vec::new())
}

fn when_text(when: When) -> (&'static str, Tone) {
    match when {
        When::Now => (larp_core::i18n::text("menu.when.now"), Tone::Now),
        When::Reset => (larp_core::i18n::text("menu.when.reset"), Tone::Now),
        When::Start(_) => (larp_core::i18n::text("menu.when.start"), Tone::Later),
    }
}

pub(super) fn setting_label(def: &larp_game::settings::Setting) -> &str {
    let key = format!("setting.{}.label", def.key);
    larp_core::i18n::lookup(&key).unwrap_or(def.label)
}

pub(super) fn setting_about(def: &larp_game::settings::Setting) -> &str {
    let key = format!("setting.{}.about", def.key);
    larp_core::i18n::lookup(&key).unwrap_or(def.about)
}

fn title_row(page: usize) -> Row {
    let mut title = vec![span(1, larp_core::i18n::text("menu.title"), Tone::Heading)];
    let page_names = [
        larp_core::i18n::text("menu.page.picture"),
        larp_core::i18n::lookup("menu.page.controls").unwrap_or("Controls"),
        larp_core::i18n::lookup("menu.page.pad").unwrap_or("Pad"),
        larp_core::i18n::text("menu.page.untested"),
    ];
    let tabs_width: u16 = page_names
        .iter()
        .map(|name| larp_core::i18n::display_width(name) as u16 + 4)
        .sum();
    let mut column = (COLUMNS - 2).saturating_sub(tabs_width);
    for (i, name) in page_names.iter().enumerate() {
        let tone = if i == page { Tone::Value } else { Tone::Dim };
        let text = if i == page {
            format!("[{name}]")
        } else {
            format!(" {name} ")
        };
        let width = larp_core::i18n::display_width(&text) as u16 + 2;
        title.push(span(column, text, tone));
        column += width;
    }
    row(Band::Title, title)
}

fn control_row_info(item: ControlRow) -> (&'static str, String, &'static str, &'static str) {
    let on_off = |v: bool| if v { "on".to_owned() } else { "off".to_owned() };
    match item {
        ControlRow::Enabled => (
            "Mouse & keyboard",
            on_off(mouse::live_enabled()),
            if mouse::controls_mode() == mouse::ControlsMode::Pad {
                "env"
            } else {
                "now"
            },
            "Enable PC mouse & keyboard input (controllers still work; LARP_CONTROLS=pad locks off).",
        ),
        ControlRow::Sensitivity => (
            "Mouse sensitivity",
            format!("{:.2}", mouse::look_sensitivity()),
            "now",
            "Mouse look speed multiplier (works for both stick and direct camera; [ and ] adjust live).",
        ),
        ControlRow::InvertY => (
            "Invert mouse Y",
            on_off(mouse::look_invert_y()),
            "now",
            "Invert vertical mouse camera look.",
        ),
        ControlRow::WheelInvert => (
            "Invert wheel scroll",
            on_off(mouse::wheel_invert()),
            "now",
            "Reverse scroll wheel direction for weapon/radio cycling.",
        ),
        ControlRow::ScopeZoom => (
            "Scope wheel zoom",
            on_off(mouse::scope_zoom()),
            "now",
            "Scroll wheel zooms sniper rifle scopes in/out while aiming (#3931).",
        ),
        ControlRow::KeyboardLayout => (
            "Keyboard layout",
            mouse::keyboard_layout().as_str().to_owned(),
            "now",
            "Physical scancode layout: auto (WASD across QWERTY/AZERTY/QWERTZ), qwerty, azerty, or qwertz.",
        ),
        ControlRow::SmoothSteering => (
            "Smooth steering",
            mouse::smooth_steering_display()
                .map_or_else(|| "off".to_owned(), |v| format!("{}ms", v.round() as u32)),
            "now",
            "Exponential steering ramp time for keyboard driving (A/D) to avoid twitchy lane changes (#4329).",
        ),
        ControlRow::SoftTriggerScale => (
            "Soft trigger scale",
            format!("{}%", (mouse::soft_trigger_scale() * 100.0).round() as u32),
            "now",
            "Partial trigger multiplier while holding the soft_trigger key (vault cracking & precision triggers, #5553).",
        ),
        ControlRow::VehicleAutoCenter => (
            "Vehicle auto-center",
            match mouse::vehicle_auto_center_mode() {
                mouse::AutoCenterMode::Off => "off".to_owned(),
                mouse::AutoCenterMode::Auto => "auto (1.5s)".to_owned(),
                mouse::AutoCenterMode::On => "on".to_owned(),
            },
            if crate::vehicle::auto_center_hook_active() {
                "now"
            } else {
                "restart"
            },
            "Vehicle camera auto-center: on (stock), auto (1.5s mouse hold), or off (F8 cycles live when hooked).",
        ),
        ControlRow::Bind(i) => {
            let m = mouse::CONTROLS[i];
            (m.label, mouse::format_binding(m.key), "rebind", m.about)
        }
        ControlRow::ResetDefaults => (
            "Reset / Preset",
            "choose...".to_owned(),
            "action",
            "Reset to the game Standard PC defaults or apply Standard FPS preset (crouch=Shift, sprint=Ctrl).",
        ),
    }
}

fn show_controls(s: &State) {
    let list = control_rows();
    let at = s.menu.cursor[TAB_CONTROLS].min(list.len().saturating_sub(1));
    let top = s.menu.top[TAB_CONTROLS];
    let mut rows = Vec::new();
    rows.push(title_row(TAB_CONTROLS));
    rows.push(row(
        Band::Plain,
        vec![
            span(
                1,
                "Live Mouse & Keyboard settings (saved to controls.ini).",
                Tone::Dim,
            ),
            span(WHEN_AT + 6, format!("{}/{}", at + 1, list.len()), Tone::Dim),
        ],
    ));
    rows.push(rule());

    for slot in 0..VISIBLE {
        let Some(&item) = list.get(top + slot) else {
            rows.push(row(Band::Plain, Vec::new()));
            continue;
        };
        let selected = top + slot == at;
        let (label, value, tag, _) = control_row_info(item);
        let label_tone = if selected { Tone::Heading } else { Tone::Text };
        let mut spans = vec![span(LABEL_AT, label, label_tone)];
        let tag_tone = match tag {
            "env" => Tone::Fixed,
            _ => Tone::Now,
        };
        if selected && s.menu.rebind.is_some() {
            spans.push(span(VALUE_AT, "[ Press key... ]", Tone::Later));
            spans.push(span(WHEN_AT, "listening", Tone::Later));
        } else if selected && let Some(e) = s.menu.edit {
            spans.push(span(
                VALUE_AT,
                format!("< {} >", control_edit_choice_text(item, e)),
                Tone::Value,
            ));
            spans.push(span(WHEN_AT, tag, tag_tone));
        } else {
            spans.push(span(VALUE_AT, value, Tone::Value));
            spans.push(span(WHEN_AT, tag, tag_tone));
        }
        let band = if selected && (s.menu.rebind.is_some() || s.menu.edit.is_some()) {
            Band::Editing
        } else if selected {
            Band::Selected
        } else {
            Band::Plain
        };
        rows.push(row(band, spans));
    }

    rows.push(rule());
    let selected_about = list
        .get(at)
        .map(|&item| control_row_info(item).3)
        .unwrap_or("");
    let mut about = wrap(selected_about, (COLUMNS - 2) as usize);
    about.resize(ABOUT_ROWS, String::new());
    for line in about.into_iter().take(ABOUT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, Tone::Text)]));
    }

    let effect_text = if s.menu.rebind.is_some() {
        "Press any keyboard key or Mouse3/4/5 to bind. Esc cancels; Delete clears the binding.".to_owned()
    } else if let Some(ControlRow::Bind(i)) = list.get(at).copied() {
        format!(
            "Default: {}. Applies immediately and updates controls.ini (keycap prompts update on restart).",
            mouse::CONTROLS[i].default_text
        )
    } else {
        "Applies immediately and updates controls.ini. Hotkeys while captured: [ / ] adjust sensitivity."
            .to_owned()
    };
    let mut effect = wrap(&effect_text, (COLUMNS - 2) as usize);
    effect.resize(EFFECT_ROWS, String::new());
    for line in effect.into_iter().take(EFFECT_ROWS) {
        rows.push(row(
            Band::Plain,
            vec![span(
                1,
                line,
                if s.menu.rebind.is_some() {
                    Tone::Later
                } else {
                    Tone::Now
                },
            )],
        ));
    }

    let max_status = (COLUMNS - 2) as usize;
    let mut status = s
        .menu
        .note
        .clone()
        .unwrap_or_else(|| format!("File: {}", mouse::controls_path().display()));
    if status.len() > max_status {
        let keep = max_status.saturating_sub(3);
        let tail: String = status
            .chars()
            .rev()
            .take(keep)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        status = format!("...{tail}");
    }
    rows.push(row(Band::Plain, vec![span(1, status, Tone::Later)]));
    rows.push(rule());
    let hints = if s.menu.rebind.is_some() {
        "Press new key/Mouse3-5   Esc cancel   Delete clear"
    } else if s.menu.edit.is_some() {
        "Left/Right choose   A/Enter set   B/Esc cancel"
    } else {
        "Up/Down move  Left/Right tab  Enter edit/rebind  Esc close  F10 hide"
    };
    rows.push(row(Band::Plain, vec![span(1, hints, Tone::Dim)]));
    overlay::show(Panel {
        columns: COLUMNS,
        rows,
    });
}

fn pad_rows() -> Vec<PadRow> {
    let mut rows = vec![
        PadRow::Info,
        PadRow::Layout,
        PadRow::Vibration,
        PadRow::TestVibration,
        PadRow::DeadZone,
    ];
    rows.extend((0..padcfg::BUTTONS.len()).map(PadRow::Bind));
    rows.push(PadRow::Reset);
    rows
}

const PAD_LAYOUT_KEYS: [&str; 3] = [
    "menu.pad.layout.auto",
    "menu.pad.layout.xbox",
    "menu.pad.layout.playstation",
];

fn pad_choices(row: PadRow) -> usize {
    match row {
        PadRow::Layout => padcfg::LAYOUTS.len(),
        PadRow::Vibration => padcfg::VIBRATIONS.len(),
        PadRow::DeadZone => padcfg::DEAD_ZONES.len(),
        _ => 0,
    }
}

fn pad_choice_text(row: PadRow, i: usize) -> String {
    match row {
        PadRow::Layout => larp_core::i18n::text(PAD_LAYOUT_KEYS[i % PAD_LAYOUT_KEYS.len()]).to_owned(),
        PadRow::Vibration => format!("{}%", padcfg::VIBRATIONS[i % padcfg::VIBRATIONS.len()]),
        PadRow::DeadZone => match padcfg::DEAD_ZONES[i % padcfg::DEAD_ZONES.len()] {
            0 => larp_core::i18n::text("menu.choice.off").to_owned(),
            v => format!("{v}%"),
        },
        _ => String::new(),
    }
}

fn pad_choice_now(row: PadRow) -> usize {
    match row {
        PadRow::Layout => padcfg::layout(),
        PadRow::Vibration => padcfg::VIBRATIONS.iter().position(|&v| v == padcfg::vibration()).unwrap_or(4),
        PadRow::DeadZone => padcfg::DEAD_ZONES.iter().position(|&v| v == padcfg::dead_zone()).unwrap_or(0),
        _ => 0,
    }
}

fn pad_note(name: &str, value: &str) -> String {
    match padcfg::save() {
        Ok(file) => larp_core::i18n::format("menu.hud.note.saved", &[&name, &value, &file]),
        Err(why) => larp_core::i18n::format("menu.hud.note.not_saved", &[&name, &value, &why]),
    }
}

fn pad_label(row: PadRow) -> String {
    let t = |k: &str| larp_core::i18n::text(k).to_owned();
    match row {
        PadRow::Info => t("menu.pad.info.label"),
        PadRow::Layout => t("menu.pad.layout.label"),
        PadRow::Vibration => t("menu.pad.vibration.label"),
        PadRow::TestVibration => t("menu.pad.test.label"),
        PadRow::DeadZone => t("menu.pad.dead_zone.label"),
        PadRow::Bind(i) => larp_core::i18n::format("menu.pad.bind.label", &[&padcfg::name(i)]),
        PadRow::Reset => t("menu.pad.reset.label"),
    }
}

fn act_on_pad(s: &mut State, act: u32) {
    let rows = pad_rows();
    let at = s.menu.cursor[TAB_PAD].min(rows.len() - 1);
    let cur = rows[at];
    s.menu.note = None;
    if let Some(e) = s.menu.edit {
        let n = pad_choices(cur).max(1);
        if act & (UP | LEFT) != 0 {
            s.menu.edit = Some((e + n - 1) % n);
        } else if act & (DOWN | RIGHT) != 0 {
            s.menu.edit = Some((e + 1) % n);
        } else if act & CONFIRM != 0 {
            s.menu.edit = None;
            let i = e % n;
            match cur {
                PadRow::Layout => padcfg::set_layout(i),
                PadRow::Vibration => padcfg::set_vibration(padcfg::VIBRATIONS[i]),
                PadRow::DeadZone => padcfg::set_dead_zone(padcfg::DEAD_ZONES[i]),
                _ => {}
            }
            s.menu.note = Some(pad_note(&pad_label(cur), &pad_choice_text(cur, i)));
            println!("settings       menu: pad {cur:?} -> {}", pad_choice_text(cur, i));
        } else if act & BACK != 0 {
            s.menu.edit = None;
        }
        return;
    }
    if act & UP != 0 {
        s.menu.cursor[TAB_PAD] = (at + rows.len() - 1) % rows.len();
    } else if act & DOWN != 0 {
        s.menu.cursor[TAB_PAD] = (at + 1) % rows.len();
    } else if act & (LEFT | PREV_PAGE) != 0 {
        s.menu.page = (TAB_PAD + PAGE_COUNT - 1) % PAGE_COUNT;
    } else if act & (RIGHT | NEXT_PAGE) != 0 {
        s.menu.page = (TAB_PAD + 1) % PAGE_COUNT;
    } else if act & CONFIRM != 0 {
        match cur {
            PadRow::Info => {}
            PadRow::Layout | PadRow::Vibration | PadRow::DeadZone => s.menu.edit = Some(pad_choice_now(cur)),
            PadRow::TestVibration => {
                crate::modules::gameinput::test_rumble();
                s.menu.note = Some(larp_core::i18n::format("menu.pad.test.note", &[&padcfg::vibration()]));
            }
            PadRow::Bind(i) => {
                s.menu.pad_bind = Some(PadBind {
                    target: i,
                    wait_release: true,
                    since: Instant::now(),
                });
            }
            PadRow::Reset => {
                padcfg::reset();
                s.menu.note = Some(pad_note(&pad_label(cur), larp_core::i18n::text("menu.pad.reset.done")));
                println!("settings       menu: pad back to its defaults");
            }
        }
    } else if act & BACK != 0 {
        close(s);
        return;
    }
    keep_cursor_in_view(s);
}

fn show_pad(s: &State) {
    let list = pad_rows();
    let at = s.menu.cursor[TAB_PAD].min(list.len() - 1);
    let top = s.menu.top[TAB_PAD];
    let mut rows = vec![title_row(TAB_PAD)];
    rows.push(row(
        Band::Plain,
        vec![
            span(1, larp_core::i18n::text("menu.pad.about_page"), Tone::Dim),
            span(WHEN_AT + 6, format!("{}/{}", at + 1, list.len()), Tone::Dim),
        ],
    ));
    rows.push(rule());
    let info = padcfg::info();
    for slot in 0..VISIBLE {
        let Some(&item) = list.get(top + slot) else {
            rows.push(row(Band::Plain, Vec::new()));
            continue;
        };
        let selected = top + slot == at;
        let label_tone = if selected { Tone::Heading } else { Tone::Text };
        let mut spans = vec![span(LABEL_AT, pad_label(item), label_tone)];
        match item {
            PadRow::Info => {
                let low = info.percent.is_some_and(|p| p <= 20) && info.power == padcfg::Power::Battery;
                spans.push(span(
                    VALUE_AT,
                    padcfg::describe(&info),
                    if low { Tone::Later } else { Tone::Value },
                ));
            }
            PadRow::Layout | PadRow::Vibration | PadRow::DeadZone => {
                let value = match s.menu.edit.filter(|_| selected) {
                    Some(e) => format!("< {} >", pad_choice_text(item, e)),
                    None => pad_choice_text(item, pad_choice_now(item)),
                };
                spans.push(span(VALUE_AT, value, Tone::Value));
                spans.push(span(WHEN_AT, larp_core::i18n::text("menu.when.now"), Tone::Now));
            }
            PadRow::TestVibration | PadRow::Reset => {
                spans.push(span(VALUE_AT, larp_core::i18n::text("menu.hud.show_all.value"), Tone::Value));
            }
            PadRow::Bind(i) => {
                let (value, tone) = match s.menu.pad_bind {
                    Some(pb) if pb.target == i => {
                        (larp_core::i18n::text("menu.pad.bind.waiting").to_owned(), Tone::Later)
                    }
                    _ => {
                        let source = padcfg::bound(i);
                        (
                            padcfg::name(source).to_owned(),
                            if source == i { Tone::Dim } else { Tone::Value },
                        )
                    }
                };
                spans.push(span(VALUE_AT, value, tone));
            }
        }
        let band = if selected && (s.menu.pad_bind.is_some() || s.menu.edit.is_some()) {
            Band::Editing
        } else if selected {
            Band::Selected
        } else {
            Band::Plain
        };
        rows.push(row(band, spans));
    }
    rows.push(rule());
    let about_text = match list[at] {
        PadRow::Info => larp_core::i18n::text("menu.pad.info.about"),
        PadRow::Layout => larp_core::i18n::text("menu.pad.layout.about"),
        PadRow::Vibration => larp_core::i18n::text("menu.pad.vibration.about"),
        PadRow::TestVibration => larp_core::i18n::text("menu.pad.test.about"),
        PadRow::DeadZone => larp_core::i18n::text("menu.pad.dead_zone.about"),
        PadRow::Bind(_) => larp_core::i18n::text("menu.pad.bind.about"),
        PadRow::Reset => larp_core::i18n::text("menu.pad.reset.about"),
    };
    let mut about = wrap(about_text, (COLUMNS - 2) as usize);
    about.resize(ABOUT_ROWS, String::new());
    for line in about.into_iter().take(ABOUT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, Tone::Text)]));
    }
    let mut effect = wrap(larp_core::i18n::text("menu.pad.effect"), (COLUMNS - 2) as usize);
    effect.resize(EFFECT_ROWS, String::new());
    for line in effect.into_iter().take(EFFECT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, Tone::Now)]));
    }
    let status = s.menu.note.clone().unwrap_or_default();
    rows.push(row(Band::Plain, vec![span(1, status, Tone::Later)]));
    rows.push(rule());
    let hints = if s.menu.pad_bind.is_some() {
        larp_core::i18n::text("menu.pad.bind.hints")
    } else if s.menu.edit.is_some() {
        larp_core::i18n::text("menu.hints.edit")
    } else {
        larp_core::i18n::text("menu.pad.hints")
    };
    rows.push(row(Band::Plain, vec![span(1, hints, Tone::Dim)]));
    overlay::show(Panel {
        columns: COLUMNS,
        rows,
    });
}

/// The menu as it stands, shown from the next present: the new look, or
/// the classic panel if it is chosen or the new look cannot be painted.
fn show(s: &State) {
    if !classic(s) && super::look::show(s) {
        return;
    }
    show_classic(s);
}

/// The classic panel for the menu as it stands.
fn show_classic(s: &State) {
    let page = s.menu.page;
    if page == TAB_CONTROLS {
        show_controls(s);
        return;
    }
    if page == TAB_PAD {
        show_pad(s);
        return;
    }
    let list = on_page(s, page);
    let at = s.menu.cursor[page].min(list.len().saturating_sub(1));
    let top = s.menu.top[page];
    let mut rows = Vec::new();
    rows.push(title_row(page));
    let about_page = match page {
        TAB_PICTURE => larp_core::i18n::text("menu.page_about.picture"),
        _ => larp_core::i18n::text("menu.page_about.untested"),
    };
    rows.push(row(
        Band::Plain,
        vec![
            span(1, about_page, Tone::Dim),
            span(WHEN_AT + 6, format!("{}/{}", at + 1, list.len()), Tone::Dim),
        ],
    ));
    rows.push(rule());
    for slot in 0..VISIBLE {
        let Some(&o) = list.get(top + slot) else {
            rows.push(row(Band::Plain, Vec::new()));
            continue;
        };
        let selected = top + slot == at;
        if o == STYLE_ROW {
            let tone = if selected { Tone::Heading } else { Tone::Text };
            rows.push(row(
                if selected { Band::Selected } else { Band::Plain },
                vec![
                    span(LABEL_AT, larp_core::i18n::text("look.menu_style.label"), tone),
                    span(VALUE_AT, larp_core::i18n::text("look.menu_style.classic"), Tone::Value),
                    span(WHEN_AT, larp_core::i18n::text("menu.when.now"), Tone::Now),
                ],
            ));
            continue;
        }
        let opt = &s.opts[o];
        let label_tone = if selected { Tone::Heading } else { Tone::Text };
        if is_slider_option(opt) {
            let active_edit = s.menu.edit.filter(|_| selected);
            let shown_pick = active_edit.map_or(opt.wanted, pick);
            let total = opt.def.choices.len().max(1);
            let mark = (index(shown_pick) * usize::from(u16::MAX) / total) as u16;
            let short_val = opt.display_text(shown_pick);
            let val_text = if larp_core::i18n::display_width(&short_val) > 10 {
                opt.text(shown_pick)
            } else {
                short_val
            };
            let (w, wt) = when_text(opt.when(s.live));
            let mut spans = vec![
                span(LABEL_AT, setting_label(opt.def), label_tone),
                span(SLIDER_VAL_AT, val_text, Tone::Value),
                span(
                    WHEN_AT,
                    SLIDER_RESET,
                    if shown_pick.is_some() { Tone::Text } else { Tone::Dim },
                ),
            ];
            if larp_core::i18n::display_width(w) <= 6 {
                spans.push(span(WHEN_AT + 8, w, wt));
            }
            rows.push(row(
                Band::Slider {
                    selected,
                    editing: active_edit.is_some(),
                    start: SLIDER_START,
                    end: SLIDER_END,
                    mark,
                },
                spans,
            ));
            continue;
        }
        let mut spans = vec![span(LABEL_AT, setting_label(opt.def), label_tone)];
        let is_editing = selected && s.menu.edit.is_some();
        match (&opt.env, s.menu.edit.filter(|_| selected)) {
            (Some((text, _)), _) => {
                spans.push(span(VALUE_AT, text.clone(), Tone::Fixed));
                spans.push(span(
                    WHEN_AT,
                    larp_core::i18n::text("menu.when.env"),
                    Tone::Fixed,
                ));
            }
            (None, Some(e)) => {
                spans.push(span(
                    VALUE_AT,
                    format!("< {} >", opt.display_text(pick(e))),
                    Tone::Value,
                ));
                let (w, t) = when_text(opt.when(s.live));
                spans.push(span(WHEN_AT, w, t));
            }
            (None, None) => {
                spans.push(span(VALUE_AT, opt.display_text(opt.wanted), Tone::Value));
                let (w, t) = when_text(opt.when(s.live));
                spans.push(span(WHEN_AT, w, t));
            }
        }
        // A value longer than its column: the when-column gives way to it.
        if spans.iter().any(|sp| sp.column == VALUE_AT && larp_core::i18n::display_width(&sp.text) as u16 >= WHEN_AT - VALUE_AT) {
            spans.retain(|sp| sp.column != WHEN_AT);
        }
        rows.push(row(
            if is_editing {
                Band::Editing
            } else if selected {
                Band::Selected
            } else {
                Band::Plain
            },
            spans,
        ));
    }
    rows.push(rule());
    let style_row = list.get(at) == Some(&STYLE_ROW);
    let selected = list.get(at).filter(|&&o| o != STYLE_ROW).map(|&o| &s.opts[o]);
    let mut about = match selected {
        Some(o) => wrap(setting_about(o.def), (COLUMNS - 2) as usize),
        None if style_row => wrap(larp_core::i18n::text("look.menu_style.about"), (COLUMNS - 2) as usize),
        None => Vec::new(),
    };
    about.resize(ABOUT_ROWS, String::new());
    for line in about.into_iter().take(ABOUT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, Tone::Text)]));
    }
    let (effect, effect_tone, state_line) = match selected {
        Some(o) => match (&o.env, o.def.env) {
            (Some((text, _)), Some(var)) => (
                larp_core::i18n::format("menu.effect.env", &[&var, text]),
                Tone::Fixed,
                String::new(),
            ),
            _ => {
                let when = o.when(s.live);
                let tone = if matches!(when, When::Now | When::Reset) {
                    Tone::Now
                } else {
                    Tone::Later
                };
                let running = if o.wanted != o.running && !matches!(when, When::Now | When::Reset) {
                    larp_core::i18n::format("menu.status.this_run", &[&o.display_text(o.running)])
                } else {
                    super::ours_status(o.def.target)
                };
                (file::when_localized(when), tone, running)
            }
        },
        None => (String::new(), Tone::Dim, String::new()),
    };
    let mut effect = wrap(&effect, (COLUMNS - 2) as usize);
    effect.resize(EFFECT_ROWS, String::new());
    for line in effect.into_iter().take(EFFECT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, effect_tone)]));
    }
    let line = s.menu.note.clone().unwrap_or(state_line);
    rows.push(row(Band::Plain, vec![span(1, line, Tone::Later)]));
    if s.manager.is_none() && selected.is_some_and(|o| o.def.target.in_block()) {
        let last = rows.len() - 1;
        rows[last] = row(
            Band::Plain,
            vec![span(
                1,
                larp_core::i18n::text("menu.status.no_hooks"),
                Tone::Fixed,
            )],
        );
    }
    rows.push(rule());
    let hints = if s.menu.edit.is_some() {
        larp_core::i18n::text("menu.hints.edit")
    } else {
        larp_core::i18n::text("menu.hints.browse")
    };
    rows.push(row(Band::Plain, vec![span(1, hints, Tone::Dim)]));
    overlay::show(Panel {
        columns: COLUMNS,
        rows,
    });
}
