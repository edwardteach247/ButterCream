//! The settings menu over the game: toggled with F10, driven by a pad's
//! d-pad or left stick, A and B and the shoulders, or by the keyboard's
//! arrows, Enter, Escape, Tab and the page keys (`crate::modules::gameinput`
//! gives the buttons held at each of its polls). While it is open, and
//! until everything is let go after it closes, the title is given no pad
//! or keyboard input. Rendered exclusively as the full-screen ButterCream
//! painted overlay (`super::look`).

use std::time::{Duration, Instant};

use larp_game::settings::{Target, When};

use super::handback::HandBack;
use super::{Pick, QUEUED, State, save, state};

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
static BUG_BUNDLE_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CTRL_F12_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CTRL_ALT_F12_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn edge_pressed(held: &std::sync::atomic::AtomicBool, down: bool) -> bool {
    held.swap(down, std::sync::atomic::Ordering::Relaxed) != down && down
}

#[cfg(windows)]
fn f12_hotkey_state() -> (bool, bool) {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_CONTROL, VK_F12, VK_MENU};
    use windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

    // SAFETY: plain Win32 foreground window & async key-state queries.
    unsafe {
        let fg = GetForegroundWindow();
        if fg.is_null() || !larp_gpu::is_title_window(fg.cast()) {
            return (false, false);
        }
        let ctrl = GetAsyncKeyState(i32::from(VK_CONTROL)) < 0;
        let alt = GetAsyncKeyState(i32::from(VK_MENU)) < 0;
        let f12 = GetAsyncKeyState(i32::from(VK_F12)) < 0;
        (ctrl && !alt && f12, ctrl && alt && f12)
    }
}

#[cfg(not(windows))]
fn f12_hotkey_state() -> (bool, bool) {
    (false, false)
}

fn format_bug_bundle_notice(notice: &larp_gpu::bug_bundle::BundleNotice) -> (&'static str, String) {
    match notice {
        larp_gpu::bug_bundle::BundleNotice::Saved {
            file,
            default_dir,
            with_screenshot,
        } => {
            let mut detail = file.clone();
            if *default_dir {
                detail.push_str(" (bug-reports/)");
            }
            if !*with_screenshot {
                detail.push_str(" [no screenshot]");
            }
            ("Bug bundle saved", detail)
        }
        larp_gpu::bug_bundle::BundleNotice::Failed(why) => ("Bug bundle failed", why.clone()),
    }
}

/// Triggers a diagnostic bug bundle (`F12`, `Ctrl+F12`, or F10 System > Session action).
pub(super) fn trigger_bug_bundle(s: &mut State, from_menu: bool) {
    if from_menu && s.menu.open && staged_count(s) == 0 {
        finish_close(s);
    }
    if larp_gpu::bug_bundle::request() {
        BUG_BUNDLE_PENDING.store(true, std::sync::atomic::Ordering::Release);
        if s.menu.open {
            s.menu.note = Some("Saving bug report bundle...".to_owned());
            show(s);
        } else {
            larp_gpu::overlay::show_toast_at_top(
                "Capturing bug bundle",
                "Recording screenshot burst, location, and last 5 min logs...",
                Duration::from_secs(2),
            );
        }
    } else if s.menu.open {
        s.menu.note = Some("Bug bundle unavailable (cooldown, busy, or benchmark mode).".to_owned());
        show(s);
    } else {
        larp_gpu::overlay::show_toast_at_top(
            "Bug bundle",
            "Unavailable (cooldown, busy, or benchmark mode)",
            Duration::from_secs(3),
        );
    }
}

/// Triggers the diagnostic bug bundle from plain `F12` in `gameinput.rs`.
/// Never blocks input polling if the menu mutex is briefly busy.
pub(crate) fn request_bug_bundle_hotkey() {
    if larp_gpu::bug_bundle::request() {
        BUG_BUNDLE_PENDING.store(true, std::sync::atomic::Ordering::Release);
        larp_gpu::overlay::show_toast_at_top(
            "Capturing bug bundle",
            "Recording screenshot burst, location, and last 5 min logs...",
            Duration::from_secs(2),
        );
    } else {
        larp_gpu::overlay::show_toast_at_top(
            "Bug bundle",
            "Unavailable (cooldown, busy, or benchmark mode)",
            Duration::from_secs(3),
        );
    }
}

/// Schedules an open on the next input poll (used by native pause menu `<Settings> PC`).
pub(super) fn request_open() {
    OPEN_REQUESTED.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether the last press came from a pad (`look` shows its buttons).
pub fn from_pad(pad: bool) {
    if let Some(s) = state().as_mut() {
        s.menu.look.pad = pad;
    }
}

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A direction held repeats after this, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);

#[derive(Default)]
pub(super) struct Menu {
    open: bool,
    /// What was held at the last poll.
    held: u32,
    /// The direction repeating, when it repeats next, and when the hold began (for slider acceleration).
    repeat: Option<(u32, Instant, Instant)>,
    /// Closed: holds input only while a menu action stays held (immune to stuck OS keys / drifting sticks).
    handback: HandBack,
    /// A line for the next panel (a confirmation or refused change).
    pub(super) note: Option<String>,
    /// The menu's own file (console, see-through and the start
    /// options), as key and value; `None` until read.
    values: Option<std::collections::BTreeMap<String, String>>,
    /// Where the cursor is in the painted menu.
    pub(super) look: super::look::Place,
}

fn values(s: &State) -> std::collections::BTreeMap<String, String> {
    s.menu.values.clone().unwrap_or_else(|| super::menu_values(&s.path))
}

/// A value of the menu's own file (`menu_style.ini`).
pub(super) fn value(s: &State, key: &str) -> Option<String> {
    match &s.menu.values {
        Some(v) => v.get(key).cloned(),
        None => super::menu_values(&s.path).get(key).cloned(),
    }
}

/// A value of the menu's own file set to `to` (`None`: removed) and written.
pub(super) fn set_value(s: &mut State, key: &str, to: Option<&str>) {
    let mut v = values(s);
    match to {
        Some(x) => v.insert(key.to_owned(), x.to_owned()),
        None => v.remove(key),
    };
    let text: String = v.iter().map(|(k, x)| format!("{k} = {x}\n")).collect();
    s.menu.values = Some(v);
    if let Err(e) = save(&super::menu_path(&s.path), &text) {
        println!("settings       menu: menu file not written ({e})");
    }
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

/// The see-through choices of the painted menu's background, in percent.
pub(super) const SEES: [u8; 9] = [0, 10, 20, 30, 40, 50, 60, 70, 80];
/// Default: a fifth of the game shows through.
pub(super) const SEE_DEFAULT: u8 = 20;

/// How much of the game shows through the painted menu, in percent.
pub(super) fn see(s: &State) -> u8 {
    value(s, "see")
        .and_then(|v| v.parse().ok())
        .filter(|v| SEES.contains(v))
        .unwrap_or(SEE_DEFAULT)
}

/// The see-through set to `to` and kept in the menu's file.
pub(super) fn set_see(s: &mut State, to: u8) {
    set_value(s, "see", Some(&to.to_string()));
}

/// The other console for the next start.
pub(super) fn switch_console(s: &mut State) {
    let to = !series_s(s);
    set_value(s, "console", Some(if to { "series-s" } else { "series-x" }));
    println!(
        "settings       menu: console at the next start -> {}",
        if to { "Series S" } else { "Series X" }
    );
}

/// Where `pick` stands in an option's picks: the default first.
pub(super) fn index(pick: Pick) -> usize {
    pick.map_or(0, |i| i + 1)
}

pub(super) fn pick(index: usize) -> Pick {
    index.checked_sub(1)
}

fn upscaler_scale_hidden(target: Target, value: Option<f64>, native_ok: bool) -> bool {
    matches!(target, Target::UpscalerScale)
        && value.is_some_and(|v| v >= 0.98)
        && !native_ok
}

/// Choice indices hidden when Native / DLAA is unavailable for the current
/// console, upscaler backend, and settled output resolution.
pub(super) fn hidden(def: &larp_game::settings::Setting, index: usize) -> bool {
    upscaler_scale_hidden(
        def.target,
        pick(index).map(|i| def.choices[i].value),
        larp_gpu::dlss::native_available(),
    )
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

/// Reserved runtime function keys (`F5..=F10`, `0x74..=0x79`) that must never
/// be bound to gameplay actions (`FN2-INP.3`, adapted from `121-cointosser`
/// `crates/hustler-input/src/keys.rs:32-35`).
pub const fn is_reserved_program_vk(vk: u8) -> bool {
    matches!(vk, 0x74..=0x79)
}

/// Parses the bare virtual-key code of a binding token such as `"F9"`,
/// `"Shift+F10"`, or `"0x74"`.
pub fn parse_key_vk(name: &str) -> Option<u8> {
    let bare = name.rsplit('+').next().unwrap_or(name).trim();
    let upper = bare.to_ascii_uppercase();
    if let Some(hex) = upper.strip_prefix("0X") {
        return u8::from_str_radix(hex, 16).ok();
    }
    if let Some(num) = upper.strip_prefix('F')
        && let Ok(n) = num.parse::<u8>()
        && (1..=24).contains(&n)
    {
        return Some(0x6F + n);
    }
    None
}

/// Returns `true` when `name` targets a reserved runtime hotkey (`F5..=F10`).
pub fn is_reserved_program_key(name: &str) -> bool {
    parse_key_vk(name).is_some_and(is_reserved_program_vk)
}

/// Rejects rebinding gameplay actions onto reserved runtime hotkeys `F5..=F10`.
pub fn guard_rebind_vk(vk: u8) -> Result<u8, &'static str> {
    if is_reserved_program_vk(vk) {
        Err("F5-F10 are reserved for ButterCream hotkeys and cannot be bound.")
    } else {
        Ok(vk)
    }
}

/// Rejects rebinding gameplay actions onto reserved runtime hotkey names `F5..=F10`.
pub fn guard_rebind_key(name: &str) -> Result<(), &'static str> {
    if is_reserved_program_key(name) {
        Err("F5-F10 are reserved for ButterCream hotkeys and cannot be bound.")
    } else {
        Ok(())
    }
}

/// Win32 message constants matching `windows_sys::Win32::UI::WindowsAndMessaging`.
const WM_KEYDOWN_MSG: u32 = 0x0100;
const WM_KEYUP_MSG: u32 = 0x0101;
const WM_CHAR_MSG: u32 = 0x0102;
const WM_SYSKEYDOWN_MSG: u32 = 0x0104;
const WM_SYSKEYUP_MSG: u32 = 0x0105;
const WM_SYSCHAR_MSG: u32 = 0x0106;
const VK_F4_CODE: usize = 0x73;
const VK_F9_CODE: usize = 0x78;
const VK_F10_CODE: usize = 0x79;
const ALT_CONTEXT_BIT: isize = 1 << 29;

/// Routing outcome for a keyboard window message relative to the F10 overlay
/// (`FN2-INP.3`, adapted from `121-cointosser` `crates/hustler-pc/src/panels/mod.rs:124-126`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowKeyRoute {
    /// Pass straight through to Windows (e.g. `Alt+F4` shutdown or closed menu).
    Windows,
    /// Consume silently (e.g. key releases while F10 is open).
    Swallow,
    /// Toggle F9 performance overlay.
    ToggleOverlay,
    /// Toggle F10 settings menu.
    ToggleMenu,
    /// Deliver to the open F10 menu.
    Menu,
}

/// Returns `true` for `WM_SYSKEYDOWN` `VK_F4` with the `ALT` context bit set.
pub const fn is_alt_f4(message: u32, wparam: usize, lparam: isize) -> bool {
    message == WM_SYSKEYDOWN_MSG && wparam == VK_F4_CODE && (lparam & ALT_CONTEXT_BIT) != 0
}

/// Returns `true` when `Alt+F4` must bypass F10 focus straight to Windows shutdown.
pub const fn alt_f4_passthrough(message: u32, wparam: usize, lparam: isize) -> bool {
    is_alt_f4(message, wparam, lparam)
}

/// Classifies a Win32 keyboard message while F10 is `open` or closed, always
/// forwarding `Alt+F4` directly to Windows shutdown.
pub const fn route_window_key(
    message: u32,
    wparam: usize,
    lparam: isize,
    open: bool,
) -> WindowKeyRoute {
    if is_alt_f4(message, wparam, lparam) {
        return WindowKeyRoute::Windows;
    }
    match (wparam, message) {
        (VK_F9_CODE | VK_F10_CODE, WM_KEYUP_MSG | WM_SYSKEYUP_MSG) => WindowKeyRoute::Swallow,
        (VK_F9_CODE, WM_KEYDOWN_MSG | WM_SYSKEYDOWN_MSG) => WindowKeyRoute::ToggleOverlay,
        (VK_F10_CODE, WM_KEYDOWN_MSG | WM_SYSKEYDOWN_MSG) => WindowKeyRoute::ToggleMenu,
        (_, WM_KEYUP_MSG | WM_SYSKEYUP_MSG | WM_CHAR_MSG | WM_SYSCHAR_MSG) if open => {
            WindowKeyRoute::Swallow
        }
        (_, WM_KEYDOWN_MSG | WM_SYSKEYDOWN_MSG) if open => WindowKeyRoute::Menu,
        _ => WindowKeyRoute::Windows,
    }
}

/// Whether the menu is shown (the map's mouse stays out of the way while it is).
pub fn is_open() -> bool {
    super::menu_open()
}

/// Legacy signature kept for callers/tests without raw key list.
#[allow(dead_code)]
pub fn input(held: u32, anything: bool) -> bool {
    input_with_keys(held, anything, &[])
}

/// The menu's share of a poll of the input: `held` actions, `anything` pressed.
/// Returns true if the title is to get no input from this poll.
pub fn input_with_keys(held: u32, anything: bool, _raw_vks: &[u8]) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    // Poll completed bug-bundle notice and display top toast / F10 status.
    if BUG_BUNDLE_PENDING.load(std::sync::atomic::Ordering::Acquire)
        && let Some(notice) = larp_gpu::bug_bundle::take_notice()
    {
        BUG_BUNDLE_PENDING.store(false, std::sync::atomic::Ordering::Release);
        let (title, detail) = format_bug_bundle_notice(&notice);
        larp_gpu::overlay::show_toast_at_top(title, &detail, Duration::from_secs(5));
        if s.menu.open {
            s.menu.note = Some(format!("{title}: {detail}"));
            show(s);
        }
    }
    // Global Ctrl+F12 bug-bundle alias & Ctrl+Alt+F12 X-Ray (PEG-23) hotkeys (foreground title window only).
    let (ctrl_f12, ctrl_alt_f12) = f12_hotkey_state();
    if edge_pressed(&CTRL_F12_HELD, ctrl_f12) {
        trigger_bug_bundle(s, false);
    }
    if edge_pressed(&CTRL_ALT_F12_HELD, ctrl_alt_f12) {
        let req_id = larp_gpu::xray::arm_hotkey();
        larp_gpu::overlay::show_toast_at_top(
            "X-Ray capture armed",
            &format!("Next frame capture queued (#{req_id})"),
            Duration::from_secs(3),
        );
    }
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
    // LB + RB pressed in the same poll (e.g. LB + RB + View to close the F10
    // menu, `26-mandy`): cancel page turn so the chord does not flip tabs.
    if pressed & (PREV_PAGE | NEXT_PAGE) == (PREV_PAGE | NEXT_PAGE) {
        act &= !(PREV_PAGE | NEXT_PAGE);
    }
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
        super::look::act_on(s, act, repeat_for);
        if s.menu.open {
            show(s);
        }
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
                let value = to.map(|idx| def.choices[idx].value);
                let fg_restart = def.target == Target::FrameGenerator
                    && larp_gpu::dlssfg::generator_restart_required(value.map(|v| v as u32));
                if !fg_restart {
                    s.opts[i].running = to;
                }
                super::ours(def.target, value);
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
    s.menu.repeat = None;
    s.menu.note = None;
    s.menu.handback.start(Instant::now());
    larp_gpu::overlay::hide();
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
            let value = to.map(|i| def.choices[i].value);
            let fg_restart = def.target == Target::FrameGenerator
                && larp_gpu::dlssfg::generator_restart_required(value.map(|v| v as u32));
            if !fg_restart {
                opt.running = to;
            }
            super::ours(def.target, value);
            if fg_restart {
                "at the next start (switching to or from Skodar / XeSS frame generation requires restarting the game)"
            } else if w == When::Now {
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
        && !matches!(when_now, When::Start(_))
        && let Some(taa) = s.opts.iter_mut().find(|opt| opt.def.key == "taa")
        && taa.wanted.is_none()
        && taa.running.is_none()
        && taa.env.is_none()
    {
        taa.queued = Some(None);
        QUEUED.store(true, std::sync::atomic::Ordering::Release);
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

/// Shows the ButterCream full-screen painted F10 menu from the next present.
fn show(s: &State) {
    let _ = super::look::show(s);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn test_state(menu_ini: Option<&str>) -> (PathBuf, State) {
        let dir = std::env::temp_dir().join(format!(
            "larp-menu-style-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let settings_path = dir.join("settings.ini");
        if let Some(content) = menu_ini {
            std::fs::write(super::super::menu_path(&settings_path), content).unwrap();
        }
        let s = State {
            path: settings_path,
            file: super::super::file::File::parse(""),
            writable: false,
            opts: Vec::new(),
            menu: Menu::default(),
            manager: None,
            live: false,
            applied: None,
            sync: super::super::sync::SyncLog::new(&dir.join("settings.ini"), false),
            heat_haze_wanted: None,
            heat_haze_running: true,
            heat_haze_env: None,
        };
        (dir, s)
    }

    #[test]
    fn menu_always_uses_painted_style_with_buttercream_theme() {
        let (dir, _s) = test_state(Some("style = classic\n"));
        assert_eq!(larp_gpu::overlay::theme_name(), "buttercream");
        assert_eq!(
            larp_gpu::overlay::palette(),
            larp_gpu::overlay::OverlayPalette::BUTTERCREAM
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bug_bundle_hotkey_edge_and_notice_formatting() {
        use larp_gpu::bug_bundle::BundleNotice;
        let held = std::sync::atomic::AtomicBool::new(false);
        assert!(!edge_pressed(&held, false));
        assert!(edge_pressed(&held, true));
        assert!(!edge_pressed(&held, true));
        assert!(!edge_pressed(&held, false));
        assert!(edge_pressed(&held, true));

        let (title, detail) = format_bug_bundle_notice(&BundleNotice::Saved {
            file: "bug-repro-20261216.zip".to_owned(),
            default_dir: true,
            with_screenshot: true,
        });
        assert_eq!(title, "Bug bundle saved");
        assert_eq!(detail, "bug-repro-20261216.zip (bug-reports/)");

        let (title2, detail2) = format_bug_bundle_notice(&BundleNotice::Saved {
            file: "bug.zip".to_owned(),
            default_dir: false,
            with_screenshot: false,
        });
        assert_eq!(title2, "Bug bundle saved");
        assert_eq!(detail2, "bug.zip [no screenshot]");

        let (title3, detail3) = format_bug_bundle_notice(&BundleNotice::Failed("disk full".to_owned()));
        assert_eq!(title3, "Bug bundle failed");
        assert_eq!(detail3, "disk full");
    }

    #[test]
    fn lb_rb_chord_bits_remain_distinct_from_view_toggle() {
        assert_eq!(PREV_PAGE & NEXT_PAGE, 0);
        assert_eq!(TOGGLE & (PREV_PAGE | NEXT_PAGE), 0);
        // Combined LB + RB in one poll cancels page turn so LB+RB+View closes cleanly.
        let pressed = PREV_PAGE | NEXT_PAGE;
        let filtered = if pressed & (PREV_PAGE | NEXT_PAGE) == (PREV_PAGE | NEXT_PAGE) {
            pressed & !(PREV_PAGE | NEXT_PAGE)
        } else {
            pressed
        };
        assert_eq!(filtered, 0);
    }

    #[test]
    fn upscaler_native_visibility_follows_native_available() {
        assert!(!upscaler_scale_hidden(Target::UpscalerScale, Some(1.0), true));
        assert!(upscaler_scale_hidden(Target::UpscalerScale, Some(1.0), false));
        assert!(!upscaler_scale_hidden(Target::UpscalerScale, Some(0.67), false));
        assert!(!upscaler_scale_hidden(Target::UpscalerScale, None, false));
        assert!(!upscaler_scale_hidden(Target::Upscaler, Some(1.0), false));
    }

    #[test]
    fn f5_through_f10_are_reserved_and_cannot_be_rebound() {
        for vk in 0x74..=0x79 {
            assert!(is_reserved_program_vk(vk), "expected vk {vk:#x} reserved");
            assert!(guard_rebind_vk(vk).is_err());
        }
        for vk in [0x73u8, 0x7A, 0x7B, b'W', b'E'] {
            assert!(!is_reserved_program_vk(vk), "unexpected vk {vk:#x} reserved");
            assert_eq!(guard_rebind_vk(vk), Ok(vk));
        }
        for name in ["F5", "f6", "F7", "F8", "F9", "F10", "Shift+F9", "0x74", "0x79"] {
            assert!(is_reserved_program_key(name), "expected {name} reserved");
            assert!(guard_rebind_key(name).is_err());
        }
        for name in ["F4", "F11", "F12", "W", "Space", "0x73", "0x7A"] {
            assert!(!is_reserved_program_key(name), "unexpected {name} reserved");
            assert!(guard_rebind_key(name).is_ok());
        }
    }

    #[test]
    fn alt_f4_passes_through_to_windows_even_while_f10_is_open() {
        assert!(alt_f4_passthrough(WM_SYSKEYDOWN_MSG, VK_F4_CODE, ALT_CONTEXT_BIT));
        assert!(!alt_f4_passthrough(WM_SYSKEYDOWN_MSG, VK_F4_CODE, 0));
        assert!(!alt_f4_passthrough(WM_KEYDOWN_MSG, VK_F4_CODE, ALT_CONTEXT_BIT));
        assert_eq!(
            route_window_key(WM_SYSKEYDOWN_MSG, VK_F4_CODE, ALT_CONTEXT_BIT, true),
            WindowKeyRoute::Windows
        );
        assert_eq!(
            route_window_key(WM_SYSKEYDOWN_MSG, VK_F4_CODE, ALT_CONTEXT_BIT, false),
            WindowKeyRoute::Windows
        );
        assert_eq!(
            route_window_key(WM_KEYDOWN_MSG, usize::from(b'W'), 0, true),
            WindowKeyRoute::Menu
        );
        assert_eq!(
            route_window_key(WM_KEYUP_MSG, usize::from(b'W'), 0, true),
            WindowKeyRoute::Swallow
        );
        assert_eq!(
            route_window_key(WM_KEYDOWN_MSG, VK_F10_CODE, 0, true),
            WindowKeyRoute::ToggleMenu
        );
    }
}
