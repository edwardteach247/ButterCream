//! Full Mouse & Keyboard support for `larp` (`LARP_CONTROLS=auto|mnk|pad`).
//!
//! - Raw Input (`WM_INPUT`) mouse look mapped smoothly to the right analog stick
//! - Mouse buttons: LMB = Right Trigger (Shoot/Gas), RMB = Left Trigger (Aim/Brake),
//!   MMB = Right Stick Click, XButton1 = LB, XButton2 = RB
//! - Scroll wheel (`WM_MOUSEWHEEL`) for weapon/radio cycling (`LARP_WHEEL_SENS`, `LARP_WHEEL_SCROLL_INVERT`)
//! - Natural PC game keybinds + customizable `controls.ini` beside `larp`
//! - Auto cursor capture on window click (when in `mnk` mode or no controller used),
//!   auto release on focus loss, `F10` menu open, or `Alt+Tab`
//! - On the world map the mouse is let go and drives the map (`crate::mapmouse`:
//!   click = waypoint, drag = pan, wheel = zoom); it is taken back when the map closes

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::vehicle::Seat;

use super::scopezoom::ScopeZoom;
use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK,
    UP, VIEW, X, Y, KeyState,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ControlsMode {
    Auto,
    Mnk,
    Pad,
}

pub fn controls_mode() -> ControlsMode {
    static MODE: OnceLock<ControlsMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("LARP_CONTROLS")
            .or_else(|_| std::env::var("DARNER_CONTROLS"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        match v.as_str() {
            "mnk" | "kbm" | "kb" | "mouse" | "keyboard" => ControlsMode::Mnk,
            "pad" | "controller" | "gamepad" => ControlsMode::Pad,
            _ => ControlsMode::Auto,
        }
    })
}

pub fn mnk_enabled() -> bool {
    if controls_mode() == ControlsMode::Pad {
        return false;
    }
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    MNK_LIVE_ENABLED.load(Ordering::Relaxed)
}

/// True when the user explicitly disabled Mouse & Keyboard via F10 or
/// `controls.ini` (`enabled = 0`), distinct from `LARP_CONTROLS=pad` (`#86`).
pub(super) fn live_disabled_by_user() -> bool {
    if controls_mode() == ControlsMode::Pad {
        return false;
    }
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    !MNK_LIVE_ENABLED.load(Ordering::Relaxed)
}

/// Lock-free read of whether the right mouse button is currently held (for opt-in FOV zoom).
pub(crate) fn right_mouse_held() -> bool {
    (MOUSE_BUTTONS.load(Ordering::Relaxed) & MB_RIGHT) != 0
}

const TRUEKEYS_MOD_MARKERS: &[&str] = &[
    "truekeys.ini",
    "truekeys.dll",
    "truekeys.asi",
    "native-truekeys.dll",
    "native_truekeys.dll",
];
const TRUEKEYS_GAME_MARKERS: &[&str] = &[
    "input_icons_truekeys.gfx",
    "amd_fidelityfx_loader_xbox_original.dll",
];

fn parse_truekeys_env(raw: Option<&str>) -> Option<bool> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

fn dir_has_truekeys_markers(dir: &Path, include_game_markers: bool) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let matched = TRUEKEYS_MOD_MARKERS.iter().any(|m| name.eq_ignore_ascii_case(m))
            || (include_game_markers && TRUEKEYS_GAME_MARKERS.iter().any(|m| name.eq_ignore_ascii_case(m)));
        if matched && entry.path().is_file() {
            return true;
        }
    }
    false
}

fn truekeys_module_loaded() -> bool {
    if [
        "amd_fidelityfx_loader_xbox_original.dll",
        "truekeys.dll",
        "truekeys.asi",
        "native-truekeys.dll",
        "native_truekeys.dll",
    ]
    .iter()
    .any(|name| crate::runtime::image_named(name).is_some())
    {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        for name in ["truekeys.dll", "truekeys.asi", "native-truekeys.dll", "native_truekeys.dll"] {
            let wide: Vec<u16> = std::ffi::OsStr::new(name).encode_wide().chain(std::iter::once(0)).collect();
            // SAFETY: NUL-terminated UTF-16 module name.
            if !unsafe { GetModuleHandleW(wide.as_ptr()) }.is_null() {
                return true;
            }
        }
    }
    false
}

fn detect_truekeys_markers(base: usize) -> Option<bool> {
    let image = crate::runtime::image_path(base)?;
    let mut game_dirs = Vec::new();
    if let Some(title_dir) = image.parent() {
        game_dirs.push(title_dir.to_path_buf());
    }
    if let Some(dir) = std::env::var_os("LARP_GAME_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(dir);
        if !game_dirs.contains(&p) {
            game_dirs.push(p);
        }
    }
    let mut mod_dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(bin) = exe.parent()
    {
        mod_dirs.push(bin.to_path_buf());
        mod_dirs.push(bin.join("mods"));
        if let Some(root) = bin.parent() {
            mod_dirs.push(root.to_path_buf());
            mod_dirs.push(root.join("mods"));
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        mod_dirs.push(PathBuf::from(local).join("larp").join("mods"));
    }
    Some(
        game_dirs
            .iter()
            .any(|d| dir_has_truekeys_markers(d, true) || dir_has_truekeys_markers(&d.join("mods"), false))
            || mod_dirs.iter().any(|d| dir_has_truekeys_markers(d, false)),
    )
}

#[derive(Default)]
struct TrueKeysRetry {
    next_check: u64,
    deadline: Option<u64>,
    pending_scan: Option<usize>,
}

/// Bounded startup probe (1 s cadence, 30 s window) for TrueKeys mod presence (`#117`).
#[derive(Default)]
struct TrueKeysProbe {
    result: OnceLock<bool>,
    retry: Mutex<TrueKeysRetry>,
}

impl TrueKeysProbe {
    const RETRY_US: u64 = 1_000_000;
    const WINDOW_US: u64 = 30_000_000;

    fn active(
        &self,
        now: u64,
        main_image: impl FnOnce() -> Option<usize>,
        scan_markers: impl FnOnce(usize) -> Option<bool>,
        module_loaded: impl FnOnce() -> bool,
    ) -> bool {
        if let Some(&active) = self.result.get() {
            return active;
        }
        let mut retry = self.retry.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&active) = self.result.get() {
            return active;
        }
        if retry.deadline.is_some_and(|deadline| now >= deadline) {
            let _ = self.result.set(false);
            return false;
        }
        if now < retry.next_check {
            return false;
        }
        retry.next_check = now.saturating_add(Self::RETRY_US);
        if retry.deadline.is_none() {
            let Some(base) = main_image() else { return false };
            retry.deadline = Some(now.saturating_add(Self::WINDOW_US));
            retry.pending_scan = Some(base);
        }
        let mut markers_found = false;
        if let Some(base) = retry.pending_scan
            && let Some(found) = scan_markers(base)
        {
            retry.pending_scan = None;
            markers_found = found;
        }
        if markers_found || module_loaded() {
            let _ = self.result.set(true);
            tracing::info!("input: TrueKeys mod detected; keyboard passthrough enabled (#117)");
            return true;
        }
        false
    }
}

/// Whether TrueKeys owns native PC keyboard input (`LARP_TRUEKEYS=1|0|auto`, `#117`).
pub(super) fn truekeys_active() -> bool {
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    static PROBE: LazyLock<TrueKeysProbe> = LazyLock::new(TrueKeysProbe::default);
    if let Some(forced) = *FORCED.get_or_init(|| {
        let forced = parse_truekeys_env(std::env::var("LARP_TRUEKEYS").ok().as_deref());
        if forced == Some(true) {
            tracing::info!("input: TrueKeys compatibility forced on via LARP_TRUEKEYS (#117)");
        }
        forced
    }) {
        return forced;
    }
    PROBE.active(
        super::now(),
        crate::runtime::main_image,
        detect_truekeys_markers,
        truekeys_module_loaded,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PadPressureMode {
    Auto,
    Forced,
    Off,
}

impl PadPressureMode {
    fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true" | "yes") => Self::Forced,
            Some("0" | "off" | "false" | "no") => Self::Off,
            _ => Self::Auto,
        }
    }
}

/// Mode for the digital-gamepad `L3+R3` partial-trigger drill chord (`LARP_PAD_PARTIAL_TRIGGER`, `#79`).
pub(super) fn pad_partial_trigger_mode() -> PadPressureMode {
    static MODE: OnceLock<PadPressureMode> = OnceLock::new();
    *MODE.get_or_init(|| PadPressureMode::parse(std::env::var("LARP_PAD_PARTIAL_TRIGGER").ok().as_deref()))
}

/// Hold `L3+R3` together with a full trigger on a digital-trigger controller to lock
/// partial trigger pressure, then tap D-pad up/down in 10% steps (`#79`).
#[derive(Default)]
pub(super) struct PadPressure {
    step_held: u32,
    level: Option<f32>,
    observed_analog_trigger: bool,
    latched: bool,
}

impl PadPressure {
    pub(super) fn apply(&mut self, mut pad: PadState, mode: PadPressureMode, blocked: bool) -> PadState {
        const MODIFIER: u32 = LEFT_STICK | RIGHT_STICK;
        if mode == PadPressureMode::Off {
            return pad;
        }
        let analog = |t: f32| t > 0.02 && t < 0.98;
        self.observed_analog_trigger |= analog(pad.left_trigger) || analog(pad.right_trigger);
        let clicks = pad.buttons & MODIFIER;
        if clicks == 0 {
            self.latched = false;
        } else if !self.latched
            && !blocked
            && clicks == MODIFIER
            && (mode == PadPressureMode::Forced || !self.observed_analog_trigger)
            && (pad.left_trigger >= 1.0 || pad.right_trigger >= 1.0)
        {
            self.latched = true;
        }
        if !self.latched || blocked {
            self.step_held = 0;
            return pad;
        }
        let steps = pad.buttons & (UP | DOWN);
        let pressed = steps & !std::mem::replace(&mut self.step_held, steps);
        let delta = i32::from(pressed & UP != 0) - i32::from(pressed & DOWN != 0);
        let level = self.level.get_or_insert_with(soft_trigger_scale);
        *level = ((*level + delta as f32 * 0.1) * 100.0).round().clamp(0.0, 100.0) / 100.0;
        pad.buttons &= !(MODIFIER | UP | DOWN);
        pad.left_trigger = pad.left_trigger.min(*level);
        pad.right_trigger = pad.right_trigger.min(*level);
        pad
    }
}

/// Raw mouse motion pending one poll: dx in the low half, dy in the high
/// half, one word so a packet's axes are added and taken together -- a poll
/// between the two updates cannot split one diagonal packet across two samples
/// (`larpcity/larp` #5954 / #6003).
static RAW_MOTION: AtomicU64 = AtomicU64::new(0);

fn pack_motion(dx: i32, dy: i32) -> u64 {
    (u64::from(dy as u32) << 32) | u64::from(dx as u32)
}

fn unpack_motion(v: u64) -> (i32, i32) {
    (v as u32 as i32, (v >> 32) as u32 as i32)
}

fn add_raw_motion(dx: i32, dy: i32) {
    loop {
        let cur = RAW_MOTION.load(Ordering::Relaxed);
        let (x, y) = unpack_motion(cur);
        let next = pack_motion(x.wrapping_add(dx), y.wrapping_add(dy));
        if RAW_MOTION
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            break;
        }
    }
}

fn take_raw_motion() -> (i32, i32) {
    unpack_motion(RAW_MOTION.swap(0, Ordering::Relaxed))
}

/// One immediate press and up to eight waiting. Keep the oldest on overflow (`02-larpcity #501`).
const WHEEL_BACKLOG: usize = 8;

#[derive(Clone, Copy)]
struct Wheel {
    presses: [i32; 1 + WHEEL_BACKLOG],
    len: usize,
    gap: bool,
}

impl Wheel {
    const EMPTY: Self = Self { presses: [0; 1 + WHEEL_BACKLOG], len: 0, gap: false };

    fn push(&mut self, mut delta: i32) {
        const NOTCH: i32 = 120;
        // A reversal drops stale, undelivered presses but keeps any release gap (`02-larpcity 897cef785`).
        if delta != 0 && self.len != 0 && self.presses[0].signum() != delta.signum() {
            self.len = 0;
        }
        if let Some(last) = self.presses[..self.len].last_mut()
            && last.signum() == delta.signum()
        {
            let add = delta.saturating_abs().min(NOTCH - last.abs()) * delta.signum();
            *last += add;
            delta -= add;
        }
        while delta != 0 && self.len < self.presses.len() {
            let press = delta.clamp(-NOTCH, NOTCH);
            self.presses[self.len] = press;
            self.len += 1;
            delta -= press;
        }
    }

    fn poll(&mut self) -> i32 {
        if std::mem::take(&mut self.gap) || self.len == 0 {
            return 0;
        }
        let press = self.presses[0];
        self.presses.copy_within(1..self.len, 0);
        self.len -= 1;
        self.gap = true;
        press
    }
}

static WHEEL: Mutex<Wheel> = Mutex::new(Wheel::EMPTY);

fn wheel_queue() -> std::sync::MutexGuard<'static, Wheel> {
    WHEEL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Synthetic virtual keys for bindable `WheelUp` / `WheelDown` actions (`ReVictory` #689).
const KEY_WHEEL_UP: u8 = 0x0E;
const KEY_WHEEL_DOWN: u8 = 0x0F;
static WHEEL_KEY_ACCUM: AtomicI32 = AtomicI32::new(0);

#[derive(Default)]
struct WheelPresses {
    rest: i32,
    waiting: i32,
    held: Option<(u8, Instant)>,
    released: Option<Instant>,
}

impl WheelPresses {
    const NOTCH: i32 = 120;
    const HOLD: Duration = Duration::from_millis(100);
    const GAP: Duration = Duration::from_millis(70);
    const MOST_WAITING: i32 = 3;

    fn step(&mut self, moved: i32, now: Instant) -> Option<u8> {
        if moved != 0 {
            if self.rest.signum() * moved.signum() < 0 || self.waiting.signum() * moved.signum() < 0 {
                self.rest = 0;
                self.waiting = 0;
            }
            self.rest += moved;
            let notches = self.rest / Self::NOTCH;
            self.rest -= notches * Self::NOTCH;
            self.waiting = (self.waiting + notches).clamp(-Self::MOST_WAITING, Self::MOST_WAITING);
        }
        if let Some((key, since)) = self.held {
            if now.duration_since(since) < Self::HOLD {
                return Some(key);
            }
            self.held = None;
            self.released = Some(now);
            return None;
        }
        if self.released.is_some_and(|at| now.duration_since(at) < Self::GAP) || self.waiting == 0 {
            return None;
        }
        let key = if self.waiting > 0 { KEY_WHEEL_UP } else { KEY_WHEEL_DOWN };
        self.waiting -= self.waiting.signum();
        self.held = Some((key, now));
        Some(key)
    }
}

fn wheel_press() -> i32 {
    wheel_queue().poll()
}

fn wheel_key_bit(captured: bool, up_bound: bool, down_bound: bool) -> u32 {
    static PRESSES: LazyLock<Mutex<WheelPresses>> = LazyLock::new(|| Mutex::new(WheelPresses::default()));
    let moved = WHEEL_KEY_ACCUM.swap(0, Ordering::Relaxed);
    let mut presses = PRESSES.lock().unwrap_or_else(|e| e.into_inner());
    if !captured || (!up_bound && !down_bound) {
        *presses = WheelPresses::default();
        return 0;
    }
    match presses.step(moved, Instant::now()) {
        Some(KEY_WHEEL_UP) if up_bound => MB_WHEEL_UP,
        Some(KEY_WHEEL_DOWN) if down_bound => MB_WHEEL_DOWN,
        _ => 0,
    }
}

/// Mouse buttons packed into one word: low 16 bits are currently held, high 16
/// bits record buttons pressed since the last poll so rapid click+release bursts
/// between polls are never lost (`larpcity/larp`).
static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
const PRESSED_SHIFT: u32 = 16;
const HELD: u32 = (1 << PRESSED_SHIFT) - 1;
static BUTTON_DOWN_AT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const BUTTON_STUCK_US: u64 = 150_000;

fn button_down(bit: u32) {
    if bit == 0 {
        return;
    }
    BUTTON_DOWN_AT[bit.trailing_zeros() as usize].store(super::now(), Ordering::Relaxed);
    MOUSE_BUTTONS.fetch_or(bit | (bit << PRESSED_SHIFT), Ordering::Relaxed);
    super::note_kb_mouse();
}

fn polled_mouse_buttons(captured: bool) -> u32 {
    let state = MOUSE_BUTTONS.fetch_and(HELD, Ordering::Relaxed);
    if captured {
        (state | (state >> PRESSED_SHIFT)) & HELD
    } else {
        0
    }
}

/// Releases mouse buttons stuck held via missed WM_*BUTTONUP after focus/clip loss (#1889).
fn release_buttons_let_go() {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_SWAPBUTTON};
    let held = MOUSE_BUTTONS.load(Ordering::Relaxed) & HELD;
    if held == 0 {
        return;
    }
    let now = super::now();
    // SAFETY: plain Win32 query.
    let swapped = unsafe { GetSystemMetrics(SM_SWAPBUTTON) } != 0;
    let vk = |bit: u32| -> i32 {
        match bit {
            MB_LEFT if swapped => 0x02,
            MB_LEFT => 0x01,
            MB_RIGHT if swapped => 0x01,
            MB_RIGHT => 0x02,
            MB_MIDDLE => 0x04,
            MB_X1 => 0x05,
            _ => 0x06,
        }
    };
    let mut gone = 0u32;
    for bit in [MB_LEFT, MB_RIGHT, MB_MIDDLE, MB_X1, MB_X2] {
        if held & bit != 0
            && now.saturating_sub(BUTTON_DOWN_AT[bit.trailing_zeros() as usize].load(Ordering::Relaxed))
                > BUTTON_STUCK_US
        {
            // SAFETY: plain virtual-key physical state query.
            if unsafe { GetAsyncKeyState(vk(bit)) } >= 0 {
                gone |= bit;
            }
        }
    }
    if gone != 0 {
        MOUSE_BUTTONS.fetch_and(!(gone & HELD), Ordering::Relaxed);
    }
}

#[cfg(windows)]
fn apply_clip_rect(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClientRect};
    let mut rc = RECT::default();
    // SAFETY: live window handle.
    unsafe {
        if GetClientRect(hwnd, &mut rc) != 0 {
            let mut tl = POINT { x: rc.left, y: rc.top };
            let mut br = POINT { x: rc.right, y: rc.bottom };
            ClientToScreen(hwnd, &mut tl);
            ClientToScreen(hwnd, &mut br);
            let clip = RECT { left: tl.x, top: tl.y, right: br.x, bottom: br.y };
            ClipCursor(&clip);
        }
    }
}
static CAPTURED: AtomicBool = AtomicBool::new(false);
static REGISTERED: AtomicBool = AtomicBool::new(false);
static RAW_INPUT_HWND: AtomicUsize = AtomicUsize::new(0);
static STORE_INIT: AtomicBool = AtomicBool::new(false);
static MNK_LIVE_ENABLED: AtomicBool = AtomicBool::new(true);
static REBIND_CAPTURING: AtomicBool = AtomicBool::new(false);
static REBIND_MOUSE_VK: AtomicU8 = AtomicU8::new(0);
static CONFIG_REV: AtomicU64 = AtomicU64::new(0);
static SENS_BITS: AtomicU32 = AtomicU32::new(0);
/// Optional on-foot right-click aim sensitivity multiplier (`aim_sensitivity` /
/// `LARP_AIM_SENS`, `W14E-1` from `76-kestrel-next` `3bc9b71`). Defaults to `1.0`
/// to preserve stock feel unless opted in (`LARP_AIM_SENS=on` selects `0.60`).
const DEFAULT_AIM_SENS: f32 = 1.0;
const OPT_IN_AIM_SENS: f32 = 0.60;
const MIN_AIM_SENS: f32 = 0.10;
const MAX_AIM_SENS: f32 = 1.00;
static AIM_SENS_BITS: AtomicU32 = AtomicU32::new(DEFAULT_AIM_SENS.to_bits());
static INVERT_Y: AtomicBool = AtomicBool::new(false);
static WHEEL_INVERT: AtomicBool = AtomicBool::new(false);
/// PC linear mouse look (`mouse_linear_look`, `LARP_MOUSE_LINEAR_LOOK` / `DARNER_MOUSE_LINEAR_LOOK`, default ON).
static LINEAR_LOOK: AtomicBool = AtomicBool::new(true);
/// `#3931` Scroll-wheel sniper scope zoom (`scope_zoom` in `controls.ini`, default ON).
static SCOPE_WHEEL_ZOOM: AtomicBool = AtomicBool::new(true);
static SCOPE_WHEEL_ACCUM: AtomicI32 = AtomicI32::new(0);
static SCOPE_ZOOM: Mutex<ScopeZoom> = Mutex::new(ScopeZoom::new());
/// `#4329` Smooth keyboard steering (`smooth_steering` / `LARP_SMOOTH_STEERING`, ms; 0 = off).
const DEFAULT_STEERING_RAMP_MS: f32 = 120.0;
const MIN_STEERING_RAMP_MS: f32 = 30.0;
const MAX_STEERING_RAMP_MS: f32 = 500.0;
const STEER_RELEASE_SCALE: f32 = 0.55;
const STEER_GAP_RESET_US: u64 = 250_000;
const STEER_FIRST_TICK_S: f32 = 0.008;
const STEER_REST: f32 = 0.01;
const DRAG_DEAD_ZONE: f32 = 0.24;
const DRAG_RANGE_COUNTS: f32 = 180.0;
static SMOOTH_STEERING_MS_BITS: AtomicU32 = AtomicU32::new(0);
/// `#5553` Soft trigger multiplier (`soft_trigger_scale`, default 0.45).
const DEFAULT_SOFT_TRIGGER_SCALE: f32 = 0.45;
static SOFT_TRIGGER_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
/// `walk_scale` / `LARP_WALK_SCALE`: left-stick length while `walk` is held.
const DEFAULT_WALK_SCALE: f32 = 0.4;
static WALK_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
/// `#6034` Bike/boat wheel phone-back gate (`wheel_phone_back`, default ON).
static WHEEL_PHONE_BACK: AtomicBool = AtomicBool::new(true);
/// Non-map menu mouse released capture (`menumouse`).
static MENU_RELEASED: AtomicBool = AtomicBool::new(false);
/// Capture was let go due to focus loss; retake once foreground returns (`#6492`).
static FOCUS_RELEASED: AtomicBool = AtomicBool::new(false);
/// Mouse capture across F10 (`#6492` + `18-larpcity-neo 91193f48`):
/// `0` idle, `1` F10 down before menu/key-up, `2` restore capture once F10 closes.
const MENU_CAP_IDLE: u8 = 0;
const MENU_CAP_F10_PENDING: u8 = 1;
const MENU_CAP_RESTORE: u8 = 2;
static MENU_CAPTURE: AtomicU8 = AtomicU8::new(MENU_CAP_IDLE);

/// Tracks how the current hold of the vehicle radio key (`Q`) began (`#6718`):
/// `Radio` when `Q` is pressed without `LB` held while driving (keeping D-pad
/// Left latched across subsequent `Tab` presses until `Q` is released), or
/// `TabFirst` when `LB` was already held or driving overrides yield.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum RadioLatchState {
    Idle = 0,
    TabFirst = 1,
    Radio = 2,
}

impl RadioLatchState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::TabFirst,
            2 => Self::Radio,
            _ => Self::Idle,
        }
    }
}

static RADIO_WHEEL_LATCH: AtomicU8 = AtomicU8::new(RadioLatchState::Idle as u8);

/// Hysteresis for switching live prompts to mouse on motion (`39-larp-amd 3b762b7`):
/// requires `48` raw counts within `250 ms` so a jittering mouse at rest never steals
/// prompts from an active gamepad.
struct PromptMotion {
    since: Option<Instant>,
    counts: u32,
}

const CAMERA_MOTION_COUNTS: u32 = 4;
const PROMPT_MOTION_COUNTS: u32 = 48;
const PROMPT_MOTION_WINDOW: Duration = Duration::from_millis(250);
static CAMERA_MOTION: Mutex<PromptMotion> = Mutex::new(PromptMotion {
    since: None,
    counts: 0,
});
static PROMPT_MOTION: Mutex<PromptMotion> = Mutex::new(PromptMotion {
    since: None,
    counts: 0,
});

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MouseMotionClass {
    None,
    /// Sub-threshold tremor (`< 4` counts in 250 ms): ignored for vehicle
    /// auto-center and camera/prompt device switching (`FN2-INP.1`).
    MicroShake,
    /// Deliberate slow mouse look (`>= 4` counts, `< 48` counts): updates
    /// camera device and vehicle auto-center hold without stealing prompts.
    CameraOnly,
    /// Large sweep (`>= 48` counts): updates camera device, auto-center hold,
    /// and button prompts.
    CameraAndPrompt,
}

impl PromptMotion {
    fn moved_with_threshold(&mut self, dx: i32, dy: i32, now: Instant, threshold: u32) -> bool {
        let step = dx.unsigned_abs().saturating_add(dy.unsigned_abs());
        if step == 0 {
            return false;
        }
        match self.since {
            Some(since) if now.duration_since(since) <= PROMPT_MOTION_WINDOW => {
                self.counts = self.counts.saturating_add(step);
            }
            _ => {
                self.since = Some(now);
                self.counts = step;
            }
        }
        if self.counts < threshold {
            return false;
        }
        self.since = None;
        self.counts = 0;
        true
    }

    #[cfg(test)]
    fn moved(&mut self, dx: i32, dy: i32, now: Instant) -> bool {
        self.moved_with_threshold(dx, dy, now, PROMPT_MOTION_COUNTS)
    }
}

fn classify_mouse_motion(
    camera: &mut PromptMotion,
    prompt: &mut PromptMotion,
    dx: i32,
    dy: i32,
    now: Instant,
) -> MouseMotionClass {
    if dx == 0 && dy == 0 {
        return MouseMotionClass::None;
    }
    let cam = camera.moved_with_threshold(dx, dy, now, CAMERA_MOTION_COUNTS);
    let prm = prompt.moved_with_threshold(dx, dy, now, PROMPT_MOTION_COUNTS);
    match (cam, prm) {
        (false, false) => MouseMotionClass::MicroShake,
        (true, false) => MouseMotionClass::CameraOnly,
        (_, true) => MouseMotionClass::CameraAndPrompt,
    }
}

/// Target title controller layout (`#6495`, `02-larpcity cec46f03`):
/// `Default` (`Classic PC` preset) maps headlights to `B`; `Classic` (`Modern PC`) maps to `X`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PadLayout {
    Default,
    Classic,
}

impl PadLayout {
    fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "default" => Some(Self::Default),
            "classic" => Some(Self::Classic),
            _ => None,
        }
    }

    const fn headlights_button(self) -> u32 {
        match self {
            Self::Default => B,
            Self::Classic => X,
        }
    }
}

fn resolve_pad_layout(custom: &HashMap<String, String>, buttons: &[(u8, u32)]) -> PadLayout {
    if let Some(layout) = custom.get("pad_layout").and_then(|v| PadLayout::parse(v)) {
        return layout;
    }
    if let Some(profile) = custom.get("profile").map(|v| v.trim().to_ascii_lowercase()) {
        match profile.as_str() {
            "classic" => return PadLayout::Default,
            "modern" => return PadLayout::Classic,
            _ => {}
        }
    }
    let has = |vk: u8, bit: u32| buttons.iter().any(|&(k, b)| k == vk && b == bit);
    let any_shift = |bit: u32| has(0x10, bit) || has(0xA0, bit) || has(0xA1, bit);
    let any_ctrl = |bit: u32| has(0x11, bit) || has(0xA2, bit) || has(0xA3, bit);

    let space_a = has(0x20, A);
    let space_x = has(0x20, X);
    if space_a != space_x {
        return if space_a { PadLayout::Default } else { PadLayout::Classic };
    }
    let shift_ls = any_shift(LEFT_STICK);
    let shift_a = any_shift(A);
    if shift_ls != shift_a {
        return if shift_ls { PadLayout::Default } else { PadLayout::Classic };
    }
    let ctrl_b = any_ctrl(B);
    let ctrl_ls = any_ctrl(LEFT_STICK);
    if ctrl_b != ctrl_ls {
        return if ctrl_b { PadLayout::Default } else { PadLayout::Classic };
    }
    if has(b'R', B) || has(b'E', RIGHT) {
        PadLayout::Classic
    } else if has(b'B', X) || has(b'E', Y) {
        PadLayout::Default
    } else {
        PadLayout::Classic
    }
}

/// Keyboard layout mode (`keyboard_layout` in `controls.ini` / `LARP_KEYBOARD_LAYOUT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum KeyboardLayout {
    /// Physical key positions by hardware scancode (`WASD` ergonomics on QWERTY, AZERTY, QWERTZ).
    #[default]
    Auto = 0,
    /// Match OS virtual keys literally (standard QWERTY / custom OS layout).
    Qwerty = 1,
    /// French / Belgian AZERTY (physical scancodes + VK fallback + AZERTY keycap labels).
    Azerty = 2,
    /// German / Central European QWERTZ (physical scancodes + VK fallback + QWERTZ keycap labels).
    Qwertz = 3,
}

impl KeyboardLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Qwerty => "qwerty",
            Self::Azerty => "azerty",
            Self::Qwertz => "qwertz",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "physical" | "scancode" => Some(Self::Auto),
            "qwerty" | "us" | "vk" => Some(Self::Qwerty),
            "azerty" | "fr" | "french" => Some(Self::Azerty),
            "qwertz" | "de" | "german" => Some(Self::Qwertz),
            _ => None,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Qwerty,
            2 => Self::Azerty,
            3 => Self::Qwertz,
            _ => Self::Auto,
        }
    }
}

static KEYBOARD_LAYOUT: AtomicU8 = AtomicU8::new(KeyboardLayout::Auto as u8);

/// Standard PS/2 Set-1 letter scancodes mapped to their US-QWERTY physical
/// virtual-key position. Intentionally excludes `M` (`0x32` on US, `0x27` on
/// AZERTY) so `M` (World Map) always follows the printed `M` key across
/// QWERTY, AZERTY, and QWERTZ.
const LETTER_POSITIONS: &[(u32, u8)] = &[
    (0x10, b'Q'), (0x11, b'W'), (0x12, b'E'), (0x13, b'R'), (0x14, b'T'),
    (0x15, b'Y'), (0x16, b'U'), (0x17, b'I'), (0x18, b'O'), (0x19, b'P'),
    (0x1E, b'A'), (0x1F, b'S'), (0x20, b'D'), (0x21, b'F'), (0x22, b'G'),
    (0x23, b'H'), (0x24, b'J'), (0x25, b'K'), (0x26, b'L'),
    (0x2C, b'Z'), (0x2D, b'X'), (0x2E, b'C'), (0x2F, b'V'), (0x30, b'B'),
    (0x31, b'N'),
];

fn physical_letter_vk(scan_code: u32) -> Option<u8> {
    if scan_code == 0 || (scan_code & 0xFFFF_FF00) != 0 {
        return None;
    }
    LETTER_POSITIONS
        .iter()
        .find_map(|&(s, vk)| (s == scan_code).then_some(vk))
}

fn layout_fallback_vk(vk: u8, layout: KeyboardLayout) -> u8 {
    match layout {
        KeyboardLayout::Azerty => match vk {
            b'Z' => b'W',
            b'Q' => b'A',
            b'W' => b'Z',
            b'A' => b'Q',
            other => other,
        },
        KeyboardLayout::Qwertz => match vk {
            b'Y' => b'Z',
            b'Z' => b'Y',
            other => other,
        },
        KeyboardLayout::Auto | KeyboardLayout::Qwerty => vk,
    }
}

fn effective_vk(key: &KeyState, layout: KeyboardLayout) -> u8 {
    if layout == KeyboardLayout::Qwerty {
        return key.virtual_key;
    }
    if let Some(phys) = physical_letter_vk(key.scan_code) {
        return phys;
    }
    layout_fallback_vk(key.virtual_key, layout)
}

fn display_vk_for_layout(vk: u8, layout: KeyboardLayout) -> String {
    let shown = match layout {
        KeyboardLayout::Azerty => match vk {
            b'W' => b'Z',
            b'A' => b'Q',
            b'Q' => b'A',
            b'Z' => b'W',
            other => other,
        },
        KeyboardLayout::Qwertz => match vk {
            b'Y' => b'Z',
            b'Z' => b'Y',
            other => other,
        },
        KeyboardLayout::Auto | KeyboardLayout::Qwerty => vk,
    };
    shown_name(shown)
}

pub(crate) fn keyboard_layout() -> KeyboardLayout {
    let _ = load_config();
    KeyboardLayout::from_u8(KEYBOARD_LAYOUT.load(Ordering::Relaxed))
}

pub(super) fn raw_input_hwnd() -> usize {
    RAW_INPUT_HWND.load(Ordering::Relaxed)
}

pub(super) fn is_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

/// Exempts movement and sprint keys from `LARP_KEY_QUARANTINE` so holding WASD/Shift
/// across a menu or map close never freezes the character.
pub(super) fn movement_key(vk: u8) -> bool {
    let cfg = load_config();
    let norm = normalize_rebind_vk(vk);
    norm == cfg.move_up
        || norm == cfg.move_down
        || norm == cfg.move_left
        || norm == cfg.move_right
        || cfg.buttons.iter().any(|&(k, bit)| bit == A && normalize_rebind_vk(k) == norm)
}
/// Vehicle camera auto-center mode (`vehicle_auto_center` / `LARP_VEHICLE_AUTO_CENTER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum AutoCenterMode {
    /// Stock title behavior: auto-center vehicle camera normally.
    #[default]
    On = 0,
    /// Hold camera free for 1.5 s after mouse motion, then auto-center smoothly (classic PC vehicle camera feel).
    Auto = 1,
    /// Never auto-center vehicle camera while in a vehicle.
    Off = 2,
}

impl AutoCenterMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }

    pub fn ini_value(self) -> &'static str {
        match self {
            Self::On => "1",
            Self::Auto => "auto",
            Self::Off => "0",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Auto,
            2 => Self::Off,
            _ => Self::On,
        }
    }

    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "auto" | "delay" | "pc" => Some(Self::Auto),
            "0" | "off" | "false" | "no" => Some(Self::Off),
            "1" | "on" | "true" | "yes" => Some(Self::On),
            _ => None,
        }
    }
}

static VEHICLE_AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
/// `keyboard_driving` / `LARP_KEYBOARD_DRIVING` (off by default; `crate::vehicle`).
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
/// The capture was let go because the world map opened; taken back when it closes.
static MAP_RELEASED: AtomicBool = AtomicBool::new(false);
/// True while the player holds `right_stick_mouse` (default Alt) under
/// `LARP_MOUSE_CAMERA=direct` to steer the 360-degree Right Stick with the mouse.
static RIGHT_STICK_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Cached map-open flag updated every 8 ms poll so high-rate `WM_INPUT` packets
/// avoid calling `mapmouse::is_map_active()` during live captured gameplay (with
/// a 50 ms staleness guard for hybrid `HOST_PAD_USED` sessions).
static MAP_OPEN_HINT: AtomicBool = AtomicBool::new(false);
static LAST_MAP_POLL_US: AtomicU64 = AtomicU64::new(0);
const MAP_HINT_MAX_AGE_US: u64 = 50_000;

pub fn right_stick_mouse_active() -> bool {
    RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed)
}

const MIN_SENS: f32 = 0.05;
const MAX_SENS: f32 = 10.0;

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct ControlMeta {
    pub(crate) key: &'static str,
    pub(crate) aliases: &'static [&'static str],
    pub(crate) label: &'static str,
    pub(crate) about: &'static str,
    pub(crate) default_text: &'static str,
}

/// Ordered list of controls editable live in `F10 -> Controls`.
pub(crate) const CONTROLS: &[ControlMeta] = &[
    ControlMeta {
        key: "move_up",
        aliases: &["moveup"],
        label: "Move forward / Gas",
        about: "Move forward on foot, or accelerate in a vehicle.",
        default_text: "W",
    },
    ControlMeta {
        key: "move_down",
        aliases: &["movedown"],
        label: "Move backward / Brake",
        about: "Move backward on foot, or brake/reverse in a vehicle.",
        default_text: "S",
    },
    ControlMeta {
        key: "move_left",
        aliases: &["moveleft"],
        label: "Move left / Steer left",
        about: "Strafe left on foot, or steer left in a vehicle.",
        default_text: "A",
    },
    ControlMeta {
        key: "move_right",
        aliases: &["moveright"],
        label: "Move right / Steer right",
        about: "Strafe right on foot, or steer right in a vehicle.",
        default_text: "D",
    },
    ControlMeta {
        key: "sprint",
        aliases: &["a"],
        label: "Sprint / Handbrake (A)",
        about: "Xbox A: sprint on foot, handbrake in vehicles, confirm in menus.",
        default_text: "Shift",
    },
    ControlMeta {
        key: "jump",
        aliases: &["x"],
        label: "Jump / Melee (X)",
        about: "Xbox X: jump/climb/melee on foot, switch weapon in vehicles.",
        default_text: "Space",
    },
    ControlMeta {
        key: "reload",
        aliases: &["b"],
        label: "Reload / Cancel (B)",
        about: "Xbox B: reload weapon, melee/cancel, back in menus.",
        default_text: "R",
    },
    ControlMeta {
        key: "enter_vehicle",
        aliases: &["y"],
        label: "Enter / Hijack (Y)",
        about: "Xbox Y: enter, hijack, or exit vehicles.",
        default_text: "F",
    },
    ControlMeta {
        key: "interact",
        aliases: &[],
        label: "Interact (D-pad Right)",
        about: "Context interact action (also drives D-pad Right).",
        default_text: "E",
    },
    ControlMeta {
        key: "weapon_wheel",
        aliases: &["lb"],
        label: "Weapon wheel (LB)",
        about: "Left bumper: hold to open the weapon/item wheel.",
        default_text: "Tab",
    },
    ControlMeta {
        key: "cover",
        aliases: &["rb"],
        label: "Cover / Car fire (RB)",
        about: "Right bumper: take cover on foot, fire weapon from vehicle.",
        default_text: "Q",
    },
    ControlMeta {
        key: "crouch",
        aliases: &["ls"],
        label: "Crouch / Horn (LS)",
        about: "Left stick click: crouch/stealth on foot, horn in vehicles.",
        default_text: "Ctrl",
    },
    ControlMeta {
        key: "look_behind",
        aliases: &["rs"],
        label: "Look behind (RS)",
        about: "Right stick click: look behind you (MMB also triggers RS).",
        default_text: "C",
    },
    ControlMeta {
        key: "focus",
        aliases: &[],
        label: "Focus / Special (LS+RS)",
        about: "Presses LS + RS together in one button (CapsLock, Mouse4, Mouse5, or any key).",
        default_text: "CapsLock",
    },
    ControlMeta {
        key: "menu",
        aliases: &["start"],
        label: "Pause / Menu (Start)",
        about: "Open the pause menu.",
        default_text: "Esc",
    },
    ControlMeta {
        key: "view",
        aliases: &["back", "select"],
        label: "Camera / View (Back)",
        about: "Cycle camera distance or view mode.",
        default_text: "V",
    },
    ControlMeta {
        key: "dpad_up",
        aliases: &["dpadup"],
        label: "D-pad Up (Phone)",
        about: "D-pad Up: phone / menu up.",
        default_text: "Up",
    },
    ControlMeta {
        key: "dpad_down",
        aliases: &["dpaddown"],
        label: "D-pad Down",
        about: "D-pad Down: character switch / menu down.",
        default_text: "Down",
    },
    ControlMeta {
        key: "dpad_left",
        aliases: &["dpadleft"],
        label: "D-pad Left",
        about: "D-pad Left: context action / menu left.",
        default_text: "Left",
    },
    ControlMeta {
        key: "dpad_right",
        aliases: &["dpadright"],
        label: "D-pad Right",
        about: "D-pad Right: interact / menu right.",
        default_text: "Right",
    },
    ControlMeta {
        key: "shoot_key",
        aliases: &["rt"],
        label: "Shoot fallback (RT)",
        about: "Keyboard fallback for Right Trigger (LMB always fires/accelerates).",
        default_text: "X",
    },
    ControlMeta {
        key: "aim_key",
        aliases: &["lt"],
        label: "Aim fallback (LT)",
        about: "Keyboard fallback for Left Trigger (RMB always aims/brakes).",
        default_text: "Z",
    },
    ControlMeta {
        key: "handbrake",
        aliases: &[],
        label: "Driving handbrake (A)",
        about: "Vehicle handbrake when keyboard_driving=1 (yields to X in Cinematic Camera for Auto Drive).",
        default_text: "Space",
    },
    ControlMeta {
        key: "right_stick_mouse",
        aliases: &["rightstickmouse"],
        label: "Mouse -> Right stick",
        about: "Hold under LARP_MOUSE_CAMERA=direct to steer the 360-degree Right Stick with mouse (minigames).",
        default_text: "Alt",
    },
    ControlMeta {
        key: "right_stick_up",
        aliases: &["rightstickup"],
        label: "Right Stick Up",
        about: "Right stick up while the mouse is idle (camera, minigames). Mouse & keyboard mode only.",
        default_text: "I",
    },
    ControlMeta {
        key: "right_stick_down",
        aliases: &["rightstickdown"],
        label: "Right Stick Down",
        about: "Right stick down while the mouse is idle (camera, minigames). Mouse & keyboard mode only.",
        default_text: "K",
    },
    ControlMeta {
        key: "right_stick_left",
        aliases: &["rightstickleft"],
        label: "Right Stick Left",
        about: "Right stick left while the mouse is idle (camera, minigames). Mouse & keyboard mode only.",
        default_text: "J",
    },
    ControlMeta {
        key: "right_stick_right",
        aliases: &["rightstickright"],
        label: "Right Stick Right",
        about: "Right stick right while the mouse is idle (camera, minigames). Mouse & keyboard mode only.",
        default_text: "L",
    },
    ControlMeta {
        key: "walk",
        aliases: &["walk_key"],
        label: "Walk (hold)",
        about: "Hold to walk slowly: the left stick is shortened to walk_scale (LARP_WALK_SCALE, 0.4). Unbound unless set here or by LARP_WALK_KEY.",
        default_text: "none",
    },
    ControlMeta {
        key: "soft_trigger",
        aliases: &["softtrigger"],
        label: "Soft trigger modifier",
        about: "Hold to scale LT/RT to partial trigger pressure for precision minigames (#5553).",
        default_text: "none",
    },
    ControlMeta {
        key: "analog_lt",
        aliases: &["analoglt"],
        label: "Analog Left Trigger",
        about: "Independent analog LT ramp key (starts at 50%, ramps smoothly for precision triggers).",
        default_text: "U",
    },
    ControlMeta {
        key: "analog_rt",
        aliases: &["analogrt"],
        label: "Analog Right Trigger",
        about: "Independent analog RT ramp key (starts at 50%, ramps smoothly for precision triggers).",
        default_text: "O",
    },
    ControlMeta {
        key: "horn",
        aliases: &[],
        label: "Horn (in vehicle)",
        about: "Vehicle horn (LS) while driving (`W11E++-3`, `62-linkoarts 65be3a3`).",
        default_text: "G",
    },
    ControlMeta {
        key: "headlights",
        aliases: &[],
        label: "Headlights (in vehicle)",
        about: "Toggle vehicle headlights while driving (`W11E++-3`, `62-linkoarts 65be3a3`).",
        default_text: "H",
    },
    ControlMeta {
        key: "nitrous",
        aliases: &[],
        label: "Nitrous (in vehicle)",
        about: "Vehicle nitrous boost (LS with throttle held) while driving (`W11E++-3`, `62-linkoarts 65be3a3`).",
        default_text: "N",
    },
    ControlMeta {
        key: "flight_throttle_up",
        aliases: &[],
        label: "Flight throttle up",
        about: "Aircraft throttle / collective up (RT) while piloting (`PEG-20`).",
        default_text: "W",
    },
    ControlMeta {
        key: "flight_throttle_down",
        aliases: &[],
        label: "Flight throttle down",
        about: "Aircraft throttle down / airbrake (LT) while piloting (`PEG-20`).",
        default_text: "S",
    },
    ControlMeta {
        key: "flight_yaw_left",
        aliases: &[],
        label: "Flight yaw left",
        about: "Aircraft rudder / yaw left (LB) while piloting (`PEG-20`).",
        default_text: "A",
    },
    ControlMeta {
        key: "flight_yaw_right",
        aliases: &[],
        label: "Flight yaw right",
        about: "Aircraft rudder / yaw right (RB) while piloting (`PEG-20`).",
        default_text: "D",
    },
    ControlMeta {
        key: "flight_pitch_down",
        aliases: &[],
        label: "Flight pitch down",
        about: "Aircraft nose down (LS up) while piloting (`PEG-20`).",
        default_text: "Num8",
    },
    ControlMeta {
        key: "flight_pitch_up",
        aliases: &[],
        label: "Flight pitch up",
        about: "Aircraft nose up (LS down) while piloting (`PEG-20`).",
        default_text: "Num5",
    },
    ControlMeta {
        key: "flight_roll_left",
        aliases: &[],
        label: "Flight roll left",
        about: "Aircraft bank / roll left (LS left) while piloting (`PEG-20`).",
        default_text: "Num4",
    },
    ControlMeta {
        key: "flight_roll_right",
        aliases: &[],
        label: "Flight roll right",
        about: "Aircraft bank / roll right (LS right) while piloting (`PEG-20`).",
        default_text: "Num6",
    },
    ControlMeta {
        key: "flight_gear",
        aliases: &[],
        label: "Flight landing gear",
        about: "Toggle aircraft landing gear (LS click) while piloting (`PEG-20`).",
        default_text: "G",
    },
    ControlMeta {
        key: "flight_weapon",
        aliases: &[],
        label: "Flight weapon",
        about: "Fire aircraft primary weapon (A) while piloting (`PEG-20`).",
        default_text: "Space",
    },
];

/// Dedicated remappable flight bindings for `Seat::AircraftPilot`, isolated from
/// ground vehicle driving keys (`PEG-20`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct FlightBindings {
    throttle_up: Vec<u8>,
    throttle_down: Vec<u8>,
    yaw_left: Vec<u8>,
    yaw_right: Vec<u8>,
    pitch_down: Vec<u8>,
    pitch_up: Vec<u8>,
    roll_left: Vec<u8>,
    roll_right: Vec<u8>,
    gear: Vec<u8>,
    weapon: Vec<u8>,
}

impl Default for FlightBindings {
    fn default() -> Self {
        Self {
            throttle_up: vec![b'W'],
            throttle_down: vec![b'S'],
            yaw_left: vec![b'A'],
            yaw_right: vec![b'D'],
            pitch_down: vec![0x68], // Num8
            pitch_up: vec![0x65],   // Num5
            roll_left: vec![0x64],  // Num4
            roll_right: vec![0x66], // Num6
            gear: vec![b'G'],
            weapon: vec![0x20],     // Space
        }
    }
}

impl FlightBindings {
    fn uses_vk(&self, vk: u8) -> bool {
        self.throttle_up.contains(&vk)
            || self.throttle_down.contains(&vk)
            || self.yaw_left.contains(&vk)
            || self.yaw_right.contains(&vk)
            || self.pitch_down.contains(&vk)
            || self.pitch_up.contains(&vk)
            || self.roll_left.contains(&vk)
            || self.roll_right.contains(&vk)
            || self.gear.contains(&vk)
            || self.weapon.contains(&vk)
    }

    fn all_vks(&self) -> impl Iterator<Item = u8> + '_ {
        self.throttle_up
            .iter()
            .chain(&self.throttle_down)
            .chain(&self.yaw_left)
            .chain(&self.yaw_right)
            .chain(&self.pitch_down)
            .chain(&self.pitch_up)
            .chain(&self.roll_left)
            .chain(&self.roll_right)
            .chain(&self.gear)
            .chain(&self.weapon)
            .copied()
    }
}

const MB_LEFT: u32 = 1 << 0;
const MB_RIGHT: u32 = 1 << 1;
const MB_MIDDLE: u32 = 1 << 2;
const MB_X1: u32 = 1 << 3;
const MB_X2: u32 = 1 << 4;
const MB_WHEEL_UP: u32 = 1 << 5;
const MB_WHEEL_DOWN: u32 = 1 << 6;

struct Bindings {
    // Map of virtual key code -> button bit
    buttons: Vec<(u8, u32)>,
    /// Keys or side mouse buttons that press LS + RS simultaneously (Focus / Special).
    focus_vks: Vec<u8>,
    left_trigger_vk: u8,
    right_trigger_vk: u8,
    move_up: u8,
    move_down: u8,
    move_left: u8,
    move_right: u8,
    /// Optional explicit driving throttle/brake overrides (`#77`: `vehicle_throttle` /
    /// `input_veh_accelerate` and `vehicle_brake` / `input_veh_brake`). `None` inherits `move_up`/`move_down`.
    vehicle_throttle: Option<Vec<u8>>,
    vehicle_brake: Option<Vec<u8>>,
    /// Vehicle handbrake key when `keyboard_driving = 1` (default Space -> Xbox A,
    /// yielding back to Xbox X in Cinematic Camera so holding Space enables Auto Drive).
    handbrake_vk: u8,
    /// Modifier held under `LARP_MOUSE_CAMERA=direct` to steer the analog Right Stick
    /// with the mouse (carjacking, lockpicking, fishing; default Alt).
    right_stick_mouse_vk: u8,
    /// Rebindable keyboard/mouse fallback for right stick while mouse is idle (defaults `I/K/J/L`, #5471).
    right_stick_up: Vec<u8>,
    right_stick_down: Vec<u8>,
    right_stick_left: Vec<u8>,
    right_stick_right: Vec<u8>,
    /// Held: walk slowly (left stick shortened to `walk_scale`). Unbound unless
    /// `walk` in `controls.ini` or `LARP_WALK_KEY` names keys.
    walk_vks: Vec<u8>,
    /// Keys that scale active LT/RT to partial trigger deflection (`#5553`, e.g. vault cracking).
    soft_trigger_vks: Vec<u8>,
    /// Independent analog LT/RT ramp keys (`01-vodka`, defaults `U` / `O`).
    analog_lt_vk: u8,
    analog_rt_vk: u8,
    /// Optional vehicle-only keys (`#6495`, `#6718`, `27-cnf-kittygasm ee95dcd`, `62-linkoarts 65be3a3`).
    horn_vks: Vec<u8>,
    radio_vks: Vec<u8>,
    headlights_vks: Vec<u8>,
    nitrous_vks: Vec<u8>,
    /// 1-tap world-map toggle macro key(s) (`PEG-21`, default `M`).
    map_vks: Vec<u8>,
    /// Optional explicit override for aircraft keyboard flight (`None` inherits `keyboard_driving`).
    keyboard_flight: Option<bool>,
    /// Dedicated remappable `Seat::AircraftPilot` flight bindings (`PEG-20`).
    flight: FlightBindings,
    /// Target in-game controller layout for layout-aware vehicle headlights (`#6495`).
    pad_layout: PadLayout,
}

impl Bindings {
    fn uses_vk(&self, vk: u8) -> bool {
        self.buttons.iter().any(|&(k, _)| k == vk)
            || self.focus_vks.contains(&vk)
            || self.left_trigger_vk == vk
            || self.right_trigger_vk == vk
            || self.handbrake_vk == vk
            || self.vehicle_throttle.as_deref().is_some_and(|v| v.contains(&vk))
            || self.vehicle_brake.as_deref().is_some_and(|v| v.contains(&vk))
            || self.right_stick_mouse_vk == vk
            || self.right_stick_up.contains(&vk)
            || self.right_stick_down.contains(&vk)
            || self.right_stick_left.contains(&vk)
            || self.right_stick_right.contains(&vk)
            || self.walk_vks.contains(&vk)
            || self.soft_trigger_vks.contains(&vk)
            || self.analog_lt_vk == vk
            || self.analog_rt_vk == vk
            || self.map_vks.contains(&vk)
            || self.flight.uses_vk(vk)
    }
}

fn parse_vk(name: &str) -> Option<u8> {
    let s = name.trim().to_ascii_uppercase();
    if s.len() == 1 {
        let b = s.as_bytes()[0];
        if b.is_ascii_alphanumeric() {
            return Some(b);
        }
    }
    if let Some(hex) = s.strip_prefix("0X") {
        // `from_str_radix` accepts a leading sign; reject `0x+41` (#2078).
        if !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit())
            && let Ok(v) = u8::from_str_radix(hex, 16)
        {
            return Some(v);
        }
    }
    match s.as_str() {
        "MOUSE1" | "LMB" | "LEFTMOUSE" => Some(0x01),
        "MOUSE2" | "RMB" | "RIGHTMOUSE" => Some(0x02),
        "MOUSE3" | "MMB" => Some(0x04),
        "MOUSE4" | "XBUTTON1" => Some(0x05),
        "MOUSE5" | "XBUTTON2" => Some(0x06),
        "WHEELUP" | "WHEEL_UP" | "MWHEELUP" | "SCROLLUP" => Some(KEY_WHEEL_UP),
        "WHEELDOWN" | "WHEEL_DOWN" | "MWHEELDOWN" | "SCROLLDOWN" => Some(KEY_WHEEL_DOWN),
        "SPACE" | "SPACEBAR" => Some(0x20),
        "SHIFT" => Some(0x10),
        "LSHIFT" | "LEFT_SHIFT" | "LEFTSHIFT" => Some(0xA0),
        "RSHIFT" | "RIGHT_SHIFT" | "RIGHTSHIFT" => Some(0xA1),
        "CTRL" | "CONTROL" => Some(0x11),
        "LCTRL" | "LCONTROL" | "LEFT_CTRL" | "LEFTCTRL" => Some(0xA2),
        "RCTRL" | "RCONTROL" | "RIGHT_CTRL" | "RIGHTCTRL" => Some(0xA3),
        "ALT" | "MENU" => Some(0x12),
        "LALT" | "LMENU" | "LEFT_ALT" | "LEFTALT" => Some(0xA4),
        "RALT" | "RMENU" | "RIGHT_ALT" | "RIGHTALT" => Some(0xA5),
        "TAB" => Some(0x09),
        "ENTER" | "RETURN" => Some(0x0D),
        "ESC" | "ESCAPE" => Some(0x1B),
        "BACKSPACE" | "BACK" => Some(0x08),
        "UP" | "ARROW_UP" => Some(0x26),
        "DOWN" | "ARROW_DOWN" => Some(0x28),
        "LEFT" | "ARROW_LEFT" => Some(0x25),
        "RIGHT" | "ARROW_RIGHT" => Some(0x27),
        "CAPSLOCK" | "CAPS" => Some(0x14),
        "INSERT" | "INS" => Some(0x2D),
        "DELETE" | "DEL" => Some(0x2E),
        "HOME" => Some(0x24),
        "END" => Some(0x23),
        "PAGEUP" | "PGUP" => Some(0x21),
        "PAGEDOWN" | "PGDN" => Some(0x22),
        "F1" => Some(0x70),
        "F2" => Some(0x71),
        "F3" => Some(0x72),
        "F4" => Some(0x73),
        "F5" => Some(0x74),
        "F6" => Some(0x75),
        "F7" => Some(0x76),
        "F8" => Some(0x77),
        "F9" => Some(0x78),
        "F10" => Some(0x79),
        "F11" => Some(0x7A),
        "F12" => Some(0x7B),
        "NUM0" | "NUMPAD0" => Some(0x60),
        "NUM1" | "NUMPAD1" => Some(0x61),
        "NUM2" | "NUMPAD2" => Some(0x62),
        "NUM3" | "NUMPAD3" => Some(0x63),
        "NUM4" | "NUMPAD4" => Some(0x64),
        "NUM5" | "NUMPAD5" => Some(0x65),
        "NUM6" | "NUMPAD6" => Some(0x66),
        "NUM7" | "NUMPAD7" => Some(0x67),
        "NUM8" | "NUMPAD8" => Some(0x68),
        "NUM9" | "NUMPAD9" => Some(0x69),
        "MINUS" | "-" => Some(0xBD),
        "EQUALS" | "PLUS" | "=" => Some(0xBB),
        "COMMA" | "," => Some(0xBC),
        "PERIOD" | "DOT" | "." => Some(0xBE),
        "SLASH" | "/" => Some(0xBF),
        "SEMICOLON" | ";" => Some(0xBA),
        "LBRACKET" | "[" => Some(0xDB),
        "RBRACKET" | "]" => Some(0xDD),
        "BACKSLASH" | "\\" => Some(0xDC),
        "GRAVE" | "TILDE" | "`" => Some(0xC0),
        "QUOTE" | "'" => Some(0xDE),
        _ => None,
    }
}

fn vk_name(vk: u8) -> String {
    if vk.is_ascii_uppercase() || vk.is_ascii_digit() {
        return (vk as char).to_string();
    }
    match vk {
        0x01 => "Mouse1".to_owned(),
        0x02 => "Mouse2".to_owned(),
        0x04 => "Mouse3".to_owned(),
        0x05 => "Mouse4".to_owned(),
        0x06 => "Mouse5".to_owned(),
        KEY_WHEEL_UP => "WheelUp".to_owned(),
        KEY_WHEEL_DOWN => "WheelDown".to_owned(),
        0x20 => "Space".to_owned(),
        0x10 => "Shift".to_owned(),
        0xA0 => "LShift".to_owned(),
        0xA1 => "RShift".to_owned(),
        0x11 => "Ctrl".to_owned(),
        0xA2 => "LCtrl".to_owned(),
        0xA3 => "RCtrl".to_owned(),
        0x12 => "Alt".to_owned(),
        0xA4 => "LAlt".to_owned(),
        0xA5 => "RAlt".to_owned(),
        0x09 => "Tab".to_owned(),
        0x0D => "Enter".to_owned(),
        0x1B => "Esc".to_owned(),
        0x08 => "Backspace".to_owned(),
        0x26 => "Up".to_owned(),
        0x28 => "Down".to_owned(),
        0x25 => "Left".to_owned(),
        0x27 => "Right".to_owned(),
        0x14 => "CapsLock".to_owned(),
        0x2D => "Insert".to_owned(),
        0x2E => "Delete".to_owned(),
        0x24 => "Home".to_owned(),
        0x23 => "End".to_owned(),
        0x21 => "PageUp".to_owned(),
        0x22 => "PageDown".to_owned(),
        0x70..=0x7B => format!("F{}", vk - 0x70 + 1),
        0x60..=0x69 => format!("Num{}", vk - 0x60),
        0xBD => "Minus".to_owned(),
        0xBB => "Equals".to_owned(),
        0xBC => "Comma".to_owned(),
        0xBE => "Period".to_owned(),
        0xBF => "Slash".to_owned(),
        0xBA => "Semicolon".to_owned(),
        0xDB => "LBracket".to_owned(),
        0xDD => "RBracket".to_owned(),
        0xDC => "Backslash".to_owned(),
        0xC0 => "Grave".to_owned(),
        0xDE => "Quote".to_owned(),
        other => format!("0x{other:02X}"),
    }
}

/// The character a US layout prints on each punctuation key [`vk_name`] names (`#6054`).
const US_KEY_CHARS: &[(u8, char)] = &[
    (0xBA, ';'),
    (0xBB, '='),
    (0xBC, ','),
    (0xBD, '-'),
    (0xBE, '.'),
    (0xBF, '/'),
    (0xC0, '`'),
    (0xDB, '['),
    (0xDC, '\\'),
    (0xDD, ']'),
    (0xDE, '\''),
];

/// The extra key beside left Shift on ISO keyboards (`<` on a German one).
const VK_OEM_102: u8 = 0xE2;

fn key_label(vk: u8, layout_char: Option<char>) -> String {
    let us_char = US_KEY_CHARS
        .iter()
        .find(|&&(k, _)| k == vk)
        .map(|&(_, c)| c);
    match layout_char {
        Some(c)
            if (us_char.is_some() || vk == VK_OEM_102)
                && Some(c) != us_char
                && !c.is_whitespace()
                && !c.is_control() =>
        {
            let mut upper = c.to_uppercase();
            match (upper.next(), upper.next()) {
                (Some(u), None) => u.to_string(),
                _ => c.to_string(),
            }
        }
        _ => vk_name(vk),
    }
}

#[cfg(windows)]
fn layout_char(vk: u8) -> Option<char> {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardLayout, MAPVK_VK_TO_CHAR, MapVirtualKeyExW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };
    if vk != VK_OEM_102 && !US_KEY_CHARS.iter().any(|&(k, _)| k == vk) {
        return None;
    }
    // SAFETY: plain Win32 queries; thread 0 uses current thread's layout.
    let mapped = unsafe {
        let thread = GetWindowThreadProcessId(GetForegroundWindow(), std::ptr::null_mut());
        MapVirtualKeyExW(u32::from(vk), MAPVK_VK_TO_CHAR, GetKeyboardLayout(thread))
    };
    char::from_u32(mapped & 0xFFFF).filter(|&c| c != '\0')
}

#[cfg(not(windows))]
fn layout_char(_vk: u8) -> Option<char> {
    None
}

fn shown_name(vk: u8) -> String {
    key_label(vk, layout_char(vk))
}

fn normalize_rebind_vk(vk: u8) -> u8 {
    match vk {
        0xA0 | 0xA1 => 0x10, // LShift / RShift -> Shift
        0xA2 | 0xA3 => 0x11, // LCtrl / RCtrl -> Ctrl
        0xA4 | 0xA5 => 0x12, // LAlt / RAlt -> Alt
        other => other,
    }
}

fn parse_ini_text(text: &str) -> HashMap<String, String> {
    let mut custom = HashMap::new();
    for (idx, line) in text.trim_start_matches('\u{FEFF}').lines().enumerate() {
        let t = line.split([';', '#']).next().unwrap_or("").trim();
        if t.is_empty() || t.starts_with('[') {
            continue;
        }
        let Some((k, v)) = t.split_once('=') else {
            tracing::warn!(line = idx + 1, raw = t, "controls.ini: skipping malformed line");
            continue;
        };
        let key = k.trim().trim_start_matches('\u{FEFF}').to_ascii_lowercase();
        let val = v.trim().to_owned();
        if key.is_empty() {
            tracing::warn!(line = idx + 1, raw = t, "controls.ini: skipping line with empty key");
            continue;
        }
        if !val.is_empty() {
            custom.insert(key, val);
        }
    }
    custom
}

fn key_held(keys: &[KeyState], vk: u8) -> bool {
    let layout = KeyboardLayout::from_u8(KEYBOARD_LAYOUT.load(Ordering::Relaxed));
    // `gameinput::host::keys()` intentionally omits generic VK_SHIFT/CONTROL/MENU
    // (0x10..=0x12) and reports left/right virtual keys (0xA0..=0xA5) instead.
    match vk {
        0x10 => keys.iter().any(|k| matches!(k.virtual_key, 0x10 | 0xA0 | 0xA1)),
        0x11 => keys.iter().any(|k| matches!(k.virtual_key, 0x11 | 0xA2 | 0xA3)),
        0x12 => keys.iter().any(|k| matches!(k.virtual_key, 0x12 | 0xA4 | 0xA5)),
        _ => keys.iter().any(|k| effective_vk(k, layout) == vk),
    }
}

fn aim_gain(value: Option<f32>) -> f32 {
    value
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_AIM_SENS)
        .clamp(MIN_AIM_SENS, MAX_AIM_SENS)
}

fn parse_aim_sens(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" | "default" => Some(DEFAULT_AIM_SENS),
        "1" | "on" | "true" | "yes" => Some(OPT_IN_AIM_SENS),
        _ => trimmed
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.clamp(MIN_AIM_SENS, MAX_AIM_SENS)),
    }
}

fn is_shift_vk(vk: u8) -> bool {
    matches!(vk, 0x10 | 0xA0 | 0xA1)
}

/// Resolves stationary `Shift+Ctrl` Focus chord when `LEFT_STICK` is bound to
/// `Shift` (`W14E-1`, `76-kestrel-next` `13eff4d`): keeps standalone stationary
/// `Shift` suppressed while emitting `LEFT_STICK | RIGHT_STICK` when paired
/// with `RIGHT_STICK`. Default `Shift = A` sprint bindings never defer.
fn resolve_stick_chord(buttons: u32, deferred_shift_ls: bool) -> u32 {
    if deferred_shift_ls && (buttons & RIGHT_STICK) != 0 {
        buttons | LEFT_STICK
    } else {
        buttons
    }
}

#[derive(Clone)]
struct LiveStore {
    path: PathBuf,
    raw_text: String,
    had_file: bool,
    entries: HashMap<String, String>,
    bindings: Arc<Bindings>,
    sens: f32,
    aim_sens: f32,
    invert_y: bool,
    wheel_invert: bool,
    linear_look: bool,
    scope_zoom: bool,
    keyboard_layout: KeyboardLayout,
    smooth_steering_ms: Option<f32>,
    walk_scale: f32,
    soft_trigger_scale: f32,
    wheel_phone_back: bool,
    vehicle_auto_center: AutoCenterMode,
    keyboard_driving: bool,
    enabled: bool,
}

pub(super) fn default_controls_save_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("LARP_CONTROLS_INI") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin) = exe.parent() {
            if bin
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
                && let Some(root) = bin.parent()
            {
                return root.join("controls.ini");
            }
            return bin.join("controls.ini");
        }
    }
    PathBuf::from("controls.ini")
}

fn parse_walk_scale(raw: &str) -> Option<f32> {
    let text = raw.trim();
    let (num, pct) = match text.strip_suffix('%') {
        Some(n) => (n.trim_end(), true),
        None => (text, false),
    };
    let parsed = num.parse::<f32>().ok().filter(|v| v.is_finite())?;
    let val = if pct { parsed / 100.0 } else { parsed };
    Some(val.clamp(0.1, 0.95))
}

fn walk_keys_with_env(custom: &HashMap<String, String>, env_key: Option<&str>) -> Vec<u8> {
    let raw = custom
        .get("walk")
        .or_else(|| custom.get("walk_key"))
        .map(String::as_str)
        .or(env_key)
        .unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("unbound")
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        if let Some(vk) = parse_vk(part.trim())
            && !out.contains(&vk)
        {
            out.push(vk);
        }
    }
    out
}

fn walk_keys(custom: &HashMap<String, String>) -> Vec<u8> {
    let env = std::env::var("LARP_WALK_KEY").ok();
    walk_keys_with_env(custom, env.as_deref())
}

fn build_bindings(custom: &HashMap<String, String>) -> Bindings {
    let key_for = |names: &[&str], default: u8| -> Vec<u8> {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("unbound")
                {
                    return Vec::new();
                }
                let parsed: Vec<u8> = trimmed
                    .split(',')
                    .filter_map(|part| parse_vk(part.trim()))
                    .collect();
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        vec![default]
    };

    // Supports both larp controls.ini names (sprint, jump, enter_vehicle, ...)
    // and Darner bindings.ini names (A, X, Y, B, LB, RB, LS, RS, Menu, View, DpadUp, MoveUp, ...),
    // including comma-separated multi-key binds (e.g. `A = Shift, Enter`).
    let mut buttons: Vec<(u8, u32)> = Vec::new();
    // `#95`: Collect VKs explicitly bound by the user's INI so unlisted legacy secondary
    // defaults (`interact=E`, `map=M`, `confirm=Enter`, `cancel=Backspace`, `pause=P`) do
    // not double-fire when their parent button or default VK is already explicitly bound.
    let mut explicit_vks: Vec<u8> = Vec::new();
    if !custom.is_empty() {
        for (k, v) in custom {
            if k.starts_with("flight_") {
                continue;
            }
            let is_bind = CONTROLS
                .iter()
                .any(|m| m.key == k.as_str() || m.aliases.contains(&k.as_str()))
                || matches!(
                    k.as_str(),
                    "moveup"
                        | "move_up"
                        | "movedown"
                        | "move_down"
                        | "moveleft"
                        | "move_left"
                        | "moveright"
                        | "move_right"
                        | "lt"
                        | "rt"
                        | "aim_key"
                        | "shoot_key"
                        | "handbrake"
                        | "focus"
                        | "vehicle_throttle"
                        | "input_veh_accelerate"
                        | "input_veh_car_accelerate"
                        | "vehicle_brake"
                        | "input_veh_brake"
                        | "input_veh_car_brake"
                );
            if is_bind {
                let trimmed = v.trim();
                if !trimmed.eq_ignore_ascii_case("none") && !trimmed.eq_ignore_ascii_case("unbound") {
                    explicit_vks.extend(trimmed.split(',').filter_map(|p| parse_vk(p.trim())));
                }
            }
        }
    }
    let secondary_suppressed = |key: &str, parents: &[&str], default_vk: u8| -> bool {
        if custom.is_empty() || custom.contains_key(key) {
            return false;
        }
        parents.iter().any(|p| custom.contains_key(*p)) || explicit_vks.contains(&default_vk)
    };

    let mut push_bind = |names: &[&str], default: u8, bit: u32| {
        for vk in key_for(names, default) {
            buttons.push((vk, bit));
        }
    };
    push_bind(&["menu", "start"], 0x1B, MENU);
    if !secondary_suppressed("pause", &["menu", "start"], b'P') {
        push_bind(&["pause"], b'P', MENU);
    }
    push_bind(&["view", "back", "select"], b'V', VIEW);
    // `PEG-21`: `map` (default `M`) runs through the 1-tap `MapToggleMacro` instead of raw `MENU`.
    let map_vks = if secondary_suppressed("map", &["view", "back", "select"], b'M') {
        Vec::new()
    } else {
        key_for(&["map"], b'M')
    };
    push_bind(&["a", "sprint"], 0x10, A);
    if !secondary_suppressed("confirm", &["a", "sprint"], 0x0D) {
        push_bind(&["confirm"], 0x0D, A);
    }
    push_bind(&["x", "jump", "melee"], 0x20, X);
    push_bind(&["b", "reload"], b'R', B);
    if !secondary_suppressed("cancel", &["b", "reload"], 0x08) {
        push_bind(&["cancel"], 0x08, B);
    }
    push_bind(&["y", "enter_vehicle"], b'F', Y);
    if !secondary_suppressed("interact", &[], b'E') {
        push_bind(&["interact"], b'E', RIGHT);
    }
    push_bind(&["lb", "weapon_wheel"], 0x09, LEFT_SHOULDER);
    push_bind(&["rb", "cover"], b'Q', RIGHT_SHOULDER);
    push_bind(&["ls", "crouch"], 0x11, LEFT_STICK);
    push_bind(&["rs", "look_behind"], b'C', RIGHT_STICK);
    push_bind(&["dpadup", "dpad_up"], 0x26, UP);
    push_bind(&["dpaddown", "dpad_down"], 0x28, DOWN);
    push_bind(&["dpadleft", "dpad_left"], 0x25, LEFT);
    push_bind(&["dpadright", "dpad_right"], 0x27, RIGHT);
    buttons.push((b'1', UP));
    buttons.push((b'2', DOWN));
    buttons.push((b'3', LEFT));
    buttons.push((b'4', RIGHT));

    let single_key = |names: &[&str], default: u8| -> u8 {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("unbound")
                {
                    return 0;
                }
                if let Some(vk) = trimmed.split(',').find_map(|part| parse_vk(part.trim())) {
                    return vk;
                }
            }
        }
        default
    };

    let opt_keys = |names: &[&str]| -> Option<Vec<u8>> {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
                    return Some(Vec::new());
                }
                return Some(trimmed.split(',').filter_map(|p| parse_vk(p.trim())).collect());
            }
        }
        None
    };

    let pad_layout = resolve_pad_layout(custom, &buttons);

    Bindings {
        buttons,
        focus_vks: key_for(&["focus"], 0x14),
        left_trigger_vk: single_key(&["lt", "aim_key"], b'Z'),
        right_trigger_vk: single_key(&["rt", "shoot_key"], b'X'),
        move_up: single_key(&["moveup", "move_up"], b'W'),
        move_down: single_key(&["movedown", "move_down"], b'S'),
        move_left: single_key(&["moveleft", "move_left"], b'A'),
        move_right: single_key(&["moveright", "move_right"], b'D'),
        vehicle_throttle: opt_keys(&[
            "vehicle_throttle",
            "input_veh_accelerate",
            "input_veh_car_accelerate",
        ]),
        vehicle_brake: opt_keys(&[
            "vehicle_brake",
            "input_veh_brake",
            "input_veh_car_brake",
        ]),
        handbrake_vk: single_key(&["handbrake"], 0x20),
        right_stick_mouse_vk: single_key(&["rightstickmouse", "right_stick_mouse"], 0x12),
        right_stick_up: key_for(&["right_stick_up", "rightstickup"], b'I'),
        right_stick_down: key_for(&["right_stick_down", "rightstickdown"], b'K'),
        right_stick_left: key_for(&["right_stick_left", "rightstickleft"], b'J'),
        right_stick_right: key_for(&["right_stick_right", "rightstickright"], b'L'),
        walk_vks: walk_keys(custom),
        soft_trigger_vks: {
            let mut v = Vec::new();
            for name in ["soft_trigger", "softtrigger"] {
                if let Some(raw) = custom.get(name) {
                    let trimmed = raw.trim();
                    if !trimmed.eq_ignore_ascii_case("none") && !trimmed.eq_ignore_ascii_case("unbound") {
                        v = trimmed.split(',').filter_map(|p| parse_vk(p.trim())).collect();
                    }
                    break;
                }
            }
            v
        },
        analog_lt_vk: single_key(&["analog_lt", "analoglt"], b'U'),
        analog_rt_vk: single_key(&["analog_rt", "analogrt"], b'O'),
        horn_vks: key_for(&["horn"], b'G'),
        radio_vks: {
            let mut v = Vec::new();
            for name in ["radio_wheel", "radiowheel"] {
                if let Some(raw) = custom.get(name) {
                    let trimmed = raw.trim();
                    if !trimmed.eq_ignore_ascii_case("none") && !trimmed.eq_ignore_ascii_case("unbound") {
                        v = trimmed.split(',').filter_map(|p| parse_vk(p.trim())).collect();
                    }
                    break;
                }
            }
            v
        },
        headlights_vks: key_for(&["headlights"], b'H'),
        nitrous_vks: key_for(&["nitrous"], b'N'),
        map_vks,
        keyboard_flight: custom.get("keyboard_flight").and_then(|v| {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" | "yes" => Some(true),
                "0" | "off" | "false" | "no" => Some(false),
                _ => None,
            }
        }),
        flight: FlightBindings {
            throttle_up: key_for(&["flight_throttle_up"], b'W'),
            throttle_down: key_for(&["flight_throttle_down"], b'S'),
            yaw_left: key_for(&["flight_yaw_left"], b'A'),
            yaw_right: key_for(&["flight_yaw_right"], b'D'),
            pitch_down: key_for(&["flight_pitch_down"], 0x68),
            pitch_up: key_for(&["flight_pitch_up"], 0x65),
            roll_left: key_for(&["flight_roll_left"], 0x64),
            roll_right: key_for(&["flight_roll_right"], 0x66),
            gear: key_for(&["flight_gear"], b'G'),
            weapon: key_for(&["flight_weapon"], 0x20),
        },
        pad_layout,
    }
}

/// Updates `key = value` inside an INI text in place while preserving comments,
/// sections, and unrelated lines. Removes duplicate `aliases` so old alias keys
/// cannot shadow a newly edited value.
fn upsert_ini_key(text: &str, key: &str, aliases: &[&str], value: &str) -> String {
    let matches_target = |k: &str| -> bool {
        k.eq_ignore_ascii_case(key) || aliases.iter().any(|a| k.eq_ignore_ascii_case(a))
    };
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out_lines: Vec<String> = Vec::new();
    let mut replaced = false;
    for raw_line in text.trim_start_matches('\u{FEFF}').lines() {
        let trimmed = raw_line.trim();
        let code = trimmed.split([';', '#']).next().unwrap_or("").trim();
        if !code.is_empty()
            && !code.starts_with('[')
            && let Some((lhs, _)) = code.split_once('=')
            && matches_target(lhs.trim())
        {
            if !replaced {
                out_lines.push(format!("{key} = {value}"));
                replaced = true;
            }
            continue;
        }
        out_lines.push(raw_line.to_owned());
    }
    if !replaced {
        if out_lines.is_empty() {
            out_lines.push("# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)".to_owned());
        }
        out_lines.push(format!("{key} = {value}"));
    }
    let mut joined = out_lines.join(eol);
    joined.push_str(eol);
    joined
}

fn read_ini_for_cas(path: &Path) -> std::io::Result<Option<String>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(String::from_utf8_lossy(&bytes).into_owned())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// CAS-checked atomic save wrapping `crate::settings::save_ini_with` (`#4951`).
/// Coordinator can delegate directly to `crate::settings::{read_ini_for_cas, save_ini_checked}`
/// once re-exported from `settings.rs`.
fn save_checked_with(
    path: &Path,
    text: &str,
    previous: Option<&str>,
    mut publish: impl FnMut(&Path, &Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    crate::settings::save_ini_with(path, text, |temp, dest| {
        let current = read_ini_for_cas(dest)?;
        if current.as_deref() != previous {
            return Err(std::io::Error::other("controls.ini changed while saving"));
        }
        publish(temp, dest)
    })
}

fn sync_atomics(s: &LiveStore) {
    SENS_BITS.store(s.sens.to_bits(), Ordering::Relaxed);
    AIM_SENS_BITS.store(s.aim_sens.to_bits(), Ordering::Relaxed);
    INVERT_Y.store(s.invert_y, Ordering::Relaxed);
    WHEEL_INVERT.store(s.wheel_invert, Ordering::Relaxed);
    LINEAR_LOOK.store(s.linear_look, Ordering::Relaxed);
    SCOPE_WHEEL_ZOOM.store(s.scope_zoom, Ordering::Relaxed);
    KEYBOARD_LAYOUT.store(s.keyboard_layout as u8, Ordering::Relaxed);
    set_smooth_steering_ms(s.smooth_steering_ms);
    WALK_SCALE_BITS.store(s.walk_scale.to_bits(), Ordering::Relaxed);
    SOFT_TRIGGER_SCALE_BITS.store(s.soft_trigger_scale.to_bits(), Ordering::Relaxed);
    WHEEL_PHONE_BACK.store(s.wheel_phone_back, Ordering::Relaxed);
    VEHICLE_AUTO_CENTER_MODE.store(s.vehicle_auto_center as u8, Ordering::Relaxed);
    crate::vehicle::set_auto_center_mode(s.vehicle_auto_center);
    KEYBOARD_DRIVING.store(s.keyboard_driving, Ordering::Relaxed);
    MNK_LIVE_ENABLED.store(s.enabled, Ordering::Relaxed);
    CONFIG_REV.fetch_add(1, Ordering::Release);
    STORE_INIT.store(true, Ordering::Release);
}

fn store() -> &'static Mutex<LiveStore> {
    static STORE: OnceLock<Mutex<LiveStore>> = OnceLock::new();
    STORE.get_or_init(|| {
        let mut sens = std::env::var("LARP_MOUSE_SENS")
            .or_else(|_| std::env::var("DARNER_MOUSE_SENS"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.05)
            .unwrap_or(1.0);
        let mut aim_sens = std::env::var("LARP_AIM_SENS")
            .ok()
            .and_then(|s| parse_aim_sens(&s))
            .unwrap_or(DEFAULT_AIM_SENS);
        let mut invert_y = std::env::var("LARP_MOUSE_INVERT_Y")
            .or_else(|_| std::env::var("DARNER_MOUSE_INVERT_Y"))
            .is_ok_and(|v| v.trim() == "1");
        let mut wheel_inv = std::env::var("LARP_WHEEL_SCROLL_INVERT")
            .or_else(|_| std::env::var("DARNER_WHEEL_SCROLL_INVERT"))
            .is_ok_and(|v| v.trim() == "1");
        let mut linear_look = linear_look_wanted(
            std::env::var("LARP_MOUSE_LINEAR_LOOK")
                .or_else(|_| std::env::var("DARNER_MOUSE_LINEAR_LOOK"))
                .ok()
                .as_deref(),
        );
        let mut scope_zoom = !std::env::var("LARP_SCOPE_ZOOM")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        let mut keyboard_layout = std::env::var("LARP_KEYBOARD_LAYOUT")
            .ok()
            .and_then(|v| KeyboardLayout::parse(&v))
            .unwrap_or(KeyboardLayout::Auto);
        let mut smooth_steering_ms = std::env::var("LARP_SMOOTH_STEERING")
            .ok()
            .and_then(|v| parse_smooth_steering_ms(&v));
        let mut walk_scale = std::env::var("LARP_WALK_SCALE")
            .ok()
            .and_then(|v| parse_walk_scale(&v))
            .unwrap_or(DEFAULT_WALK_SCALE);
        let mut soft_trigger_scale = DEFAULT_SOFT_TRIGGER_SCALE;
        let mut wheel_phone_back = true;
        let mut auto_center = std::env::var("LARP_VEHICLE_AUTO_CENTER")
            .or_else(|_| std::env::var("DARNER_VEHICLE_AUTO_CENTER"))
            .ok()
            .and_then(|v| AutoCenterMode::parse(&v))
            .unwrap_or(AutoCenterMode::On);
        let mut keyboard_driving =
            std::env::var("LARP_KEYBOARD_DRIVING").is_ok_and(|v| v.trim() == "1");
        let mut enabled = controls_mode() != ControlsMode::Pad;

        let mut custom: HashMap<String, String> = HashMap::new();
        let mut raw_text = String::new();
        let mut loaded_path: Option<PathBuf> = None;
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(explicit) = std::env::var("LARP_CONTROLS_INI") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(root) = exe.parent().and_then(|p| p.parent()) {
                candidates.push(root.join("controls.ini"));
                candidates.push(root.join("data").join("7952987A").join("controls.ini"));
            }
            if let Some(bin) = exe.parent() {
                candidates.push(bin.join("controls.ini"));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("controls.ini"));
        }
        let mut tried: Vec<String> = Vec::new();
        for path in &candidates {
            tried.push(path.display().to_string());
            if let Ok(text) = std::fs::read_to_string(path) {
                custom = parse_ini_text(&text);
                raw_text = text;
                loaded_path = Some(path.clone());
                tracing::info!(
                    path = %path.display(),
                    entries = custom.len(),
                    "loaded custom controls.ini"
                );
                break;
            }
        }
        if custom.is_empty() {
            tracing::warn!(
                searched = %tried.join("; "),
                "no controls.ini found (default keybinds in use). To customise keys, copy controls.example.ini to controls.ini in your Larp folder (next to options.ini), or set LARP_CONTROLS_INI to its full path"
            );
        }

        if let Some(v) = custom
            .get("sensitivity")
            .or_else(|| custom.get("mouse_sensitivity"))
            .and_then(|s| s.parse::<f32>().ok())
        {
            if v.is_finite() && v >= 0.01 {
                sens = v;
            }
        }
        if let Some(v) = custom.get("aim_sensitivity").and_then(|s| parse_aim_sens(s)) {
            aim_sens = v;
        }
        if let Some(v) = custom.get("invert_y") {
            invert_y = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }
        if let Some(v) = custom.get("wheel_invert") {
            wheel_inv = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }
        if let Some(v) = custom.get("mouse_linear_look") {
            linear_look = linear_look_wanted(Some(v));
        }
        if let Some(v) = custom.get("scope_zoom") {
            scope_zoom = !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"));
        }
        if let Some(v) = custom.get("keyboard_layout")
            && let Some(l) = KeyboardLayout::parse(v)
        {
            keyboard_layout = l;
        }
        if std::env::var("LARP_SMOOTH_STEERING").is_err()
            && let Some(v) = custom.get("smooth_steering")
        {
            smooth_steering_ms = parse_smooth_steering_ms(v);
        }
        if let Some(v) = custom.get("walk_scale").and_then(|s| parse_walk_scale(s)) {
            walk_scale = v;
        }
        if let Some(v) = custom.get("soft_trigger_scale").and_then(|s| s.parse::<f32>().ok())
            && v.is_finite()
        {
            soft_trigger_scale = v.clamp(0.05, 0.95);
        }
        if let Some(v) = custom.get("wheel_phone_back") {
            wheel_phone_back = !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"));
        }
        if let Some(v) = custom.get("vehicle_auto_center")
            && let Some(mode) = AutoCenterMode::parse(v)
        {
            auto_center = mode;
        }
        if controls_mode() == ControlsMode::Auto
            && let Some(v) = custom.get("enabled")
        {
            enabled = !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"));
        }
        if let Some(v) = custom.get("keyboard_driving") {
            keyboard_driving = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }

        let bindings = Arc::new(build_bindings(&custom));
        tracing::info!(
            sensitivity = sens,
            aim_sensitivity = aim_sens,
            invert_y,
            wheel_invert = wheel_inv,
            binds = bindings.buttons.len(),
            walk_keys = ?bindings.walk_vks.iter().map(|&vk| vk_name(vk)).collect::<Vec<_>>(),
            walk_scale,
            "mouse & keyboard config ready"
        );

        let live = LiveStore {
            had_file: loaded_path.is_some(),
            path: loaded_path.unwrap_or_else(default_controls_save_path),
            raw_text,
            entries: custom,
            bindings,
            sens,
            aim_sens,
            invert_y,
            wheel_invert: wheel_inv,
            linear_look,
            scope_zoom,
            keyboard_layout,
            smooth_steering_ms,
            walk_scale,
            soft_trigger_scale,
            wheel_phone_back,
            vehicle_auto_center: auto_center,
            keyboard_driving,
            enabled,
        };
        sync_atomics(&live);
        Mutex::new(live)
    })
}

/// Returns the active bindings snapshot (cached per thread via `CONFIG_REV` so
/// the 8 ms poll never contends on `store()` unless settings were edited).
fn load_config() -> Arc<Bindings> {
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(u64, Arc<Bindings>)>> = const { std::cell::RefCell::new(None) };
    }
    let rev = CONFIG_REV.load(Ordering::Acquire);
    CACHE.with(|cell| {
        if let Some((cached_rev, ref b)) = *cell.borrow()
            && cached_rev == rev
        {
            return Arc::clone(b);
        }
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        let b = Arc::clone(&guard.bindings);
        let cur_rev = CONFIG_REV.load(Ordering::Acquire);
        drop(guard);
        *cell.borrow_mut() = Some((cur_rev, Arc::clone(&b)));
        b
    })
}

fn mutate_store_and_save(
    target: &Mutex<LiveStore>,
    f: impl FnOnce(&mut LiveStore),
    publish: impl FnMut(&Path, &Path) -> std::io::Result<()>,
    publish_atomics: impl FnOnce(&LiveStore),
    publish_prompts: impl FnOnce(&Bindings),
) -> Result<PathBuf, String> {
    let (path, bindings) = {
        let mut guard = target.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = guard.clone();
        f(&mut next);
        next.bindings = Arc::new(build_bindings(&next.entries));
        let previous = guard.had_file.then_some(guard.raw_text.as_str());
        save_checked_with(&next.path, &next.raw_text, previous, publish)
            .map_err(|e| e.to_string())?;
        next.had_file = true;
        let path = next.path.clone();
        let bindings = Arc::clone(&next.bindings);
        *guard = next;
        publish_atomics(&guard);
        (path, bindings)
    };
    publish_prompts(&bindings);
    Ok(path)
}

fn mutate_and_save(f: impl FnOnce(&mut LiveStore)) -> Result<PathBuf, String> {
    mutate_store_and_save(
        store(),
        f,
        |temp, dest| std::fs::rename(temp, dest),
        sync_atomics,
        sync_prompt_bindings,
    )
}

#[allow(dead_code)]
pub(crate) fn controls_path() -> PathBuf {
    store().lock().unwrap_or_else(|e| e.into_inner()).path.clone()
}

#[allow(dead_code)]
pub(crate) fn set_capturing_rebind(capturing: bool) {
    REBIND_CAPTURING.store(capturing, Ordering::Relaxed);
    REBIND_MOUSE_VK.store(0, Ordering::Relaxed);
}

#[allow(dead_code)]
pub(crate) fn take_rebind_mouse_vk() -> Option<u8> {
    match REBIND_MOUSE_VK.swap(0, Ordering::Relaxed) {
        0 => None,
        vk => Some(vk),
    }
}

pub(crate) fn live_enabled() -> bool {
    mnk_enabled()
}

pub(crate) fn set_live_enabled(on: bool) -> Result<PathBuf, String> {
    if controls_mode() == ControlsMode::Pad {
        return Err("fixed by LARP_CONTROLS=pad".to_owned());
    }
    mutate_and_save(|s| {
        s.enabled = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("enabled".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "enabled", &[], val);
    })
}

pub(crate) fn set_sensitivity(sens: f32) -> Result<PathBuf, String> {
    let clamped = sens.clamp(MIN_SENS, MAX_SENS);
    mutate_and_save(|s| {
        s.sens = clamped;
        let val = format!("{clamped:.2}");
        s.entries.insert("sensitivity".to_owned(), val.clone());
        s.entries.remove("mouse_sensitivity");
        s.raw_text = upsert_ini_key(&s.raw_text, "sensitivity", &["mouse_sensitivity"], &val);
    })
}

pub(crate) fn adjust_sensitivity(factor: f32) -> f32 {
    let cur = look_sensitivity();
    let next = (cur * factor).clamp(MIN_SENS, MAX_SENS);
    let _ = set_sensitivity(next);
    next
}

pub(crate) fn set_invert_y(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.invert_y = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("invert_y".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "invert_y", &[], val);
    })
}

pub(crate) fn wheel_invert() -> bool {
    let _ = load_config();
    WHEEL_INVERT.load(Ordering::Relaxed)
}

pub(crate) fn set_wheel_invert(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.wheel_invert = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("wheel_invert".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "wheel_invert", &[], val);
    })
}

fn linear_look_wanted(value: Option<&str>) -> bool {
    value.is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

pub(crate) fn linear_look() -> bool {
    let _ = load_config();
    LINEAR_LOOK.load(Ordering::Relaxed)
}

/// Lock-free camera-thread check (defaults ON until `controls.ini` loads).
pub(crate) fn linear_look_now() -> bool {
    LINEAR_LOOK.load(Ordering::Relaxed)
}

pub(crate) fn set_linear_look(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.linear_look = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("mouse_linear_look".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "mouse_linear_look", &[], val);
    })
}

pub(crate) fn set_vehicle_auto_center_mode(mode: AutoCenterMode) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.vehicle_auto_center = mode;
        let val = mode.ini_value();
        s.entries
            .insert("vehicle_auto_center".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "vehicle_auto_center", &[], val);
    })
}

#[allow(dead_code)]
pub(crate) fn scope_zoom() -> bool {
    let _ = load_config();
    SCOPE_WHEEL_ZOOM.load(Ordering::Relaxed)
}

#[allow(dead_code)]
pub(crate) fn set_scope_zoom(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.scope_zoom = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("scope_zoom".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "scope_zoom", &[], val);
    })
}

pub(crate) fn set_keyboard_layout(layout: KeyboardLayout) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.keyboard_layout = layout;
        let val = layout.as_str();
        s.entries.insert("keyboard_layout".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "keyboard_layout", &[], val);
    })
}

#[allow(dead_code)]
pub(crate) fn smooth_steering_display() -> Option<f32> {
    let _ = load_config();
    smooth_steering_ms()
}

#[allow(dead_code)]
pub(crate) fn set_smooth_steering_setting(ms: Option<f32>) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.smooth_steering_ms = ms;
        let val = match ms {
            None => "off".to_owned(),
            Some(v) => format!("{}", v.round() as u32),
        };
        s.entries.insert("smooth_steering".to_owned(), val.clone());
        s.raw_text = upsert_ini_key(&s.raw_text, "smooth_steering", &[], &val);
    })
}

pub(crate) fn walk_scale() -> f32 {
    let _ = load_config();
    match WALK_SCALE_BITS.load(Ordering::Relaxed) {
        0 => DEFAULT_WALK_SCALE,
        bits => f32::from_bits(bits).clamp(0.1, 0.95),
    }
}

pub(crate) fn soft_trigger_scale() -> f32 {
    let _ = load_config();
    match SOFT_TRIGGER_SCALE_BITS.load(Ordering::Relaxed) {
        0 => DEFAULT_SOFT_TRIGGER_SCALE,
        bits => f32::from_bits(bits),
    }
}

#[allow(dead_code)]
pub(crate) fn set_soft_trigger_scale(scale: f32) -> Result<PathBuf, String> {
    let clamped = scale.clamp(0.05, 0.95);
    mutate_and_save(|s| {
        s.soft_trigger_scale = clamped;
        let val = format!("{clamped:.2}");
        s.entries.insert("soft_trigger_scale".to_owned(), val.clone());
        s.raw_text = upsert_ini_key(&s.raw_text, "soft_trigger_scale", &[], &val);
    })
}

#[allow(dead_code)]
pub(crate) fn format_binding(control_key: &str) -> String {
    let guard = store().lock().unwrap_or_else(|e| e.into_inner());
    let layout = guard.keyboard_layout;
    let Some(meta) = CONTROLS.iter().find(|m| m.key == control_key) else {
        return "(unknown)".to_owned();
    };
    let lookup = std::iter::once(meta.key)
        .chain(meta.aliases.iter().copied())
        .find_map(|k| guard.entries.get(k));
    match lookup {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
                "(unbound)".to_owned()
            } else {
                let names: Vec<String> = trimmed
                    .split(',')
                    .filter_map(|p| parse_vk(p.trim()).map(|vk| display_vk_for_layout(vk, layout)))
                    .collect();
                if names.is_empty() {
                    parse_vk(meta.default_text)
                        .map_or_else(|| meta.default_text.to_owned(), |vk| display_vk_for_layout(vk, layout))
                } else {
                    names.join(", ")
                }
            }
        }
        None => {
            if meta.default_text.eq_ignore_ascii_case("none") {
                "(unbound)".to_owned()
            } else {
                parse_vk(meta.default_text)
                    .map_or_else(|| meta.default_text.to_owned(), |vk| display_vk_for_layout(vk, layout))
            }
        }
    }
}

fn rebound_text(current: &str, name: &str) -> String {
    let mut parts: Vec<String> = current
        .split(',')
        .map(str::trim)
        .filter(|p| {
            !p.is_empty()
                && !p.eq_ignore_ascii_case("none")
                && !p.eq_ignore_ascii_case("unbound")
                && !p.eq_ignore_ascii_case("(unbound)")
        })
        .map(str::to_owned)
        .collect();
    if parts.iter().any(|p| p.eq_ignore_ascii_case(name)) {
        return parts.join(", ");
    }
    if parts.is_empty() {
        name.to_owned()
    } else {
        parts[0] = name.to_owned();
        parts.join(", ")
    }
}

pub(super) fn canonical_rebind_vk(key: &KeyState) -> u8 {
    normalize_rebind_vk(effective_vk(key, keyboard_layout()))
}

#[allow(dead_code)]
pub(crate) fn rebind_control(control_key: &str, raw_vk: u8) -> Result<(String, PathBuf), String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    let vk = normalize_rebind_vk(raw_vk);
    let name = vk_name(vk);
    let mut updated = String::new();
    let path = mutate_and_save(|s| {
        let current = std::iter::once(meta.key)
            .chain(meta.aliases.iter().copied())
            .find_map(|k| s.entries.get(k))
            .map(String::as_str)
            .unwrap_or(meta.default_text);
        let text = rebound_text(current, &name);
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), text.clone());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, &text);
        updated = text;
    })?;
    Ok((updated, path))
}

#[allow(dead_code)]
pub(crate) fn clear_control(control_key: &str) -> Result<PathBuf, String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    mutate_and_save(|s| {
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), "none".to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, "none");
    })
}

fn default_controls_ini_text() -> String {
    let mut lines = vec![
        "# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)".to_owned(),
        "enabled = 1".to_owned(),
        "sensitivity = 1.00".to_owned(),
        "invert_y = 0".to_owned(),
        "wheel_invert = 0".to_owned(),
        "vehicle_auto_center = 1".to_owned(),
    ];
    for m in CONTROLS {
        lines.push(format!("{} = {}", m.key, m.default_text));
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

#[allow(dead_code)]
pub(crate) fn reset_defaults() -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        let mut text = default_controls_ini_text();
        if s.keyboard_driving {
            text = upsert_ini_key(&text, "keyboard_driving", &[], "1");
        }
        s.raw_text = text;
        s.entries = parse_ini_text(&s.raw_text);
        s.sens = 1.0;
        s.aim_sens = DEFAULT_AIM_SENS;
        s.invert_y = false;
        s.wheel_invert = false;
        s.linear_look = true;
        s.scope_zoom = true;
        s.keyboard_layout = KeyboardLayout::Auto;
        s.smooth_steering_ms = None;
        s.walk_scale = DEFAULT_WALK_SCALE;
        s.soft_trigger_scale = DEFAULT_SOFT_TRIGGER_SCALE;
        s.wheel_phone_back = true;
        s.vehicle_auto_center = AutoCenterMode::On;
        s.enabled = controls_mode() != ControlsMode::Pad;
    })
}

#[allow(dead_code)]
pub(crate) fn reset_standard_fps() -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        let mut text = default_controls_ini_text();
        if s.keyboard_driving {
            text = upsert_ini_key(&text, "keyboard_driving", &[], "1");
        }
        text = upsert_ini_key(&text, "crouch", &["ls"], "Shift");
        text = upsert_ini_key(&text, "sprint", &["a"], "Ctrl");
        s.raw_text = text;
        s.entries = parse_ini_text(&s.raw_text);
        s.sens = 1.0;
        s.aim_sens = DEFAULT_AIM_SENS;
        s.invert_y = false;
        s.wheel_invert = false;
        s.linear_look = true;
        s.scope_zoom = true;
        s.keyboard_layout = KeyboardLayout::Auto;
        s.smooth_steering_ms = None;
        s.walk_scale = DEFAULT_WALK_SCALE;
        s.soft_trigger_scale = DEFAULT_SOFT_TRIGGER_SCALE;
        s.wheel_phone_back = true;
        s.vehicle_auto_center = AutoCenterMode::On;
        s.enabled = controls_mode() != ControlsMode::Pad;
    })
}

/// The keys mouse & keyboard binds to each gamepad control (`controls.ini`,
/// or the defaults), first choice first: what the key-cap prompts show
/// (`larp_game::prompts::use_bound_keys`). The right stick's directions are
/// the mouse and are left out, so their prompts keep the stick's picture.
pub fn bound_keys() -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    let cfg = load_config();
    bound_keys_of(&cfg)
}

fn bound_keys_of(cfg: &Bindings) -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    use larp_core::pad::PadControl as C;
    // Virtual keys of the mouse buttons, as `prompts::key_label` names them.
    const VK_LBUTTON: u8 = 0x01;
    const VK_RBUTTON: u8 = 0x02;
    const VK_MBUTTON: u8 = 0x04;
    const VK_XBUTTON1: u8 = 0x05;
    const VK_XBUTTON2: u8 = 0x06;

    // In the order `load_config` binds them, which puts a control's named
    // action (sprint, enter_vehicle, interact, ...) before its extra keys.
    let keys = |bit: u32| -> Vec<u8> {
        let mut found: Vec<u8> = Vec::new();
        for &(vk, bound) in &cfg.buttons {
            if bound == bit && !found.contains(&vk) {
                found.push(vk);
            }
        }
        found
    };
    let then = |mut first: Vec<u8>, more: &[u8]| -> Vec<u8> {
        for &vk in more {
            if vk != 0 && !first.contains(&vk) {
                first.push(vk);
            }
        }
        first
    };
    let one = |vk: u8| if vk != 0 { vec![vk] } else { Vec::new() };
    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || cfg.walk_vks.contains(&vk)
    };
    let then_mouse = |first: Vec<u8>, vk: u8| -> Vec<u8> {
        if mouse_claimed(vk) {
            first
        } else {
            then(first, &[vk])
        }
    };
    vec![
        (C::Menu, keys(MENU)),
        (C::View, keys(VIEW)),
        (C::A, keys(A)),
        (C::B, keys(B)),
        (C::X, keys(X)),
        (C::Y, keys(Y)),
        (C::Up, keys(UP)),
        (C::Down, keys(DOWN)),
        (C::Left, keys(LEFT)),
        (C::Right, keys(RIGHT)),
        (C::LeftShoulder, then_mouse(keys(LEFT_SHOULDER), VK_XBUTTON1)),
        (C::RightShoulder, then_mouse(keys(RIGHT_SHOULDER), VK_XBUTTON2)),
        (C::LeftStick, keys(LEFT_STICK)),
        (C::RightStick, then_mouse(keys(RIGHT_STICK), VK_MBUTTON)),
        // The mouse buttons are the triggers first (`mnk_pad`): aim and shoot.
        (C::LeftTrigger, then(vec![VK_RBUTTON], &[cfg.left_trigger_vk])),
        (C::RightTrigger, then(vec![VK_LBUTTON], &[cfg.right_trigger_vk])),
        (C::LeftStickUp, one(cfg.move_up)),
        (C::LeftStickDown, one(cfg.move_down)),
        (C::LeftStickLeft, one(cfg.move_left)),
        (C::LeftStickRight, one(cfg.move_right)),
    ]
}

pub fn mouse_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

pub(super) fn discard_motion() {
    RAW_MOTION.store(0, Ordering::Relaxed);
    *wheel_queue() = Wheel::EMPTY;
    WHEEL_KEY_ACCUM.store(0, Ordering::Relaxed);
    SCOPE_WHEEL_ACCUM.store(0, Ordering::Relaxed);
    SCOPE_ZOOM.lock().unwrap_or_else(|e| e.into_inner()).reset();
    *DRAG_RS.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *STEER.lock().unwrap_or_else(|e| e.into_inner()) = SteerState::default();
    *ANALOG_TRIM.lock().unwrap_or_else(|e| e.into_inner()) = AnalogTrim::default();
    VEHICLE_MENU_FLICK.lock().unwrap_or_else(|e| e.into_inner()).reset();
    WHEEL_CURSOR.lock().unwrap_or_else(|e| e.into_inner()).reset();
    TAB_WHEEL_WAS_OPEN.store(false, Ordering::Relaxed);
    WHEEL_LMB_SWALLOW.store(false, Ordering::Relaxed);
    crate::mousehook::clear_motion();
    let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
    f.vx = 0.0;
    f.vy = 0.0;
    f.last = None;
    f.last_motion = None;
}

/// Clears latched mouse buttons, radio latch, and accumulated motion while keeping
/// window capture intact (for seamless mixed-input pad hand-off, `#66`).
pub(super) fn clear_latched_state() {
    MOUSE_BUTTONS.store(0, Ordering::Relaxed);
    RADIO_WHEEL_LATCH.store(RadioLatchState::Idle as u8, Ordering::Relaxed);
    discard_motion();
}

/// Clears all latched input and wakes the window thread to release cursor capture
/// when the user turns off M&K in F10 (`#86`).
pub(super) fn clear_latched_input() {
    clear_latched_state();
    #[cfg(windows)]
    if CAPTURED.load(Ordering::Relaxed) {
        let hwnd = RAW_INPUT_HWND.load(Ordering::Relaxed);
        if hwnd != 0 {
            // SAFETY: posting a benign `WM_NULL` wakes `handle_window_message` on the window
            // thread so `set_capture(hwnd, false)` runs on the thread owning `ShowCursor`.
            unsafe {
                windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                    hwnd as windows_sys::Win32::Foundation::HWND,
                    windows_sys::Win32::UI::WindowsAndMessaging::WM_NULL,
                    0,
                    0,
                );
            }
        }
    }
}

/// The look sensitivity (`controls.ini` `sensitivity`, `LARP_MOUSE_SENS`; 1.0 by default),
/// also the direct camera's multiplier (`mousehook`).
pub fn look_sensitivity() -> f32 {
    let _ = load_config();
    f32::from_bits(SENS_BITS.load(Ordering::Relaxed)).max(0.01)
}

/// Optional on-foot right-click aim sensitivity multiplier (`0.10..=1.00`,
/// default `1.0` unless opted in via `aim_sensitivity` or `LARP_AIM_SENS`).
/// Never baked into [`SENS_BITS`], so focus loss cannot distort look speed.
#[allow(dead_code)]
pub(crate) fn aim_sensitivity() -> f32 {
    let _ = load_config();
    aim_gain(Some(f32::from_bits(AIM_SENS_BITS.load(Ordering::Relaxed))))
}

#[allow(dead_code)]
pub(crate) fn set_aim_sensitivity(v: f32) -> Result<PathBuf, String> {
    let clamped = aim_gain(Some(v));
    mutate_and_save(|s| {
        s.aim_sens = clamped;
        let val = format!("{clamped:.2}");
        s.entries.insert("aim_sensitivity".to_owned(), val.clone());
        s.raw_text = upsert_ini_key(&s.raw_text, "aim_sensitivity", &[], &val);
    })
}

/// Vehicle camera auto-center mode (`vehicle_auto_center`, `LARP_VEHICLE_AUTO_CENTER`).
pub fn vehicle_auto_center_mode() -> AutoCenterMode {
    let _ = load_config();
    AutoCenterMode::from_u8(VEHICLE_AUTO_CENTER_MODE.load(Ordering::Relaxed))
}

/// Whether the title's vehicle camera auto-center is enabled (`on` or `auto`).
pub fn vehicle_auto_center() -> bool {
    vehicle_auto_center_mode() != AutoCenterMode::Off
}

/// Whether keyboard driving is asked for (`keyboard_driving`,
/// `LARP_KEYBOARD_DRIVING`; off by default). `crate::vehicle::keyboard_driving`
/// says whether it is on.
pub fn keyboard_driving_wanted() -> bool {
    let _ = load_config();
    KEYBOARD_DRIVING.load(Ordering::Relaxed)
}

/// Whether the mouse's vertical look is inverted (`invert_y`).
pub fn look_invert_y() -> bool {
    let _ = load_config();
    INVERT_Y.load(Ordering::Relaxed)
}

#[cfg(windows)]
static RAW_KB_REGISTERED: AtomicBool = AtomicBool::new(false);
/// Lock-free 256-bit keyboard state bitmap maintained from `WM_INPUT` (`RIM_TYPEKEYBOARD`)
/// so `gameinput::host::keys()` performs 0 `GetAsyncKeyState` Win32 syscalls/sec (`V3-2.9`,
/// down from ~122,000/s at 500 Hz!). Cleared on `WM_KILLFOCUS` / focus loss.
#[cfg(windows)]
static RAW_KB_BITS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(windows)]
pub(super) fn raw_keyboard_active() -> bool {
    RAW_KB_REGISTERED.load(Ordering::Acquire)
}

#[cfg(windows)]
pub(super) fn clear_raw_keyboard() {
    for w in &RAW_KB_BITS {
        w.store(0, Ordering::Relaxed);
    }
}

#[cfg(windows)]
pub(super) fn snapshot_raw_keyboard() -> [u64; 4] {
    [
        RAW_KB_BITS[0].load(Ordering::Acquire),
        RAW_KB_BITS[1].load(Ordering::Acquire),
        RAW_KB_BITS[2].load(Ordering::Acquire),
        RAW_KB_BITS[3].load(Ordering::Acquire),
    ]
}

#[cfg(windows)]
fn register_raw_keyboard(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    if RAW_KB_REGISTERED.load(Ordering::Acquire) {
        return;
    }
    let rid = RAWINPUTDEVICE {
        usUsagePage: 0x01, // HID_USAGE_PAGE_GENERIC
        usUsage: 0x06,     // HID_USAGE_GENERIC_KEYBOARD
        dwFlags: 0,
        hwndTarget: hwnd,
    };
    let ok = unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) };
    if ok != 0 {
        RAW_KB_REGISTERED.store(true, Ordering::Release);
        tracing::info!("keyboard: Raw Input (RIM_TYPEKEYBOARD) registered for zero-syscall 500 Hz polling");
    }
}

#[cfg(windows)]
fn handle_raw_keyboard_event(vkey: u16, make_code: u16, flags: u16) {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VSC_TO_VK_EX, MapVirtualKeyW};
    const RI_KEY_BREAK: u16 = 0x01;
    const RI_KEY_E0: u16 = 0x02;
    if vkey == 0xFF || vkey == 0 || vkey > 0xFE {
        return;
    }
    let vk: u8 = match vkey as u8 {
        0x10 => {
            let mapped = unsafe { MapVirtualKeyW(u32::from(make_code), MAPVK_VSC_TO_VK_EX) } as u8;
            if mapped == 0xA0 || mapped == 0xA1 { mapped } else { 0xA0 }
        }
        0x11 => if (flags & RI_KEY_E0) != 0 { 0xA3 } else { 0xA2 },
        0x12 => if (flags & RI_KEY_E0) != 0 { 0xA5 } else { 0xA4 },
        other => other,
    };
    let word = usize::from(vk >> 6);
    let bit = 1u64 << (vk & 63);
    if (flags & RI_KEY_BREAK) != 0 {
        RAW_KB_BITS[word].fetch_and(!bit, Ordering::Release);
    } else {
        RAW_KB_BITS[word].fetch_or(bit, Ordering::Release);
    }
}

#[cfg(windows)]
pub fn register_raw_mouse(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    RAW_INPUT_HWND.store(hwnd as usize, Ordering::Relaxed);
    super::rawthread::note_game_window(hwnd);
    register_raw_keyboard(hwnd);
    if !mnk_enabled() || REGISTERED.swap(true, Ordering::Relaxed) {
        return;
    }
    let _ = load_config();
    if super::rawthread::take_over() {
        return;
    }
    let rid = RAWINPUTDEVICE {
        usUsagePage: 0x01, // HID_USAGE_PAGE_GENERIC
        usUsage: 0x02,     // HID_USAGE_GENERIC_MOUSE
        dwFlags: 0,
        hwndTarget: hwnd,
    };
    let ok = unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) };
    if ok == 0 {
        tracing::warn!("mouse: RegisterRawInputDevices failed");
    } else {
        tracing::info!("mouse: Raw Input registered for KB+M camera control");
    }
}

#[cfg(windows)]
fn handle_relative_motion(dx: i32, dy: i32) {
    add_raw_motion(dx, dy);
    if dx != 0 || dy != 0 {
        // Split camera-aim device from prompt-switch device (`FN2-INP.1`, `02-larpcity 27ca307b2`):
        // 1-count micro-shakes never cancel controller vehicle auto-center or steal prompts,
        // deliberate motion (>= 4 counts / 250 ms) flips camera control immediately, and only
        // sweeps (>= 48 counts / 250 ms) switch button prompts to KB+M.
        let now = Instant::now();
        let class = {
            let mut cam = CAMERA_MOTION.lock().unwrap_or_else(|e| e.into_inner());
            let mut prm = PROMPT_MOTION.lock().unwrap_or_else(|e| e.into_inner());
            classify_mouse_motion(&mut cam, &mut prm, dx, dy, now)
        };
        match class {
            MouseMotionClass::None => {}
            MouseMotionClass::MicroShake => {
                super::note_vehicle_micro_shake_ignored();
            }
            MouseMotionClass::CameraOnly => {
                super::note_camera_motion();
                crate::vehicle::note_mouse_motion();
            }
            MouseMotionClass::CameraAndPrompt => {
                super::note_kb_mouse();
                crate::vehicle::note_mouse_motion();
            }
        }
    }
    // Feed `larp-native` raw motion when active (for minigames, phone touch, steering, wheels).
    crate::native::add_motion(dx, dy);
    // The direct camera's share (LARP_MOUSE_CAMERA=direct; nothing otherwise).
    if !RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed) {
        crate::mousehook::add_motion(dx, dy);
    }
}

/// Called from `rawthread` (`LARP_MOUSE_THREAD=1`) when our window is in front.
#[cfg(windows)]
pub(super) fn thread_motion(dx: i32, dy: i32) {
    if !mnk_enabled()
        || !CAPTURED.load(Ordering::Relaxed)
        || crate::settings::is_open()
        || MAP_RELEASED.load(Ordering::Relaxed)
    {
        return;
    }
    let hint_fresh = {
        let last = LAST_MAP_POLL_US.load(Ordering::Acquire);
        last != 0 && super::now().saturating_sub(last) <= MAP_HINT_MAX_AGE_US
    };
    let on_map = if hint_fresh && !MAP_OPEN_HINT.load(Ordering::Relaxed) {
        false
    } else {
        crate::mapmouse::is_map_active()
    };
    if on_map {
        return;
    }
    handle_relative_motion(dx, dy);
}

#[cfg(windows)]
pub fn set_capture(hwnd: windows_sys::Win32::Foundation::HWND, capture: bool) {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClientRect, ShowCursor};
    let prev = CAPTURED.swap(capture, Ordering::Relaxed);
    if prev == capture {
        return;
    }
    unsafe {
        if capture {
            let mut rc = RECT::default();
            if GetClientRect(hwnd, &mut rc) != 0 {
                let mut tl = windows_sys::Win32::Foundation::POINT { x: rc.left, y: rc.top };
                let mut br = windows_sys::Win32::Foundation::POINT { x: rc.right, y: rc.bottom };
                ClientToScreen(hwnd, &mut tl);
                ClientToScreen(hwnd, &mut br);
                let clip = RECT { left: tl.x, top: tl.y, right: br.x, bottom: br.y };
                ClipCursor(&clip);
            }
            while ShowCursor(0) >= 0 {}
            FOCUS_RELEASED.store(false, Ordering::Relaxed);
            tracing::debug!("mouse: captured for camera look");
        } else {
            ClipCursor(std::ptr::null());
            while ShowCursor(1) < 0 {}
            MOUSE_BUTTONS.store(0, Ordering::Relaxed);
            RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
            discard_motion();
            tracing::debug!("mouse: released");
        }
    }
}

/// Tracks whether `menumouse` is currently holding `UiMode::Map` RMB orbit/tilt state.
static MAP_TURN_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Converts a `menumouse::Turn` (heading delta degrees + tilt `-1..=1`, down positive)
/// into GameInput right-stick deflection `(rx, ry)` clearing the map's ~0.24 deadzone.
fn map_turn_to_stick(turn: super::menumouse::Turn) -> (f32, f32) {
    let rx = if turn.degrees.is_finite() && turn.degrees.abs() > 1e-4 {
        let norm = (-turn.degrees / 8.0).clamp(-1.0, 1.0);
        norm.signum() * (0.28 + 0.72 * norm.abs())
    } else {
        0.0
    };
    let ry = if turn.tilt.is_finite() && turn.tilt != 0.0 {
        (-turn.tilt).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (rx, ry)
}

/// World-map mouse routing (`30-port-gellhorn fc1aacad`): only genuine mouse
/// input (raw input motion, button press/release, or wheel) releases cursor
/// capture on the world map, so a controller player opening the map never sees
/// a stray Windows cursor from a synthetic `WM_MOUSEMOVE`.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapRoute {
    let_go: bool,
    to_map: bool,
}

#[cfg(windows)]
fn map_route(message: u32) -> MapRoute {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let let_go =
        message == wm::WM_INPUT || (wm::WM_LBUTTONDOWN..=wm::WM_MOUSEHWHEEL).contains(&message);
    let to_map = matches!(
        message,
        wm::WM_MOUSEMOVE
            | wm::WM_LBUTTONDOWN
            | wm::WM_LBUTTONUP
            | wm::WM_RBUTTONDOWN
            | wm::WM_RBUTTONUP
            | wm::WM_MBUTTONDOWN
            | wm::WM_MBUTTONUP
            | wm::WM_XBUTTONDOWN
            | wm::WM_MOUSEWHEEL
    );
    MapRoute { let_go, to_map }
}

/// Polled from `gameinput::State::poll` (`#6492`, `02-larpcity c1d5eb4d`):
/// nudges the foreground game window with `WM_NULL` to recapture the cursor
/// after the world map, F10 menu, or focus loss closes — without requiring a
/// mouse move that a controller player never makes.
#[cfg(windows)]
pub(super) fn retake_after_release() {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, PostMessageW, WM_NULL};
    let hwnd = RAW_INPUT_HWND.load(Ordering::Relaxed);
    if hwnd == 0 || !mnk_enabled() {
        return;
    }
    if crate::settings::is_open() {
        let _ = MENU_CAPTURE.compare_exchange(
            MENU_CAP_F10_PENDING,
            MENU_CAP_RESTORE,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        return;
    }
    let pending = MAP_RELEASED.load(Ordering::Relaxed)
        || MENU_CAPTURE.load(Ordering::Relaxed) == MENU_CAP_RESTORE
        || FOCUS_RELEASED.load(Ordering::Relaxed);
    if !pending || crate::mapmouse::is_map_active() {
        return;
    }
    // SAFETY: comparing foreground HWND address only; posting WM_NULL is a no-op nudge.
    unsafe {
        if GetForegroundWindow() as usize == hwnd {
            PostMessageW(hwnd as windows_sys::Win32::Foundation::HWND, WM_NULL, 0, 0);
        }
    }
}

#[cfg(windows)]
fn note_focus_release() {
    if CAPTURED.load(Ordering::Relaxed)
        || MAP_RELEASED.load(Ordering::Relaxed)
        || MENU_CAPTURE.load(Ordering::Relaxed) != MENU_CAP_IDLE
    {
        FOCUS_RELEASED.store(true, Ordering::Relaxed);
    }
}

#[cfg(windows)]
pub fn handle_window_message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEKEYBOARD,
        RIM_TYPEMOUSE,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    // Focus-scoped Chinese IME bypass runs before `!mnk_enabled()` so pad users
    // on Chinese Windows also get direct English input while focused (`W14E-1`).
    if super::english_input::handle(hwnd, message, wparam) {
        return true;
    }

    // Record the Win32 extended-key bit (Numpad vs Enter / nav cluster, `02-larpcity de8a18c8`).
    super::host::keyboard_message(message, wparam, lparam);

    // V3-2.9: Always register & process Raw Input keyboard packets + focus loss
    // BEFORE `mnk_enabled()` / `CAPTURED` checks so `gameinput::host::keys()` runs
    // lock-free with zero `GetAsyncKeyState` syscalls even when KB+M look is off.
    if !RAW_KB_REGISTERED.load(Ordering::Relaxed) {
        register_raw_keyboard(hwnd);
    }
    if message == wm::WM_KILLFOCUS || (message == wm::WM_ACTIVATE && (wparam & 0xFFFF) == 0) {
        clear_raw_keyboard();
    } else if message == wm::WM_INPUT {
        let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
        let mut size = size_of::<RAWINPUT>() as u32;
        let got = unsafe {
            GetRawInputData(
                lparam as HRAWINPUT,
                RID_INPUT,
                raw.as_mut_ptr().cast(),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            )
        };
        if got != u32::MAX {
            let raw = unsafe { raw.assume_init() };
            if raw.header.dwType == RIM_TYPEKEYBOARD as u32 {
                let kb = unsafe { raw.data.keyboard };
                handle_raw_keyboard_event(kb.VKey, kb.MakeCode, kb.Flags);
                return false;
            }
            if raw.header.dwType == RIM_TYPEMOUSE as u32 {
                if mnk_enabled() {
                    RAW_INPUT_HWND.store(hwnd as usize, Ordering::Relaxed);
                    if !REGISTERED.load(Ordering::Relaxed) {
                        register_raw_mouse(hwnd);
                    }
                    let hint_fresh = {
                        let last = LAST_MAP_POLL_US.load(Ordering::Acquire);
                        last != 0 && super::now().saturating_sub(last) <= MAP_HINT_MAX_AGE_US
                    };
                    let on_map = if CAPTURED.load(Ordering::Relaxed)
                        && !MAP_RELEASED.load(Ordering::Relaxed)
                        && hint_fresh
                        && !MAP_OPEN_HINT.load(Ordering::Relaxed)
                    {
                        false
                    } else {
                        crate::mapmouse::is_map_active()
                    };
                    if on_map {
                        let m = unsafe { raw.data.mouse };
                        let moved = (m.usFlags & 1) == 0 && (m.lLastX != 0 || m.lLastY != 0);
                        if moved && CAPTURED.load(Ordering::Relaxed) {
                            set_capture(hwnd, false);
                            MAP_RELEASED.store(true, Ordering::Relaxed);
                        }
                    } else if (MAP_RELEASED.load(Ordering::Relaxed)
                        || MENU_CAPTURE.load(Ordering::Relaxed) == MENU_CAP_RESTORE)
                        && !crate::settings::is_open()
                    {
                        MAP_RELEASED.store(false, Ordering::Relaxed);
                        MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
                        FOCUS_RELEASED.store(false, Ordering::Relaxed);
                        set_capture(hwnd, true);
                    } else if !REBIND_CAPTURING.load(Ordering::Relaxed)
                        && MENU_RELEASED.load(Ordering::Relaxed)
                        && super::menumouse::current_mode() != super::menumouse::UiMode::Menu
                        && !crate::settings::is_open()
                    {
                        MENU_RELEASED.store(false, Ordering::Relaxed);
                        set_capture(hwnd, true);
                    }
                    if CAPTURED.load(Ordering::Relaxed) {
                        let m = unsafe { raw.data.mouse };
                        if (m.usFlags & 1) == 0 {
                            handle_relative_motion(m.lLastX, m.lLastY);
                        }
                    }
                }
                return false;
            }
        }
    }

    if !mnk_enabled() {
        if CAPTURED.load(Ordering::Relaxed) {
            FOCUS_RELEASED.store(false, Ordering::Relaxed);
            MAP_RELEASED.store(false, Ordering::Relaxed);
            MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
            set_capture(hwnd, false);
        }
        return false;
    }
    RAW_INPUT_HWND.store(hwnd as usize, Ordering::Relaxed);
    if super::pad_cursor::handle(hwnd, message, wparam, lparam) {
        return true;
    }
    // Forward messages to the Berry Espresso `F2` native-controls panel when active.
    if (crate::native::enabled() || crate::native::phone_only())
        && crate::settings::panel::window_message(hwnd, message, wparam, lparam).is_some()
    {
        if CAPTURED.load(Ordering::Relaxed) && crate::settings::panel::is_open() {
            set_capture(hwnd, false);
        }
        return true;
    }
    if !REGISTERED.load(Ordering::Relaxed) {
        register_raw_mouse(hwnd);
    }

    let menu_open = crate::settings::is_open();
    // `18-larpcity-neo 91193f48`: a short F10 tap can release before the 8 ms poll
    // opens the menu; promote F10_PENDING -> RESTORE on F10 key-up as well.
    let f10_up = matches!(message, wm::WM_SYSKEYUP | wm::WM_KEYUP) && wparam == 0x79;
    if menu_open && CAPTURED.load(Ordering::Relaxed) {
        set_capture(hwnd, false);
        MENU_CAPTURE.store(MENU_CAP_RESTORE, Ordering::Relaxed);
    } else if (menu_open || f10_up)
        && MENU_CAPTURE.load(Ordering::Relaxed) == MENU_CAP_F10_PENDING
    {
        MENU_CAPTURE.store(MENU_CAP_RESTORE, Ordering::Relaxed);
    }

    // Fast path for high-rate captured `WM_INPUT` packets: skip `mapmouse::is_map_active()`
    // when the 8 ms poll recently confirmed the map is closed.
    let hint_fresh = {
        let last = LAST_MAP_POLL_US.load(Ordering::Acquire);
        last != 0 && super::now().saturating_sub(last) <= MAP_HINT_MAX_AGE_US
    };
    let map_generation = if message == wm::WM_INPUT
        && CAPTURED.load(Ordering::Relaxed)
        && !MAP_RELEASED.load(Ordering::Relaxed)
        && hint_fresh
        && !MAP_OPEN_HINT.load(Ordering::Relaxed)
    {
        None
    } else {
        crate::mapmouse::active_input_generation()
    };
    if let Some(generation) = map_generation {
        // `30-port-gellhorn fc1aacad`: release cursor only on genuine mouse input,
        // never on synthetic WM_MOUSEMOVE while still captured (pad stays cursorless).
        let route = map_route(message);
        if route.let_go && CAPTURED.load(Ordering::Relaxed) {
            set_capture(hwnd, false);
            MAP_RELEASED.store(true, Ordering::Relaxed);
        }
        if route.to_map {
            if !CAPTURED.load(Ordering::Relaxed) {
                // Track RMB drag-to-turn/tilt via `menumouse` (`109-jf b5f1497`) on the
                // non-native `mouse::pad()` path so a right-drag orbits/tilts the map while
                // a non-drag right-click still emits `B` on release. When `larp-native` is
                // active, leave RMB directly to `mapmouse` so back-clicks are never swallowed.
                let mut skip_mapmouse = false;
                if !crate::native::enabled() {
                    MAP_TURN_ACTIVE.store(true, Ordering::Relaxed);
                    if matches!(message, wm::WM_RBUTTONDOWN | wm::WM_RBUTTONUP) {
                        skip_mapmouse = super::menumouse::window_message(
                            super::menumouse::UiMode::Map,
                            hwnd,
                            message,
                            wparam,
                            lparam,
                        );
                    } else if message == wm::WM_MOUSEMOVE {
                        let _ = super::menumouse::window_message(
                            super::menumouse::UiMode::Map,
                            hwnd,
                            message,
                            wparam,
                            lparam,
                        );
                        skip_mapmouse = (wparam & 0x0002) != 0;
                    }
                }
                if !skip_mapmouse {
                    crate::mapmouse::on_message(generation, hwnd, message, wparam, lparam);
                }
            }
            return false;
        }
    } else if (MAP_RELEASED.load(Ordering::Relaxed)
        || MENU_CAPTURE.load(Ordering::Relaxed) == MENU_CAP_RESTORE
        || (FOCUS_RELEASED.load(Ordering::Relaxed)
            && unsafe { wm::GetForegroundWindow() } == hwnd))
        && matches!(message, wm::WM_MOUSEMOVE | wm::WM_INPUT | wm::WM_NULL)
        && !menu_open
    {
        MAP_RELEASED.store(false, Ordering::Relaxed);
        MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
        FOCUS_RELEASED.store(false, Ordering::Relaxed);
        set_capture(hwnd, true);
    }

    // Non-map UI menu mouse (`01-vodka` `menumouse`): click/wheel navigation on pause/shop/frontend
    // menus, strictly excluded from world map (`crate::mapmouse`) and F10 menu.
    if map_generation.is_none() && !REBIND_CAPTURING.load(Ordering::Relaxed) {
        if MAP_TURN_ACTIVE.load(Ordering::Relaxed) && MAP_TURN_ACTIVE.swap(false, Ordering::Relaxed) {
            let _ = super::menumouse::window_message(
                super::menumouse::UiMode::None,
                std::ptr::null_mut(),
                0,
                0,
                0,
            );
        }
        let ui_mode = super::menumouse::current_mode();
        if ui_mode == super::menumouse::UiMode::Menu {
            if CAPTURED.load(Ordering::Relaxed) {
                set_capture(hwnd, false);
                MENU_RELEASED.store(true, Ordering::Relaxed);
            }
            if matches!(
                message,
                wm::WM_MOUSEMOVE
                    | wm::WM_LBUTTONDOWN
                    | wm::WM_LBUTTONUP
                    | wm::WM_RBUTTONDOWN
                    | wm::WM_RBUTTONUP
                    | wm::WM_MBUTTONDOWN
                    | wm::WM_MBUTTONUP
                    | wm::WM_XBUTTONDOWN
                    | wm::WM_XBUTTONUP
                    | wm::WM_MOUSEWHEEL
            ) && super::menumouse::window_message(ui_mode, hwnd, message, wparam, lparam)
            {
                return false;
            }
        } else if MENU_RELEASED.load(Ordering::Relaxed)
            && matches!(message, wm::WM_MOUSEMOVE | wm::WM_INPUT)
            && !crate::settings::is_open()
        {
            MENU_RELEASED.store(false, Ordering::Relaxed);
            super::menumouse::forget_lists();
            set_capture(hwnd, true);
        }
    }

    match message {
        wm::WM_KILLFOCUS => {
            note_focus_release();
            MAP_RELEASED.store(false, Ordering::Relaxed);
            MENU_RELEASED.store(false, Ordering::Relaxed);
            MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
            crate::mapmouse::on_focus_lost();
            set_capture(hwnd, false);
            false
        }
        wm::WM_ACTIVATE => {
            if (wparam & 0xFFFF) == 0 {
                note_focus_release();
                MAP_RELEASED.store(false, Ordering::Relaxed);
                MENU_RELEASED.store(false, Ordering::Relaxed);
                MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
                crate::mapmouse::on_focus_lost();
                set_capture(hwnd, false);
            } else {
                if super::rawthread::owns() {
                    let _ = super::rawthread::take_over();
                }
                if CAPTURED.load(Ordering::Relaxed) {
                    // Re-apply ClipCursor after Alt-Tab return (#1890).
                    apply_clip_rect(hwnd);
                }
            }
            false
        }
        wm::WM_SETFOCUS => {
            if CAPTURED.load(Ordering::Relaxed) {
                apply_clip_rect(hwnd);
            }
            false
        }
        wm::WM_LBUTTONDOWN => {
            if crate::settings::is_open() || REBIND_CAPTURING.load(Ordering::Relaxed) {
                return false;
            }
            if !CAPTURED.load(Ordering::Relaxed) && super::maps_keys() {
                set_capture(hwnd, true);
                return true;
            }
            button_down(MB_LEFT);
            false
        }
        wm::WM_LBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_LEFT, Ordering::Relaxed);
            false
        }
        wm::WM_RBUTTONDOWN => {
            button_down(MB_RIGHT);
            false
        }
        wm::WM_RBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_RIGHT, Ordering::Relaxed);
            false
        }
        wm::WM_MBUTTONDOWN => {
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                REBIND_MOUSE_VK.store(0x04, Ordering::Relaxed);
                return true;
            }
            button_down(MB_MIDDLE);
            false
        }
        wm::WM_MBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_MIDDLE, Ordering::Relaxed);
            false
        }
        wm::WM_XBUTTONDOWN => {
            let hi = (wparam >> 16) as u16;
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                if hi == 1 {
                    REBIND_MOUSE_VK.store(0x05, Ordering::Relaxed);
                    return true;
                } else if hi == 2 {
                    REBIND_MOUSE_VK.store(0x06, Ordering::Relaxed);
                    return true;
                }
            }
            if hi == 1 {
                button_down(MB_X1);
            } else if hi == 2 {
                button_down(MB_X2);
            }
            false
        }
        wm::WM_XBUTTONUP => {
            let hi = (wparam >> 16) as u16;
            if hi == 1 {
                MOUSE_BUTTONS.fetch_and(!MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_and(!MB_X2, Ordering::Relaxed);
            }
            false
        }
        wm::WM_MOUSEWHEEL => {
            let delta = ((wparam >> 16) as u16) as i16;
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                if delta > 0 {
                    REBIND_MOUSE_VK.store(KEY_WHEEL_UP, Ordering::Relaxed);
                    return true;
                } else if delta < 0 {
                    REBIND_MOUSE_VK.store(KEY_WHEEL_DOWN, Ordering::Relaxed);
                    return true;
                }
            }
            if CAPTURED.load(Ordering::Relaxed) && delta != 0 {
                crate::native::add_wheel(i32::from(delta));
                WHEEL_KEY_ACCUM.fetch_add(i32::from(delta), Ordering::Relaxed);
                let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
                    -i32::from(delta)
                } else {
                    i32::from(delta)
                };
                wheel_queue().push(signed);
                SCOPE_WHEEL_ACCUM.fetch_add(signed, Ordering::Relaxed);
                super::note_kb_mouse();
            }
            false
        }
        wm::WM_SYSKEYDOWN | wm::WM_KEYDOWN => {
            // F10 releases mouse capture cleanly (ignoring auto-repeat, `18-larpcity-neo 91193f48`);
            // F5 toggles force on-foot mode, F6 toggles cursor capture, F8 cycles vehicle camera
            // auto-center when hooked, and '[' / ']' adjust look sensitivity live.
            let is_repeat = (lparam & (1 << 30)) != 0;
            if wparam == usize::from(super::menu_key_vk()) {
                if !is_repeat && CAPTURED.load(Ordering::Relaxed) && !menu_open {
                    set_capture(hwnd, false);
                    MENU_CAPTURE.store(MENU_CAP_F10_PENDING, Ordering::Relaxed);
                }
            } else if message == wm::WM_KEYDOWN
                && !is_repeat
                && !menu_open
                && !REBIND_CAPTURING.load(Ordering::Relaxed)
            {
                if wparam == 0x74 /* VK_F5 */ {
                    let next = !FORCE_ON_FOOT_MODE.fetch_xor(true, Ordering::SeqCst);
                    tracing::info!(active = next, "mouse: force on-foot mode toggled (F5)");
                    return true;
                } else if wparam == 0x75 /* VK_F6 */ {
                    let next = !CAPTURED.load(Ordering::Relaxed);
                    set_capture(hwnd, next);
                    return true;
                } else if wparam == 0x77 /* VK_F8 */
                    && crate::vehicle::auto_center_hook_active()
                {
                    let next = crate::vehicle::cycle_auto_center();
                    let _ = set_vehicle_auto_center_mode(next);
                    return true;
                } else if CAPTURED.load(Ordering::Relaxed) {
                    if wparam == 0xDB /* '[' */ {
                        let next = adjust_sensitivity(1.0 / 1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity decreased");
                        return true;
                    } else if wparam == 0xDD /* ']' */ {
                        let next = adjust_sensitivity(1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity increased");
                        return true;
                    }
                }
            }
            false
        }
        wm::WM_INPUT => {
            if !CAPTURED.load(Ordering::Relaxed) {
                return false;
            }
            let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
            let mut size = size_of::<RAWINPUT>() as u32;
            let got = unsafe {
                GetRawInputData(
                    lparam as HRAWINPUT,
                    RID_INPUT,
                    raw.as_mut_ptr().cast(),
                    &mut size,
                    size_of::<RAWINPUTHEADER>() as u32,
                )
            };
            if got != u32::MAX {
                let raw = unsafe { raw.assume_init() };
                if raw.header.dwType == RIM_TYPEMOUSE as u32 {
                    let m = unsafe { raw.data.mouse };
                    if (m.usFlags & 1) == 0 {
                        // Relative motion
                        handle_relative_motion(m.lLastX, m.lLastY);
                    }
                }
            }
            false
        }
        _ => false,
    }
}

struct LookFilter {
    vx: f32,
    vy: f32,
    last: Option<Instant>,
    last_motion: Option<Instant>,
}

static LOOK_FILTER: Mutex<LookFilter> = Mutex::new(LookFilter {
    vx: 0.0,
    vy: 0.0,
    last: None,
    last_motion: None,
});

/// Converts raw mouse counts into a responsive right-stick vector using Darner's
/// velocity-filtered radial deadzone-clear curve (`0.24 + 0.76 * len.min(1.0)`).
/// Clearing the game's ~0.24 right-stick deadzone radially preserves exact aim
/// direction while keeping slow and fast mouse sweeps responsive (Issues #11, #30).
fn smooth_mouse_stick(dx: f32, dy: f32, sens: f32, invert_y: bool) -> (f32, f32) {
    let now = Instant::now();
    let (vx, vy) = {
        let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
        let dt = f
            .last
            .replace(now)
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(0.004)
            .clamp(0.001, 0.05);
        if dx != 0.0 || dy != 0.0 {
            f.last_motion = Some(now);
        }
        // Smooth exponential velocity decay (~20 ms tau) without an abrupt 40 ms
        // hard-zero cutoff so slow/careful analog stick turning (e.g. safe dial
        // minigames) decays cleanly instead of snapping (`14-minixs`).
        let weight = 1.0 - (-dt / 0.020).exp();
        // Scale so `sensitivity = 1.0` maps ~800 counts/sec to full stick deflection
        // (responsive PC-like feel; scales linearly with `sensitivity` in controls.ini).
        let scale = sens * 0.00125 / dt;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        let target_x = dx * scale;
        let target_y = dy * y_sign * scale;
        f.vx += weight * (target_x - f.vx);
        f.vy += weight * (target_y - f.vy);
        if dx == 0.0
            && dy == 0.0
            && f.last_motion
                .is_none_or(|t| now.duration_since(t).as_millis() >= 180)
            && f.vx.hypot(f.vy) < 0.015
        {
            f.vx = 0.0;
            f.vy = 0.0;
            return (0.0, 0.0);
        }
        (f.vx, f.vy)
    };

    let length = vx.hypot(vy);
    if length <= 0.001 {
        return (0.0, 0.0);
    }
    // Darner radial deadzone clear (0.24 floor, linear to 1.0) preserving exact angle
    // and clamping radially onto the unit circle (`hypot <= 1.0`).
    let mag = (0.24 + 0.76 * length.min(1.0)).min(1.0);
    let gain = mag / length;
    (vx * gain, vy * gain)
}

fn bound_vk_held(keys: &[KeyState], mb: u32, vk: u8) -> bool {
    match vk {
        0x01 => mb & MB_LEFT != 0,
        0x02 => mb & MB_RIGHT != 0,
        0x04 => mb & MB_MIDDLE != 0,
        0x05 => mb & MB_X1 != 0,
        0x06 => mb & MB_X2 != 0,
        KEY_WHEEL_UP => mb & MB_WHEEL_UP != 0,
        KEY_WHEEL_DOWN => mb & MB_WHEEL_DOWN != 0,
        _ => key_held(keys, vk),
    }
}

/// Whether `vk` names a mouse button (Mouse1..Mouse5) or wheel action, not a keyboard key.
fn is_mouse_vk(vk: u8) -> bool {
    matches!(vk, 0x01 | 0x02 | 0x04 | 0x05 | 0x06 | KEY_WHEEL_UP | KEY_WHEEL_DOWN)
}

fn keyboard_right_stick(cfg: &Bindings, keys: &[KeyState], mb: u32) -> (f32, f32) {
    let axis = |vks: &[u8]| -> f32 {
        if vks.iter().any(|&vk| bound_vk_held(keys, mb, vk)) { 1.0 } else { 0.0 }
    };
    normalize_unit_circle(
        axis(&cfg.right_stick_right) - axis(&cfg.right_stick_left),
        axis(&cfg.right_stick_up) - axis(&cfg.right_stick_down),
    )
}

/// `F5` temporarily overrides `keyboard_driving` back to on-foot bindings
/// (useful in scripted vehicle seats where the game expects normal prompts).
static FORCE_ON_FOOT_MODE: AtomicBool = AtomicBool::new(false);

fn normalize_unit_circle(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len > 1.0 { (x / len, y / len) } else { (x, y) }
}

fn is_lean_key(vk: u8) -> bool {
    matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3)
}

fn lean_side(vk: u8) -> u8 {
    match vk {
        0x10 | 0xA0 | 0xA1 => 0x10,
        _ => 0x11,
    }
}

/// `#6034`: Whether the phone is likely open at the wheel on a bike/boat so a
/// lean key bound to `B` closes the phone instead of leaning.
const WHEEL_PHONE_IDLE: Duration = Duration::from_secs(8);
const WHEEL_PHONE_BACK_GRACE: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, Default)]
struct WheelPhone {
    up_was_held: bool,
    last_input: Option<Instant>,
    last_back: Option<Instant>,
}

impl WheelPhone {
    fn step(
        &mut self,
        now: Instant,
        at_wheel: bool,
        up_held: bool,
        phone_input: bool,
        back_held: bool,
    ) -> bool {
        if !at_wheel {
            *self = Self::default();
            return false;
        }
        let mut open = self
            .last_input
            .is_some_and(|t| now.duration_since(t) < WHEEL_PHONE_IDLE)
            || self
                .last_back
                .is_some_and(|t| now.duration_since(t) < WHEEL_PHONE_BACK_GRACE);
        if up_held && !self.up_was_held {
            self.last_input = Some(now);
            self.last_back = None;
            open = true;
        }
        self.up_was_held = up_held;
        if open {
            if back_held {
                self.last_input = None;
                self.last_back = Some(now);
            } else if phone_input {
                self.last_back = None;
                self.last_input = Some(now);
            }
        }
        let open = self
            .last_input
            .is_some_and(|t| now.duration_since(t) < WHEEL_PHONE_IDLE)
            || self
                .last_back
                .is_some_and(|t| now.duration_since(t) < WHEEL_PHONE_BACK_GRACE);
        if !open {
            self.last_input = None;
            self.last_back = None;
        }
        open
    }
}

static WHEEL_PHONE: Mutex<WheelPhone> = Mutex::new(WheelPhone {
    up_was_held: false,
    last_input: None,
    last_back: None,
});

fn wheel_phone_back_held(cfg: &Bindings, keys: &[KeyState]) -> bool {
    let is_b = |side: u8| {
        cfg.buttons
            .iter()
            .any(|&(vk, bit)| bit == B && is_lean_key(vk) && lean_side(vk) == side)
    };
    (is_b(0x10) && key_held(keys, 0x10)) || (is_b(0x11) && key_held(keys, 0x11))
}

fn phone_input_held(cfg: &Bindings, keys: &[KeyState], mb: u32) -> bool {
    cfg.buttons.iter().any(|&(vk, bit)| {
        bit & (UP | DOWN | LEFT | RIGHT | A | B) != 0
            && vk != cfg.handbrake_vk
            && bound_vk_held(keys, mb, vk)
    })
}

fn apply_wheel_phone_back(
    cfg: &Bindings,
    keys: &[KeyState],
    phone_open: bool,
    buttons: &mut u32,
    left_y: &mut f32,
) {
    if !phone_open {
        return;
    }
    let is_b = |side: u8| {
        cfg.buttons
            .iter()
            .any(|&(vk, bit)| bit == B && is_lean_key(vk) && lean_side(vk) == side)
    };
    let (shift_b, ctrl_b) = (is_b(0x10), is_b(0x11));
    let (shift, ctrl) = (key_held(keys, 0x10), key_held(keys, 0x11));
    if (shift_b && shift) || (ctrl_b && ctrl) {
        *buttons |= B;
    }
    let lean = |held: bool, is_b: bool| if held && !is_b { 1.0 } else { 0.0 };
    *left_y = lean(shift, shift_b) - lean(ctrl, ctrl_b);
}

/// `#4329` First-order exponential steering filter for keyboard driving.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct SteerState {
    raw: f32,
    last_us: u64,
}

static STEER: Mutex<SteerState> = Mutex::new(SteerState { raw: 0.0, last_us: 0 });

fn parse_smooth_steering_ms(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => None,
        "1" | "on" | "true" | "yes" => Some(DEFAULT_STEERING_RAMP_MS),
        _ => trimmed
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.clamp(MIN_STEERING_RAMP_MS, MAX_STEERING_RAMP_MS)),
    }
}

fn smooth_steering_ms() -> Option<f32> {
    match SMOOTH_STEERING_MS_BITS.load(Ordering::Acquire) {
        0 => None,
        bits => Some(f32::from_bits(bits)),
    }
}

fn set_smooth_steering_ms(ms: Option<f32>) {
    let mut s = STEER.lock().unwrap_or_else(|e| e.into_inner());
    SMOOTH_STEERING_MS_BITS.store(ms.map_or(0, f32::to_bits), Ordering::Release);
    if ms.is_none() {
        *s = SteerState::default();
    }
}

fn step_smooth_steering(state: &mut SteerState, target: f32, now_us: u64, ramp_ms: f32) -> f32 {
    let target = target.clamp(-1.0, 1.0);
    let dt_s = if state.last_us == 0 || now_us.saturating_sub(state.last_us) > STEER_GAP_RESET_US {
        state.raw = 0.0;
        if target == 0.0 { 0.0 } else { STEER_FIRST_TICK_S }
    } else {
        (now_us.saturating_sub(state.last_us) as f32) * 1e-6
    };
    state.last_us = now_us;

    if dt_s > 0.0 {
        let base_tau_s = (ramp_ms.clamp(MIN_STEERING_RAMP_MS, MAX_STEERING_RAMP_MS)) * 1e-3;
        let tau_s = if target == 0.0 {
            base_tau_s * STEER_RELEASE_SCALE
        } else {
            base_tau_s
        };
        let alpha = 1.0 - (-dt_s / tau_s).exp();
        state.raw = (state.raw + (target - state.raw) * alpha).clamp(-1.0, 1.0);
        if target == 0.0 && state.raw.abs() < STEER_REST {
            state.raw = 0.0;
        }
    }

    let mag = state.raw.abs();
    if mag < STEER_REST {
        0.0
    } else {
        state.raw.signum() * (DRAG_DEAD_ZONE + (1.0 - DRAG_DEAD_ZONE) * mag.min(1.0))
    }
}

/// Shortens the left stick to `scale` (preserving direction) while walking
/// (`02-larpcity`, `01-vodka`, `12-funk-larp`, GPL-3.0-or-later).
fn apply_walk_stick(held: bool, scale: f32, left_x: &mut f32, left_y: &mut f32) {
    if !held {
        return;
    }
    let len = left_x.hypot(*left_y);
    if len <= 0.001 {
        return;
    }
    let s = scale.clamp(0.1, 0.95);
    *left_x = *left_x / len * s;
    *left_y = *left_y / len * s;
}

/// `#5553`: Scales active LT/RT while `soft_trigger` is held (e.g. vault cracking).
fn apply_soft_trigger(held: bool, scale: f32, left_trigger: &mut f32, right_trigger: &mut f32) {
    if !held {
        return;
    }
    let s = scale.clamp(0.05, 0.95);
    *left_trigger *= s;
    *right_trigger *= s;
}

/// Independent analog LT/RT ramp state (`U` / `O`, `01-vodka` `AnalogTriggers`).
#[derive(Default)]
struct AnalogTrim {
    pressure: [Option<f32>; 2],
    last: Option<Instant>,
}

impl AnalogTrim {
    fn step(&mut self, now: Instant, held: [bool; 2]) -> [f32; 2] {
        let dt = self
            .last
            .replace(now)
            .map_or(0.0, |t| now.duration_since(t).as_secs_f32().min(0.1));
        let mut out = [0.0f32; 2];
        for i in 0..2 {
            if held[i] {
                let p = match self.pressure[i] {
                    None => 0.5,
                    Some(cur) => (cur + dt / 0.8).clamp(0.0, 1.0),
                };
                self.pressure[i] = Some(p);
                out[i] = p;
            } else {
                self.pressure[i] = None;
            }
        }
        out
    }
}

static ANALOG_TRIM: Mutex<AnalogTrim> = Mutex::new(AnalogTrim {
    pressure: [None; 2],
    last: None,
});

/// Held-position right-stick mouse pointing for `LARP_NATIVE_MINIGAME_POINTING=1` (`14-minixs`).
static DRAG_RS: Mutex<Option<(f32, f32)>> = Mutex::new(None);

fn drag_step(pos: (f32, f32), dx: f32, dy: f32, range: f32, invert_y: bool) -> (f32, f32) {
    let y_sign = if invert_y { 1.0 } else { -1.0 };
    normalize_unit_circle(pos.0 + dx / range, pos.1 + dy * y_sign / range)
}

fn drag_output(pos: (f32, f32)) -> (f32, f32) {
    let len = pos.0.hypot(pos.1);
    if len <= 0.02 {
        return (0.0, 0.0);
    }
    let mag = (DRAG_DEAD_ZONE + (1.0 - DRAG_DEAD_ZONE) * len.min(1.0)).min(1.0);
    let gain = mag / len;
    (pos.0 * gain, pos.1 * gain)
}

fn any_bound_vk_held(keys: &[KeyState], mb: u32, vks: &[u8]) -> bool {
    vks.iter().copied().any(|vk| bound_vk_held(keys, mb, vk))
}

fn lb_key_held(cfg: &Bindings, keys: &[KeyState], mb: u32) -> bool {
    cfg.buttons
        .iter()
        .any(|&(vk, bit)| bit == LEFT_SHOULDER && bound_vk_held(keys, mb, vk))
}

/// Whether a key bound to D-pad Right is held: on a pad that opens the character switch.
fn switch_key_held(cfg: &Bindings, keys: &[KeyState], mb: u32) -> bool {
    cfg.buttons
        .iter()
        .any(|&(vk, bit)| bit == RIGHT && bound_vk_held(keys, mb, vk))
}

/// Whether keyboard driving overrides stay active (outside pause/shop menus, `#6718`).
fn driving_active(
    keyboard_driving: bool,
    seat: Seat,
    hud_menu: crate::mousehook::HudMenuState,
) -> bool {
    keyboard_driving
        && !hud_menu.blocks_vehicle_overrides()
        && matches!(seat, Seat::Driver | Seat::BikeDriver | Seat::BoatDriver)
}

/// Whether dedicated `Seat::AircraftPilot` flight overrides stay active (`PEG-20`).
fn flying_active(
    keyboard_flight: bool,
    seat: Seat,
    hud_menu: crate::mousehook::HudMenuState,
) -> bool {
    keyboard_flight && !hud_menu.blocks_vehicle_overrides() && seat == Seat::AircraftPilot
}

/// Virtual cursor clipped to the active title window bounds while the `Tab`
/// radial weapon/radio wheel is open (`PEG-18`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct WheelCursor {
    active: bool,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

impl WheelCursor {
    const fn new() -> Self {
        Self {
            active: false,
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
    }

    /// Centers on wheel open (or window resize), clips strictly to `[0, w] × [0, h]`,
    /// and returns normalized right-stick vector `[-1, 1]²` (mouse up -> `+ry`).
    fn update(&mut self, open: bool, width: i32, height: i32, dx: f32, dy: f32) -> (f32, f32) {
        if !open {
            self.active = false;
            return (0.0, 0.0);
        }
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        if !self.active || (self.width - w).abs() > 0.5 || (self.height - h).abs() > 0.5 {
            self.active = true;
            self.width = w;
            self.height = h;
            self.x = w * 0.5;
            self.y = h * 0.5;
        }
        self.x = (self.x + dx).clamp(0.0, self.width);
        self.y = (self.y + dy).clamp(0.0, self.height);

        let radius = (self.width.min(self.height) * 0.30).max(1.0);
        let nx = (self.x - self.width * 0.5) / radius;
        let ny = -(self.y - self.height * 0.5) / radius;
        let len = nx.hypot(ny);
        if len < 0.08 {
            (0.0, 0.0)
        } else if len > 1.0 {
            (nx / len, ny / len)
        } else {
            (nx, ny)
        }
    }

    #[cfg(test)]
    fn pos(&self) -> (f32, f32) {
        (self.x, self.y)
    }
}

static WHEEL_CURSOR: Mutex<WheelCursor> = Mutex::new(WheelCursor::new());
static TAB_WHEEL_WAS_OPEN: AtomicBool = AtomicBool::new(false);
static WHEEL_LMB_SWALLOW: AtomicBool = AtomicBool::new(false);

fn active_window_client_size() -> (i32, i32) {
    #[cfg(windows)]
    {
        let hwnd = RAW_INPUT_HWND.load(Ordering::Relaxed);
        if hwnd != 0 {
            let mut rc = windows_sys::Win32::Foundation::RECT::default();
            // SAFETY: plain Win32 client rect query on our window handle.
            if unsafe {
                windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect(
                    hwnd as windows_sys::Win32::Foundation::HWND,
                    &mut rc,
                )
            } != 0
                && rc.right > rc.left
                && rc.bottom > rc.top
            {
                return (rc.right - rc.left, rc.bottom - rc.top);
            }
        }
    }
    (1280, 720)
}

const fn is_tab_radial_wheel_active(
    wheel_open: bool,
    veh_menu: bool,
    map_open: bool,
    menu_blocked: bool,
) -> bool {
    wheel_open && !veh_menu && !map_open && !menu_blocked
}

/// Applies `Tab` radial weapon/radio wheel button translations (`PEG-18`):
/// `LMB -> A` without firing (`RT = 0`), `R -> RB`, `Q -> LEFT`, `E -> RIGHT`.
fn apply_tab_wheel_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    buttons: &mut u32,
    right_trigger: &mut f32,
    lmb_swallow: &mut bool,
) {
    if (mb & MB_LEFT) != 0 {
        *buttons |= A;
        *right_trigger = 0.0;
        *lmb_swallow = true;
    }
    let r_held = key_held(keys, b'R');
    if r_held {
        let other_b_held = cfg
            .buttons
            .iter()
            .any(|&(vk, bit)| bit == B && vk != b'R' && bound_vk_held(keys, mb, vk));
        if !other_b_held {
            *buttons &= !B;
        }
        *buttons |= RIGHT_SHOULDER;
    }
    if key_held(keys, b'Q') {
        let other_rb_held = r_held
            || (mb & MB_X2) != 0
            || cfg.buttons.iter().any(|&(vk, bit)| {
                bit == RIGHT_SHOULDER && vk != b'Q' && bound_vk_held(keys, mb, vk)
            });
        if !other_rb_held {
            *buttons &= !RIGHT_SHOULDER;
        }
        *buttons |= LEFT;
    }
    if key_held(keys, b'E') {
        *buttons |= RIGHT;
    }
}

/// True only on foot while unarmed (`WEAPON_UNARMED`) and holding `RMB` (`PEG-19`).
fn unarmed_lock_on_active(
    seat: Seat,
    is_unarmed: Option<bool>,
    rmb_held: bool,
    ui_or_wheel: bool,
    captured: bool,
) -> bool {
    captured && !ui_or_wheel && seat == Seat::None && is_unarmed == Some(true) && rmb_held
}

/// Maps `E`/`F`/`R`/`Q`/`G`/`H` to distinct non-colliding context interaction
/// buttons while `RMB` unarmed pedestrian lock-on is active (`PEG-19`).
fn apply_unarmed_lock_on_buttons(keys: &[KeyState], buttons: &mut u32) {
    const MAP: &[(u8, u32)] = &[
        (b'E', RIGHT),
        (b'F', Y),
        (b'R', B),
        (b'Q', RIGHT_SHOULDER),
        (b'G', LEFT),
        (b'H', X),
    ];
    for &(vk, bit) in MAP {
        if key_held(keys, vk) {
            *buttons |= bit;
        }
    }
}

fn lmb_rebound_for_flight(cfg: &Bindings) -> bool {
    const LMB: u8 = 0x01;
    cfg.flight.uses_vk(LMB)
        || cfg.left_trigger_vk == LMB
        || cfg.right_trigger_vk == LMB
        || cfg.buttons.iter().any(|&(vk, _)| vk == LMB)
}

/// Applies dedicated remappable `Seat::AircraftPilot` flight bindings without
/// colliding with ground vehicle driving overrides (`PEG-20`).
#[allow(clippy::too_many_arguments)]
fn apply_flight_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    wheel_open: bool,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_x: &mut f32,
    left_y: &mut f32,
) {
    if wheel_open {
        return;
    }
    let f = &cfg.flight;
    let axis = |vks: &[u8]| -> f32 {
        if any_bound_vk_held(keys, mb, vks) {
            1.0
        } else {
            0.0
        }
    };
    let bound = |vk: u8| -> f32 {
        if vk != 0 && bound_vk_held(keys, mb, vk) {
            1.0
        } else {
            0.0
        }
    };

    // Clear button bits triggered solely by flight-claimed keys so e.g. `Space`
    // fires aircraft weapons (`A`) without also cycling weapons (`X`).
    let flight_vks: Vec<u8> = f.all_vks().collect();
    let kept_buttons = cfg
        .buttons
        .iter()
        .filter(|&&(vk, _)| !flight_vks.contains(&vk) && bound_vk_held(keys, mb, vk))
        .fold(0u32, |all, &(_, bit)| all | bit);
    let mut non_flight_mask = kept_buttons;
    if cfg.focus_vks.iter().copied().any(|vk| bound_vk_held(keys, mb, vk)) {
        non_flight_mask |= LEFT_STICK | RIGHT_STICK;
    }
    if (mb & MB_MIDDLE) != 0 && !cfg.buttons.iter().any(|&(k, _)| k == 0x04) {
        non_flight_mask |= RIGHT_STICK;
    }
    if (mb & MB_X1) != 0 && !cfg.buttons.iter().any(|&(k, _)| k == 0x05) && !flight_vks.contains(&0x05) {
        non_flight_mask |= LEFT_SHOULDER;
    }
    if (mb & MB_X2) != 0 && !cfg.buttons.iter().any(|&(k, _)| k == 0x06) && !flight_vks.contains(&0x06) {
        non_flight_mask |= RIGHT_SHOULDER;
    }
    *buttons = non_flight_mask;

    if any_bound_vk_held(keys, mb, &f.yaw_left) {
        *buttons |= LEFT_SHOULDER;
    }
    if any_bound_vk_held(keys, mb, &f.yaw_right) {
        *buttons |= RIGHT_SHOULDER;
    }
    if any_bound_vk_held(keys, mb, &f.gear) {
        *buttons |= LEFT_STICK;
    }
    if any_bound_vk_held(keys, mb, &f.weapon) || ((mb & MB_LEFT) != 0 && !lmb_rebound_for_flight(cfg)) {
        *buttons |= A;
    }

    let lt_fallback = if cfg.left_trigger_vk != 0 && !flight_vks.contains(&cfg.left_trigger_vk) {
        bound(cfg.left_trigger_vk)
    } else {
        0.0
    };
    let rt_fallback = if !is_mouse_vk(cfg.right_trigger_vk)
        && cfg.right_trigger_vk != 0
        && !flight_vks.contains(&cfg.right_trigger_vk)
    {
        bound(cfg.right_trigger_vk)
    } else {
        0.0
    };
    *left_trigger = axis(&f.throttle_down).max(lt_fallback);
    *right_trigger = axis(&f.throttle_up).max(rt_fallback);
    *left_x = axis(&f.roll_right) - axis(&f.roll_left);
    *left_y = axis(&f.pitch_down) - axis(&f.pitch_up);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapTogglePhase {
    Idle,
    OpenPulseMenu { start_us: u64 },
    WaitPauseMenu { start_us: u64 },
    OpenConfirmMap { start_us: u64 },
    ClosePulseMenu { start_us: u64 },
}

/// 1-tap `M` direct world-map toggle state machine (`PEG-21`).
#[derive(Clone, Copy, Debug)]
struct MapToggleMacro {
    prev_key: bool,
    phase: MapTogglePhase,
}

impl MapToggleMacro {
    const PULSE_US: u64 = 60_000;
    const SETTLE_US: u64 = 80_000;
    const TIMEOUT_US: u64 = 1_500_000;

    const fn new() -> Self {
        Self {
            prev_key: false,
            phase: MapTogglePhase::Idle,
        }
    }

    /// Advances the macro and returns `(emitted_buttons, kb_return_guard)`.
    fn step(
        &mut self,
        now_us: u64,
        key_held: bool,
        map_open: bool,
        menu_or_paused: bool,
        phone_open: bool,
        text_input_active: bool,
    ) -> (u32, bool) {
        let rising = key_held && !self.prev_key;
        self.prev_key = key_held;

        if text_input_active || phone_open {
            self.phase = MapTogglePhase::Idle;
            return (0, false);
        }

        if rising && self.phase == MapTogglePhase::Idle {
            if crate::mapmouse::can_toggle_world_map(
                map_open,
                menu_or_paused,
                phone_open,
                text_input_active,
            ) {
                self.phase = if map_open {
                    MapTogglePhase::ClosePulseMenu { start_us: now_us }
                } else {
                    MapTogglePhase::OpenPulseMenu { start_us: now_us }
                };
            }
        }

        match self.phase {
            MapTogglePhase::Idle => (0, false),
            MapTogglePhase::OpenPulseMenu { start_us } => {
                if map_open {
                    self.phase = MapTogglePhase::Idle;
                    (0, false)
                } else if now_us.saturating_sub(start_us) < Self::PULSE_US {
                    (MENU, false)
                } else {
                    self.phase = MapTogglePhase::WaitPauseMenu { start_us: now_us };
                    (0, false)
                }
            }
            MapTogglePhase::WaitPauseMenu { start_us } => {
                if map_open {
                    self.phase = MapTogglePhase::Idle;
                    (0, false)
                } else if now_us.saturating_sub(start_us) >= Self::TIMEOUT_US {
                    self.phase = MapTogglePhase::Idle;
                    (0, false)
                } else if menu_or_paused && now_us.saturating_sub(start_us) >= Self::SETTLE_US {
                    self.phase = MapTogglePhase::OpenConfirmMap { start_us: now_us };
                    (A, false)
                } else {
                    (0, false)
                }
            }
            MapTogglePhase::OpenConfirmMap { start_us } => {
                if map_open || now_us.saturating_sub(start_us) >= Self::PULSE_US {
                    self.phase = MapTogglePhase::Idle;
                    (0, false)
                } else {
                    (A, false)
                }
            }
            MapTogglePhase::ClosePulseMenu { start_us } => {
                if !map_open {
                    self.phase = MapTogglePhase::Idle;
                    (0, false)
                } else if now_us.saturating_sub(start_us) < Self::PULSE_US {
                    (MENU, true)
                } else if now_us.saturating_sub(start_us) < Self::PULSE_US + Self::SETTLE_US {
                    (0, true)
                } else {
                    self.phase = MapTogglePhase::Idle;
                    (0, false)
                }
            }
        }
    }
}

static MAP_TOGGLE: Mutex<MapToggleMacro> = Mutex::new(MapToggleMacro::new());

static LAST_PROMPT_CONFIG_REV: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_PROMPT_CTX: AtomicU8 = AtomicU8::new(u8::MAX);

fn lock_on_bound_keys(cfg: &Bindings) -> larp_game::prompts::BoundKeyMap {
    use larp_core::pad::PadControl as C;
    let mut map = bound_keys_of(cfg);
    let overrides = [
        (C::Right, vec![b'E']),
        (C::Y, vec![b'F']),
        (C::B, vec![b'R']),
        (C::RightShoulder, vec![b'Q']),
        (C::Left, vec![b'G']),
        (C::X, vec![b'H']),
    ];
    for (ctrl, keys) in overrides {
        if let Some(entry) = map.iter_mut().find(|(c, _)| *c == ctrl) {
            entry.1 = keys;
        } else {
            map.push((ctrl, keys));
        }
    }
    map
}

fn flight_bound_keys(cfg: &Bindings) -> larp_game::prompts::BoundKeyMap {
    use larp_core::pad::PadControl as C;
    let f = &cfg.flight;
    let mut map = bound_keys_of(cfg);
    let overrides = [
        (C::RightTrigger, f.throttle_up.clone()),
        (C::LeftTrigger, f.throttle_down.clone()),
        (C::LeftShoulder, f.yaw_left.clone()),
        (C::RightShoulder, f.yaw_right.clone()),
        (C::LeftStickUp, f.pitch_down.clone()),
        (C::LeftStickDown, f.pitch_up.clone()),
        (C::LeftStickLeft, f.roll_left.clone()),
        (C::LeftStickRight, f.roll_right.clone()),
        (C::LeftStick, f.gear.clone()),
        (C::A, f.weapon.clone()),
    ];
    for (ctrl, keys) in overrides {
        if let Some(entry) = map.iter_mut().find(|(c, _)| *c == ctrl) {
            entry.1 = keys;
        } else {
            map.push((ctrl, keys));
        }
    }
    map
}

fn wheel_bound_keys(cfg: &Bindings) -> larp_game::prompts::BoundKeyMap {
    use larp_core::pad::PadControl as C;
    let mut map = bound_keys_of(cfg);
    let overrides = [
        (C::A, vec![0x01]),
        (C::RightShoulder, vec![b'R']),
        (C::Left, vec![b'Q', KEY_WHEEL_UP]),
        (C::Right, vec![b'E', KEY_WHEEL_DOWN]),
    ];
    for (ctrl, keys) in overrides {
        if let Some(entry) = map.iter_mut().find(|(c, _)| *c == ctrl) {
            entry.1 = keys;
        } else {
            map.push((ctrl, keys));
        }
    }
    map
}

/// Pushes updated PC bindings for all 6 prompt contexts and notifies the live
/// Scaleform hook so `keys_rev` rebuilds with 8-frame delayed `Release` (`PEG-16`).
fn sync_prompt_bindings(cfg: &Bindings) {
    use larp_game::prompts::{self, PromptContext};
    let config_rev = CONFIG_REV.load(Ordering::Acquire);
    let _ = prompts::update_bound_keys(bound_keys_of(cfg));
    let _ = prompts::update_context_bound_keys(PromptContext::LockOn, lock_on_bound_keys(cfg));
    let _ = prompts::update_context_bound_keys(PromptContext::Aircraft, flight_bound_keys(cfg));
    let rev = prompts::update_context_bound_keys(PromptContext::Wheel, wheel_bound_keys(cfg));
    LAST_PROMPT_CONFIG_REV.store(config_rev, Ordering::Release);
    #[cfg(windows)]
    larp_game::prompts::hook::notify_keys_rev(rev);
    #[cfg(not(windows))]
    let _ = rev;
}

fn sync_live_prompt_context(cfg: &Bindings, ctx: larp_game::prompts::PromptContext) {
    let config_rev = CONFIG_REV.load(Ordering::Acquire);
    if LAST_PROMPT_CONFIG_REV.load(Ordering::Acquire) != config_rev {
        sync_prompt_bindings(cfg);
    }
    let raw = ctx as u8;
    if LAST_PROMPT_CTX.swap(raw, Ordering::AcqRel) != raw {
        #[cfg(windows)]
        larp_game::prompts::hook::set_context(ctx);
        #[cfg(not(windows))]
        let _ = ctx;
    }
}

/// Tracks whether the current hold of the driving radio key (`Q`) started before
/// `LB` (`Tab`) or the character switch (`D-pad Right`), so `Q -> Tab` keeps D-pad
/// Left latched to step stations (`#6718`), while `Tab -> Q` or `Right -> Q` yields
/// to `Q`'s regular binding (`RB` next panel / next character, `02-larpcity 487bfaff4`).
fn advance_radio_latch(
    state: &mut RadioLatchState,
    driving: bool,
    radio_held: bool,
    lb_held: bool,
) -> bool {
    if !radio_held {
        *state = RadioLatchState::Idle;
        return false;
    }
    if !driving {
        *state = RadioLatchState::TabFirst;
        return false;
    }
    if *state == RadioLatchState::Idle {
        *state = if lb_held {
            RadioLatchState::TabFirst
        } else {
            RadioLatchState::Radio
        };
    }
    *state == RadioLatchState::Radio
}

/// `27-cnf-kittygasm ee95dcd`: while the equipment wheel is open in a vehicle,
/// yield radio routing (`LEFT`) on `radio_vks` (`Q`) back to the key's normal
/// shoulder binding (`RB`) unless another D-pad Left key is independently held.
fn wheel_radio_buttons(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    wheel_open: bool,
    driving: bool,
    radio_latched: bool,
    buttons: u32,
) -> u32 {
    if !wheel_open || !driving || radio_latched {
        return buttons;
    }
    if !any_bound_vk_held(keys, mb, &cfg.radio_vks) {
        return buttons;
    }
    let regular = cfg
        .buttons
        .iter()
        .filter(|&&(vk, _)| cfg.radio_vks.contains(&vk) && bound_vk_held(keys, mb, vk))
        .fold(0u32, |all, &(_, bit)| all | bit);
    let other_left_held = cfg
        .buttons
        .iter()
        .any(|&(vk, bit)| bit == LEFT && !cfg.radio_vks.contains(&vk) && bound_vk_held(keys, mb, vk));
    let vehicle_left = if other_left_held { LEFT } else { 0 };
    (buttons & !LEFT) | vehicle_left | regular
}

#[cfg(test)]
fn eval_buttons(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    seat: Seat,
    driving: bool,
    cinematic: bool,
    direct_active: bool,
) -> u32 {
    eval_buttons_latched(cfg, keys, mb, seat, driving, cinematic, false, false, direct_active)
}

/// `W12E-5a` (`46-ravana 440c559d` + `c49e1d65`): vehicle radio & vehicle menu
/// flick-based right-stick navigation and shoulder-button station stepping
/// (`RAVANA_VEHICLE_MENU`, default ON; `0`/`off`/`false`/`no` keeps stock wheel
/// pointer & triggers). Strictly distinguishes `Q` / D-pad-Left vehicle/radio
/// menu from `Tab` / `LB` 360-degree car weapon & item wheel.
const FLICK_COUNTS: f32 = 140.0;
const FLICK_PUSH_US: u64 = 120_000;
const FLICK_REST_US: u64 = 150_000;
const FLICK_FORGET_US: u64 = 250_000;

fn parse_vehicle_menu_env(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|w| v.eq_ignore_ascii_case(w))
    })
}

fn ravana_vehicle_menu_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_vehicle_menu_env(std::env::var("RAVANA_VEHICLE_MENU").ok().as_deref()))
}

#[derive(Debug, Clone, Copy, Default)]
struct VehicleMenuFlick {
    gathered: (f32, f32),
    gathered_at: u64,
    pushing: Option<((f32, f32), u64)>,
    resting_until: u64,
}

impl VehicleMenuFlick {
    fn reset(&mut self) {
        *self = Self::default();
    }

    /// Takes raw `(dx, dy)` (right and down) at `now_us`; returns right-stick `(rx, ry)`.
    fn step(&mut self, dx: f32, dy: f32, now_us: u64) -> (f32, f32) {
        if let Some((stick, started)) = self.pushing {
            if now_us < started.saturating_add(FLICK_PUSH_US) {
                return stick;
            }
            self.pushing = None;
            self.resting_until = started.saturating_add(FLICK_PUSH_US + FLICK_REST_US);
            self.gathered = (0.0, 0.0);
        }
        if now_us < self.resting_until {
            self.gathered = (0.0, 0.0);
            return (0.0, 0.0);
        }
        if self.gathered != (0.0, 0.0) && now_us.saturating_sub(self.gathered_at) > FLICK_FORGET_US {
            self.gathered = (0.0, 0.0);
        }
        if dx != 0.0 || dy != 0.0 {
            self.gathered.0 += dx;
            self.gathered.1 -= dy; // mouse up (-dy) -> stick up (+ry)
            self.gathered_at = now_us;
        }
        let (gx, gy) = self.gathered;
        if gx.hypot(gy) >= FLICK_COUNTS {
            let stick = if gx.abs() >= gy.abs() {
                (gx.signum(), 0.0)
            } else {
                (0.0, gy.signum())
            };
            self.gathered = (0.0, 0.0);
            self.pushing = Some((stick, now_us));
            return stick;
        }
        (0.0, 0.0)
    }
}

static VEHICLE_MENU_FLICK: Mutex<VehicleMenuFlick> = Mutex::new(VehicleMenuFlick {
    gathered: (0.0, 0.0),
    gathered_at: 0,
    pushing: None,
    resting_until: 0,
});

/// True ONLY for the car/bike/boat radio & vehicle menu (`Q` or D-pad Left while
/// `wheel_open`), leaving `Tab`/`LB` 360-degree weapon/item wheel, aircraft, and
/// on-foot wheels untouched (`46-ravana c49e1d65`).
fn vehicle_menu_active(
    enabled: bool,
    seat: Seat,
    wheel_open: bool,
    radio_latched: bool,
    dpad_left_held: bool,
    lb_held: bool,
) -> bool {
    enabled
        && wheel_open
        && matches!(
            seat,
            Seat::Driver | Seat::BikeDriver | Seat::BoatDriver | Seat::Passenger
        )
        && (radio_latched || dpad_left_held)
        && !lb_held
}

/// Applies one scroll-wheel notch on the vehicle radio menu (`LEFT_SHOULDER` up,
/// `RIGHT_SHOULDER` down) without releasing held triggers (`46-ravana 440c559d`).
fn apply_vehicle_menu_scroll(wheel: i32, buttons: &mut u32) {
    if wheel > 0 {
        *buttons |= LEFT_SHOULDER;
    } else if wheel < 0 {
        *buttons |= RIGHT_SHOULDER;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_buttons_latched(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    seat: Seat,
    driving: bool,
    cinematic: bool,
    ui_or_wheel: bool,
    radio_latched: bool,
    direct_active: bool,
) -> u32 {
    let in_vehicle = driving && !lb_key_held(cfg, keys, mb);
    // The character switch (D-pad Right held) also uses RB for "next", so Q yields
    // back to RB there while horn and headlights stay active (`02-larpcity 487bfaff4`).
    let radio_active = (in_vehicle && !switch_key_held(cfg, keys, mb)) || (driving && radio_latched);
    // `29a3a33`: Only bikes and boats use Shift/Ctrl to lean (`lean_active`), so
    // Shift/Ctrl keep their normal bindings inside cars (`Seat::Driver`). Similarly,
    // Space acts as Xbox A handbrake on cars and bikes, while boats keep Space on its
    // on-foot bind, and `#114` yields handbrake/lean while a UI or radial wheel is open.
    let lean_active = driving && matches!(seat, Seat::BikeDriver | Seat::BoatDriver) && !cinematic && !ui_or_wheel;
    let handbrake_active = driving
        && matches!(seat, Seat::Driver | Seat::BikeDriver)
        && !cinematic
        && !ui_or_wheel
        && cfg.handbrake_vk != 0;
    let moving = bound_vk_held(keys, mb, cfg.move_up)
        || bound_vk_held(keys, mb, cfg.move_down)
        || bound_vk_held(keys, mb, cfg.move_left)
        || bound_vk_held(keys, mb, cfg.move_right);
    let mut deferred_shift_ls = false;
    let mut buttons = cfg
        .buttons
        .iter()
        .filter(|&&(vk, _)| {
            !(lean_active && is_lean_key(vk))
                && !(handbrake_active && vk == cfg.handbrake_vk)
                && !(in_vehicle
                    && (cfg.horn_vks.contains(&vk)
                        || cfg.headlights_vks.contains(&vk)
                        || cfg.nitrous_vks.contains(&vk)))
                && !(radio_active && cfg.radio_vks.contains(&vk))
                && bound_vk_held(keys, mb, vk)
        })
        .fold(0u32, |all, &(vk, bit)| {
            if !driving && seat != Seat::AircraftPilot && bit == LEFT_STICK && is_shift_vk(vk) && !moving {
                deferred_shift_ls = true;
                all
            } else {
                all | bit
            }
        });
    buttons = resolve_stick_chord(buttons, deferred_shift_ls);
    if in_vehicle {
        if any_bound_vk_held(keys, mb, &cfg.horn_vks)
            || any_bound_vk_held(keys, mb, &cfg.nitrous_vks)
        {
            buttons |= LEFT_STICK;
        }
        if any_bound_vk_held(keys, mb, &cfg.headlights_vks) {
            buttons |= cfg.pad_layout.headlights_button();
        }
    }
    if radio_active && any_bound_vk_held(keys, mb, &cfg.radio_vks) {
        buttons |= LEFT;
    }
    if handbrake_active && bound_vk_held(keys, mb, cfg.handbrake_vk) {
        buttons |= A;
    }

    if cfg.focus_vks.iter().copied().any(|vk| bound_vk_held(keys, mb, vk)) {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }

    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || (handbrake_active && cfg.handbrake_vk == vk)
            || (in_vehicle
                && (cfg.horn_vks.contains(&vk)
                    || cfg.headlights_vks.contains(&vk)
                    || cfg.nitrous_vks.contains(&vk)))
            || (radio_active && cfg.radio_vks.contains(&vk))
            || (direct_active && cfg.right_stick_mouse_vk == vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || cfg.right_stick_up.contains(&vk)
            || cfg.right_stick_down.contains(&vk)
            || cfg.right_stick_left.contains(&vk)
            || cfg.right_stick_right.contains(&vk)
            || cfg.walk_vks.contains(&vk)
            || cfg.soft_trigger_vks.contains(&vk)
    };
    if mb & MB_MIDDLE != 0 && !mouse_claimed(0x04) {
        buttons |= RIGHT_STICK;
    }
    if mb & MB_X1 != 0 && !mouse_claimed(0x05) {
        buttons |= LEFT_SHOULDER;
    }
    if mb & MB_X2 != 0 && !mouse_claimed(0x06) {
        buttons |= RIGHT_SHOULDER;
    }
    buttons
}

fn apply_driving_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    seat: Seat,
    radial_wheel_active: bool,
    cinematic: bool,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_y: &mut f32,
) {
    let on = |vk: u8| -> f32 {
        if key_held(keys, vk) {
            1.0
        } else {
            0.0
        }
    };
    let bound = |vk: u8| -> f32 {
        if vk != 0 && bound_vk_held(keys, mb, vk) {
            1.0
        } else {
            0.0
        }
    };
    let pedal = |override_vks: Option<&[u8]>, fallback_vk: u8| -> f32 {
        match override_vks {
            Some(vks) => if any_bound_vk_held(keys, mb, vks) { 1.0 } else { 0.0 },
            None => bound(fallback_vk),
        }
    };
    let brake = pedal(cfg.vehicle_brake.as_deref(), cfg.move_down);
    let gas = pedal(cfg.vehicle_throttle.as_deref(), cfg.move_up);
    // Move up / down (or `#77` pedal aliases) are gas / brake; Shift / Ctrl lean ONLY on
    // bikes/boats (`29a3a33`), `#5524` preserves LMB/RMB triggers while the driving radial
    // wheel is open, and `12-funk-larp a625258` reads mouse-rebound triggers and yields
    // LMB -> RB whenever LMB is explicitly bound at the wheel.
    if cinematic {
        *left_trigger = (*left_trigger).max(brake);
        *right_trigger = (*right_trigger).max(gas);
    } else if !radial_wheel_active {
        *left_trigger = bound(cfg.left_trigger_vk).max(brake);
        *right_trigger = bound(cfg.right_trigger_vk).max(gas);
        if (mb & MB_LEFT) != 0 && !lmb_rebound_at_the_wheel(cfg) {
            *buttons |= RIGHT_SHOULDER;
        }
    }
    if matches!(seat, Seat::BikeDriver | Seat::BoatDriver) && !cinematic {
        *left_y = on(0x10) - on(0x11);
    } else {
        *left_y = 0.0;
    }
}

/// Whether LMB is explicitly bound to an action active while driving, so it
/// does not also fire the hardcoded `MB_LEFT -> RIGHT_SHOULDER` drive-by bind.
fn lmb_rebound_at_the_wheel(cfg: &Bindings) -> bool {
    const LMB: u8 = 0x01;
    cfg.left_trigger_vk == LMB
        || cfg.right_trigger_vk == LMB
        || cfg.handbrake_vk == LMB
        || cfg.move_up == LMB
        || cfg.move_down == LMB
        || cfg.vehicle_throttle.as_deref().is_some_and(|v| v.contains(&LMB))
        || cfg.vehicle_brake.as_deref().is_some_and(|v| v.contains(&LMB))
        || cfg.buttons.iter().any(|&(vk, _)| vk == LMB)
}

/// Guards against `Alt+Enter` fullscreen toggles leaking a held `Enter` press
/// into gameplay confirm/`A` until `Enter` is released once (`02-larpcity`, `NS3-6.1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AltEnterEnterGuard {
    latched: bool,
}

impl AltEnterEnterGuard {
    fn step(&mut self, alt_down: bool, enter_down: bool) -> bool {
        if !enter_down {
            self.latched = false;
            return false;
        }
        if alt_down {
            self.latched = true;
        }
        self.latched
    }
}

/// Requires sustained stick deflection (`> 0.65`) or deliberate step movement
/// (`> 0.12`) across 3 consecutive samples before auto-KBM yields to a stick,
/// preventing tiny drifting sticks from stealing KBM control (`02-larpcity`, `NS3-6.1`).
#[derive(Clone, Copy, Debug, Default)]
struct StickDriftAutoKbmGuard {
    streak: u8,
    prev_mag: f32,
}

impl StickDriftAutoKbmGuard {
    #[allow(dead_code)]
    fn should_yield_to_pad(&mut self, stick_mag: f32) -> bool {
        if !stick_mag.is_finite() {
            self.streak = 0;
            return false;
        }
        let delta = (stick_mag - self.prev_mag).abs();
        self.prev_mag = stick_mag;
        if stick_mag > 0.65 || (stick_mag > 0.30 && delta > 0.12) {
            self.streak = self.streak.saturating_add(1);
            self.streak >= 3
        } else {
            self.streak = 0;
            false
        }
    }
}

static ALT_ENTER_GUARD: Mutex<AltEnterEnterGuard> = Mutex::new(AltEnterEnterGuard { latched: false });

/// Builds a `PadState` from PC Mouse & Keyboard when `LARP_CONTROLS=mnk` or mouse is captured.
pub(super) fn mnk_pad(keys: &[KeyState]) -> PadState {
    let cfg = load_config();
    let on = |vk: u8| -> f32 {
        if key_held(keys, vk) {
            1.0
        } else {
            0.0
        }
    };

    let direct_active = crate::mousehook::active();
    let captured = CAPTURED.load(Ordering::Relaxed);
    let map_open = crate::mapmouse::is_map_active();
    MAP_OPEN_HINT.store(map_open, Ordering::Relaxed);
    LAST_MAP_POLL_US.store(super::now(), Ordering::Release);
    let (wheel_open, hud_menu) = crate::mousehook::refresh_hud_state_cache();

    let up_bound = cfg.uses_vk(KEY_WHEEL_UP);
    let down_bound = cfg.uses_vk(KEY_WHEEL_DOWN);
    let mut mb = if captured {
        release_buttons_let_go();
        polled_mouse_buttons(true)
    } else {
        let _ = polled_mouse_buttons(false);
        0
    };
    mb |= wheel_key_bit(captured, up_bound, down_bound);

    // Lightweight read-only minigame auto-pointing (`LARP_NATIVE_MINIGAME_POINTING=1`).
    let minigame_active = captured && !map_open && !wheel_open && super::minigame::active();

    // `02-larpcity` Alt+Enter guard: suppress held Enter from firing confirm/A
    // during or immediately after an Alt+Enter fullscreen toggle until released once.
    #[cfg(windows)]
    let alt_down = unsafe { windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState(0x12) } < 0;
    #[cfg(not(windows))]
    let alt_down = false;
    let suppress_enter_a = ALT_ENTER_GUARD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .step(alt_down, key_held(keys, 0x0D));

    // Right-Stick mouse hold (default Alt) for carjacking / lockpicking / fishing
    // under `LARP_MOUSE_CAMERA=direct`: temporarily pauses direct camera look and
    // steers the 360-degree analog right stick directly with the mouse.
    let rs_mouse_held = minigame_active
        || (direct_active
            && captured
            && cfg.right_stick_mouse_vk != 0
            && bound_vk_held(keys, mb, cfg.right_stick_mouse_vk)
            && !key_held(keys, 0x0D) // don't collide with Alt+Enter
            && !key_held(keys, 0x09)); // don't collide with Alt+Tab
    let was_rs_mouse = RIGHT_STICK_MOUSE_ACTIVE.swap(rs_mouse_held, Ordering::Relaxed);
    if rs_mouse_held && !was_rs_mouse {
        crate::mousehook::clear_motion();
    }
    if !minigame_active {
        *DRAG_RS.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    let seat = if !FORCE_ON_FOOT_MODE.load(Ordering::Relaxed) {
        crate::vehicle::seat()
    } else {
        Seat::None
    };
    let keyboard_driving = !FORCE_ON_FOOT_MODE.load(Ordering::Relaxed) && crate::vehicle::keyboard_driving();
    let driving = driving_active(keyboard_driving, seat, hud_menu);
    let flying_enabled = !FORCE_ON_FOOT_MODE.load(Ordering::Relaxed)
        && cfg.keyboard_flight.unwrap_or(keyboard_driving);
    let flying = flying_active(flying_enabled, seat, hud_menu);
    let cinematic = driving && crate::vehicle::is_cinematic_camera_active();
    let radio_latched = {
        let mut st = RadioLatchState::from_u8(RADIO_WHEEL_LATCH.load(Ordering::Relaxed));
        let active = advance_radio_latch(
            &mut st,
            driving,
            any_bound_vk_held(keys, mb, &cfg.radio_vks),
            lb_key_held(&cfg, keys, mb) || switch_key_held(&cfg, keys, mb),
        );
        RADIO_WHEEL_LATCH.store(st as u8, Ordering::Relaxed);
        active
    };
    let ui_or_wheel = wheel_open || map_open || hud_menu.blocks_vehicle_overrides() || crate::settings::is_open();
    let mut buttons = wheel_radio_buttons(
        &cfg,
        keys,
        mb,
        wheel_open,
        driving,
        radio_latched,
        eval_buttons_latched(
            &cfg,
            keys,
            mb,
            seat,
            driving,
            cinematic,
            ui_or_wheel,
            radio_latched,
            direct_active,
        ),
    );
    if suppress_enter_a && key_held(keys, 0x0D) {
        buttons &= !A;
    }

    // Triggers: a mouse-button bind (e.g. `rt = Mouse4`) is read from the
    // mouse buttons; the hard LMB/RMB claims only stand while that trigger
    // is not itself bound to a mouse button, so rebinding a trigger frees
    // the mouse button it used to own.
    let bound_trigger = |vk: u8, hard_bit: u32| -> f32 {
        if bound_vk_held(keys, mb, vk) {
            1.0
        } else if !is_mouse_vk(vk) && mb & hard_bit != 0 {
            1.0
        } else {
            0.0
        }
    };
    let mut left_trigger = bound_trigger(cfg.left_trigger_vk, MB_RIGHT);
    let mut right_trigger = bound_trigger(cfg.right_trigger_vk, MB_LEFT);
    // Independent analog trigger keys (`U` / `O`, `01-vodka` `AnalogTriggers`).
    let analog = ANALOG_TRIM.lock().unwrap_or_else(|e| e.into_inner()).step(
        Instant::now(),
        [
            cfg.analog_lt_vk != 0 && bound_vk_held(keys, mb, cfg.analog_lt_vk),
            cfg.analog_rt_vk != 0 && bound_vk_held(keys, mb, cfg.analog_rt_vk),
        ],
    );
    left_trigger = left_trigger.max(analog[0]);
    right_trigger = right_trigger.max(analog[1]);
    // `#5553`: Soft trigger modifier scales active triggers while on foot;
    // `01-vodka 8ee72db` gym workouts (`TriggerContext::Digital`) keep immediate digital
    // clicks while safe-drilling (`TriggerContext::Drill`) keeps partial/analog pressure.
    let trigger_ctx = super::minigame::trigger_context(
        seat == Seat::None,
        crate::settings::is_open() || hud_menu.blocks_vehicle_overrides(),
    );
    if !driving
        && trigger_ctx != super::minigame::TriggerContext::Digital
        && cfg.soft_trigger_vks.iter().any(|&vk| bound_vk_held(keys, mb, vk))
    {
        apply_soft_trigger(true, soft_trigger_scale(), &mut left_trigger, &mut right_trigger);
    }

    let dpad_left_held = cfg
        .buttons
        .iter()
        .any(|&(vk, bit)| bit == LEFT && bound_vk_held(keys, mb, vk));
    let veh_menu = vehicle_menu_active(
        ravana_vehicle_menu_enabled(),
        seat,
        wheel_open,
        radio_latched,
        dpad_left_held,
        lb_key_held(&cfg, keys, mb),
    );
    if !veh_menu {
        VEHICLE_MENU_FLICK.lock().unwrap_or_else(|e| e.into_inner()).reset();
    }
    let menu_open_non_map =
        !map_open && (crate::mousehook::menu_or_paused() || hud_menu.blocks_vehicle_overrides());
    let tab_wheel_open = is_tab_radial_wheel_active(
        wheel_open,
        veh_menu,
        map_open,
        menu_open_non_map || crate::settings::is_open(),
    );
    let was_tab_wheel = TAB_WHEEL_WAS_OPEN.swap(tab_wheel_open, Ordering::Relaxed);
    if was_tab_wheel && !tab_wheel_open {
        WHEEL_CURSOR.lock().unwrap_or_else(|e| e.into_inner()).reset();
        crate::mousehook::clear_motion();
    }

    // `#3931`: Scroll-wheel sniper scope zoom when aiming a scoped rifle on foot.
    let scope_wheel = SCOPE_WHEEL_ACCUM.swap(0, Ordering::Relaxed);
    let zooming_scope = SCOPE_WHEEL_ZOOM.load(Ordering::Relaxed)
        && captured
        && !map_open
        && !wheel_open
        && seat == Seat::None
        && left_trigger > 0.5
        && crate::vehicle::equipped_weapon_hash().is_some_and(crate::vehicle::is_scoped_rifle);
    if zooming_scope {
        // Consume standard wheel notches while scoping so weapon cycling doesn't fire.
        let _ = wheel_press();
        let dir = SCOPE_ZOOM
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .poll(scope_wheel, super::now());
        if dir > 0 {
            buttons |= UP;
        } else if dir < 0 {
            buttons |= DOWN;
        }
    } else {
        SCOPE_ZOOM.lock().unwrap_or_else(|e| e.into_inner()).reset();
        let wheel = wheel_press();
        if veh_menu {
            // `46-ravana 440c559d`: step vehicle radio stations via LB/RB without touching accelerator.
            if (wheel > 0 && !up_bound) || (wheel < 0 && !down_bound) {
                apply_vehicle_menu_scroll(wheel, &mut buttons);
            }
        } else if wheel > 0 && !up_bound {
            buttons |= LEFT;
        } else if wheel < 0 && !down_bound {
            buttons |= RIGHT;
        }
    }

    let mut left_y = on(cfg.move_up) - on(cfg.move_down);
    let mut left_x = on(cfg.move_right) - on(cfg.move_left);
    if !driving
        && !flying
        && !ui_or_wheel
        && !minigame_active
        && !rs_mouse_held
        && any_bound_vk_held(keys, mb, &cfg.walk_vks)
    {
        apply_walk_stick(true, walk_scale(), &mut left_x, &mut left_y);
    }
    if driving {
        apply_driving_overrides(
            &cfg,
            keys,
            mb,
            seat,
            wheel_open,
            cinematic,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_y,
        );
        // `#6034` + `W12E-5d` (`51-larp-battlemage 6cd5fbf`): On bikes/boats where
        // Shift/Ctrl lean, let a lean key bound to B close the phone whenever either
        // the live HUD cellphone table (`HUD_CELLPHONE`/`HUD_PHONE`) or `WHEEL_PHONE` says it is open.
        let lean_active = matches!(seat, Seat::BikeDriver | Seat::BoatDriver) && !cinematic;
        if lean_active && WHEEL_PHONE_BACK.load(Ordering::Relaxed) {
            let up_held = cfg.buttons.iter().any(|&(vk, bit)| bit == UP && bound_vk_held(keys, mb, vk));
            let tracked_phone = WHEEL_PHONE.lock().unwrap_or_else(|e| e.into_inner()).step(
                Instant::now(),
                true,
                up_held,
                phone_input_held(&cfg, keys, mb),
                wheel_phone_back_held(&cfg, keys),
            );
            let phone_open = tracked_phone || crate::mousehook::is_phone_open();
            apply_wheel_phone_back(&cfg, keys, phone_open, &mut buttons, &mut left_y);
        } else {
            WHEEL_PHONE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .step(Instant::now(), false, false, false, false);
        }
    } else {
        WHEEL_PHONE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .step(Instant::now(), false, false, false, false);
    }

    // `#4329`: Smooth keyboard steering ramp while driving.
    if let Some(ramp_ms) = smooth_steering_ms() {
        let mut steer = STEER.lock().unwrap_or_else(|e| e.into_inner());
        if driving && !wheel_open && !map_open {
            left_x = step_smooth_steering(&mut steer, left_x, super::now(), ramp_ms);
        } else {
            *steer = SteerState::default();
        }
    }

    // Optional smooth keyboard vehicle throttle/brake ramp (`LARP_KB_THROTTLE_RAMP`, default off).
    if let Some(ramp_ms) = crate::vehicle::kb_throttle_ramp_ms() {
        static PEDALS: Mutex<(
            crate::vehicle::ThrottleRampState,
            crate::vehicle::ThrottleRampState,
        )> = Mutex::new((
            crate::vehicle::ThrottleRampState::default_const(),
            crate::vehicle::ThrottleRampState::default_const(),
        ));
        let mut pedals = PEDALS.lock().unwrap_or_else(|e| e.into_inner());
        if driving && !wheel_open && !map_open {
            let t = super::now();
            right_trigger = crate::vehicle::step_kb_throttle_ramp(&mut pedals.0, right_trigger, t, ramp_ms);
            left_trigger = crate::vehicle::step_kb_throttle_ramp(&mut pedals.1, left_trigger, t, ramp_ms);
        } else {
            *pedals = Default::default();
        }
    }

    // `PEG-20`: Dedicated remappable `Seat::AircraftPilot` flight bindings.
    if flying {
        apply_flight_overrides(
            &cfg,
            keys,
            mb,
            wheel_open,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_x,
            &mut left_y,
        );
    }

    // `PEG-18`: `Tab` radial weapon/radio wheel button routing (`LMB -> A` no fire,
    // `R -> RB`, `Q -> LEFT`, `E -> RIGHT`) with post-close LMB swallow until release.
    if tab_wheel_open {
        let mut swallow = WHEEL_LMB_SWALLOW.load(Ordering::Relaxed);
        apply_tab_wheel_overrides(&cfg, keys, mb, &mut buttons, &mut right_trigger, &mut swallow);
        WHEEL_LMB_SWALLOW.store(swallow, Ordering::Relaxed);
    } else if WHEEL_LMB_SWALLOW.load(Ordering::Relaxed) {
        if (mb & MB_LEFT) != 0 {
            right_trigger = 0.0;
        } else {
            WHEEL_LMB_SWALLOW.store(false, Ordering::Relaxed);
        }
    }

    // `PEG-19`: `RMB` unarmed pedestrian lock-on context (`E/F/R/Q/G/H`) without breaking ADS.
    let rmb_held = (mb & MB_RIGHT) != 0;
    let unarmed = if seat == Seat::None && !ui_or_wheel && rmb_held {
        crate::vehicle::is_unarmed()
    } else {
        None
    };
    let lock_on = unarmed_lock_on_active(seat, unarmed, rmb_held, ui_or_wheel, captured);
    if lock_on {
        apply_unarmed_lock_on_buttons(keys, &mut buttons);
    }

    // `PEG-21`: 1-tap `M` direct world-map toggle macro respecting text-input,
    // non-map pause menu, phone camera-app, and `mapmouse` KB-return guards.
    let map_phone_open = crate::mousehook::is_phone_open();
    let text_input_active = REBIND_CAPTURING.load(Ordering::Relaxed) || crate::settings::is_open();
    let map_key_held = any_bound_vk_held(keys, mb, &cfg.map_vks);
    let (map_macro_btns, kb_return) = MAP_TOGGLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .step(
            super::now(),
            map_key_held,
            map_open,
            menu_open_non_map,
            map_phone_open,
            text_input_active,
        );
    buttons |= map_macro_btns;
    crate::mapmouse::set_kb_return_guard(kb_return);

    // `PEG-16`: Sync live 6-context prompt state (`Menu > Wheel > Aircraft > Vehicle > LockOn > OnFoot`).
    let prompt_ctx = larp_game::prompts::PromptContext::resolve(
        map_open || menu_open_non_map || crate::settings::is_open(),
        tab_wheel_open || veh_menu,
        seat == Seat::AircraftPilot,
        matches!(seat, Seat::Driver | Seat::BikeDriver | Seat::BoatDriver | Seat::Passenger),
        lock_on,
    );
    sync_live_prompt_context(&cfg, prompt_ctx);

    // The world map's clicks (`crate::mapmouse`): short presses of A, B, X,
    // LB, RB and the triggers.
    let map = crate::mapmouse::pad();
    for (pressed, bit) in [
        (map.a, A),
        (map.b, B),
        (map.x, X),
        (map.left_shoulder, LEFT_SHOULDER),
        (map.right_shoulder, RIGHT_SHOULDER),
    ] {
        if pressed {
            buttons |= bit;
        }
    }
    if map.left_trigger {
        left_trigger = 1.0;
    }
    if map.right_trigger {
        right_trigger = 1.0;
    }

    // Non-map menu mouse (`01-vodka` `menumouse`) and world-map RMB orbit/tilt (`109-jf b5f1497`):
    // merge click/wheel pad buttons on pause/shop menus, and right-drag turn/tilt (plus non-drag
    // right-click B) on the world map.
    let ui_mode = super::menumouse::current_mode();
    let active_ui_mode = if map_open && !crate::native::enabled() {
        MAP_TURN_ACTIVE.store(true, Ordering::Relaxed);
        super::menumouse::UiMode::Map
    } else {
        if MAP_TURN_ACTIVE.load(Ordering::Relaxed) && MAP_TURN_ACTIVE.swap(false, Ordering::Relaxed) {
            let _ = super::menumouse::window_message(
                super::menumouse::UiMode::None,
                std::ptr::null_mut(),
                0,
                0,
                0,
            );
        }
        ui_mode
    };
    let map_turn = if matches!(
        active_ui_mode,
        super::menumouse::UiMode::Menu | super::menumouse::UiMode::Map
    ) {
        #[cfg(windows)]
        let held_vk_bits = {
            use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
            let mut bits = 0u32;
            for vk in [1u32, 2, 4, 5, 6] {
                // SAFETY: plain Win32 query.
                if unsafe { GetAsyncKeyState(vk as i32) } < 0 {
                    bits |= 1 << vk;
                }
            }
            bits
        };
        #[cfg(not(windows))]
        let held_vk_bits = 0u32;
        let mp = super::menumouse::pad(active_ui_mode, held_vk_bits);
        buttons |= mp.buttons;
        left_trigger = left_trigger.max(mp.left_trigger);
        right_trigger = right_trigger.max(mp.right_trigger);
        if active_ui_mode == super::menumouse::UiMode::Map {
            map_turn_to_stick(super::menumouse::take_turn())
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };

    let (dx_i, dy_i) = take_raw_motion();
    let dx = dx_i as f32;
    let dy = dy_i as f32;
    let base_sens = f32::from_bits(SENS_BITS.load(Ordering::Relaxed)).max(0.01);
    let aim_active = seat == Seat::None
        && !ui_or_wheel
        && !minigame_active
        && !tab_wheel_open
        && !veh_menu
        && left_trigger > 0.5
        && (mb & MB_RIGHT) != 0;
    let sens = if aim_active {
        base_sens * aim_gain(Some(f32::from_bits(AIM_SENS_BITS.load(Ordering::Relaxed))))
    } else {
        base_sens
    };
    let invert_y = INVERT_Y.load(Ordering::Relaxed);
    // With the direct camera (LARP_MOUSE_CAMERA=direct) live, the mouse turns the camera
    // itself (`mousehook`), not the stick; in menus, the map, the weapon wheel, minigames,
    // and while holding `right_stick_mouse` (Alt) it stays here.
    let (mut rx, mut ry) = if map_open && map_turn != (0.0, 0.0) {
        map_turn
    } else if minigame_active {
        let mut pos = DRAG_RS.lock().unwrap_or_else(|e| e.into_inner());
        let cur = pos.unwrap_or((0.0, 0.0));
        let next = drag_step(cur, dx, dy, DRAG_RANGE_COUNTS / sens.sqrt(), invert_y);
        *pos = Some(next);
        drag_output(next)
    } else if tab_wheel_open {
        // `PEG-18`: Centered window-clipped virtual cursor while `Tab` radial wheel is open.
        let (cw, ch) = active_window_client_size();
        #[cfg(windows)]
        if !was_tab_wheel && captured {
            let hwnd = RAW_INPUT_HWND.load(Ordering::Relaxed);
            if hwnd != 0 {
                apply_clip_rect(hwnd as windows_sys::Win32::Foundation::HWND);
            }
        }
        WHEEL_CURSOR
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .update(true, cw, ch, dx, dy)
    } else if veh_menu {
        // `46-ravana 440c559d`: discrete flicks on the vehicle radio/vehicle menu.
        VEHICLE_MENU_FLICK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .step(dx, dy, super::now())
    } else if !rs_mouse_held && crate::mousehook::camera_live() {
        (0.0, 0.0)
    } else {
        smooth_mouse_stick(dx, dy, sens, invert_y)
    };

    // Rebindable keyboard/mouse fallback for right stick (default I/J/K/L) normalized to
    // unit circle so diagonal minigame sweeps stay circular instead of sqrt(2) corners.
    if rx == 0.0 && ry == 0.0 {
        (rx, ry) = keyboard_right_stick(&cfg, keys, mb);
    }
    // `46-ravana 440c559d`: Up/Down arrows push right stick vertically on every wheel
    // so vehicle/radio menu tabs have keyboard navigation.
    if wheel_open && rx == 0.0 && ry == 0.0 {
        let ay = on(0x26) - on(0x28);
        if ay != 0.0 {
            ry = ay;
        }
    }
    // During lock-pick/hot-wire minigames (`minigame_active`), Arrow keys also drive the
    // right stick cleanly when mouse/IJKL are idle.
    if minigame_active && rx == 0.0 && ry == 0.0 {
        let ax = on(0x27) - on(0x25);
        let ay = on(0x26) - on(0x28);
        if ax != 0.0 || ay != 0.0 {
            (rx, ry) = normalize_unit_circle(ax, ay);
            buttons &= !(UP | DOWN | LEFT | RIGHT);
        }
    }

    PadState {
        buttons,
        left_trigger,
        right_trigger,
        left_x,
        left_y,
        right_x: rx,
        right_y: ry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ks(vk: u8) -> KeyState {
        KeyState {
            virtual_key: vk,
            ..Default::default()
        }
    }

    #[test]
    fn ini_parses_with_utf8_bom_comments_and_sections() {
        let raw = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap jump\r\nsprint = LSHIFT\r\n";
        let map = parse_ini_text(raw);
        assert_eq!(map.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(map.get("jump").map(String::as_str), Some("E"));
        assert_eq!(map.get("sprint").map(String::as_str), Some("LSHIFT"));
    }

    #[test]
    fn modifier_vks_match_left_and_right_host_keys() {
        // Host reports VK_LSHIFT (0xA0), VK_RCONTROL (0xA3), VK_LMENU (0xA4)
        let keys = [ks(0xA0), ks(0xA3), ks(0xA4)];
        assert!(key_held(&keys, 0x10), "generic SHIFT must match VK_LSHIFT");
        assert!(key_held(&keys, 0xA0), "explicit LSHIFT must match VK_LSHIFT");
        assert!(!key_held(&keys, 0xA1), "explicit RSHIFT must not match VK_LSHIFT");
        assert!(key_held(&keys, 0x11), "generic CTRL must match VK_RCONTROL");
        assert!(key_held(&keys, 0x12), "generic ALT must match VK_LMENU");
    }

    fn default_bindings() -> Bindings {
        Bindings {
            buttons: vec![
                (0x1B, MENU),
                (b'V', VIEW),
                (0x10, A),
                (0x0D, A),
                (0x20, X),
                (b'R', B),
                (0x08, B),
                (b'F', Y),
                (b'E', RIGHT),
                (0x27, RIGHT),
                (0x09, LEFT_SHOULDER),
                (b'Q', RIGHT_SHOULDER),
                (0x11, LEFT_STICK),
                (b'C', RIGHT_STICK),
            ],
            focus_vks: vec![0x14],
            left_trigger_vk: b'Z',
            right_trigger_vk: b'X',
            move_up: b'W',
            move_down: b'S',
            move_left: b'A',
            move_right: b'D',
            vehicle_throttle: None,
            vehicle_brake: None,
            handbrake_vk: 0x20,
            right_stick_mouse_vk: 0x12,
            right_stick_up: vec![b'I'],
            right_stick_down: vec![b'K'],
            right_stick_left: vec![b'J'],
            right_stick_right: vec![b'L'],
            walk_vks: Vec::new(),
            soft_trigger_vks: Vec::new(),
            analog_lt_vk: b'U',
            analog_rt_vk: b'O',
            horn_vks: Vec::new(),
            radio_vks: Vec::new(),
            headlights_vks: Vec::new(),
            nitrous_vks: Vec::new(),
            map_vks: vec![b'M'],
            keyboard_flight: None,
            flight: FlightBindings::default(),
            pad_layout: PadLayout::Classic,
        }
    }

    fn keys_of(
        bound: &[(larp_core::pad::PadControl, Vec<u8>)],
        control: larp_core::pad::PadControl,
    ) -> Vec<u8> {
        bound
            .iter()
            .find(|(c, _)| *c == control)
            .map(|(_, keys)| keys.clone())
            .unwrap_or_default()
    }

    #[test]
    fn prompts_get_the_keys_that_drive_each_control() {
        use larp_core::pad::PadControl as C;
        let bound = bound_keys_of(&default_bindings());
        // Issue #62: the prompts named the stand-in pad's keys (Y, X, C, F, ...)
        // while mouse & keyboard reads these.
        assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, C::X), vec![0x20]);
        assert_eq!(keys_of(&bound, C::A), vec![0x10, 0x0D]);
        assert_eq!(keys_of(&bound, C::Right), vec![b'E', 0x27]);
        assert_eq!(keys_of(&bound, C::LeftStick), vec![0x11]);
        assert_eq!(keys_of(&bound, C::RightStick), vec![b'C', 0x04]);
        assert_eq!(keys_of(&bound, C::LeftShoulder), vec![0x09, 0x05]);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01, b'X']);
        assert_eq!(keys_of(&bound, C::LeftTrigger), vec![0x02, b'Z']);
        assert_eq!(keys_of(&bound, C::LeftStickUp), vec![b'W']);
        // The mouse is the right stick: no keys, so its prompts stay a stick.
        assert!(keys_of(&bound, C::RightStickUp).is_empty());
    }

    #[test]
    fn a_key_bound_twice_to_one_control_is_listed_once() {
        use larp_core::pad::PadControl as C;
        let mut cfg = default_bindings();
        cfg.buttons.push((b'F', Y));
        cfg.right_trigger_vk = 0x01;
        let bound = bound_keys_of(&cfg);
        assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01]);
    }

    #[test]
    fn parse_vk_supports_extended_keys() {
        assert_eq!(parse_vk("SHIFT"), Some(0x10));
        assert_eq!(parse_vk("LSHIFT"), Some(0xA0));
        assert_eq!(parse_vk("RCTRL"), Some(0xA3));
        assert_eq!(parse_vk("F5"), Some(0x74));
        assert_eq!(parse_vk("NUM0"), Some(0x60));
        assert_eq!(parse_vk("0x45"), Some(0x45));
        assert_eq!(parse_vk("0x+41"), None);
        assert_eq!(parse_vk("0x"), None);
    }

    #[test]
    fn wheel_reversal_drops_undelivered_presses_and_late_poll_keeps_gap() {
        let mut wheel = Wheel::EMPTY;
        wheel.push(240);
        assert_eq!(wheel.poll(), 120);
        wheel.push(-120);
        assert_eq!([(); 4].map(|_| wheel.poll()), [0, -120, 0, 0]);

        let mut partial = Wheel::EMPTY;
        partial.push(180);
        assert_eq!(partial.poll(), 120);
        partial.push(-60);
        assert_eq!([(); 4].map(|_| partial.poll()), [0, -60, 0, 0]);

        let mut smooth = Wheel::EMPTY;
        for delta in [30, 90] {
            smooth.push(delta);
        }
        assert_eq!([(); 2].map(|_| smooth.poll()), [120, 0]);
        smooth.push(-60);
        smooth.push(30);
        assert_eq!([(); 4].map(|_| smooth.poll()), [30, 0, 0, 0]);

        let mut wp = WheelPresses::default();
        let t0 = Instant::now();
        assert_eq!(wp.step(240, t0), Some(KEY_WHEEL_UP));
        // Late poll past HOLD+GAP must still surface a release before the next notch (#3702).
        let late = t0 + WheelPresses::HOLD + WheelPresses::GAP;
        assert_eq!(wp.step(0, late), None);
        assert_eq!(wp.step(0, late), None);
        assert_eq!(wp.step(0, late + WheelPresses::GAP), Some(KEY_WHEEL_UP));
    }

    #[test]
    fn parse_ini_text_skips_malformed_lines_and_keeps_neighbors() {
        let parsed = parse_ini_text("sensitivity = 1.5\nnot_a_kv_pair\n= orphan_val\n# comment\ninvert_y = 1\n");
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("1.5"));
        assert_eq!(parsed.get("invert_y").map(String::as_str), Some("1"));
        assert_eq!(parsed.len(), 2);
    }

    #[test]
    fn vk_name_round_trips_with_parse_vk() {
        for vk in [
            b'W', b'E', b'0', b'9', 0x20, 0x10, 0x11, 0x12, 0x09, 0x0D, 0x1B, 0x08, 0x25, 0x26,
            0x27, 0x28, 0x14, 0x2D, 0x2E, 0x24, 0x23, 0x21, 0x22, 0x70, 0x7B, 0x60, 0x69, 0xBD,
            0xBB, 0xBC, 0xBE, 0xBF, 0xBA, 0xDB, 0xDD, 0xDC, 0xC0, 0xDE,
        ] {
            let name = vk_name(vk);
            assert_eq!(parse_vk(&name), Some(vk), "round-trip failed for {vk:#x} ({name})");
        }
    }

    #[test]
    fn upsert_ini_key_preserves_comments_and_deduplicates_aliases() {
        let raw = "# User comment\n[Controls]\na = Shift\nsensitivity = 1.5\njump = Space\n";
        let updated = upsert_ini_key(raw, "sprint", &["a"], "Ctrl");
        assert!(updated.contains("# User comment"));
        assert!(updated.contains("[Controls]"));
        assert!(updated.contains("sprint = Ctrl"));
        assert!(!updated.contains("a = Shift"));
        assert!(updated.contains("sensitivity = 1.5"));
        let parsed = parse_ini_text(&updated);
        assert_eq!(parsed.get("sprint").map(String::as_str), Some("Ctrl"));
        assert!(!parsed.contains_key("a"));
    }

    #[test]
    fn unbound_value_clears_control_binding() {
        let map = parse_ini_text("jump = none\nsprint = unbound\nshoot_key = none\n");
        let b = build_bindings(&map);
        assert!(!b.buttons.iter().any(|&(_, bit)| bit == X));
        assert!(!b.buttons.iter().any(|&(vk, bit)| bit == A && vk == 0x10));
        assert_eq!(b.right_trigger_vk, 0);
    }

    #[test]
    fn focus_presses_ls_and_rs_and_mouse4_override_suppresses_default_lb() {
        // Default: CapsLock presses LS + RS, while Mouse4 keeps default LB.
        let def = build_bindings(&HashMap::new());
        assert_eq!(eval_buttons(&def, &[ks(0x14)], 0, Seat::None, false, false, false), LEFT_STICK | RIGHT_STICK);
        assert_eq!(eval_buttons(&def, &[], MB_X1, Seat::None, false, false, false), LEFT_SHOULDER);

        // Rebound to Mouse4: Mouse4 presses LS + RS only (does not also trigger LB).
        let map = parse_ini_text("focus = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(eval_buttons(&b, &[], MB_X1, Seat::None, false, false, false), LEFT_STICK | RIGHT_STICK);
        assert_eq!(eval_buttons(&b, &[], MB_X2, Seat::None, false, false, false), RIGHT_SHOULDER);
        assert_eq!(parse_vk("Mouse4"), Some(0x05));
        assert_eq!(parse_vk("Mouse5"), Some(0x06));
        assert_eq!(vk_name(0x05), "Mouse4");
        assert_eq!(vk_name(0x06), "Mouse5");
    }

    #[test]
    fn melee_alias_and_mouse_button_trigger_binds() {
        assert_eq!(parse_vk("Mouse1"), Some(0x01));
        assert_eq!(parse_vk("LMB"), Some(0x01));
        assert_eq!(parse_vk("Mouse2"), Some(0x02));
        assert_eq!(vk_name(0x01), "Mouse1");
        assert_eq!(vk_name(0x02), "Mouse2");
        // `melee = Mouse4`: Mouse4 presses X (melee), not the LB fallback.
        let map = parse_ini_text("melee = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(eval_buttons(&b, &[], MB_X1, Seat::None, false, false, false), X);
        // `rt = Mouse4`: Mouse4 is claimed by the trigger, no LB fallback.
        let map = parse_ini_text("rt = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(b.right_trigger_vk, 0x05);
        assert_eq!(eval_buttons(&b, &[], MB_X1, Seat::None, false, false, false), 0);
    }

    #[test]
    fn driving_space_maps_to_a_handbrake_without_on_foot_binding() {
        let cfg = default_bindings();
        let buttons = eval_buttons(&cfg, &[ks(0x20)], 0, Seat::Driver, true, false, false);
        assert_ne!(buttons & A, 0, "Space should press A handbrake while driving cars");
        assert_eq!(buttons & X, 0, "Space must not also trigger on-foot X binding");
        // Boats keep Space on its normal X binding instead of remapping to handbrake.
        let boat_buttons = eval_buttons(&cfg, &[ks(0x20)], 0, Seat::BoatDriver, true, false, false);
        assert_eq!(boat_buttons & X, X, "Boats should keep Space on X");
        assert_eq!(boat_buttons & A, 0, "Boats must not remap Space to handbrake A");
    }

    #[test]
    fn driving_rmb_does_not_strobe_lb_while_lmb_fires_rb_and_radial_wheel_keeps_triggers() {
        let cfg = default_bindings();
        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
        apply_driving_overrides(&cfg, &[], MB_RIGHT, Seat::Driver, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!(buttons & LEFT_SHOULDER, 0, "RMB must not press LB while driving");
        assert_eq!(lt, 0.0, "RMB must not apply brake trigger in keyboard driving");

        apply_driving_overrides(&cfg, &[], MB_LEFT, Seat::Driver, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_ne!(buttons & RIGHT_SHOULDER, 0, "LMB should press RB while driving");

        // `#5524`: When driving radial wheel is open, LMB/RMB triggers must survive (not be zeroed) and LMB must not press RB.
        let (mut wheel_buttons, mut w_lt, mut w_rt, mut w_ly) = (0u32, 1.0, 1.0, 0.0);
        apply_driving_overrides(&cfg, &[], MB_LEFT | MB_RIGHT, Seat::Driver, true, false, &mut wheel_buttons, &mut w_lt, &mut w_rt, &mut w_ly);
        assert_eq!(wheel_buttons & RIGHT_SHOULDER, 0);
        assert_eq!((w_lt, w_rt), (1.0, 1.0), "#5524: radial wheel preserves LMB/RMB triggers");

        // In Cinematic Camera, RMB / LMB stay LT / RT for Auto Drive speed controls.
        let (mut cin_buttons, mut cin_lt, mut cin_rt, mut cin_ly) = (0u32, 1.0, 1.0, 0.0);
        apply_driving_overrides(&cfg, &[], MB_LEFT | MB_RIGHT, Seat::Driver, false, true, &mut cin_buttons, &mut cin_lt, &mut cin_rt, &mut cin_ly);
        assert_eq!((cin_buttons, cin_lt, cin_rt), (0, 1.0, 1.0));
    }

    #[test]
    fn driving_car_keeps_shift_and_ctrl_while_bikes_and_boats_lean() {
        let cfg = default_bindings();
        let keys = [ks(b'W'), ks(0xA0), ks(0xA2)];
        // `29a3a33`: In cars, Shift (A / nitrous) and Ctrl (LS / horn) are NOT suppressed for lean!
        let mut car_buttons = eval_buttons(&cfg, &keys, 0, Seat::Driver, true, false, false);
        let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.0);
        apply_driving_overrides(&cfg, &keys, 0, Seat::Driver, false, false, &mut car_buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!((lt, rt, ly), (0.0, 1.0, 0.0));
        assert_ne!(car_buttons & A, 0, "Car Shift must keep A (nitrous/confirm)");
        assert_ne!(car_buttons & LEFT_STICK, 0, "Car Ctrl must keep LS (horn/repair)");

        // On bikes, Shift/Ctrl lean (`left_y = +1/-1`) and suppress their on-foot A/LS bindings.
        let bike_keys = [ks(b'W'), ks(0xA0)];
        let mut bike_buttons = eval_buttons(&cfg, &bike_keys, 0, Seat::BikeDriver, true, false, false);
        let (mut b_lt, mut b_rt, mut b_ly) = (0.0, 0.0, 0.0);
        apply_driving_overrides(&cfg, &bike_keys, 0, Seat::BikeDriver, false, false, &mut bike_buttons, &mut b_lt, &mut b_rt, &mut b_ly);
        assert_eq!((b_lt, b_rt, b_ly), (0.0, 1.0, 1.0));
        assert_eq!(bike_buttons & A, 0, "Bike Shift lean should suppress on-foot A binding");
    }

    #[test]
    fn driving_handbrake_sends_a_normally_and_yields_to_x_in_cinematic_mode() {
        let mut cfg = default_bindings();
        cfg.buttons.push((b'G', X));
        let space = [ks(0x20)];
        // On foot: Space remains X.
        assert_eq!(eval_buttons(&cfg, &space, 0, Seat::None, false, false, false), X);
        // Normal driving: Space becomes A (Handbrake) and suppresses X.
        assert_eq!(eval_buttons(&cfg, &space, 0, Seat::Driver, true, false, false), A);
        // Normal driving with secondary X key held simultaneously: keeps both A and X.
        let space_and_g = [ks(0x20), ks(b'G')];
        assert_eq!(eval_buttons(&cfg, &space_and_g, 0, Seat::Driver, true, false, false), A | X);
        // Cinematic camera in vehicle: Space yields back to X (Enable Auto Drive).
        assert_eq!(eval_buttons(&cfg, &space, 0, Seat::Driver, true, true, false), X);
        // Mouse4 bound to handbrake: stays LB on foot, pulls pure handbrake (A) while driving.
        let mut mb_cfg = default_bindings();
        mb_cfg.handbrake_vk = 0x05;
        assert_eq!(eval_buttons(&mb_cfg, &[], MB_X1, Seat::None, false, false, false), LEFT_SHOULDER);
        assert_eq!(eval_buttons(&mb_cfg, &[], MB_X1, Seat::Driver, true, false, false), A);
    }

    #[test]
    fn smooth_steering_soft_trigger_phone_back_and_azerty_scancodes_work() {
        // `#4329` Smooth steering ramps gradually and decays back to zero on release.
        let mut st = SteerState::default();
        let first = step_smooth_steering(&mut st, 1.0, 1_000_000, 120.0);
        let later = step_smooth_steering(&mut st, 1.0, 1_120_000, 120.0);
        assert!(first > 0.24 && later > first && later < 1.0, "{first} -> {later}");
        let released = step_smooth_steering(&mut st, 0.0, 2_000_000, 120.0);
        assert_eq!(released, 0.0);

        // `#5553` Soft trigger scales active triggers cleanly.
        let (mut lt, mut rt) = (1.0, 0.8);
        apply_soft_trigger(true, 0.45, &mut lt, &mut rt);
        assert!((lt - 0.45).abs() < 1e-5 && (rt - 0.36).abs() < 1e-5);

        // Walk key & scale parsing + left-stick shortening (`02-larpcity`, `01-vodka`, `12-funk-larp`).
        assert!(CONTROLS.iter().any(|m| m.key == "walk" && m.default_text == "none"));
        assert!(walk_keys_with_env(&parse_ini_text("sprint = SHIFT\n"), None).is_empty());
        assert_eq!(walk_keys_with_env(&HashMap::new(), Some("G, Mouse4")), vec![b'G', 0x05]);
        assert_eq!(walk_keys_with_env(&parse_ini_text("walk = G, G, Mouse4\n"), None), vec![b'G', 0x05]);
        assert_eq!(walk_keys_with_env(&parse_ini_text("walk_key = V\n"), None), vec![b'V']);
        assert!(walk_keys_with_env(&parse_ini_text("walk = none\n"), Some("G")).is_empty());
        assert_eq!(parse_walk_scale("0.4"), Some(0.4));
        assert_eq!(parse_walk_scale("40%"), Some(0.4));
        assert_eq!(parse_walk_scale("0.01"), Some(0.1));
        assert_eq!(parse_walk_scale("1.5"), Some(0.95));
        assert_eq!(parse_walk_scale("NaN"), None);
        assert_eq!(parse_walk_scale("abc"), None);
        let mut walk_cfg = default_bindings();
        walk_cfg.walk_vks = vec![b'G', 0x05];
        assert!(walk_cfg.uses_vk(b'G') && walk_cfg.uses_vk(0x05));
        let (mut wx, mut wy) = (0.0, 1.0);
        apply_walk_stick(true, 0.4, &mut wx, &mut wy);
        assert!((wx).abs() < 1e-5 && (wy - 0.4).abs() < 1e-5);
        let (mut dx, mut dy) = (1.0, 1.0);
        apply_walk_stick(true, 0.4, &mut dx, &mut dy);
        assert!((dx.hypot(dy) - 0.4).abs() < 1e-5 && (dx - dy).abs() < 1e-5);
        let (mut ix, mut iy) = (0.0, 0.0);
        apply_walk_stick(true, 0.4, &mut ix, &mut iy);
        assert_eq!((ix, iy), (0.0, 0.0));
        let (mut ox, mut oy) = (1.0, 1.0);
        apply_walk_stick(false, 0.4, &mut ox, &mut oy);
        assert_eq!((ox, oy), (1.0, 1.0));

        // `#6034` WheelPhone routes Ctrl bound to B on bikes when phone is open.
        let mut cfg = default_bindings();
        cfg.buttons.push((0x11, B));
        let mut wp = WheelPhone::default();
        let t0 = Instant::now();
        assert!(wp.step(t0, true, true, false, false));
        let (mut btns, mut ly) = (0u32, -1.0f32);
        apply_wheel_phone_back(&cfg, &[ks(0xA2)], true, &mut btns, &mut ly);
        assert_ne!(btns & B, 0);
        assert_eq!(ly, 0.0);

        // AZERTY physical scancode (`0x11` = printed `Z` on FR keyboard -> canonical `W`).
        let azerty_z = KeyState { virtual_key: b'Z', scan_code: 0x11, ..Default::default() };
        assert_eq!(effective_vk(&azerty_z, KeyboardLayout::Auto), b'W');
        assert_eq!(effective_vk(&azerty_z, KeyboardLayout::Qwerty), b'Z');
        // Extended scancode (`0xE011`) must not collide with physical letter `W`.
        let ext = KeyState { virtual_key: 0x26, scan_code: 0xE011, ..Default::default() };
        assert_eq!(effective_vk(&ext, KeyboardLayout::Auto), 0x26);
        // `#6054` ISO layout label shows layout char for OEM keys.
        assert_eq!(key_label(0xC0, Some('ö')), "Ö");
        assert_eq!(key_label(0xC0, Some('`')), "Grave");
    }

    #[test]
    fn auto_center_mode_parses_all_aliases_and_normalizes_right_stick() {
        assert_eq!(AutoCenterMode::parse("auto"), Some(AutoCenterMode::Auto));
        assert_eq!(AutoCenterMode::parse("pc"), Some(AutoCenterMode::Auto));
        assert_eq!(AutoCenterMode::parse("0"), Some(AutoCenterMode::Off));
        assert_eq!(AutoCenterMode::parse("off"), Some(AutoCenterMode::Off));
        assert_eq!(AutoCenterMode::parse("1"), Some(AutoCenterMode::On));
        assert_eq!(AutoCenterMode::parse("true"), Some(AutoCenterMode::On));
        assert_eq!(AutoCenterMode::parse("invalid"), None);

        assert_eq!(normalize_unit_circle(1.0, 0.0), (1.0, 0.0));
        let (dx, dy) = normalize_unit_circle(1.0, 1.0);
        assert!((dx.hypot(dy) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn raw_motion_packs_both_axes_without_cross_lane_carry() {
        let _ = take_raw_motion();
        add_raw_motion(-5, 12);
        add_raw_motion(8, -20);
        assert_eq!(take_raw_motion(), (3, -8));
        assert_eq!(take_raw_motion(), (0, 0));
    }

    #[test]
    fn wheel_binds_and_rebindable_right_stick_work_cleanly() {
        assert_eq!(parse_vk("WheelUp"), Some(KEY_WHEEL_UP));
        assert_eq!(parse_vk("WheelDown"), Some(KEY_WHEEL_DOWN));
        assert_eq!(vk_name(KEY_WHEEL_UP), "WheelUp");
        assert_eq!(vk_name(KEY_WHEEL_DOWN), "WheelDown");

        let map = parse_ini_text(
            "jump = WheelUp\nright_stick_up = U\nright_stick_left = H\nright_stick_right = none\n",
        );
        let b = build_bindings(&map);
        assert!(b.uses_vk(KEY_WHEEL_UP));
        assert!(!b.uses_vk(KEY_WHEEL_DOWN));
        assert_eq!(eval_buttons(&b, &[], MB_WHEEL_UP, Seat::None, false, false, false), X);

        let (rx, ry) = keyboard_right_stick(&b, &[ks(b'U'), ks(b'H')], 0);
        assert!(rx < -0.7 && ry > 0.7 && (rx.hypot(ry) - 1.0).abs() < 1e-5);
        assert_eq!(keyboard_right_stick(&b, &[ks(b'L')], 0), (0.0, 0.0));

        let mut wp = WheelPresses::default();
        let t0 = Instant::now();
        assert_eq!(wp.step(240, t0), Some(KEY_WHEEL_UP));
        assert_eq!(wp.step(0, t0 + Duration::from_millis(50)), Some(KEY_WHEEL_UP));
        assert_eq!(wp.step(0, t0 + Duration::from_millis(100)), None);
        assert_eq!(wp.step(0, t0 + Duration::from_millis(170)), Some(KEY_WHEEL_UP));
    }

    #[test]
    fn prompt_motion_ignores_resting_jitter_and_triggers_on_deliberate_sweep() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut m = PromptMotion { since: None, counts: 0 };
        assert!((0..100).all(|i| !m.moved(1, 0, at(i * 100))));
        assert!(!m.moved(0, 0, at(10_000)));
        let mut m = PromptMotion { since: None, counts: 0 };
        assert_eq!((0..10).position(|i| m.moved(6, -2, at(20_000 + i))), Some(5));
        assert!(!m.moved(1, 1, at(20_010)));
    }

    #[test]
    fn camera_vs_prompt_motion_ignores_1_count_micro_shake() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut cam = PromptMotion { since: None, counts: 0 };
        let mut prm = PromptMotion { since: None, counts: 0 };
        // Isolated 1-count tremors do NOT switch camera device or cancel auto-center.
        assert_eq!(classify_mouse_motion(&mut cam, &mut prm, 1, 0, at(0)), MouseMotionClass::MicroShake);
        assert_eq!(classify_mouse_motion(&mut cam, &mut prm, 0, -1, at(400)), MouseMotionClass::MicroShake);
        assert_eq!(classify_mouse_motion(&mut cam, &mut prm, 0, 0, at(410)), MouseMotionClass::None);
        // Deliberate slow look (4..47 counts) moves camera device without stealing prompts.
        assert_eq!(classify_mouse_motion(&mut cam, &mut prm, 6, 0, at(1_000)), MouseMotionClass::CameraOnly);
        // Large sweep (>= 48 counts) updates both camera and prompts.
        assert_eq!(classify_mouse_motion(&mut cam, &mut prm, 50, 0, at(1_050)), MouseMotionClass::CameraAndPrompt);
    }

    #[test]
    fn headlights_layout_radio_latch_and_equipment_wheel_work_together() {
        let mut map = parse_ini_text("profile = classic\nheadlights = H\nradio_wheel = Q\nhorn = G\n");
        let b = build_bindings(&map);
        assert_eq!(b.pad_layout, PadLayout::Default);
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, Seat::Driver, true, false, false), B);
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, Seat::Driver, true, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, Seat::Driver, true, false, false), LEFT);

        // Equipment wheel open in vehicle: Q reverts to RB unless radio was latched first.
        assert_eq!(
            wheel_radio_buttons(&b, &[ks(b'Q')], 0, true, true, false, LEFT),
            RIGHT_SHOULDER
        );
        assert_eq!(
            wheel_radio_buttons(&b, &[ks(b'Q')], 0, true, true, true, LEFT),
            LEFT
        );

        // Modern profile -> headlights emit X.
        map.insert("profile".to_owned(), "modern".to_owned());
        let modern = build_bindings(&map);
        assert_eq!(modern.pad_layout, PadLayout::Classic);
        assert_eq!(eval_buttons(&modern, &[ks(b'H')], 0, Seat::Driver, true, false, false), X);

        // Shop/pause menu yields driving overrides (`#6718`).
        assert!(!driving_active(true, Seat::Driver, crate::mousehook::HudMenuState::Open));
        assert!(!driving_active(true, Seat::Driver, crate::mousehook::HudMenuState::Unknown));
        assert!(driving_active(true, Seat::Driver, crate::mousehook::HudMenuState::Closed));
        assert!(driving_active(true, Seat::Driver, crate::mousehook::HudMenuState::Unavailable));

        // Q-first radio latch survives Tab (LB); Tab-first stays TabFirst.
        let mut latch = RadioLatchState::Idle;
        assert!(advance_radio_latch(&mut latch, true, true, false));
        assert!(advance_radio_latch(&mut latch, true, true, true));
        assert!(!advance_radio_latch(&mut latch, true, false, true));
        assert!(!advance_radio_latch(&mut latch, true, true, true));
        assert!(!advance_radio_latch(&mut latch, true, true, false));
    }

    /// `02-larpcity 487bfaff4`: while D-pad Right (character switch) is held in a
    /// vehicle, `Q` yields back to `RB` (next character) unless the radio wheel
    /// was latched first (`Q -> Right`).
    #[test]
    fn radio_key_switches_character_while_dpad_right_is_held() {
        let map = parse_ini_text("profile = classic\nheadlights = H\nradio_wheel = Q\nhorn = G\n");
        let b = build_bindings(&map);
        let (right, q) = (ks(0x27), ks(b'Q'));
        for seat in [Seat::Driver, Seat::BoatDriver, Seat::None] {
            assert_eq!(
                eval_buttons(&b, &[right, q], 0, seat, seat != Seat::None, false, false),
                RIGHT | RIGHT_SHOULDER,
                "{seat:?}"
            );
        }
        // Radio key alone, horn, and headlights keep driving behavior.
        assert_eq!(eval_buttons(&b, &[q], 0, Seat::Driver, true, false, false), LEFT);
        assert_eq!(
            eval_buttons(&b, &[right, ks(b'G')], 0, Seat::Driver, true, false, false),
            RIGHT | LEFT_STICK
        );
        assert_eq!(
            eval_buttons(&b, &[right, ks(b'H')], 0, Seat::Driver, true, false, false),
            RIGHT | B
        );
        // Radio latched before D-pad Right keeps D-pad Left open alongside Right.
        let held = eval_buttons_latched(&b, &[q, right], 0, Seat::Driver, true, false, false, true, false);
        assert_eq!(held, LEFT | RIGHT);
        // `switch_key_held` feeding `advance_radio_latch` prevents Right -> Q from latching radio.
        assert!(switch_key_held(&b, &[right], 0));
        assert!(!switch_key_held(&b, &[q], 0));
        let mut latch = RadioLatchState::Idle;
        assert!(!advance_radio_latch(&mut latch, true, true, switch_key_held(&b, &[right], 0)));
        assert!(!advance_radio_latch(&mut latch, true, true, false));
    }

    #[test]
    fn map_turn_to_stick_clears_deadzone_and_preserves_sign() {
        assert_eq!(map_turn_to_stick(super::super::menumouse::Turn::default()), (0.0, 0.0));
        // Dragging right produces negative degrees -> positive right_x above ~0.24 deadzone.
        let (rx_r, ry_r) = map_turn_to_stick(super::super::menumouse::Turn { degrees: -4.0, tilt: 0.0 });
        assert!(rx_r > 0.6 && rx_r < 0.7 && ry_r == 0.0, "got ({rx_r}, {ry_r})");
        // Dragging left -> negative right_x.
        let (rx_l, _) = map_turn_to_stick(super::super::menumouse::Turn { degrees: 20.0, tilt: 0.0 });
        assert_eq!(rx_l, -1.0);
        // Tilt down (+1.0 title convention) -> negative GameInput right_y (-1.0); up -> +1.0.
        assert_eq!(map_turn_to_stick(super::super::menumouse::Turn { degrees: 0.0, tilt: 1.0 }), (0.0, -1.0));
        assert_eq!(map_turn_to_stick(super::super::menumouse::Turn { degrees: 0.0, tilt: -1.0 }), (0.0, 1.0));
        // Non-finite values fail closed to 0.0.
        assert_eq!(map_turn_to_stick(super::super::menumouse::Turn { degrees: f32::NAN, tilt: f32::INFINITY }), (0.0, 0.0));
    }

    #[cfg(windows)]
    #[test]
    fn map_route_only_releases_cursor_on_real_mouse_input() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        assert_eq!(map_route(wm::WM_INPUT), MapRoute { let_go: true, to_map: false });
        assert_eq!(map_route(wm::WM_LBUTTONDOWN), MapRoute { let_go: true, to_map: true });
        assert_eq!(map_route(wm::WM_MOUSEWHEEL), MapRoute { let_go: true, to_map: true });
        assert_eq!(map_route(wm::WM_MOUSEMOVE), MapRoute { let_go: false, to_map: true });
        assert_eq!(map_route(wm::WM_KEYDOWN), MapRoute { let_go: false, to_map: false });
    }

    #[test]
    fn driving_mouse_triggers_lmb_yield_pedals_and_handbrake_ui_yield() {
        // 19a: Mouse-rebound RT/LT work at the wheel and suppress hardcoded LMB -> RB.
        let mut cfg = default_bindings();
        cfg.right_trigger_vk = 0x01;
        cfg.left_trigger_vk = 0x05;
        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 0.0, 0.0, 0.0);
        apply_driving_overrides(&cfg, &[], MB_LEFT, Seat::Driver, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!((rt, buttons & RIGHT_SHOULDER), (1.0, 0));
        apply_driving_overrides(&cfg, &[], MB_X1, Seat::Driver, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!((lt, rt), (1.0, 0.0));

        // 11b (#114): Handbrake yields when `ui_or_wheel` is true, and still excludes boats.
        let def = default_bindings();
        let ui_btn = eval_buttons_latched(&def, &[ks(0x20)], 0, Seat::Driver, true, false, true, false, false);
        assert_eq!(ui_btn & A, 0, "handbrake must yield while UI or radial wheel is open");
        assert_eq!(ui_btn & X, X);
        let boat_btn = eval_buttons_latched(&def, &[ks(0x20)], 0, Seat::BoatDriver, true, false, false, false, false);
        assert_eq!(boat_btn & A, 0, "boat exclusion preserved");
        assert_eq!(boat_btn & X, X);

        // #77: Pedal aliases override move_up/move_down, including `none`.
        let map = parse_ini_text("input_veh_accelerate = I\nvehicle_brake = none\n");
        let pedal_cfg = build_bindings(&map);
        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 0.0, 0.0, 0.0);
        apply_driving_overrides(&pedal_cfg, &[ks(b'W'), ks(b'S')], 0, Seat::Driver, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!((lt, rt), (0.0, 0.0));
        apply_driving_overrides(&pedal_cfg, &[ks(b'I')], 0, Seat::Driver, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!((lt, rt), (0.0, 1.0));
    }

    #[test]
    fn secondary_defaults_suppressed_and_pad_pressure_and_truekeys_probe() {
        // #95: Binding Y = E suppresses unlisted `interact = E` (D-pad Right).
        let map = parse_ini_text("y = E\n");
        let b = build_bindings(&map);
        assert!(b.buttons.contains(&(b'E', Y)));
        assert!(!b.buttons.contains(&(b'E', RIGHT)));
        // Explicitly listing `interact = E` keeps it.
        let map2 = parse_ini_text("y = E\ninteract = E\n");
        let b2 = build_bindings(&map2);
        assert!(b2.buttons.contains(&(b'E', RIGHT)));

        // #79: Digital gamepad L3+R3 drill chord scales trigger and steps with D-pad.
        let mut pp = PadPressure::default();
        let full = PadState { buttons: LEFT_STICK | RIGHT_STICK, right_trigger: 1.0, ..Default::default() };
        let latched = pp.apply(full, PadPressureMode::Auto, false);
        assert_eq!(latched.buttons, 0);
        assert!((latched.right_trigger - DEFAULT_SOFT_TRIGGER_SCALE).abs() < 0.01);
        let up = pp.apply(PadState { buttons: LEFT_STICK | RIGHT_STICK | UP, right_trigger: 1.0, ..Default::default() }, PadPressureMode::Auto, false);
        assert!((up.right_trigger - (DEFAULT_SOFT_TRIGGER_SCALE + 0.1)).abs() < 0.01);
        // Analog pad disables auto chord.
        let mut analog_pp = PadPressure::default();
        let _ = analog_pp.apply(PadState { right_trigger: 0.5, ..Default::default() }, PadPressureMode::Auto, false);
        let unlatched = analog_pp.apply(full, PadPressureMode::Auto, false);
        assert_eq!(unlatched.right_trigger, 1.0);

        // #117: TrueKeysProbe retries on cadence and stops after its 30 s window.
        let probe = TrueKeysProbe::default();
        let mut scans = 0u32;
        assert!(!probe.active(0, || Some(0x1000), |_| { scans += 1; Some(false) }, || false));
        assert!(!probe.active(500_000, || Some(0x1000), |_| { scans += 1; Some(false) }, || false));
        assert_eq!(scans, 1);
        assert!(!probe.active(30_000_000, || Some(0x1000), |_| { scans += 1; Some(false) }, || true));
        assert!(!probe.active(31_000_000, || Some(0x1000), |_| { scans += 1; Some(true) }, || true));
    }

    #[test]
    fn ravana_vehicle_menu_flicks_scroll_stations_and_nitrous_defaults() {
        // `W12E-5a`: Flick pushes along dominant axis for 120 ms, rests 150 ms dropping motion,
        // and forgets sub-threshold drift after 250 ms.
        let mut flick = VehicleMenuFlick::default();
        assert_eq!(flick.step(10.0, -60.0, 1_000), (0.0, 0.0));
        assert_eq!(flick.step(10.0, -100.0, 2_000), (0.0, 1.0));
        assert_eq!(flick.step(0.0, 0.0, 2_000 + FLICK_PUSH_US - 1), (0.0, 1.0));
        assert_eq!(flick.step(0.0, -400.0, 2_000 + FLICK_PUSH_US), (0.0, 0.0));
        assert_eq!(
            flick.step(0.0, -400.0, 2_000 + FLICK_PUSH_US + FLICK_REST_US - 1),
            (0.0, 0.0)
        );
        let after = 2_000 + FLICK_PUSH_US + FLICK_REST_US;
        assert_eq!(flick.step(141.0, 5.0, after), (1.0, 0.0));
        let mut slow = VehicleMenuFlick::default();
        assert_eq!(slow.step(100.0, 0.0, 1_000), (0.0, 0.0));
        assert_eq!(slow.step(0.0, 0.0, 400_000), (0.0, 0.0));
        assert_eq!(slow.step(100.0, 0.0, 400_001), (0.0, 0.0));

        // Distinguishes Q / D-pad-Left vehicle/radio menu from Tab / LB weapon wheel and aircraft/foot.
        assert!(vehicle_menu_active(true, Seat::Driver, true, true, false, false));
        assert!(vehicle_menu_active(true, Seat::Passenger, true, false, true, false));
        assert!(!vehicle_menu_active(true, Seat::Driver, true, false, false, true)); // Tab/LB weapon wheel
        assert!(!vehicle_menu_active(true, Seat::AircraftPilot, true, true, true, false));
        assert!(!vehicle_menu_active(true, Seat::None, true, false, true, false));
        assert!(!vehicle_menu_active(false, Seat::Driver, true, true, true, false));

        // Scroll wheel steps stations on LB/RB without touching accelerator trigger.
        let mut btns = 0u32;
        apply_vehicle_menu_scroll(120, &mut btns);
        assert_eq!(btns, LEFT_SHOULDER);
        btns = 0;
        apply_vehicle_menu_scroll(-120, &mut btns);
        assert_eq!(btns, RIGHT_SHOULDER);

        // `W11E++-3`: Nitrous (N), Horn (G), and Headlights (H) default cleanly while driving.
        let defaults = build_bindings(&HashMap::new());
        assert_eq!(defaults.nitrous_vks, vec![b'N']);
        assert_eq!(defaults.horn_vks, vec![b'G']);
        assert_eq!(defaults.headlights_vks, vec![b'H']);
        assert_eq!(eval_buttons(&defaults, &[ks(b'N')], 0, Seat::Driver, true, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&defaults, &[ks(b'G')], 0, Seat::Driver, true, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&defaults, &[ks(b'H')], 0, Seat::Driver, true, false, false), X);
        // Explicit `none` clears defaults.
        let cleared = build_bindings(&parse_ini_text("nitrous = none\nhorn = none\nheadlights = none\n"));
        assert!(cleared.nitrous_vks.is_empty() && cleared.horn_vks.is_empty() && cleared.headlights_vks.is_empty());
    }

    #[test]
    fn tab_radial_wheel_cursor_centers_clips_and_maps_lmb_r_q_e_without_firing() {
        // Centered on open, clipped strictly to active title window bounds.
        let mut cursor = WheelCursor::new();
        assert_eq!(cursor.update(true, 1920, 1080, 0.0, 0.0), (0.0, 0.0));
        assert_eq!(cursor.pos(), (960.0, 540.0));
        let (rx, ry) = cursor.update(true, 1920, 1080, 5000.0, -5000.0);
        assert_eq!(cursor.pos(), (1920.0, 0.0));
        assert!(rx > 0.0 && ry > 0.0 && (rx.hypot(ry) - 1.0).abs() < 1e-4);
        // Closing resets immediately.
        assert_eq!(cursor.update(false, 1920, 1080, 10.0, 10.0), (0.0, 0.0));
        // Reopening re-centers cleanly.
        assert_eq!(cursor.update(true, 1280, 720, 0.0, 0.0), (0.0, 0.0));
        assert_eq!(cursor.pos(), (640.0, 360.0));

        // Distinguishes Tab radial wheel from Q vehicle menu, map, and pause menu.
        assert!(is_tab_radial_wheel_active(true, false, false, false));
        assert!(!is_tab_radial_wheel_active(true, true, false, false));
        assert!(!is_tab_radial_wheel_active(true, false, true, false));
        assert!(!is_tab_radial_wheel_active(true, false, false, true));

        // LMB -> A without firing RT; R -> RB suppressing B; Q -> LEFT suppressing RB; E -> RIGHT.
        let cfg = default_bindings();
        let (mut buttons, mut rt, mut swallow) = (B | RIGHT_SHOULDER, 1.0, false);
        apply_tab_wheel_overrides(&cfg, &[ks(b'R'), ks(b'Q'), ks(b'E')], MB_LEFT, &mut buttons, &mut rt, &mut swallow);
        assert_eq!(rt, 0.0, "LMB must not fire weapon inside Tab radial wheel");
        assert!(swallow);
        assert_ne!(buttons & A, 0);
        assert_eq!(buttons & B, 0, "R must remap to RB instead of B");
        assert_ne!(buttons & RIGHT_SHOULDER, 0, "R must assert RB");
        assert_ne!(buttons & LEFT, 0, "Q must assert LEFT");
        assert_ne!(buttons & RIGHT, 0, "E must assert RIGHT");

        // Q alone clears RB and asserts LEFT.
        let (mut q_buttons, mut q_rt, mut q_swallow) = (RIGHT_SHOULDER, 0.0, false);
        apply_tab_wheel_overrides(&cfg, &[ks(b'Q')], 0, &mut q_buttons, &mut q_rt, &mut q_swallow);
        assert_eq!(q_buttons, LEFT);
        assert!(!q_swallow);
    }

    #[test]
    fn alt_enter_and_drifting_stick_auto_kbm_guards_work() {
        let mut ae = AltEnterEnterGuard::default();
        assert!(!ae.step(false, false));
        assert!(ae.step(true, true), "Alt+Enter must swallow Enter");
        assert!(ae.step(false, true), "held Enter stays swallowed after Alt releases");
        assert!(!ae.step(false, false), "releasing Enter clears latch");
        assert!(!ae.step(false, true), "fresh Enter press passes through");

        let mut drift = StickDriftAutoKbmGuard::default();
        // Steady 0.40 stick drift never steals KBM focus.
        for _ in 0..10 {
            assert!(!drift.should_yield_to_pad(0.40));
        }
        // Deliberate full deflection across 3 polls yields cleanly.
        assert!(!drift.should_yield_to_pad(0.85));
        assert!(!drift.should_yield_to_pad(0.88));
        assert!(drift.should_yield_to_pad(0.90));
    }

    #[test]
    fn rmb_unarmed_lock_on_maps_e_f_r_q_g_h_without_breaking_armed_ads() {
        assert!(unarmed_lock_on_active(Seat::None, Some(true), true, false, true));
        assert!(!unarmed_lock_on_active(Seat::None, Some(false), true, false, true));
        assert!(!unarmed_lock_on_active(Seat::None, None, true, false, true));
        assert!(!unarmed_lock_on_active(Seat::Driver, Some(true), true, false, true));
        assert!(!unarmed_lock_on_active(Seat::None, Some(true), false, false, true));
        assert!(!unarmed_lock_on_active(Seat::None, Some(true), true, true, true));

        let mut buttons = 0u32;
        apply_unarmed_lock_on_buttons(
            &[ks(b'E'), ks(b'F'), ks(b'R'), ks(b'Q'), ks(b'G'), ks(b'H')],
            &mut buttons,
        );
        assert_eq!(buttons, RIGHT | Y | B | RIGHT_SHOULDER | LEFT | X);

        let cfg = default_bindings();
        let lo = lock_on_bound_keys(&cfg);
        assert_eq!(keys_of(&lo, larp_core::pad::PadControl::Right), vec![b'E']);
        assert_eq!(keys_of(&lo, larp_core::pad::PadControl::Y), vec![b'F']);
        assert_eq!(keys_of(&lo, larp_core::pad::PadControl::B), vec![b'R']);
        assert_eq!(keys_of(&lo, larp_core::pad::PadControl::RightShoulder), vec![b'Q']);
        assert_eq!(keys_of(&lo, larp_core::pad::PadControl::Left), vec![b'G']);
        assert_eq!(keys_of(&lo, larp_core::pad::PadControl::X), vec![b'H']);
    }

    #[test]
    fn aircraft_pilot_flight_bindings_are_remappable_and_isolated_from_driving() {
        // Aircraft pilot never triggers ground driving overrides, and ground seats never trigger flight.
        assert!(!driving_active(true, Seat::AircraftPilot, crate::mousehook::HudMenuState::Closed));
        assert!(flying_active(true, Seat::AircraftPilot, crate::mousehook::HudMenuState::Closed));
        assert!(!flying_active(true, Seat::Driver, crate::mousehook::HudMenuState::Closed));
        assert!(!flying_active(true, Seat::AircraftPilot, crate::mousehook::HudMenuState::Open));

        // Remapping flight keys does not affect ground vehicle bindings or on-foot `interact = E`.
        let map = parse_ini_text(
            "keyboard_flight = 1\nflight_throttle_up = I\nflight_throttle_down = K\nflight_yaw_left = J\nflight_yaw_right = L\nflight_pitch_down = Up\nflight_pitch_up = Down\nflight_roll_left = Left\nflight_roll_right = Right\nflight_gear = E\nflight_weapon = Enter\n",
        );
        let b = build_bindings(&map);
        assert_eq!(b.keyboard_flight, Some(true));
        assert_eq!(b.move_up, b'W');
        assert!(b.buttons.contains(&(b'E', RIGHT)), "flight_gear=E must not suppress on-foot interact=E");

        // Flight overrides apply throttle, yaw, pitch, roll, gear, and weapon cleanly without X bleed.
        let keys = [ks(b'I'), ks(b'J'), ks(0x26), ks(0x27), ks(b'E'), ks(0x0D)];
        let (mut buttons, mut lt, mut rt, mut lx, mut ly) = (X, 0.0, 0.0, 0.0, 0.0);
        apply_flight_overrides(&b, &keys, 0, false, &mut buttons, &mut lt, &mut rt, &mut lx, &mut ly);
        assert_eq!((lt, rt, lx, ly), (0.0, 1.0, 1.0, 1.0));
        assert_eq!(buttons & X, 0, "flight weapon must not leak X");
        assert_eq!(buttons & (LEFT_SHOULDER | LEFT_STICK | A), LEFT_SHOULDER | LEFT_STICK | A);

        // LMB fires aircraft weapon (A) without flooring throttle (RT).
        let (mut lmb_b, mut lmb_lt, mut lmb_rt, mut lmb_lx, mut lmb_ly) = (0u32, 0.0, 1.0, 0.0, 0.0);
        apply_flight_overrides(&b, &[], MB_LEFT, false, &mut lmb_b, &mut lmb_lt, &mut lmb_rt, &mut lmb_lx, &mut lmb_ly);
        assert_eq!((lmb_b, lmb_lt, lmb_rt), (A, 0.0, 0.0));
    }

    #[test]
    fn map_toggle_macro_opens_and_closes_in_one_tap_respecting_guards() {
        let mut m = MapToggleMacro::new();
        // Blocked by text input, phone/camera-app, and non-map pause menu when opening.
        assert_eq!(m.step(1_000, true, false, false, false, true), (0, false));
        assert_eq!(m.step(2_000, false, false, false, false, false), (0, false));
        assert_eq!(m.step(3_000, true, false, false, true, false), (0, false));
        assert_eq!(m.step(4_000, false, false, false, false, false), (0, false));
        assert_eq!(m.step(5_000, true, false, true, false, false), (0, false));
        assert_eq!(m.step(6_000, false, false, false, false, false), (0, false));

        // 1-tap open sequence: MENU pulse -> wait pause menu settle -> A confirm -> Idle on map open.
        assert_eq!(m.step(10_000, true, false, false, false, false), (MENU, false));
        assert_eq!(m.step(40_000, false, false, false, false, false), (MENU, false));
        assert_eq!(m.step(75_000, false, false, false, false, false), (0, false));
        assert_eq!(m.step(160_000, false, false, true, false, false), (A, false));
        assert_eq!(m.step(190_000, false, false, true, false, false), (A, false));
        assert_eq!(m.step(200_000, false, true, false, false, false), (0, false));

        // 1-tap close sequence sets KB return guard and emits MENU pulse (even if pause flag is up).
        assert_eq!(m.step(300_000, true, true, true, false, false), (MENU, true));
        assert_eq!(m.step(330_000, false, true, true, false, false), (MENU, true));
        assert_eq!(m.step(370_000, false, true, true, false, false), (0, true));
        assert_eq!(m.step(380_000, false, false, false, false, false), (0, false));

        // `map = M` is wired to `map_vks`, not raw `MENU` in `cfg.buttons`.
        let defaults = build_bindings(&HashMap::new());
        assert_eq!(defaults.map_vks, vec![b'M']);
        assert!(!defaults.buttons.contains(&(b'M', MENU)));
    }

    #[test]
    fn w14e_1_focus_chord_and_aim_sensitivity_preserve_defaults() {
        let both = LEFT_STICK | RIGHT_STICK;
        // Custom `crouch=Shift` + `look_behind=Ctrl` (with `sprint` moved off `Shift`)
        // resolves the stationary Focus chord cleanly without firing standalone LS.
        let custom = build_bindings(&parse_ini_text("crouch=Shift\nlook_behind=Ctrl\nsprint=G\n"));
        for shift in [0xA0u8, 0xA1] {
            for ctrl in [0xA2u8, 0xA3] {
                assert_eq!(
                    eval_buttons(&custom, &[ks(shift), ks(ctrl)], 0, Seat::None, false, false, false) & both,
                    both
                );
                assert_eq!(
                    eval_buttons(&custom, &[ks(shift)], 0, Seat::None, false, false, false),
                    0
                );
                assert_eq!(
                    eval_buttons(&custom, &[ks(shift), ks(b'W')], 0, Seat::None, false, false, false) & LEFT_STICK,
                    LEFT_STICK
                );
            }
        }
        // Default `Shift = A` sprint layout stays untouched.
        let def = default_bindings();
        assert_eq!(
            eval_buttons(&def, &[ks(0xA0)], 0, Seat::None, false, false, false),
            A
        );
        // Optional aim sensitivity preserves stock `1.0` by default and clamps cleanly.
        assert_eq!(DEFAULT_AIM_SENS, 1.0);
        assert_eq!(parse_aim_sens("default"), Some(1.0));
        assert_eq!(parse_aim_sens("off"), Some(1.0));
        assert_eq!(parse_aim_sens("on"), Some(OPT_IN_AIM_SENS));
        assert_eq!(parse_aim_sens("1"), Some(0.60));
        assert_eq!(parse_aim_sens("0.60"), Some(0.60));
        assert_eq!(parse_aim_sens("0.01"), Some(MIN_AIM_SENS));
        assert_eq!(parse_aim_sens("2.5"), Some(MAX_AIM_SENS));
        assert_eq!(aim_gain(Some(f32::NAN)), 1.0);
        assert_eq!(aim_gain(None), 1.0);
        assert_eq!(resolve_stick_chord(RIGHT_STICK, true), both);
        assert_eq!(resolve_stick_chord(0, true), 0);
    }

    #[test]
    fn mutate_store_and_save_preserves_live_state_on_conflict_and_blocked_rename() {
        let dir = std::env::temp_dir().join(format!("larp-mouse-cas-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("controls.ini");
        let initial = "sensitivity = 1.00\n";
        std::fs::write(&path, initial).unwrap();

        let make_store = || {
            let entries = parse_ini_text(initial);
            let bindings = Arc::new(build_bindings(&entries));
            Mutex::new(LiveStore {
                path: path.clone(),
                raw_text: initial.to_owned(),
                had_file: true,
                entries,
                bindings,
                sens: 1.0,
                aim_sens: DEFAULT_AIM_SENS,
                invert_y: false,
                wheel_invert: false,
                linear_look: false,
                scope_zoom: true,
                keyboard_layout: KeyboardLayout::Auto,
                smooth_steering_ms: None,
                walk_scale: DEFAULT_WALK_SCALE,
                soft_trigger_scale: DEFAULT_SOFT_TRIGGER_SCALE,
                wheel_phone_back: true,
                vehicle_auto_center: AutoCenterMode::On,
                keyboard_driving: false,
                enabled: true,
            })
        };

        // 1. Concurrent external edit aborts save without touching disk or live state.
        let live = make_store();
        std::fs::write(&path, "sensitivity = 2.75\n").unwrap();
        let (mut atomics_called, mut prompts_called) = (false, false);
        let err = mutate_store_and_save(
            &live,
            |s| {
                s.sens = 1.5;
                s.raw_text = "sensitivity = 1.50\n".to_owned();
            },
            |temp, dest| std::fs::rename(temp, dest),
            |_| atomics_called = true,
            |_| prompts_called = true,
        );
        assert!(err.is_err());
        assert!(!atomics_called && !prompts_called);
        assert_eq!(live.lock().unwrap().sens, 1.0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "sensitivity = 2.75\n");

        // 2. Blocked rename leaves disk, live state, atomics, and prompts untouched.
        std::fs::write(&path, initial).unwrap();
        let (mut atomics_called, mut prompts_called) = (false, false);
        let err = mutate_store_and_save(
            &live,
            |s| {
                s.sens = 1.75;
                s.raw_text = "sensitivity = 1.75\n".to_owned();
            },
            |_, _| Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "blocked")),
            |_| atomics_called = true,
            |_| prompts_called = true,
        );
        assert!(err.is_err());
        assert!(!atomics_called && !prompts_called);
        assert_eq!(live.lock().unwrap().sens, 1.0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), initial);

        // 3. Matching file and successful rename commits live state and publishes both.
        let (mut atomics_called, mut prompts_called) = (false, false);
        mutate_store_and_save(
            &live,
            |s| {
                s.sens = 1.5;
                s.raw_text = "sensitivity = 1.50\n".to_owned();
            },
            |temp, dest| std::fs::rename(temp, dest),
            |s| {
                atomics_called = s.sens == 1.5;
            },
            |_| prompts_called = true,
        )
        .unwrap();
        assert!(atomics_called && prompts_called);
        assert_eq!(live.lock().unwrap().sens, 1.5);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "sensitivity = 1.50\n");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
