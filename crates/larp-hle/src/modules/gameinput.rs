//! `gameinput.dll`: input devices from the host. Gamepads (host slots 0-3)
//! come from SDL3 when its DLL is there and starts (`sdl`: XInput's pads
//! and the DualShock 4 and DualSense too), else from XInput (`host`);
//! while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect. `LARP_INPUT_SCRIPT`
//! plays a script of presses on host slot 0 (`script`).
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

pub mod mouse;
mod drop_pause;
mod english_input;
mod feedback;
mod grace;
mod takeover;
mod taps;
pub(crate) use feedback::set_feedback_strength;
use feedback::Feedback;
mod bt_haptics;
// Optional full DualSense PS5 parity backend (`LARP_DS_PARITY=1`, default OFF; `50-larp-nerr f7d603f`,
// adapted from Chris346logo's dualsense-ps5-parity, GPL-3.0-or-later).
#[cfg(windows)]
mod dualsense;
// The PS5 build's haptics on a DualSense's actuators (LARP_DS_HAPTICS), ported from Darner.
mod haptics;
mod hidwatch;
mod keyhold;
mod menumouse;
mod minigame;
mod motors;
#[cfg(windows)]
mod pad_cursor;
pub mod padcfg;
mod playstation;
// The PS5 build's trigger effects and their DualSense encodings, ported from Darner.
mod ps5_trigger;
#[cfg(windows)]
mod rawthread;
mod scopezoom;
mod script;
mod sdl;
mod stats;
mod switch;
#[cfg(test)]
mod drift_tests;
mod touchpad;

/// Live connected physical controller classification for automatic button prompt switching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ConnectedPad {
    None = 0,
    Xbox = 1,
    PlayStation = 2,
    Nintendo = 3,
}

impl ConnectedPad {
    pub(crate) const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Xbox,
            2 => Self::PlayStation,
            3 => Self::Nintendo,
            _ => Self::None,
        }
    }

    /// The button prompt style `LARP_PROMPTS=auto` picks for this live pad state
    /// under `controls_mode`.
    #[must_use]
    pub const fn prompt_style(self, mode: mouse::ControlsMode) -> larp_game::prompts::Style {
        use larp_game::prompts::Style;
        match mode {
            mouse::ControlsMode::Mnk => Style::KeyCaps,
            mouse::ControlsMode::Pad => match self {
                Self::PlayStation => Style::PlayStation,
                Self::Nintendo => Style::Nintendo,
                Self::Xbox | Self::None => Style::Xbox,
            },
            mouse::ControlsMode::Auto => match self {
                Self::PlayStation => Style::PlayStation,
                Self::Nintendo => Style::Nintendo,
                Self::Xbox => Style::Xbox,
                Self::None => Style::KeyCaps,
            },
        }
    }
}

/// The kind of input device the player used most recently, for live prompt switching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LastInput {
    None = 0,
    KeyboardMouse = 1,
    Pad = 2,
    PlayStationPad = 3,
    NintendoPad = 4,
}

static LAST_INPUT: AtomicU8 = AtomicU8::new(0);
/// Device that last controlled the camera (kept separate from [`LAST_INPUT`],
/// which button prompts follow; `FN2-INP.1`, `02-larpcity 27ca307b2`).
static CAMERA_INPUT: AtomicU8 = AtomicU8::new(0);

/// Stage 0 always-on native input counters (`FN2-INP.1`).
static SDL_HINT_OVERRIDE_COUNT: AtomicU64 = AtomicU64::new(0);
static USB_OVER_BT_PREEMPTS: AtomicU64 = AtomicU64::new(0);
static TAKEOVER_RUMBLE_ZEROED: AtomicU64 = AtomicU64::new(0);
static VEHICLE_MICRO_SHAKE_IGNORED: AtomicU64 = AtomicU64::new(0);
static EDGE_PADDLE_EVENTS: AtomicU64 = AtomicU64::new(0);
static PS_MULTI_MERGES: AtomicU64 = AtomicU64::new(0);
static PS_RUMBLE_HANDOFFS: AtomicU64 = AtomicU64::new(0);
static STUCK_BUTTONS_SUPPRESSED: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputNativeSnapshot {
    pub raw_batch_on: u64,
    pub sdl_hint_override: u64,
    pub usb_over_bt_preempts: u64,
    pub takeover_rumble_zeroed: u64,
    pub vehicle_micro_shake_ignored: u64,
    pub edge_paddle_events: u64,
    pub ps_multi_merges: u64,
    pub ps_rumble_handoffs: u64,
    pub stuck_buttons_suppressed: u64,
}

pub(super) fn note_sdl_hint_override() {
    SDL_HINT_OVERRIDE_COUNT.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_usb_over_bt_preempt() {
    USB_OVER_BT_PREEMPTS.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_takeover_rumble_zeroed() {
    TAKEOVER_RUMBLE_ZEROED.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_vehicle_micro_shake_ignored() {
    VEHICLE_MICRO_SHAKE_IGNORED.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_edge_paddle_event() {
    EDGE_PADDLE_EVENTS.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_ps_multi_merge() {
    PS_MULTI_MERGES.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_ps_rumble_handoff() {
    PS_RUMBLE_HANDOFFS.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_stuck_buttons_suppressed() {
    STUCK_BUTTONS_SUPPRESSED.fetch_add(1, Ordering::Relaxed);
}

pub fn input_native_snapshot() -> InputNativeSnapshot {
    #[cfg(windows)]
    let raw_batch_on = u64::from(rawthread::raw_batch_enabled());
    #[cfg(not(windows))]
    let raw_batch_on = 0;
    InputNativeSnapshot {
        raw_batch_on,
        sdl_hint_override: SDL_HINT_OVERRIDE_COUNT.load(Ordering::Relaxed),
        usb_over_bt_preempts: USB_OVER_BT_PREEMPTS.load(Ordering::Relaxed),
        takeover_rumble_zeroed: TAKEOVER_RUMBLE_ZEROED.load(Ordering::Relaxed),
        vehicle_micro_shake_ignored: VEHICLE_MICRO_SHAKE_IGNORED.load(Ordering::Relaxed),
        edge_paddle_events: EDGE_PADDLE_EVENTS.load(Ordering::Relaxed),
        ps_multi_merges: PS_MULTI_MERGES.load(Ordering::Relaxed),
        ps_rumble_handoffs: PS_RUMBLE_HANDOFFS.load(Ordering::Relaxed),
        stuck_buttons_suppressed: STUCK_BUTTONS_SUPPRESSED.load(Ordering::Relaxed),
    }
}

pub fn log_input_native_summary() {
    let s = input_native_snapshot();
    tracing::info!(
        raw_batch_on = s.raw_batch_on,
        sdl_hint_override = s.sdl_hint_override,
        usb_over_bt_preempts = s.usb_over_bt_preempts,
        takeover_rumble_zeroed = s.takeover_rumble_zeroed,
        vehicle_micro_shake_ignored = s.vehicle_micro_shake_ignored,
        edge_paddle_events = s.edge_paddle_events,
        ps_multi_merges = s.ps_multi_merges,
        ps_rumble_handoffs = s.ps_rumble_handoffs,
        stuck_buttons_suppressed = s.stuck_buttons_suppressed,
        "input_native: raw_batch_on={} sdl_hint_override={} usb_over_bt_preempts={} takeover_rumble_zeroed={} vehicle_micro_shake_ignored={} edge_paddle_events={} ps_multi_merges={} ps_rumble_handoffs={} stuck_buttons_suppressed={}",
        s.raw_batch_on,
        s.sdl_hint_override,
        s.usb_over_bt_preempts,
        s.takeover_rumble_zeroed,
        s.vehicle_micro_shake_ignored,
        s.edge_paddle_events,
        s.ps_multi_merges,
        s.ps_rumble_handoffs,
        s.stuck_buttons_suppressed,
    );
}

fn decode_last_input(raw: u8) -> LastInput {
    match raw {
        1 => LastInput::KeyboardMouse,
        2 => LastInput::Pad,
        3 => LastInput::PlayStationPad,
        4 => LastInput::NintendoPad,
        _ => LastInput::None,
    }
}

pub(super) fn note_kb_mouse() {
    LAST_INPUT.store(LastInput::KeyboardMouse as u8, Ordering::Relaxed);
    CAMERA_INPUT.store(LastInput::KeyboardMouse as u8, Ordering::Relaxed);
}

/// Deliberate mouse camera motion updates only [`CAMERA_INPUT`], leaving
/// button prompts ([`LAST_INPUT`]) unchanged until the prompt threshold crosses.
pub(super) fn note_camera_motion() {
    CAMERA_INPUT.store(LastInput::KeyboardMouse as u8, Ordering::Relaxed);
}

fn note_pad_input(pad_kind: ConnectedPad) {
    let kind = match pad_kind {
        ConnectedPad::PlayStation => LastInput::PlayStationPad,
        ConnectedPad::Nintendo => LastInput::NintendoPad,
        _ => LastInput::Pad,
    };
    LAST_INPUT.store(kind as u8, Ordering::Relaxed);
    CAMERA_INPUT.store(kind as u8, Ordering::Relaxed);
}

pub fn last_input() -> LastInput {
    decode_last_input(LAST_INPUT.load(Ordering::Relaxed))
}

pub fn camera_input() -> LastInput {
    decode_last_input(CAMERA_INPUT.load(Ordering::Relaxed))
}

/// Sets DualSense adaptive trigger strength percentage (`25..=100`, default `100`).
pub fn set_ds_trigger_strength(percent: u8) {
    playstation::set_trigger_strength(percent);
}

/// Updates the live prompt hook whenever the connected pad OR active input device changes,
/// with a `400 ms` hold debounce (`57-larp-more-better` `prompt_switch.rs`) in `Auto` mode
/// so simultaneous stick+mouse blips never flicker button prompts.
fn sync_live_prompts(pad_kind: ConnectedPad) {
    const PROMPT_HOLD_US: u64 = 400_000;
    static LAST_STYLE: AtomicU8 = AtomicU8::new(u8::MAX);
    static PENDING_STYLE: AtomicU8 = AtomicU8::new(u8::MAX);
    static PENDING_SINCE_US: AtomicU64 = AtomicU64::new(0);

    let effective = padfile::pad_kind_override().unwrap_or(pad_kind);
    let mode = mouse::controls_mode();
    let auto_live = mode == mouse::ControlsMode::Auto && padfile::pad_kind_override().is_none();
    let (style, reason) = if auto_live {
        match last_input() {
            LastInput::KeyboardMouse => (larp_game::prompts::Style::KeyCaps, "kb_mouse"),
            LastInput::PlayStationPad => (larp_game::prompts::Style::PlayStation, "pad_input"),
            LastInput::NintendoPad => (larp_game::prompts::Style::Nintendo, "pad_input"),
            LastInput::Pad => (effective.prompt_style(mouse::ControlsMode::Pad), "pad_input"),
            LastInput::None => (effective.prompt_style(mode), "hotplug"),
        }
    } else {
        (effective.prompt_style(mode), "hotplug")
    };
    let raw = match style {
        larp_game::prompts::Style::Xbox => 0,
        larp_game::prompts::Style::KeyCaps => 1,
        larp_game::prompts::Style::PlayStation => 2,
        larp_game::prompts::Style::Nintendo => 3,
    };
    let cur = LAST_STYLE.load(Ordering::Relaxed);
    if cur == raw {
        PENDING_STYLE.store(raw, Ordering::Relaxed);
        return;
    }
    if auto_live && cur != u8::MAX {
        let t = now();
        if PENDING_STYLE.swap(raw, Ordering::Relaxed) != raw {
            PENDING_SINCE_US.store(t, Ordering::Relaxed);
            return;
        }
        let since = PENDING_SINCE_US.load(Ordering::Relaxed);
        if t.saturating_sub(since) < PROMPT_HOLD_US {
            return;
        }
    }
    if LAST_STYLE.swap(raw, Ordering::Relaxed) == raw {
        return;
    }
    #[cfg(windows)]
    larp_game::prompts::hook::set_auto_style_with_reason(style, reason);
    #[cfg(not(windows))]
    let _ = (style, reason);
}

/// Whether a PlayStation pad (DualSense, DualSense Edge, or DualShock 4) is connected over HID.
pub fn playstation_pad_present() -> bool {
    playstation::present()
}

/// Whether a Nintendo Switch Pro / GameSir HID pad is connected (`27-cnf-kittygasm`).
pub fn switch_pad_present() -> bool {
    #[cfg(windows)]
    {
        switch::present()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Returns the prompt-button family of the currently preferred SDL/HID controller (`W19A-4 #2`).
pub fn prompt_pad() -> ConnectedPad {
    sdl::prompt_pad()
}

/// Whether PlayStation capacitive touchpad world-map navigation should keep `mapmouse` hooked.
pub(crate) fn playstation_touchpad_map_enabled() -> bool {
    playstation::touchpad_map_enabled()
}

/// Records the mapped build 1.0.2.1 base for read-only minigame auto-pointing (`LARP_NATIVE_MINIGAME_POINTING`).
pub fn install_minigame(blake3_hex: &str, base: usize) {
    minigame::install(blake3_hex, base);
}

/// Restores the OS cursor on the window thread when the F10 settings overlay opens.
pub(crate) fn on_settings_opened() {
    #[cfg(windows)]
    pad_cursor::on_settings_opened();
}

/// Lists connected controllers and optionally runs rumble/LED test (`larp pads [--test]`).
pub fn list_pads(test: bool, say: &mut dyn FnMut(&str)) {
    sdl::pads(test, say);
}

/// Pulses slot 0 rumble at 60% × configured vibration strength for 500 ms (`04-jaxe F10 > Pad`).
pub fn test_rumble() {
    let level = padcfg::scaled(0.60).clamp(0.0, 1.0);
    let speed = (level * f32::from(u16::MAX)) as u16;
    if speed == 0 {
        return;
    }
    let hub = *HUB;
    let wanted = u64::from(speed) | (u64::from(speed) << 16);
    hub.rumble[0].store(wanted, Ordering::Relaxed);
    hub.rumble_dirty.fetch_or(1, Ordering::Release);
    {
        let mut pending = lock(&hub.rumble_pending);
        *pending = true;
        hub.rumble_wake.notify_one();
    }
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        hub.rumble[0].store(0, Ordering::Relaxed);
        hub.rumble_dirty.fetch_or(1, Ordering::Release);
        let mut pending = lock(&hub.rumble_pending);
        *pending = true;
        hub.rumble_wake.notify_one();
    });
}

/// Opt-in full DualSense PS5 Parity backend (`LARP_DS_PARITY=1`, default OFF).
///
/// ButterCream keeps its existing legacy/native DualSense triggers, lightbar,
/// and USB PadHaptics active by default; users opting into `LARP_DS_PARITY=1`
/// get the single-backend SDL3 parity driver (triggers, R2 notch, Adaptive
/// Speed Limiter, PS5 rumble, USB haptics, and DualSense speaker audio).
pub(crate) fn parity() -> bool {
    static PARITY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PARITY.get_or_init(|| {
        std::env::var("LARP_DS_PARITY").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true")
        })
    })
}

/// Stops active controller vibration and DualSense haptics cleanly before exit.
pub fn shutdown() {
    log_input_native_summary();
    #[cfg(windows)]
    if parity() {
        dualsense::release();
        return;
    }
    haptics::shutdown();
    motors::stop();
    #[cfg(windows)]
    {
        let _ = playstation::stop_rumble();
    }
}

/// Whether an XInput pad (an Xbox pad, or one a remapper shows as one) is in
/// any of the four slots right now. Asked once at start for the prompt style:
/// an empty slot can take up to ~67 ms to answer.
#[cfg(windows)]
pub fn xinput_pad_present() -> bool {
    use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
    (0..4u32).any(|slot| {
        let mut state = XINPUT_STATE::default();
        // SAFETY: room for the state.
        unsafe { XInputGetState(slot, &mut state) == 0 }
    })
}

#[cfg(not(windows))]
pub fn xinput_pad_present() -> bool {
    false
}

/// Installs the DualSense adaptive-trigger hook (with the PS5 R2 vehicle notch and rumble
/// curve) unless `LARP_DS_TRIGGERS=0`, the DualSense haptics unless `LARP_DS_HAPTICS=0`,
/// or the opt-in full PS5 Parity backend when `LARP_DS_PARITY=1`, plus a console control
/// handler so Ctrl+C / Ctrl+Break / console close run orderly shutdown hooks before
/// releasing active triggers and rumble (`#6810`).
pub fn install_dualsense_triggers(blake3_hex: &str, base: usize) {
    #[cfg(windows)]
    install_console_ctrl_handler();
    #[cfg(windows)]
    if parity() {
        dualsense::install(blake3_hex, base);
        return;
    }
    #[cfg(not(windows))]
    let _ = (blake3_hex, base);
    playstation::install_hook();
    haptics::install();
}

/// Runs `orderly` then `release` on `CTRL_C_EVENT` (0), `CTRL_BREAK_EVENT` (1),
/// and `CTRL_CLOSE_EVENT` (2), isolating both behind `catch_unwind` (`#6810`).
#[cfg(any(windows, test))]
fn on_console_ctrl(ctrl_type: u32, orderly: impl FnOnce(), release: impl FnOnce()) {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    if ctrl_type > 2 {
        return;
    }
    if catch_unwind(AssertUnwindSafe(orderly)).is_err() {
        tracing::warn!(
            "console control: an orderly-shutdown step panicked; the pads are still released"
        );
    }
    if catch_unwind(AssertUnwindSafe(release)).is_err() {
        tracing::warn!("console control: releasing the pads panicked");
    }
}

#[cfg(windows)]
fn install_console_ctrl_handler() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }
    unsafe extern "system" fn on_ctrl(ctrl_type: u32) -> i32 {
        on_console_ctrl(
            ctrl_type,
            super::lifecycle::run_orderly_shutdown_hooks,
            shutdown,
        );
        0 // FALSE: Windows' default handler then ends the process.
    }
    INSTALLED.call_once(|| {
        // SAFETY: valid process-lifetime console control handler.
        unsafe {
            SetConsoleCtrlHandler(Some(on_ctrl), 1);
        }
    });
}

#[cfg(test)]
mod console_ctrl_tests {
    use super::on_console_ctrl;
    use std::cell::{Cell, RefCell};

    #[test]
    fn ctrl_c_break_and_close_run_orderly_shutdown_then_release_pads() {
        for ctrl_type in [0, 1, 2] {
            let order = RefCell::new(Vec::new());
            on_console_ctrl(
                ctrl_type,
                || order.borrow_mut().push("orderly"),
                || order.borrow_mut().push("release"),
            );
            assert_eq!(*order.borrow(), ["orderly", "release"], "event {ctrl_type}");
        }
        for ctrl_type in [5, 6] {
            let (orderly, release) = (Cell::new(0), Cell::new(0));
            on_console_ctrl(
                ctrl_type,
                || orderly.set(orderly.get() + 1),
                || release.set(release.get() + 1),
            );
            assert_eq!((orderly.get(), release.get()), (0, 0), "event {ctrl_type}");
        }
    }

    #[test]
    fn panicking_shutdown_hook_still_releases_pads() {
        let released = Cell::new(false);
        on_console_ctrl(0, || panic!("shutdown hook failed"), || released.set(true));
        assert!(released.get());
    }
}

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;
/// Host-only F10 toggle button (Xbox Guide / PS / Switch Home); always masked
/// out with `TITLE_BUTTONS` before title `Reading`s are published (`27-cnf-kittygasm ae21fca`).
pub(super) const GUIDE: u32 = 0x4000;
/// Host-only DualSense Edge (`PID 0x0DF2`) extended buttons (masked out by
/// `TITLE_BUTTONS` unless bound to a title button via `padcfg` / `pad.ini`).
pub(super) const EDGE_FN_L: u32 = 0x8000;
pub(super) const EDGE_FN_R: u32 = 0x1_0000;
pub(super) const EDGE_LEFT_PADDLE: u32 = 0x2_0000;
pub(super) const EDGE_RIGHT_PADDLE: u32 = 0x4_0000;
pub(super) const EDGE_BUTTONS_MASK: u32 =
    EDGE_FN_L | EDGE_FN_R | EDGE_LEFT_PADDLE | EDGE_RIGHT_PADDLE;
const TITLE_BUTTONS: u32 = 0x3FFF;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 32;
/// Default GameInput poll cadence (`LARP_INPUT_HZ`, default 500 Hz = 2 ms for crisp
/// 144+ Hz input sampling without burning CPU; clamped to 125..=1000 Hz).
fn poll_interval() -> Duration {
    static INTERVAL: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *INTERVAL.get_or_init(|| {
        let hz = std::env::var("LARP_INPUT_HZ")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(500)
            .clamp(125, 1000);
        Duration::from_micros(1_000_000 / hz)
    })
}

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// Live human-readable Xbox controller motion injection (`LARP_PAD_FILE=<file>`),
/// driving native `PadState` (buttons, analog triggers, and analog thumbsticks) on
/// slot 0 regardless of window focus, keyboard/mouse bindings, or physical controllers.
///
/// Each appended line is either:
/// - `clear` — immediately drops all active holds
/// - `<token> [<hold_s> [<after_s>]]` — single Xbox control (e.g. `A 0.25`, `LSUp 3`, `RSRight=0.75 2.5`)
/// - `hold=<s_float> [after=<s_float>] <token> [<token> ...]` — simultaneous chord
///   (e.g. `hold=3.0 lx=0.0 ly=1.0 rx=0.85 ry=0.0 rt=1.0 btn=A+RB`)
mod padfile {
    use super::{
        A, B, ConnectedPad, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PADS, PadState, RIGHT,
        RIGHT_SHOULDER, RIGHT_STICK, UP, VIEW, X, Y,
    };
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Mutex, Once, OnceLock};
    use std::time::{Duration, Instant};

    /// Optional live pad-kind override from `LARP_PAD_FILE` (`connect xbox`, `connect ps4`, `disconnect`, `connect auto`).
    /// `0` = no override, `1` = None, `2` = Xbox, `3` = PlayStation.
    static PAD_KIND_OVERRIDE: AtomicU8 = AtomicU8::new(0);

    pub(super) fn pad_kind_override() -> Option<ConnectedPad> {
        match PAD_KIND_OVERRIDE.load(Ordering::Acquire) {
            1 => Some(ConnectedPad::None),
            2 => Some(ConnectedPad::Xbox),
            3 => Some(ConnectedPad::PlayStation),
            4 => Some(ConnectedPad::Nintendo),
            _ => None,
        }
    }

    fn set_pad_kind_override(kind: Option<ConnectedPad>) {
        let encoded = match kind {
            None => 0,
            Some(ConnectedPad::None) => 1,
            Some(ConnectedPad::Xbox) => 2,
            Some(ConnectedPad::PlayStation) => 3,
            Some(ConnectedPad::Nintendo) => 4,
        };
        PAD_KIND_OVERRIDE.store(encoded, Ordering::Release);
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) struct LivePad {
        pub(super) from: Instant,
        pub(super) hold: Duration,
        pub(super) state: PadState,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) enum LineAction {
        Clear,
        Hold(LivePad),
        PadKind(Option<ConnectedPad>),
    }

    fn merge_pad(base: PadState, over: PadState) -> PadState {
        let axis = |a: f32, b: f32| if b != 0.0 { b } else { a };
        PadState {
            buttons: base.buttons | over.buttons,
            left_trigger: base.left_trigger.max(over.left_trigger),
            right_trigger: base.right_trigger.max(over.right_trigger),
            left_x: axis(base.left_x, over.left_x),
            left_y: axis(base.left_y, over.left_y),
            right_x: axis(base.right_x, over.right_x),
            right_y: axis(base.right_y, over.right_y),
        }
    }

    fn button_bit(name: &str) -> Option<u32> {
        Some(match name.to_ascii_lowercase().as_str() {
            "a" | "xbox_a" | "enter" => A,
            "b" | "xbox_b" | "backspace" => B,
            "x" | "xbox_x" => X,
            "y" | "xbox_y" => Y,
            "menu" | "start" | "xbox_menu" | "xbox_start" | "esc" => MENU,
            "view" | "select" | "xbox_view" | "xbox_back" | "tab" => VIEW,
            "up" | "dpad_up" | "dpadup" | "xbox_up" => UP,
            "down" | "dpad_down" | "dpaddown" | "xbox_down" => DOWN,
            "left" | "dpad_left" | "dpadleft" | "xbox_left" => LEFT,
            "right" | "dpad_right" | "dpadright" | "xbox_right" => RIGHT,
            "lb" | "lshoulder" | "xbox_lb" => LEFT_SHOULDER,
            "rb" | "rshoulder" | "xbox_rb" => RIGHT_SHOULDER,
            "l3" | "lsclick" | "lstick" | "xbox_lstick_click" => LEFT_STICK,
            "r3" | "rsclick" | "rstick" | "xbox_rstick_click" => RIGHT_STICK,
            _ => return None,
        })
    }

    fn apply_token(tok: &str, state: &mut PadState) -> bool {
        let (raw_key, raw_val) = match tok.split_once('=') {
            Some((k, v)) => (k.trim(), Some(v.trim())),
            None => (tok.trim(), None),
        };
        let key = raw_key.to_ascii_lowercase();
        let parse_unit = |v: Option<&str>, default: f32| -> Option<f32> {
            match v {
                Some(s) => s.parse::<f32>().ok().filter(|f| f.is_finite()).map(|f| f.clamp(0.0, 1.0)),
                None => Some(default),
            }
        };
        let parse_axis = |v: Option<&str>| -> Option<f32> {
            v?.parse::<f32>().ok().filter(|f| f.is_finite()).map(|f| f.clamp(-1.0, 1.0))
        };

        if key == "btn" || key == "buttons" {
            let Some(list) = raw_val else { return false };
            let mut matched = false;
            for part in list.split(['+', '|', ',']).filter(|p| !p.is_empty()) {
                if let Some(bit) = button_bit(part.trim()) {
                    state.buttons |= bit;
                    matched = true;
                }
            }
            return matched;
        }
        if raw_val.is_none()
            && let Some(bit) = button_bit(&key)
        {
            state.buttons |= bit;
            return true;
        }
        match key.as_str() {
            "lt" | "left_trigger" | "xbox_lt" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.left_trigger = state.left_trigger.max(v);
                    return true;
                }
            }
            "rt" | "right_trigger" | "xbox_rt" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.right_trigger = state.right_trigger.max(v);
                    return true;
                }
            }
            "lx" | "left_x" => {
                if let Some(v) = parse_axis(raw_val) {
                    state.left_x = v;
                    return true;
                }
            }
            "ly" | "left_y" => {
                if let Some(v) = parse_axis(raw_val) {
                    state.left_y = v;
                    return true;
                }
            }
            "rx" | "right_x" => {
                if let Some(v) = parse_axis(raw_val) {
                    state.right_x = v;
                    return true;
                }
            }
            "ry" | "right_y" => {
                if let Some(v) = parse_axis(raw_val) {
                    state.right_y = v;
                    return true;
                }
            }
            "lsup" | "ls_up" | "xbox_lstick_up" | "xbox_ls_up" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.left_y = v;
                    return true;
                }
            }
            "lsdown" | "ls_down" | "xbox_lstick_down" | "xbox_ls_down" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.left_y = -v;
                    return true;
                }
            }
            "lsleft" | "ls_left" | "xbox_lstick_left" | "xbox_ls_left" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.left_x = -v;
                    return true;
                }
            }
            "lsright" | "ls_right" | "xbox_lstick_right" | "xbox_ls_right" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.left_x = v;
                    return true;
                }
            }
            "rsup" | "rs_up" | "xbox_rstick_up" | "xbox_rs_up" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.right_y = v;
                    return true;
                }
            }
            "rsdown" | "rs_down" | "xbox_rstick_down" | "xbox_rs_down" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.right_y = -v;
                    return true;
                }
            }
            "rsleft" | "rs_left" | "xbox_rstick_left" | "xbox_rs_left" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.right_x = -v;
                    return true;
                }
            }
            "rsright" | "rs_right" | "xbox_rstick_right" | "xbox_rs_right" => {
                if let Some(v) = parse_unit(raw_val, 1.0) {
                    state.right_x = v;
                    return true;
                }
            }
            _ => {}
        }
        false
    }

    pub(super) fn parse_line(line: &str, read: Instant) -> Option<LineAction> {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            return None;
        }
        if stripped.eq_ignore_ascii_case("clear") {
            return Some(LineAction::Clear);
        }
        if stripped.eq_ignore_ascii_case("disconnect") {
            return Some(LineAction::PadKind(Some(ConnectedPad::None)));
        }
        let words: Vec<&str> = stripped.split_whitespace().collect();
        if words.len() == 2 && words[0].eq_ignore_ascii_case("connect") {
            return match words[1].to_ascii_lowercase().as_str() {
                "xbox" | "xinput" => Some(LineAction::PadKind(Some(ConnectedPad::Xbox))),
                "ps" | "ps4" | "ps5" | "playstation" | "ds4" | "dualsense" => {
                    Some(LineAction::PadKind(Some(ConnectedPad::PlayStation)))
                }
                "nintendo" | "switch" | "switchpro" | "joycon" => {
                    Some(LineAction::PadKind(Some(ConnectedPad::Nintendo)))
                }
                "none" | "off" | "keys" | "mnk" | "keyboard" => {
                    Some(LineAction::PadKind(Some(ConnectedPad::None)))
                }
                "auto" => Some(LineAction::PadKind(None)),
                _ => None,
            };
        }
        let mut hold: Option<Duration> = None;
        let mut after = Duration::ZERO;
        let mut state = PadState::default();
        let mut any_control = false;
        let mut positional_nums: Vec<f64> = Vec::new();

        for &w in &words {
            if let Some((k, v)) = w.split_once('=') {
                let kl = k.to_ascii_lowercase();
                if kl == "hold" || kl == "dur" {
                    if let Ok(s) = v.parse::<f64>()
                        && let Ok(d) = Duration::try_from_secs_f64(s)
                    {
                        hold = Some(d.min(Duration::from_secs(600)));
                    }
                    continue;
                }
                if kl == "after" || kl == "delay" {
                    if let Ok(s) = v.parse::<f64>()
                        && let Ok(d) = Duration::try_from_secs_f64(s)
                    {
                        after = d.min(Duration::from_secs(600));
                    }
                    continue;
                }
            }
            if apply_token(w, &mut state) {
                any_control = true;
            } else if let Ok(n) = w.parse::<f64>() {
                positional_nums.push(n);
            }
        }
        if !any_control {
            return None;
        }
        if hold.is_none()
            && let Some(&s) = positional_nums.first()
            && let Ok(d) = Duration::try_from_secs_f64(s)
        {
            hold = Some(d.min(Duration::from_secs(600)));
        }
        if after.is_zero()
            && let Some(&s) = positional_nums.get(1)
            && let Ok(d) = Duration::try_from_secs_f64(s)
        {
            after = d.min(Duration::from_secs(600));
        }
        Some(LineAction::Hold(LivePad {
            from: read + after,
            hold: hold.unwrap_or(Duration::from_millis(200)),
            state,
        }))
    }

    fn pad_file_env() -> Option<std::ffi::OsString> {
        std::env::var_os("LARP_PAD_FILE")
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var_os("VICTORY_PAD_FILE").filter(|v| !v.is_empty()))
    }

    pub(super) fn apply(pads: &mut [Option<PadState>; PADS]) {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        static HOLDS: Mutex<Vec<LivePad>> = Mutex::new(Vec::new());
        static STARTED: Once = Once::new();

        let enabled = *ENABLED.get_or_init(|| pad_file_env().is_some());
        if !enabled {
            return;
        }
        STARTED.call_once(|| {
            let Some(path) = pad_file_env() else {
                return;
            };
            tracing::info!(
                file = %std::path::Path::new(&path).display(),
                "Xbox pad motions are read live from file (LARP_PAD_FILE)"
            );
            let _ = std::thread::Builder::new().name("larp-pad-file".into()).spawn(move || {
                let mut at = std::fs::metadata(&path).map_or(0, |m| m.len());
                let mut rest = String::new();
                loop {
                    std::thread::sleep(Duration::from_millis(20));
                    let Ok(mut file) = std::fs::File::open(&path) else { continue };
                    let len = file.metadata().map_or(0, |m| m.len());
                    if len < at {
                        at = 0;
                        rest.clear();
                    }
                    if len == at || file.seek(SeekFrom::Start(at)).is_err() {
                        continue;
                    }
                    let mut bytes = Vec::new();
                    let Ok(n) = file.read_to_end(&mut bytes) else { continue };
                    at += n as u64;
                    rest.push_str(&String::from_utf8_lossy(&bytes));
                    let read = Instant::now();
                    let Some(end) = rest.rfind('\n') else { continue };
                    let lines: String = rest.drain(..=end).collect();
                    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
                    for line in lines.lines() {
                        match parse_line(line, read) {
                            Some(LineAction::Clear) => holds.clear(),
                            Some(LineAction::Hold(h)) => holds.push(h),
                            Some(LineAction::PadKind(kind)) => set_pad_kind_override(kind),
                            None if !line.split('#').next().unwrap_or("").trim().is_empty() => {
                                tracing::warn!(line, "LARP_PAD_FILE: unrecognized pad command");
                            }
                            None => {}
                        }
                    }
                }
            });
        });

        let now = Instant::now();
        let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
        holds.retain(|h| now < h.from + h.hold);
        let mut combined = pads[0].unwrap_or_default();
        for h in holds.iter().filter(|h| h.from <= now) {
            combined = merge_pad(combined, h.state);
        }
        // Keep virtual slot 0 connected while LARP_PAD_FILE is active so the
        // title always sees a real Xbox gamepad even with MnK or no physical pad.
        pads[0] = Some(combined);
    }

    #[cfg(test)]
    #[test]
    fn parses_buttons_chords_and_clear() {
        let t0 = Instant::now();
        assert!(matches!(parse_line("clear", t0), Some(LineAction::Clear)));
        assert!(parse_line("# comment only", t0).is_none());
        let Some(LineAction::Hold(a)) = parse_line("A 0.25", t0) else {
            panic!("expected hold for A");
        };
        assert_eq!(a.state.buttons, A);
        assert_eq!(a.hold, Duration::from_millis(250));
        let Some(LineAction::Hold(chord)) = parse_line("hold=3.0 ly=1.0 rx=0.85 rt=1.0 btn=A+RB", t0) else {
            panic!("expected chord hold");
        };
        assert_eq!(chord.hold, Duration::from_secs(3));
        assert_eq!(chord.state.buttons, A | RIGHT_SHOULDER);
        assert!((chord.state.left_y - 1.0).abs() < 1e-6);
        assert!((chord.state.right_x - 0.85).abs() < 1e-6);
        assert!((chord.state.right_trigger - 1.0).abs() < 1e-6);
        assert_eq!(
            parse_line("connect xbox", t0),
            Some(LineAction::PadKind(Some(ConnectedPad::Xbox)))
        );
        assert_eq!(
            parse_line("connect ps4", t0),
            Some(LineAction::PadKind(Some(ConnectedPad::PlayStation)))
        );
        assert_eq!(
            parse_line("disconnect", t0),
            Some(LineAction::PadKind(Some(ConnectedPad::None)))
        );
        assert_eq!(parse_line("connect auto", t0), Some(LineAction::PadKind(None)));
    }
}

#[cfg(test)]
#[test]
fn connected_pad_maps_to_expected_prompt_styles() {
    use larp_game::prompts::Style;
    use mouse::ControlsMode::{Auto, Mnk, Pad};

    assert_eq!(ConnectedPad::None.prompt_style(Auto), Style::KeyCaps);
    assert_eq!(ConnectedPad::Xbox.prompt_style(Auto), Style::Xbox);
    assert_eq!(ConnectedPad::PlayStation.prompt_style(Auto), Style::PlayStation);

    assert_eq!(ConnectedPad::None.prompt_style(Mnk), Style::KeyCaps);
    assert_eq!(ConnectedPad::Xbox.prompt_style(Mnk), Style::KeyCaps);
    assert_eq!(ConnectedPad::PlayStation.prompt_style(Mnk), Style::KeyCaps);

    assert_eq!(ConnectedPad::None.prompt_style(Pad), Style::Xbox);
    assert_eq!(ConnectedPad::Xbox.prompt_style(Pad), Style::Xbox);
    assert_eq!(ConnectedPad::PlayStation.prompt_style(Pad), Style::PlayStation);
}

impl PadState {
    /// Whether the player actively interacted with the pad since `before`: a
    /// newly pressed button, or a stick/trigger crossing `0.5` or moving by
    /// `> 0.2` while past `0.25`. A worn stick or pedal resting off centre
    /// never steals prompts from KB+M (`WL-E4`, `61-aura` `3737df5`).
    fn moved_from(&self, before: &Self) -> bool {
        if self.buttons & !before.buttons != 0 {
            return true;
        }
        let now = [
            self.left_trigger,
            self.right_trigger,
            self.left_x,
            self.left_y,
            self.right_x,
            self.right_y,
        ];
        let was = [
            before.left_trigger,
            before.right_trigger,
            before.left_x,
            before.left_y,
            before.right_x,
            before.right_y,
        ];
        now.iter()
            .zip(was)
            .any(|(&v, w)| (v.abs() > 0.5 && w.abs() <= 0.5) || (v.abs() > 0.25 && (v - w).abs() > 0.2))
    }

    /// Whether anything on the pad is pressed or held off its rest.
    fn pressed(&self) -> bool {
        self.buttons != 0
            || [self.left_trigger, self.right_trigger, self.left_x, self.left_y, self.right_x, self.right_y]
                .iter()
                .any(|v| v.abs() > 0.25)
    }
}

/// A pad of the host's (not the script, not the keyboard) has pressed
/// something since the start.
static HOST_PAD_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct PadActivity {
    until: [AtomicU64; PADS],
    stick_down: [std::sync::atomic::AtomicBool; PADS],
    /// Rising-edge latch for analog triggers/pedals (`W11A++-16`): resting
    /// racing-wheel pedals (> 0.25) fire once and then stop renewing controller
    /// priority when `LARP_MIXED_INPUT=0`.
    trigger_down: [std::sync::atomic::AtomicBool; PADS],
}

impl PadActivity {
    const fn new() -> Self {
        Self {
            until: [const { AtomicU64::new(0) }; PADS],
            stick_down: [const { std::sync::atomic::AtomicBool::new(false) }; PADS],
            trigger_down: [const { std::sync::atomic::AtomicBool::new(false) }; PADS],
        }
    }

    fn observe(&self, slot: usize, pad: &PadState, now: u64) {
        // Rising-edge rule for analog sticks AND triggers/pedals so a held/drifting
        // stick or resting racing-wheel pedal does not keep renewing controller
        // focus over keyboard/mouse when `LARP_MIXED_INPUT=0`.
        let pushed = [pad.left_x, pad.left_y, pad.right_x, pad.right_y]
            .iter()
            .any(|v| v.abs() > 0.5);
        let was_pushed = self.stick_down[slot].swap(pushed, Ordering::Relaxed);
        let new_stick = pushed && !was_pushed;
        let trigger_pushed = pad.left_trigger > 0.25 || pad.right_trigger > 0.25;
        let was_trigger = self.trigger_down[slot].swap(trigger_pushed, Ordering::Relaxed);
        let new_trigger = trigger_pushed && !was_trigger;
        if new_stick || new_trigger || pad.buttons != 0 {
            self.until[slot].store(now.saturating_add(300_000), Ordering::Relaxed);
        }
    }

    fn gone(&self, slot: usize) {
        self.until[slot].store(0, Ordering::Relaxed);
        self.stick_down[slot].store(false, Ordering::Relaxed);
        self.trigger_down[slot].store(false, Ordering::Relaxed);
    }

    fn any_recent(&self, now: u64) -> bool {
        self.until.iter().any(|until| now < until.load(Ordering::Relaxed))
    }

    #[cfg(test)]
    fn maps_keys(&self, mode: mouse::ControlsMode, ever_used: bool, now: u64) -> bool {
        match mode {
            mouse::ControlsMode::Auto => !self.any_recent(now),
            mouse::ControlsMode::Mnk => true,
            // Preserve the legacy keyboard stand-in in pad mode.
            mouse::ControlsMode::Pad => !ever_used,
        }
    }
}

static MIXED_INPUT_INIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MIXED_INPUT_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn parse_mixed_input_env(raw: Option<&str>, mode: mouse::ControlsMode) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => mode != mouse::ControlsMode::Pad,
    }
}

/// Whether mixed-input mode bypasses the 300 ms pad-to-KB+M lockout (`LARP_MIXED_INPUT=1|0`, #66).
pub fn mixed_input_enabled() -> bool {
    if !MIXED_INPUT_INIT.load(Ordering::Acquire) {
        let on = parse_mixed_input_env(
            std::env::var("LARP_MIXED_INPUT").ok().as_deref(),
            mouse::controls_mode(),
        );
        MIXED_INPUT_ENABLED.store(on, Ordering::Relaxed);
        MIXED_INPUT_INIT.store(true, Ordering::Release);
    }
    MIXED_INPUT_ENABLED.load(Ordering::Relaxed)
}

/// Updates mixed-input lockout bypass at runtime (`#66`).
pub fn set_mixed_input_enabled(on: bool) {
    MIXED_INPUT_ENABLED.store(on, Ordering::Relaxed);
    MIXED_INPUT_INIT.store(true, Ordering::Release);
}

fn mixed_maps_keys(mode: mouse::ControlsMode, mixed: bool, pad_recent: bool, ever_used: bool) -> bool {
    match mode {
        mouse::ControlsMode::Auto => mixed || !pad_recent,
        mouse::ControlsMode::Mnk => true,
        mouse::ControlsMode::Pad => !ever_used,
    }
}

static ACTIVITY: PadActivity = PadActivity::new();

fn maps_keys() -> bool {
    if mouse::live_disabled_by_user() {
        return false;
    }
    mixed_maps_keys(
        mouse::controls_mode(),
        mixed_input_enabled(),
        ACTIVITY.any_recent(now()),
        HOST_PAD_USED.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
#[test]
fn idle_or_disconnected_pads_hand_mapped_input_back_without_stealing_it_from_another_pad() {
    use mouse::ControlsMode::{Auto, Mnk, Pad};
    let activity = PadActivity::new();
    let pressed = PadState { buttons: A, ..Default::default() };
    activity.observe(0, &PadState { left_x: 0.1, ..Default::default() }, 10);
    assert!(activity.maps_keys(Auto, false, 10));
    activity.observe(0, &pressed, 100);
    assert!(!activity.maps_keys(Auto, true, 101));
    assert!(activity.maps_keys(Mnk, true, 101));
    // Polling a held, unchanged packet renews its priority.
    activity.observe(0, &pressed, 290_100);
    activity.observe(1, &pressed, 300_000);
    activity.gone(0);
    assert!(!activity.maps_keys(Auto, true, 599_999));
    assert!(activity.maps_keys(Auto, true, 600_000));
    activity.observe(1, &pressed, 610_000);
    activity.gone(1);
    assert!(activity.maps_keys(Auto, true, 610_001));
    assert!(!activity.maps_keys(Pad, true, 610_001));
}

#[cfg(test)]
#[test]
fn camera_input_splits_from_last_input_and_edge_bits_are_masked() {
    assert_eq!(TITLE_BUTTONS & EDGE_BUTTONS_MASK, 0);
    assert_eq!(TITLE_BUTTONS & GUIDE, 0);
    note_pad_input(ConnectedPad::PlayStation);
    assert_eq!(last_input(), LastInput::PlayStationPad);
    assert_eq!(camera_input(), LastInput::PlayStationPad);
    note_camera_motion();
    assert_eq!(last_input(), LastInput::PlayStationPad);
    assert_eq!(camera_input(), LastInput::KeyboardMouse);
    note_kb_mouse();
    assert_eq!(last_input(), LastInput::KeyboardMouse);
    assert_eq!(camera_input(), LastInput::KeyboardMouse);
}

#[cfg(test)]
#[test]
fn a_held_stick_does_not_keep_renewing_controller_priority() {
    let activity = PadActivity::new();
    let pad = PadState { left_x: 0.8, ..Default::default() };
    activity.observe(0, &pad, 100);
    activity.observe(0, &pad, 290_100);
    assert!(!activity.maps_keys(mouse::ControlsMode::Auto, true, 300_099));
    assert!(activity.maps_keys(mouse::ControlsMode::Auto, true, 300_100));
}

#[cfg(test)]
#[test]
fn a_held_pedal_or_trigger_does_not_keep_renewing_controller_priority() {
    let activity = PadActivity::new();
    let pedal = PadState { left_trigger: 0.75, ..Default::default() };
    activity.observe(0, &pedal, 100);
    // Repeated polls of a resting off-zero racing-wheel pedal must not renew priority.
    activity.observe(0, &pedal, 290_100);
    assert!(!activity.maps_keys(mouse::ControlsMode::Auto, true, 300_099));
    assert!(activity.maps_keys(mouse::ControlsMode::Auto, true, 300_100));
    // Releasing then pressing again produces a fresh rising edge.
    activity.observe(0, &PadState::default(), 300_200);
    activity.observe(0, &PadState { right_trigger: 0.6, ..Default::default() }, 300_300);
    assert!(!activity.maps_keys(mouse::ControlsMode::Auto, true, 600_299));
    assert!(activity.maps_keys(mouse::ControlsMode::Auto, true, 600_300));
}

#[cfg(test)]
#[test]
fn active_pad_ignores_resting_off_center_hotas_and_follows_moved_pad() {
    let mut active = ActivePad::default();
    let hotas = PadState { left_x: 0.9, right_y: -0.8, ..PadState::default() };
    let rest = PadState::default();
    let moved = PadState { buttons: A, ..PadState::default() };
    let pads0 = [Some(hotas), Some(rest), None, None];
    assert_eq!(active.pick(&pads0), rest);
    assert_eq!(active.pick(&pads0), rest);
    let pads1 = [Some(hotas), Some(moved), None, None];
    assert_eq!(active.pick(&pads1), moved);
    let pads2 = [Some(hotas), Some(rest), None, None];
    assert_eq!(active.pick(&pads2), rest);
}

#[cfg(test)]
#[test]
fn held_at_close_only_swallows_buttons_and_keys_held_when_menu_closed() {
    let mut held = ([0; PADS], vec![0x79]);
    held.0[0] = VIEW | MENU;
    let mut pads = [None; PADS];
    pads[0] = Some(PadState {
        buttons: VIEW | MENU | A,
        right_trigger: 1.0,
        left_x: 0.4,
        ..PadState::default()
    });
    let mut keys = vec![
        KeyState { virtual_key: 0x79, ..KeyState::default() },
        KeyState { virtual_key: b'W', ..KeyState::default() },
    ];
    keep_held_at_close(&mut pads, &mut keys, &mut held);
    let p = pads[0].expect("pad");
    assert_eq!(p.buttons, A);
    assert_eq!(p.right_trigger, 1.0);
    assert_eq!(p.left_x, 0.4);
    assert_eq!(keys.iter().map(|k| k.virtual_key).collect::<Vec<_>>(), vec![b'W']);
    pads[0] = Some(PadState { buttons: MENU, ..PadState::default() });
    keep_held_at_close(&mut pads, &mut Vec::new(), &mut held);
    assert_eq!(pads[0].expect("pad").buttons, 0);
    pads[0] = Some(PadState { buttons: VIEW | MENU, ..PadState::default() });
    keep_held_at_close(&mut pads, &mut Vec::new(), &mut held);
    assert_eq!(pads[0].expect("pad").buttons, VIEW);
}
/// Per host slot: the times the host's state for it changed (its packet
/// number), since the last report.
static HOST_PACKETS: [AtomicU64; PADS] = [const { AtomicU64::new(0) }; PADS];
/// Per host slot: by how much its packet number rose, since the last
/// report (above [`HOST_PACKETS`]: the host's state changed more than once
/// between two polls).
static HOST_PACKET_STEPS: [AtomicU64; PADS] = [const { AtomicU64::new(0) }; PADS];

/// What a read of a host slot with a pad feeds besides its state, for
/// either host source: the counts of its packet number ([`HOST_PACKETS`],
/// [`HOST_PACKET_STEPS`]), a debug line per press and release, and
/// [`HOST_PAD_USED`].
#[derive(Default)]
struct Packets {
    /// The packet number last seen per slot.
    packet: [Option<u32>; PADS],
    /// Per slot, what was down when last read: XInput's button bits, and
    /// above them the two triggers past half way.
    down: [u32; PADS],
}

impl Packets {
    /// A read of `slot`: its packet number (a count of the host state's
    /// changes), what is down (in [`Packets::down`]'s layout), its state.
    fn read(&mut self, slot: usize, packet: u32, down: u32, pad: &PadState) {
        let steps = self.packet[slot].map_or(0, |before| packet.wrapping_sub(before));
        if self.packet[slot] != Some(packet) {
            self.packet[slot] = Some(packet);
            HOST_PACKETS[slot].fetch_add(1, Ordering::Relaxed);
            HOST_PACKET_STEPS[slot].fetch_add(u64::from(steps), Ordering::Relaxed);
        }
        // A line per press and release, with the log's own time: beside
        // the kernel's time for the same event (`evtest` on the pad) it
        // gives the delay below this read.
        if down != self.down[slot] {
            tracing::debug!(
                "input edge: host slot {slot} buttons {:#06x} -> {:#06x}, triggers down (left, right) {:?} -> {:?}, \
                 packet number up {steps}",
                self.down[slot] & 0xffff,
                down & 0xffff,
                (self.down[slot] >> 16 & 1, self.down[slot] >> 17 & 1),
                (down >> 16 & 1, down >> 17 & 1),
            );
            self.down[slot] = down;
        }
        ACTIVITY.observe(slot, pad, now());
        if !HOST_PAD_USED.load(Ordering::Relaxed) && pad.pressed() {
            HOST_PAD_USED.store(true, Ordering::Relaxed);
            tracing::debug!(slot, "input: first activity on a host pad");
        }
    }

    /// `slot` was found empty: the next pad there starts a count of its own.
    fn gone(&mut self, slot: usize) {
        if self.packet[slot].take().is_some() {
            self.down[slot] = 0;
            ACTIVITY.gone(slot);
        }
    }
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// The host's input.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// What sets a pad's motor speeds on the host (slot; low frequency,
    /// left; high frequency, right). Apart from the source: the host's call
    /// can block, and must not hold up the readings.
    fn rumbler(&self) -> Rumbler;
    /// Physical controller kind currently connected across all host slots.
    fn connected_pad(&self) -> ConnectedPad {
        ConnectedPad::None
    }
}

type Rumbler = Box<dyn FnMut(usize, [u16; 4]) + Send>;

/// Whether Xbox impulse trigger rumble is advertised & forwarded (`LARP_TRIGGER_RUMBLE`, default ON; `0`/`off` disables).
pub(super) fn trigger_rumble_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_TRIGGER_RUMBLE").map_or(true, |v| {
            !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

fn fallback(keys: &[KeyState]) -> PadState {
    if !mouse::mnk_enabled() {
        return PadState::default();
    }
    mouse::mnk_pad(keys)
}

/// Whether all host pads are joined into one always-connected virtual gamepad
/// on slot 0 (`LARP_MERGE_PADS=0` restores per-slot devices). Prevents analog
/// keyboards (Wooting) or reconnecting pads from dropping or hijacking slot 0.
fn merge_pads() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        std::env::var("LARP_MERGE_PADS")
            .ok()
            .as_deref()
            .map(str::trim)
            != Some("0")
    });
    *ON
}

/// The host's pads as one: every button held on any of them, each trigger its
/// furthest press, each stick the one pushed furthest.
fn merged(pads: &[Option<PadState>; PADS]) -> PadState {
    let reach = |x: f32, y: f32| x * x + y * y;
    let mut all = PadState::default();
    for pad in pads.iter().flatten() {
        all.buttons |= pad.buttons;
        all.left_trigger = all.left_trigger.max(pad.left_trigger);
        all.right_trigger = all.right_trigger.max(pad.right_trigger);
        if reach(pad.left_x, pad.left_y) > reach(all.left_x, all.left_y) {
            (all.left_x, all.left_y) = (pad.left_x, pad.left_y);
        }
        if reach(pad.right_x, pad.right_y) > reach(all.right_x, all.right_y) {
            (all.right_x, all.right_y) = (pad.right_x, pad.right_y);
        }
    }
    all
}

/// Which of the host's physical pads the player is using (`GimzzyLarp` ActivePad).
/// Prevents resting off-center HOTAS/pedals/wheels or worn secondary sticks from
/// permanently hijacking the merged gamepad: the last-moved pad owns slot 0 until
/// another pad changes buttons or moves a stick/trigger past [`PAD_MOVE`].
/// `LARP_PAD_MERGE=1` restores joining all physical pads together.
#[derive(Default)]
struct ActivePad {
    slot: Option<usize>,
    seen: [Option<PadState>; PADS],
    said: u32,
}

const PAD_MOVE: f32 = 0.15;

impl ActivePad {
    fn moved(now: &PadState, then: &PadState) -> bool {
        let pairs = [
            (now.left_trigger, then.left_trigger),
            (now.right_trigger, then.right_trigger),
            (now.left_x, then.left_x),
            (now.left_y, then.left_y),
            (now.right_x, then.right_x),
            (now.right_y, then.right_y),
        ];
        now.buttons != then.buttons || pairs.iter().any(|(a, b)| (a - b).abs() > PAD_MOVE)
    }

    fn pick(&mut self, pads: &[Option<PadState>; PADS]) -> PadState {
        let mut first_moved = None;
        let mut active_moved = false;
        for (slot, pad) in pads.iter().enumerate() {
            match (pad, self.seen[slot]) {
                (Some(now), Some(then)) => {
                    if Self::moved(now, &then) {
                        self.seen[slot] = Some(*now);
                        active_moved |= self.slot == Some(slot);
                        first_moved.get_or_insert(slot);
                    }
                }
                (Some(now), None) => self.seen[slot] = Some(*now),
                (None, _) => {
                    self.seen[slot] = None;
                    if self.slot == Some(slot) {
                        self.slot = None;
                    }
                }
            }
        }
        if let (false, Some(slot)) = (active_moved, first_moved)
            && self.slot != Some(slot)
        {
            self.slot = Some(slot);
            if self.said < 16 {
                self.said += 1;
                let others = pads.iter().flatten().count().saturating_sub(1);
                tracing::info!(slot, others, "pad: active host pad switched to last-moved controller");
            }
        }
        self.slot.and_then(|slot| pads[slot]).unwrap_or_default()
    }
}

/// The physical host pads as one: the last-moved pad ([`ActivePad`]), or all
/// joined together with `LARP_PAD_MERGE=1`. Always run BEFORE `padfile::apply`
/// so scripted `LARP_PAD_FILE` presses are never swallowed.
fn one_pad(pads: &[Option<PadState>; PADS]) -> PadState {
    static MERGE: LazyLock<bool> =
        LazyLock::new(|| std::env::var("LARP_PAD_MERGE").is_ok_and(|v| v.trim() == "1"));
    static ACTIVE: LazyLock<Mutex<ActivePad>> = LazyLock::new(Mutex::default);
    if *MERGE { merged(pads) } else { lock(&ACTIVE).pick(pads) }
}

/// A pad with the keyboard's stand-in state on top: its buttons added, and
/// a trigger or stick the keys drive taking the keys' value while held.
fn with_keys(pad: PadState, keys: &PadState) -> PadState {
    let or = |pad: f32, key: f32| if key != 0.0 { key } else { pad };
    PadState {
        buttons: pad.buttons | keys.buttons,
        left_trigger: or(pad.left_trigger, keys.left_trigger),
        right_trigger: or(pad.right_trigger, keys.right_trigger),
        left_x: or(pad.left_x, keys.left_x),
        left_y: or(pad.left_y, keys.left_y),
        right_x: or(pad.right_x, keys.right_x),
        right_y: or(pad.right_y, keys.right_y),
    }
}

/// Remappable first-person toggle key (`LARP_FIRST_PERSON_KEY`, default `F7`/`0x76`; strictly refuses `F11`/`0x7A`).
static FIRST_PERSON_KEY_VK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0x76);
/// Remappable F10 menu key (`LARP_MENU_KEY`, default `F10`/`0x79`; strictly refuses `F11`/`0x7A`).
static MENU_KEY_VK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0x79);
/// Remappable F9 overlay key (`LARP_PANEL_KEY`, default `F9`/`0x78`; strictly refuses `F11`/`0x7A`).
static PANEL_KEY_VK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0x78);
/// Strictly opt-in DualSense Wanted Stars lightbar (`LARP_DS_WANTED_LIGHTBAR=1`, default OFF; `Q-1.1`).
static DS_WANTED_LIGHTBAR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Strictly opt-in Xbox View tap-map / 400 ms hold-menu (`LARP_XBOX_VIEW_TAP_HOLD=1`, `[CLEAN-ROOM]`, default OFF).
static XBOX_VIEW_TAP_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn hotkey_vk_from_name(name: &str, default_vk: u8) -> u8 {
    match name.trim().to_ascii_lowercase().as_str() {
        "f7" => 0x76,
        "f8" => 0x77,
        "f9" => 0x78,
        "f10" => 0x79,
        "f12" => 0x7B,
        "home" => 0x24,
        "insert" | "ins" => 0x2D,
        "end" => 0x23,
        "pageup" | "pgup" => 0x21,
        "pagedown" | "pgdn" => 0x22,
        // F11 (0x7A) stays strictly reserved for profiling / HDR .lhdr.
        _ => default_vk,
    }
}

pub fn set_first_person_key(name: &str) {
    FIRST_PERSON_KEY_VK.store(hotkey_vk_from_name(name, 0x76), Ordering::Release);
}

pub fn first_person_key_vk() -> u8 {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if let Ok(v) = std::env::var("LARP_FIRST_PERSON_KEY") {
            set_first_person_key(&v);
        }
    });
    FIRST_PERSON_KEY_VK.load(Ordering::Acquire)
}

#[inline]
fn menu_key_target_vk(vk: u8, menu_vk: u8, fp_vk: u8) -> u8 {
    match vk {
        0x79 => menu_vk,
        0x76 => fp_vk,
        other => other,
    }
}

pub fn set_menu_key(name: &str) {
    MENU_KEY_VK.store(hotkey_vk_from_name(name, 0x79), Ordering::Release);
}

pub fn menu_key_vk() -> u8 {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if let Ok(v) = std::env::var("LARP_MENU_KEY") {
            set_menu_key(&v);
        }
    });
    MENU_KEY_VK.load(Ordering::Acquire)
}

pub fn set_panel_key(name: &str) {
    PANEL_KEY_VK.store(hotkey_vk_from_name(name, 0x78), Ordering::Release);
}

pub fn panel_key_vk() -> u8 {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if let Ok(v) = std::env::var("LARP_PANEL_KEY") {
            set_panel_key(&v);
        }
    });
    PANEL_KEY_VK.load(Ordering::Acquire)
}

pub fn set_wanted_lightbar(on: bool) {
    DS_WANTED_LIGHTBAR.store(on, Ordering::Release);
}

pub fn wanted_lightbar_enabled() -> bool {
    DS_WANTED_LIGHTBAR.load(Ordering::Acquire)
}

pub fn set_xbox_view_tap_hold(on: bool) {
    XBOX_VIEW_TAP_HOLD.store(on, Ordering::Release);
}

pub fn set_bt_haptics(on: bool) {
    bt_haptics::set_enabled(on);
}

pub fn xbox_view_tap_hold_enabled() -> bool {
    XBOX_VIEW_TAP_HOLD.load(Ordering::Acquire)
}

/// Clean-room Xbox View tap/hold state machine (`Q-1.1`, `W23E-3`, strictly opt-in):
/// tap (< 400 ms) pulses `VIEW` (map) on release; hold (>= 400 ms) pulses `MENU` (pause) once.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct XboxViewTapHold {
    down_since_ms: Option<u64>,
    menu_fired: bool,
}

impl XboxViewTapHold {
    pub(crate) const HOLD_MS: u64 = 400;

    /// Returns `(emit_view_tap, emit_menu_hold)`.
    pub(crate) fn step(&mut self, view_down: bool, now_ms: u64) -> (bool, bool) {
        if view_down {
            let start = *self.down_since_ms.get_or_insert(now_ms);
            if !self.menu_fired && now_ms.saturating_sub(start) >= Self::HOLD_MS {
                self.menu_fired = true;
                return (false, true);
            }
            (false, false)
        } else if let Some(_start) = self.down_since_ms.take() {
            let fired = self.menu_fired;
            self.menu_fired = false;
            (!fired, false)
        } else {
            (false, false)
        }
    }
}

/// Layer hotkeys:
/// - **F9** (on release if no chord used): cycles Off -> Simple -> Full overlay.
/// - **F9 + Arrows**: snaps F9 overlay corner (tl/tr/bl/br).
/// - **F9 + Plus / Minus**: scales F9 overlay up / down.
/// - **F9 + R**: resets 1% / 0.1% low history.
/// - **F2**: toggles Live Bottleneck Advisor (or opens `larp-native` key-rebind panel when active; **Shift + F2** toggles Advisor while `larp-native` is active).
/// - **F12**: saves non-blocking SDR `.png` / HDR `.jxr` screenshot.
/// - **Shift + F11** (or plain **F11** when no trainer menu is active): starts/stops a 10 s in-game profile capture.
/// - **Shift + 2**: copies non-blocking screenshot (`CF_DIB`) to clipboard.
fn perf_key(mut keys: Vec<KeyState>) -> Vec<KeyState> {
    use std::sync::atomic::AtomicBool;
    const F2: u8 = 0x71;
    const F6: u8 = 0x75;
    const F9: u8 = 0x78;
    const F11: u8 = 0x7A;
    const F12: u8 = 0x7B;
    const CTRL: u8 = 0x11;
    const LCTRL: u8 = 0xA2;
    const RCTRL: u8 = 0xA3;
    const SHIFT: u8 = 0x10;
    const LSHIFT: u8 = 0xA0;
    const RSHIFT: u8 = 0xA1;
    const KEY_2: u8 = b'2';
    const KEY_3: u8 = b'3';
    const KEY_R: u8 = b'R';
    const LEFT_VK: u8 = 0x25;
    const UP_VK: u8 = 0x26;
    const RIGHT_VK: u8 = 0x27;
    const DOWN_VK: u8 = 0x28;
    const PLUS_VK: u8 = 0xBB;
    const ADD_VK: u8 = 0x6B;
    const MINUS_VK: u8 = 0xBD;
    const SUB_VK: u8 = 0x6D;

    static F9_HELD: AtomicBool = AtomicBool::new(false);
    static F9_CHORD: AtomicBool = AtomicBool::new(false);
    static CORNER_R: AtomicBool = AtomicBool::new(false);
    static CORNER_B: AtomicBool = AtomicBool::new(false);
    static F2_HELD: AtomicBool = AtomicBool::new(false);
    static F6_HELD: AtomicBool = AtomicBool::new(false);
    static F11_HELD: AtomicBool = AtomicBool::new(false);
    static F12_HELD: AtomicBool = AtomicBool::new(false);
    static CLIP_HELD: AtomicBool = AtomicBool::new(false);
    static SPOT_HELD: AtomicBool = AtomicBool::new(false);
    static CHORD_EDGE: [AtomicBool; 7] = [const { AtomicBool::new(false) }; 7];

    let has = |vk: u8| keys.iter().any(|k| k.virtual_key == vk);
    let shift = has(SHIFT) || has(LSHIFT) || has(RSHIFT);

    // F2 Live Bottleneck Advisor (yield plain F2 to `larp-native`'s binding panel when active; Shift+F2 stays available)
    let advisor_key = has(F2) && (shift || (!crate::native::enabled() && !crate::native::phone_only()));
    if F2_HELD.swap(advisor_key, Ordering::Relaxed) != advisor_key && advisor_key {
        larp_gpu::overlay::perf::toggle_advisor();
    }

    // F6 DLSS 5 Neural Rendering live toggle (eligible official signed Feature 18)
    let dlss_nr_eligible = larp_gpu::dlssnr::is_eligible();
    let f6 = dlss_nr_eligible && has(F6);
    if F6_HELD.swap(f6, Ordering::Relaxed) != f6 && f6 {
        larp_gpu::dlssnr::toggle_live();
    }

    // F12 captures a privacy-scrubbed diagnostic bug bundle (burst PNGs + player/camera/weather + 5 min logs).
    // Shift+F12 retains bare screenshot (.png + HDR .jxr); Ctrl+F12 remains an alias in settings::menu.
    let ctrl = has(CTRL) || has(LCTRL) || has(RCTRL);
    let alt = has(0x12) || has(0xA4) || has(0xA5);
    let f12 = has(F12) && !ctrl && !alt;
    if F12_HELD.swap(f12, Ordering::Relaxed) != f12 && f12 {
        if shift {
            larp_gpu::screenshot::ask();
        } else {
            crate::settings::request_bug_bundle_hotkey();
        }
    }

    // Shift+2 clipboard screenshot (CF_DIB)
    let clip = shift && has(KEY_2);
    if CLIP_HELD.swap(clip, Ordering::Relaxed) != clip && clip {
        larp_gpu::screenshot::ask_clipboard();
    }

    // Shift+3 copy live `visual.txt` spot line to clipboard (only when `LARP_BENCH` is active)
    let spot = larp_gpu::bench_ipc::is_active() && shift && has(KEY_3);
    if SPOT_HELD.swap(spot, Ordering::Relaxed) != spot && spot {
        let _ = larp_gpu::bench_ipc::copy_visual_spot_line();
    }

    // Shift+F11 (always) or plain F11 (when trainer is inactive): in-game profile capture
    let profile_take = has(F11) && (shift || !super::trainer());
    if F11_HELD.swap(profile_take, Ordering::Relaxed) != profile_take && profile_take {
        crate::profile::key();
    }

    let panel_vk = panel_key_vk();
    // F9 (or remapped LARP_PANEL_KEY, never F11) overlay cycle + chords
    let f9 = has(panel_vk);
    let was_f9 = F9_HELD.swap(f9, Ordering::Relaxed);
    if f9 {
        let edges = [
            has(LEFT_VK),
            has(RIGHT_VK),
            has(UP_VK),
            has(DOWN_VK),
            has(PLUS_VK) || has(ADD_VK),
            has(MINUS_VK) || has(SUB_VK),
            has(KEY_R),
        ];
        for (i, down) in edges.into_iter().enumerate() {
            if CHORD_EDGE[i].swap(down, Ordering::Relaxed) != down && down {
                F9_CHORD.store(true, Ordering::Relaxed);
                match i {
                    0 => {
                        CORNER_R.store(false, Ordering::Relaxed);
                        larp_gpu::overlay::perf::set_corner(false, CORNER_B.load(Ordering::Relaxed));
                    }
                    1 => {
                        CORNER_R.store(true, Ordering::Relaxed);
                        larp_gpu::overlay::perf::set_corner(true, CORNER_B.load(Ordering::Relaxed));
                    }
                    2 => {
                        CORNER_B.store(false, Ordering::Relaxed);
                        larp_gpu::overlay::perf::set_corner(CORNER_R.load(Ordering::Relaxed), false);
                    }
                    3 => {
                        CORNER_B.store(true, Ordering::Relaxed);
                        larp_gpu::overlay::perf::set_corner(CORNER_R.load(Ordering::Relaxed), true);
                    }
                    4 => larp_gpu::overlay::perf::step_scale(2),
                    5 => larp_gpu::overlay::perf::step_scale(-2),
                    6 => larp_gpu::overlay::perf::reset_lows(),
                    _ => {}
                }
            }
        }
    } else {
        for e in &CHORD_EDGE {
            e.store(false, Ordering::Relaxed);
        }
        if was_f9 && !F9_CHORD.swap(false, Ordering::Relaxed) {
            larp_gpu::overlay::perf::toggle();
        }
    }

    let panel_owns_f2 = crate::native::enabled() || crate::native::phone_only();
    keys.retain(|k| {
        !matches!(k.virtual_key, F12)
            && k.virtual_key != panel_vk
            && !(k.virtual_key == F2 && (shift || !panel_owns_f2))
            && !(dlss_nr_eligible && k.virtual_key == F6)
            && !(clip && k.virtual_key == KEY_2)
            && !(spot && k.virtual_key == KEY_3)
            && !(profile_take && k.virtual_key == F11)
    });
    keys
}

/// Diagnostics: F7 captures the next frame with its targets
/// (`larp_gpu::capture::key`); F8, while the pass recorder is on
/// (`larp_gpu::passrec`), starts or stops its continuous recording. The
/// title is not given a key taken here.
#[cfg(feature = "diagnostics")]
fn record_keys(mut keys: Vec<KeyState>) -> Vec<KeyState> {
    const KEYS: [u8; 2] = [0x76, 0x77];
    static HELD: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];
    let taken = [true, larp_gpu::passrec::on()];
    for (i, key) in KEYS.into_iter().enumerate() {
        if !taken[i] {
            continue;
        }
        let held = keys.iter().any(|k| k.virtual_key == key);
        if HELD[i].swap(held, Ordering::Relaxed) != held && held {
            if i == 0 {
                larp_gpu::capture::key();
            } else {
                larp_gpu::passrec::key();
            }
        }
    }
    keys.retain(|k| !KEYS.iter().zip(taken).any(|(&key, taken)| taken && k.virtual_key == key));
    keys
}

/// What [`menu_input`] keeps from the title after the settings menu closes (`jaxe`):
/// per pad the buttons, and the keys, held at the close and not let go since.
static HELD_AT_CLOSE: Mutex<([u32; PADS], Vec<u8>)> = Mutex::new(([0; PADS], Vec::new()));
static HELD_AT_CLOSE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn keep_held_at_close(
    pads: &mut [Option<PadState>; PADS],
    keys: &mut Vec<KeyState>,
    held: &mut ([u32; PADS], Vec<u8>),
) {
    let (buttons, vks) = held;
    for (pad, mask) in pads.iter_mut().zip(buttons.iter_mut()) {
        match pad {
            Some(pad) => {
                *mask &= pad.buttons;
                pad.buttons &= !*mask;
            }
            None => *mask = 0,
        }
    }
    vks.retain(|vk| keys.iter().any(|k| k.virtual_key == *vk));
    if !vks.is_empty() {
        keys.retain(|k| !vks.contains(&k.virtual_key));
    }
}

/// The settings menu's share of a poll (`crate::settings`): the actions
/// held on the host's pads and keyboard. While the menu takes the input
/// the title gets pads at rest and no keys; once closed, only the specific
/// buttons/keys still held at close wait for their release (`jaxe`).
fn menu_input(
    mut pads: [Option<PadState>; PADS],
    mut keys: Vec<KeyState>,
) -> (bool, [Option<PadState>; PADS], Vec<KeyState>) {
    use crate::settings as menu;
    // Virtual keys: F10, F7, the arrows, Enter, Escape, Tab, Page Up, Page Down,
    // Q and E (the tabs of the new look), Space and F (back to the default:
    // the row, the tab).
    const KEYS: [(u8, u32); 15] = [
        (0x79, menu::TOGGLE),
        (0x76, menu::FIRST_PERSON),
        (0x26, menu::UP),
        (0x28, menu::DOWN),
        (0x25, menu::LEFT),
        (0x27, menu::RIGHT),
        (0x0D, menu::CONFIRM),
        (0x1B, menu::BACK),
        (0x09, menu::NEXT_PAGE),
        (0x21, menu::PREV_PAGE),
        (0x22, menu::NEXT_PAGE),
        (0x51, menu::PREV_PAGE),
        (0x45, menu::NEXT_PAGE),
        (0x20, menu::RESET),
        (0x46, menu::RESET_ALL),
    ];
    const BUTTONS: [(u32, u32); 10] = [
        (UP, menu::UP),
        (DOWN, menu::DOWN),
        (LEFT, menu::LEFT),
        (RIGHT, menu::RIGHT),
        (A, menu::CONFIRM),
        (B, menu::BACK),
        (LEFT_SHOULDER, menu::PREV_PAGE),
        (RIGHT_SHOULDER, menu::NEXT_PAGE),
        (X, menu::RESET),
        (Y, menu::RESET_ALL),
    ];
    let menu_vk = menu_key_vk();
    let fp_vk = first_person_key_vk();
    let mut held = KEYS
        .iter()
        .filter(|(vk, _)| {
            let target = menu_key_target_vk(*vk, menu_vk, fp_vk);
            keys.iter().any(|k| k.virtual_key == target)
        })
        .fold(0, |all, (_, action)| all | action);
    let key_f10 = keys.iter().any(|k| k.virtual_key == menu_vk);
    let mut toggle_guide = false;
    let mut toggle_lb_rb_view = false;
    let mut raw_pad_buttons = 0u32;
    for pad in pads.iter().flatten() {
        raw_pad_buttons |= pad.buttons;
        // Controller toggle for the F10 settings menu:
        // Xbox Guide / PS / Switch Home (`ae21fca`), and (when `LARP_OVERLAY_PAD_CHORD`
        // is enabled, default ON) LB+RB+View. `View+Menu` (Start+Select) is reserved
        // for the VIper mod menu when loaded with `pad_menu_chord = "View+Menu"`.
        const CHORD_BUMPERS_VIEW: u32 = LEFT_SHOULDER | RIGHT_SHOULDER | VIEW;
        let guide_hit = (pad.buttons & GUIDE) != 0;
        let pad_chord = overlay_pad_chord_enabled()
            && (pad.buttons & CHORD_BUMPERS_VIEW) == CHORD_BUMPERS_VIEW;
        if guide_hit || pad_chord {
            toggle_guide |= guide_hit;
            toggle_lb_rb_view |= pad_chord;
            held |= menu::TOGGLE;
        }
        held |= BUTTONS.iter().filter(|(bit, _)| pad.buttons & bit != 0).fold(0, |all, (_, action)| all | action);
        // The left stick as a d-pad.
        for (on, action) in [(pad.left_y > 0.5, menu::UP), (pad.left_y < -0.5, menu::DOWN), (pad.left_x < -0.5, menu::LEFT), (pad.left_x > 0.5, menu::RIGHT)] {
            if on {
                held |= action;
            }
        }
    }
    let pad_pressed = pads.iter().flatten().any(PadState::pressed);
    let pad_buttons = pads.iter().flatten().any(|p| p.buttons != 0);
    if pad_pressed || !keys.is_empty() {
        menu::from_pad(pad_pressed && keys.is_empty());
    }
    let mut raw_vks_buf = [0u8; 32];
    let mut raw_vks_len = 0usize;
    for k in &keys {
        if raw_vks_len < raw_vks_buf.len() {
            raw_vks_buf[raw_vks_len] = mouse::canonical_rebind_vk(k);
            raw_vks_len += 1;
        }
    }
    let raw_vks = &raw_vks_buf[..raw_vks_len];
    let anything = !keys.is_empty() || pad_buttons;
    let was_open = menu::is_open();
    let taken = menu::input_with_keys(held, anything, raw_vks);
    let now_open = menu::is_open();
    if !was_open && now_open {
        let source = match (key_f10, toggle_guide, toggle_lb_rb_view) {
            (true, false, false) => "key_f10",
            (false, true, false) => "guide_bit",
            (false, false, true) => "lb_rb_view",
            (false, false, false) => "other",
            _ => "multi",
        };
        tracing::info!(
            source,
            key_f10,
            guide_bit = toggle_guide,
            lb_rb_view = toggle_lb_rb_view,
            raw_buttons = format_args!("{raw_pad_buttons:#06x}"),
            "settings: F10 menu opened"
        );
    }
    let closing = was_open && !now_open;
    if closing {
        let mut held_at_close = lock(&HELD_AT_CLOSE);
        held_at_close.0 = pads.map(|p| p.map_or(0, |p| p.buttons));
        held_at_close.1.clear();
        held_at_close.1.extend_from_slice(raw_vks);
        HELD_AT_CLOSE_ACTIVE.store(
            held_at_close.0.iter().any(|&b| b != 0) || !held_at_close.1.is_empty(),
            Ordering::Release,
        );
        if taken {
            return (true, pads, keys);
        }
        keep_held_at_close(&mut pads, &mut keys, &mut held_at_close);
        HELD_AT_CLOSE_ACTIVE.store(
            held_at_close.0.iter().any(|&b| b != 0) || !held_at_close.1.is_empty(),
            Ordering::Release,
        );
        return (false, pads, keys);
    }
    if taken {
        return (true, pads, keys);
    }
    // Wire the Berry Espresso F2 native-controls binding panel (`larp-native`) when F10 is closed.
    // Plain F2 toggles the panel; Shift+F2 stays reserved for the Live Bottleneck Advisor.
    if !menu::is_open() && (crate::native::enabled() || crate::native::phone_only()) {
        let shift = keys
            .iter()
            .any(|k| matches!(k.virtual_key, 0x10 | 0xA0 | 0xA1));
        let mut panel_held = held & !menu::TOGGLE;
        if !shift && keys.iter().any(|k| k.virtual_key == crate::native::menu_key()) {
            panel_held |= menu::TOGGLE;
        }
        if crate::settings::panel::poll(panel_held, raw_vks) {
            return (true, pads, keys);
        }
    }
    if HELD_AT_CLOSE_ACTIVE.load(Ordering::Acquire) {
        let mut held_at_close = lock(&HELD_AT_CLOSE);
        keep_held_at_close(&mut pads, &mut keys, &mut held_at_close);
        if held_at_close.0.iter().all(|&b| b == 0) && held_at_close.1.is_empty() {
            HELD_AT_CLOSE_ACTIVE.store(false, Ordering::Release);
        }
    }
    (false, pads, keys)
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..4].copy_from_slice(b"larp");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low, high, left-trigger, right-trigger (`0xF`) when trigger rumble or PlayStation is enabled.
            // Stand-in device (`FALLBACK`) also advertises rumble motors for a pad that takes it over (`#6779`).
            rumble_motors: if index < PADS || (index == FALLBACK && grace::switch_on()) {
                if trigger_rumble_enabled() || (!parity() && playstation::enabled()) { 0xF } else { 0x3 }
            } else {
                0
            },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    mapped: bool,
    grace: grace::Grace,
    drop_pause: drop_pause::DropPause,
    takeover: takeover::Takeover,
    view_chords: [ViewChord; PADS],
    view_tap_hold: [XboxViewTapHold; PADS],
    view_tap_pulse: [(u32, u64); PADS],
    pad_pressure: [mouse::PadPressure; PADS],
    taps: [taps::Taps; FALLBACK + 1],
    pad_taps: [taps::PadTaps; FALLBACK + 1],
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
    /// 2-epoch RCU deferred retirement queues so lock-free `current_reading()`
    /// never races with `history.pop_front()` drops (`V3-2.9`).
    retired_prev: Vec<Ref>,
    retired_cur: Vec<Ref>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// Sets motor speeds on the host; taken by the rumble thread alone.
    rumbler: Mutex<Rumbler>,
    /// The 4 motor levels the title asked for last on each pad, packed as
    /// `low | (high << 16) | (left_trigger << 32) | (right_trigger << 48)`.
    rumble: [AtomicU64; PADS],
    /// Bitmask of pad slots with an unread rumble update (`1 << slot`).
    rumble_dirty: std::sync::atomic::AtomicU8,
    /// Event-driven wakeup for the rumble thread so it sleeps completely when idle.
    rumble_pending: Mutex<bool>,
    rumble_wake: Condvar,
    /// Lock-free published latest reading snapshot per slot (`V3-2.9`), protected
    /// from premature drop by the 2-epoch RCU `latest_epoch` / `retire_guard`.
    latest: [AtomicPtr<Reading>; DEVICES],
    latest_connected: [AtomicBool; DEVICES],
    latest_seq: [AtomicU64; DEVICES],
    latest_epoch: AtomicU64,
    retire_guard: [AtomicU32; 2],
    /// Lock-free tap read acknowledgements (`0x8000_0000 | seen_bits`) written by
    /// `current_reading()` and drained by the poll thread prior to `taps[slot].poll()`.
    tap_reads: [AtomicU32; FALLBACK + 1],
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

static ACTIVE_HUB: std::sync::OnceLock<&'static Hub> = std::sync::OnceLock::new();

pub(super) fn wake_rumble_for_feedback_change() {
    if let Some(hub) = ACTIVE_HUB.get() {
        for slot in &hub.rumble {
            slot.store(0, Ordering::Relaxed);
        }
        hub.rumble_dirty.store((1u8 << PADS) - 1, Ordering::Release);
        let mut pending = lock(&hub.rumble_pending);
        *pending = true;
        hub.rumble_wake.notify_one();
    }
}

impl Hub {
    fn new(source: Box<dyn Source>) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            rumbler: Mutex::new(source.rumbler()),
            rumble: [const { AtomicU64::new(0) }; PADS],
            rumble_dirty: std::sync::atomic::AtomicU8::new(0),
            rumble_pending: Mutex::new(false),
            rumble_wake: Condvar::new(),
            latest: [const { AtomicPtr::new(std::ptr::null_mut()) }; DEVICES],
            latest_connected: [const { AtomicBool::new(false) }; DEVICES],
            latest_seq: [const { AtomicU64::new(0) }; DEVICES],
            latest_epoch: AtomicU64::new(0),
            retire_guard: [const { AtomicU32::new(0) }; 2],
            tap_reads: [const { AtomicU32::new(0) }; FALLBACK + 1],
            source: Mutex::new(source),
            state: Mutex::new(State {
                mapped: true,
                grace: grace::Grace::new(grace::from_env()),
                drop_pause: Default::default(),
                takeover: Default::default(),
                view_chords: [ViewChord::default(); PADS],
                view_tap_hold: [XboxViewTapHold::default(); PADS],
                view_tap_pulse: [(0, 0); PADS],
                pad_pressure: Default::default(),
                taps: Default::default(),
                pad_taps: Default::default(),
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
                retired_prev: Vec::new(),
                retired_cur: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source);
        let _ = ACTIVE_HUB.set(hub);
        larp_gpu::on_every_report(stats::report);
        larp_gpu::queue::on_present(stats::presented);
        hub.poll();
        std::thread::spawn(move || {
            larp_tracy::thread_name("gameinput: poll");
            // Keep 500 Hz input polling at normal thread priority across all cores
            // so NORMAL-priority shader compile burst workers never starve HID polling.
            let interval = poll_interval();
            let mut unfocused_since: Option<Instant> = None;
            loop {
                let is_focused = host::focused();
                let unfocused_for = if is_focused {
                    unfocused_since = None;
                    Duration::ZERO
                } else {
                    let start = *unfocused_since.get_or_insert_with(Instant::now);
                    start.elapsed()
                };
                std::thread::sleep(idle_poll_interval(interval, is_focused, unfocused_for));
                hub.poll();
            }
        });
        std::thread::spawn(move || {
            larp_tracy::thread_name("gameinput: rumble");
            loop {
                {
                    let mut pending = lock(&hub.rumble_pending);
                    while !*pending {
                        pending = hub
                            .rumble_wake
                            .wait(pending)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                    *pending = false;
                }
                hub.rumble();
            }
        });
        hub
    }

    /// Sets on the host the motor levels the title asked for since the last
    /// time, the newest per pad. When `LARP_MERGE_PADS` is on, slot 0 is the
    /// single merged pad so its rumble reaches whichever host slot holds the pad.
    fn rumble(&self) {
        let dirty = self.rumble_dirty.swap(0, Ordering::AcqRel);
        if dirty == 0 {
            return;
        }
        let muted = !Feedback::current().enabled();
        let unpack = |packed: u64| -> [u16; 4] {
            if muted {
                return [0; 4];
            }
            [
                packed as u16,
                (packed >> 16) as u16,
                (packed >> 32) as u16,
                (packed >> 48) as u16,
            ]
        };
        if merge_pads() {
            if dirty & 1 != 0 {
                let motors = unpack(self.rumble[0].load(Ordering::Acquire));
                let mut rumbler = lock(&self.rumbler);
                for slot in 0..PADS {
                    rumbler(slot, motors);
                }
            }
            return;
        }
        for (slot, wanted) in self.rumble.iter().enumerate() {
            if dirty & (1 << slot) != 0 {
                let motors = unpack(wanted.load(Ordering::Acquire));
                (lock(&self.rumbler))(slot, motors);
            }
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        stats::poll_begins();
        let (pads, keys, pad_kind) = {
            let asked = Instant::now();
            let mut source = lock(&self.source);
            let wait = asked.elapsed();
            let physical: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            let pad_kind = source.connected_pad();
            // Run `ActivePad` ONLY on physical host pads before `padfile::apply` so a
            // resting off-center HOTAS/pedal cannot hijack slot 0 while `LARP_PAD_FILE`
            // commands still land immediately without being treated as a cold baseline.
            let mut pads = if merge_pads() {
                let mut out = [None; PADS];
                if physical.iter().any(Option::is_some) {
                    out[0] = Some(one_pad(&physical));
                }
                out
            } else {
                physical
            };
            padfile::apply(&mut pads);
            // `LARP_TRAINER=1`: publish host pad buttons to Z-ROX's shared page and hold menu buttons while open.
            let all_buttons = pads.iter().flatten().fold(0u32, |b, p| b | p.buttons);
            let held_by_trainer = menu_share::exchange(all_buttons);
            if held_by_trainer != 0 {
                for pad in pads.iter_mut().flatten() {
                    pad.buttons &= !held_by_trainer;
                }
            }
            let typed = Instant::now();
            let keys = source.keys();
            stats::poll_host(wait, typed.elapsed());
            (pads, keys, pad_kind)
        };
        // Track live input device transitions for `LARP_PROMPTS=auto` using
        // edge-triggered `PadState::moved_from` (`WL-E4`, `61-aura` `3737df5`) so
        // a worn stick or resting pedal never steals prompts from KB+M.
        let merged_now = one_pad(&pads);
        let pad_has_any = pads.iter().any(Option::is_some);
        let (pad_active, pad_resting) = {
            static PREV_PAD: Mutex<PadState> = Mutex::new(PadState {
                buttons: 0,
                left_trigger: 0.0,
                right_trigger: 0.0,
                left_x: 0.0,
                left_y: 0.0,
                right_x: 0.0,
                right_y: 0.0,
            });
            let mut prev = lock(&PREV_PAD);
            let moved = pad_has_any && merged_now.moved_from(&prev);
            let resting = pad_has_any && merged_now.pressed();
            *prev = if pad_has_any { merged_now } else { PadState::default() };
            (moved, resting)
        };
        note_resting_pad(&merged_now, pad_active, pad_resting);
        if pad_active {
            note_pad_input(pad_kind);
            keep_screen_awake();
            #[cfg(windows)]
            pad_cursor::on_controller_gesture();
            menumouse::on_pad_activity();
        }
        let keys = keyhold::filter(keys);
        let pre_hotkey_len = keys.len();
        let panel_vk = panel_key_vk();
        let menu_vk = menu_key_vk();
        let f9_held = keys.iter().any(|k| k.virtual_key == panel_vk);
        #[cfg(feature = "diagnostics")]
        let keys = record_keys(keys);
        let keys = perf_key(keys);
        // Feed raw pre-remap buttons to `padcfg` (for live F10 > Pad rebinding) and `menu_input`,
        // then apply button swap permutation + deadzone + mask host-only `GUIDE` ONLY for the title!
        padcfg::set_menu_raw(pads.iter().flatten().fold(0u32, |b, p| b | p.buttons));
        let (menu_taken, pads, keys) = menu_input(pads, keys);
        let consumed_hotkey = keys.len() < pre_hotkey_len;
        if !pad_active
            && !menu_taken
            && has_gameplay_kb_input(&keys, consumed_hotkey, f9_held, panel_vk, menu_vk, |vk| {
                viper_chord::is_synthetic_vk(vk, Instant::now())
            })
        {
            note_kb_mouse();
        }
        sync_live_prompts(pad_kind);
        let mut pads = padcfg::apply(pads);
        for pad in pads.iter_mut().flatten() {
            pad.buttons &= TITLE_BUTTONS;
        }
        let blocked = menu_taken || larp_gpu::pipeline::holding_input();
        if crate::native::enabled() {
            // Native PC controls own KBM bindings; keep all physical controllers
            // (DualSense/DS4/Switch Pro/XInput, BT haptics, padcfg, triggers) live.
            crate::native::set_blocked(blocked);
            crate::native::set_pad_buttons(
                pads.iter().flatten().map(|p| (p.buttons, p.left_trigger, p.right_trigger)),
            );
            crate::native::set_pad_sticks(
                pads.iter().flatten().map(|p| [p.left_x, p.left_y, p.right_x, p.right_y]),
            );
        }
        let (events, zero_slots) = self.state().poll(self, pads, keys, blocked);
        if zero_slots.iter().any(Option::is_some) {
            self.zero_rumble_slots(&zero_slots);
        }
        stats::polled();
        self.deliver(events);
    }

    /// Immediately sends a zero-rumble stop packet to any slot transitioning
    /// into or out of takeover (`W18A-8`, `02-larpcity b2d062162`).
    fn zero_rumble_slots(&self, slots: &[Option<usize>; 2]) {
        let mut mask = 0u8;
        for slot in slots.iter().copied().flatten() {
            if slot < PADS {
                self.rumble[slot].store(0, Ordering::Release);
                mask |= 1u8 << slot;
                note_takeover_rumble_zeroed();
            }
        }
        if mask == 0 {
            return;
        }
        if !parity() {
            haptics::set_rumble(0.0, 0.0);
            if playstation::enabled() {
                playstation::set_levels(Feedback::current(), 0.0, 0.0);
            }
        }
        self.rumble_dirty.fetch_or(mask, Ordering::Release);
        let mut pending = lock(&self.rumble_pending);
        *pending = true;
        self.rumble_wake.notify_one();
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        hub: &Hub,
        mut pads: [Option<PadState>; PADS],
        mut keys: Vec<KeyState>,
        blocked: bool,
    ) -> (Vec<Event>, [Option<usize>; 2]) {
        let devices = &hub.devices;
        // Drain lock-free tap read acknowledgements recorded by `current_reading()` (`V3-2.9`, `#1619`).
        for (slot, pending) in hub.tap_reads.iter().enumerate() {
            let v = pending.swap(0, Ordering::AcqRel);
            if (v & 0x8000_0000) != 0 {
                let (kbm_bits, pad_bits) = taps::decode_read_ack(v);
                self.taps[slot].read_bits(kbm_bits);
                self.pad_taps[slot].read_bits(pad_bits);
            }
        }
        let now = now();
        let now_inst = Instant::now();
        let mut events = std::mem::take(&mut self.pending);
        #[cfg(windows)]
        mouse::retake_after_release();
        let pressure_mode = mouse::pad_partial_trigger_mode();
        let pad_chord = overlay_pad_chord_enabled();
        let viper_start_select = pad_chord && viper_chord::active();
        viper_chord::tick_pending_keyup(now_inst);
        if blocked {
            pads = pads.map(|p| p.map(|_| PadState::default()));
            self.pad_pressure = Default::default();
            keys.clear();
        } else {
            let mut trigger_viper = false;
            let now_ms = now / 1000;
            let tap_hold_on = xbox_view_tap_hold_enabled();
            for (slot, pad) in pads.iter_mut().enumerate() {
                match pad {
                    Some(p) => {
                        *p = self.pad_pressure[slot].apply(*p, pressure_mode, false);
                        if tap_hold_on {
                            let (emit_view, emit_menu) =
                                self.view_tap_hold[slot].step((p.buttons & VIEW) != 0, now_ms);
                            p.buttons &= !VIEW;
                            if emit_view {
                                self.view_tap_pulse[slot] = (VIEW, now_ms.saturating_add(60));
                            } else if emit_menu {
                                self.view_tap_pulse[slot] = (MENU, now_ms.saturating_add(60));
                            }
                            let (pulse_bit, until_ms) = self.view_tap_pulse[slot];
                            if pulse_bit != 0 && now_ms < until_ms {
                                p.buttons |= pulse_bit;
                            } else if pulse_bit != 0 {
                                self.view_tap_pulse[slot] = (0, 0);
                            }
                        } else {
                            self.view_tap_hold[slot] = XboxViewTapHold::default();
                            self.view_tap_pulse[slot] = (0, 0);
                        }
                        if pad_chord {
                            // Hold standalone View (and Menu when VIper owns View+Menu)
                            // 100 ms so `LB+RB+View` (F10) and `Start+Select` (VIper)
                            // do not leak map/pause to the title behind either menu.
                            let (buttons, fired) =
                                self.view_chords[slot].step(p.buttons, p.buttons, now_inst, viper_start_select);
                            p.buttons = buttons;
                            trigger_viper |= fired;
                        } else {
                            self.view_chords[slot] = ViewChord::default();
                        }
                    }
                    None => {
                        self.pad_pressure[slot] = mouse::PadPressure::default();
                        self.view_chords[slot] = ViewChord::default();
                        self.view_tap_hold[slot] = XboxViewTapHold::default();
                        self.view_tap_pulse[slot] = (0, 0);
                    }
                }
            }
            if trigger_viper {
                viper_chord::on_start_select(now_inst);
            }
        }
        let native_active = crate::native::enabled();
        let mnk_disabled = mouse::live_disabled_by_user();
        let truekeys = mouse::truekeys_active();
        if mnk_disabled {
            // F10 M&K disabled (#86): release latched virtual pad/tap state immediately;
            // keep keyboard keys unstripped when TrueKeys or larp-native owns native PC input (#117).
            if !truekeys && !native_active {
                keys.clear();
            }
            self.taps = Default::default();
            mouse::clear_latched_input();
        }
        let mapped = !blocked && !mnk_disabled && !native_active && maps_keys();
        if std::mem::replace(&mut self.mapped, mapped) != mapped {
            // Relative mouse packets received during the other device's turn
            // must not all become one turn of the camera on hand-off.
            if mapped {
                mouse::discard_motion();
            } else {
                if mnk_disabled {
                    mouse::clear_latched_input();
                } else {
                    mouse::clear_latched_state();
                }
                self.taps = Default::default();
            }
        }
        let typed = if mapped { fallback(&keys) } else { PadState::default() };
        let capture = mapped && mouse::mouse_captured();
        if merge_pads() {
            let keys_pad = self.taps[0].poll(typed, capture, now);
            let source = pads.iter().position(Option::is_some);
            let raw_pad = merged(&pads);
            let buffered_pad = self.pad_taps[0].poll(raw_pad, source, !blocked && source.is_some(), now);
            let pad = with_keys(buffered_pad, &keys_pad);
            self.update(hub, devices, 0, Some(Value::Pad(pad)), now, &mut events);
            for slot in 1..=FALLBACK {
                self.pad_taps[slot] = taps::PadTaps::default();
                self.update(hub, devices, slot, None, now, &mut events);
            }
        } else {
            // DS4Windows / Steam Input / ViGEm virtual-pad grace period (`26-mandy`),
            // controller-disconnected hold (`#6582`), and seamless stand-in takeover (`#6779`).
            let mut pads = self.grace.poll(pads, now_inst);
            let any_pad = pads.iter().any(Option::is_some);
            let held_back = self.grace.on()
                && self.drop_pause.poll(drop_pause::Seen {
                    any_pad,
                    last: last_input(),
                    blocked: blocked || larp_gpu::pipeline::compiling_or_holding_input(),
                });
            let own = std::array::from_fn(|slot| self.slots[slot].connected);
            let (taken_over, zero_slots) = if self.grace.on() {
                self.takeover
                    .poll_transition(&mut pads, own, self.slots[FALLBACK].connected)
            } else {
                (None, [None, None])
            };
            let fallback = taken_over.or_else(|| (!any_pad && !held_back).then(PadState::default));
            for (slot, pad) in pads.into_iter().chain([fallback]).enumerate() {
                // The keyboard also presses every connected pad: hosts list
                // pads that press nothing (a keyboard's analog-joystick
                // interface, a virtual copy of a pad), and with one listed the
                // stand-in is gone, so a title waiting on "its" pad (at its
                // start screen) never heard the keyboard.
                let keys = self.taps[slot].poll(typed, capture && pad.is_some(), now);
                let pad = match pad {
                    Some(p) => {
                        let source = if slot < PADS {
                            Some(slot)
                        } else {
                            self.takeover.slot()
                        };
                        let p = self.pad_taps[slot].poll(p, source, !blocked && source.is_some(), now);
                        Some(with_keys(p, &keys))
                    }
                    None => {
                        self.pad_taps[slot] = taps::PadTaps::default();
                        None
                    }
                };
                self.update(hub, devices, slot, pad.map(Value::Pad), now, &mut events);
            }
            let title_keys = if mouse::mnk_enabled() || truekeys || native_active {
                keys
            } else {
                Vec::new()
            };
            self.update(hub, devices, KEYBOARD, Some(Value::Keys(title_keys)), now, &mut events);
            self.advance_rcu_epoch(hub);
            return (events, zero_slots);
        }
        let title_keys = if mouse::mnk_enabled() || truekeys || native_active {
            keys
        } else {
            Vec::new()
        };
        self.update(hub, devices, KEYBOARD, Some(Value::Keys(title_keys)), now, &mut events);
        self.advance_rcu_epoch(hub);
        (events, [None, None])
    }

    /// Advances the 2-epoch RCU retirement queues once no reader holds `prev_ep`.
    /// Paired with `pin_rcu_epoch()` via `SeqCst` so a preempted reader can never
    /// observe a reclaimed `Reading` from an earlier epoch (`BNT-133`).
    fn advance_rcu_epoch(&mut self, hub: &Hub) {
        let cur_ep = (hub.latest_epoch.load(Ordering::Relaxed) & 1) as usize;
        let prev_ep = cur_ep ^ 1;
        if !self.retired_prev.is_empty() && hub.retire_guard[prev_ep].load(Ordering::SeqCst) == 0 {
            self.retired_prev.clear();
        }
        if self.retired_prev.is_empty() && !self.retired_cur.is_empty() {
            std::mem::swap(&mut self.retired_prev, &mut self.retired_cur);
            hub.latest_epoch.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        hub: &Hub,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if let Value::Pad(pad) = &value {
                stats::changed(index, slot.sequence, now, pad);
            }
            if slot.history.len() == HISTORY {
                if let Some(old) = slot.history.pop_front() {
                    self.retired_cur.push(old);
                }
            }
            let r = Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            });
            hub.latest[index].store(r.0.as_ptr(), Ordering::Release);
            hub.latest_seq[index].store(slot.sequence, Ordering::Release);
            slot.history.push_back(r);
        }
        hub.latest_connected[index].store(slot.connected, Ordering::Release);
        if was != slot.connected {
            tracing::debug!(device = index, connected = !was, "input device: connection changed");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

/// Whether `LARP_SDL` permits loading `SDL3.dll` (`0`/`off`/`false`/`no` skips SDL
/// so controller faults can be isolated to XInput + native HID; `01-vodka 7fc23cf`).
pub(super) fn sdl_allowed(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether controller `LB+RB+View` (F10) and `Start+Select` (VIper mod menu)
/// chords and their 100 ms `ViewChord` delay are enabled (`LARP_OVERLAY_PAD_CHORD=0`
/// disables the chords & delay; default ON). Guide/Home for F10 stays always ON.
fn overlay_pad_chord_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_OVERLAY_PAD_CHORD").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// The host's input: tries SDL3 first (which now coexists with native PlayStation
/// and Switch HID readers via `SDL_JOYSTICK_HIDAPI_PS4/PS5/SWITCH=0` + empty-slot
/// merging), falling back to XInput + native PlayStation/Switch HID when `SDL3.dll`
/// is unavailable or disabled via `LARP_SDL=0`.
fn host() -> Box<dyn Source> {
    let asked = std::env::var_os("LARP_SDL");
    let asked = asked.as_deref().map(|v| v.to_string_lossy());
    if !sdl_allowed(asked.as_deref()) {
        grace::XINPUT_HOST.store(true, Ordering::Relaxed);
        tracing::info!(
            "host pads: XInput + native HID; LARP_SDL={} skips SDL3.dll",
            asked.as_deref().unwrap_or_default().trim()
        );
        return Box::new(host::Host::default());
    }
    match sdl::start() {
        Ok(sdl) => sdl,
        Err(why) => {
            grace::XINPUT_HOST.store(true, Ordering::Relaxed);
            tracing::info!("host pads: XInput + native HID ({why})");
            Box::new(host::Host::default())
        }
    }
}

/// Keeps the display awake while a controller is actively in use (`26-mandy ca9e31646` / `39-larp-amd 3b762b7`).
fn keep_screen_awake() {
    #[cfg(windows)]
    {
        static LAST_US: AtomicU64 = AtomicU64::new(0);
        let t = now();
        let prev = LAST_US.load(Ordering::Relaxed);
        if prev != 0 && t.saturating_sub(prev) < 30_000_000 {
            return;
        }
        if LAST_US
            .compare_exchange(prev, t, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            use windows_sys::Win32::System::Power::{
                ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED, SetThreadExecutionState,
            };
            // SAFETY: resets Windows' display/idle timer for this poll.
            unsafe {
                SetThreadExecutionState(ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED);
            }
        }
    }
}

/// Settings-menu opening chord (`LB + RB + View`) and VIper mod-menu chord (`View + Menu`).
const CHORD_VIEW_MENU: u32 = VIEW | MENU;
const CHORD_BUMPERS_VIEW: u32 = LEFT_SHOULDER | RIGHT_SHOULDER | VIEW;

/// View (and Menu when VIper owns `Start + Select`) pressed alone waits 100 ms for the
/// rest of a chord before reaching the title, and short taps are handed back for 150 ms
/// (`26-mandy`).
const CHORD_WAIT: Duration = Duration::from_millis(100);
const CHORD_REPLAY: Duration = Duration::from_millis(150);
const CHORD_REPLAYS_QUEUED: u8 = 3;

#[derive(Clone, Copy, Debug, Default)]
struct ButtonHandBack {
    replay: Option<Instant>,
    queued: u8,
    rest: bool,
    title_down: bool,
}

impl ButtonHandBack {
    fn queue(&mut self) {
        self.queued = (self.queued + 1).min(CHORD_REPLAYS_QUEUED);
    }

    fn cancel(&mut self) {
        self.replay = None;
        self.queued = 0;
        self.rest = false;
    }

    fn replaying(&self) -> bool {
        self.replay.is_some()
    }

    fn hold_from(&mut self, from: Instant, now: Instant) {
        if now < from + CHORD_REPLAY {
            self.replay = Some(from + CHORD_REPLAY);
        }
    }

    fn apply(&mut self, mut out: u32, bit: u32, now: Instant) -> u32 {
        if self.replay.is_some_and(|until| now >= until) {
            self.replay = None;
            self.rest = true;
        }
        if self.replay.is_some() {
            out |= bit;
        } else if std::mem::take(&mut self.rest) {
            out &= !bit;
        } else if self.queued > 0 && !self.title_down && out & bit == 0 {
            self.queued -= 1;
            self.replay = Some(now + CHORD_REPLAY);
            out |= bit;
        }
        self.title_down = out & bit != 0;
        out
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ButtonDelay {
    since: Option<Instant>,
    waited: bool,
    seen: Option<Instant>,
    hand_back: ButtonHandBack,
    was: bool,
}

impl ButtonDelay {
    fn cancel(&mut self) {
        self.since = None;
        self.waited = false;
        self.seen = None;
        self.hand_back.cancel();
    }

    fn step(&mut self, down: bool, chord: bool, bit: u32, mut out: u32, now: Instant) -> u32 {
        let was = std::mem::replace(&mut self.was, down);
        if chord {
            self.cancel();
            return out;
        }
        if !down {
            if self.since.take().is_some() {
                self.hand_back.queue();
            } else if self.waited {
                match self.seen {
                    Some(from) => self.hand_back.hold_from(from, now),
                    None => self.hand_back.queue(),
                }
            }
            self.waited = false;
            self.seen = None;
        } else if !was {
            self.since = Some(now);
        } else if self.since.is_some_and(|since| now.duration_since(since) >= CHORD_WAIT) {
            self.since = None;
            self.waited = true;
        }
        if self.since.is_some() {
            out &= !bit;
        }
        out = self.hand_back.apply(out, bit, now);
        if self.waited && self.seen.is_none() && out & bit != 0 && !self.hand_back.replaying() {
            self.seen = Some(now);
        }
        out
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ViewChord {
    view: ButtonDelay,
    menu: ButtonDelay,
    chord: bool,
    viper_fired: bool,
}

impl ViewChord {
    fn step(&mut self, buttons: u32, title: u32, now: Instant, viper_start_select: bool) -> (u32, bool) {
        let view = buttons & VIEW != 0;
        let menu = buttons & MENU != 0;
        let bumpers_view = buttons & CHORD_BUMPERS_VIEW == CHORD_BUMPERS_VIEW;
        let start_select = viper_start_select && buttons & CHORD_VIEW_MENU == CHORD_VIEW_MENU;
        let chord_now = bumpers_view || start_select;

        let mut trigger_viper = false;
        if !view && !menu {
            self.chord = false;
            self.viper_fired = false;
        } else if chord_now {
            self.chord = true;
            if start_select && !self.viper_fired {
                self.viper_fired = true;
                trigger_viper = true;
            }
        }

        let mut out = self.view.step(view, self.chord, VIEW, title, now);
        if viper_start_select {
            out = self.menu.step(menu, self.chord, MENU, out, now);
        } else {
            self.menu = ButtonDelay::default();
        }
        if self.chord {
            out &= !(VIEW | MENU);
        }
        (out, trigger_viper)
    }
}

/// Coordinates `Start + Select` (`View + Menu`) with an installed VIper Framework mod menu:
/// only activates when `viper_asi.dll` actually loaded AND `viper.toml` configures
/// `pad_menu != false` with `pad_menu_chord = "View+Menu"` (any alias spelling).
/// On XInput pads VIper reads `XInputGetState` directly (so we only suppress `VIEW | MENU`
/// from the game); on native DualSense / Switch pads that XInput cannot see, we send one
/// momentary Win32 key tap for `[keys] menu` (default `F4`) while the title is focused.
mod viper_chord {
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct MenuKey {
        vk: u16,
        ctrl: bool,
        shift: bool,
        alt: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Cfg {
        start_select: bool,
        pad_menu_hold_ms: Option<u64>,
        menu_key: Option<MenuKey>,
        legacy_pad_host: bool,
    }

    fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
        if needle.is_empty() || haystack.len() < needle.len() {
            return false;
        }
        haystack.windows(needle.len()).any(|w| w == needle)
    }

    /// Detects enabled VIper mod DLLs built without `VIPER_HOME_DIR` (pre-0.3.x VIper SDK)
    /// that can register a `pad_menu` host (`pad_host` / `pad menu:`) and sort before or at
    /// `viper_trainer.dll`. Those mods ignore `viper\viper.toml`, fall back to
    /// `View + DPadDown` (600 ms) and often `menu = F10`, and hijack the bus chord host away
    /// from `viper_trainer.dll` — so `Start+Select` must tap `[keys] menu` even on XInput.
    fn detect_legacy_pad_host_mods(mods_dir: &std::path::Path) -> Vec<String> {
        const MAX_SCAN_BYTES: u64 = 32 * 1024 * 1024;
        let Ok(read_dir) = std::fs::read_dir(mods_dir) else {
            return Vec::new();
        };
        let mut dlls: Vec<(String, std::path::PathBuf)> = Vec::new();
        for entry in read_dir.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let lower = name.to_ascii_lowercase();
            if !lower.ends_with(".dll") {
                continue;
            }
            dlls.push((lower, path));
        }
        dlls.sort_by(|a, b| a.0.cmp(&b.0));
        let mut legacy = Vec::new();
        for (lower, path) in dlls {
            if lower.as_str() > "viper_trainer.dll" {
                continue;
            }
            let Ok(meta) = std::fs::metadata(&path) else {
                continue;
            };
            if meta.len() > MAX_SCAN_BYTES {
                continue;
            }
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let has_home_dir = contains_bytes(&bytes, b"VIPER_HOME_DIR");
            let has_pad_host =
                contains_bytes(&bytes, b"pad_host") || contains_bytes(&bytes, b"pad menu:");
            if !has_home_dir && has_pad_host {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    legacy.push(name.to_owned());
                }
            }
        }
        legacy
    }

    fn key_vk(name: &str) -> Option<u16> {
        let s = name.trim();
        if s.len() == 1 {
            let b = s.as_bytes()[0].to_ascii_uppercase();
            if b.is_ascii_alphanumeric() {
                return Some(u16::from(b));
            }
        }
        let lower = s.to_ascii_lowercase();
        Some(match lower.as_str() {
            "f1" => 0x70, "f2" => 0x71, "f3" => 0x72, "f4" => 0x73,
            "f5" => 0x74, "f6" => 0x75, "f7" => 0x76, "f8" => 0x77,
            "f9" => 0x78, "f10" => 0x79, "f11" => 0x7A, "f12" => 0x7B,
            "insert" | "ins" => 0x2D, "delete" | "del" => 0x2E,
            "home" => 0x24, "end" => 0x23,
            "pageup" | "pgup" => 0x21, "pagedown" | "pgdn" => 0x22,
            "tab" => 0x09, "pause" => 0x13, "space" => 0x20,
            "backquote" | "grave" | "tilde" => 0xC0,
            "minus" => 0xBD, "equal" | "equals" => 0xBB,
            "bracketleft" | "lbracket" => 0xDB, "bracketright" | "rbracket" => 0xDD,
            "backslash" => 0xDC, "semicolon" => 0xBA, "quote" | "apostrophe" => 0xDE,
            "comma" => 0xBC, "period" => 0xBE, "slash" | "/" => 0xBF,
            "numpad0" | "num0" => 0x60, "numpad1" | "num1" => 0x61,
            "numpad2" | "num2" => 0x62, "numpad3" | "num3" => 0x63,
            "numpad4" | "num4" => 0x64, "numpad5" | "num5" => 0x65,
            "numpad6" | "num6" => 0x66, "numpad7" | "num7" => 0x67,
            "numpad8" | "num8" => 0x68, "numpad9" | "num9" => 0x69,
            _ => return None,
        })
    }

    fn parse_menu_key(val: &str) -> Option<MenuKey> {
        for part in val.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
                continue;
            }
            let (mut ctrl, mut shift, mut alt) = (false, false, false);
            let mut vk = None;
            let mut bad = false;
            for tok in trimmed.split('+') {
                let t = tok.trim();
                match t.to_ascii_lowercase().as_str() {
                    "ctrl" | "control" => ctrl = true,
                    "shift" => shift = true,
                    "alt" => alt = true,
                    _ => match key_vk(t) {
                        Some(code) => vk = Some(code),
                        None => {
                            bad = true;
                            break;
                        }
                    },
                }
            }
            if !bad {
                if let Some(vk) = vk {
                    return Some(MenuKey { vk, ctrl, shift, alt });
                }
            }
        }
        None
    }

    fn chord_is_view_menu(text: &str) -> bool {
        let mut saw_view = false;
        let mut saw_menu = false;
        let mut count = 0usize;
        for part in text.split('+') {
            let norm: String = part
                .chars()
                .filter(|c| !matches!(c, ' ' | '-' | '_'))
                .map(|c| c.to_ascii_lowercase())
                .collect();
            match norm.as_str() {
                "view" | "back" | "select" | "share" | "create" => saw_view = true,
                "menu" | "start" | "options" => saw_menu = true,
                _ => return false,
            }
            count += 1;
        }
        count == 2 && saw_view && saw_menu
    }

    fn strip_toml_value(raw: &str) -> String {
        let t = raw.trim();
        if let Some(rest) = t.strip_prefix('"') {
            return rest.split('"').next().unwrap_or("").to_owned();
        }
        if let Some(rest) = t.strip_prefix('\'') {
            return rest.split('\'').next().unwrap_or("").to_owned();
        }
        t.split('#').next().unwrap_or("").trim().to_owned()
    }

    fn parse_viper_toml(text: &str) -> Cfg {
        let mut section = String::new();
        let mut pad_menu = true;
        let mut start_select = false;
        let mut pad_menu_hold_ms = None;
        let mut menu_seen = false;
        let mut menu_key = Some(MenuKey { vk: 0x73, ctrl: false, shift: false, alt: false }); // F4
        for raw in text.lines() {
            let line = raw.trim().trim_start_matches('\u{feff}');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix('[') {
                if let Some((name, _)) = rest.split_once(']') {
                    section = name.trim().to_ascii_lowercase();
                }
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            let key = k.trim().to_ascii_lowercase();
            let val = strip_toml_value(v);
            let is_keys_menu = key == "keys.menu" || (section == "keys" && key == "menu");
            if is_keys_menu {
                menu_seen = true;
                menu_key = parse_menu_key(&val);
                continue;
            }
            let viper_key = key.strip_prefix("viper.").or_else(|| {
                (section == "viper" || section.is_empty()).then_some(key.as_str())
            });
            if let Some(vk) = viper_key {
                match vk {
                    "pad_menu" => {
                        pad_menu = matches!(
                            val.to_ascii_lowercase().as_str(),
                            "1" | "true" | "yes" | "on"
                        );
                    }
                    "pad_menu_chord" => start_select = chord_is_view_menu(&val),
                    "pad_menu_hold_ms" => {
                        if let Ok(ms) = val.parse::<u64>() {
                            pad_menu_hold_ms = Some(ms);
                        }
                    }
                    _ => {}
                }
            }
        }
        let _ = menu_seen;
        Cfg {
            start_select: pad_menu && start_select,
            pad_menu_hold_ms,
            menu_key,
            legacy_pad_host: false,
        }
    }

    fn viper_toml_candidates(
        viper_home: Option<&std::ffi::OsStr>,
        exe: Option<&std::path::Path>,
    ) -> Vec<std::path::PathBuf> {
        let mut candidates = Vec::new();
        if let Some(home) = viper_home.filter(|v| !v.is_empty()) {
            candidates.push(std::path::PathBuf::from(home).join("viper.toml"));
        }
        if let Some(dir) = exe.and_then(|p| p.parent()) {
            if let Some(root) = dir.parent() {
                candidates.push(root.join("viper").join("viper.toml"));
            }
            candidates.push(dir.join("viper").join("viper.toml"));
        }
        candidates.push(std::path::PathBuf::from("viper").join("viper.toml"));
        candidates
    }

    fn load_cfg() -> Cfg {
        let home = std::env::var_os("VIPER_HOME");
        let exe = std::env::current_exe().ok();
        let candidates = viper_toml_candidates(home.as_deref(), exe.as_deref());
        for path in &candidates {
            if let Ok(text) = std::fs::read_to_string(path) {
                let mut cfg = parse_viper_toml(&text);
                let legacy_hosts = path
                    .parent()
                    .map(|dir| detect_legacy_pad_host_mods(&dir.join("mods")))
                    .unwrap_or_default();
                cfg.legacy_pad_host = !legacy_hosts.is_empty();
                tracing::info!(
                    path = %path.display(),
                    start_select = cfg.start_select,
                    pad_menu_hold_ms = ?cfg.pad_menu_hold_ms,
                    menu_vk = ?cfg.menu_key.map(|k| k.vk),
                    legacy_pad_host = cfg.legacy_pad_host,
                    "input: loaded VIper Start+Select chord config"
                );
                if cfg.legacy_pad_host {
                    tracing::warn!(
                        mods = %legacy_hosts.join(", "),
                        "input: legacy VIper mod(s) without VIPER_HOME_DIR detected; Start+Select will tap [keys] menu even on XInput because they ignore viper.toml and hijack pad_menu"
                    );
                }
                if cfg.start_select {
                    if cfg.pad_menu_hold_ms.unwrap_or(600) > 0 {
                        tracing::warn!(
                            pad_menu_hold_ms = cfg.pad_menu_hold_ms.unwrap_or(600),
                            "input: VIper Start+Select requires holding on XInput pads (set pad_menu_hold_ms = 0 in viper.toml for instant tap)"
                        );
                    }
                    if cfg.menu_key.is_some_and(|k| k.vk == 0x79) {
                        tracing::warn!(
                            "input: VIper [keys] menu is bound to F10, which conflicts with ButterCream settings"
                        );
                    }
                    if cfg.menu_key.is_none() {
                        tracing::warn!(
                            "input: VIper [keys] menu is unbound; non-XInput pads (e.g. DualSense without SDL3/bus) cannot trigger the menu via Start+Select"
                        );
                    }
                }
                return cfg;
            }
        }
        let searched: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
        tracing::warn!(
            searched = %searched.join("; "),
            "input: VIper is loaded but no viper.toml was found; Start+Select chord bridge disabled"
        );
        Cfg { start_select: false, pad_menu_hold_ms: None, menu_key: None, legacy_pad_host: false }
    }

    fn cfg() -> Cfg {
        if !larp_loader::viper_loaded() {
            return Cfg { start_select: false, pad_menu_hold_ms: None, menu_key: None, legacy_pad_host: false };
        }
        static CFG: OnceLock<Cfg> = OnceLock::new();
        *CFG.get_or_init(load_cfg)
    }

    pub(super) fn active() -> bool {
        cfg().start_select
    }

    #[cfg(windows)]
    // 120 ms spans multiple frames even at 10-20 FPS or shader hitches so VIper's
    // GetAsyncKeyState poll reliably observes the synthetic menu key tap on non-XInput pads.
    const KEYUP_HOLD: Duration = Duration::from_millis(120);
    #[cfg(windows)]
    // Extra window after keyup so a trailing poll frame never flips pad prompts to KB/M.
    const SYNTHETIC_PROMPT_GRACE: Duration = Duration::from_millis(200);

    #[cfg(windows)]
    static PENDING_KEYUP: std::sync::Mutex<Option<(MenuKey, Instant)>> = std::sync::Mutex::new(None);
    #[cfg(windows)]
    static SYNTHETIC_KEY_WINDOW: std::sync::Mutex<Option<(MenuKey, Instant)>> = std::sync::Mutex::new(None);

    #[cfg(windows)]
    pub(super) fn is_synthetic_vk(vk: u8, now: Instant) -> bool {
        let mut slot = SYNTHETIC_KEY_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let Some((key, until)) = *slot else {
            return false;
        };
        if now >= until {
            *slot = None;
            return false;
        }
        u16::from(vk) == key.vk
            || (key.ctrl && matches!(vk, 0x11 | 0xA2 | 0xA3))
            || (key.shift && matches!(vk, 0x10 | 0xA0 | 0xA1))
            || (key.alt && matches!(vk, 0x12 | 0xA4 | 0xA5))
    }

    #[cfg(not(windows))]
    pub(super) fn is_synthetic_vk(_vk: u8, _now: Instant) -> bool {
        false
    }

    #[cfg(windows)]
    fn xinput_has_start_select() -> bool {
        use windows_sys::Win32::UI::Input::XboxController::{
            XINPUT_GAMEPAD_BACK, XINPUT_GAMEPAD_START, XINPUT_STATE, XInputGetState,
        };
        let mask = XINPUT_GAMEPAD_BACK | XINPUT_GAMEPAD_START;
        for slot in 0..4u32 {
            let mut st = XINPUT_STATE::default();
            // SAFETY: plain out-buffer query.
            if unsafe { XInputGetState(slot, &mut st) } == 0 && (st.Gamepad.wButtons & mask) == mask {
                return true;
            }
        }
        false
    }

    #[cfg(windows)]
    fn send_key(key: MenuKey, up: bool) {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, MAPVK_VK_TO_VSC,
            MapVirtualKeyW, SendInput,
        };
        let flags = if up { KEYEVENTF_KEYUP } else { 0 };
        let make = |vk: u16, f: u32| {
            // SAFETY: pure Win32 VK->scan-code lookup with no aliasing.
            let scan = if vk == 0 {
                0
            } else {
                unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) as u16 }
            };
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT { wVk: vk, wScan: scan, dwFlags: f, time: 0, dwExtraInfo: 0 },
                },
            }
        };
        let mut inputs = [make(0, 0); 4];
        let mut n = 0usize;
        if !up {
            if key.ctrl { inputs[n] = make(0x11, flags); n += 1; }
            if key.shift { inputs[n] = make(0x10, flags); n += 1; }
            if key.alt { inputs[n] = make(0x12, flags); n += 1; }
            inputs[n] = make(key.vk, flags); n += 1;
        } else {
            inputs[n] = make(key.vk, flags); n += 1;
            if key.alt { inputs[n] = make(0x12, flags); n += 1; }
            if key.shift { inputs[n] = make(0x10, flags); n += 1; }
            if key.ctrl { inputs[n] = make(0x11, flags); n += 1; }
        }
        // SAFETY: stack array of `n` valid `INPUT` keyboard events.
        let sent = unsafe {
            SendInput(n as u32, inputs.as_ptr(), std::mem::size_of::<INPUT>() as i32)
        };
        if sent != n as u32 {
            tracing::warn!(
                vk = key.vk,
                up,
                sent,
                expected = n,
                "input: VIper Start+Select SendInput injected fewer events than expected"
            );
        }
    }

    #[cfg(windows)]
    pub(super) fn tick_pending_keyup(now: Instant) {
        let mut slot = PENDING_KEYUP.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((key, release_at)) = *slot {
            if now >= release_at {
                *slot = None;
                drop(slot);
                send_key(key, true);
            }
        }
    }

    #[cfg(not(windows))]
    pub(super) fn tick_pending_keyup(_now: Instant) {}

    #[cfg(windows)]
    pub(super) fn on_start_select(now: Instant) {
        use std::sync::atomic::{AtomicBool, Ordering};
        static LOGGED_XINPUT: AtomicBool = AtomicBool::new(false);
        static LOGGED_UNFOCUSED: AtomicBool = AtomicBool::new(false);
        static LOGGED_NO_KEY: AtomicBool = AtomicBool::new(false);

        let c = cfg();
        if !c.start_select {
            return;
        }
        if !super::host::focused() {
            if !LOGGED_UNFOCUSED.swap(true, Ordering::Relaxed) {
                tracing::info!("input: VIper Start+Select skipped while window is unfocused");
            }
            return;
        }
        let on_xinput = xinput_has_start_select();
        if on_xinput && !c.legacy_pad_host {
            if !LOGGED_XINPUT.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    pad_menu_hold_ms = ?c.pad_menu_hold_ms,
                    "input: VIper Start+Select seen on XInput; deferring directly to VIper pad_menu"
                );
            }
            return;
        }
        let Some(key) = c.menu_key else {
            if !LOGGED_NO_KEY.swap(true, Ordering::Relaxed) {
                tracing::warn!("input: VIper Start+Select has no [keys] menu binding to tap");
            }
            return;
        };
        let mut slot = PENDING_KEYUP.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return;
        }
        *slot = Some((key, now + KEYUP_HOLD));
        drop(slot);
        *SYNTHETIC_KEY_WINDOW.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((key, now + KEYUP_HOLD + SYNTHETIC_PROMPT_GRACE));
        tracing::info!(
            vk = key.vk,
            hold_ms = KEYUP_HOLD.as_millis() as u64,
            on_xinput,
            legacy_pad_host = c.legacy_pad_host,
            "input: VIper Start+Select tapping menu key"
        );
        send_key(key, false);
    }

    #[cfg(not(windows))]
    pub(super) fn on_start_select(_now: Instant) {}

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn parses_viper_toml_start_select_and_menu_key() {
            let t = r#"
[viper]
log_file = true
pad_menu = true
pad_menu_chord = "Select+Start"
pad_menu_hold_ms = 0

[keys]
menu = "F4, M"
"#;
            let c = parse_viper_toml(t);
            assert!(c.start_select);
            assert_eq!(c.menu_key, Some(MenuKey { vk: 0x73, ctrl: false, shift: false, alt: false }));

            let off = parse_viper_toml("[viper]\npad_menu = false\npad_menu_chord = \"View+Menu\"\n");
            assert!(!off.start_select);

            let other = parse_viper_toml("[viper]\npad_menu = true\npad_menu_chord = \"View+DPadDown\"\n");
            assert!(!other.start_select);

            let custom = parse_viper_toml("[viper]\npad_menu_chord = \"Share + Options\"\n[keys]\nmenu = \"Ctrl+Shift+K\"\n");
            assert!(custom.start_select);
            assert_eq!(custom.menu_key, Some(MenuKey { vk: u16::from(b'K'), ctrl: true, shift: true, alt: false }));

            let unbound = parse_viper_toml("[viper]\npad_menu_chord = \"View+Menu\"\n[keys]\nmenu = \"none\"\n");
            assert!(unbound.start_select);
            assert_eq!(unbound.menu_key, None);

            let dotted = parse_viper_toml(
                "viper.pad_menu = true\nviper.pad_menu_chord = \"Create+Options\"\nviper.pad_menu_hold_ms = 0\nkeys.menu = \"F8\"\n",
            );
            assert!(dotted.start_select);
            assert_eq!(dotted.pad_menu_hold_ms, Some(0));
            assert_eq!(dotted.menu_key, Some(MenuKey { vk: 0x77, ctrl: false, shift: false, alt: false }));
            assert_eq!(c.pad_menu_hold_ms, Some(0));
            assert_eq!(off.pad_menu_hold_ms, None);
        }

        #[test]
        fn viper_toml_candidates_checks_viper_home_first() {
            let exe = std::path::Path::new(r"C:\BC\bin\ButterCream.exe");
            let cands = viper_toml_candidates(Some(std::ffi::OsStr::new(r"C:\Custom\viper")), Some(exe));
            assert_eq!(cands[0], std::path::PathBuf::from(r"C:\Custom\viper\viper.toml"));
            assert_eq!(cands[1], std::path::PathBuf::from(r"C:\BC\viper\viper.toml"));
            assert_eq!(cands[2], std::path::PathBuf::from(r"C:\BC\bin\viper\viper.toml"));
            assert_eq!(cands[3], std::path::PathBuf::from("viper").join("viper.toml"));

            let empty = viper_toml_candidates(Some(std::ffi::OsStr::new("")), Some(exe));
            assert_eq!(empty[0], std::path::PathBuf::from(r"C:\BC\viper\viper.toml"));
        }

        #[test]
        fn detects_legacy_viper_pad_host_mods_only() {
            let dir = std::env::temp_dir().join(format!(
                "bc-viper-legacy-test-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("viper_mission_selector.dll"), b"MZ..pad_host..pad menu:").unwrap();
            std::fs::write(dir.join("viper_hotload.dll"), b"MZ..VIPER_HOME_DIR..pad_host").unwrap();
            std::fs::write(dir.join("viper_helper.dll"), b"MZ..no_menu_here").unwrap();
            std::fs::write(dir.join("viper_old.dll.disabled"), b"MZ..pad_host").unwrap();
            std::fs::write(dir.join("viper_trainer.dll"), b"MZ..VIPER_HOME_DIR..pad_host").unwrap();
            let got = detect_legacy_pad_host_mods(&dir);
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!(got, vec!["viper_mission_selector.dll".to_owned()]);
        }
    }
}

#[cfg(test)]
mod view_chord_tests {
    use super::{MENU, VIEW, ViewChord};
    use std::time::{Duration, Instant};

    #[test]
    fn start_leading_select_blocks_both_and_fires_once_when_viper_active() {
        let t0 = Instant::now();
        let mut vc = ViewChord::default();
        // Start pressed alone: held back while waiting for Select.
        let (out, fire) = vc.step(MENU, MENU, t0, true);
        assert_eq!((out, fire), (0, false));
        // Select arrives 30 ms later: both blocked, VIper triggers once.
        let (out, fire) = vc.step(VIEW | MENU, VIEW | MENU, t0 + Duration::from_millis(30), true);
        assert_eq!((out, fire), (0, true));
        // Staying held: still blocked, does not re-fire.
        let (out, fire) = vc.step(VIEW | MENU, VIEW | MENU, t0 + Duration::from_millis(120), true);
        assert_eq!((out, fire), (0, false));
        // Releasing Start first leaves Select blocked until both are released.
        let (out, fire) = vc.step(VIEW, VIEW, t0 + Duration::from_millis(150), true);
        assert_eq!((out, fire), (0, false));
        let (out, fire) = vc.step(0, 0, t0 + Duration::from_millis(200), true);
        assert_eq!((out, fire), (0, false));
    }

    #[test]
    fn menu_passes_immediately_when_viper_inactive_while_view_delays() {
        let t0 = Instant::now();
        let mut vc = ViewChord::default();
        let (out, fire) = vc.step(MENU, MENU, t0, false);
        assert_eq!((out, fire), (MENU, false));
        let (out, fire) = vc.step(VIEW, VIEW, t0 + Duration::from_millis(10), false);
        assert_eq!((out, fire), (0, false));
        let (out, fire) = vc.step(VIEW, VIEW, t0 + Duration::from_millis(120), false);
        assert_eq!((out, fire), (VIEW, false));
    }

    #[test]
    fn standalone_menu_tap_replays_when_viper_active() {
        let t0 = Instant::now();
        let mut vc = ViewChord::default();
        assert_eq!(vc.step(MENU, MENU, t0, true), (0, false));
        // Released after 40 ms -> queued replay fires MENU for 150 ms.
        assert_eq!(vc.step(0, 0, t0 + Duration::from_millis(40), true), (MENU, false));
        assert_eq!(vc.step(0, 0, t0 + Duration::from_millis(120), true), (MENU, false));
        assert_eq!(vc.step(0, 0, t0 + Duration::from_millis(200), true), (0, false));
    }
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(script::wrap(host())));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::debug!("GameInputCreate: called");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input: QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    stats::timestamp();
    now()
}

/// Pins the current 2-epoch RCU slot (`0` or `1`) with a `SeqCst` stability
/// re-check so a reader preempted between loading `latest_epoch` and raising
/// `retire_guard[ep]` can never read a reclaimed `Reading` (`BNT-133`).
#[inline]
fn pin_rcu_epoch(latest_epoch: &AtomicU64, retire_guard: &[AtomicU32; 2]) -> usize {
    loop {
        let ep = latest_epoch.load(Ordering::SeqCst);
        let slot = (ep & 1) as usize;
        retire_guard[slot].fetch_add(1, Ordering::SeqCst);
        if latest_epoch.load(Ordering::SeqCst) == ep {
            return slot;
        }
        retire_guard[slot].fetch_sub(1, Ordering::Release);
    }
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let dev_idx = hub.index(device);
    stats::call(stats::Call::Current, dev_idx);
    if out.is_null() {
        return E_INVALIDARG;
    }
    // V3-2.9: 100% lock-free 2-epoch RCU read of the latest published reading
    // snapshot (zero `hub.state()` mutex contention with the 500 Hz poll thread!).
    let ep = pin_rcu_epoch(&hub.latest_epoch, &hub.retire_guard);
    let mut disconnected = false;
    let mut invalid_arg = false;
    let mut picked_ptr: *const Reading = std::ptr::null();
    let mut picked_seq: u64 = 0;
    let mut picked_ts: u64 = 0;
    let mut picked_slot: usize = 0;
    let mut picked_pad: Option<PadState> = None;

    if device.is_null() {
        let mut best_ts: u64 = 0;
        for i in 0..DEVICES {
            if !hub.latest_connected[i].load(Ordering::Acquire) {
                continue;
            }
            let ptr = hub.latest[i].load(Ordering::Acquire);
            if ptr.is_null() {
                continue;
            }
            // SAFETY: pinned in active RCU epoch `ep` until `retire_guard[ep]` decrements.
            let r = unsafe { &*ptr };
            if r.kind() & kind != 0 && (picked_ptr.is_null() || r.timestamp >= best_ts) {
                picked_ptr = ptr;
                best_ts = r.timestamp;
                picked_slot = i;
            }
        }
    } else {
        match dev_idx {
            None => invalid_arg = true,
            Some(i) if !hub.latest_connected[i].load(Ordering::Acquire) => disconnected = true,
            Some(i) => {
                let ptr = hub.latest[i].load(Ordering::Acquire);
                if !ptr.is_null() {
                    let r = unsafe { &*ptr };
                    if r.kind() & kind != 0 {
                        picked_ptr = ptr;
                        picked_slot = i;
                    }
                }
            }
        }
    }

    if !picked_ptr.is_null() {
        // SAFETY: pinned in active RCU epoch; `reading_add_ref` grants the caller its own ref.
        reading_add_ref(picked_ptr);
        let r = unsafe { &*picked_ptr };
        picked_seq = r.sequence;
        picked_ts = r.timestamp;
        if let Value::Pad(p) = r.value {
            picked_pad = Some(p);
        }
    }
    hub.retire_guard[ep].fetch_sub(1, Ordering::Release);

    if invalid_arg {
        return fail(out, E_INVALIDARG);
    }
    if disconnected {
        return fail(out, DEVICE_DISCONNECTED);
    }
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?dev_idx,
        sequence = (!picked_ptr.is_null()).then_some(picked_seq),
        "input: current reading"
    );
    if !picked_ptr.is_null() {
        if let Some(pad) = picked_pad {
            let newest = hub.latest_seq[picked_slot].load(Ordering::Relaxed);
            stats::pad_reading(picked_slot, picked_seq, picked_ts, newest, true);
            if picked_slot <= FALLBACK {
                hub.tap_reads[picked_slot]
                    .store(taps::encode_read_ack(pad), Ordering::Release);
            }
        }
        // SAFETY: `out` checked non-null; caller owns the `reading_add_ref` added above.
        unsafe { out.write(picked_ptr.cast()) };
        S_OK
    } else {
        stats::failed(dev_idx, false);
        fail(out, READING_NOT_FOUND)
    }
}

/// Counts what a reading call on `device` answers (`stats`).
fn counted(state: &State, device: Option<usize>, found: Option<&Ref>, current: bool) {
    match found {
        Some(r) if matches!(r.value, Value::Pad(_)) => {
            // SAFETY: our readings name one of the hub's devices.
            let index = unsafe { (*r.device).index };
            let newest = state.slots[index].sequence;
            stats::pad_reading(index, r.sequence, r.timestamp, newest, current);
        }
        Some(_) => {}
        None => stats::failed(device, false),
    }
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    let call = if forward {
        stats::Call::Next
    } else {
        stats::Call::Previous
    };
    stats::call(call, hub.index(reference.device));
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        stats::failed(Some(index), true);
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    counted(&state, Some(index), found, false);
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    stats::call(stats::Call::Temporal, hub.index(device));
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    let found = history.iter().rev().find(|r| r.timestamp <= time);
    counted(&state, Some(index), found, false);
    hand(out, found)
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input: reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::debug!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input: device callback registered"
        );
        // Write `*out` before publishing `registration` / `pending` under the
        // hub lock so the poll thread cannot deliver an ASYNC_ENUMERATION callback
        // before the caller observes its registration token (`BNT-133`).
        if !out.is_null() {
            // SAFETY: checked non-null.
            unsafe { out.write(registration.token) };
        }
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub.returned.wait(state).unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input: dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("input: aggregate device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped. XInput has none; SDL drives them
// (`SDL_RumbleGamepadTriggers`) on pads that have them, and is not asked to.
// The title sends trigger levels in slot 0x50.
/// Resolves which host pad slot rumble on device `index` targets (`#6779` + `grace`).
fn rumble_slot(
    index: usize,
    taken_over: impl FnOnce() -> Option<usize>,
    grace_host: impl FnOnce(usize) -> usize,
) -> Option<usize> {
    let seat = match index {
        FALLBACK => taken_over()?,
        slot if slot < PADS => slot,
        _ => return None,
    };
    let host = grace_host(seat);
    (host < PADS).then_some(host)
}

extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    let hub = device.hub();
    let Some(slot) = rumble_slot(
        device.index,
        || hub.state().takeover.slot(),
        |seat| hub.state().grace.host(seat),
    ) else {
        return;
    };
    let feedback = Feedback::current();
    let [low, high, left_trigger, right_trigger] = if params.is_null() || !feedback.enabled() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let low = padcfg::scaled(low);
    let high = padcfg::scaled(high);
    let left_trigger = padcfg::scaled(left_trigger);
    let right_trigger = padcfg::scaled(right_trigger);
    if !parity() && playstation::enabled() {
        playstation::set_levels(feedback, left_trigger, right_trigger);
    }
    if !parity() {
        haptics::set_rumble(low, high);
    }
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    // The call returns at once, as the API's does: the levels are left for
    // the rumble thread, which sets the newest on the host. The title calls
    // this from its input update; the host's call can block, and under the
    // source's lock it held up the readings as well.
    let asked = Instant::now();
    let lt = if trigger_rumble_enabled() { speed(left_trigger) } else { 0 };
    let rt = if trigger_rumble_enabled() { speed(right_trigger) } else { 0 };
    let wanted = u64::from(speed(low))
        | u64::from(speed(high)) << 16
        | u64::from(lt) << 32
        | u64::from(rt) << 48;
    hub.rumble[slot].store(wanted, Ordering::Relaxed);
    hub.rumble_dirty.fetch_or(1 << slot, Ordering::Release);
    {
        let mut pending = lock(&hub.rumble_pending);
        if !*pending {
            *pending = true;
            hub.rumble_wake.notify_one();
        }
    }
    stats::rumble(asked.elapsed());
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device: method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    if out.is_null() {
        return false;
    }
    match &reading(this).value {
        Value::Pad(state) => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        Value::Keys(_) => {
            // Clear stale buttons and axes so callers querying a non-gamepad
            // reading do not retain old pad state (`18-larpcity-neo #422`).
            // SAFETY: checked non-null.
            unsafe { out.write(PadState::default()) };
            false
        }
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW, VK_DELETE, VK_DOWN, VK_INSERT,
        VK_PRIOR, VK_RETURN,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow (up to 67 ms),
    /// so a thread of its own does it, this often
    /// ([`empty_slots`]); the poll thread asks only about slots with a pad.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);
    /// Per host slot: a pad was there when it was last asked about.
    static CONNECTED: [std::sync::atomic::AtomicBool; PADS] = [const { std::sync::atomic::AtomicBool::new(false) }; PADS];
    /// A trigger pressed past this counts as down in the edge lines.
    const TRIGGER_DOWN: u8 = 128;

    /// Asks XInput about every slot that had no pad when last asked.
    fn empty_slots() {
        for (slot, connected) in CONNECTED.iter().enumerate() {
            if connected.load(Ordering::Relaxed) {
                continue;
            }
            let mut state = XINPUT_STATE::default();
            let asked = Instant::now();
            // SAFETY: room for the state.
            let found = unsafe { XInputGetState(slot as u32, &mut state) } == 0;
            stats::get_state(asked.elapsed(), false);
            connected.store(found, Ordering::Relaxed);
        }
    }

    /// Undocumented XInput Guide button bit exposed by `XInputGetStateEx` (ordinal 100).
    const XINPUT_GAMEPAD_GUIDE: u16 = 0x0400;

    /// Calls `XInputGetStateEx` (ordinal 100, exposes Guide bit) when available, else `XInputGetState`.
    fn xinput_get_state(slot: u32, state: &mut XINPUT_STATE) -> u32 {
        type GetStateEx = unsafe extern "system" fn(u32, *mut XINPUT_STATE) -> u32;
        static FN: std::sync::OnceLock<Option<GetStateEx>> = std::sync::OnceLock::new();
        let ex = *FN.get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
            for dll in [windows_sys::core::w!("xinput1_4.dll"), windows_sys::core::w!("xinput1_3.dll")] {
                // SAFETY: NUL-terminated system DLL name; ordinal 100 is `XInputGetStateEx`.
                let h = unsafe { LoadLibraryW(dll) };
                if !h.is_null()
                    && let Some(p) = unsafe { GetProcAddress(h, 100usize as *const u8) }
                {
                    return Some(unsafe { std::mem::transmute::<_, GetStateEx>(p) });
                }
            }
            None
        });
        // SAFETY: `state` is a valid mutable `XINPUT_STATE`.
        unsafe {
            match ex {
                Some(f) => f(slot, state),
                None => XInputGetState(slot, state),
            }
        }
    }

    pub(super) fn xinput_slots() -> Vec<u32> {
        (0..PADS as u32)
            .filter(|&slot| {
                let mut state = XINPUT_STATE::default();
                xinput_get_state(slot, &mut state) == 0
            })
            .collect()
    }

    const BUTTONS: [(u16, u32); 15] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
        (XINPUT_GAMEPAD_GUIDE, GUIDE),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    /// Our console button bits as XInput's (excludes host-only `GUIDE`).
    pub(super) fn xinput_buttons(buttons: u32) -> u16 {
        BUTTONS
            .iter()
            .filter(|(_, bit)| *bit != GUIDE && buttons & bit != 0)
            .fold(0, |all, (host, _)| all | host)
    }

    /// Native PlayStation HID pad IDs currently assigned to each slot.
    static PS_SLOT_IDS: [AtomicU64; PADS] = [const { AtomicU64::new(u64::MAX) }; PADS];
    /// Most-recently-active PlayStation HID pad ID for slot-0 rumble routing.
    static LAST_ACTIVE_PS_HID: AtomicU64 = AtomicU64::new(u64::MAX);

    fn ps_slot(slot: usize, id: u64) {
        let prev = PS_SLOT_IDS[slot].swap(id, Ordering::Relaxed);
        if prev != id {
            if prev != u64::MAX && prev < super::switch::ID_BASE {
                super::playstation::rumble(prev, 0, 0);
                super::note_takeover_rumble_zeroed();
            }
            ACTIVITY.gone(slot);
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        packets: Packets,
        ps_cache: Vec<(u64, PadState)>,
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            // The slots are asked about once here, so that the first poll
            // sees the pads there are, then by a thread of their own.
            static EMPTY: std::sync::Once = std::sync::Once::new();
            EMPTY.call_once(|| {
                empty_slots();
                std::thread::spawn(|| {
                    larp_tracy::thread_name("gameinput: empty slots");
                    loop {
                        std::thread::sleep(empty_slot_recheck(EMPTY_SLOT_RECHECK, focused()));
                        empty_slots();
                    }
                });
            });
            if slot == 0 {
                if super::parity() || super::playstation::mode() == super::playstation::Mode::Off {
                    self.ps_cache.clear();
                } else {
                    super::playstation::pads_into(&mut self.ps_cache);
                }
                self.ps_cache.extend(super::switch::pads());
            }
            if CONNECTED[slot].load(Ordering::Relaxed) {
                let mut state = XINPUT_STATE::default();
                let asked = Instant::now();
                let failed = xinput_get_state(slot as u32, &mut state) != 0;
                stats::get_state(asked.elapsed(), !failed);
                if !failed {
                    ps_slot(slot, u64::MAX);
                    let down = u32::from(state.Gamepad.wButtons)
                        | (u32::from(state.Gamepad.bLeftTrigger >= TRIGGER_DOWN) << 16)
                        | (u32::from(state.Gamepad.bRightTrigger >= TRIGGER_DOWN) << 17);
                    let pad = convert(&state.Gamepad);
                    self.packets.read(slot, state.dwPacketNumber, down, &pad);
                    return Some(pad);
                }
                CONNECTED[slot].store(false, Ordering::Relaxed);
                self.packets.gone(slot);
            }
            // Merge active PlayStation HID pads onto slot 0 and route rumble to last-used.
            let empty_before = (0..slot)
                .filter(|&i| !CONNECTED[i].load(Ordering::Relaxed))
                .count();
            if let Some((ps_id, ps_pad)) =
                super::sdl::select_ps_hid_slot(&self.ps_cache, empty_before, &LAST_ACTIVE_PS_HID)
            {
                ps_slot(slot, ps_id);
                ACTIVITY.observe(slot, &ps_pad, now());
                return Some(ps_pad);
            }
            ps_slot(slot, u64::MAX);
            None
        }

        fn keys(&mut self) -> Vec<KeyState> {
            keys()
        }

        fn rumbler(&self) -> Rumbler {
            Box::new(|slot, [low, high, _lt, _rt]| {
                let ps_id = PS_SLOT_IDS[slot].load(Ordering::Relaxed);
                if ps_id >= super::switch::ID_BASE && ps_id != u64::MAX {
                    return;
                }
                if ps_id != u64::MAX {
                    super::playstation::rumble(ps_id, low, high);
                    return;
                }
                let speeds = XINPUT_VIBRATION {
                    wLeftMotorSpeed: low,
                    wRightMotorSpeed: high,
                };
                let asked = Instant::now();
                // SAFETY: a valid vibration; an empty slot just fails.
                unsafe { XInputSetState(slot as u32, &speeds) };
                stats::set_state(asked.elapsed());
            })
        }

        fn connected_pad(&self) -> ConnectedPad {
            if self.ps_cache.iter().any(|(id, _)| *id < super::switch::ID_BASE)
                || PS_SLOT_IDS
                    .iter()
                    .any(|id| {
                        let v = id.load(Ordering::Relaxed);
                        v != u64::MAX && v < super::switch::ID_BASE
                    })
            {
                ConnectedPad::PlayStation
            } else if self.ps_cache.iter().any(|(id, _)| *id >= super::switch::ID_BASE)
                || PS_SLOT_IDS
                    .iter()
                    .any(|id| {
                        let v = id.load(Ordering::Relaxed);
                        v != u64::MAX && v >= super::switch::ID_BASE
                    })
            {
                ConnectedPad::Nintendo
            } else if CONNECTED.iter().any(|c| c.load(Ordering::Relaxed)) {
                ConnectedPad::Xbox
            } else {
                ConnectedPad::None
            }
        }
    }

    // Both Enter keys share VK_RETURN, and with Num Lock off the keypad shares
    // VKs with the navigation cluster. Track the window message's extended bit
    // while keeping the lock-free `RIM_TYPEKEYBOARD` bitmap as the held gate
    // (`02-larpcity de8a18c8`).
    fn shared_key(vk: u16) -> bool {
        matches!(vk, VK_RETURN | VK_PRIOR..=VK_DOWN | VK_INSERT | VK_DELETE)
    }

    #[derive(Clone, Copy)]
    struct KeySides {
        plain: bool,
        extended: bool,
    }

    type KeyTable = [KeySides; 256];
    const NO_KEYS: KeyTable = [KeySides { plain: false, extended: false }; 256];
    struct SharedKeys(Mutex<Option<KeyTable>>);

    static SHARED_KEYS: SharedKeys = SharedKeys::new();

    /// Records the Win32 extended-key bit (bit 24) before routing keys to the menu.
    /// Leaves `Alt+F4` untouched so Windows shutdown works even while F10 owns input focus.
    pub(super) fn keyboard_message(message: u32, wparam: usize, lparam: isize) {
        if crate::settings::alt_f4_passthrough(message, wparam, lparam) {
            return;
        }
        SHARED_KEYS.message(message, wparam, lparam);
    }

    impl SharedKeys {
        const fn new() -> Self {
            Self(Mutex::new(None))
        }

        fn message(&self, message: u32, wparam: usize, lparam: isize) {
            use windows_sys::Win32::UI::WindowsAndMessaging as wm;

            let down = match message {
                wm::WM_KEYDOWN | wm::WM_SYSKEYDOWN => true,
                wm::WM_KEYUP | wm::WM_SYSKEYUP => false,
                wm::WM_SETFOCUS => {
                    *lock(&self.0) = Some(NO_KEYS);
                    return;
                }
                wm::WM_KILLFOCUS => {
                    *lock(&self.0) = None;
                    return;
                }
                _ => return,
            };
            let Ok(vk) = u8::try_from(wparam) else { return };
            if shared_key(u16::from(vk)) {
                let mut keys = lock(&self.0);
                let keys = keys.get_or_insert(NO_KEYS);
                let sides = &mut keys[usize::from(vk)];
                if lparam & (1 << 24) != 0 {
                    sides.extended = down;
                } else {
                    sides.plain = down;
                }
            }
        }

        fn sides(&self, vk: u8) -> KeySides {
            if let Some(keys) = lock(&self.0).as_ref() {
                return keys[usize::from(vk)];
            }
            let enter = u16::from(vk) == VK_RETURN;
            KeySides { plain: enter, extended: !enter }
        }

        fn push_vk(&self, vk: u8, scan: u32, out: &mut Vec<KeyState>) {
            let key = |scan_code| KeyState {
                scan_code,
                virtual_key: vk,
                ..Default::default()
            };
            if !shared_key(u16::from(vk)) || scan == 0 {
                out.push(key(scan));
                return;
            }
            let sides = self.sides(vk);
            let base = scan & 0xFF;
            if sides.plain {
                out.push(key(base));
            }
            if sides.extended {
                out.push(key(base | 0xE000));
            }
        }
    }

    /// Keys held down while our process has focus, none without it.
    /// V3-2.9: Reads the lock-free 256-bit `WM_INPUT` (`RIM_TYPEKEYBOARD`) bitmap
    /// (`0` Win32 syscalls/sec vs `122,000/s` `GetAsyncKeyState`!), falling back to
    /// `GetAsyncKeyState` only before the game window registers Raw Input.
    pub(super) fn keys() -> Vec<KeyState> {
        static SCAN_CODES: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
        let scan_codes = SCAN_CODES.get_or_init(|| {
            // SAFETY: plain read-only layout queries cached once per process.
            std::array::from_fn(|vk| unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC_EX) })
        });
        let mut out = Vec::new();
        if !focused() {
            super::mouse::clear_raw_keyboard();
            return out;
        }
        if super::mouse::raw_keyboard_active() {
            let words = super::mouse::snapshot_raw_keyboard();
            for (wi, mut bits) in words.into_iter().enumerate() {
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let vk = (wi * 64 + bit) as u8;
                    if vk < 0x08 || vk == 0xFF || ignored_vk(vk) {
                        continue;
                    }
                    SHARED_KEYS.push_vk(vk, scan_codes[usize::from(vk)], &mut out);
                }
            }
            return out;
        }
        // Pre-window fallback before `RIM_TYPEKEYBOARD` is registered.
        for vk in 0x08..=0xFE_u8 {
            if ignored_vk(vk) {
                continue;
            }
            // SAFETY: plain query.
            if unsafe { GetAsyncKeyState(i32::from(vk)) } < 0 {
                SHARED_KEYS.push_vk(vk, scan_codes[usize::from(vk)], &mut out);
            }
        }
        out
    }

    /// Excludes generic modifier VKs (`0x10..=0x12`) and synthetic Windows
    /// gamepad VKs (`0xC3..=0xDA`, `VK_GAMEPAD_*`) so controller presses never
    /// masquerade as keyboard events (`WL-E4`, `61-aura` `3737df5`).
    pub(super) fn ignored_vk(vk: u8) -> bool {
        (0x10..=0x12).contains(&vk) || (0xC3..=0xDA).contains(&vk)
    }

    #[cfg(test)]
    mod shared_key_tests {
        use super::*;
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_UP;
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;

        #[test]
        fn shared_virtual_keys_distinguish_extended_and_plain_sides() {
            const EXTENDED: isize = 1 << 24;
            let kb = SharedKeys::new();
            let emit = |vk: u16, scan: u32| {
                let mut out = Vec::new();
                kb.push_vk(vk as u8, scan, &mut out);
                out.into_iter().map(|k| k.scan_code).collect::<Vec<_>>()
            };
            assert_eq!(emit(VK_RETURN, 0x1C), vec![0x1C]);
            assert_eq!(emit(VK_UP, 0x48), vec![0xE048]);
            kb.message(wm::WM_SETFOCUS, 0, 0);
            assert!(emit(VK_RETURN, 0x1C).is_empty());
            kb.message(wm::WM_KEYDOWN, usize::from(VK_RETURN), EXTENDED);
            assert_eq!(emit(VK_RETURN, 0x1C), vec![0xE01C]);
            kb.message(wm::WM_KEYDOWN, usize::from(VK_RETURN), 0);
            assert_eq!(emit(VK_RETURN, 0x1C), vec![0x1C, 0xE01C]);
            kb.message(wm::WM_KEYUP, usize::from(VK_RETURN), EXTENDED);
            assert_eq!(emit(VK_RETURN, 0x1C), vec![0x1C]);
            kb.message(wm::WM_KILLFOCUS, 0, 0);
            assert_eq!(emit(VK_RETURN, 0x1C), vec![0x1C]);
        }
    }

    /// The foreground window is one of ours (the title's or our fallback).
    pub(super) fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

}

/// `LARP_TRAINER=1` (off by default): a page shared with a mod menu running inside the title
/// (the Z-ROX trainer). We publish the host pads' buttons there, and while the menu says it is
/// open, the buttons that drive it (D-pad, A, B, LB, RB) are held back from the title, so they
/// move the menu and not the game. The menu writes a heartbeat; one that stops (the menu gone)
/// ends the hold within a second. Without the switch no page is mapped and nothing changes.
///
/// Ported from Darner / Zettrox's `cgbj-controller-hold.patch` (Z-ROX), GPL-3.0.
mod menu_share {
    use super::{A, B, DOWN, LEFT, LEFT_SHOULDER, RIGHT, RIGHT_SHOULDER, UP};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{LazyLock, Mutex};
    use std::time::{Duration, Instant};

    /// "ZROX" in the address, 64 KiB aligned; the menu looks for the page here.
    pub const ADDRESS: usize = 0x5A52_4F58_0000;
    const MAGIC: u32 = 0x5A52_4F58;
    const MENU_BUTTONS: u32 = UP | DOWN | LEFT | RIGHT | A | B | LEFT_SHOULDER | RIGHT_SHOULDER;

    #[repr(C)]
    struct Page {
        magic: AtomicU32,
        version: AtomicU32,
        buttons: AtomicU32,
        menu_open: AtomicU32,
        heartbeat: AtomicU32,
    }

    static PAGE: LazyLock<Option<&'static Page>> =
        LazyLock::new(|| if super::super::trainer() { map() } else { None });
    static BEAT: Mutex<(u32, Option<Instant>)> = Mutex::new((0, None));

    #[cfg(windows)]
    fn map() -> Option<&'static Page> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh committed page at a fixed address, or null if it is taken.
        let at = unsafe { VirtualAlloc(ADDRESS as *const _, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if at as usize != ADDRESS {
            tracing::info!("trainer menu page not mapped (address taken)");
            return None;
        }
        // SAFETY: committed, zeroed, ours for the process' life; only atomics live there.
        let page = unsafe { &*(at as *const Page) };
        page.version.store(1, Ordering::Relaxed);
        page.magic.store(MAGIC, Ordering::Release);
        tracing::info!("trainer menu page mapped (LARP_TRAINER=1)");
        Some(page)
    }

    #[cfg(not(windows))]
    fn map() -> Option<&'static Page> {
        None
    }

    /// Publishes the host pads' `buttons`; returns the buttons to hold back from the title.
    pub fn exchange(buttons: u32) -> u32 {
        let Some(page) = *PAGE else { return 0 };
        page.buttons.store(buttons, Ordering::Release);
        if page.menu_open.load(Ordering::Acquire) != 1 {
            return 0;
        }
        let beat = page.heartbeat.load(Ordering::Acquire);
        let mut last = BEAT.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if last.0 != beat || last.1.is_none() {
            *last = (beat, Some(now));
        }
        if last.1.is_some_and(|t| now.duration_since(t) > Duration::from_secs(1)) {
            return 0;
        }
        MENU_BUTTONS
    }
}

#[cfg(test)]
mod w11_switch_tests {
    use super::mouse::ControlsMode::{Auto, Mnk, Pad};
    use super::{mixed_maps_keys, parse_mixed_input_env, sdl_allowed};

    #[test]
    fn larp_sdl_off_values_skip_sdl_and_others_keep_it() {
        for off in ["0", "off", "OFF", "false", "False", "no", "NO", " 0 ", "off\n"] {
            assert!(!sdl_allowed(Some(off)), "{off:?}");
        }
        for on in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("yes"), Some("auto")] {
            assert!(sdl_allowed(on), "{on:?}");
        }
    }

    #[test]
    fn mixed_input_bypasses_auto_lockout_only_when_enabled() {
        assert!(parse_mixed_input_env(None, Auto));
        assert!(parse_mixed_input_env(None, Mnk));
        assert!(!parse_mixed_input_env(None, Pad));
        assert!(!parse_mixed_input_env(Some("0"), Auto));
        assert!(parse_mixed_input_env(Some("1"), Pad));
        assert!(mixed_maps_keys(Auto, true, true, true));
        assert!(!mixed_maps_keys(Auto, false, true, true));
        assert!(mixed_maps_keys(Auto, false, false, true));
        assert!(mixed_maps_keys(Mnk, false, true, true));
        assert!(!mixed_maps_keys(Pad, true, false, true));
        assert!(mixed_maps_keys(Pad, true, false, false));
    }

    #[test]
    fn idle_pad_and_empty_slot_threads_back_off_only_when_unfocused() {
        use super::{empty_slot_recheck, idle_poll_interval};
        use std::time::Duration;
        let base = Duration::from_millis(2);
        // Focused never backs off regardless of duration.
        assert_eq!(idle_poll_interval(base, true, Duration::from_secs(60)), base);
        // Unfocused stays snappy briefly, then backs off cleanly.
        assert_eq!(idle_poll_interval(base, false, Duration::from_millis(500)), base);
        assert_eq!(
            idle_poll_interval(base, false, Duration::from_secs(3)),
            Duration::from_millis(16)
        );
        assert_eq!(
            idle_poll_interval(base, false, Duration::from_secs(15)),
            Duration::from_millis(50)
        );
        let slot_base = Duration::from_secs(1);
        assert_eq!(empty_slot_recheck(slot_base, true), slot_base);
        assert_eq!(empty_slot_recheck(slot_base, false), Duration::from_secs(5));
    }
}

fn is_modifier_vk(vk: u8) -> bool {
    matches!(vk, 0x10..=0x12 | 0xA0..=0xA5)
}

fn is_host_hotkey_vk(vk: u8, panel_vk: u8, menu_vk: u8) -> bool {
    vk == 0x7B || vk == panel_vk || vk == menu_vk
}

/// Returns `true` only when post-hotkey keys contain real gameplay keyboard input
/// that should switch `LARP_PROMPTS=auto` to KB/M glyphs.
fn has_gameplay_kb_input(
    keys_after_hotkeys: &[KeyState],
    consumed_hotkey: bool,
    f9_held: bool,
    panel_vk: u8,
    menu_vk: u8,
    viper_synthetic: impl Fn(u8) -> bool,
) -> bool {
    if f9_held || keys_after_hotkeys.is_empty() {
        return false;
    }
    keys_after_hotkeys.iter().any(|k| {
        let vk = k.virtual_key;
        !is_host_hotkey_vk(vk, panel_vk, menu_vk)
            && !viper_synthetic(vk)
            && !(consumed_hotkey && is_modifier_vk(vk))
    })
}

/// Computes `gameinput: poll` sleep cadence (`CR-9`): keeps full `base` cadence
/// (500 Hz default) while focused or freshly unfocused, and backs off gently
/// only after sustained unfocused idle so background CPU drops without adding
/// foreground KB+M or controller latency.
fn idle_poll_interval(base: Duration, focused: bool, unfocused_for: Duration) -> Duration {
    if focused || unfocused_for < Duration::from_secs(2) {
        base
    } else if unfocused_for < Duration::from_secs(10) {
        base.max(Duration::from_millis(16))
    } else {
        base.max(Duration::from_millis(50))
    }
}

/// Logs once when a pad rests off centre or with a stuck button untouched for 10 s.
fn note_resting_pad(pad: &PadState, moved: bool, resting: bool) {
    static SINCE: Mutex<Option<Instant>> = Mutex::new(None);
    static SAID: std::sync::Once = std::sync::Once::new();
    let mut since = lock(&SINCE);
    if moved || !resting {
        *since = None;
        return;
    }
    let at = *since.get_or_insert_with(Instant::now);
    if at.elapsed() >= Duration::from_secs(10) {
        SAID.call_once(|| {
            tracing::warn!(
                pad = ?pad,
                "host pads: a pad rests off centre or with a button down, untouched for 10 s (worn stick or stuck button); ignored for prompt switching"
            );
        });
    }
}

/// Computes `gameinput: empty slots` recheck cadence (`CR-9`): keeps `base`
/// (`1 s`) while focused and backs off to `5 s` while unfocused so slow
/// `XInputGetState` probes on empty slots stop burning CPU when alt-tabbed.
fn empty_slot_recheck(base: Duration, focused: bool) -> Duration {
    if focused {
        base
    } else {
        base.max(Duration::from_secs(5))
    }
}

#[cfg(test)]
mod wl_e4_tests {
    use super::PadState;

    #[test]
    fn worn_stick_resting_off_centre_does_not_steal_prompts() {
        let worn = PadState {
            left_x: 0.31,
            right_trigger: 0.27,
            ..Default::default()
        };
        let jitter = PadState {
            left_x: 0.33,
            right_trigger: 0.26,
            ..Default::default()
        };
        assert!(worn.pressed());
        assert!(!jitter.moved_from(&worn));
    }

    #[test]
    fn new_button_press_or_stick_push_counts_as_active_pad() {
        let rest = PadState {
            left_x: 0.31,
            ..Default::default()
        };
        assert!(PadState { buttons: 1, ..rest }.moved_from(&rest));
        assert!(PadState { left_x: 0.9, ..rest }.moved_from(&rest));
        assert!(PadState { right_y: -0.8, ..rest }.moved_from(&rest));
        let held = PadState { buttons: 1, ..rest };
        assert!(!held.moved_from(&held));
    }

    #[cfg(windows)]
    #[test]
    fn ignored_vk_excludes_modifiers_and_gamepad_range() {
        for vk in 0x10..=0x12u8 {
            assert!(super::host::ignored_vk(vk), "mod vk {vk:#x}");
        }
        for vk in 0xC3..=0xDAu8 {
            assert!(super::host::ignored_vk(vk), "gamepad vk {vk:#x}");
        }
        assert!(!super::host::ignored_vk(0xC2));
        assert!(!super::host::ignored_vk(0xDB));
        assert!(!super::host::ignored_vk(b'W'));
    }

    #[test]
    fn hotkey_remapping_refuses_f11_and_xbox_view_tap_hold_splits_400ms() {
        assert_eq!(super::hotkey_vk_from_name("f11", 0x79), 0x79);
        assert_eq!(super::hotkey_vk_from_name("F11", 0x78), 0x78);
        assert_eq!(super::hotkey_vk_from_name("f12", 0x79), 0x7B);
        assert_eq!(super::hotkey_vk_from_name("home", 0x78), 0x24);

        let mut st = super::XboxViewTapHold::default();
        assert_eq!(st.step(true, 100), (false, false));
        assert_eq!(st.step(true, 300), (false, false));
        assert_eq!(st.step(false, 350), (true, false)); // short tap -> VIEW
        assert_eq!(st.step(true, 1000), (false, false));
        assert_eq!(st.step(true, 1400), (false, true)); // >=400 ms hold -> MENU once
        assert_eq!(st.step(true, 1600), (false, false));
        assert_eq!(st.step(false, 1700), (false, false)); // release after hold -> no VIEW tap
    }

    #[test]
    fn first_person_key_remapping_defaults_f7_and_rejects_f11() {
        use std::sync::atomic::Ordering;
        assert_eq!(super::hotkey_vk_from_name("f7", 0x76), 0x76);
        assert_eq!(super::hotkey_vk_from_name("f8", 0x76), 0x77);
        assert_eq!(super::hotkey_vk_from_name("f11", 0x76), 0x76);
        assert_eq!(super::hotkey_vk_from_name("F11", 0x76), 0x76);
        assert_eq!(super::menu_key_target_vk(0x76, 0x79, 0x77), 0x77);
        assert_eq!(super::menu_key_target_vk(0x79, 0x7B, 0x77), 0x7B);
        assert_eq!(super::menu_key_target_vk(0x0D, 0x7B, 0x77), 0x0D);

        let prev = super::FIRST_PERSON_KEY_VK.load(Ordering::Acquire);
        super::set_first_person_key("f8");
        assert_eq!(super::FIRST_PERSON_KEY_VK.load(Ordering::Acquire), 0x77);
        super::set_first_person_key("f11");
        assert_eq!(super::FIRST_PERSON_KEY_VK.load(Ordering::Acquire), 0x76);
        super::set_first_person_key("home");
        assert_eq!(super::FIRST_PERSON_KEY_VK.load(Ordering::Acquire), 0x24);
        super::FIRST_PERSON_KEY_VK.store(prev, Ordering::Release);
    }

    #[test]
    fn host_hotkeys_do_not_trigger_kb_mouse_prompt_switch() {
        use super::{KeyState, has_gameplay_kb_input};
        let key = |vk: u8| KeyState { scan_code: 0, code_point: 0, virtual_key: vk, dead_key: false };
        let (f9, f10, f12) = (0x78u8, 0x79u8, 0x7Bu8);

        // Unconsumed host-only hotkeys and empty post-filter lists never flip prompts.
        assert!(!has_gameplay_kb_input(&[], true, false, f9, f10, |_| false));
        assert!(!has_gameplay_kb_input(&[key(f12)], false, false, f9, f10, |_| false));
        assert!(!has_gameplay_kb_input(&[key(f9)], false, false, f9, f10, |_| false));
        assert!(!has_gameplay_kb_input(&[key(f10)], false, false, f9, f10, |_| false));
        // F9 overlay chords (e.g. F9 + ArrowRight) never flip prompts.
        assert!(!has_gameplay_kb_input(&[key(0x27)], true, true, f9, f10, |_| false));
        // Leftover modifier after consuming Ctrl+F12 / Shift+2 / Shift+F11 never flips prompts.
        assert!(!has_gameplay_kb_input(&[key(0xA2)], true, false, f9, f10, |_| false));
        assert!(!has_gameplay_kb_input(&[key(0xA0)], true, false, f9, f10, |_| false));
        // Synthetic VIper Start+Select key tap never flips prompts.
        assert!(!has_gameplay_kb_input(&[key(0x73)], false, false, f9, f10, |vk| vk == 0x73));

        // Real gameplay keys (W, plain sprint LShift, or W held during F12) still switch immediately.
        assert!(has_gameplay_kb_input(&[key(b'W')], false, false, f9, f10, |_| false));
        assert!(has_gameplay_kb_input(&[key(0xA0)], false, false, f9, f10, |_| false));
        assert!(has_gameplay_kb_input(&[key(b'W')], true, false, f9, f10, |_| false));
        assert!(has_gameplay_kb_input(&[key(0x73)], false, false, f9, f10, |_| false));
    }

    #[test]
    fn pin_rcu_epoch_retries_if_epoch_advances_and_keeps_guards_balanced() {
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
        let epoch = AtomicU64::new(0);
        let guard = [AtomicU32::new(0), AtomicU32::new(0)];
        let slot = super::pin_rcu_epoch(&epoch, &guard);
        assert_eq!(slot, 0);
        assert_eq!(guard[0].load(Ordering::Relaxed), 1);
        assert_eq!(guard[1].load(Ordering::Relaxed), 0);
        guard[slot].fetch_sub(1, Ordering::Release);

        epoch.store(3, Ordering::SeqCst);
        let slot2 = super::pin_rcu_epoch(&epoch, &guard);
        assert_eq!(slot2, 1);
        assert_eq!(guard[0].load(Ordering::Relaxed), 0);
        assert_eq!(guard[1].load(Ordering::Relaxed), 1);
        guard[slot2].fetch_sub(1, Ordering::Release);
    }

    #[test]
    fn register_device_async_writes_token_before_releasing_lock() {
        use std::sync::atomic::Ordering;
        extern "system" fn noop_cb(
            _token: u64,
            _ctx: *mut std::ffi::c_void,
            _dev: *const super::Device,
            _ts: u64,
            _cur: u32,
            _prev: u32,
        ) {
        }
        let hub = &*super::HUB;
        let obj = &hub.object as *const super::Object;
        let mut tok = 0u64;
        let hr = super::register_device(
            obj,
            std::ptr::null(),
            super::GAMEPAD_KIND,
            super::STATUS_CONNECTED,
            super::ASYNC_ENUMERATION,
            std::ptr::null_mut(),
            Some(noop_cb),
            &mut tok,
        );
        assert_eq!(hr, super::S_OK);
        assert_ne!(tok, 0);
        // Clean up the test callback registration immediately.
        let mut state = hub.state();
        state.callbacks.retain(|r| r.token != tok);
        state.pending.retain(|e| e.registration.token != tok);
        let _ = super::NEXT_TOKEN.load(Ordering::Relaxed);
    }
}
