//! Host pads through SDL3's gamepad API: XInput's pads, and those XInput
//! does not see, the DualShock 4 and the DualSense over USB and Bluetooth.
//! `SDL3.dll` is loaded at run time from the folder `LARP_SDL_PATH` names,
//! else from beside the executable; without it, or when SDL's gamepads do
//! not start, the pads come from XInput (`super::host`). The keyboard is
//! read as with XInput (`host::keys`).
//!
//! One thread owns SDL. It starts it, then every [`TICK`] updates the pads,
//! opens those that came and closes those that went, writes each slot's
//! state into a snapshot, and applies the motor speeds the title asked for.
//! [`Sdl::pad`] reads the snapshot and never calls SDL. Pads take the lowest
//! free slot in the order SDL lists them (the order they connected); a slot
//! is free again when its pad goes. A pad beyond the slots gets one when
//! one is free.
//!
//! SDL has no packet number: the thread counts the changes of each pad's
//! state it sees, and that count stands in for XInput's in the counters and
//! the edge lines ([`super::Packets`]): it rises by more than one between
//! two polls when the pad changed more than once between them.
//!
//! SDL's video subsystem is not started, so SDL makes no window to show;
//! its joystick code makes message-only windows, which no enumeration of
//! windows lists.

#[path = "impulse/mod.rs"]
pub(super) mod impulse;

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, TranslateMessage,
};

use super::{
    A, B, ConnectedPad, DOWN, GUIDE, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PADS,
    Packets, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, Rumbler, Source, UP, VIEW, X, Y,
    dualsense, host, lock,
};

/// The thread's period. XInput is read at each poll (`super::POLL`, 8 ms);
/// a snapshot is at most this much older than SDL's state when a poll
/// reads it.
const TICK: Duration = Duration::from_millis(1);
/// Slow hot-plug scan interval when zero SDL pads are connected (`W14E-3`,
/// `02-larpcity #397` adaptive SDL throttle; `LARP_SDL_THROTTLE=0` disables).
const NO_PAD_TICK: Duration = Duration::from_millis(50);
/// Reduced tick interval when a pad is connected while unfocused and silent.
const UNFOCUSED_TICK: Duration = Duration::from_millis(4);

fn throttle_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_SDL_THROTTLE")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

fn poll_interval(throttle: bool, any_pad: bool, focused: bool, rumble_active: bool) -> Duration {
    if !throttle {
        return TICK;
    }
    if !any_pad {
        NO_PAD_TICK
    } else if focused || rumble_active {
        TICK
    } else {
        UNFOCUSED_TICK
    }
}
/// How long the hub's start waits for SDL to start before it gives up on it.
const START_WAIT: Duration = Duration::from_secs(10);
/// SDL runs a rumble for a duration; the title, as XInput, sets a speed
/// that holds until the next. A speed is sent for this long and sent again
/// after [`RUMBLE_RESEND`] (SDL then only moves its end), so it holds until
/// the title changes it, and ends by itself should this thread stop.
const RUMBLE_HOLD_MS: u32 = 2000;
const RUMBLE_RESEND: Duration = Duration::from_secs(1);
/// A trigger at least this far down (of 32767) counts as down in the edge
/// lines: half way, as XInput's 128 of 255.
const TRIGGER_DOWN: i16 = 16384;

const SDL_INIT_GAMEPAD: u32 = 0x2000;
/// `SDL_HintPriority::SDL_HINT_OVERRIDE`: overrides environment variables
/// (`W18A-8`, `02-larpcity b2d062162` GPL-3.0-or-later).
const SDL_HINT_OVERRIDE: c_int = 2;
/// Sony VID/PID pairs owned by `super::playstation`'s direct HID reader (`W18A-8`).
const PS_IGNORE_DEVICES: &str = "0x054C/0x05C4,0x054C/0x09CC,0x054C/0x0BA0,0x054C/0x0CE6,0x054C/0x0DF2";
/// Stage 0 counter: failed rumble-stop writes queued for immediate retry (`W19Q-3C`).
static RUMBLE_STOP_RETRIES: AtomicU64 = AtomicU64::new(0);
/// Stage 0 counter: event-driven SDL HID hotplug wake notifications (`W20E-1`).
static HOTPLUG_WAKES: AtomicU64 = AtomicU64::new(0);
/// Stage 0 counter: duplicate button-press edges suppressed across slot handoffs (`W20E-1`).
static DUP_PRESSES_DROPPED: AtomicU64 = AtomicU64::new(0);
/// Latest active SDL prompt pad kind for startup/prompt queries (`W19A-4 #2`).
static LATEST_PROMPT_PAD: AtomicU8 = AtomicU8::new(ConnectedPad::None as u8);
/// Periodic fallback hotplug check when a pad is connected and no PnP event arrived.
const HOTPLUG_SAFETY_POLL: Duration = Duration::from_secs(1);
/// Deduplication window suppressing duplicate identical presses during slot handoff/reconnect.
const DUP_PRESS_WINDOW: Duration = Duration::from_millis(60);

/// Merges Sony HID VID/PID pairs in front of any existing
/// `SDL_GAMECONTROLLER_IGNORE_DEVICES` value, including `@file` references
/// (`W18A-8`). Never logs the user's list or `@file` contents.
fn build_ignore_devices_hint(
    existing: Option<&str>,
    read_file: impl FnOnce(&str) -> Option<String>,
) -> CString {
    let raw = existing.map(str::trim).unwrap_or("");
    let resolved = if let Some(path) = raw.strip_prefix('@') {
        read_file(path.trim()).unwrap_or_default()
    } else {
        raw.to_owned()
    };
    let tail = resolved.trim();
    if tail.is_empty() {
        return CString::new(PS_IGNORE_DEVICES).expect("static ASCII ignore list");
    }
    // Check whether the user's list consists purely of plain `0xVVVV/0xPPPP` pairs
    // so we can drop redundant Sony entries cleanly while preserving unknown text verbatim.
    let ours: Vec<&str> = PS_IGNORE_DEVICES.split(',').collect();
    let is_plain_pair = |tok: &str| {
        let Some((v, p)) = tok.split_once('/') else { return false };
        let hex = |s: &str| {
            s.strip_prefix("0x")
                .or_else(|| s.strip_prefix("0X"))
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_hexdigit()))
        };
        hex(v) && hex(p)
    };
    let tokens: Vec<&str> = tail.split(',').map(str::trim).filter(|t| !t.is_empty()).collect();
    let mut parts: Vec<String> = Vec::new();
    if tokens.iter().all(|t| is_plain_pair(t)) {
        for &pair in &ours {
            if !tokens.iter().any(|t| t.eq_ignore_ascii_case(pair)) {
                parts.push(pair.to_owned());
            }
        }
        parts.extend(tokens.into_iter().map(str::to_owned));
    } else {
        // Put our pairs FIRST so an unfinished trailing `0x` in user text cannot swallow `/`.
        parts.extend(ours.into_iter().map(str::to_owned));
        parts.push(tail.to_owned());
    }
    let joined = parts.join(",").replace('\0', "");
    CString::new(joined).unwrap_or_else(|_| CString::new(PS_IGNORE_DEVICES).expect("static ASCII ignore list"))
}

/// Returns whether a rumble write should remain queued for retry on the next tick:
/// failed stop writes must retry (`W19Q-3C`) so motors cannot stay spinning.
#[inline]
fn next_rumble_state(stop: bool, sent: bool, speeds: (u16, u16), now: Instant) -> (Option<((u16, u16), Instant)>, bool) {
    if stop {
        if sent {
            (None, false)
        } else {
            // Keep pending stop marked so next tick retries `(0, 0, 0)` immediately.
            (Some(((0, 0), now - RUMBLE_RESEND)), true)
        }
    } else {
        (Some((speeds, now)), false)
    }
}
const SDL_JOYSTICK_CONNECTION_WIRELESS: c_int = 2;
/// `SDL_GAMEPAD_BUTTON_BACK`: Xbox View, a DualSense's Create.
const BACK: c_int = 4;
/// `SDL_GAMEPAD_BUTTON_TOUCHPAD`: View on a DualSense in PS5 Parity mode.
const DUALSENSE_VIEW: c_int = 20;

/// `SDL_GamepadButton` by position (south: Xbox A, PlayStation cross), and
/// our bit for it. Guide (5) maps to host-only `GUIDE` (F10 toggle, masked out
/// before title readings); touchpad click (20) maps to `VIEW`.
const BUTTONS: [(c_int, u32); 16] = [
    (0, A), // south
    (1, B), // east
    (2, X), // west
    (3, Y), // north
    (4, VIEW),
    (5, GUIDE), // Xbox Guide / PS / Home (host-only F10 toggle)
    (6, MENU),  // start
    (7, LEFT_STICK),
    (8, RIGHT_STICK),
    (9, LEFT_SHOULDER),
    (10, RIGHT_SHOULDER),
    (11, UP),
    (12, DOWN),
    (13, LEFT),
    (14, RIGHT),
    (20, VIEW), // touchpad click
];
/// `SDL_GamepadAxis`: left x and y, right x and y, left and right trigger.
const AXES: usize = 6;

/// SDL's hints for a process that is not SDL's app, set before it starts
/// (`SDL_hints.h`).
const HINTS: [(&CStr, &CStr); 7] = [
    // SDL would set the system timer to 1 ms for the process: the title's
    // timing would then differ with SDL3.dll there or not.
    (c"SDL_TIMER_RESOLUTION", c"0"),
    // SDL would turn SIGINT and SIGTERM into a quit event nobody here reads
    // (documented for POSIX; set wherever).
    (c"SDL_NO_SIGNAL_HANDLERS", c"1"),
    // The pads are read whatever window has focus, as XInput reads them;
    // focus is the layer's to judge (the keyboard's).
    (c"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", c"1"),
    // Enable WGI / RawInput / HIDAPI backends so Xbox impulse triggers and
    // DualSense adaptive trigger effects work cleanly under SDL3 on Windows.
    (c"SDL_JOYSTICK_WGI", c"1"),
    (c"SDL_JOYSTICK_RAWINPUT", c"1"),
    (c"SDL_JOYSTICK_RAWINPUT_CORRELATE_XINPUT", c"1"),
    (c"SDL_JOYSTICK_HIDAPI", c"1"),
];

type Gamepad = *mut c_void;
type Export = unsafe extern "system" fn() -> isize;

/// The SDL functions used, with their signatures from SDL 3.4's headers.
macro_rules! api {
    (
        required { $($field:ident: $name:literal => $ty:ty,)* }
        optional { $($opt_field:ident: $opt_name:literal => $opt_ty:ty,)* }
    ) => {
        struct Api {
            $($field: $ty,)*
            $($opt_field: Option<$opt_ty>,)*
        }

        impl Api {
            fn bind(find: impl Fn(&CStr) -> Result<Export, String>) -> Result<Api, String> {
                Ok(Api {
                    $($field: {
                        let f = find($name)?;
                        // SAFETY: SDL's export of that name, of that signature.
                        unsafe { std::mem::transmute::<Export, $ty>(f) }
                    },)*
                    $($opt_field: find($opt_name).ok().map(|f| {
                        // SAFETY: optional SDL3 export of that name and signature.
                        unsafe { std::mem::transmute::<Export, $opt_ty>(f) }
                    }),)*
                })
            }
        }
    };
}

api! {
    required {
        get_version: c"SDL_GetVersion" => unsafe extern "C" fn() -> c_int,
        set_main_ready: c"SDL_SetMainReady" => unsafe extern "C" fn(),
        set_hint: c"SDL_SetHint" => unsafe extern "C" fn(*const c_char, *const c_char) -> bool,
        init: c"SDL_Init" => unsafe extern "C" fn(u32) -> bool,
        quit: c"SDL_Quit" => unsafe extern "C" fn(),
        get_error: c"SDL_GetError" => unsafe extern "C" fn() -> *const c_char,
        free: c"SDL_free" => unsafe extern "C" fn(*mut c_void),
        set_joystick_events_enabled: c"SDL_SetJoystickEventsEnabled" => unsafe extern "C" fn(bool),
        set_gamepad_events_enabled: c"SDL_SetGamepadEventsEnabled" => unsafe extern "C" fn(bool),
        update_gamepads: c"SDL_UpdateGamepads" => unsafe extern "C" fn(),
        get_gamepads: c"SDL_GetGamepads" => unsafe extern "C" fn(*mut c_int) -> *mut u32,
        open_gamepad: c"SDL_OpenGamepad" => unsafe extern "C" fn(u32) -> Gamepad,
        close_gamepad: c"SDL_CloseGamepad" => unsafe extern "C" fn(Gamepad),
        gamepad_connected: c"SDL_GamepadConnected" => unsafe extern "C" fn(Gamepad) -> bool,
        get_gamepad_name: c"SDL_GetGamepadName" => unsafe extern "C" fn(Gamepad) -> *const c_char,
        get_gamepad_button: c"SDL_GetGamepadButton" => unsafe extern "C" fn(Gamepad, c_int) -> bool,
        get_gamepad_axis: c"SDL_GetGamepadAxis" => unsafe extern "C" fn(Gamepad, c_int) -> i16,
        rumble_gamepad: c"SDL_RumbleGamepad" => unsafe extern "C" fn(Gamepad, u16, u16, u32) -> bool,
    }
    optional {
        set_hint_with_priority: c"SDL_SetHintWithPriority" => unsafe extern "C" fn(*const c_char, *const c_char, c_int) -> bool,
        rumble_gamepad_triggers: c"SDL_RumbleGamepadTriggers" => unsafe extern "C" fn(Gamepad, u16, u16, u32) -> bool,
        get_gamepad_properties: c"SDL_GetGamepadProperties" => unsafe extern "C" fn(Gamepad) -> u32,
        get_boolean_property: c"SDL_GetBooleanProperty" => unsafe extern "C" fn(u32, *const c_char, bool) -> bool,
        get_gamepad_vendor: c"SDL_GetGamepadVendor" => unsafe extern "C" fn(Gamepad) -> u16,
        get_gamepad_product: c"SDL_GetGamepadProduct" => unsafe extern "C" fn(Gamepad) -> u16,
        get_gamepad_type: c"SDL_GetGamepadType" => unsafe extern "C" fn(Gamepad) -> c_int,
        get_gamepad_power_info: c"SDL_GetGamepadPowerInfo" => unsafe extern "C" fn(Gamepad, *mut c_int) -> c_int,
        get_gamepad_connection_state: c"SDL_GetGamepadConnectionState" => unsafe extern "C" fn(Gamepad) -> c_int,
        get_gamepad_name_for_id: c"SDL_GetGamepadNameForID" => unsafe extern "C" fn(u32) -> *const c_char,
        get_gamepad_type_for_id: c"SDL_GetGamepadTypeForID" => unsafe extern "C" fn(u32) -> c_int,
        send_gamepad_effect: c"SDL_SendGamepadEffect" => unsafe extern "C" fn(Gamepad, *const c_void, c_int) -> bool,
        set_gamepad_led: c"SDL_SetGamepadLED" => unsafe extern "C" fn(Gamepad, u8, u8, u8) -> bool,
        get_real_gamepad_type: c"SDL_GetRealGamepadType" => unsafe extern "C" fn(Gamepad) -> c_int,
        get_gamepad_path: c"SDL_GetGamepadPath" => unsafe extern "C" fn(Gamepad) -> *const c_char,
        hid_open_path: c"SDL_hid_open_path" => unsafe extern "C" fn(*const c_char) -> *mut c_void,
        hid_get_feature_report: c"SDL_hid_get_feature_report" => unsafe extern "C" fn(*mut c_void, *mut u8, usize) -> c_int,
        hid_write: c"SDL_hid_write" => unsafe extern "C" fn(*mut c_void, *const u8, usize) -> c_int,
        hid_close: c"SDL_hid_close" => unsafe extern "C" fn(*mut c_void) -> c_int,
    }
}

/// Resolves candidate `SDL3.dll` paths from `LARP_SDL_PATH` (accepting either a folder
/// or a direct `...\SDL3.dll` file path) or falls back to the executable directory.
fn sdl_candidates(env_val: Option<&std::ffi::OsStr>, exe_dir: &std::path::Path) -> Vec<PathBuf> {
    match env_val.filter(|p| !p.is_empty()) {
        Some(raw) => {
            let p = PathBuf::from(raw);
            let looks_like_dll = p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("SDL3.dll"));
            if p.is_file() || looks_like_dll {
                vec![p]
            } else {
                vec![p.join("SDL3.dll")]
            }
        }
        None => vec![exe_dir.join("SDL3.dll"), exe_dir.join("D3D12").join("SDL3.dll")],
    }
}

impl Api {
    /// `SDL3.dll` from `LARP_SDL_PATH` (folder or direct `SDL3.dll` path) or the
    /// executable's (`SDL3.dll` or `D3D12\SDL3.dll`), and its path.
    fn load() -> Result<(Api, PathBuf), String> {
        let env_val = std::env::var_os("LARP_SDL_PATH");
        let exe_dir = if env_val.as_deref().is_some_and(|p| !p.is_empty()) {
            PathBuf::new()
        } else {
            std::env::current_exe()
                .map_err(|e| format!("no SDL3.dll: the executable's folder is not known ({e})"))?
                .parent()
                .map(PathBuf::from)
                .unwrap_or_default()
        };
        let candidates = sdl_candidates(env_val.as_deref(), &exe_dir);
        let mut loaded = None;
        let mut last_err = None;
        for path in &candidates {
            let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
            // SAFETY: a terminated path.
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if !module.is_null() {
                loaded = Some((module, path.clone()));
                break;
            }
            last_err = Some((path.clone(), std::io::Error::last_os_error()));
        }
        let (module, path) = match loaded {
            Some(found) => found,
            None => {
                let (path, err) = last_err.expect("non-empty candidate list");
                return Err(format!(
                    "SDL3.dll not loaded from {} ({}; LARP_SDL_PATH names its folder)",
                    path.display(),
                    err
                ));
            }
        };
        let api = Api::bind(|name| {
            // SAFETY: a loaded module and a terminated name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
                .ok_or_else(|| format!("{} has no {}", path.display(), name.to_string_lossy()))
        })?;
        Ok((api, path))
    }

    /// SDL's message for the last error on this thread.
    fn error(&self) -> String {
        // SAFETY: SDL's own string, valid until its next call on this thread.
        unsafe { text((self.get_error)()) }
    }

    /// The pads SDL lists now, in the order they connected; `None` when SDL
    /// fails to say.
    fn gamepads(&self) -> Option<Vec<u32>> {
        let mut count = 0;
        // SAFETY: room for the count.
        let list = unsafe { (self.get_gamepads)(&mut count) };
        if list.is_null() {
            return None;
        }
        // SAFETY: SDL's array of `count` ids, freed with SDL_free.
        let ids = unsafe { std::slice::from_raw_parts(list, count.max(0) as usize) }.to_vec();
        // SAFETY: as above.
        unsafe { (self.free)(list.cast()) };
        Some(ids)
    }
}

/// A C string of SDL's, or "" for none.
///
/// # Safety
/// `s` is null or a terminated string.
unsafe fn text(s: *const c_char) -> String {
    if s.is_null() {
        String::new()
    } else {
        // SAFETY: the caller's.
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}

/// A slot's pad as the poll reads it.
#[derive(Clone, Copy)]
struct Snapshot {
    state: PadState,
    /// What is down, in [`Packets`]' layout.
    down: u32,
    /// The changes of the slot's state the thread has seen.
    changes: u32,
}

/// Between the thread and the source.
pub(super) struct Shared {
    pads: Mutex<[Option<Snapshot>; PADS]>,
    /// The 4 motor speeds `[low, high, left_trigger, right_trigger]` the title
    /// asked for last per slot that the thread has not sent yet.
    rumble: Mutex<[Option<[u16; 4]>; PADS]>,
    /// Live connected physical controller kind ([`ConnectedPad as u8`]).
    pad_kind: AtomicU8,
    /// Native PlayStation / Switch HID pad IDs filling empty SDL slots (`u64::MAX` = none).
    ps_slot_ids: [AtomicU64; PADS],
    /// Most-recently-active PlayStation HID pad ID for slot-0 rumble routing.
    last_active_ps_hid: AtomicU64,
}

impl Shared {
    /// Returns the connected physical controller kind SDL currently sees for prompts (`W19A-4 #2`).
    pub(super) fn prompt_pad(&self) -> ConnectedPad {
        ConnectedPad::from_u8(self.pad_kind.load(Ordering::Relaxed))
    }
}

/// Returns the latest SDL controller kind for startup button-prompt selection (`W19A-4 #2`).
#[allow(dead_code)]
pub(super) fn prompt_pad() -> ConnectedPad {
    ConnectedPad::from_u8(LATEST_PROMPT_PAD.load(Ordering::Relaxed))
}

/// Suppresses duplicate identical rising-edge button presses emitted within
/// [`DUP_PRESS_WINDOW`] across USB/BT handoff or hotplug reconnect (`W20E-1`).
#[derive(Clone, Copy, Debug, Default)]
struct DupPressGuard {
    last_pressed_mask: u32,
    last_pressed_at: Option<Instant>,
    prev_buttons: u32,
}

impl DupPressGuard {
    /// Filters `buttons`, stripping newly pressed bits identical to the previous
    /// press edge when repeated inside [`DUP_PRESS_WINDOW`].
    fn filter(&mut self, buttons: u32, now: Instant) -> (u32, bool) {
        let rising = buttons & !self.prev_buttons;
        self.prev_buttons = buttons;
        if rising != 0 {
            if rising == self.last_pressed_mask
                && self
                    .last_pressed_at
                    .is_some_and(|at| now.saturating_duration_since(at) < DUP_PRESS_WINDOW)
            {
                DUP_PRESSES_DROPPED.fetch_add(1, Ordering::Relaxed);
                return (buttons & !rising, true);
            }
            self.last_pressed_mask = rising;
            self.last_pressed_at = Some(now);
        }
        (buttons, false)
    }
}

/// The source: SDL's pads plus native PlayStation & Switch HID pads filling empty slots.
pub(super) struct Sdl {
    shared: Arc<Shared>,
    packets: Packets,
    ps_cache: Vec<(u64, PadState)>,
}

/// Merges two PlayStation HID pad states so an idle DualSense charging on USB
/// never monopolizes player-1 slot 0 when a second pad is actively used
/// (`FN2-INP.3`, adapted from `121-cointosser` `frame.rs:143-145` & `joined.rs`).
pub(super) fn merge_ps_state(a: PadState, b: PadState) -> PadState {
    let pick_axis = |x: f32, y: f32| if y.abs() > x.abs() { y } else { x };
    PadState {
        buttons: a.buttons | b.buttons,
        left_trigger: a.left_trigger.max(b.left_trigger),
        right_trigger: a.right_trigger.max(b.right_trigger),
        left_x: pick_axis(a.left_x, b.left_x),
        left_y: pick_axis(a.left_y, b.left_y),
        right_x: pick_axis(a.right_x, b.right_x),
        right_y: pick_axis(a.right_y, b.right_y),
    }
}

/// Resolves the HID pad for an empty host slot (`empty_before`).
/// When multiple PlayStation HID pads are connected, ORs their states onto
/// player-1 slot 0 and routes rumble to `last_active` (switching to whichever
/// pad is actively pressed without oscillating when both move). Switch HID pads
/// fill subsequent slots without duplicating idle PlayStation pads.
pub(super) fn select_ps_hid_slot(
    cache: &[(u64, PadState)],
    empty_before: usize,
    last_active: &AtomicU64,
) -> Option<(u64, PadState)> {
    let mut ps_count = 0usize;
    let mut first_ps: Option<(u64, PadState)> = None;
    let mut merged = PadState::default();
    let mut prev_active_present = false;
    let mut prev_active_pressed = false;
    let mut first_pressed_id: Option<u64> = None;
    let prev_active = last_active.load(Ordering::Relaxed);
    for &(id, pad) in cache
        .iter()
        .filter(|(id, _)| *id != u64::MAX && *id < super::switch::ID_BASE)
    {
        if ps_count == 0 {
            first_ps = Some((id, pad));
            merged = pad;
        } else {
            merged = merge_ps_state(merged, pad);
        }
        ps_count += 1;
        let pressed = pad.pressed();
        if id == prev_active {
            prev_active_present = true;
            prev_active_pressed = pressed;
        }
        if pressed && first_pressed_id.is_none() {
            first_pressed_id = Some(id);
        }
    }
    if ps_count > 0 {
        if empty_before == 0 {
            let target_id = if prev_active_pressed {
                prev_active
            } else if let Some(active_id) = first_pressed_id {
                if prev_active != active_id {
                    last_active.store(active_id, Ordering::Relaxed);
                    if prev_active != u64::MAX && prev_active_present {
                        super::note_ps_rumble_handoff();
                    }
                }
                active_id
            } else if prev_active_present {
                prev_active
            } else {
                let id = first_ps.map_or(u64::MAX, |(id, _)| id);
                last_active.store(id, Ordering::Relaxed);
                id
            };
            if ps_count > 1 && merged.pressed() {
                super::note_ps_multi_merge();
            }
            return Some((target_id, merged));
        }
        return cache
            .iter()
            .copied()
            .filter(|(id, _)| *id >= super::switch::ID_BASE && *id != u64::MAX)
            .nth(empty_before - 1);
    }
    cache.get(empty_before).copied()
}

/// Suppresses any button already held in a controller's very first report until
/// released once (`W20E-1`, adapted from `09-darner` `generic.rs:273-290`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StuckButtons {
    initialized: bool,
    held_from_first: u32,
}

impl StuckButtons {
    /// Returns `(visible_buttons, suppressed_on_first_report)`.
    fn filter(&mut self, buttons: u32) -> (u32, bool) {
        if !self.initialized {
            self.initialized = true;
            self.held_from_first = buttons;
            return (0, buttons != 0);
        }
        self.held_from_first &= buttons;
        (buttons & !self.held_from_first, false)
    }
}

/// Replaces the PlayStation HID route stored for `slot`. When a PlayStation
/// HID pad leaves the slot (e.g. an SDL/XInput pad takes over or the slot
/// shifts/disconnects), calls `stop_hid` so motors cannot keep spinning
/// (`W18A-8`, `02-larpcity b2d062162` GPL-3.0-or-later).
fn swap_ps_slot_route(
    slot_id: &AtomicU64,
    new_hid: u64,
    stop_hid: impl FnOnce(u64),
) -> bool {
    let prev = slot_id.swap(new_hid, Ordering::Relaxed);
    if prev != new_hid && prev != u64::MAX && prev < super::switch::ID_BASE {
        stop_hid(prev);
        return true;
    }
    false
}

/// Sets an SDL hint at `SDL_HINT_OVERRIDE` (2) when `SDL_SetHintWithPriority`
/// is present, falling back to `SDL_SetHint` otherwise.
/// Returns `(used_override, succeeded)`.
fn set_hint_override(
    name: &CStr,
    value: &CStr,
    set_with_priority: Option<impl FnOnce(&CStr, &CStr, c_int) -> bool>,
    set_fallback: impl FnOnce(&CStr, &CStr) -> bool,
) -> (bool, bool) {
    if let Some(f) = set_with_priority {
        let ok = f(name, value, SDL_HINT_OVERRIDE);
        if !ok {
            tracing::warn!(
                hint = ?name,
                "host pads: SDL_SetHintWithPriority(SDL_HINT_OVERRIDE) refused"
            );
        }
        (true, ok)
    } else {
        let ok = set_fallback(name, value);
        if !ok {
            tracing::warn!(
                hint = ?name,
                "host pads: SDL_SetHint fallback refused (SDL3.dll lacks SDL_SetHintWithPriority)"
            );
        }
        (false, ok)
    }
}

impl Source for Sdl {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        if slot == 0 {
            if super::playstation::mode() == super::playstation::Mode::Off {
                self.ps_cache.clear();
            } else {
                super::playstation::pads_into(&mut self.ps_cache);
            }
            self.ps_cache.extend(super::switch::pads());
        }
        let pads = *lock(&self.shared.pads);
        if let Some(pad) = pads[slot] {
            if swap_ps_slot_route(&self.shared.ps_slot_ids[slot], u64::MAX, |hid| {
                super::playstation::rumble(hid, 0, 0);
            }) {
                super::note_takeover_rumble_zeroed();
                tracing::info!(
                    slot,
                    "input: zeroed PlayStation HID rumble on SDL/XInput slot takeover"
                );
            }
            self.packets.read(slot, pad.changes, pad.down, &pad.state);
            return Some(pad.state);
        }
        let empty_before = (0..slot).filter(|&i| pads[i].is_none()).count();
        if let Some((hid_id, hid_pad)) =
            select_ps_hid_slot(&self.ps_cache, empty_before, &self.shared.last_active_ps_hid)
        {
            if swap_ps_slot_route(&self.shared.ps_slot_ids[slot], hid_id, |hid| {
                super::playstation::rumble(hid, 0, 0);
            }) {
                super::note_takeover_rumble_zeroed();
            }
            return Some(hid_pad);
        }
        if swap_ps_slot_route(&self.shared.ps_slot_ids[slot], u64::MAX, |hid| {
            super::playstation::rumble(hid, 0, 0);
        }) {
            super::note_takeover_rumble_zeroed();
        }
        self.packets.gone(slot);
        None
    }

    fn keys(&mut self) -> Vec<KeyState> {
        host::keys()
    }

    /// Routes rumble to native PlayStation HID for PS slots, ignores Switch HID slots,
    /// and otherwise leaves speeds for the SDL thread.
    fn rumbler(&self) -> Rumbler {
        let shared = self.shared.clone();
        Box::new(move |slot, motors| {
            let hid_id = shared.ps_slot_ids[slot].load(Ordering::Relaxed);
            if hid_id >= super::switch::ID_BASE && hid_id != u64::MAX {
                return;
            }
            if hid_id != u64::MAX {
                super::playstation::rumble(hid_id, motors[0], motors[1]);
                return;
            }
            lock(&shared.rumble)[slot] = Some(motors);
        })
    }

    fn connected_pad(&self) -> ConnectedPad {
        if self.ps_cache.iter().any(|(id, _)| *id < super::switch::ID_BASE) {
            return ConnectedPad::PlayStation;
        }
        if self.ps_cache.iter().any(|(id, _)| *id >= super::switch::ID_BASE) {
            return ConnectedPad::Nintendo;
        }
        ConnectedPad::from_u8(self.shared.pad_kind.load(Ordering::Relaxed))
    }
}

/// Starts SDL on a thread of its own and, once its gamepads run and the pads
/// there are open, the source over them; why not, when it does not start.
pub(super) fn start() -> Result<Box<dyn Source>, String> {
    if !super::sdl_allowed(std::env::var("LARP_SDL").ok().as_deref()) {
        return Err("disabled by LARP_SDL".into());
    }
    let shared = Arc::new(Shared {
        pads: Mutex::new([None; PADS]),
        rumble: Mutex::new([None; PADS]),
        pad_kind: AtomicU8::new(ConnectedPad::None as u8),
        ps_slot_ids: [const { AtomicU64::new(u64::MAX) }; PADS],
        last_active_ps_hid: AtomicU64::new(u64::MAX),
    });
    // Unbuffered: a thread that starts after the wait gave up finds no one
    // to tell, and stops SDL.
    let (ready, started) = std::sync::mpsc::sync_channel(0);
    let theirs = shared.clone();
    std::thread::spawn(move || {
        larp_tracy::thread_name("gameinput: sdl");
        run(ready, &theirs);
    });
    match started.recv_timeout(START_WAIT) {
        Ok(Ok(what)) => {
            tracing::info!("host pads: from {what}");
            Ok(Box::new(Sdl {
                shared,
                packets: Packets::default(),
                ps_cache: Vec::new(),
            }))
        }
        Ok(Err(why)) => Err(why),
        Err(RecvTimeoutError::Timeout) => Err(format!(
            "SDL's gamepads did not start within {} s",
            START_WAIT.as_secs()
        )),
        Err(RecvTimeoutError::Disconnected) => Err("SDL's thread ended before SDL started".into()),
    }
}

/// SDL loaded, its hints set and its gamepads started.
fn sdl() -> Result<(Api, String), String> {
    let (api, path) = Api::load()?;
    // SAFETY: SDL's functions, called on the one thread that calls SDL, with
    // terminated strings.
    unsafe {
        // SDL_Init refuses a process whose entry point is not SDL's without it.
        (api.set_main_ready)();
        let apply_hint = |name: &CStr, value: &CStr| {
            let prio_fn = api
                .set_hint_with_priority
                .map(|f| move |n: &CStr, v: &CStr, p: c_int| f(n.as_ptr(), v.as_ptr(), p));
            let (used_override, ok) = set_hint_override(
                name,
                value,
                prio_fn,
                |n, v| (api.set_hint)(n.as_ptr(), v.as_ptr()),
            );
            if used_override && ok {
                super::note_sdl_hint_override();
            }
        };
        for (name, value) in HINTS {
            apply_hint(name, value);
        }
        // When native PlayStation HID is active (`LARP_DS_HID != 0`), let our
        // HID reader own PS4/PS5 so touchpad, adaptive triggers, lightbar and
        // BT haptics work alongside SDL3 Xbox/Switch controllers.
        if super::playstation::mode() != super::playstation::Mode::Off {
            apply_hint(c"SDL_JOYSTICK_HIDAPI_PS4", c"0");
            apply_hint(c"SDL_JOYSTICK_HIDAPI_PS5", c"0");
            let existing = std::env::var("SDL_GAMECONTROLLER_IGNORE_DEVICES").ok();
            let merged = build_ignore_devices_hint(existing.as_deref(), |p| std::fs::read_to_string(p).ok());
            apply_hint(c"SDL_GAMECONTROLLER_IGNORE_DEVICES", &merged);
            tracing::info!(
                had_existing = existing.is_some(),
                "host pads: merged PlayStation VID/PID pairs into SDL_GAMECONTROLLER_IGNORE_DEVICES"
            );
        }
        if super::switch::enabled() {
            apply_hint(c"SDL_JOYSTICK_HIDAPI_SWITCH", c"0");
        }
        if !(api.init)(SDL_INIT_GAMEPAD) {
            let why = api.error();
            (api.quit)();
            return Err(format!("SDL's gamepads did not start: {why}"));
        }
        // Nothing reads SDL's events here: the state is read from the pads.
        (api.set_joystick_events_enabled)(false);
        (api.set_gamepad_events_enabled)(false);
    }
    // SAFETY: as above.
    let version = unsafe { (api.get_version)() };
    let what = format!(
        "SDL {}.{}.{} ({})",
        version / 1_000_000,
        version / 1000 % 1000,
        version % 1000,
        path.display()
    );
    Ok((api, what))
}

/// A pad SDL opened, in a slot.
struct Pad {
    id: u32,
    gamepad: Gamepad,
    name: String,
    raw: Raw,
    /// Whether SDL reads this pad through XInput (`W22A-16`, `super::motors`).
    xinput: bool,
    /// Suppresses buttons already held on the controller's first report (`W20E-1`).
    stuck_buttons: StuckButtons,
    /// Suppresses duplicate rising-edge presses across slot handoff/reconnect (`W20E-1`).
    dup_press: DupPressGuard,
    /// Whether wheel-slip impulse trigger synthesis drove this pad last tick (`W20E-1`).
    wheel_impulse_active: bool,
    /// Main motor speeds being held, and when they were last sent.
    rumble: Option<((u16, u16), Instant)>,
    /// Independent resend state for Xbox impulse triggers.
    trigger_rumble_held: Option<((u16, u16), Instant)>,
    /// Whether this pad advertises `SDL.gamepad.cap.trigger_rumble` (non-DualSense).
    trigger_rumble: bool,
    /// Sony pad classification (`DualSense` vs `DualShock4`) for SDL3 HIDAPI effect routing.
    sony: Option<super::playstation::Sony>,
    /// Whether this pad should display PlayStation button prompts (Sony VID/PID or SDL PS3/PS4/PS5 type).
    is_playstation: bool,
    /// Whether this pad is a Nintendo Switch Pro / paired Joy-Con (`SDL_GamepadType` 7 or 10).
    is_nintendo: bool,
    /// Last DualSense adaptive trigger effect sent through `SDL_SendGamepadEffect`.
    ds_triggers: super::playstation::Triggers,
    /// Last DualSense lightbar color sent through `SDL_SetGamepadLED`.
    ds_lightbar: Option<[u8; 3]>,
    /// Opt-in DualSense PS5 Parity output state (`LARP_DS_PARITY=1`).
    parity: Option<DualSenseParity>,
}

/// A DualSense's motor levels, PS5 parity reports, and HID path (`LARP_DS_PARITY=1`).
struct DualSenseParity {
    motors: (u16, u16),
    output: dualsense::Output,
    path: Option<CString>,
}

/// Builds the 47-byte `DS5EffectsState_t` payload (starting at `ucEnableBits1`,
/// with NO USB `0x02` or Bluetooth `0x31`/CRC headers — SDL3's HIDAPI driver wraps
/// transport framing automatically). Sets ONLY trigger effect bits (`0x04`/`0x08`)
/// so `SDL_RumbleGamepad` remains in charge of main rumble motors.
fn build_ds5_trigger_effect(triggers: super::playstation::Triggers) -> Option<[u8; 47]> {
    let mut eff = [0u8; 47];
    let mut any = false;
    if triggers.right[0] != 0 {
        eff[0] |= 0x04;
        eff[10..21].copy_from_slice(&triggers.right);
        any = true;
    }
    if triggers.left[0] != 0 {
        eff[0] |= 0x08;
        eff[21..32].copy_from_slice(&triggers.left);
        any = true;
    }
    any.then_some(eff)
}

/// A pad's state as SDL gives it: our button bits, the axes.
#[derive(Clone, Copy, Default, PartialEq)]
struct Raw {
    buttons: u32,
    axes: [i16; AXES],
}

impl Raw {
    /// `parity_dualsense`: when true, Create (`BACK`) is ignored and touchpad click
    /// is read as `VIEW`, matching the PS5 build's map button.
    fn read(api: &Api, gamepad: Gamepad, parity_dualsense: bool) -> Raw {
        // SAFETY: an open gamepad and SDL's button and axis numbers.
        unsafe {
            Raw {
                buttons: BUTTONS
                    .iter()
                    .filter(|&&(button, _)| {
                        let mapped = if parity_dualsense && button == BACK {
                            DUALSENSE_VIEW
                        } else {
                            button
                        };
                        (api.get_gamepad_button)(gamepad, mapped)
                    })
                    .fold(0, |all, (_, bit)| all | bit),
                axes: std::array::from_fn(|axis| (api.get_gamepad_axis)(gamepad, axis as c_int)),
            }
        }
    }

    /// Raw values, no dead zone, as XInput's (`host::convert`): sticks -1
    /// to 1 with up positive (SDL's y is positive down), triggers 0 to 1.
    fn state(&self) -> PadState {
        let [
            left_x,
            left_y,
            right_x,
            right_y,
            left_trigger,
            right_trigger,
        ] = self.axes.map(f32::from);
        let stick = |v: f32| (v / 32767.0).clamp(-1.0, 1.0);
        let trigger = |v: f32| (v / 32767.0).clamp(0.0, 1.0);
        PadState {
            buttons: self.buttons,
            left_trigger: trigger(left_trigger),
            right_trigger: trigger(right_trigger),
            left_x: stick(left_x),
            left_y: stick(-left_y),
            right_x: stick(right_x),
            right_y: stick(-right_y),
        }
    }

    /// What is down, in [`Packets`]' layout: XInput's button bits, the
    /// triggers past half way above them.
    fn down(&self) -> u32 {
        u32::from(host::xinput_buttons(self.buttons))
            | u32::from(self.axes[4] >= TRIGGER_DOWN) << 16
            | u32::from(self.axes[5] >= TRIGGER_DOWN) << 17
    }
}

/// Per-device exponential backoff when SDL lists a pad that is temporarily
/// unavailable on first open (`18-larpcity-neo 91193f48`): retries from
/// 250 ms up to 4 s, logs only the first failure, and resets on open or removal.
#[derive(Default)]
struct OpenRetries {
    pending: HashMap<u32, OpenRetry>,
}

struct OpenRetry {
    next: Instant,
    delay: Duration,
}

impl OpenRetries {
    const INITIAL_DELAY: Duration = Duration::from_millis(250);
    const MAX_DELAY: Duration = Duration::from_millis(4000);

    fn keep_listed(&mut self, listed: &[u32]) {
        self.pending.retain(|id, _| listed.contains(id));
    }

    fn ready(&self, id: u32, now: Instant) -> bool {
        self.pending.get(&id).is_none_or(|r| now >= r.next)
    }

    /// Returns true on the first failure for `id`, so only that attempt is logged.
    fn failed(&mut self, id: u32, now: Instant) -> bool {
        match self.pending.get_mut(&id) {
            Some(r) => {
                r.next = now + r.delay;
                r.delay = (r.delay * 2).min(Self::MAX_DELAY);
                false
            }
            None => {
                self.pending.insert(
                    id,
                    OpenRetry {
                        next: now + Self::INITIAL_DELAY,
                        delay: (Self::INITIAL_DELAY * 2).min(Self::MAX_DELAY),
                    },
                );
                true
            }
        }
    }

    fn opened(&mut self, id: u32) {
        self.pending.remove(&id);
    }
}

/// What the thread keeps across ticks.
struct Thread<'a> {
    api: Api,
    shared: &'a Shared,
    pads: [Option<Pad>; PADS],
    /// Per slot, the changes of its state seen, a pad coming counting as
    /// one: it only rises, whichever pad is in the slot.
    changes: [u32; PADS],
    /// Per-device retry backoff for pads SDL failed to open.
    retries: OpenRetries,
    /// SDL refused a rumble (said once).
    rumble_refused: bool,
    /// SDL refused a DualSense parity report (said once).
    effect_refused: bool,
    /// Last battery poll timestamp for `padcfg` HUD/F10 readout.
    last_power_poll: Option<Instant>,
    /// Last `hidwatch::changes()` counter observed for event-driven SDL hotplug (`W20E-1`).
    last_hid_gen: u64,
    /// Last time `self.plug()` ran (for periodic non-HID virtual-pad safety check).
    last_plug_at: Option<Instant>,
}

/// The thread that owns SDL: starts it, tells `ready` how it went, then
/// ticks for as long as the process runs.
fn run(ready: SyncSender<Result<String, String>>, shared: &Shared) {
    let (api, what) = match sdl() {
        Ok(started) => started,
        Err(why) => {
            let _ = ready.send(Err(why));
            return;
        }
    };
    let mut thread = Thread {
        api,
        shared,
        pads: [const { None }; PADS],
        changes: [0; PADS],
        retries: OpenRetries::default(),
        rumble_refused: false,
        effect_refused: false,
        last_power_poll: None,
        last_hid_gen: super::hidwatch::changes(),
        last_plug_at: None,
    };
    // The first poll sees the pads there are.
    thread.tick();
    if ready.send(Ok(what)).is_err() {
        thread.stop();
        return;
    }
    let throttle = throttle_enabled();
    loop {
        let any_pad = thread.pads.iter().any(Option::is_some);
        let sleep_for = poll_interval(
            throttle,
            any_pad,
            host::focused(),
            thread.has_active_rumble(),
        );
        if !any_pad {
            let seen = super::hidwatch::changes();
            if super::hidwatch::wait(seen, sleep_for) {
                HOTPLUG_WAKES.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            std::thread::sleep(sleep_for);
        }
        thread.tick();
    }
}

impl Thread<'_> {
    fn has_active_rumble(&self) -> bool {
        self.pads
            .iter()
            .flatten()
            .any(|p| p.rumble.is_some() || p.trigger_rumble_held.is_some() || p.wheel_impulse_active)
    }

    fn tick(&mut self) {
        pump();
        // SAFETY: SDL's call, on its thread.
        unsafe { (self.api.update_gamepads)() };
        let hid_gen = super::hidwatch::changes();
        let any_pad = self.pads.iter().any(Option::is_some);
        let need_plug = !any_pad
            || hid_gen != self.last_hid_gen
            || self
                .last_plug_at
                .is_none_or(|at| at.elapsed() >= HOTPLUG_SAFETY_POLL);
        if need_plug {
            self.last_hid_gen = hid_gen;
            self.last_plug_at = Some(Instant::now());
            self.plug();
        }
        self.read();
        self.rumble();
        self.poll_power();
    }

    /// Publishes SDL gamepad battery info to `padcfg` every 5 s (`04-jaxe`).
    fn poll_power(&mut self) {
        if self.last_power_poll.is_some_and(|t| t.elapsed() < Duration::from_secs(5)) {
            return;
        }
        self.last_power_poll = Some(Instant::now());
        for (slot, pad) in self.pads.iter().enumerate() {
            let info = pad.as_ref().map(|p| {
                // SAFETY: open SDL gamepad on SDL's thread.
                let kind = self.api.get_gamepad_type.map_or(0, |f| unsafe { f(p.gamepad) });
                let mut pct: c_int = -1;
                let state = self
                    .api
                    .get_gamepad_power_info
                    .map_or(0, |f| unsafe { f(p.gamepad, &mut pct) });
                (p.name.clone(), kind, state, pct)
            });
            super::padcfg::set_sdl_pad(slot, info);
        }
    }

    fn xinput_slots(&self) -> Vec<usize> {
        self.pads
            .iter()
            .enumerate()
            .filter_map(|(slot, p)| p.as_ref().filter(|p| p.xinput).map(|_| slot))
            .collect()
    }

    /// Closes the pads that went, opens those that came.
    fn plug(&mut self) {
        let Some(listed) = self.api.gamepads() else {
            return;
        };
        let xinput_before = self.xinput_slots();
        for slot in 0..PADS {
            let Some(pad) = &self.pads[slot] else {
                continue;
            };
            // SAFETY: an open gamepad.
            if listed.contains(&pad.id) && unsafe { (self.api.gamepad_connected)(pad.gamepad) } {
                continue;
            }
            tracing::info!(slot, "host pads: disconnected: {}", pad.name);
            if let Some(ds) = &pad.parity {
                dualsense::closed(ds.path.as_ref());
            }
            self.silence_pad(pad);
            // SAFETY: an open gamepad, closed once.
            unsafe { (self.api.close_gamepad)(pad.gamepad) };
            self.pads[slot] = None;
            lock(&self.shared.pads)[slot] = None;
        }
        self.retries.keep_listed(&listed);
        let now = Instant::now();
        for id in listed {
            if self.pads.iter().flatten().any(|p| p.id == id) || !self.retries.ready(id, now) {
                continue;
            }
            let Some(slot) = self.pads.iter().position(Option::is_none) else {
                return;
            };
            // SAFETY: an id SDL listed.
            let gamepad = unsafe { (self.api.open_gamepad)(id) };
            if gamepad.is_null() {
                if self.retries.failed(id, now) {
                    tracing::warn!(
                        id,
                        "host pads: SDL could not open a pad, will retry: {}",
                        self.api.error()
                    );
                }
                continue;
            }
            self.retries.opened(id);
            // SAFETY: an open gamepad; its name or null.
            let name = unsafe { text((self.api.get_gamepad_name)(gamepad)) };
            let sony = match (self.api.get_gamepad_vendor, self.api.get_gamepad_product) {
                (Some(vid_fn), Some(pid_fn)) => {
                    // SAFETY: open gamepad.
                    let (vid, pid) = unsafe { (vid_fn(gamepad), pid_fn(gamepad)) };
                    super::playstation::Sony::of(vid, pid)
                }
                _ => None,
            };
            // SDL_GamepadType: PS3 = 3, PS4 = 4, PS5 = 5; Switch Pro = 7, Joy-Con Pair = 10.
            let gamepad_type = self.api.get_gamepad_type.map(|type_fn| {
                // SAFETY: open gamepad.
                unsafe { type_fn(gamepad) }
            });
            let is_playstation = sony.is_some() || matches!(gamepad_type, Some(3 | 4 | 5));
            let is_nintendo = !is_playstation && matches!(gamepad_type, Some(7 | 10));
            let xinput = self.api.get_gamepad_path.is_some_and(|get_path| {
                // SAFETY: open gamepad; SDL string or null.
                let p = unsafe { get_path(gamepad) };
                !p.is_null()
                    && unsafe { CStr::from_ptr(p) }
                        .to_string_lossy()
                        .starts_with("XInput#")
            });
            let trigger_rumble = sony != Some(super::playstation::Sony::DualSense)
                && match (self.api.get_gamepad_properties, self.api.get_boolean_property) {
                    (Some(props_fn), Some(bool_fn)) => {
                        // SAFETY: open gamepad and NUL-terminated SDL property name.
                        let props = unsafe { props_fn(gamepad) };
                        props != 0
                            && unsafe { bool_fn(props, c"SDL.gamepad.cap.trigger_rumble".as_ptr(), false) }
                    }
                    _ => false,
                };
            tracing::info!(
                slot,
                ?sony,
                is_playstation,
                is_nintendo,
                trigger_rumble,
                "host pads: connected: {name}"
            );
            let parity = self.dualsense_parity(gamepad);
            let mut raw = Raw::read(&self.api, gamepad, parity.is_some());
            let mut stuck_buttons = StuckButtons::default();
            let mut dup_press = DupPressGuard::default();
            let (filtered, suppressed) = stuck_buttons.filter(raw.buttons);
            if suppressed {
                super::note_stuck_buttons_suppressed();
                tracing::warn!(
                    slot,
                    held_mask = format_args!("{:#010x}", raw.buttons),
                    "host pads: button held in first report for {name}; suppressed until released once"
                );
            }
            raw.buttons = dup_press.filter(filtered, now).0;
            self.pads[slot] = Some(Pad {
                id,
                gamepad,
                name,
                raw,
                xinput,
                stuck_buttons,
                dup_press,
                wheel_impulse_active: false,
                rumble: None,
                trigger_rumble_held: None,
                trigger_rumble,
                sony,
                is_playstation,
                is_nintendo,
                ds_triggers: super::playstation::Triggers::default(),
                ds_lightbar: None,
                parity,
            });
            self.changes[slot] = self.changes[slot].wrapping_add(1);
            lock(&self.shared.pads)[slot] = Some(Snapshot {
                state: raw.state(),
                down: raw.down(),
                changes: self.changes[slot],
            });
        }
        let kind = if self.pads.iter().flatten().any(|p| p.is_playstation) {
            ConnectedPad::PlayStation
        } else if self.pads.iter().flatten().any(|p| p.is_nintendo) {
            ConnectedPad::Nintendo
        } else if self.pads.iter().any(Option::is_some) {
            ConnectedPad::Xbox
        } else {
            ConnectedPad::None
        };
        self.shared.pad_kind.store(kind as u8, Ordering::Relaxed);
        LATEST_PROMPT_PAD.store(kind as u8, Ordering::Relaxed);
        let xinput_after = self.xinput_slots();
        if xinput_after != xinput_before {
            match xinput_after.as_slice() {
                [_] => super::motors::connected(),
                _ => super::motors::gone(),
            }
        }
    }

    /// The open pads' states into the snapshot.
    fn read(&mut self) {
        let now = Instant::now();
        let mut changed = [None; PADS];
        for (slot, pad) in self.pads.iter_mut().enumerate() {
            let Some(pad) = pad else {
                continue;
            };
            let mut raw = Raw::read(&self.api, pad.gamepad, pad.parity.is_some());
            let unstuck = pad.stuck_buttons.filter(raw.buttons).0;
            raw.buttons = pad.dup_press.filter(unstuck, now).0;
            if raw != pad.raw {
                pad.raw = raw;
                self.changes[slot] = self.changes[slot].wrapping_add(1);
                changed[slot] = Some(Snapshot {
                    state: raw.state(),
                    down: raw.down(),
                    changes: self.changes[slot],
                });
            }
        }
        if changed.iter().any(Option::is_some) {
            let mut snapshot = lock(&self.shared.pads);
            for (slot, pad) in changed.into_iter().enumerate() {
                if pad.is_some() {
                    snapshot[slot] = pad;
                }
            }
        }
    }

    /// Opt-in DualSense PS5 Parity output channel (`LARP_DS_PARITY=1`).
    fn dualsense_parity(&self, gamepad: Gamepad) -> Option<DualSenseParity> {
        if !super::parity() || !dualsense::reports() {
            return None;
        }
        let get_real = self.api.get_real_gamepad_type?;
        let hid_open = self.api.hid_open_path?;
        let hid_write = self.api.hid_write?;
        let hid_close = self.api.hid_close?;
        // SAFETY: open gamepad.
        if unsafe { get_real(gamepad) } != dualsense::SDL_PS5 {
            return None;
        }
        let path = self.api.get_gamepad_path.and_then(|get_path| {
            // SAFETY: open gamepad; SDL string or null, copied immediately.
            unsafe {
                let p = get_path(gamepad);
                (!p.is_null()).then(|| CStr::from_ptr(p).to_owned())
            }
        });
        let bluetooth = self.api.get_gamepad_connection_state.is_some_and(|f| {
            // SAFETY: open gamepad.
            unsafe { f(gamepad) == SDL_JOYSTICK_CONNECTION_WIRELESS }
        });
        let fw_version = path.as_ref().zip(self.api.hid_get_feature_report).and_then(|(p, get_feat)| {
            let mut buf = [0u8; 64];
            buf[0] = 0x20;
            // SAFETY: valid NUL-terminated path and 64-byte feature-report buffer.
            unsafe {
                let dev = hid_open(p.as_ptr());
                if dev.is_null() {
                    return None;
                }
                let got = get_feat(dev, buf.as_mut_ptr(), buf.len());
                hid_close(dev);
                (got >= 46 && buf[0] == 0x20).then(|| u16::from_le_bytes([buf[44], buf[45]]))
            }
        });
        let hid = dualsense::Hid {
            open: hid_open,
            write: hid_write,
            close: hid_close,
        };
        let enhanced = dualsense::opened(hid, path.clone(), bluetooth, fw_version);
        Some(DualSenseParity {
            motors: (0, 0),
            output: dualsense::Output::new(bluetooth, enhanced),
            path,
        })
    }

    /// Stops all vibration / trigger effects on a pad cleanly before closing.
    fn silence_pad(&self, pad: &Pad) {
        // SAFETY: open gamepad.
        unsafe {
            if pad.xinput && super::motors::takes() {
                super::motors::set(0, 0);
            }
            let _ = (self.api.rumble_gamepad)(pad.gamepad, 0, 0, 0);
            if pad.sony == Some(super::playstation::Sony::DualSense) {
                if let Some(send_effect) = self.api.send_gamepad_effect {
                    let release = super::playstation::Triggers {
                        left: super::playstation::effect_off(),
                        right: super::playstation::effect_off(),
                    };
                    if let Some(eff) = build_ds5_trigger_effect(release) {
                        let _ = send_effect(pad.gamepad, eff.as_ptr().cast(), eff.len() as c_int);
                    }
                }
            } else if pad.trigger_rumble
                && let Some(rumble_triggers) = self.api.rumble_gamepad_triggers
            {
                let _ = rumble_triggers(pad.gamepad, 0, 0, 0);
            }
        }
    }

    /// Sends the speeds the title asked for, and again those held (a request
    /// for an empty slot is dropped, as XInput's fails); 0, 0 stops.
    /// Routes Xbox impulse triggers through `SDL_RumbleGamepadTriggers` and
    /// DualSense adaptive triggers / lightbar through `SDL_SendGamepadEffect` /
    /// `SDL_SetGamepadLED` with zero HID collisions.
    fn rumble(&mut self) {
        let asked = std::mem::take(&mut *lock(&self.shared.rumble));
        for (slot, pad) in self.pads.iter_mut().enumerate() {
            let Some(pad) = pad else {
                continue;
            };
            // 0. Opt-in DualSense PS5 Parity single-backend output (`LARP_DS_PARITY=1`).
            if let Some(ds) = &mut pad.parity {
                if let Some([low, high, _, _]) = asked[slot] {
                    ds.motors = (low, high);
                }
                let Some(report) = ds.output.next(ds.motors) else {
                    continue;
                };
                if let Some(send_effect) = self.api.send_gamepad_effect {
                    // SAFETY: open DualSense gamepad and 47-byte `DS5EffectsState_t`.
                    if unsafe { send_effect(pad.gamepad, report.as_ptr().cast(), report.len() as c_int) } {
                        ds.output.delivered();
                    } else {
                        ds.output.refused();
                        if !self.effect_refused {
                            self.effect_refused = true;
                            tracing::warn!(
                                slot,
                                "DualSense parity: SDL refused a report: {}",
                                self.api.error()
                            );
                        }
                    }
                }
                continue;
            }
            // 1. Main low/high motors (single XInput pad routed via `Windows.Gaming.Input` to avoid stuck wireless rumble).
            let asked_main = asked[slot].map(|[low, high, _, _]| (low, high));
            if pad.xinput && super::motors::takes() {
                if let Some((low, high)) = asked_main {
                    super::motors::set(low, high);
                }
                pad.rumble = None;
            } else {
                let held_main = pad
                    .rumble
                    .filter(|(_, sent)| sent.elapsed() >= RUMBLE_RESEND)
                    .map(|(speeds, _)| speeds);
                if let Some(speeds @ (low, high)) = asked_main.or(held_main) {
                    let stop = speeds == (0, 0);
                    // SAFETY: an open gamepad.
                    let sent = unsafe {
                        (self.api.rumble_gamepad)(
                            pad.gamepad,
                            low,
                            high,
                            if stop { 0 } else { RUMBLE_HOLD_MS },
                        )
                    };
                    if !sent && !self.rumble_refused {
                        self.rumble_refused = true;
                        tracing::warn!(
                            slot,
                            "host pads: SDL refused a rumble, the pad stays still: {}",
                            self.api.error()
                        );
                    }
                    let (next_state, retry_stop) = next_rumble_state(stop, sent, speeds, Instant::now());
                    if retry_stop {
                        RUMBLE_STOP_RETRIES.fetch_add(1, Ordering::Relaxed);
                    }
                    pad.rumble = next_state;
                }
            }

            // 2. DualSense adaptive triggers + lightbar via SDL3 HIDAPI (never call trigger rumble).
            if pad.sony == Some(super::playstation::Sony::DualSense) {
                if super::playstation::enabled() {
                    if let Some(send_effect) = self.api.send_gamepad_effect {
                        let wanted = super::playstation::triggers();
                        let next = super::playstation::resolve_trigger_transition(pad.ds_triggers, wanted);
                        if next != pad.ds_triggers {
                            if let Some(eff) = build_ds5_trigger_effect(next) {
                                // SAFETY: open DualSense gamepad and 47-byte `DS5EffectsState_t`.
                                let ok = unsafe {
                                    send_effect(pad.gamepad, eff.as_ptr().cast(), eff.len() as c_int)
                                };
                                if !ok {
                                    tracing::debug!(
                                        slot,
                                        "host pads: SDL_SendGamepadEffect failed on DualSense: {}",
                                        self.api.error()
                                    );
                                }
                            }
                            pad.ds_triggers = wanted;
                        }
                    }
                    if let Some(set_led) = self.api.set_gamepad_led
                        && let Some(rgb) = super::playstation::lightbar()
                        && pad.ds_lightbar != Some(rgb)
                    {
                        // SAFETY: open DualSense gamepad.
                        let _ = unsafe { set_led(pad.gamepad, rgb[0], rgb[1], rgb[2]) };
                        pad.ds_lightbar = Some(rgb);
                    }
                }
                continue;
            }

            // 3. Xbox One / Series X|S / Elite impulse triggers via `SDL_RumbleGamepadTriggers`,
            // mixed cleanly with `impulse::wheels` tire-slip/ABS synthesis (`W20E-1`).
            if pad.trigger_rumble && super::trigger_rumble_enabled()
                && let Some(rumble_triggers) = self.api.rumble_gamepad_triggers
            {
                let wheel_trig = impulse::wheels::current_at(Instant::now());
                let asked_trig = asked[slot].map(|[_, _, lt, rt]| (lt, rt));
                let held_trig = pad
                    .trigger_rumble_held
                    .filter(|(_, sent)| sent.elapsed() >= RUMBLE_RESEND)
                    .map(|(speeds, _)| speeds);
                let wheel_stopping = pad.wheel_impulse_active && wheel_trig == (0, 0);
                let next_trig = if let Some(base) = asked_trig {
                    Some(impulse::wheels::mix(base, wheel_trig))
                } else if wheel_trig != (0, 0) {
                    Some(wheel_trig)
                } else if wheel_stopping {
                    Some((0, 0))
                } else {
                    held_trig
                };
                if let Some(speeds @ (lt, rt)) = next_trig {
                    let stop = speeds == (0, 0);
                    // SAFETY: an open gamepad.
                    let sent = unsafe {
                        rumble_triggers(pad.gamepad, lt, rt, if stop { 0 } else { RUMBLE_HOLD_MS })
                    };
                    if !sent {
                        tracing::debug!(
                            slot,
                            "host pads: SDL_RumbleGamepadTriggers unsupported on {}; disabling trigger rumble: {}",
                            pad.name,
                            self.api.error()
                        );
                        pad.trigger_rumble = false;
                        pad.trigger_rumble_held = None;
                        pad.wheel_impulse_active = false;
                    } else {
                        pad.trigger_rumble_held = (!stop).then(|| (speeds, Instant::now()));
                        pad.wheel_impulse_active = wheel_trig != (0, 0);
                    }
                }
            }
        }
    }

    /// Closes the pads and stops SDL.
    fn stop(&mut self) {
        let pads = std::mem::take(&mut self.pads);
        for pad in pads.into_iter().flatten() {
            if let Some(ds) = &pad.parity {
                dualsense::closed(ds.path.as_ref());
            }
            self.silence_pad(&pad);
            // SAFETY: an open gamepad, closed once.
            unsafe { (self.api.close_gamepad)(pad.gamepad) };
        }
        // SAFETY: SDL's call, on the thread that started it.
        unsafe { (self.api.quit)() };
    }
}

/// The messages of this thread's windows: any window SDL made on it gets
/// them here, as an app's event loop would give them.
fn pump() {
    // SAFETY: room for a message; a message taken is handed on as is.
    unsafe {
        let mut message: MSG = std::mem::zeroed();
        while PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

/// `larp pads [--test]` diagnostic listing (`05-larp-dilih`): reports SDL3 +
/// XInput + native PlayStation/Switch HID controllers and optionally tests rumble/LED.
pub(super) fn pads(test: bool, say: &mut dyn FnMut(&str)) {
    const TYPE_PS4: c_int = 4;
    const TYPE_PS5: c_int = 5;
    let one_line = |s: &str| s.replace(['\r', '\n'], " ");
    let type_word = |k: c_int| match k {
        1 => "xbox360",
        2 => "xboxone",
        3 => "ps3",
        4 => "ps4",
        5 => "ps5",
        6..=10 => "nintendo",
        _ => "standard",
    };
    let settle = |api: &Api, time: Duration| {
        let end = Instant::now() + time;
        while Instant::now() < end {
            pump();
            // SAFETY: SDL's call on this thread.
            unsafe { (api.update_gamepads)() };
            std::thread::sleep(Duration::from_millis(15));
        }
    };
    match sdl() {
        Ok((api, what)) => {
            say(&format!("sdl {what}"));
            settle(&api, Duration::from_millis(300));
            let mut open = Vec::new();
            for id in api.gamepads().unwrap_or_default() {
                // SAFETY: id listed by SDL.
                let gamepad = unsafe { (api.open_gamepad)(id) };
                let name = if let Some(f) = api.get_gamepad_name_for_id {
                    unsafe { text(f(id)) }
                } else if !gamepad.is_null() {
                    unsafe { text((api.get_gamepad_name)(gamepad)) }
                } else {
                    String::new()
                };
                let kind = if let Some(f) = api.get_gamepad_type_for_id {
                    unsafe { f(id) }
                } else if !gamepad.is_null() {
                    api.get_gamepad_type.map_or(0, |f| unsafe { f(gamepad) })
                } else {
                    0
                };
                let link = match (!gamepad.is_null())
                    .then(|| api.get_gamepad_connection_state.map(|f| unsafe { f(gamepad) }))
                    .flatten()
                {
                    Some(1) => "sdl-usb",
                    Some(2) => "sdl-bluetooth",
                    _ => "sdl",
                };
                say(&format!("pad {} {link} {}", type_word(kind), one_line(&name)));
                if !gamepad.is_null() {
                    open.push((gamepad, kind, one_line(&name)));
                }
            }
            if test {
                for &(gamepad, kind, ref name) in &open {
                    say(&format!("test {name}: rumble, heavy motor"));
                    // SAFETY: open gamepad.
                    unsafe { (api.rumble_gamepad)(gamepad, u16::MAX, 0, 600) };
                    settle(&api, Duration::from_millis(500));
                    say(&format!("test {name}: rumble, light motor"));
                    unsafe { (api.rumble_gamepad)(gamepad, 0, u16::MAX, 600) };
                    settle(&api, Duration::from_millis(500));
                    unsafe { (api.rumble_gamepad)(gamepad, 0, 0, 0) };
                    say(&format!("test {name}: rumble off"));
                    if (kind == TYPE_PS4 || kind == TYPE_PS5)
                        && let Some(set_led) = api.set_gamepad_led
                    {
                        for (cname, [r, g, b]) in [
                            ("magenta", [0xF3, 0x30, 0xD9]),
                            ("red", [0xFF, 0x00, 0x00]),
                            ("blue", [0x00, 0x00, 0xFF]),
                            ("white", [0xFF, 0xFF, 0xFF]),
                        ] {
                            say(&format!("test {name}: light bar {cname}"));
                            unsafe { set_led(gamepad, r, g, b) };
                            settle(&api, Duration::from_millis(500));
                        }
                        unsafe { set_led(gamepad, 0x00, 0x00, 0x40) };
                    }
                }
            }
            for (gamepad, _, _) in open {
                // SAFETY: opened above.
                unsafe { (api.close_gamepad)(gamepad) };
            }
            // SAFETY: initialized above.
            unsafe { (api.quit)() };
        }
        Err(why) => {
            say(&format!("sdl missing {}", one_line(&why)));
            for slot in host::xinput_slots() {
                say(&format!("pad xboxone xinput XInput controller {}", slot + 1));
            }
        }
    }
    #[cfg(windows)]
    for path in super::playstation::hid_paths() {
        let lower = String::from_utf16_lossy(&path).to_ascii_lowercase();
        let link = if lower.contains("{00001124-") { "hid-bluetooth" } else { "hid-usb" };
        match super::playstation::in_path(&lower) {
            Some(super::playstation::Sony::DualSense) => say(&format!("pad ps5 {link} DualSense")),
            Some(super::playstation::Sony::DualShock4) => say(&format!("pad ps4 {link} DualShock 4")),
            None if super::switch::in_path(&lower) => say(&format!("pad nintendo {link} Switch Pro")),
            None => {}
        }
    }
}

#[cfg(test)]
mod throttle_tests {
    use super::*;

    #[test]
    fn adaptive_sdl_poll_interval_throttles_only_when_no_pad_or_unfocused_silent() {
        assert_eq!(poll_interval(false, false, false, false), TICK);
        assert_eq!(poll_interval(true, false, true, false), NO_PAD_TICK);
        assert_eq!(poll_interval(true, false, false, false), NO_PAD_TICK);
        assert_eq!(poll_interval(true, true, true, false), TICK);
        assert_eq!(poll_interval(true, true, false, true), TICK);
        assert_eq!(poll_interval(true, true, false, false), UNFOCUSED_TICK);
    }

    #[test]
    fn sdl_candidates_accepts_folder_or_direct_dll_path() {
        let exe = std::path::Path::new(r"C:\app");
        assert_eq!(
            sdl_candidates(None, exe),
            vec![PathBuf::from(r"C:\app\SDL3.dll"), PathBuf::from(r"C:\app\D3D12\SDL3.dll")]
        );
        assert_eq!(
            sdl_candidates(Some(std::ffi::OsStr::new(r"C:\bin")), exe),
            vec![PathBuf::from(r"C:\bin\SDL3.dll")]
        );
        assert_eq!(
            sdl_candidates(Some(std::ffi::OsStr::new(r"C:\bin\SDL3.dll")), exe),
            vec![PathBuf::from(r"C:\bin\SDL3.dll")]
        );
        assert_eq!(
            sdl_candidates(Some(std::ffi::OsStr::new(r"C:\bin\sdl3.dll")), exe),
            vec![PathBuf::from(r"C:\bin\sdl3.dll")]
        );
    }

    #[test]
    fn sdl_hint_override_prefers_priority_2_and_falls_back_when_absent() {
        assert_eq!(SDL_HINT_OVERRIDE, 2);
        let mut seen_prio = None;
        let mut fallback_called = false;
        let res = set_hint_override(
            c"SDL_JOYSTICK_HIDAPI_PS5",
            c"0",
            Some(|name: &CStr, value: &CStr, prio: c_int| {
                seen_prio = Some((name.to_owned(), value.to_owned(), prio));
                true
            }),
            |_n, _v| {
                fallback_called = true;
                true
            },
        );
        assert_eq!(res, (true, true));
        assert_eq!(
            seen_prio,
            Some((
                c"SDL_JOYSTICK_HIDAPI_PS5".to_owned(),
                c"0".to_owned(),
                SDL_HINT_OVERRIDE
            ))
        );
        assert!(!fallback_called);

        let res_refused = set_hint_override(
            c"SDL_JOYSTICK_HIDAPI_PS4",
            c"0",
            Some(|_: &CStr, _: &CStr, _: c_int| false),
            |_: &CStr, _: &CStr| {
                fallback_called = true;
                true
            },
        );
        assert_eq!(res_refused, (true, false));
        assert!(!fallback_called);

        let no_prio: Option<fn(&CStr, &CStr, c_int) -> bool> = None;
        let res_fallback = set_hint_override(c"SDL_TIMER_RESOLUTION", c"0", no_prio, |n, v| {
            fallback_called = n == c"SDL_TIMER_RESOLUTION" && v == c"0";
            true
        });
        assert_eq!(res_fallback, (false, true));
        assert!(fallback_called);
    }

    #[test]
    fn swap_ps_slot_route_zeroes_departing_playstation_hid_on_takeover() {
        let slot = AtomicU64::new(7);
        let mut stopped = Vec::new();
        assert!(!swap_ps_slot_route(&slot, 7, |id| stopped.push(id)));
        assert!(stopped.is_empty());
        assert!(swap_ps_slot_route(&slot, u64::MAX, |id| stopped.push(id)));
        assert_eq!(stopped, vec![7]);
        assert!(!swap_ps_slot_route(&slot, u64::MAX, |id| stopped.push(id)));
        slot.store(super::super::switch::ID_BASE + 3, Ordering::Relaxed);
        assert!(!swap_ps_slot_route(&slot, u64::MAX, |id| stopped.push(id)));
        assert_eq!(stopped, vec![7]);
        slot.store(2, Ordering::Relaxed);
        assert!(swap_ps_slot_route(&slot, 5, |id| stopped.push(id)));
        assert_eq!(stopped, vec![7, 2]);
    }

    #[test]
    fn multi_dualsense_merges_active_input_and_routes_rumble_to_last_used() {
        let last = AtomicU64::new(u64::MAX);
        let idle = PadState::default();
        let pad2_a = PadState {
            buttons: A,
            left_x: 0.8,
            right_trigger: 0.9,
            ..Default::default()
        };
        let pad1_b = PadState {
            buttons: B,
            left_x: -0.4,
            left_trigger: 0.6,
            ..Default::default()
        };
        let sw = PadState {
            buttons: X,
            ..Default::default()
        };
        let sw_id = super::super::switch::ID_BASE + 1;

        // Only idle pad #1 initially: slot 0 gets pad #1.
        let got = select_ps_hid_slot(&[(1, idle), (2, idle)], 0, &last).unwrap();
        assert_eq!((got.0, got.1.buttons), (1, 0));

        // Pad #1 sits idle charging while pad #2 is used: slot 0 gets pad #2 input & rumble.
        let got = select_ps_hid_slot(&[(1, idle), (2, pad2_a), (sw_id, sw)], 0, &last).unwrap();
        assert_eq!(got.0, 2);
        assert_eq!(got.1.buttons, A);
        assert_eq!(got.1.left_x, 0.8);
        assert_eq!(got.1.right_trigger, 0.9);
        // Switch pad lands cleanly at slot 1 without duplicating idle PS pad #1.
        let got_slot1 = select_ps_hid_slot(&[(1, idle), (2, pad2_a), (sw_id, sw)], 1, &last).unwrap();
        assert_eq!(got_slot1.0, sw_id);

        // Both active: ORs buttons, picks largest-magnitude stick, keeps last-used rumble (2).
        let got = select_ps_hid_slot(&[(1, pad1_b), (2, pad2_a)], 0, &last).unwrap();
        assert_eq!(got.0, 2);
        assert_eq!(got.1.buttons, A | B);
        assert_eq!(got.1.left_x, 0.8);
        assert_eq!(got.1.left_trigger, 0.6);
        assert_eq!(got.1.right_trigger, 0.9);

        // Both go idle: rumble stays on last-used pad #2.
        let got = select_ps_hid_slot(&[(1, idle), (2, idle)], 0, &last).unwrap();
        assert_eq!(got.0, 2);

        // Pad #1 activates alone: rumble hands off to pad #1.
        let got = select_ps_hid_slot(&[(1, pad1_b), (2, idle)], 0, &last).unwrap();
        assert_eq!(got.0, 1);

        // Pad #1 disconnects: falls back to remaining pad #2 cleanly.
        let got = select_ps_hid_slot(&[(2, idle)], 0, &last).unwrap();
        assert_eq!(got.0, 2);
    }

    #[test]
    fn first_report_stuck_buttons_suppressed_until_released_once() {
        let mut stuck = StuckButtons::default();
        // Button A held on very first report: suppressed.
        assert_eq!(stuck.filter(A), (0, true));
        // Still held next report: stays suppressed; newly pressed B passes through.
        assert_eq!(stuck.filter(A | B), (B, false));
        // A released once: clears stuck bit permanently; B still works.
        assert_eq!(stuck.filter(B), (B, false));
        // A pressed again intentionally: now passes through normally.
        assert_eq!(stuck.filter(A), (A, false));

        // Clean first report suppresses nothing.
        let mut clean = StuckButtons::default();
        assert_eq!(clean.filter(0), (0, false));
        assert_eq!(clean.filter(X), (X, false));
    }

    #[test]
    fn ignore_devices_hint_merges_at_file_dedups_and_keeps_unfinished_tail() {
        let none = build_ignore_devices_hint(None, |_| panic!("must not read"));
        assert_eq!(none.to_str().unwrap(), PS_IGNORE_DEVICES);

        // Plain pairs deduplicate case-insensitively without duplicating Sony pairs.
        let dedup = build_ignore_devices_hint(
            Some("0x054c/0x0ce6, 0x1234/0x5678"),
            |_| panic!("must not read"),
        );
        let s = dedup.to_str().unwrap();
        assert_eq!(s.matches("0x0ce6").count() + s.matches("0x0CE6").count(), 1);
        assert!(s.ends_with("0x1234/0x5678"));

        // `@file` reads the referenced file and merges Sony pairs ahead of arbitrary tail.
        let mut seen_path = String::new();
        let at_file = build_ignore_devices_hint(Some("@C:\\cfg\\ignore.txt"), |p| {
            seen_path = p.to_owned();
            Some("0xDEAD/".to_owned())
        });
        assert_eq!(seen_path, r"C:\cfg\ignore.txt");
        let s = at_file.to_str().unwrap();
        assert!(s.starts_with(PS_IGNORE_DEVICES));
        assert!(s.ends_with("0xDEAD/"));

        // Unreadable `@file` keeps Sony pairs intact.
        let missing = build_ignore_devices_hint(Some("@missing.txt"), |_| None);
        assert_eq!(missing.to_str().unwrap(), PS_IGNORE_DEVICES);
    }

    #[test]
    fn failed_rumble_stop_stays_queued_for_immediate_retry() {
        let now = Instant::now();
        assert_eq!(next_rumble_state(true, true, (0, 0), now), (None, false));
        let (state, retried) = next_rumble_state(true, false, (0, 0), now);
        assert!(retried);
        let ((low, high), sent_at) = state.expect("pending stop kept");
        assert_eq!((low, high), (0, 0));
        assert!(sent_at.elapsed() >= RUMBLE_RESEND);
        assert_eq!(next_rumble_state(false, true, (100, 200), now), (Some(((100, 200), now)), false));
    }

    #[test]
    fn dup_press_guard_suppresses_identical_press_inside_window() {
        let t0 = Instant::now();
        let mut guard = DupPressGuard::default();
        assert_eq!(guard.filter(A, t0), (A, false));
        assert_eq!(guard.filter(0, t0 + Duration::from_millis(10)), (0, false));
        // Duplicate identical edge inside 60 ms window dropped.
        assert_eq!(guard.filter(A, t0 + Duration::from_millis(25)), (0, true));
        // Distinct button passes through.
        assert_eq!(guard.filter(B, t0 + Duration::from_millis(30)), (B, false));
        // Same button after window passes through.
        assert_eq!(guard.filter(0, t0 + Duration::from_millis(40)), (0, false));
        assert_eq!(guard.filter(B, t0 + Duration::from_millis(120)), (B, false));
    }
}
