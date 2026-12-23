//! A VISE app that draws its own page over the phone (PandaMart): the phone's screen under it is the
//! title's home screen, which the finger, the arrows and a click would work unseen. While VISE says
//! such an overlay holds the phone, the dot is off and the phone's keys, the mouse's buttons and its
//! wheel press the pretend pad's D-pad, A, B and shoulders instead: what those apps read (PandaMart
//! wraps the title's GameInput and takes the pad only), and nothing of them reaches the title.
//! The phone's mouse key held, the mouse moves its highlight a step a push (a trackball: such a page says nowhere
//! where its rows are); a click of it selects.
//!
//! VISE's game UI table (`vise_core_get_gameui_api`, `core/include/vise/game_ui.hpp`): it only
//! grows, and `phone_screen_state` is at 632 since 0.7.1.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

use crate::native_input::{action_hash, vk_down};
use crate::native_live;

/// GameInput's buttons.
const A: u32 = 0x4;
const B: u32 = 0x8;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LB: u32 = 0x400;
const RB: u32 = 0x800;

/// The table's size as of VISE 0.7.1, and where `ctx` and `phone_screen_state` are in it.
const API_SIZE: usize = 648;
const CTX_AT: usize = 16;
const STATE_AT: usize = 632;
/// `vise_gameui_phone_state_v1`: its size, and where `native_overlay_busy` and `focused_app_kind` are.
const STATE_SIZE: usize = 128;
const BUSY_AT: usize = 12;
const KIND_AT: usize = 20;
/// `VISE_GAMEUI_PHONE_FOCUS_NATIVE_OVERLAY`.
const NATIVE_OVERLAY: u32 = 2;

/// (ctx, phone_screen_state), once VISE has given its table; 0 while not.
static CTX: AtomicUsize = AtomicUsize::new(0);
static STATE: AtomicUsize = AtomicUsize::new(0);

type GetApi = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type PhoneState = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;

/// VISE's phone state call, asked for again (at most once a second) until VISE has its table.
fn state_call() -> Option<(usize, PhoneState)> {
    let state = STATE.load(Relaxed);
    if state != 0 {
        // SAFETY: the function VISE put in its table.
        return Some((CTX.load(Relaxed), unsafe {
            std::mem::transmute::<usize, PhoneState>(state)
        }));
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    {
        let mut last = LAST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if last.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
            return None;
        }
        *last = Some(Instant::now());
    }
    let name: Vec<u16> = "vise_core.dll\0".encode_utf16().collect();
    // SAFETY: a module already loaded (none: VISE is not in).
    let module = unsafe { GetModuleHandleW(name.as_ptr()) };
    if module.is_null() {
        return None;
    }
    // SAFETY: that module's export, as `core_runtime.h` declares it.
    let get: GetApi = unsafe {
        std::mem::transmute(GetProcAddress(
            module,
            c"vise_core_get_gameui_api".as_ptr().cast(),
        )?)
    };
    let mut table = [0u8; API_SIZE];
    table[..4].copy_from_slice(&(API_SIZE as u32).to_le_bytes());
    // SAFETY: room for the table of that size.
    if unsafe { get(table.as_mut_ptr().cast(), API_SIZE as u32) } == 0 {
        return None;
    }
    let word = |at: usize| usize::from_le_bytes(table[at..at + 8].try_into().unwrap_or_default());
    let given = u32::from_le_bytes(table[..4].try_into().unwrap_or_default()) as usize;
    let (ctx, state) = (word(CTX_AT), word(STATE_AT));
    if given < API_SIZE || state == 0 {
        tracing::warn!(
            given,
            "native input: VISE's game UI table has no phone state; its apps' pages get no pad from the keys"
        );
        STATE.store(usize::MAX, Relaxed);
        return None;
    }
    CTX.store(ctx, Relaxed);
    STATE.store(state, Relaxed);
    tracing::info!(
        "native input: VISE's phone state found (its apps' own pages get the keys as a pad)"
    );
    state_call()
}

/// A VISE app's own page holds the phone now.
fn vise_overlay() -> bool {
    if STATE.load(Relaxed) == usize::MAX {
        return false;
    }
    let Some((ctx, call)) = state_call() else {
        return false;
    };
    let mut state = [0u8; STATE_SIZE];
    state[..4].copy_from_slice(&(STATE_SIZE as u32).to_le_bytes());
    // SAFETY: VISE's call with its context and a state of the size it is told.
    if unsafe { call(ctx as *mut c_void, state.as_mut_ptr().cast()) } != 0 {
        return false;
    }
    let u32_at = |at: usize| u32::from_le_bytes(state[at..at + 4].try_into().unwrap_or_default());
    u32_at(BUSY_AT) != 0 || u32_at(KIND_AT) == NATIVE_OVERLAY
}

/// The overlay is up, with the phone out.
static ON: AtomicBool = AtomicBool::new(false);
/// Keys (virtual keys) that are its now and nothing else's.
static TAKEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// Its keys still held when it went away (Back closing the page): theirs until let go, so the home screen
/// under it does not get the press (a Back there puts the phone away).
static HELD_OVER: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// The D-pad press the mouse's motion makes now ([`crate::native_input`]'s trackball), 0 for none.
static MOTION: AtomicU32 = AtomicU32::new(0);
/// The phone's mouse key is held over the page: the mouse steps its highlight.
static PHONE_KEY: AtomicBool = AtomicBool::new(false);
/// Wheel notches waiting (+ up), and the pulse under way: its button and when it began.
static NOTCHES: Mutex<(i32, u32, Option<Instant>)> = Mutex::new((0, 0, None));

/// The overlay's pages are what the keys work now.
pub fn on() -> bool {
    ON.load(Relaxed)
}

/// `vk` is the overlay's now (a phone key, a mouse button or the wheel): it goes to no action.
pub fn takes(vk: u32) -> bool {
    let vk = vk & 0xff;
    if on() {
        return TAKEN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&vk);
    }
    HELD_OVER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&vk)
}

/// A D-pad direction.
#[derive(Clone, Copy)]
pub enum Way {
    Up,
    Down,
    Left,
    Right,
}

/// The mouse steps the page's highlight now (the phone's mouse key held over it).
pub fn trackball() -> bool {
    on() && PHONE_KEY.load(Relaxed)
}

/// The mouse's motion presses this way now (`None`: no move under way).
pub fn set_motion(way: Option<Way>) {
    let button = match way {
        None => 0,
        Some(Way::Up) => UP,
        Some(Way::Down) => DOWN,
        Some(Way::Left) => LEFT,
        Some(Way::Right) => RIGHT,
    };
    MOTION.store(button, Relaxed);
}

/// Wheel notches while the overlay is up: D-pad up / down presses, one after another.
pub fn wheel(notches: i32) {
    let mut n = NOTCHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    n.0 = (n.0 + notches).clamp(-10, 10);
}

/// The phone's presses as pad buttons, and their actions' names (the arrows and the confirm / back keys in the
/// bindings file follow whatever the player set them to).
const PRESSES: [(u32, &[&str]); 8] = [
    (
        UP,
        &[
            "INPUT_GAME_MENU_UP",
            "INPUT_FRONTEND_UP",
            "INPUT_CELLPHONE_UP",
        ],
    ),
    (
        DOWN,
        &[
            "INPUT_GAME_MENU_DOWN",
            "INPUT_FRONTEND_DOWN",
            "INPUT_CELLPHONE_DOWN",
        ],
    ),
    (
        LEFT,
        &[
            "INPUT_GAME_MENU_LEFT",
            "INPUT_FRONTEND_LEFT",
            "INPUT_CELLPHONE_LEFT",
        ],
    ),
    (
        RIGHT,
        &[
            "INPUT_GAME_MENU_RIGHT",
            "INPUT_FRONTEND_RIGHT",
            "INPUT_CELLPHONE_RIGHT",
        ],
    ),
    (
        A,
        &[
            "INPUT_GAME_MENU_ACCEPT",
            "INPUT_FRONTEND_ACCEPT",
            "INPUT_CELLPHONE_SELECT",
        ],
    ),
    (
        B,
        &[
            "INPUT_GAME_MENU_CANCEL",
            "INPUT_FRONTEND_CANCEL",
            "INPUT_CELLPHONE_CANCEL",
        ],
    ),
    (LB, &["INPUT_GAME_MENU_TAB_LEFT", "INPUT_FRONTEND_LB"]),
    (RB, &["INPUT_GAME_MENU_TAB_RIGHT", "INPUT_FRONTEND_RB"]),
];
/// Keys that are those presses whatever the file says: the arrows, Enter, Backspace, the mouse's left (A) and right (B).
const FIXED: [(u32, u32); 8] = [
    (0x26, UP),
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (0x0D, A),
    (0x01, A),
    (0x08, B),
    (0x02, B),
];
/// The wheel's virtual keys (`native_input`'s WheelUp / WheelDown).
const WHEEL_KEYS: [u32; 2] = [0x0E, 0x0F];
/// A notch's press and the gap after it.
const PULSE: Duration = Duration::from_millis(90);
const GAP: Duration = Duration::from_millis(60);

/// Each frame (input update): whether the overlay holds the phone, and what is pressed for it.
pub fn frame(phone_out: bool, front: bool) {
    let on = phone_out && front && vise_overlay();
    if ON.swap(on, Relaxed) != on {
        tracing::info!(
            on,
            "native input: a VISE app's page holds the phone (keys, clicks and the wheel are its pad)"
        );
        *NOTCHES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = (0, 0, None);
        let mut over = HELD_OVER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *over = if on {
            Vec::new()
        } else {
            TAKEN
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .copied()
                .filter(|&vk| vk_down(vk))
                .collect()
        };
    }
    HELD_OVER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&vk| vk_down(vk));
    if !on {
        larp_hle::native::set_phone_overlay_pad(0);
        return;
    }
    let mut taken: Vec<u32> = FIXED.iter().map(|&(vk, _)| vk).chain(WHEEL_KEYS).collect();
    let mut buttons = 0;
    for &(vk, button) in &FIXED {
        if vk_down(vk) {
            buttons |= button;
        }
    }
    native_live::read(|live| {
        for (button, names) in PRESSES {
            for name in names {
                let Some(action) = live.actions.get(&action_hash(name)) else {
                    continue;
                };
                for &vk in &action.keys {
                    // (Esc stays the pause menu's.)
                    if vk & 0xff == 0x1b {
                        continue;
                    }
                    taken.push(vk & 0xff);
                    if vk_down(vk) {
                        buttons |= button;
                    }
                }
            }
        }
    });
    // The phone's mouse key (middle), as on the home screen: held, the mouse steps the highlight; a click selects.
    let phone_key = native_live::read(|live| {
        taken.extend(live.phone_mouse.iter().map(|&vk| vk & 0xff));
        live.phone_mouse.iter().any(|&vk| vk_down(vk))
    });
    PHONE_KEY.store(phone_key, Relaxed);
    let motion = MOTION.load(Relaxed);
    buttons |= wheel_pulse() | motion | click_pulse(phone_key, motion != 0, Instant::now());
    *TAKEN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = taken;
    larp_hle::native::set_phone_overlay_pad(buttons);
}

/// A press of the phone's mouse key shorter than this is a click.
const CLICK: Duration = Duration::from_millis(350);

/// A whose press a click of the phone's mouse key makes, on its release (none once the mouse stepped meanwhile).
fn click_pulse(down: bool, stepped: bool, now: Instant) -> u32 {
    // (When it went down, whether the mouse stepped since, and when the A it gave began.)
    static CLICKS: Mutex<(Option<Instant>, bool, Option<Instant>)> =
        Mutex::new((None, false, None));
    let mut c = CLICKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    c.1 |= down && stepped;
    match (down, c.0) {
        (true, None) => (c.0, c.1) = (Some(now), stepped),
        (false, Some(at)) => {
            c.0 = None;
            if now.duration_since(at) < CLICK && !c.1 {
                c.2 = Some(now);
            }
        }
        _ => {}
    }
    if c.2.is_some_and(|at| now.duration_since(at) < PULSE) {
        A
    } else {
        0
    }
}

/// The D-pad press the queued notches make now.
fn wheel_pulse() -> u32 {
    let mut n = NOTCHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (pending, button, since) = *n;
    match since {
        Some(t) if t.elapsed() < PULSE => button,
        Some(t) if t.elapsed() < PULSE + GAP => 0,
        _ if pending != 0 => {
            let button = if pending > 0 { UP } else { DOWN };
            *n = (pending - pending.signum(), button, Some(Instant::now()));
            button
        }
        _ => {
            *n = (0, 0, None);
            0
        }
    }
}

#[test]
fn notches_press_the_dpad_one_after_another() {
    wheel(2);
    assert_eq!(wheel_pulse(), UP);
    std::thread::sleep(PULSE + Duration::from_millis(5));
    assert_eq!(wheel_pulse(), 0);
    std::thread::sleep(GAP);
    assert_eq!(wheel_pulse(), UP);
    std::thread::sleep(PULSE + GAP + Duration::from_millis(5));
    assert_eq!(wheel_pulse(), 0);
    wheel(-1);
    assert_eq!(wheel_pulse(), DOWN);
}

#[test]
fn a_click_of_the_phone_key_gives_a_on_release() {
    let t = Instant::now();
    assert_eq!(click_pulse(true, false, t), 0);
    assert_eq!(click_pulse(false, false, t + Duration::from_millis(100)), A);
    assert_eq!(
        click_pulse(false, false, t + Duration::from_millis(100) + PULSE),
        0
    );
    // Held long: no A.
    let t = t + Duration::from_secs(1);
    assert_eq!(click_pulse(true, false, t), 0);
    assert_eq!(click_pulse(false, false, t + CLICK), 0);
    // Held and moved (the highlight stepped): no A.
    let t = t + Duration::from_secs(1);
    assert_eq!(click_pulse(true, false, t), 0);
    assert_eq!(click_pulse(true, true, t + Duration::from_millis(50)), 0);
    assert_eq!(click_pulse(false, false, t + Duration::from_millis(100)), 0);
}
