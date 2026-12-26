//! What native input (`crates/larp-native`, default ON; `LARP_NATIVE_INPUT=0` disables) needs
//! from the host side: the mouse, and whether the title shows a menu. The
//! keyboard's stand-in pad is off while it is on, so a key or click never
//! presses both itself and a pad button.
//!
//! Interface from NativeKeyboardandMouse build 22p (GPL-3.0-or-later,
//! github.com/Night6767/NativeKeyboardandMouse), rewritten for this tree's
//! `modules::gameinput::mnk` and `mouselook`.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::modules::gameinput::mouse as mnk;

/// GameInput pad buttons now read natively from their keys, plus the bits below.
pub static NATIVE_BUTTONS: AtomicU32 = AtomicU32::new(0);
/// Left trigger, right trigger (the mouse buttons native), left stick (WASD native).
pub const NATIVE_LT: u32 = 0x1_0000;
pub const NATIVE_RT: u32 = 0x2_0000;
pub const NATIVE_LEFT_STICK: u32 = 0x4_0000;

/// Default ON unless explicitly disabled with `0`, `off`, `false`, or `no`
/// (trimmed, ASCII case-insensitive).
pub(crate) fn parse_native_flag(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

fn switch(name: &str) -> bool {
    let val = std::env::var_os(name);
    parse_native_flag(val.as_deref().and_then(|v| v.to_str()))
}

/// The settings menu (or the shader prewarm) has the input: native input,
/// which reads the keys itself, gives the title none.
static BLOCKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_blocked(blocked: bool) {
    BLOCKED.store(blocked, Relaxed);
}

pub fn blocked() -> bool {
    BLOCKED.load(Relaxed)
}

/// Whether native input is on: asked for and placed. The one decision every
/// host-side check follows (the stand-in keyboard pad, the F10 tab, the prompts).
pub(crate) const fn decide(requested: bool, installed: bool) -> bool {
    requested && installed
}

/// The flag is set and the keyboard and mouse are the player's (mouse and
/// keyboard on, not `Enabled = 0` in `bindings.ini`).
const fn asked(flag: bool, mnk: bool) -> bool {
    flag && mnk
}

/// Directory holding `native-bindings.ini`, `bindings.ini`, `native-input.ini`, and `photos/`.
pub fn config_dir() -> std::path::PathBuf {
    if let Some(dir) = std::env::var_os("LARP_NATIVE_INPUT_DIR").filter(|v| !v.is_empty()) {
        return std::path::PathBuf::from(dir);
    }
    let dir = crate::runtime::title().settings_file().with_file_name("native-input");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Whether standalone phone-by-touch is enabled without full native KBM (`LARP_PHONE_TOUCH=1`).
pub fn phone_touch_requested() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        std::env::var("LARP_PHONE_TOUCH")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    });
    *ON
}

/// Whether only phone touchscreen emulation is active (full native KBM is off).
pub fn phone_only() -> bool {
    phone_touch_requested() && !requested()
}

/// Virtual key opening the Berry Espresso `F2` native-controls binding panel (`0x71`).
pub fn menu_key() -> u8 {
    0x71
}

/// Native input's bindings: `native-bindings.ini` inside [`config_dir`].
pub fn bindings_file() -> std::path::PathBuf {
    config_dir().join("native-bindings.ini")
}

/// The bindings file's text; bytes that are not UTF-8 (a comment saved as ANSI) are
/// replaced, so they do not cost the whole file. `None`: it cannot be read.
pub fn bindings_text() -> Option<String> {
    std::fs::read(bindings_file()).ok().map(|b| String::from_utf8_lossy(&b).into_owned())
}

/// The mod's own bindings, as it writes them for this keyboard: what the menu calls the default and what its resets
/// go back to. Built into the DLL, so they are always this version's.
static DEFAULT_BINDINGS: OnceLock<String> = OnceLock::new();

/// Gives the menu the shipped bindings (once, at the start).
pub fn set_default_bindings(text: String) {
    let _ = DEFAULT_BINDINGS.set(text);
}

/// The shipped bindings; `None` before the mod gave them.
pub fn default_bindings() -> Option<&'static str> {
    DEFAULT_BINDINGS.get().map(String::as_str)
}

/// Whether `LARP_NATIVE_INPUT` allows native input (default ON; `0|off|false|no`
/// disables), whether or not mouse and keyboard are enabled ([`requested`]).
pub fn flag_set() -> bool {
    switch("LARP_NATIVE_INPUT")
}

/// Native input is asked for: `LARP_NATIVE_INPUT` is not explicitly disabled
/// (default ON), with mouse and keyboard on (`Enabled = 1` in `bindings.ini`, the
/// default). Says nothing of whether it got placed: `larp_native::install` does
/// that and tells [`set_installed`].
pub fn requested() -> bool {
    // Without the flag the controls' settings are not looked at any earlier than usual.
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let flag = flag_set();
        asked(flag, flag && mnk::mnk_enabled())
    });
    *ON
}

static INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Native input's hook is placed (`true`), or it could not be (nothing is
/// native then, the regular keyboard and mouse path runs).
pub fn set_installed(installed: bool) {
    INSTALLED.store(installed, Relaxed);
}

/// Native input is on: asked for and placed.
pub fn enabled() -> bool {
    decide(requested(), INSTALLED.load(Relaxed))
}

/// Mouse counts for the wheel and minigames, and wheel delta.
static DX: AtomicI32 = AtomicI32::new(0);
static DY: AtomicI32 = AtomicI32::new(0);
static SCROLL: AtomicI32 = AtomicI32::new(0);

/// Raw relative motion, from `WM_INPUT` while the mouse is captured.
pub(crate) fn add_motion(dx: i32, dy: i32) {
    if enabled() {
        if dx != 0 || dy != 0 {
            ON_PAD.store(false, Relaxed);
        }
        DX.fetch_add(dx, Relaxed);
        DY.fetch_add(dy, Relaxed);
    }
}

/// Wheel movement (120 per notch, up positive), in play and in menus.
pub(crate) fn add_wheel(delta: i32) {
    if enabled() {
        SCROLL.fetch_add(delta, Relaxed);
    }
}

/// Drops motion not yet used (the mouse was let go).
pub(crate) fn clear_motion() {
    DX.store(0, Relaxed);
    DY.store(0, Relaxed);
}

/// A controller's sticks as the title reads them: left x, y, right x, y
/// (+ right, + down). Native input takes the title's stick mappings over, so
/// they go in with the keys and the mouse.
static PAD_STICKS: [std::sync::atomic::AtomicU32; 4] =
    [const { std::sync::atomic::AtomicU32::new(0) }; 4];
const PAD_DEADZONE: f32 = 0.2;

/// A stick (+ y up) without its dead zone, its length rescaled, + y down.
fn pad_stick(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if !len.is_finite() || len <= PAD_DEADZONE {
        return (0.0, 0.0);
    }
    let scale = ((len - PAD_DEADZONE) / (1.0 - PAD_DEADZONE)).min(1.0) / len;
    (x * scale, 0.0 - y * scale)
}

/// From each poll of the host: every pad's left and right stick.
pub(crate) fn set_pad_sticks(pads: impl Iterator<Item = [f32; 4]>) {
    let mut out = [0.0f32; 4];
    for [lx, ly, rx, ry] in pads {
        for (at, (x, y)) in [(0, pad_stick(lx, ly)), (2, pad_stick(rx, ry))] {
            if x.hypot(y) > out[at].hypot(out[at + 1]) {
                (out[at], out[at + 1]) = (x, y);
            }
        }
    }
    if out != [0.0; 4] {
        ON_PAD.store(true, Relaxed);
    }
    for (slot, v) in PAD_STICKS.iter().zip(out) {
        slot.store(v.to_bits(), Relaxed);
    }
}

/// A controller's stick moved more recently than the mouse.
static ON_PAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn on_pad() -> bool {
    ON_PAD.load(Relaxed)
}

pub fn pad_sticks() -> [f32; 4] {
    std::array::from_fn(|n| f32::from_bits(PAD_STICKS[n].load(Relaxed)))
}

/// LAB, the F2 menu's experimental tab: analog keyboards (`LabAnalogKeyboard` in the bindings, off by default;
/// issue #26). Off, nothing of it runs: no plugin is loaded and [`analog_movement`] is always `None`.
static LAB_ANALOG: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_lab_analog(on: bool) {
    LAB_ANALOG.store(on, Relaxed);
    if !on {
        ANALOG_MOVEMENT_ACTIVE.store(false, Relaxed);
    }
}

pub fn lab_analog() -> bool {
    LAB_ANALOG.load(Relaxed)
}

/// What the analog keyboard's plugin found, for the LAB tab: 0 not asked yet, 1 no plugin, 2 no analog keyboard,
/// 3 reading one.
static LAB_ANALOG_STATE: AtomicU32 = AtomicU32::new(0);

pub fn set_lab_analog_state(state: u32) {
    LAB_ANALOG_STATE.store(state, Relaxed);
}

pub(crate) fn lab_analog_state() -> u32 {
    LAB_ANALOG_STATE.load(Relaxed)
}

/// An analog keyboard's travel on the movement keys, up / down / left / right, 0 to 1 (`apps/native-mod`
/// `analog_sdk`), published each frame so the vehicle's gas, brake and steering can follow it as well as the stick.
static ANALOG_MOVEMENT: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
static ANALOG_MOVEMENT_ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn set_analog_movement(travel: Option<[f32; 4]>) {
    let Some(travel) = travel.filter(|_| lab_analog()) else {
        ANALOG_MOVEMENT_ACTIVE.store(false, Relaxed);
        return;
    };
    for (slot, value) in ANALOG_MOVEMENT.iter().zip(travel) {
        slot.store(if value.is_finite() { value.clamp(0.0, 1.0).to_bits() } else { 0 }, Relaxed);
    }
    ANALOG_MOVEMENT_ACTIVE.store(true, Relaxed);
}

pub fn analog_movement() -> Option<[f32; 4]> {
    (lab_analog() && ANALOG_MOVEMENT_ACTIVE.load(Relaxed)).then(|| std::array::from_fn(|n| f32::from_bits(ANALOG_MOVEMENT[n].load(Relaxed))))
}

/// A bike's lean keys, + back (stick down). The title wheelies only from a pad's stick, so
/// they move the pretend pad's; [`pad_sticks`] stays the real controllers' only.
static LEAN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn set_lean(back: f32) {
    LEAN.store(back.to_bits(), Relaxed);
}

pub(crate) fn lean() -> f32 {
    f32::from_bits(LEAN.load(Relaxed))
}

/// The home gym's set (`apps/larp` `native_gym`): both of the pretend pad's triggers at this depth. The
/// set reads the triggers' DEPTH; native input's own sources for them are mouse-button sources, which
/// the title reads as all or nothing, so the depth goes in as a pad's analog triggers. `u32::MAX`: off.
static GYM_TRIGGERS: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn set_gym_triggers(depth: Option<f32>) {
    GYM_TRIGGERS.store(depth.map_or(u32::MAX, |d| d.clamp(0.0, 1.0).to_bits()), Relaxed);
}

/// The car scene where the gas is held in a pink band (`apps/native-mod` `native_rev`): the pretend pad's right
/// trigger at this depth, analog. A key's gas is all or nothing and always overshoots the band. `u32::MAX`: off.
static GAS: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn set_gas(depth: Option<f32>) {
    GAS.store(depth.map_or(u32::MAX, |d| d.clamp(0.0, 1.0).to_bits()), Relaxed);
}

pub(crate) fn gas() -> Option<f32> {
    let bits = GAS.load(Relaxed);
    (bits != u32::MAX).then(|| f32::from_bits(bits))
}

/// The pretend pad's right trigger, whole: the phone camera's shutter (a key stand-in for the trigger is all or
/// nothing to the title, and the camera takes no photo from it), and on foot's fire (a throw's tap, melee).
static RIGHT_TRIGGER: AtomicBool = AtomicBool::new(false);

pub fn set_right_trigger(on: bool) {
    RIGHT_TRIGGER.store(on, Relaxed);
}

/// The pause menu's photo mode: a menu to the title, but the mouse is its camera's, not a pointer.
static PHOTO_MODE: AtomicBool = AtomicBool::new(false);

pub fn set_photo_mode(on: bool) {
    PHOTO_MODE.store(on, Relaxed);
}

pub fn photo_mode() -> bool {
    PHOTO_MODE.load(Relaxed)
}

static SHOP_CAMERA: AtomicBool = AtomicBool::new(false);

/// A shop's camera list is up (tattoo parlor, barber: the action that turns its camera is on), set each frame by the
/// mod: as in photo mode the mouse is the camera's, not a pointer, so a click neither buys (the pointer's left click is A)
/// nor backs out. The shop's other screens (its tabs, a buy popup) are menus as ever, the pointer's left click included.
pub fn set_shop_camera(on: bool) {
    SHOP_CAMERA.store(on, Relaxed);
}

pub fn shop_menu() -> bool {
    enabled() && SHOP_CAMERA.load(Relaxed)
}

/// Photo mode's zoom on the pretend pad's triggers: in (the right one) above 0, out (the left one) below.
static PHOTO_ZOOM: AtomicU32 = AtomicU32::new(0);

pub fn set_photo_zoom(zoom: f32) {
    PHOTO_ZOOM.store(zoom.to_bits(), Relaxed);
}

pub(crate) fn photo_zoom() -> f32 {
    f32::from_bits(PHOTO_ZOOM.load(Relaxed))
}

pub(crate) fn right_trigger() -> bool {
    RIGHT_TRIGGER.load(Relaxed)
}

pub(crate) fn gym_triggers() -> Option<f32> {
    let bits = GYM_TRIGGERS.load(Relaxed);
    (bits != u32::MAX).then(|| f32::from_bits(bits))
}

/// The keys of a shop's and the wardrobe's tabs, left and right, held. Those menus have the tab actions on
/// but change tab only at a pad's own shoulder buttons, so the keys press the pretend pad's.
static SHOP_TABS: AtomicU32 = AtomicU32::new(0);

pub fn set_shop_tabs(left: bool, right: bool) {
    SHOP_TABS.store(u32::from(left) | u32::from(right) << 1, Relaxed);
}

pub(crate) fn shop_tabs() -> (bool, bool) {
    let held = SHOP_TABS.load(Relaxed);
    (held & 1 != 0, held & 2 != 0)
}

/// The weapon wheel's key (LB's) held while the wheel shows: the pretend pad's LB too. Its quick use (A) took
/// the weapons tab's slot when LB came only as a key source.
static WHEEL_LB: AtomicBool = AtomicBool::new(false);

pub fn set_wheel_lb(held: bool) {
    WHEEL_LB.store(held, Relaxed);
}

pub(crate) fn wheel_lb() -> bool {
    WHEEL_LB.load(Relaxed)
}

/// The close aim's key (down the sights / optic), held while aiming: the pretend pad's right stick click.
static CLOSE_AIM: AtomicBool = AtomicBool::new(false);

pub fn set_close_aim(held: bool) {
    CLOSE_AIM.store(held, Relaxed);
}

pub(crate) fn close_aim() -> bool {
    CLOSE_AIM.load(Relaxed)
}

/// `AimToggle` in the bindings: the aim key on foot latches (issue #4).
static AIM_TOGGLE: AtomicBool = AtomicBool::new(false);

pub fn aim_toggle() -> bool {
    AIM_TOGGLE.load(Relaxed)
}

pub(crate) fn set_aim_toggle(on: bool) {
    AIM_TOGGLE.store(on, Relaxed);
}

/// `InteractToggle` in the bindings: the lock-on to talk latches (issue #4).
static INTERACT_TOGGLE: AtomicBool = AtomicBool::new(false);

pub fn interact_toggle() -> bool {
    INTERACT_TOGGLE.load(Relaxed)
}

pub(crate) fn set_interact_toggle(on: bool) {
    INTERACT_TOGGLE.store(on, Relaxed);
}

/// The horn's key, held in a vehicle: the pretend pad's left stick click (from a key source the horn
/// only taps).
static HORN: AtomicBool = AtomicBool::new(false);

pub fn set_horn(held: bool) {
    HORN.store(held, Relaxed);
}

pub(crate) fn horn() -> bool {
    HORN.load(Relaxed)
}

/// Buttons (GameInput bits) the camera's keys press on the pretend pad: the camera menu and the
/// cinematic camera, where the title stops taking keys.
static CAMERA_PAD: AtomicU32 = AtomicU32::new(0);

pub fn set_camera_pad(buttons: u32) {
    CAMERA_PAD.store(buttons, Relaxed);
}

pub fn camera_pad() -> u32 {
    CAMERA_PAD.load(Relaxed)
}

/// The game's controller preset is Left handed: sticks, triggers, bumpers and stick clicks swapped. What native input
/// presses on the pretend pad for an action follows the action to its side ([`crate::modules::gameinput::mnk`]).
static LEFT_HANDED: AtomicBool = AtomicBool::new(false);

pub fn set_left_handed(on: bool) {
    LEFT_HANDED.store(on, Relaxed);
}

pub(crate) fn left_handed() -> bool {
    LEFT_HANDED.load(Relaxed)
}

/// The home gym's tap (`apps/larp` `native_gym`): the left mouse held in a set, the pretend pad's A. The set's
/// `INPUT_SCRIPT_RDOWN` (the cardio machines' spammed press, the weights' push harder) is every script's A, so it
/// gets no binding of its own: a line for it put the left mouse on every script's prompt, where it did nothing.
static GYM_TAP: AtomicBool = AtomicBool::new(false);

pub fn set_gym_tap(held: bool) {
    GYM_TAP.store(held, Relaxed);
}

pub(crate) fn gym_tap() -> bool {
    GYM_TAP.load(Relaxed)
}

/// A controller's buttons (GameInput bits) and its left and right triggers.
static PAD_BUTTONS: [std::sync::atomic::AtomicU32; 3] =
    [const { std::sync::atomic::AtomicU32::new(0) }; 3];

/// From each poll of the host: every pad's buttons and triggers.
pub(crate) fn set_pad_buttons(pads: impl Iterator<Item = (u32, f32, f32)>) {
    let (b, l, r) = pads.fold((0, 0.0f32, 0.0f32), |a, p| (a.0 | p.0, a.1.max(p.1), a.2.max(p.2)));
    for (slot, v) in PAD_BUTTONS.iter().zip([b, l.to_bits(), r.to_bits()]) {
        slot.store(v, Relaxed);
    }
}

pub fn pad_buttons() -> (u32, f32, f32) {
    let [b, l, r] = std::array::from_fn(|n| PAD_BUTTONS[n].load(Relaxed));
    (b, f32::from_bits(l), f32::from_bits(r))
}

/// Mouse counts a unit of wheel deflection takes.
const WHEEL_RANGE: f32 = 120.0;
/// The weapon / clothes wheel always has 8 slots, one every 45 degrees from the right; its pointing is the
/// middle of one of them, never a border the title could read either way (jf-pc-native-controls#8).
const WHEEL_SLOTS: [(f32, f32); 8] = {
    const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
    [(1.0, 0.0), (D, D), (0.0, 1.0), (-D, D), (-1.0, 0.0), (-D, -D), (0.0, -1.0), (D, -D)]
};
/// A slot keeps the selection till the mouse is this far (radians, 10 degrees) into the next one: a hand's
/// tremor at a border does not flip it between the two.
const WHEEL_HOLD: f32 = 0.17;
/// After the wheel's key lets go, the pad's LB stays held this long on the slot it had, whatever the mouse
/// does: the hand that lets go of Tab nudges the mouse, which moved the selection to the slot beside it.
const WHEEL_CLOSE: Duration = Duration::from_millis(50);

/// The mouse's accumulated point, and the way the selection points (none in the middle).
static WHEEL: Mutex<WheelPoint> = Mutex::new(WheelPoint::NEW);

#[derive(Clone, Debug, PartialEq)]
struct WheelPoint {
    at: (f32, f32),
    /// The wheel's slot pointed at (an index into WHEEL_SLOTS).
    slot: Option<usize>,
    /// The key was let go: the slot taken, held till then.
    closing: Option<(Instant, usize)>,
    /// The close is over: that slot, one frame more with LB let go.
    closed: Option<usize>,
    /// The wheel's key is held (the minigames that point hold the point without it, and point anywhere).
    keyed: bool,
}

impl WheelPoint {
    const NEW: Self = Self { at: (0.0, 0.0), slot: None, closing: None, closed: None, keyed: false };

    /// The wheel's key this frame (`raw`, the player's): held on through the close after it lets go.
    fn key(&mut self, raw: bool, now: Instant) -> bool {
        let was = std::mem::replace(&mut self.keyed, raw);
        if raw {
            self.closing = None;
            self.closed = None;
            return true;
        }
        if was {
            // Just let go: the slot it was on, if any, held a moment.
            return match self.slot {
                Some(slot) => {
                    self.closing = Some((now + WHEEL_CLOSE, slot));
                    true
                }
                None => false,
            };
        }
        match self.closing {
            Some((until, _)) if now < until => true,
            Some((_, slot)) => {
                self.closing = None;
                self.closed = Some(slot);
                false
            }
            None => false,
        }
    }

    /// The frame's pointing, `held` with the mouse's counts `d` (y up; `None`, the mouse is not the game's).
    fn frame(&mut self, held: bool, d: Option<(f32, f32)>) -> Option<(f32, f32)> {
        if let Some((_, slot)) = self.closing {
            return d.map(|_| WHEEL_SLOTS[slot]);
        }
        if let Some(slot) = self.closed.take() {
            *self = Self::NEW;
            return d.map(|_| WHEEL_SLOTS[slot]);
        }
        let Some((dx, dy)) = d.filter(|_| held) else {
            let keyed = self.keyed;
            *self = Self { keyed, ..Self::NEW };
            return None;
        };
        Some(self.step(dx, dy))
    }

    /// One frame's mouse counts (y up): the way pointed, unit length, or (0, 0) in the middle. On the wheel
    /// (the key held) that is the middle of a slot; a minigame's pointing is any way.
    fn step(&mut self, dx: f32, dy: f32) -> (f32, f32) {
        self.at.0 += dx / WHEEL_RANGE;
        self.at.1 += dy / WHEEL_RANGE;
        let len = self.at.0.hypot(self.at.1);
        if len > 1.0 {
            self.at = (self.at.0 / len, self.at.1 / len);
        }
        let len = len.min(1.0);
        if len < 0.25 {
            self.slot = None;
            return (0.0, 0.0);
        }
        let way = (self.at.0 / len, self.at.1 / len);
        if !self.keyed {
            return way;
        }
        let step = std::f32::consts::TAU / 8.0;
        let nearest = (way.1.atan2(way.0) / step).round().rem_euclid(8.0) as usize;
        let keep = (step / 2.0 + WHEEL_HOLD).cos();
        let slot = match self.slot {
            Some(s) if WHEEL_SLOTS[s].0 * way.0 + WHEEL_SLOTS[s].1 * way.1 >= keep => s,
            _ => nearest,
        };
        self.slot = Some(slot);
        WHEEL_SLOTS[slot]
    }
}

/// A minigame has the mouse where the title leaves the camera free: no camera turn.
static DELTA_POINTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether only a delta-mode minigame action is reading the mouse.
pub(crate) fn delta_pointing() -> bool {
    DELTA_POINTING.load(Relaxed)
}

/// Native input: such a minigame action is active (the camera stands still).
pub fn set_pointing(delta: bool) {
    DELTA_POINTING.store(delta, Relaxed);
}

/// The weapon wheel's pointing from the mouse while `held` (unit length, y up);
/// `None` when not held or the mouse is not the game's.
pub fn wheel(held: bool) -> Option<(f32, f32)> {
    let mut point = WHEEL.lock().unwrap_or_else(|e| e.into_inner());
    // Not held (nor closing), the counts are not ours: they turn the camera as ever.
    let ours = held || point.closing.is_some() || point.closed.is_some();
    let d = (ours && crate::mouselook::captured()).then(|| (DX.swap(0, Relaxed) as f32, -(DY.swap(0, Relaxed) as f32)));
    point.frame(held, d)
}

/// The wheel's key this frame, the player's `raw`: it stays held a moment after letting go, on the slot
/// it had (see [`WHEEL_CLOSE`]).
pub fn wheel_key(raw: bool) -> bool {
    WHEEL.lock().unwrap_or_else(|e| e.into_inner()).key(raw, Instant::now())
}

/// The menus' and map's mouse (`modules::gameinput::menumouse`, the layer's own pointer) has the
/// mouse: it clicks and scrolls there as pad presses, so native input leaves its buttons and wheel.
static MENU_POINTER: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_menu_pointer(on: bool) {
    MENU_POINTER.store(on, Relaxed);
}

/// Whether the layer's menu pointer has the mouse now.
pub fn menu_pointer() -> bool {
    MENU_POINTER.load(Relaxed)
}

/// Whether the weapon/equipment/radio wheel (`hud_quick_select`) is open while
/// the player is in a vehicle, so camera look must stay frozen as it does on foot.
pub const fn should_lock_vehicle_wheel_look(in_vehicle: bool, wheel_open: bool) -> bool {
    in_vehicle && wheel_open
}

/// Live check for locking the vehicle camera while `hud_quick_select` is visibly
/// open (excludes pause/shop menus and `HudMenuState::Unknown`, unlike [`wheel_shown`]).
pub fn vehicle_wheel_look_locked() -> bool {
    should_lock_vehicle_wheel_look(
        crate::vehicle::seat() != crate::vehicle::Seat::None,
        crate::mousehook::is_radial_wheel_active(),
    )
}

/// Whether the title shows its weapon / equipment / radio wheel now.
pub fn wheel_shown() -> bool {
    crate::mouselook::radial_wheel_active()
}

/// The steady aim's key is held: slower when zoomed in (`mouselook::look_scale`).
pub fn set_steady(held: bool) {
    crate::mouselook::set_steady(held);
}

/// Mouse counts one move of the phone's selection takes (`PhoneMouseStep` in `bindings.ini`).
pub fn phone_step() -> i32 {
    crate::mouselook::phone_step()
}

/// Whether the view is zoomed in: down the sights, through an optic, a scope or binoculars.
pub fn zoomed() -> bool {
    crate::mouselook::zoomed()
}

/// Whether the game holds the mouse and no menu of the title's is up (play).
pub fn mouse_captured() -> bool {
    // A shop's menu is a menu to the title, but its mouse buttons are the bindings' (the zoom), as in play.
    crate::mouselook::captured() && (!crate::mouselook::game_menu() || shop_menu())
}

/// The stick push the title sees while the mouse turns the camera, if any.
pub fn look_push() -> Option<[f32; 2]> {
    crate::mouselook::look_push()
}

/// Whether the stick sent to the title this frame is [`look_push`]'s.
pub fn set_push_sent(sent: bool) {
    crate::mouselook::PUSH_SENT.store(sent, Relaxed);
}

/// A race drone's yaw is held: it turns on the title's own look.
static DRONE_YAW: AtomicBool = AtomicBool::new(false);

pub fn set_drone_yaw(on: bool) {
    DRONE_YAW.store(on, Relaxed);
}

pub(crate) fn drone_yaw() -> bool {
    DRONE_YAW.load(Relaxed)
}

/// Whether one of the title's own menus is up.
pub fn game_menu() -> bool {
    crate::mouselook::game_menu()
}

/// Whole wheel notches since the last call (up positive), the rest kept.
pub fn menu_scroll_notches() -> i32 {
    let mut delta = SCROLL.load(Relaxed);
    loop {
        let notches = delta / 120;
        if notches == 0 {
            return 0;
        }
        match SCROLL.compare_exchange(delta, delta - notches * 120, Relaxed, Relaxed) {
            Ok(_) => return notches,
            Err(now) => delta = now,
        }
    }
}

/// Mouse counts since the last call, for the minigames (a title menu may be up with one: the photo studio).
pub fn mouse_delta() -> (i32, i32) {
    let motion = (DX.swap(0, Relaxed), DY.swap(0, Relaxed));
    if crate::mouselook::captured() {
        motion
    } else {
        (0, 0)
    }
}

/// Buttons a VISE app's own page over the phone gets from the keys and the mouse (native-mod's `phone_overlay`).
static PHONE_OVERLAY_PAD: AtomicU32 = AtomicU32::new(0);

pub fn set_phone_overlay_pad(buttons: u32) {
    PHONE_OVERLAY_PAD.store(buttons, Relaxed);
}

pub(crate) fn phone_overlay_pad() -> u32 {
    PHONE_OVERLAY_PAD.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::{WheelPoint, asked, decide};
    use std::time::{Duration, Instant};

    fn fresh() -> WheelPoint {
        WheelPoint { keyed: true, ..WheelPoint::NEW }
    }

    /// The point at `deg` degrees on the rim, from the middle.
    fn to(w: &mut WheelPoint, deg: f32) -> (f32, f32) {
        let (x, y) = (w.at.0 * super::WHEEL_RANGE, w.at.1 * super::WHEEL_RANGE);
        let r = deg.to_radians();
        w.step(r.cos() * super::WHEEL_RANGE - x, r.sin() * super::WHEEL_RANGE - y)
    }

    #[test]
    fn wheel_points_at_a_slots_middle() {
        let mut w = fresh();
        assert_eq!(to(&mut w, 10.0), (1.0, 0.0));
        assert_eq!(to(&mut w, 0.0), (1.0, 0.0));
        let d = std::f32::consts::FRAC_1_SQRT_2;
        let mut w = fresh();
        assert_eq!(to(&mut w, 130.0), (-d, d));
    }

    #[test]
    fn wheel_tremor_at_a_border_keeps_the_slot() {
        let mut w = fresh();
        assert_eq!(to(&mut w, 0.0), (1.0, 0.0));
        // Shaking about the border with the next slot (22.5 degrees), up to 9 degrees past it: no flip.
        for n in 0..20 {
            assert_eq!(to(&mut w, if n % 2 == 0 { 31.0 } else { 14.0 }), (1.0, 0.0));
        }
        // Well into the next slot: it follows.
        let d = std::f32::consts::FRAC_1_SQRT_2;
        assert_eq!(to(&mut w, 34.0), (d, d));
        // And back across the border by a little: still the new one.
        assert_eq!(to(&mut w, 15.0), (d, d));
    }

    #[test]
    fn wheel_middle_is_nothing() {
        let mut w = fresh();
        assert_eq!(w.step(10.0, 0.0), (0.0, 0.0));
        w.step(300.0, 0.0);
        // Back to the middle and out the other way: no held slot from before.
        w.step(-super::WHEEL_RANGE, 0.0);
        assert_eq!(w.step(0.0, 0.0), (0.0, 0.0));
        assert_eq!(w.step(-300.0, 0.0), (-1.0, 0.0));
    }

    #[test]
    fn a_minigames_pointing_is_not_in_slots() {
        let mut w = WheelPoint::NEW;
        let out = to(&mut w, 30.0);
        assert!((out.1.atan2(out.0).to_degrees() - 30.0).abs() < 0.01, "{out:?}");
    }

    /// Frames of 10 ms from `t0`: each the key held and the counts given.
    fn run(w: &mut WheelPoint, t0: Instant, from: u64, moves: &[(f32, f32)]) -> Option<(f32, f32)> {
        let mut out = None;
        for (n, &d) in moves.iter().enumerate() {
            let now = t0 + Duration::from_millis(10 * (from + n as u64));
            assert!(w.key(true, now));
            out = w.frame(true, Some(d));
        }
        out
    }

    #[test]
    fn letting_go_keeps_the_slot_through_the_nudge() {
        let (mut w, t0) = (WheelPoint::NEW, Instant::now());
        assert_eq!(run(&mut w, t0, 0, &[(300.0, 0.0)]), Some((1.0, 0.0)));
        // Let go at once (no wait on the slot), and the hand nudges the mouse a quarter turn up meanwhile.
        let let_go = t0 + Duration::from_millis(10);
        assert!(w.key(false, let_go), "LB stays held for the close");
        assert_eq!(w.frame(false, Some((-120.0, 120.0))), Some((1.0, 0.0)));
        let later = let_go + Duration::from_millis(60);
        assert!(!w.key(false, later), "then LB lets go");
        assert_eq!(w.frame(false, Some((0.0, 0.0))), Some((1.0, 0.0)), "still on the slot as it does");
        assert!(!w.key(false, later + Duration::from_millis(10)));
        assert_eq!(w.frame(false, Some((0.0, 0.0))), None);
    }

    #[test]
    fn pointing_without_the_key_never_holds_lb() {
        let (mut w, t0) = (WheelPoint::NEW, Instant::now());
        for n in 0..10 {
            let now = t0 + Duration::from_millis(10 * n);
            assert!(!w.key(false, now));
            w.frame(true, Some((300.0, 0.0)));
        }
        assert!(!w.key(false, t0 + Duration::from_millis(100)));
    }

    #[test]
    fn letting_go_in_the_middle_is_nothing() {
        let (mut w, t0) = (WheelPoint::NEW, Instant::now());
        run(&mut w, t0, 0, &[(0.0, 0.0); 20]);
        let let_go = t0 + Duration::from_millis(200);
        assert!(!w.key(false, let_go));
        assert_eq!(w.frame(false, Some((0.0, 0.0))), None);
    }

    #[test]
    fn on_only_when_asked_for_and_placed() {
        assert!(decide(true, true));
        // Install failed: the regular path, the stand-in pad stays.
        assert!(!decide(true, false));
        // Not asked for (no flag, or LARP_CONTROLS=pad): never on.
        assert!(!decide(false, true));
        assert!(!decide(false, false));
    }

    #[test]
    fn pad_mode_or_no_flag_is_not_asked_for() {
        assert!(asked(true, true));
        // LARP_CONTROLS=pad (or mouse and keyboard off): mnk is false.
        assert!(!asked(true, false));
        assert!(!asked(false, true));
        // Asked for, placed: on; pad mode: never placed on, so never on.
        assert!(decide(asked(true, true), true));
        assert!(!decide(asked(true, false), true));
    }

    #[test]
    fn native_flag_defaults_on_and_disables_explicitly() {
        use super::parse_native_flag;
        assert!(parse_native_flag(None));
        assert!(parse_native_flag(Some("")));
        assert!(parse_native_flag(Some("1")));
        assert!(parse_native_flag(Some(" on ")));
        assert!(parse_native_flag(Some("true")));
        assert!(parse_native_flag(Some("YES")));
        assert!(!parse_native_flag(Some("0")));
        assert!(!parse_native_flag(Some(" 0 ")));
        assert!(!parse_native_flag(Some("off")));
        assert!(!parse_native_flag(Some("FALSE")));
        assert!(!parse_native_flag(Some("No")));
    }

    #[test]
    fn vehicle_wheel_look_lock_requires_both_vehicle_and_wheel() {
        use super::should_lock_vehicle_wheel_look;
        assert!(!should_lock_vehicle_wheel_look(false, false));
        assert!(!should_lock_vehicle_wheel_look(false, true));
        assert!(!should_lock_vehicle_wheel_look(true, false));
        assert!(should_lock_vehicle_wheel_look(true, true));
    }
}
