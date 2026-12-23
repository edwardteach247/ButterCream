//! Clean facade connecting `jfmmm/jf-pc-native-controls`'s [`phone`] touchscreen,
//! scope sensitivity/steady-aim scaling, camera heading preservation, and
//! `look_push` assist release to ButterCream's existing [`crate::mousehook`] and
//! [`crate::mapmouse`] hooks.

pub mod phone;

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use larp_loader::callhook::{self, Regs};

/// Build hash targeted by `jf-pc-native-controls` / retail 1.0.2.1.
pub const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

static BASE: AtomicUsize = AtomicUsize::new(0);
static PHONE_INSTALLED: AtomicBool = AtomicBool::new(false);
static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

const FWUI_GET_BOUNDS: usize = 0x0108_abf0;
const FWUI_GET_BOUNDS_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48];
const FWUI_CTRL_SET_TARGET: usize = 0x0232_f300;
const FWUI_CTRL_SET_TARGET_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];

pub(crate) unsafe fn widget_bounds(base: usize, w: u64) -> Option<[f32; 4]> {
    let mut rect = [0.0f32; 4];
    if base == 0 || !ptr_ok(w) {
        return None;
    }
    // SAFETY: live widget and verified build-1.0.2.1 `FWUI_GET_BOUNDS` prologue.
    unsafe {
        if std::slice::from_raw_parts((base + FWUI_GET_BOUNDS) as *const u8, 8) != FWUI_GET_BOUNDS_PROLOGUE {
            return None;
        }
        let get: unsafe extern "C" fn(u64, *mut [f32; 4]) = std::mem::transmute(base + FWUI_GET_BOUNDS);
        get(w, &mut rect);
    }
    (rect.iter().all(|v| v.is_finite()) && rect[2] > 1e-4 && rect[3] > 1e-4).then_some(rect)
}

pub(crate) fn now_us() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64
}

pub(crate) fn ptr_ok(at: u64) -> bool {
    (0x10000..=0x7FFF_FFFF_FFFF).contains(&at)
}

/// Cached camera frame (`forward` at `+0x10`, vertical `fov` deg at `+0x50`).
const CAMERA_FRAME: usize = 0x0a02_cf40;
const CAMERA_FRAME_FOV: usize = CAMERA_FRAME + 0x50;

const SCOPE_FOV_START: f32 = 30.0;
const SCOPE_FOV_FULL: f32 = 20.0;
const NORMAL_FOV: f32 = 50.0;
const ZOOMED_FOV: f32 = 37.0;

static SCOPE_SENS: AtomicU32 = AtomicU32::new(0);
pub(crate) const DEFAULT_STEADY: f32 = 0.3;
static STEADY_SHARE: AtomicU32 = AtomicU32::new(DEFAULT_STEADY.to_bits());
static STEADY_HELD: AtomicBool = AtomicBool::new(false);

pub(crate) const DEFAULT_PHONE_STEP: f32 = 70.0;
static PHONE_STEP: AtomicU32 = AtomicU32::new(DEFAULT_PHONE_STEP.to_bits());

static MOVED_US: AtomicU64 = AtomicU64::new(0);
static MOVED_DIR: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
const PUSH_US: u64 = 100_000;
pub(crate) static PUSH_SENT: AtomicBool = AtomicBool::new(false);

/// Records the mapped build-1.0.2.1 title base and installs the phone touch hooks.
pub fn install_phone(base: usize) {
    BASE.store(base, Ordering::Release);
    phone::set_colour(phone::DEFAULT_COLOUR);
    phone::set_opacity(phone::DEFAULT_OPACITY);
    phone::set_touch(true);
    set_phone_step(DEFAULT_PHONE_STEP);
    // SAFETY: caller verified build 1.0.2.1 and passes the mapped image base before play.
    unsafe { phone::install(base) };
    PHONE_INSTALLED.store(true, Ordering::Release);
}

/// Whether the phone touch hook has been installed.
pub fn phone_installed() -> bool {
    PHONE_INSTALLED.load(Ordering::Acquire)
}

/// Whether direct mouse look (ButterCream's `mousehook`) is installed.
pub fn installed() -> bool {
    crate::mousehook::installed()
}

/// Whether the weapon/radio radial wheel is currently active.
pub(crate) fn radial_wheel_active() -> bool {
    crate::mousehook::is_ui_or_wheel_active() && !crate::mousehook::menu_or_paused()
}

/// Whether a pause/frontend/shop game menu is currently active.
pub(crate) fn game_menu() -> bool {
    crate::mousehook::menu_or_paused()
}

/// Whether the mouse is captured in-world.
pub fn captured() -> bool {
    crate::modules::gameinput::mouse::mouse_captured()
}

/// Whether the world map currently owns the mouse.
pub fn map_active() -> bool {
    crate::mapmouse::is_map_active()
}

/// Whether a pause/frontend/shop menu currently owns the mouse.
pub fn menu_or_paused() -> Option<&'static str> {
    crate::mousehook::menu_or_paused().then_some("menu")
}

/// Records mouse movement direction so `look_push()` releases stick look-assist.
pub(crate) fn note_moved(dx: i32, dy: i32) {
    let len = if crate::native::enabled() {
        (dx as f32).hypot(dy as f32)
    } else {
        0.0
    };
    if len > 0.0 {
        MOVED_DIR[0].store((dx as f32 / len).to_bits(), Ordering::Relaxed);
        MOVED_DIR[1].store((dy as f32 / len).to_bits(), Ordering::Relaxed);
        MOVED_US.store(now_us(), Ordering::Relaxed);
    }
}

/// Direction to gently push the virtual look stick while mouse look moves.
pub fn look_push() -> Option<[f32; 2]> {
    if !crate::native::enabled() {
        return None;
    }
    let at = MOVED_US.load(Ordering::Relaxed);
    (at != 0 && now_us().saturating_sub(at) < PUSH_US)
        .then(|| std::array::from_fn(|n| f32::from_bits(MOVED_DIR[n].load(Ordering::Relaxed))))
}

pub(crate) fn set_phone_step(counts: f32) {
    PHONE_STEP.store(counts.clamp(10.0, 200.0).to_bits(), Ordering::Relaxed);
}

pub(crate) fn phone_step() -> i32 {
    f32::from_bits(PHONE_STEP.load(Ordering::Relaxed)) as i32
}

pub(crate) fn set_scope(sensitivity: Option<f32>, steady: f32) {
    SCOPE_SENS.store(
        sensitivity.map_or(0, |s| s.clamp(0.00005, 0.05).to_bits()),
        Ordering::Relaxed,
    );
    STEADY_SHARE.store(steady.clamp(0.05, 1.0).to_bits(), Ordering::Relaxed);
}

pub(crate) fn set_steady(held: bool) {
    if STEADY_HELD.swap(held, Ordering::Relaxed) != held && held && zoomed() {
        let share = f32::from_bits(STEADY_SHARE.load(Ordering::Relaxed));
        tracing::debug!(share, fov = camera_fov(), "native input: steady aim");
    }
}

pub(crate) fn camera_fov() -> Option<f32> {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return None;
    }
    // SAFETY: mapped `.data` slot in build 1.0.2.1.
    let fov = unsafe { ((base + CAMERA_FRAME_FOV) as *const f32).read_unaligned() };
    (fov.is_finite() && (1.0..=150.0).contains(&fov)).then_some(fov)
}

pub(crate) fn is_zoomed(fov: Option<f32>) -> bool {
    fov.is_some_and(|f| f < ZOOMED_FOV)
}

pub(crate) fn zoomed() -> bool {
    is_zoomed(camera_fov())
}

/// Computes the combined sensitivity multiplier for scoped/steady aim under native input.
pub(crate) fn scope_sensitivity(base_sens: f32) -> f32 {
    if !crate::native::enabled() {
        return base_sens;
    }
    let fov = camera_fov();
    let mut sens = if is_zoomed(fov) {
        let own = f32::from_bits(SCOPE_SENS.load(Ordering::Relaxed));
        if own > 0.0 { own } else { base_sens }
    } else {
        base_sens
    };
    if is_zoomed(fov) && STEADY_HELD.load(Ordering::Relaxed) {
        sens *= f32::from_bits(STEADY_SHARE.load(Ordering::Relaxed));
    }
    if let Some(f) = fov
        && f < SCOPE_FOV_START
    {
        let t = ((SCOPE_FOV_START - f) / (SCOPE_FOV_START - SCOPE_FOV_FULL)).clamp(0.0, 1.0);
        let smooth = (f / NORMAL_FOV).clamp(0.05, 1.0);
        sens *= 1.0 + (smooth - 1.0) * t;
    }
    sens
}

fn camera_forward() -> Option<[f32; 3]> {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return None;
    }
    // SAFETY: mapped `.data` slot in build 1.0.2.1.
    let fwd = unsafe { ((base + CAMERA_FRAME + 0x10) as *const [f32; 3]).read_unaligned() };
    fwd.iter().all(|v| v.is_finite()).then_some(fwd)
}

fn camera_heading() -> Option<f32> {
    let [x, y, _] = camera_forward()?;
    let len = x.hypot(y);
    (len.is_finite() && (1e-3..=1.5).contains(&len)).then(|| (-x).atan2(y))
}

fn camera_pitch() -> Option<f32> {
    let [x, y, z] = camera_forward()?;
    let flat = x.hypot(y);
    (flat.is_finite() && flat.hypot(z) > 1e-3).then(|| z.atan2(flat))
}

fn turn_between(from: f32, to: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (to - from + PI).rem_euclid(TAU) - PI
}

struct Turn {
    heading: f32,
    pitch: Option<f32>,
    glide: bool,
    since: u64,
    last: u64,
}

const TURN_AFTER_US: u64 = 50_000;
const TURN_AGAIN_US: u64 = 16_000;
const TURN_LASTS_US: u64 = 1_500_000;

static TURN: Mutex<Option<Turn>> = Mutex::new(None);
static LOOK_FROM: Mutex<Option<(f32, Option<f32>)>> = Mutex::new(None);

/// Preserves current heading when leaving first person under native input.
pub(crate) fn keep_heading() {
    if let Some(heading) = camera_heading() {
        let now = now_us();
        *TURN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Turn {
            heading,
            pitch: None,
            glide: false,
            since: now,
            last: now,
        });
    }
}

/// Phone camera-peek key held (`true`) or released (`false`): glides back on release.
pub fn phone_look(on: bool) {
    let mut from = LOOK_FROM.lock().unwrap_or_else(|e| e.into_inner());
    match (on, from.is_some()) {
        (true, false) => {
            *from = camera_heading().map(|h| (h, camera_pitch()));
            let mut turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
            if turn.as_ref().is_some_and(|t| t.glide) {
                *turn = None;
            }
        }
        (false, true) => {
            if let Some((heading, pitch)) = from.take() {
                let now = now_us();
                *TURN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Turn {
                    heading,
                    pitch,
                    glide: true,
                    since: now,
                    last: now,
                });
            }
        }
        _ => {}
    }
}

/// Returns pending heading/pitch correction delta `(dh, dp)` for `mousehook`.
pub(crate) fn due_turn() -> Option<(f32, f32)> {
    let mut slot = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let turn = slot.as_mut()?;
    let now = now_us();
    if now.saturating_sub(turn.since) > TURN_LASTS_US {
        *slot = None;
        return None;
    }
    if !turn.glide && (now.saturating_sub(turn.since) < TURN_AFTER_US || now.saturating_sub(turn.last) < TURN_AGAIN_US) {
        return None;
    }
    let facing = camera_heading()?;
    let dh = turn_between(facing, turn.heading);
    let dp = match (turn.pitch, camera_pitch()) {
        (Some(target), Some(cur)) => target - cur,
        _ => 0.0,
    };
    if dh.abs() < 0.002 && dp.abs() < 0.002 {
        *slot = None;
        return None;
    }
    turn.last = now;
    let factor = if turn.glide { 0.22 } else { 1.0 };
    Some((dh * factor, dp * factor))
}
