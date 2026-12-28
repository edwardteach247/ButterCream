//! Two opt-in vehicle controls for mouse and keyboard, build 1.0.2.1 only
//! (RVAs live in `larp_titledb::rvadb::hle::vehicle`; the image's BLAKE3 hash is
//! checked, and the bytes of the one call hooked). Both are off by default:
//! the title then behaves as before.
//!
//! - Keyboard driving (`controls.ini` `keyboard_driving = 1`, or
//!   `LARP_KEYBOARD_DRIVING=1`): in the driver's seat of a car, boat or bike
//!   (not an aircraft), the move up / down keys (W / S) are the right / left
//!   triggers (gas / brake), Shift / Ctrl lean (left stick up / down), and
//!   the mouse's left / right buttons are the right / left shoulders.
//!   `gameinput::mouse` applies it; [`seat`] tells it where the player sits.
//! - No vehicle camera auto-center (`controls.ini` `vehicle_auto_center = 0`,
//!   or `LARP_VEHICLE_AUTO_CENTER=0`): the call to the follow camera's
//!   auto-center update is hooked; while the player is in a vehicle the
//!   camera is held where the player left it, its springs at rest.
//!
//! Ported (reduced) from Darner (`crates/darner-hle/src/mousehook.rs`,
//! GPL-3.0, TrustNo1; the same upstream as `crate::mousehook`): the seat read from the
//! title's entity / component state, and the auto-center bypass.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use larp_titledb::rvadb::{
    self,
    hle::vehicle::{
        AUTO_CENTER_CALL_SITE, AUTO_CENTER_UPDATE, CAM_CINEMATIC_ALT_DIRECTOR,
        CAM_CINEMATIC_DIRECTOR, CAM_DOMINANT_DIRECTOR, CAM_GAMEPLAY_DIRECTOR, ENTITY_POOL_PED,
        GAME_CLOCK, GLOBAL_COMP_REGISTRY, LOCAL_PLAYER, MENU_PAUSE, PED_COMP_MAP, PED_COMP_POOLS,
        PED_COMP_STRIDE, PED_POOL, SYS_PAUSE, UI_FRONTEND_ACTIVE, USER_PAUSE,
    },
};

use crate::modules::gameinput::mouse::{self, AutoCenterMode, ControlsMode};
use crate::modules::gameinput::{self, LastInput};

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// The follow camera's call to its auto-center update
/// (`AUTO_CENTER_CALL_SITE -> AUTO_CENTER_UPDATE`).
const AUTO_CENTER_CALL_OLD: [u8; 5] = [0xE8, 0x1A, 0x3A, 0x3A, 0x00];
/// `camInterface` camera director globals (`RVA 0x0571_5680`, `RVA 0x04e7_47b0`, `RVA 0x050e_a1c0`):
/// - `CAM_GAMEPLAY_DIRECTOR` (`0x099f_ece8`): `camGameplayDirector` (`0x3e9ed27f`)
/// - `CAM_CINEMATIC_DIRECTOR` (`0x098c_1470`): `camCinematicDirector` (`0xd9b9a56e`)
/// - `CAM_CINEMATIC_ALT_DIRECTOR` (`0x098c_1478`): secondary cinematic director (`0xfe7349f3`)
/// - `CAM_DOMINANT_DIRECTOR` (`0x098c_14e8`): `camInterface::ms_DominantRenderedDirector`
/// `camBaseDirector::m_RenderState` (`0=rendering, 1=in, 2=out, 3=not rendering`; `RVA 0x001a_1f1c`, `RVA 0x0200_96c3`).
const CAM_DIR_RENDER_STATE_OFF: u64 = 0x258;
const CAM_DIR_PAUSED_OFF: u64 = 0x25e;
/// In `auto` mode, hold the vehicle camera free for 1.5 s after mouse motion,
/// then let the title smoothly auto-center behind the vehicle (classic PC vehicle camera feel).
const AUTO_CENTER_IDLE_DELAY_US: u64 = 1_500_000;

const ENTITY_TYPE_VEHICLE: u8 = 2;
const ENTITY_TYPE_PED: u8 = 3;
const INVALID_HANDLE_IDX: u32 = 0x0001_ffff;
/// The vehicle's model info (`[veh + 0x20]`): `(u8 [+0x99] & 7) == 5` is a
/// vehicle's; `u32 [+0x1dc]` its type (`0=car, 1=plane, 2=quad, 5=heli,
/// 6=blimp, 7=bike, 8=bicycle, 9..=11=boat, 12..=13=train`).
const MODEL_TYPE_MASK: u8 = 0x07;
const MODEL_TYPE_VEHICLE: u8 = 5;
const VEH_MODEL_TYPE_OFF: u64 = 0x1dc;
const VEH_TYPE_AIRCRAFT_MASK: u32 = 0x62;
const VEH_TYPE_BIKE_MASK: u32 = (1 << 2) | (1 << 7) | (1 << 8);
const VEH_TYPE_BOAT_MASK: u32 = 0x0e00;
const PED_COMP_VEH_ALT: usize = 0x46;
const PED_COMP_VEHICLE: usize = 0x47;
const PED_COMP_WEAPON: usize = 0x4b;
const PED_WEAPON_HASH_OFF: u64 = 0x1714;
const WEAPON_UNARMED_HASH: u32 = 0xa271_9263;
const PED_IN_VEHICLE_BIT: u32 = 0x20;
const GLOBAL_COMP_REG_STRIDE: usize = 0x238;
const VEH_SEAT_COMP_SLOT_OFF: usize = 0x77;
/// `CEntity` forward vector (`float4` at `+0x50`) and packed position (`+0x70`).
const ENTITY_FORWARD_OFF: usize = 0x50;
const ENTITY_POSITION_OFF: usize = 0x70;
const ENTITY_POSITION_CELL: f32 = 32.0;
const CLOCK_HOUR_OFF: usize = 0x10;
const CLOCK_MINUTE_OFF: usize = 0x14;

/// The image, once it is known to be build 1.0.2.1 and a feature is on (0: off).
static BASE: AtomicUsize = AtomicUsize::new(0);
static AC_HOOKED: AtomicBool = AtomicBool::new(false);
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
static AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
static LAST_MOUSE_MOVE_US: AtomicU64 = AtomicU64::new(0);
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

/// Records live mouse motion for `vehicle_auto_center = auto` (1.5 s hold).
pub fn note_mouse_motion() {
    if AC_HOOKED.load(Ordering::Relaxed)
        && AUTO_CENTER_MODE.load(Ordering::Relaxed) == AutoCenterMode::Auto as u8
    {
        LAST_MOUSE_MOVE_US.store(now_us(), Ordering::Relaxed);
    }
}

/// Whether the vehicle camera auto-center call hook is installed (`F8` cycling available).
pub fn auto_center_hook_active() -> bool {
    AC_HOOKED.load(Ordering::Relaxed)
}

/// Optional smooth keyboard vehicle throttle/brake ramp (`LARP_KB_THROTTLE_RAMP`,
/// default off for instant digital response; `"1"|"on"|"true"|"yes"|"smooth"` -> `160 ms`,
/// or explicit ms clamped to `30..=800`).
const DEFAULT_KB_THROTTLE_RAMP_MS: f32 = 160.0;
const MIN_KB_THROTTLE_RAMP_MS: f32 = 30.0;
const MAX_KB_THROTTLE_RAMP_MS: f32 = 800.0;
const THROTTLE_RELEASE_SCALE: f32 = 0.35;
const THROTTLE_GAP_RESET_US: u64 = 250_000;
const THROTTLE_FIRST_TICK_S: f32 = 0.008;
const THROTTLE_REST: f32 = 0.01;
static KB_THROTTLE_RAMP_BITS: AtomicU32 = AtomicU32::new(u32::MAX);

/// Parses `LARP_KB_THROTTLE_RAMP` into an optional ramp duration in ms.
pub fn parse_kb_throttle_ramp_ms(raw: &str) -> Option<f32> {
    let trimmed = raw.trim().to_ascii_lowercase();
    let trimmed = trimmed.strip_suffix("ms").unwrap_or(&trimmed).trim();
    match trimmed {
        "" | "0" | "off" | "false" | "no" => None,
        "1" | "on" | "true" | "yes" | "smooth" => Some(DEFAULT_KB_THROTTLE_RAMP_MS),
        other => other
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.clamp(MIN_KB_THROTTLE_RAMP_MS, MAX_KB_THROTTLE_RAMP_MS)),
    }
}

/// Active keyboard vehicle throttle ramp duration in ms (`None` = instant digital 0/1).
pub fn kb_throttle_ramp_ms() -> Option<f32> {
    let raw = KB_THROTTLE_RAMP_BITS.load(Ordering::Relaxed);
    if raw == u32::MAX {
        let parsed = std::env::var("LARP_KB_THROTTLE_RAMP")
            .ok()
            .and_then(|v| parse_kb_throttle_ramp_ms(&v));
        set_kb_throttle_ramp_ms(parsed);
        return parsed;
    }
    (raw != 0).then(|| f32::from_bits(raw))
}

/// Updates the keyboard vehicle throttle ramp duration at runtime (`None` = off).
pub fn set_kb_throttle_ramp_ms(ms: Option<f32>) {
    let bits = ms
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0, |v| v.clamp(MIN_KB_THROTTLE_RAMP_MS, MAX_KB_THROTTLE_RAMP_MS).to_bits());
    KB_THROTTLE_RAMP_BITS.store(bits, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ThrottleRampState {
    value: f32,
    last_us: u64,
}

impl ThrottleRampState {
    pub const fn default_const() -> Self {
        Self {
            value: 0.0,
            last_us: 0,
        }
    }
}

/// Advances a smooth keyboard throttle or brake pedal toward `target` (`0.0..=1.0`).
pub fn step_kb_throttle_ramp(
    state: &mut ThrottleRampState,
    target: f32,
    now_us: u64,
    ramp_ms: f32,
) -> f32 {
    let target = target.clamp(0.0, 1.0);
    let dt_s = if state.last_us == 0 || now_us < state.last_us {
        THROTTLE_FIRST_TICK_S
    } else {
        let gap = now_us - state.last_us;
        if gap > THROTTLE_GAP_RESET_US {
            state.value = 0.0;
            THROTTLE_FIRST_TICK_S
        } else {
            (gap as f32) * 1e-6
        }
    };
    state.last_us = now_us;
    let base_s = ramp_ms.clamp(MIN_KB_THROTTLE_RAMP_MS, MAX_KB_THROTTLE_RAMP_MS) * 1e-3;
    let step_s = if target < state.value {
        base_s * THROTTLE_RELEASE_SCALE
    } else {
        base_s
    };
    let max_delta = (dt_s / step_s).max(0.0);
    if target > state.value {
        state.value = (state.value + max_delta).min(target);
    } else {
        state.value = (state.value - max_delta).max(target);
    }
    if target == 0.0 && state.value < THROTTLE_REST {
        state.value = 0.0;
    }
    state.value
}

/// Whether the vehicle camera is currently driven by keyboard/mouse rather
/// than a gamepad (`02-larpcity 27ca307b2`).
fn keyboard_or_mouse_controls(controls: ControlsMode, camera: LastInput) -> bool {
    controls != ControlsMode::Pad && matches!(camera, LastInput::None | LastInput::KeyboardMouse)
}

fn should_bypass_auto_center_at(
    mode: AutoCenterMode,
    last_move_us: u64,
    now: u64,
    controls: ControlsMode,
    camera: LastInput,
) -> bool {
    if !keyboard_or_mouse_controls(controls, camera) {
        return false;
    }
    match mode {
        AutoCenterMode::Off => true,
        AutoCenterMode::On => false,
        AutoCenterMode::Auto => {
            last_move_us != 0 && now.saturating_sub(last_move_us) < AUTO_CENTER_IDLE_DELAY_US
        }
    }
}

fn should_bypass_auto_center() -> bool {
    let mode = AutoCenterMode::from_u8(AUTO_CENTER_MODE.load(Ordering::Relaxed));
    should_bypass_auto_center_at(
        mode,
        LAST_MOUSE_MOVE_US.load(Ordering::Relaxed),
        now_us(),
        mouse::controls_mode(),
        gameinput::camera_input(),
    )
}

/// Returns the elapsed auto-center settle time (in seconds) right after the mouse-look idle
/// delay expires, strictly for KBM driving under `AutoCenterMode::Auto` / `On` (`Q-0.7`).
/// Returns `None` on pad input, while bypassed, or after the `1.10 s` settle window.
fn hurry_settle_elapsed_secs(
    mode: AutoCenterMode,
    last_move_us: u64,
    now: u64,
    controls: ControlsMode,
    camera: LastInput,
) -> Option<f32> {
    if mode == AutoCenterMode::Off
        || last_move_us == 0
        || !keyboard_or_mouse_controls(controls, camera)
    {
        return None;
    }
    let dt_us = now.saturating_sub(last_move_us);
    if dt_us < AUTO_CENTER_IDLE_DELAY_US {
        return None;
    }
    let elapsed_secs = dt_us.saturating_sub(AUTO_CENTER_IDLE_DELAY_US) as f32 / 1_000_000.0;
    (elapsed_secs < 1.10).then_some(elapsed_secs)
}

/// Scales a forward-advancing auto-center settle timer delta by `hurry_auto_center_scale()`.
/// Clean-room bounded: never modifies NaN/Inf, never reverses or stalls a countdown, and caps
/// per-step acceleration cleanly to avoid overshoot.
fn advance_settle_timer(before: f32, after: f32, elapsed_secs: f32) -> f32 {
    if !before.is_finite() || !after.is_finite() || after <= before {
        return after;
    }
    let scale = hurry_auto_center_scale(elapsed_secs);
    if scale <= 1.0 {
        return after;
    }
    let dt = (after - before).min(0.25);
    before + dt * scale
}

/// Clean-room faster vehicle camera auto-center spring settle factors (`hurry_auto_center`, `Q-0.7` / `W22E-4`).
/// Applies a crisp 3-stage settle schedule after the mouse-look idle delay expires.
pub const FAST_TIMES: [f32; 3] = [2.4, 1.8, 1.25];

/// Returns the clean-room `FAST_TIMES` multiplier for an elapsed settle time in seconds.
pub fn hurry_auto_center_scale(elapsed_secs: f32) -> f32 {
    if !elapsed_secs.is_finite() || elapsed_secs <= 0.0 {
        return FAST_TIMES[0];
    }
    if elapsed_secs < 0.25 {
        FAST_TIMES[0]
    } else if elapsed_secs < 0.60 {
        FAST_TIMES[1]
    } else if elapsed_secs < 1.10 {
        FAST_TIMES[2]
    } else {
        1.0
    }
}

/// Updates the live vehicle camera auto-center mode (used by `F10 -> Controls`).
pub fn set_auto_center_mode(mode: AutoCenterMode) {
    AUTO_CENTER_MODE.store(mode as u8, Ordering::Release);
}

/// Cycles vehicle camera auto-center mode live (`F8`: `auto -> off -> on -> auto`)
/// and persists the chosen mode to `controls.ini` outside unit tests (`Q-0.7`).
pub fn cycle_auto_center() -> AutoCenterMode {
    let mut cur = AUTO_CENTER_MODE.load(Ordering::Acquire);
    let next = loop {
        let next_mode = match AutoCenterMode::from_u8(cur) {
            AutoCenterMode::Auto => AutoCenterMode::Off,
            AutoCenterMode::Off => AutoCenterMode::On,
            AutoCenterMode::On => AutoCenterMode::Auto,
        };
        match AUTO_CENTER_MODE.compare_exchange_weak(
            cur,
            next_mode as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break next_mode,
            Err(observed) => cur = observed,
        }
    };
    #[cfg(not(test))]
    {
        let raw = match next {
            AutoCenterMode::On => "1",
            AutoCenterMode::Auto => "auto",
            AutoCenterMode::Off => "0",
        };
        if let Err(e) = crate::settings::extra::persist_controls_value("vehicle_auto_center", raw) {
            tracing::debug!(error = %e, "vehicle controls: failed to persist F8 auto-center mode");
        }
    }
    tracing::info!(
        mode = next.as_str(),
        "vehicle controls: camera auto-center cycled (F8)"
    );
    next
}

/// Where the local player sits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Seat {
    #[default]
    None,
    Driver,
    BikeDriver,
    BoatDriver,
    AircraftPilot,
    Passenger,
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

fn ptr_ok_u16(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 1) == 0
}

/// Keyboard driving is on (and the build known).
pub fn keyboard_driving() -> bool {
    KEYBOARD_DRIVING.load(Ordering::Relaxed)
}

/// Turns on what `controls.ini` / the environment ask for, if the image is
/// build 1.0.2.1 (`blake3_hex`).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    let driving = mouse::keyboard_driving_wanted();
    let ac_mode = mouse::vehicle_auto_center_mode();
    let hook_auto_center = ac_mode != AutoCenterMode::On || crate::mousehook::active();
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        if driving || hook_auto_center {
            tracing::warn!(
                "vehicle controls: not for this build, keyboard driving and the auto-center switch stay off"
            );
        }
        return;
    }
    BASE.store(base, Ordering::Release);
    larp_gpu::overlay::perf::set_world_reader(world_telemetry);
    AUTO_CENTER_MODE.store(ac_mode as u8, Ordering::Release);
    if !driving && !hook_auto_center {
        return;
    }
    if driving {
        KEYBOARD_DRIVING.store(true, Ordering::Relaxed);
        tracing::info!(
            "vehicle controls: keyboard driving on (W / S are gas / brake at the wheel)"
        );
    }
    if hook_auto_center {
        // SAFETY: the caller's promise.
        unsafe { install_auto_center(base, ac_mode) };
    }
}

/// # Safety
/// As [`install`].
unsafe fn install_auto_center(base: usize, mode: AutoCenterMode) {
    // SAFETY: the caller's promise; `call_site` checks the exact 5-byte call
    // encoding before it writes anything, and `BASE` is already stored.
    match unsafe {
        larp_loader::call_site(
            base + AUTO_CENTER_CALL_SITE,
            &AUTO_CENTER_CALL_OLD,
            ac_wrapper as *const () as usize,
        )
    } {
        Ok(()) => {
            AC_HOOKED.store(true, Ordering::Release);
            tracing::info!(
                mode = mode.as_str(),
                "vehicle controls: camera auto-center hook installed (F8 cycles auto/off/on)"
            );
        }
        Err(e) => {
            tracing::warn!(error = %e, "vehicle controls: auto-center call not hooked, the title's auto-center stays")
        }
    }
}

/// Direct Win64 call-site wrapper for the auto-center update
/// (`AUTO_CENTER_CALL_SITE -> AUTO_CENTER_UPDATE`): verified 2-GPR ABI
/// `(rcx = auto_center, dl = flag)` with no `r8`/`r9`/`xmm0..xmm5`/stack args;
/// returns `u64` to preserve `rax` and keeps balanced `CALL`/`RET` (zero Zen 4 RSB poisoning).
unsafe extern "win64" fn ac_wrapper(ac: u64, flag: u64) -> u64 {
    let saved = std::panic::catch_unwind(|| auto_center_state(ac, flag))
        .ok()
        .flatten();
    let hurry = if saved.is_none() && (flag & 0xff) == 0 && seat() != Seat::None && ptr_ok(ac) {
        let mode = AutoCenterMode::from_u8(AUTO_CENTER_MODE.load(Ordering::Relaxed));
        hurry_settle_elapsed_secs(
            mode,
            LAST_MOUSE_MOVE_US.load(Ordering::Relaxed),
            now_us(),
            mouse::controls_mode(),
            gameinput::camera_input(),
        )
        .map(|elapsed| {
            // SAFETY: `ac` passed `ptr_ok`; `+0x178` is the auto-center settle timer (`hold`).
            let before = unsafe { ((ac + 0x178) as *const f32).read_unaligned() };
            (elapsed, before)
        })
    } else {
        None
    };
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: verified target `AUTO_CENTER_UPDATE` with matching 2-GPR Win64 ABI.
    let orig: unsafe extern "win64" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(rvadb::resolve_rva(base, AUTO_CENTER_UPDATE)) };
    let ret = unsafe { orig(ac, flag) };
    if let Some((h, p)) = saved {
        let _ = std::panic::catch_unwind(|| {
            // SAFETY: `ac` was checked in `auto_center_state` for this call.
            unsafe { hold(ac, h, p) };
        });
    } else if let Some((elapsed, before)) = hurry {
        // SAFETY: `ac` passed `ptr_ok` above; scale only a finite forward-advancing settle step.
        unsafe {
            let slot = (ac + 0x178) as *mut f32;
            let after = slot.read_unaligned();
            let next = advance_settle_timer(before, after, elapsed);
            if next != after {
                slot.write_unaligned(next);
            }
        }
    }
    ret
}

/// The heading / pitch the auto-center at `ac` follows, when its update is
/// to be bypassed (flag 0, the player in a vehicle).
fn auto_center_state(ac: u64, flag: u64) -> Option<(f32, f32)> {
    if !should_bypass_auto_center() || (flag & 0xff) != 0 || !ptr_ok(ac) || seat() == Seat::None {
        return None;
    }
    // SAFETY: `ac + 0xd8` / `ac + 0xe0` hold pointers to the current heading
    // and pitch (the auto-center's layout in 1.0.2.1), each checked.
    let (h, p) = unsafe {
        let h_ptr = ((ac + 0xd8) as *const u64).read_unaligned();
        let p_ptr = ((ac + 0xe0) as *const u64).read_unaligned();
        if !ptr_ok(h_ptr) || !ptr_ok(p_ptr) {
            return None;
        }
        (
            (h_ptr as *const f32).read_unaligned(),
            (p_ptr as *const f32).read_unaligned(),
        )
    };
    (h.is_finite() && p.is_finite()).then_some((h, p))
}

/// A damped spring (0x1c bytes) at rest at `val`.
///
/// # Safety
/// `spring` is one.
unsafe fn reset_spring(spring: *mut u8, val: f32) {
    // SAFETY: the caller's.
    unsafe {
        spring.cast::<f32>().write_unaligned(val);
        spring.add(0x04).cast::<f32>().write_unaligned(0.0);
        spring.add(0x10).cast::<f32>().write_unaligned(val);
        spring.add(0x18).cast::<f32>().write_unaligned(1.0);
    }
}

/// The auto-center's outputs held at `(h, p)`, its springs at rest.
///
/// # Safety
/// `ac` is the live auto-center whose update just returned.
unsafe fn hold(ac: u64, h: f32, p: f32) {
    let out = [h, p, 0.0f32, 0.0f32];
    // SAFETY: the caller's; the output pointer is checked before use.
    unsafe {
        let out_ptr = ((ac + 0xe8) as *const u64).read_unaligned();
        if ptr_ok(out_ptr) {
            (out_ptr as *mut [f32; 4]).write_unaligned(out);
        }
        let a = ac as *mut u8;
        a.add(0xf0).cast::<[f32; 4]>().write_unaligned(out);
        reset_spring(a.add(0x48), 0.0);
        reset_spring(a.add(0x64), 0.0);
        reset_spring(a.add(0x80), h);
        reset_spring(a.add(0x9c), p);
        a.add(0x178).cast::<f32>().write_unaligned(0.0);
    }
}

/// The title is in play: no front end, pause or map, and a local player.
fn in_play(base: usize) -> bool {
    if crate::mapmouse::is_map_active() {
        return false;
    }
    // SAFETY: `.data` globals of the 1.0.2.1 image.
    unsafe {
        *((base + UI_FRONTEND_ACTIVE) as *const u8) == 0
            && *((base + USER_PAUSE) as *const u8) == 0
            && *((base + MENU_PAUSE) as *const u8) == 0
            && *((base + SYS_PAUSE) as *const u8) == 0
            && ((base + LOCAL_PLAYER) as *const u64).read_unaligned() != 0
    }
}

/// Lets [`seat`], [`playing`] and [`is_cinematic_camera_active`] read the
/// image at `base` for a reader that is not one of this module's options
/// (`crate::fov`).
///
/// # Safety
/// `base` is the mapped build 1.0.2.1 image.
pub unsafe fn know_image(base: usize) {
    BASE.store(base, Ordering::Release);
    larp_gpu::overlay::perf::set_world_reader(world_telemetry);
}

/// Returns the mapped build 1.0.2.1 base address, or `0` if unknown.
pub(crate) fn image_base() -> usize {
    BASE.load(Ordering::Acquire)
}

/// The title is in play: no front end, pause or map.
pub fn playing() -> bool {
    let base = BASE.load(Ordering::Acquire);
    base != 0 && in_play(base)
}

/// The vehicle the local player was last seen driving (`0` = none), and the
/// ped entity that drove it (`W11A++-16`, `62-linkoarts`). The seat manager's
/// driver ref can flicker for a frame while the player is still at the wheel;
/// requiring both `(veh, ped)` to match keeps driver controls rock-steady while
/// still dropping immediately on character swap (`Jason <-> Lucia`) or exit.
static DRIVER_OF: AtomicU64 = AtomicU64::new(0);
static DRIVER_PED: AtomicU64 = AtomicU64::new(0);

fn resolve_seat_with_persistence(
    veh: Option<u64>,
    ped: u64,
    driver: bool,
    model_type: Option<u32>,
    driver_of: &AtomicU64,
    driver_ped: &AtomicU64,
) -> Seat {
    let Some(veh) = veh else {
        driver_of.store(0, Ordering::Relaxed);
        driver_ped.store(0, Ordering::Relaxed);
        return Seat::None;
    };
    if driver {
        driver_of.store(veh, Ordering::Relaxed);
        driver_ped.store(ped, Ordering::Relaxed);
        classify_driver_seat(model_type)
    } else if driver_of.load(Ordering::Relaxed) == veh && driver_ped.load(Ordering::Relaxed) == ped {
        classify_driver_seat(model_type)
    } else {
        Seat::Passenger
    }
}

/// The `eVehicleType` of what the player drives; `None` as a passenger or on foot.
pub(crate) fn driven_type() -> Option<u32> {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !in_play(base) {
        return None;
    }
    // SAFETY: pointer-checked 1.0.2.1 local player & vehicle entity state.
    unsafe {
        let player = ((base + LOCAL_PLAYER) as *const u64).read_unaligned();
        if !ptr_ok(player) {
            return None;
        }
        let handle = ((player + 0x9c) as *const u32).read_unaligned();
        let veh = vehicle_ped_is_in(base, player, handle)?;
        if !is_driver_of(base, veh, player) {
            return None;
        }
        vehicle_model_type(veh)
    }
}

/// Where the local player sits: none on foot, out of play, or when neither
/// feature nor another reader ([`know_image`]) is on.
pub fn seat() -> Seat {
    static LAST: AtomicU8 = AtomicU8::new(0);
    let base = BASE.load(Ordering::Acquire);
    let seat = if base == 0 || !in_play(base) {
        DRIVER_OF.store(0, Ordering::Relaxed);
        DRIVER_PED.store(0, Ordering::Relaxed);
        Seat::None
    } else {
        // SAFETY: the 1.0.2.1 image's local player, then its entity state,
        // each pointer checked before it is read through.
        unsafe {
            let player = ((base + LOCAL_PLAYER) as *const u64).read_unaligned();
            if !ptr_ok(player) {
                DRIVER_OF.store(0, Ordering::Relaxed);
                DRIVER_PED.store(0, Ordering::Relaxed);
                Seat::None
            } else {
                let handle = ((player + 0x9c) as *const u32).read_unaligned();
                let veh = vehicle_ped_is_in(base, player, handle);
                let driver = veh.is_some_and(|v| is_driver_of(base, v, player));
                let model_type = veh.and_then(|v| vehicle_model_type(v));
                resolve_seat_with_persistence(
                    veh,
                    player,
                    driver,
                    model_type,
                    &DRIVER_OF,
                    &DRIVER_PED,
                )
            }
        }
    };
    let code = seat as u8;
    if LAST.swap(code, Ordering::Relaxed) != code {
        tracing::debug!(?seat, "vehicle controls: seat changed");
    }
    seat
}

unsafe fn director_rendering(dir: u64, dominant: u64) -> bool {
    if !ptr_ok(dir) {
        return false;
    }
    if dir == dominant {
        return true;
    }
    // SAFETY: `dir` is a pointer-checked `camBaseDirector*` from `.data`; `+0x258` is
    // `m_RenderState` (`< 3` = rendering / blending) and `+0x25e` is `m_Paused` (`RVA 0x0200_96c3`).
    unsafe {
        let render_state = ((dir + CAM_DIR_RENDER_STATE_OFF) as *const u32).read_unaligned();
        let paused = ((dir + CAM_DIR_PAUSED_OFF) as *const u8).read();
        paused == 0 && render_state < 3
    }
}

unsafe fn cinematic_camera_active_in(base: usize) -> (bool, &'static str) {
    // SAFETY: caller guarantees `base` points to the validated v1.0.2.1 image
    // (or a test arena covering all director pointer slots).
    unsafe {
        let dominant = ((base + CAM_DOMINANT_DIRECTOR) as *const u64).read_unaligned();
        let gameplay = ((base + CAM_GAMEPLAY_DIRECTOR) as *const u64).read_unaligned();
        let cin_a = ((base + CAM_CINEMATIC_DIRECTOR) as *const u64).read_unaligned();
        let cin_b = ((base + CAM_CINEMATIC_ALT_DIRECTOR) as *const u64).read_unaligned();
        if director_rendering(cin_a, dominant) {
            (true, "cinematic_1470")
        } else if director_rendering(cin_b, dominant) {
            (true, "cinematic_1478")
        } else if ptr_ok(dominant) && ptr_ok(gameplay) && dominant != gameplay {
            (true, "non_gameplay")
        } else {
            (false, "gameplay")
        }
    }
}

/// Returns `true` when the v1.0.2.1 game's Cinematic Camera (or another non-gameplay camera
/// director) is rendering (`RVA 0x04e7_47b0`, `RVA 0x0200_96c3`, `RVA 0x0123_ede3`).
pub fn is_cinematic_camera_active() -> bool {
    static LAST: AtomicBool = AtomicBool::new(false);
    let base = BASE.load(Ordering::Acquire);
    let (active, director) = if base == 0 || !in_play(base) {
        (false, "inactive")
    } else {
        // SAFETY: `BASE` is set only for build 1.0.2.1; all director globals lie in `.data`.
        unsafe { cinematic_camera_active_in(base) }
    };
    if LAST.swap(active, Ordering::Relaxed) != active {
        tracing::debug!(cinematic = active, director, "vehicle controls: cinematic camera changed");
    }
    active
}

/// Returns `true` only when one of the dedicated `camCinematicDirector`
/// instances (`0x098c_1470` or `0x098c_1478`) is actively rendering, excluding
/// other non-gameplay scripted/minigame directors (`57-larp-more-better` PR #25 `e747ec0`).
pub fn is_true_cinematic_camera_active() -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !in_play(base) {
        return false;
    }
    // SAFETY: `BASE` is set only for build 1.0.2.1; director globals lie in `.data`.
    unsafe {
        let dominant = ((base + CAM_DOMINANT_DIRECTOR) as *const u64).read_unaligned();
        let cin_a = ((base + CAM_CINEMATIC_DIRECTOR) as *const u64).read_unaligned();
        let cin_b = ((base + CAM_CINEMATIC_ALT_DIRECTOR) as *const u64).read_unaligned();
        director_rendering(cin_a, dominant) || director_rendering(cin_b, dominant)
    }
}

/// # Safety
/// `map` and `pools` may be any values.
unsafe fn ecs_slot_ptr_with_size(
    ent_idx: usize,
    stride: usize,
    map: u64,
    pools: u64,
    comp_id: usize,
) -> Option<(u64, u64)> {
    if ent_idx == INVALID_HANDLE_IDX as usize
        || !(1..=512).contains(&stride)
        || comp_id >= stride
        || !ptr_ok_u16(map)
        || !ptr_ok(pools)
    {
        return None;
    }
    // SAFETY: pointer-shaped tables, the component below the stride.
    unsafe {
        let slot = (map as *const u16)
            .add(ent_idx * stride + comp_id)
            .read_unaligned();
        if slot == 0xffff {
            return None;
        }
        let pool_base = ((pools + (comp_id * 16) as u64) as *const u64).read_unaligned();
        let elem_size = ((pools + (comp_id * 16 + 8) as u64) as *const u64).read_unaligned();
        if !ptr_ok(pool_base) || !(1..=0x4_0000).contains(&elem_size) {
            return None;
        }
        let comp = pool_base.checked_add(u64::from(slot).checked_mul(elem_size)?)?;
        ptr_ok(comp).then_some((comp, elem_size))
    }
}

/// # Safety
/// `map` and `pools` may be any values.
unsafe fn ecs_slot_ptr(
    ent_idx: usize,
    stride: usize,
    map: u64,
    pools: u64,
    comp_id: usize,
) -> Option<u64> {
    // SAFETY: forwarded to `ecs_slot_ptr_with_size`.
    unsafe { ecs_slot_ptr_with_size(ent_idx, stride, map, pools, comp_id).map(|(ptr, _)| ptr) }
}

/// # Safety
/// `base` is the 1.0.2.1 image.
unsafe fn ped_comp_with_size(base: usize, ped_handle: u32, comp_id: usize) -> Option<(u64, u64)> {
    if (ped_handle & 0x003e_0000) != 0x0006_0000 {
        return None;
    }
    // SAFETY: `.data` globals of the image.
    unsafe {
        let stride = ((base + PED_COMP_STRIDE) as *const u32).read_unaligned() as usize;
        let map = ((base + PED_COMP_MAP) as *const u64).read_unaligned();
        let pools = ((base + PED_COMP_POOLS) as *const u64).read_unaligned();
        ecs_slot_ptr_with_size(
            (ped_handle & INVALID_HANDLE_IDX) as usize,
            stride,
            map,
            pools,
            comp_id,
        )
    }
}

/// # Safety
/// `base` is the 1.0.2.1 image.
unsafe fn ped_comp(base: usize, ped_handle: u32, comp_id: usize) -> Option<u64> {
    // SAFETY: forwarded to `ped_comp_with_size`.
    unsafe { ped_comp_with_size(base, ped_handle, comp_id).map(|(ptr, _)| ptr) }
}

/// # Safety
/// `base` is the 1.0.2.1 image.
unsafe fn ped_from_pool_ref(base: usize, ped_ref: u32) -> Option<u64> {
    let idx = ped_ref & INVALID_HANDLE_IDX;
    if idx == INVALID_HANDLE_IDX {
        return None;
    }
    // SAFETY: the ped pool (a `.data` global), its fields pointer-checked.
    unsafe {
        let mut pool = ((base + PED_POOL) as *const u64).read_unaligned();
        if !ptr_ok(pool) {
            pool = ((base + ENTITY_POOL_PED) as *const u64).read_unaligned();
        }
        if !ptr_ok(pool) {
            return None;
        }
        let storage = (pool as *const u64).read_unaligned();
        let elem_size = u64::from(((pool + 0x08) as *const u32).read_unaligned());
        let flags_ptr = ((pool + 0x28) as *const u64).read_unaligned();
        let occ_mask = ((pool + 0x30) as *const u32).read_unaligned();
        if !ptr_ok(storage)
            || !ptr_ok(flags_ptr)
            || occ_mask == 0
            || !(1..=0x4_0000).contains(&elem_size)
        {
            return None;
        }
        let flag = ((flags_ptr + u64::from(idx) * 4) as *const u32).read_unaligned();
        if (flag & occ_mask) != occ_mask || (flag & 0x07fe_0000) != (ped_ref & 0xfffe_0000) {
            return None;
        }
        let ped = storage.checked_add(u64::from(idx).checked_mul(elem_size)?)?;
        (ptr_ok(ped) && ((ped + 0x30) as *const u8).read() == ENTITY_TYPE_PED).then_some(ped)
    }
}

/// # Safety
/// `base` is the 1.0.2.1 image; `player` a checked pointer.
unsafe fn vehicle_ped_is_in(base: usize, player: u64, ped_handle: u32) -> Option<u64> {
    // SAFETY: the player checked a ped, then its vehicle components.
    unsafe {
        if ((player + 0x30) as *const u8).read() != ENTITY_TYPE_PED {
            return None;
        }
        if let Some(comp) = ped_comp(base, ped_handle, PED_COMP_VEHICLE) {
            let flags = ((comp + 0x10) as *const u32).read_unaligned();
            let veh = ((comp + 0x898) as *const u64).read_unaligned();
            if flags & PED_IN_VEHICLE_BIT != 0
                && ptr_ok(veh)
                && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE
            {
                return Some(veh);
            }
        }
        if let Some(comp) = ped_comp(base, ped_handle, PED_COMP_VEH_ALT)
            && ((comp + 0xdb2) as *const u8).read() & 1 != 0
        {
            let veh = ((comp + 0xda0) as *const u64).read_unaligned();
            if ptr_ok(veh) && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE {
                return Some(veh);
            }
        }
        None
    }
}

/// # Safety
/// `base` is the 1.0.2.1 image.
unsafe fn veh_seat_comp(base: usize, veh_handle: u32) -> Option<u64> {
    if (veh_handle & 0x003e_0000) != 0x0004_0000 {
        return None;
    }
    let ent_idx = (veh_handle & INVALID_HANDLE_IDX) as usize;
    let type_idx = ((veh_handle >> 17) & 0x1f) as usize;
    // SAFETY: the registry, in the image's `.data` (32 entries).
    unsafe {
        let reg = base + GLOBAL_COMP_REGISTRY + type_idx * GLOBAL_COMP_REG_STRIDE;
        let stride = ((reg + 0x14) as *const u32).read_unaligned() as usize;
        let comp_slot = ((reg + VEH_SEAT_COMP_SLOT_OFF) as *const u8).read() as usize;
        if comp_slot == 0xff {
            return None;
        }
        let map = ((reg + 0x20) as *const u64).read_unaligned();
        let pools = ((reg + 0x30) as *const u64).read_unaligned();
        ecs_slot_ptr(ent_idx, stride, map, pools, comp_slot)
    }
}

/// # Safety
/// `base` is the 1.0.2.1 image; `veh` a checked vehicle.
unsafe fn is_driver_of(base: usize, veh: u64, player: u64) -> bool {
    // SAFETY: the vehicle's seat manager (`seat_comp + 0x40`) and its driver's ped.
    unsafe {
        let veh_handle = ((veh + 0x9c) as *const u32).read_unaligned();
        let Some(seat_comp) = veh_seat_comp(base, veh_handle) else {
            return false;
        };
        let seat_mgr = seat_comp + 0x40;
        let driver_seat = (seat_mgr as *const u8).read() as usize;
        if driver_seat > 0x0f {
            return false;
        }
        let ped_ref = ((seat_mgr + 0x44 + (driver_seat * 4) as u64) as *const u32).read_unaligned();
        ped_from_pool_ref(base, ped_ref) == Some(player)
    }
}

fn classify_driver_seat(veh_type: Option<u32>) -> Seat {
    match veh_type {
        Some(t) if t <= 31 && (VEH_TYPE_AIRCRAFT_MASK >> t) & 1 != 0 => Seat::AircraftPilot,
        Some(t) if t <= 31 && (VEH_TYPE_BOAT_MASK >> t) & 1 != 0 => Seat::BoatDriver,
        Some(t) if t <= 31 && (VEH_TYPE_BIKE_MASK >> t) & 1 != 0 => Seat::BikeDriver,
        _ => Seat::Driver,
    }
}

/// # Safety
/// `veh` may be any value.
unsafe fn vehicle_model_type(veh: u64) -> Option<u32> {
    let veh = veh & !0x0f;
    if !ptr_ok(veh) {
        return None;
    }
    // SAFETY: the vehicle's model info, pointer-checked.
    unsafe {
        let model_info = ((veh + 0x20) as *const u64).read_unaligned();
        if !ptr_ok(model_info)
            || ((model_info + 0x99) as *const u8).read() & MODEL_TYPE_MASK != MODEL_TYPE_VEHICLE
        {
            return None;
        }
        Some(((model_info + VEH_MODEL_TYPE_OFF) as *const u32).read_unaligned())
    }
}

/// # Safety
/// `base` must point to a validated build 1.0.2.1 image (or synthetic test arena
/// covering `.data` slots `LOCAL_PLAYER` and `PED_COMP_*`).
unsafe fn equipped_weapon_hash_in(base: usize) -> Option<u32> {
    // SAFETY: caller guarantees `base` has valid `.data` slots; all dereferenced
    // pointers pass `ptr_ok`, entity type, and `elem_size` bounds checks.
    unsafe {
        let player = ((base + LOCAL_PLAYER) as *const u64).read_unaligned();
        if !ptr_ok(player) || ((player + 0x30) as *const u8).read() != ENTITY_TYPE_PED {
            return None;
        }
        let ped_handle = ((player + 0x9c) as *const u32).read_unaligned();
        let (comp, elem_size) = ped_comp_with_size(base, ped_handle, PED_COMP_WEAPON)?;
        if elem_size < PED_WEAPON_HASH_OFF + 4 {
            return None;
        }
        Some(((comp + PED_WEAPON_HASH_OFF) as *const u32).read_unaligned())
    }
}

/// Returns the local player's currently equipped weapon hash from ECS component
/// `0x4b` (`+0x1714`), or `None` when out of play or on unsupported builds.
pub fn equipped_weapon_hash() -> Option<u32> {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !in_play(base) {
        return None;
    }
    // SAFETY: `BASE` is set only for build 1.0.2.1 and `in_play` verified active gameplay.
    unsafe { equipped_weapon_hash_in(base) }
}

/// The rifles whose scope has a zoom of its own, by name hash: the sniper
/// rifle, the heavy sniper and its Mk II, the marksman rifle and its Mk II,
/// and `0x26ce0483`, a scoped rifle of build 1.0.2.1 whose scope zooms
/// from 18 to under 9 degrees.
const SCOPED_RIFLES: [u32; 6] =
    [0x05fc_3c11, 0x0c47_2fe2, 0x0a91_4799, 0xc734_385a, 0x6a6c_02e0, 0x26ce_0483];

/// Whether `weapon` ([`equipped_weapon_hash`]) is one of [`SCOPED_RIFLES`].
pub fn is_scoped_rifle(weapon: u32) -> bool {
    SCOPED_RIFLES.contains(&weapon)
}

/// Returns `Some(true)` when the local player is unarmed (`WEAPON_UNARMED`),
/// `Some(false)` when holding a weapon, or `None` when unknown / out of play.
#[allow(dead_code)]
pub fn is_unarmed() -> Option<bool> {
    static LAST: AtomicU8 = AtomicU8::new(u8::MAX);
    let unarmed = equipped_weapon_hash().map(|h| h == WEAPON_UNARMED_HASH);
    let code = match unarmed {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    if LAST.swap(code, Ordering::Relaxed) != code {
        tracing::debug!(?unarmed, "vehicle controls: local player unarmed state changed");
    }
    unarmed
}

/// Reads the local player's world position, heading (degrees), and game clock
/// from build 1.0.2.1 memory when in-world (`None` on loading/title screens).
///
/// # Safety
/// `base` must point to the validated build 1.0.2.1 image (or test arena).
unsafe fn read_world_telemetry_in(
    base: usize,
) -> Option<larp_gpu::overlay::perf::WorldTelemetry> {
    if base == 0 {
        return None;
    }
    // SAFETY: `.data` globals of the 1.0.2.1 image, pointer-checked before dereferencing.
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0 {
            return None;
        }
        let player = ((base + LOCAL_PLAYER) as *const u64).read_unaligned();
        if !ptr_ok(player) || ((player + 0x30) as *const u8).read() != ENTITY_TYPE_PED {
            return None;
        }
        let pos_ptr = (player + ENTITY_POSITION_OFF as u64) as *const u8;
        let x_rem = pos_ptr.cast::<f32>().read_unaligned();
        let y_rem = pos_ptr.add(4).cast::<f32>().read_unaligned();
        let z = pos_ptr.add(8).cast::<f32>().read_unaligned();
        let cx = pos_ptr.add(12).cast::<i16>().read_unaligned();
        let cy = pos_ptr.add(14).cast::<i16>().read_unaligned();
        let x = x_rem + ENTITY_POSITION_CELL * f32::from(cx);
        let y = y_rem + ENTITY_POSITION_CELL * f32::from(cy);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return None;
        }
        let fwd_ptr = (player + ENTITY_FORWARD_OFF as u64) as *const u8;
        let fx = fwd_ptr.cast::<f32>().read_unaligned();
        let fy = fwd_ptr.add(4).cast::<f32>().read_unaligned();
        let heading_deg = if fx.is_finite() && fy.is_finite() && (fx != 0.0 || fy != 0.0) {
            (-fx).atan2(fy).to_degrees().rem_euclid(360.0)
        } else {
            0.0
        };
        let hour = ((base + GAME_CLOCK + CLOCK_HOUR_OFF) as *const u32).read_unaligned();
        let minute = ((base + GAME_CLOCK + CLOCK_MINUTE_OFF) as *const u32).read_unaligned();
        if hour >= 24 || minute >= 60 {
            return None;
        }
        Some(larp_gpu::overlay::perf::WorldTelemetry {
            x,
            y,
            z,
            heading_deg,
            hour,
            minute,
        })
    }
}

/// Current in-world coordinates, heading (degrees), and game time of day for Full F9.
pub fn world_telemetry() -> Option<larp_gpu::overlay::perf::WorldTelemetry> {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return None;
    }
    // SAFETY: `BASE` is set only for the validated build 1.0.2.1 image.
    unsafe { read_world_telemetry_in(base) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off + 8].copy_from_slice(&val.to_ne_bytes());
    }

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    }

    #[test]
    fn auto_center_mode_delays_for_1_5s_and_cycles() {
        let kbm = (ControlsMode::Auto, LastInput::KeyboardMouse);
        assert!(!should_bypass_auto_center_at(
            AutoCenterMode::On,
            100,
            200,
            kbm.0,
            kbm.1
        ));
        assert!(should_bypass_auto_center_at(
            AutoCenterMode::Off,
            0,
            10_000_000,
            kbm.0,
            kbm.1
        ));
        // Auto mode: no mouse motion yet -> allow centering.
        assert!(!should_bypass_auto_center_at(
            AutoCenterMode::Auto,
            0,
            500_000,
            kbm.0,
            kbm.1
        ));
        // Within 1.5 s of mouse motion -> hold camera free.
        assert!(should_bypass_auto_center_at(
            AutoCenterMode::Auto,
            1_000_000,
            2_499_999,
            kbm.0,
            kbm.1
        ));
        // At/after 1.5 s idle -> smoothly auto-center.
        assert!(!should_bypass_auto_center_at(
            AutoCenterMode::Auto,
            1_000_000,
            2_500_000,
            kbm.0,
            kbm.1
        ));
        AUTO_CENTER_MODE.store(AutoCenterMode::On as u8, Ordering::SeqCst);
        assert_eq!(cycle_auto_center(), AutoCenterMode::Auto);
        assert_eq!(cycle_auto_center(), AutoCenterMode::Off);
        assert_eq!(cycle_auto_center(), AutoCenterMode::On);
        assert_eq!(hurry_auto_center_scale(0.10), FAST_TIMES[0]);
        assert_eq!(hurry_auto_center_scale(0.40), FAST_TIMES[1]);
        assert_eq!(hurry_auto_center_scale(0.80), FAST_TIMES[2]);
        assert_eq!(hurry_auto_center_scale(1.50), 1.0);
        // Clean-room settle timer scaling (`Q-0.7`).
        let idle_done = 1_000_000 + AUTO_CENTER_IDLE_DELAY_US;
        assert_eq!(
            hurry_settle_elapsed_secs(AutoCenterMode::Auto, 1_000_000, idle_done - 1, kbm.0, kbm.1),
            None
        );
        assert_eq!(
            hurry_settle_elapsed_secs(AutoCenterMode::Off, 1_000_000, idle_done + 100_000, kbm.0, kbm.1),
            None
        );
        assert_eq!(
            hurry_settle_elapsed_secs(AutoCenterMode::Auto, 1_000_000, idle_done + 100_000, kbm.0, kbm.1),
            Some(0.1)
        );
        assert_eq!(
            hurry_settle_elapsed_secs(AutoCenterMode::Auto, 1_000_000, idle_done + 1_200_000, kbm.0, kbm.1),
            None
        );
        assert!((advance_settle_timer(1.0, 1.016, 0.10) - (1.0 + 0.016 * FAST_TIMES[0])).abs() < 1e-5);
        assert_eq!(advance_settle_timer(1.0, 0.9, 0.10), 0.9);
        assert_eq!(advance_settle_timer(1.0, 1.016, 1.50), 1.016);
    }

    #[test]
    fn auto_center_bypass_stays_off_for_controller_camera_and_pad_mode() {
        for mode in [AutoCenterMode::On, AutoCenterMode::Auto, AutoCenterMode::Off] {
            for pad in [LastInput::Pad, LastInput::PlayStationPad, LastInput::NintendoPad] {
                assert!(!should_bypass_auto_center_at(mode, 100, 200, ControlsMode::Auto, pad));
                assert!(!should_bypass_auto_center_at(mode, 100, 200, ControlsMode::Mnk, pad));
                assert!(!should_bypass_auto_center_at(mode, 100, 200, ControlsMode::Pad, pad));
            }
            assert!(!should_bypass_auto_center_at(
                mode,
                100,
                200,
                ControlsMode::Pad,
                LastInput::KeyboardMouse
            ));
        }
    }

    #[test]
    fn kb_throttle_ramp_parses_and_ramps_smoothly() {
        assert_eq!(parse_kb_throttle_ramp_ms(""), None);
        assert_eq!(parse_kb_throttle_ramp_ms("0"), None);
        assert_eq!(parse_kb_throttle_ramp_ms("off"), None);
        assert_eq!(parse_kb_throttle_ramp_ms("1"), Some(DEFAULT_KB_THROTTLE_RAMP_MS));
        assert_eq!(parse_kb_throttle_ramp_ms("smooth"), Some(DEFAULT_KB_THROTTLE_RAMP_MS));
        assert_eq!(parse_kb_throttle_ramp_ms("200ms"), Some(200.0));
        assert_eq!(parse_kb_throttle_ramp_ms("10"), Some(MIN_KB_THROTTLE_RAMP_MS));
        assert_eq!(parse_kb_throttle_ramp_ms("2000"), Some(MAX_KB_THROTTLE_RAMP_MS));

        let mut st = ThrottleRampState::default();
        let t1 = step_kb_throttle_ramp(&mut st, 1.0, 1_000_000, 160.0);
        assert!(t1 > 0.0 && t1 < 0.2, "t1={t1}");
        let t2 = step_kb_throttle_ramp(&mut st, 1.0, 1_080_000, 160.0);
        assert!(t2 > t1 && t2 < 1.0, "t2={t2}");
        let t3 = step_kb_throttle_ramp(&mut st, 1.0, 1_240_000, 160.0);
        assert!((t3 - 1.0).abs() < 1e-6, "t3={t3}");
        // Release is snappier than acceleration (`THROTTLE_RELEASE_SCALE = 0.35`).
        let r1 = step_kb_throttle_ramp(&mut st, 0.0, 1_260_000, 160.0);
        assert!(r1 < 0.7 && r1 > 0.0, "r1={r1}");
        let r2 = step_kb_throttle_ramp(&mut st, 0.0, 1_340_000, 160.0);
        assert_eq!(r2, 0.0);
        // Long gap resets cleanly.
        st.value = 0.9;
        let after_gap = step_kb_throttle_ramp(&mut st, 1.0, 2_000_000, 160.0);
        assert!(after_gap < 0.2, "after_gap={after_gap}");
    }

    #[test]
    fn cinematic_camera_active_matches_dominant_director_pointer() {
        let mut arena = vec![0u8; CAM_GAMEPLAY_DIRECTOR + 16];
        let base = arena.as_ptr() as usize;
        let mut cin_a = vec![0u64; 0x60];
        let mut cin_b = vec![0u64; 0x60];
        let gameplay = vec![0u64; 0x60];
        let other = vec![0u64; 0x60];
        let set_rs = |dir: &mut Vec<u64>, val: u32| {
            // SAFETY: `dir` holds 0x60 u64s (0x300 bytes), covering `+0x258`.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(dir.as_mut_ptr().cast::<u8>(), dir.len() * 8)
            };
            write_u32(bytes, CAM_DIR_RENDER_STATE_OFF as usize, val);
        };
        set_rs(&mut cin_a, 3);
        set_rs(&mut cin_b, 3);
        let cin_a_ptr = cin_a.as_ptr() as u64;
        let cin_b_ptr = cin_b.as_ptr() as u64;
        let game_ptr = gameplay.as_ptr() as u64;
        let other_ptr = other.as_ptr() as u64;
        unsafe {
            assert!(!cinematic_camera_active_in(base).0);
            write_u64(&mut arena, CAM_GAMEPLAY_DIRECTOR, game_ptr);
            write_u64(&mut arena, CAM_CINEMATIC_DIRECTOR, cin_a_ptr);
            write_u64(&mut arena, CAM_CINEMATIC_ALT_DIRECTOR, cin_b_ptr);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, game_ptr);
            assert!(!cinematic_camera_active_in(base).0);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, cin_a_ptr);
            assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1470"));
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, cin_b_ptr);
            assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1478"));
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, game_ptr);
            set_rs(&mut cin_b, 1);
            assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1478"));
            set_rs(&mut cin_b, 3);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, other_ptr);
            assert_eq!(cinematic_camera_active_in(base), (true, "non_gameplay"));
            write_u64(&mut arena, CAM_GAMEPLAY_DIRECTOR, 0);
            write_u64(&mut arena, CAM_CINEMATIC_DIRECTOR, 0x100);
            write_u64(&mut arena, CAM_CINEMATIC_ALT_DIRECTOR, 0x100);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, 0x100);
            assert!(!cinematic_camera_active_in(base).0);
        }
    }

    #[test]
    fn classify_driver_seat_separates_aircraft_boats_bikes_and_cars() {
        for air in [1, 5, 6] {
            assert_eq!(classify_driver_seat(Some(air)), Seat::AircraftPilot);
        }
        for boat in [9, 10, 11] {
            assert_eq!(classify_driver_seat(Some(boat)), Seat::BoatDriver);
        }
        for bike in [2, 7, 8] {
            assert_eq!(classify_driver_seat(Some(bike)), Seat::BikeDriver);
        }
        for land in [0, 12, 13] {
            assert_eq!(classify_driver_seat(Some(land)), Seat::Driver);
        }
        assert_eq!(classify_driver_seat(None), Seat::Driver);
        assert_eq!(classify_driver_seat(Some(99)), Seat::Driver);
    }

    #[test]
    fn scoped_rifles_are_the_named_weapons() {
        let joaat = |name: &str| {
            let mut h = 0u32;
            for c in name.bytes() {
                h = h.wrapping_add(u32::from(c.to_ascii_lowercase()));
                h = h.wrapping_add(h << 10);
                h ^= h >> 6;
            }
            h = h.wrapping_add(h << 3);
            h ^= h >> 11;
            h.wrapping_add(h << 15)
        };
        for name in [
            "WEAPON_SNIPERRIFLE",
            "WEAPON_HEAVYSNIPER",
            "WEAPON_HEAVYSNIPER_MK2",
            "WEAPON_MARKSMANRIFLE",
            "WEAPON_MARKSMANRIFLE_MK2",
        ] {
            assert!(is_scoped_rifle(joaat(name)), "{name}");
        }
        assert!(is_scoped_rifle(0x26ce_0483));
        for name in ["WEAPON_UNARMED", "WEAPON_PISTOL", "WEAPON_CARBINERIFLE", "WEAPON_PRECISIONRIFLE"] {
            assert!(!is_scoped_rifle(joaat(name)), "{name}");
        }
    }

    #[test]
    fn equipped_weapon_hash_detects_unarmed_and_pistol() {
        let mut arena = vec![0u8; PED_COMP_POOLS + 16];
        let mut player = vec![0u8; 0x100];
        player[0x30] = ENTITY_TYPE_PED;
        let ped_idx = 1usize;
        let ped_handle = 0x0046_0000 | ped_idx as u32;
        write_u32(&mut player, 0x9c, ped_handle);

        let stride = PED_COMP_WEAPON + 2;
        let mut comp_map = vec![0xffffu16; (ped_idx + 1) * stride];
        comp_map[ped_idx * stride + PED_COMP_WEAPON] = 0;

        let elem_size = 0x1930usize;
        let mut comp_pool = vec![0u8; elem_size];
        write_u32(&mut comp_pool, PED_WEAPON_HASH_OFF as usize, WEAPON_UNARMED_HASH);

        let mut pools = vec![0u64; stride * 2];
        pools[PED_COMP_WEAPON * 2] = comp_pool.as_ptr() as u64;
        pools[PED_COMP_WEAPON * 2 + 1] = elem_size as u64;

        write_u64(&mut arena, LOCAL_PLAYER, player.as_ptr() as u64);
        write_u32(&mut arena, PED_COMP_STRIDE, stride as u32);
        write_u64(&mut arena, PED_COMP_MAP, comp_map.as_ptr() as u64);
        write_u64(&mut arena, PED_COMP_POOLS, pools.as_ptr() as u64);

        let base = arena.as_ptr() as usize;
        // SAFETY: `arena` covers all `.data` globals read by `equipped_weapon_hash_in`.
        unsafe {
            assert_eq!(equipped_weapon_hash_in(base), Some(WEAPON_UNARMED_HASH));
            write_u32(&mut comp_pool, PED_WEAPON_HASH_OFF as usize, 0xd5dc_4865);
            assert_eq!(equipped_weapon_hash_in(base), Some(0xd5dc_4865));
        }
    }

    #[test]
    fn world_telemetry_decodes_packed_pos_heading_and_clock() {
        let mut arena = vec![0u8; GAME_CLOCK + CLOCK_MINUTE_OFF + 8];
        let mut player = vec![0u8; 0x100];
        player[0x30] = ENTITY_TYPE_PED;
        // x = -12.0 * 32.0 - 12.0 = -396.0, y = -9.0 * 32.0 - 2.0 = -290.0, z = 3.5
        let pos_off = ENTITY_POSITION_OFF;
        write_u32(&mut player, pos_off, (-12.0f32).to_bits());
        write_u32(&mut player, pos_off + 4, (-2.0f32).to_bits());
        write_u32(&mut player, pos_off + 8, (3.5f32).to_bits());
        player[pos_off + 12..pos_off + 14].copy_from_slice(&(-12i16).to_ne_bytes());
        player[pos_off + 14..pos_off + 16].copy_from_slice(&(-9i16).to_ne_bytes());
        // Heading 90 deg -> forward = (-sin 90, cos 90) = (-1.0, 0.0)
        write_u32(&mut player, ENTITY_FORWARD_OFF, (-1.0f32).to_bits());
        write_u32(&mut player, ENTITY_FORWARD_OFF + 4, (0.0f32).to_bits());

        write_u64(&mut arena, LOCAL_PLAYER, player.as_ptr() as u64);
        write_u32(&mut arena, GAME_CLOCK + CLOCK_HOUR_OFF, 17);
        write_u32(&mut arena, GAME_CLOCK + CLOCK_MINUTE_OFF, 30);

        let base = arena.as_ptr() as usize;
        // SAFETY: `arena` covers all globals read by `read_world_telemetry_in`.
        let wt = unsafe { read_world_telemetry_in(base) }.expect("telemetry");
        assert!((wt.x - (-396.0)).abs() < 1e-4);
        assert!((wt.y - (-290.0)).abs() < 1e-4);
        assert!((wt.z - 3.5).abs() < 1e-4);
        assert!((wt.heading_deg - 90.0).abs() < 1e-3);
        assert_eq!((wt.hour, wt.minute), (17, 30));

        arena[UI_FRONTEND_ACTIVE] = 1;
        // SAFETY: as above.
        assert!(unsafe { read_world_telemetry_in(base) }.is_none());
    }

    #[test]
    fn driver_seat_persists_across_brief_seat_manager_gaps_for_same_vehicle_and_ped() {
        let driver_of = AtomicU64::new(0);
        let driver_ped = AtomicU64::new(0);
        let car = 0x1000_0000;
        let car2 = 0x2000_0000;
        let jason = 0x3000_0000;
        let lucia = 0x4000_0000;

        // Confirmed driver of car -> persists across transient `driver == false` frame.
        assert_eq!(
            resolve_seat_with_persistence(Some(car), jason, true, Some(0), &driver_of, &driver_ped),
            Seat::Driver
        );
        assert_eq!(
            resolve_seat_with_persistence(Some(car), jason, false, Some(0), &driver_of, &driver_ped),
            Seat::Driver
        );
        // Bike driver also keeps BikeDriver on transient read gap.
        assert_eq!(
            resolve_seat_with_persistence(Some(car), jason, false, Some(7), &driver_of, &driver_ped),
            Seat::BikeDriver
        );
        // Character swap inside same car (`jason` -> `lucia`) must drop to Passenger.
        assert_eq!(
            resolve_seat_with_persistence(Some(car), lucia, false, Some(0), &driver_of, &driver_ped),
            Seat::Passenger
        );
        // Different car must drop to Passenger.
        assert_eq!(
            resolve_seat_with_persistence(Some(car2), jason, false, Some(0), &driver_of, &driver_ped),
            Seat::Passenger
        );
        // Exiting vehicle clears persistence so re-entering as passenger gives Passenger.
        assert_eq!(
            resolve_seat_with_persistence(None, jason, false, None, &driver_of, &driver_ped),
            Seat::None
        );
        assert_eq!(
            resolve_seat_with_persistence(Some(car), jason, false, Some(0), &driver_of, &driver_ped),
            Seat::Passenger
        );
    }
}
