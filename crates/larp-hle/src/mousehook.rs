//! Direct 1:1 mouse camera (`LARP_MOUSE_CAMERA=direct`), for build 1.0.2.1
//! (RVAs from the preferred base `0x140000000`). Off by default: the mouse
//! then keeps turning the right stick (`gameinput::mouse`).
//!
//! Ported from Darner (`crates/darner-hle/src/mousehook.rs`, GPL-3.0,
//! TrustNo1, trustno1/Darner): the look hook and the radial
//! wheel check.
//!
//! Hooks `look_pull` (`0x140e4e3d0`), the one consumer that fills the
//! `LookInputBlock` `(dHeading, dPitch)` radian deltas for both of the
//! title's look cameras. When it returns, the raw mouse motion since the last
//! call, times the sensitivity and the title's own zoom scale (`[block +
//! 0x30]`, `[block + 0x34]`), is added to the deltas `[block + 0x00]`
//! (heading) and `[block + 0x04]` (pitch): no stick, no dead zone, no
//! smoothing, no acceleration. While the weapon / radio wheel is open, or
//! the title has not asked for the camera lately (menus, the map), the mouse
//! goes to the right stick as before. Nothing is hooked unless the hook's
//! prologue matches that build's bytes.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use crate::modules::gameinput::mouse;

pub(crate) mod linearlook;

const PREFERRED: usize = 0x1_4000_0000;
const LOOK_PULL: usize = 0x00e4_e3d0;
const LOOK_PULL_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

const ENGINE_TIME_MS: usize = 0x0abb_ef40;
const ENGINE_FRAME: usize = 0x0abb_ef44;
const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;

const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c; // joaat("hud_quick_select"): weapon / equipment / radio wheel
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2; // joaat("pause_menu")
const HUD_SHOP_MENU: u32 = 0x4ce0_2008; // joaat("shop_menu")
const HUD_CELLPHONE: u32 = 0xc44a_10d7; // joaat("cellphone") (`51-larp-battlemage 6cd5fbf`)
const HUD_PHONE: u32 = 0x515f_8e76; // joaat("phone") (`51-larp-battlemage 6cd5fbf`)

/// Opt-in camera FOV handoff hook (`LARP_FOV_ZOOM=1`, `57-larp-more-better` PR #25 `e747ec0`).
const FOV_PUBLISH_CALL: usize = 0x00c6_cb20;
const FOV_PUBLISH_TARGET: usize = 0x00f5_1cb0;
const FOV_PUBLISH_LEA_RCX: [u8; 8] = [0x48, 0x8d, 0x8c, 0x24, 0xd0, 0x01, 0x00, 0x00];
const CAM_FRAME_FOV_OFF: usize = 0x50;

/// Radians per mouse count at `sensitivity = 1.0` (Darner's default).
const DEFAULT_CAMERA_SENS: f32 = 0.0015;
/// The camera counts as live while the title asked for it this recently
/// (decides whether mouse goes to camera vs right stick).
const LIVE_US: u64 = 100_000;
/// Maximum hitch window before dropping accumulated camera motion on next pull
/// (prevents 100–350 ms frame spikes from eating fast mouse swipes).
const TAKE_STALE_US: u64 = 350_000;
/// Wall-clock fallback window for a second camera in the same tick when engine_ms == 0.
const BLEND_US: u64 = 2_500;
/// Hard wall-clock cap on same-tick latch if the engine clock is paused.
const BLEND_MAX_US: u64 = 45_000;
/// Maximum age of the cached radial-wheel hint before falling back to a live HUD check.
const RADIAL_HINT_MAX_AGE_US: u64 = 50_000;

/// Engine-tick-aware latch for handing the same motion to a second camera
/// (`1P`/`3P` transition blend) within the same frame without leaking across ticks.
struct BlendLatch {
    block: usize,
    when_us: u64,
    engine_ms: u32,
    dx: i32,
    dy: i32,
}

impl BlendLatch {
    const fn new() -> Self {
        Self { block: 0, when_us: 0, engine_ms: 0, dx: 0, dy: 0 }
    }

    fn same_tick(&self, block: usize, now_us: u64, engine_ms: u32) -> bool {
        let elapsed = now_us.saturating_sub(self.when_us);
        if block == self.block || self.block == 0 || elapsed >= BLEND_MAX_US {
            return false;
        }
        (engine_ms != 0 && engine_ms == self.engine_ms) || elapsed < BLEND_US
    }
}

/// The image, once the look hook is in (0: not hooked).
static BASE: AtomicUsize = AtomicUsize::new(0);
/// PE `SizeOfImage` captured alongside `BASE` so `ENGINE_FRAME` reads stay bounds-checked.
static IMAGE_SIZE: AtomicUsize = AtomicUsize::new(0);
/// Optional callback notified on every `LOOK_PULL` return with `(engine_frame, turned)` (W11E-3e).
static TURN_CALLBACK: std::sync::OnceLock<fn(u32, bool)> = std::sync::OnceLock::new();

/// Registers the callback invoked on `LOOK_PULL` return with `(engine_frame, dx != 0 || dy != 0)`.
pub fn set_turn_callback(cb: fn(u32, bool)) {
    let _ = TURN_CALLBACK.set(cb);
}

fn read_engine_frame(base: usize, img_size: usize) -> Option<u32> {
    let end = ENGINE_FRAME.checked_add(std::mem::size_of::<u32>())?;
    if base == 0 || !ptr_ok(base as u64) || end > img_size {
        return None;
    }
    let addr = base.checked_add(ENGINE_FRAME)?;
    if !ptr_ok(addr as u64) {
        return None;
    }
    // SAFETY: `install` populated `base` and `img_size` from the mapped PE image header.
    Some(unsafe { (addr as *const u32).read_unaligned() })
}

fn notify_turn_with(
    cb: Option<fn(u32, bool)>,
    read_frame: impl FnOnce() -> Option<u32>,
    turned: bool,
) {
    let Some(cb) = cb else { return };
    if let Some(frame) = read_frame() {
        cb(frame, turned);
    }
}

fn notify_turn(turned: bool) {
    notify_turn_with(
        TURN_CALLBACK.get().copied(),
        || {
            let base = BASE.load(Ordering::Acquire);
            read_engine_frame(base, IMAGE_SIZE.load(Ordering::Acquire))
        },
        turned,
    );
}
/// Build-verified image base for pause/frontend probing even when
/// `LARP_MOUSE_CAMERA=direct` is OFF (`38-neon-tequila 1fcbf04`).
static PAUSE_BASE: AtomicUsize = AtomicUsize::new(0);
/// W8A-9: Trampoline to original `look_pull` via `larp_loader::detour` (eliminates
/// `regs.ret` return-address mutation & Zen 4 RSB poisoning on every camera pull).
static LOOK_ORIG: AtomicUsize = AtomicUsize::new(0);
/// Cached radial-wheel flag refreshed on the 8 ms poll so `look_returned` avoids
/// walking the HUD table on the camera thread.
static RADIAL_WHEEL_CACHED: AtomicBool = AtomicBool::new(false);
static RADIAL_WHEEL_CACHED_US: AtomicU64 = AtomicU64::new(0);
/// Mouse counts not yet given to the camera, with when non-zero motion was
/// last received (`02-larpcity #441`: coherent snapshot under one `Mutex`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Motion {
    dx: i32,
    dy: i32,
    last_us: u64,
}

impl Motion {
    const NONE: Self = Self { dx: 0, dy: 0, last_us: 0 };
}

/// Lock order when both are held: `BLEND_LATCH`, then `MOTION` (only `take_motion_at`).
static MOTION: Mutex<Motion> = Mutex::new(Motion::NONE);
/// When the title last asked for the camera (µs since [`START`]; 0: never).
static LAST_LOOK_US: AtomicU64 = AtomicU64::new(0);
/// Last hand-out state, for a second camera blending in the same engine tick.
static BLEND_LATCH: Mutex<BlendLatch> = Mutex::new(BlendLatch::new());
static LIVE_FOV_BITS: AtomicU32 = AtomicU32::new(0);
static BASE_FOV_BITS: AtomicU32 = AtomicU32::new(0);
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Opt-in focal-length FOV zoom sensitivity scaling (`LARP_FOV_ZOOM=1`, default OFF).
static FOV_ZOOM_WANTED: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("LARP_FOV_ZOOM")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
});
/// Optional multiplier for focal-length FOV zoom sensitivity (`LARP_ZOOM_SENS`, default `1.0`).
static ZOOM_SENS_MULT: LazyLock<f32> = LazyLock::new(|| {
    std::env::var("LARP_ZOOM_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(1.0)
        .clamp(0.1, 4.0)
});

/// Whether direct 1:1 mouse camera (`look_pull` detour) should install.
/// Explicit `LARP_MOUSE_CAMERA` wins (`direct`/`1`/`native` enables; `0`/`off`/`false`/`no`/`stick`/`pad` disables);
/// when unset, follows `larp-native` (`native_req`) so default-ON native PC controls have their required look hook.
pub(crate) fn mouse_camera_wanted(raw: Option<&str>, mnk_on: bool, native_req: bool) -> bool {
    if !mnk_on {
        return false;
    }
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("direct" | "1" | "native") => true,
        Some("0" | "off" | "false" | "no" | "stick" | "pad") => false,
        _ => native_req,
    }
}

/// `LARP_MOUSE_CAMERA=direct` (or unset when `larp-native` is requested), with mouse and keyboard on.
static WANTED: LazyLock<bool> = LazyLock::new(|| {
    mouse_camera_wanted(
        std::env::var("LARP_MOUSE_CAMERA").ok().as_deref(),
        mouse::mnk_enabled(),
        crate::native::requested(),
    )
});
/// Radians per count at `sensitivity = 1.0` (`LARP_MOUSE_CAMERA_SENS`).
static CAMERA_SENS: LazyLock<f32> = LazyLock::new(|| {
    std::env::var("LARP_MOUSE_CAMERA_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.00005..=0.05).contains(v))
        .unwrap_or(DEFAULT_CAMERA_SENS)
});

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// The mapped image's size, from its headers.
fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers: `e_lfanew` at 0x3c, and the
    // 64-bit optional header's `SizeOfImage` at NT headers + 0x50.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

fn bytes(base: usize, rva: usize, n: usize) -> Vec<u8> {
    if rva.saturating_add(n) > image_size(base) {
        return Vec::new();
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, n) }.to_vec()
}

/// Whether the direct 1:1 mouse camera hook is installed (`LARP_MOUSE_CAMERA=direct`).
pub fn active() -> bool {
    BASE.load(Ordering::Acquire) != 0
}

/// Result of probing the title's pause/shop HUD state (`#6718`, `02-larpcity 0fea2354`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HudMenuState {
    /// Title HUD probe is not available (another build or uninitialized base):
    /// do not suppress vehicle overrides.
    Unavailable = 0,
    /// HUD table resolved and no pause/shop menu is open.
    Closed = 1,
    /// Frontend/pause flag or `pause_menu` / `shop_menu` component is visible.
    Open = 2,
    /// HUD probe is active on build 1.0.2.1, but the local player pointer is
    /// null or `hud_table()` could not resolve: fail closed for vehicle overrides.
    Unknown = 3,
}

impl HudMenuState {
    /// Whether vehicle keyboard overrides (`driving` / `flying`) must yield.
    pub fn blocks_vehicle_overrides(self) -> bool {
        matches!(self, Self::Open | Self::Unknown)
    }
}

/// Refreshes the cached HUD state `(radial_wheel, hud_menu)` from the 8 ms input poll thread.
pub fn refresh_hud_state_cache() -> (bool, HudMenuState) {
    let (wheel, hud_menu) = query_hud_state();
    let prev_wheel = RADIAL_WHEEL_CACHED.swap(wheel, Ordering::Relaxed);
    if wheel_just_closed(prev_wheel, wheel) {
        clear_motion();
    }
    RADIAL_WHEEL_CACHED_US.store(now_us(), Ordering::Release);
    static LAST_HUD_MENU: AtomicU8 = AtomicU8::new(u8::MAX);
    note_hud_menu(&LAST_HUD_MENU, hud_menu);
    (wheel, hud_menu)
}

const fn wheel_just_closed(prev_wheel: bool, cur_wheel: bool) -> bool {
    prev_wheel && !cur_wheel
}

fn note_hud_menu(last: &AtomicU8, state: HudMenuState) -> bool {
    let changed = last.swap(state as u8, Ordering::Relaxed) != state as u8;
    if changed {
        tracing::info!(
            ?state,
            vehicle_keys_yield = state.blocks_vehicle_overrides(),
            "vehicle controls: pause / shop menu state changed"
        );
    }
    changed
}

/// Refreshes and returns whether any UI/pause/shop menu or radial wheel is active.
pub fn refresh_ui_or_wheel_cache() -> bool {
    let (wheel, hud_menu) = refresh_hud_state_cache();
    wheel || hud_menu.blocks_vehicle_overrides()
}

/// Whether any UI/pause/shop menu or radial wheel is currently active.
pub fn is_ui_or_wheel_active() -> bool {
    let (wheel, hud_menu) = query_hud_state();
    wheel || hud_menu.blocks_vehicle_overrides()
}
#[allow(dead_code)]
pub fn refresh_radial_wheel_cache() -> bool {
    refresh_hud_state_cache().0
}

fn cached_radial_wheel_active() -> bool {
    let last = RADIAL_WHEEL_CACHED_US.load(Ordering::Acquire);
    if last != 0 && now_us().saturating_sub(last) <= RADIAL_HINT_MAX_AGE_US {
        RADIAL_WHEEL_CACHED.load(Ordering::Relaxed)
    } else {
        is_radial_wheel_active()
    }
}

/// Raw mouse motion (counts), from `WM_INPUT` while the mouse is captured.
pub fn add_motion(dx: i32, dy: i32) {
    if BASE.load(Ordering::Relaxed) != 0 && (dx != 0 || dy != 0) {
        add_motion_at(dx, dy, now_us());
    }
}

fn add_motion_at(dx: i32, dy: i32, now: u64) {
    let mut motion = MOTION.lock().unwrap_or_else(|e| e.into_inner());
    motion.dx = motion.dx.wrapping_add(dx);
    motion.dy = motion.dy.wrapping_add(dy);
    motion.last_us = now;
}

/// Drops motion not yet given to the camera (the mouse was let go), with its stamp.
pub fn clear_motion() {
    *MOTION.lock().unwrap_or_else(|e| e.into_inner()) = Motion::NONE;
}

fn motion_timing(now: u64, last_look: u64, last_motion: impl FnOnce() -> u64) -> (u64, u64) {
    let gap_us = now.saturating_sub(last_look);
    let motion_age_us = if last_look == 0 || gap_us < LIVE_US {
        0
    } else {
        let last_motion = last_motion();
        if last_motion == 0 { u64::MAX } else { now.saturating_sub(last_motion) }
    };
    (gap_us, motion_age_us)
}

fn motion_fresh(gap_us: u64, motion_age_us: u64) -> bool {
    gap_us < LIVE_US || (gap_us < TAKE_STALE_US && motion_age_us < LIVE_US)
}

fn look_live_at(now: u64) -> bool {
    let last = LAST_LOOK_US.load(Ordering::Relaxed);
    let (gap_us, motion_age_us) = motion_timing(now, last, || {
        MOTION.lock().unwrap_or_else(|e| e.into_inner()).last_us
    });
    last != 0 && motion_fresh(gap_us, motion_age_us)
}

/// Whether the direct `look_pull` mouse hook is installed.
pub fn installed() -> bool {
    BASE.load(Ordering::Acquire) != 0
}

/// Whether the mouse turns the camera directly now: the hook is in, the
/// title asked for the camera lately (or fresh motion bridged a short hitch),
/// and no weapon / radio wheel is open. Otherwise the mouse goes to the right stick.
pub fn camera_live() -> bool {
    if BASE.load(Ordering::Relaxed) == 0 || mouse::right_stick_mouse_active() {
        return false;
    }
    look_live_at(now_us()) && !cached_radial_wheel_active()
}

fn engine_ms() -> u32 {
    let base = BASE.load(Ordering::Relaxed);
    if base == 0 {
        return 0;
    }
    // SAFETY: `base + ENGINE_TIME_MS` lies inside the mapped `.data` section.
    unsafe { ((base + ENGINE_TIME_MS) as *const u32).read_unaligned() }
}

/// The motion since the last hand-out; repeated for a second camera that asks
/// in the same engine tick (or within [`BLEND_US`]). Motion gathered while the
/// camera was not asked for (`>= TAKE_STALE_US`, or stale across a hitch) is dropped.
fn take_motion(block: usize) -> (i32, i32) {
    take_motion_at(block, now_us(), engine_ms())
}

fn take_motion_at(block: usize, now: u64, eng_ms: u32) -> (i32, i32) {
    let last = LAST_LOOK_US.swap(now, Ordering::Relaxed);
    let mut latch = BLEND_LATCH.lock().unwrap_or_else(|e| e.into_inner());
    if latch.same_tick(block, now, eng_ms) {
        return (latch.dx, latch.dy);
    }
    // Lock order: BLEND_LATCH, then MOTION. Counts and stamp leave atomically
    // together so a concurrent packet lands wholly before or wholly after (#441).
    let (dx, dy, last_motion) = {
        let mut motion = MOTION.lock().unwrap_or_else(|e| e.into_inner());
        let taken = (motion.dx, motion.dy, motion.last_us);
        (motion.dx, motion.dy) = (0, 0);
        taken
    };
    let (gap_us, motion_age_us) = motion_timing(now, last, || last_motion);
    let (dx, dy) = if last != 0 && motion_fresh(gap_us, motion_age_us) {
        (dx, dy)
    } else {
        (0, 0)
    };
    *latch = BlendLatch { block, when_us: now, engine_ms: eng_ms, dx, dy };
    (dx, dy)
}

unsafe extern "system" fn look_detour(block: u64, arg2: u64, arg3: u64, arg4: u64) -> u64 {
    let orig: unsafe extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(LOOK_ORIG.load(Ordering::Acquire)) };
    let ret = unsafe { orig(block, arg2, arg3, arg4) };
    if ptr_ok(block) {
        look_returned(block);
    }
    ret
}

/// Zeroes the heading/pitch deltas and "looked lately" fields of a live
/// `LookInputBlock` returned by `LOOK_PULL` (`0x140e4e3d0`), leaving zoom
/// scales (`+0x30`/`+0x34`) and timestamp (`+0x90`) untouched.
///
/// # Safety
/// `block` must point to a valid writable `LookInputBlock` (`>= 0x95` bytes).
unsafe fn clear_look_block(block: u64) {
    // SAFETY: caller guarantees `block` points to a live `LookInputBlock`.
    unsafe {
        let p = block as *mut u8;
        p.cast::<f32>().write_unaligned(0.0);
        p.add(0x04).cast::<f32>().write_unaligned(0.0);
        p.add(0x8c).cast::<f32>().write_unaligned(0.0);
        p.add(0x94).write(0);
    }
}

fn look_returned(block: u64) {
    if crate::native::vehicle_wheel_look_locked() {
        clear_motion();
        notify_turn(false);
        // SAFETY: `block` is the live `LookInputBlock` just filled by `LOOK_PULL`.
        unsafe { clear_look_block(block) };
        return;
    }

    if !mouse::mouse_captured() {
        clear_motion();
        LAST_LOOK_US.store(now_us(), Ordering::Relaxed);
        notify_turn(false);
        return;
    }
    if cached_radial_wheel_active() || mouse::right_stick_mouse_active() {
        clear_motion();
        notify_turn(false);
        return;
    }
    let (dx, dy) = take_motion(block as usize);
    let pending_turn = if crate::native::enabled() || crate::mouselook::phone_installed() {
        crate::mouselook::due_turn()
    } else {
        None
    };
    notify_turn(dx != 0 || dy != 0);
    if dx == 0 && dy == 0 && pending_turn.is_none() {
        return;
    }
    if dx != 0 || dy != 0 {
        crate::mouselook::note_moved(dx, dy);
    }
    let _ = std::panic::catch_unwind(|| {
        let base = BASE.load(Ordering::Relaxed);
        let base_sens = *CAMERA_SENS * mouse::look_sensitivity();
        let sens = if crate::native::enabled() {
            crate::mouselook::scope_sensitivity(base_sens)
        } else {
            base_sens
        };
        let invert_y = mouse::look_invert_y();
        // SAFETY: `block` is the live `LookInputBlock` whose callee just
        // filled `+0x00..+0x38`; `base + ENGINE_TIME_MS` lies inside mapped `.data`.
        unsafe {
            let zoom_x = (block as *const u8).add(0x30).cast::<f32>().read_unaligned();
            let zoom_y = (block as *const u8).add(0x34).cast::<f32>().read_unaligned();
            // Widen the lower bound from 0.02 to 0.002 so high-zoom scopes do not snap back to 1.0
            // (`57-larp-more-better` PR #25 `e747ec0`).
            let (raw_sx, raw_sy) = (
                if zoom_x.is_finite() && (0.002..=2.0).contains(&zoom_x) { zoom_x } else { 1.0 },
                if zoom_y.is_finite() && (0.002..=2.0).contains(&zoom_y) { zoom_y } else { 1.0 },
            );
            let (sx, sy) = fov_zoom_scale(raw_sx, raw_sy);
            // Z up, right handed: the mouse right (+dx) turns clockwise
            // (-heading), the mouse up (-dy) raises the pitch.
            let (turn_h, turn_p) = pending_turn.unwrap_or((0.0, 0.0));
            let dh = -(dx as f32) * sens * sx + turn_h;
            let dp = if invert_y { dy as f32 } else { -(dy as f32) } * sens * sy + turn_p;
            let heading_ptr = (block as *mut u8).cast::<f32>();
            let pitch_ptr = (block as *mut u8).add(0x04).cast::<f32>();
            let cur_h = heading_ptr.read_unaligned();
            let cur_p = pitch_ptr.read_unaligned();
            heading_ptr.write_unaligned(if cur_h.is_finite() { cur_h + dh } else { dh });
            pitch_ptr.write_unaligned(if cur_p.is_finite() { cur_p + dp } else { dp });
            // The block's "looked lately" fields, as a stick that moved.
            let now_ms = ((base + ENGINE_TIME_MS) as *const u32).read_unaligned();
            (block as *mut u8).add(0x8c).cast::<f32>().write_unaligned(1.0);
            (block as *mut u8).add(0x90).cast::<u32>().write_unaligned(now_ms);
            (block as *mut u8).add(0x94).write(1);
        }
    });
}

/// Whether the HUD component `hash` is shown, from the HUD manager's sorted
/// table (`count` entries at `entries`).
unsafe fn hud_comp_visible(base: usize, entries: u64, count: usize, hash: u32) -> bool {
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries + (mid * 16) as u64;
        // SAFETY: the caller checked `entries` points at a table of `count` entries.
        let entry_hash = unsafe { (entry as *const u32).read_unaligned() };
        match entry_hash.cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                // SAFETY: each pointer is checked before it is read through.
                unsafe {
                    let comp = ((entry + 8) as *const u64).read_unaligned();
                    if !ptr_ok(comp) {
                        return false;
                    }
                    let vtbl = (comp as *const u64).read_unaligned();
                    if !ptr_ok(vtbl)
                        || ((vtbl + 0x28) as *const u64).read_unaligned()
                            != (base + HUD_STD_STATE_VFN) as u64
                    {
                        return false;
                    }
                    if ((comp + 0x3a) as *const u8).read() != 2
                        || ((comp + 0x38) as *const u16).read_unaligned() != 0
                    {
                        return false;
                    }
                    let vis = ((comp + 0x34) as *const u32).read_unaligned();
                    return (vis & 2) != 0 || (vis & 1) == 0;
                }
            }
        }
    }
    false
}

/// The HUD table, when it is there: `(entries, count)`.
unsafe fn hud_table(base: usize) -> Option<(u64, usize)> {
    // SAFETY: `base + UI_HUD_MGR` lies in the known build's `.data`; the
    // manager is checked before it is read through.
    unsafe {
        let mgr = ((base + UI_HUD_MGR) as *const u64).read_unaligned();
        if !ptr_ok(mgr) {
            return None;
        }
        let entries = ((mgr + 0x20) as *const u64).read_unaligned();
        let count = ((mgr + 0x28) as *const u16).read_unaligned() as usize;
        ((1..=4096).contains(&count) && ptr_ok(entries)).then_some((entries, count))
    }
}

/// Whether the title is currently showing a frontend, pause screen, or shop menu
/// (not gameplay and not the world map). Used by `keyhold` and `menumouse`.
pub fn menu_or_paused() -> bool {
    let base = {
        let b = BASE.load(Ordering::Acquire);
        if b != 0 {
            b
        } else {
            let p = PAUSE_BASE.load(Ordering::Acquire);
            if p != 0 { p } else { crate::vehicle::image_base() }
        }
    };
    if base == 0 {
        return false;
    }
    // SAFETY: `base` is validated as build 1.0.2.1; RVAs lie in `.data`.
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0
        {
            return true;
        }
        if let Some((entries, count)) = hud_table(base)
            && (hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
                || hud_comp_visible(base, entries, count, HUD_SHOP_MENU))
        {
            return true;
        }
    }
    false
}

/// Whether the title is in the frontend, loading (no local player yet), or pause
/// menu (`38-neon-tequila 1fcbf04`). Works even when `LARP_MOUSE_CAMERA=direct`
/// is disabled, so the stream pager can grant bounded pause/map-tile headroom.
pub fn is_paused_or_frontend() -> bool {
    let base = {
        let p = PAUSE_BASE.load(Ordering::Acquire);
        if p != 0 { p } else { BASE.load(Ordering::Acquire) }
    };
    if base == 0 {
        return false;
    }
    // SAFETY: `PAUSE_BASE` / `BASE` is set only after build 1.0.2.1 prologue verification.
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0
            || ((base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0
        {
            return true;
        }
        if let Some((entries, count)) = hud_table(base)
            && hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
        {
            return true;
        }
    }
    false
}

/// Classifies `(radial_wheel_active, HudMenuState)` from probe inputs.
fn resolve_hud_state(
    hook_active: bool,
    pause_flag: bool,
    has_local_player: bool,
    table_result: Option<(bool, bool)>,
) -> (bool, HudMenuState) {
    if !hook_active {
        return (false, HudMenuState::Unavailable);
    }
    if pause_flag {
        return (false, HudMenuState::Open);
    }
    if !has_local_player {
        return (false, HudMenuState::Unknown);
    }
    match table_result {
        Some((_, true)) => (false, HudMenuState::Open),
        Some((wheel, false)) => (wheel, HudMenuState::Closed),
        None => (false, HudMenuState::Unknown),
    }
}

/// Queries `(radial_wheel_active, hud_menu_state)` from the title's HUD flags and table.
fn query_hud_state() -> (bool, HudMenuState) {
    let base = {
        let p = PAUSE_BASE.load(Ordering::Acquire);
        if p != 0 { p } else { BASE.load(Ordering::Acquire) }
    };
    if base == 0 {
        return resolve_hud_state(false, false, false, None);
    }
    // SAFETY: `PAUSE_BASE`/`BASE` is set only for build 1.0.2.1; RVAs lie in `.data`.
    unsafe {
        let pause_flag = *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0;
        if pause_flag {
            return resolve_hud_state(true, true, false, None);
        }
        let has_local_player = ((base + LOCAL_PLAYER) as *const u64).read_unaligned() != 0;
        if !has_local_player {
            return resolve_hud_state(true, false, false, None);
        }
        let table_result = hud_table(base).map(|(entries, count)| {
            let menu_or_shop = hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
                || hud_comp_visible(base, entries, count, HUD_SHOP_MENU);
            let wheel = !menu_or_shop && hud_comp_visible(base, entries, count, HUD_QUICK_SELECT);
            (wheel, menu_or_shop)
        });
        resolve_hud_state(true, false, true, table_result)
    }
}

unsafe extern "C" fn fov_published(regs: *mut larp_loader::callhook::Regs) {
    // SAFETY: `callhook::redirect_call` verified `lea rcx, [rsp+0x1d0]; call 0x00f5_1cb0`.
    let frame = unsafe { (*regs).rcx };
    if !ptr_ok(frame) {
        return;
    }
    // SAFETY: `frame` points to the live camera frame struct with vertical FOV at `+0x50`.
    let fov = unsafe { ((frame as usize + CAM_FRAME_FOV_OFF) as *const f32).read_unaligned() };
    if fov.is_finite() && (1.0..=130.0).contains(&fov) {
        LIVE_FOV_BITS.store(fov.to_bits(), Ordering::Relaxed);
        if !mouse::right_mouse_held() && (35.0..=120.0).contains(&fov) {
            BASE_FOV_BITS.store(fov.to_bits(), Ordering::Relaxed);
        }
    }
}

fn fov_zoom_scale(raw_sx: f32, raw_sy: f32) -> (f32, f32) {
    if !*FOV_ZOOM_WANTED {
        return (raw_sx, raw_sy);
    }
    let live_fov = f32::from_bits(LIVE_FOV_BITS.load(Ordering::Relaxed));
    let base_raw = f32::from_bits(BASE_FOV_BITS.load(Ordering::Relaxed));
    let base_fov = if base_raw.is_finite() && (35.0..=120.0).contains(&base_raw) {
        base_raw
    } else {
        54.0
    };
    if live_fov.is_finite() && (1.0..130.0).contains(&live_fov) && live_fov < base_fov * 0.92 {
        let half_tan = |deg: f32| (f64::from(deg).to_radians() * 0.5).tan();
        let ratio = (half_tan(live_fov) / half_tan(base_fov)).clamp(0.005, 1.0) as f32;
        let scaled = (ratio * *ZOOM_SENS_MULT).clamp(0.002, 2.0);
        (scaled, scaled)
    } else {
        (raw_sx, raw_sy)
    }
}

/// Returns `(base, entries, count)` for the active in-play HUD table when the
/// title is not paused, a local player exists, and neither pause nor shop menu
/// is covering the screen (`51-larp-battlemage 6cd5fbf`).
fn active_hud_table() -> Option<(usize, u64, usize)> {
    if !cfg!(windows) {
        return None;
    }
    let base = {
        let p = PAUSE_BASE.load(Ordering::Acquire);
        if p != 0 {
            p
        } else {
            let b = BASE.load(Ordering::Acquire);
            if b != 0 { b } else { crate::vehicle::image_base() }
        }
    };
    if base == 0 {
        return None;
    }
    // SAFETY: `PAUSE_BASE`/`BASE`/`vehicle::image_base()` is set only for verified build 1.0.2.1.
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0
            || ((base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0
        {
            return None;
        }
        let (entries, count) = hud_table(base)?;
        if hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
            || hud_comp_visible(base, entries, count, HUD_SHOP_MENU)
        {
            return None;
        }
        Some((base, entries, count))
    }
}

/// Whether the title's in-game cellphone HUD (`hud_cellphone` or `hud_phone`)
/// is currently open (`W12E-5d`, `51-larp-battlemage 6cd5fbf`).
pub fn is_phone_open() -> bool {
    let Some((base, entries, count)) = active_hud_table() else {
        return false;
    };
    // SAFETY: `active_hud_table()` validated `base`, `entries`, and `count`.
    unsafe {
        hud_comp_visible(base, entries, count, HUD_CELLPHONE)
            || hud_comp_visible(base, entries, count, HUD_PHONE)
    }
}

/// Whether the title shows its weapon / equipment / radio wheel
/// (`hud_quick_select`), and no pause or shop menu.
pub fn is_radial_wheel_active() -> bool {
    query_hud_state().0
}

/// Places the look hook when `LARP_MOUSE_CAMERA=direct` and the image is
/// build 1.0.2.1 (its hook's prologue matches).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(base: usize) {
    let found = bytes(base, LOOK_PULL, LOOK_PULL_PROLOGUE.len());
    if found != LOOK_PULL_PROLOGUE {
        if *WANTED {
            tracing::warn!(
                ?found,
                "mouse camera: the title's look function differs (another build?): the mouse stays on the right stick"
            );
        }
        return;
    }
    PAUSE_BASE.store(base, Ordering::Release);
    // Read PE SizeOfImage from DOS/NT headers at `base` so `linearlook::install` can bounds-check.
    let img_size = unsafe {
        let e_lfanew = ((base + 0x3c) as *const u32).read_unaligned() as usize;
        if e_lfanew < 0x1000 {
            ((base + e_lfanew + 0x50) as *const u32).read_unaligned() as usize
        } else {
            0x0B00_0000
        }
    };
    // PC linear mouse look (removes console stick turn-speed ramp when mouse/KB is active,
    // `09-darner d1800bef` / `4bfd5327`, `LARP_MOUSE_LINEAR_LOOK=0` disables).
    // SAFETY: mapped build 1.0.2.1 image; no title thread runs yet.
    unsafe { linearlook::install(base, img_size) };
    if !*WANTED {
        return;
    }
    IMAGE_SIZE.store(img_size, Ordering::Release);
    BASE.store(base, Ordering::Release);
    if *FOV_ZOOM_WANTED
        && img_size > FOV_PUBLISH_CALL + 5
        && bytes(base, FOV_PUBLISH_CALL - 8, FOV_PUBLISH_LEA_RCX.len()) == FOV_PUBLISH_LEA_RCX
    {
        // SAFETY: byte-verified `lea rcx, [rsp+0x1d0]; call 0x00f5_1cb0` on build 1.0.2.1;
        // `fov_published` does not modify `regs.ret`.
        match unsafe {
            larp_loader::callhook::redirect_call(base + FOV_PUBLISH_CALL, base + FOV_PUBLISH_TARGET, fov_published)
        } {
            Ok(()) => tracing::info!(
                mult = *ZOOM_SENS_MULT,
                "mouse zoom: focal-length FOV handoff hook installed (LARP_FOV_ZOOM=1)"
            ),
            Err(e) => tracing::warn!(error = %e, "mouse zoom: FOV handoff hook skipped"),
        }
    }
    // SAFETY: `LOOK_PULL_PROLOGUE` is 8 pure push bytes with zero RIP-relative operands;
    // `detour` runs `look_detour` with balanced CALL/RET (zero RSB poisoning, `W8A-9`).
    match unsafe {
        larp_loader::detour(
            base + LOOK_PULL,
            &LOOK_PULL_PROLOGUE,
            &[],
            look_detour as *const () as usize,
            &LOOK_ORIG,
        )
    } {
        Ok(()) => tracing::info!(
            at = format_args!("{:#x}", PREFERRED + LOOK_PULL),
            radians_per_count = *CAMERA_SENS,
            "mouse camera: direct 1:1 camera hook installed (LARP_MOUSE_CAMERA=direct, RSB-safe detour)"
        ),
        Err(e) => {
            BASE.store(0, Ordering::Release);
            IMAGE_SIZE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "mouse camera: hook not placed; the mouse stays on the right stick");
        }
    }
}

#[cfg(test)]
mod turn_callback_tests {
    use super::*;

    #[test]
    fn mouse_camera_follows_native_unless_explicit() {
        assert!(mouse_camera_wanted(None, true, true));
        assert!(!mouse_camera_wanted(None, true, false));
        assert!(!mouse_camera_wanted(None, false, true));
        assert!(mouse_camera_wanted(Some("direct"), true, false));
        assert!(mouse_camera_wanted(Some("1"), true, false));
        assert!(!mouse_camera_wanted(Some("off"), true, true));
        assert!(!mouse_camera_wanted(Some("stick"), true, true));
        assert!(!mouse_camera_wanted(Some("0"), true, true));
        assert!(!mouse_camera_wanted(Some("direct"), false, true));
    }
    use std::sync::Mutex;

    static RECORDED: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());

    fn record(frame: u32, turned: bool) {
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).push((frame, turned));
    }

    #[test]
    fn read_engine_frame_rejects_null_low_and_truncated_images() {
        assert_eq!(read_engine_frame(0, 0x0B00_0000), None);
        assert_eq!(read_engine_frame(0x1000, 0x0B00_0000), None);
        assert_eq!(read_engine_frame(PREFERRED, ENGINE_FRAME), None);
        assert_eq!(read_engine_frame(PREFERRED, ENGINE_FRAME + 3), None);
        assert_eq!(read_engine_frame(usize::MAX - 0x10, 0x0B00_0000), None);
    }

    #[test]
    fn notify_turn_with_forwards_frame_and_turned_flag_only_when_valid() {
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        notify_turn_with(None, || Some(1), true);
        notify_turn_with(Some(record), || None, true);
        notify_turn_with(Some(record), || Some(42), true);
        notify_turn_with(Some(record), || Some(43), false);
        assert_eq!(*RECORDED.lock().unwrap_or_else(|e| e.into_inner()), vec![(42, true), (43, false)]);
    }

    #[test]
    fn phone_hud_hashes_match_rage_joaat() {
        fn joaat(s: &str) -> u32 {
            let mut h: u32 = 0;
            for b in s.bytes() {
                h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
                h = h.wrapping_add(h << 10);
                h ^= h >> 6;
            }
            h = h.wrapping_add(h << 3);
            h ^= h >> 11;
            h.wrapping_add(h << 15)
        }
        assert_eq!(HUD_CELLPHONE, joaat("cellphone"));
        assert_eq!(HUD_PHONE, joaat("phone"));
    }

    #[test]
    fn wheel_just_closed_only_fires_on_falling_edge() {
        assert!(!wheel_just_closed(false, false));
        assert!(!wheel_just_closed(false, true));
        assert!(!wheel_just_closed(true, true));
        assert!(wheel_just_closed(true, false));
    }

    #[test]
    fn motion_mutex_keeps_counts_and_stamp_atomic_across_hitches_and_threads() {
        const NOW: u64 = 10_000_000;
        let reset = |look_age: u64, motion_age: Option<u64>, dx: i32, dy: i32| {
            LAST_LOOK_US.store(NOW - look_age, Ordering::SeqCst);
            *MOTION.lock().unwrap_or_else(|e| e.into_inner()) = Motion {
                dx,
                dy,
                last_us: motion_age.map_or(0, |age| NOW - age),
            };
            *BLEND_LATCH.lock().unwrap_or_else(|e| e.into_inner()) = BlendLatch::new();
        };

        // Fresh packet arriving during a 150 ms hitch lands wholly before or after hand-out.
        reset(150_000, Some(200_000), 17, 0);
        add_motion_at(0, 9, NOW);
        assert!(look_live_at(NOW));
        assert_eq!(take_motion_at(0x1000, NOW, 100), (17, 9));
        assert_eq!(take_motion_at(0x2000, NOW + 500, 100), (17, 9));
        assert_eq!(take_motion_at(0x1000, NOW + 8_000, 108), (0, 0));

        // After a clear, hitch grace turns off and counts drop.
        reset(150_000, Some(10_000), 17, -9);
        clear_motion();
        assert!(!look_live_at(NOW));
        assert_eq!(take_motion_at(0x1000, NOW, 100), (0, 0));

        // Concurrent packets must never split stale counts from the fresh stamp.
        let stop = AtomicBool::new(false);
        let split = std::thread::scope(|scope| {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    add_motion_at(0, 9, NOW);
                }
            });
            let bad = (0..20_000).find_map(|_| {
                reset(150_000, Some(200_000), 17, 0);
                let taken = take_motion_at(0x1000, NOW, 100);
                let whole = matches!(taken, (0, 0) | (17, 9..)) && taken.1 % 9 == 0;
                (!whole).then_some(taken)
            });
            stop.store(true, Ordering::Relaxed);
            bad
        });
        assert_eq!(split, None, "hand-out split a packet from its stamp");
    }

    #[test]
    fn clear_look_block_zeroes_deltas_and_flag_only() {
        #[repr(align(16))]
        struct Block([u8; 0xa0]);
        let mut block = Block([0u8; 0xa0]);
        // SAFETY: local aligned stack buffer of 0xa0 bytes.
        unsafe {
            let p = block.0.as_mut_ptr();
            p.cast::<f32>().write_unaligned(0.25);
            p.add(0x04).cast::<f32>().write_unaligned(-0.15);
            p.add(0x30).cast::<f32>().write_unaligned(0.5);
            p.add(0x34).cast::<f32>().write_unaligned(0.75);
            p.add(0x8c).cast::<f32>().write_unaligned(1.0);
            p.add(0x90).cast::<u32>().write_unaligned(12345);
            p.add(0x94).write(1);
            super::clear_look_block(p as u64);
            assert_eq!(p.cast::<f32>().read_unaligned(), 0.0);
            assert_eq!(p.add(0x04).cast::<f32>().read_unaligned(), 0.0);
            assert_eq!(p.add(0x30).cast::<f32>().read_unaligned(), 0.5);
            assert_eq!(p.add(0x34).cast::<f32>().read_unaligned(), 0.75);
            assert_eq!(p.add(0x8c).cast::<f32>().read_unaligned(), 0.0);
            assert_eq!(p.add(0x90).cast::<u32>().read_unaligned(), 12345);
            assert_eq!(p.add(0x94).read(), 0);
        }
    }
}
