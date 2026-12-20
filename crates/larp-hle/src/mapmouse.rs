//! The mouse on the title's world map (build 1.0.2.1; RVAs from the
//! preferred base `0x140000000`), with mouse and keyboard on (not
//! `LARP_CONTROLS=pad`; `LARP_MAP_MOUSE=0` turns this part off).
//!
//! Ported from Darner (`crates/darner-hle/src/mousehook.rs` and
//! `modules/gameinput.rs`, GPL-3.0, TrustNo1, git.gtahub.st/trustno1/Darner,
//! release v2026.12.04.01): the map hooks and the map's share of its UI mouse
//! state.
//!
//! While the map is open the mouse is let go (`gameinput::mouse` releases
//! its capture and takes it back when the map closes) and:
//! - the map's own cursor follows the Windows cursor;
//! - a left click (no drag) presses A: a waypoint where the cursor is, or
//!   the blip under it;
//! - left or middle drag pans the map 1:1 under the cursor
//!   (`LARP_MAP_DRAG_SENS`, default 2.5; `LARP_MAP_DRAG_INVERT=1`);
//! - the wheel zooms around the cursor (`LARP_MAP_WHEEL_INVERT=1` turns
//!   it around); in an interior, wheel down leaves the interior view;
//! - a middle click presses X, a right click B (back), the side buttons LB
//!   and RB.
//!
//! Hooks: `MapInputHandler` update / bind / unbind / destructor (which
//! handler is live), the call that fetches the handler's `MapCam` (where the
//! cursor, drag and zoom are applied, on the title's own map thread), and
//! the call that centres the map's cursor (kept where the mouse is). Every
//! hook and helper waits for its prologue to match that build's bytes.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::Instant;

use larp_loader::callhook::{self, Regs};
use windows_sys::Win32::Foundation::{HWND, RECT};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

/// What the map's clicks press on the pad in one poll (`gameinput::mouse` turns it into pad bits).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MapPad {
    pub a: bool,
    pub b: bool,
    pub x: bool,
    pub left_shoulder: bool,
    pub right_shoulder: bool,
    pub left_trigger: bool,
    pub right_trigger: bool,
}

const PREFERRED: usize = 0x1_4000_0000;

const MAP_MGR: usize = 0x074f_c260;
const MAP_INPUT_HANDLER_VTABLE: usize = 0x061b_ae50;
const MAP_UPDATE_ENTRY: usize = 0x0232_2ea0;
const MAP_UPDATE_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const MAP_BIND_INPUT: usize = 0x0232_3df0;
const MAP_BIND_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40];
const MAP_UNBIND_INPUT: usize = 0x0232_2a20;
const MAP_UNBIND_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
const MAP_UNBIND_CHECK: [u8; 10] = [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0x79, 0x48, 0x00];
const MAP_DTOR_ENTRY: usize = 0x0232_2dc0;
const MAP_DTOR_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28];
const MAP_GET_CAM_SITE: usize = 0x0232_2ec3;
const MAP_GET_CAM_TARGET: usize = 0x0232_4020;
const MAP_GET_CAM_OLD: [u8; 5] = [0xE8, 0x58, 0x11, 0x00, 0x00];
const MAP_CENTER_CURSOR_SITE: usize = 0x0232_3392;
const MAP_ADD_TARGET_DELTA: usize = 0x022d_aac0;
const MAP_ADD_TARGET_DELTA_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x60];
const MAP_ZOOM_STEP_PIVOT: usize = 0x022d_af20;
const MAP_ZOOM_STEP_PIVOT_PROLOGUE: [u8; 12] = [0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xb9, 0xc0, 0x01, 0x00, 0x00, 0x00];
const MAP_SCREEN_NORM_TO_WORLD: usize = 0x022d_a8c0;
const MAP_SCREEN_NORM_TO_WORLD_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xce];
const MAP_SET_INTERIOR_MODE: usize = 0x022d_a980;
const MAP_SET_INTERIOR_MODE_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48];
const MAP_ON_DRAG_POST: usize = 0x022c_9be0;
const MAP_ON_DRAG_POST_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x40, 0xc4, 0xe2, 0x79];
const MAP_SET_CURSOR_NORM: usize = 0x0232_46d0;
const MAP_SET_CURSOR_NORM_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5];
const MAP_INIT_CURSOR: usize = 0x0232_4060;
const MAP_INIT_CURSOR_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48, 0x48, 0x89];
const MAP_SET_CURSOR_ACTIVE: usize = 0x0232_40c0;
const MAP_SET_CURSOR_ACTIVE_PROLOGUE: [u8; 8] = [0x48, 0x81, 0xc1, 0x59, 0x01, 0x00, 0x00, 0x45];
const MAP_MARK_PANNED: usize = 0x0232_4120;
const MAP_MARK_PANNED_PROLOGUE: [u8; 8] = [0x38, 0x91, 0x5b, 0x01, 0x00, 0x00, 0x75, 0x01];
const MAP_MGR_RESET_IDLE: usize = 0x022d_dfc0;
const MAP_MGR_RESET_IDLE_PROLOGUE: [u8; 8] = [0xc7, 0x81, 0xb8, 0x04, 0x00, 0x00, 0x00, 0x00];
/// The map counts as open while its handler updated this recently.
const MAP_UPDATE_STALE_US: u64 = 250_000;

const DEFAULT_MAP_DRAG_SENS: f32 = 2.5;
const MIN_MAP_DRAG_SENS: f32 = 0.05;
const MAX_MAP_DRAG_SENS: f32 = 50.0;
/// A press moves this far (squared, client pixels) before it is a drag.
const MAP_DRAG_THRESHOLD_SQ: i32 = 16;
/// A pulsed button is held at least this long and for this many polls of the pad.
const PULSE_MIN_US: u64 = 60_000;
const PULSE_MIN_POLLS: u32 = 2;
const PULSE_MAX_US: u64 = 150_000;

fn var_is(name: &str, value: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == value)
}

/// Touchpad pan pixel scale fallback when `RAYCAST_OK` is false (`27-cnf-kittygasm`).
const TOUCHPAD_MAP_PX: f32 = 960.0;

static ON: LazyLock<bool> = LazyLock::new(|| {
    (crate::modules::gameinput::mouse::mnk_enabled()
        || crate::modules::gameinput::playstation_touchpad_map_enabled())
        && !var_is("LARP_MAP_MOUSE", "0")
});
static WHEEL_INVERT: LazyLock<bool> = LazyLock::new(|| var_is("LARP_MAP_WHEEL_INVERT", "1"));
static DRAG_INVERT: LazyLock<bool> = LazyLock::new(|| var_is("LARP_MAP_DRAG_INVERT", "1"));
static DRAG_SENS: LazyLock<f32> = LazyLock::new(|| {
    std::env::var("LARP_MAP_DRAG_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_MAP_DRAG_SENS)
        .clamp(MIN_MAP_DRAG_SENS, MAX_MAP_DRAG_SENS)
});

/// The image, once the map hooks are in (0: not hooked).
static BASE: AtomicUsize = AtomicUsize::new(0);
/// Used only by the title's map hooks; input threads read `PUBLISHED_ACTIVE_US`.
static LIVE_MAP_HANDLER: AtomicUsize = AtomicUsize::new(0);
/// Zero means inactive; nonzero is the last confirmed active timestamp (µs).
static PUBLISHED_ACTIVE_US: AtomicU64 = AtomicU64::new(0);
/// Set while the 1-tap `M` map toggle macro is closing the world map via keyboard
/// so stray cursor motion/clicks cannot fight the KB return to gameplay (`PEG-21`).
static KB_RETURN_GUARD: AtomicBool = AtomicBool::new(false);
static ZOOM_OK: AtomicBool = AtomicBool::new(false);
static HELPERS_OK: AtomicBool = AtomicBool::new(false);
static RAYCAST_OK: AtomicBool = AtomicBool::new(false);
static LOGGED_ACTIVE: AtomicBool = AtomicBool::new(false);
static LOGGED_DRAG: AtomicBool = AtomicBool::new(false);
static LOGGED_ZOOM: AtomicBool = AtomicBool::new(false);

/// The Windows cursor over the window, as a share of its client area.
static CURSOR_NX: AtomicU32 = AtomicU32::new(0x3f00_0000);
static CURSOR_NY: AtomicU32 = AtomicU32::new(0x3f00_0000);
/// The mouse has moved on the open map: the map's cursor follows it.
static CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
static WHEEL_DELTA: AtomicI32 = AtomicI32::new(0);
static DRAG_STEP: Mutex<Option<DragStep>> = Mutex::new(None);
static INPUT_GENERATION: AtomicU64 = AtomicU64::new(0);
static UI: Mutex<Ui> = Mutex::new(Ui::new());

#[derive(Clone, Copy)]
struct GetterCaller {
    handler: u64,
    generation: u64,
}

impl GetterCaller {
    const NONE: Self = Self { handler: 0, generation: 0 };
}

thread_local! {
    /// Only the update hook calls the getter; a bind is not its caller.
    /// `map_get_cam_wrapper` moves this onto its own Rust stack frame so
    /// nested calls preserve their caller without `regs.ret` RSB poisoning.
    static GETTER_CALLER: Cell<GetterCaller> = const { Cell::new(GetterCaller::NONE) };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn now_us() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_micros() as u64
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// Convert the centered authored stage into the map camera's output pixels.
fn map_stage_to_output(point: [f32; 2], stage: (u32, u32), output: (u32, u32)) -> [f32; 2] {
    let (sw, sh) = (stage.0 as f32, stage.1 as f32);
    let scale = sw.min(sh * 16.0 / 9.0) / 3840.0;
    let ox = ((sw - sh * 16.0 / 9.0) * 0.5).max(0.0);
    let oy = ((sh - sw * 9.0 / 16.0) * 0.5).max(0.0);
    [
        (point[0] * scale + ox) * output.0 as f32 / sw,
        (point[1] * scale + oy) * output.1 as f32 / sh,
    ]
}

unsafe extern "C" fn map_hover_coordinates(regs: *mut Regs) {
    // The title passes a temporary stack copy in r8, leaving the cursor's
    // stored coordinates and its drawing unchanged.
    let at = unsafe { (*regs).r8 };
    let Some(&output) = larp_core::NATIVE_OUTPUT.get() else { return };
    let Some(stage) = larp_gpu::hud_layout::active_virtual_size()
        .or_else(|| crate::modules::d3d12x::selected_virtual_size(output)) else { return };
    if !ptr_ok(at) { return; }
    let point = at as *mut f32;
    let converted = map_stage_to_output(unsafe { [point.read(), point.add(1).read()] }, stage, output);
    unsafe { point.write(converted[0]); point.add(1).write(converted[1]); }
}

fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

fn bytes_match(base: usize, rva: usize, expected: &[u8]) -> bool {
    if rva.saturating_add(expected.len()) > image_size(base) {
        return false;
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct AlignedVec4([f32; 4]);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DragStep {
    prev_norm: [f32; 2],
    cur_norm: [f32; 2],
    dx_px: i32,
    dy_px: i32,
}

fn cursor_norm() -> [f32; 2] {
    [
        f32::from_bits(CURSOR_NX.load(Ordering::Relaxed)),
        f32::from_bits(CURSOR_NY.load(Ordering::Relaxed)),
    ]
}

// ---------------------------------------------------------------------------
// The title's map.
// ---------------------------------------------------------------------------

unsafe fn widget_from_holder(holder: u64) -> Option<u64> {
    if !ptr_ok(holder) {
        return None;
    }
    // SAFETY: a validated widget holder (`0x14530dc70` reads `+0x10`).
    let w = unsafe { ((holder + 0x10) as *const u64).read_unaligned() };
    ptr_ok(w).then_some(w)
}

unsafe fn is_widget_visible(w: u64) -> bool {
    if !ptr_ok(w) {
        return false;
    }
    // SAFETY: a validated `fwuiWidget*`: vtable pointer and visibility bytes
    // as `0x14530e200` and `0x142a2b0b9..0x142a2b0c9` read them.
    unsafe {
        let vtbl = (w as *const u64).read_unaligned();
        if !ptr_ok(vtbl) {
            return false;
        }
        let flags = ((w + 0x148) as *const u32).read_unaligned();
        (flags & 0x400) == 0 && ((w + 0x153) as *const u8).read() == 1 && ((w + 0x155) as *const u8).read() == 1
    }
}

/// `handler` is the map's input handler, active and bound to input.
unsafe fn is_map_handler_bound(base: usize, handler: u64) -> bool {
    if base == 0 || !ptr_ok(handler) {
        return false;
    }
    // SAFETY: pointer-validated; vtable `0x1461bae50`, the root behaviour's
    // active byte (`+0x3c`) and the live input binding (`+0x48`).
    unsafe {
        if (handler as *const u64).read_unaligned() != (base + MAP_INPUT_HANDLER_VTABLE) as u64 {
            return false;
        }
        if ((handler + 0x3c) as *const u8).read() == 0 {
            return false;
        }
        ptr_ok(((handler + 0x48) as *const u64).read_unaligned())
    }
}

/// An empty holder leaves visibility unknown until the getter returns.
///
/// # Safety
/// The map thread supplies a live, bound handler. Any `returned_cam` must be
/// the live camera returned by the getter in this call.
unsafe fn is_map_active_at(handler: u64, returned_cam: Option<u64>) -> Option<bool> {
    // SAFETY: the map thread owns the handler and its widget holder for this call.
    unsafe {
        let map_cam = if let Some(cam) = returned_cam {
            cam
        } else {
            let holder = ((handler + 0x30) as *const u64).read_unaligned();
            if holder == 0 {
                return None;
            }
            let Some(cam) = widget_from_holder(holder) else {
                return Some(false);
            };
            cam
        };
        Some(is_widget_visible(map_cam) && ptr_ok(((map_cam + 0x1c0) as *const u64).read_unaligned()))
    }
}

/// Whether the title's interactive world map is open and updating (and the
/// F10 menu is closed). Reads only the published atomic timestamp so input
/// polling never dereferences title pointers (`02-larpcity 1695952f`).
pub fn is_map_active() -> bool {
    let last = PUBLISHED_ACTIVE_US.load(Ordering::Acquire);
    last != 0 && !crate::settings::is_open() && now_us().saturating_sub(last) <= MAP_UPDATE_STALE_US
}

/// Marks a keyboard-initiated world-map return (`M` close macro) so stray map
/// mouse/touchpad events are suppressed until the map finishes closing (`PEG-21`).
pub(crate) fn set_kb_return_guard(active: bool) {
    KB_RETURN_GUARD.store(active, Ordering::Release);
}

#[cfg(test)]
pub(crate) fn kb_return_guard() -> bool {
    KB_RETURN_GUARD.load(Ordering::Acquire)
}

/// Guard check for the 1-tap `M` direct world-map toggle (`PEG-21`).
/// Blocks toggling during text input or while the phone / phone camera app is open,
/// blocks *opening* when another pause/shop/frontend menu is active, and permits
/// *closing* an already-open world map in one tap.
pub(crate) fn can_toggle_world_map(
    map_open: bool,
    menu_or_paused: bool,
    phone_open: bool,
    text_input_active: bool,
) -> bool {
    if text_input_active || phone_open {
        return false;
    }
    map_open || !menu_or_paused
}

fn publish_map_activity(active: bool) {
    let last = if active { now_us().max(1) } else { 0 };
    PUBLISHED_ACTIVE_US.store(last, Ordering::Release);
}

fn discard_map_inputs() {
    publish_map_activity(false);
    // Lock order: UI before DRAG_STEP. Advance generation under both locks so
    // no pulse, held button, or cursor ownership outlives its handler.
    let mut ui = lock(&UI);
    let mut drag = lock(&DRAG_STEP);
    *ui = Ui::new();
    *drag = None;
    WHEEL_DELTA.store(0, Ordering::Relaxed);
    CURSOR_ACTIVE.store(false, Ordering::Relaxed);
    INPUT_GENERATION.fetch_add(1, Ordering::Release);
}

fn forget_map() {
    discard_map_inputs();
    KB_RETURN_GUARD.store(false, Ordering::Release);
    LIVE_MAP_HANDLER.store(0, Ordering::Relaxed);
    GETTER_CALLER.set(GetterCaller::NONE);
}

/// # Safety
/// The hook supplies a live handler on the title's map thread.
unsafe fn observe_map_handler(handler: u64) -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(handler) {
        return false;
    }
    let owner = LIVE_MAP_HANDLER.load(Ordering::Relaxed);
    // SAFETY: the entry hook supplies the live handler for this image.
    if !unsafe { is_map_handler_bound(base, handler) } {
        if owner == handler as usize {
            forget_map();
        }
        return false;
    }
    if owner != handler as usize {
        discard_map_inputs();
        LIVE_MAP_HANDLER.store(handler as usize, Ordering::Relaxed);
    }
    // An empty holder neither cancels a held drag nor extends its lifetime.
    // SAFETY: the live handler is bound and owns the holder during this call.
    if let Some(active) = unsafe { is_map_active_at(handler, None) } {
        publish_map_activity(active);
    }
    true
}

unsafe extern "C" fn map_update_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let handler = unsafe { (*regs).rcx };
    // SAFETY: the update runs on the map thread with this handler live.
    let bound = unsafe { observe_map_handler(handler) };
    let caller = if bound {
        GetterCaller {
            handler,
            generation: INPUT_GENERATION.load(Ordering::Acquire),
        }
    } else {
        GetterCaller::NONE
    };
    GETTER_CALLER.set(caller);
}

unsafe extern "C" fn map_bind_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers on the map thread.
    unsafe { observe_map_handler((*regs).rcx) };
}

unsafe extern "C" fn map_unbind_or_dtor_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let handler = unsafe { (*regs).rcx as usize };
    if handler != 0 && LIVE_MAP_HANDLER.load(Ordering::Relaxed) == handler {
        forget_map();
    }
}

/// Before the title centres the map's cursor: put it where the mouse is.
unsafe extern "C" fn map_center_cursor_before(regs: *mut Regs) {
    if crate::settings::is_open() || !CURSOR_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: `callhook`'s saved volatile registers at `call MAP_SET_CURSOR_NORM`.
    let regs = unsafe { &*regs };
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(regs.rcx) || !ptr_ok(regs.rdx) {
        return;
    }
    let norm = cursor_norm();
    // SAFETY: `rdx` points to the call's `[f32; 4]` cursor buffer on the stack.
    unsafe {
        (regs.rdx as *mut [f32; 2]).write_unaligned(norm);
        if HELPERS_OK.load(Ordering::Relaxed) && ((regs.rcx + 0x159) as *const u8).read() == 0 {
            type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
            let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
            set_active(regs.rcx, 1);
        }
    }
}

/// Direct Win64 call-site wrapper for `MAP_GET_CAM_SITE`
/// (`0x142322EC3 -> 0x142324020`): verified 1-arg ABI `(rcx = holder) -> rax`
/// with no `rdx`/`r8`/`r9`/`xmm0..xmm5`/stack args; keeps balanced `CALL`/`RET`.
unsafe extern "win64" fn map_get_cam_wrapper(holder: u64) -> u64 {
    let caller = GETTER_CALLER.replace(GetterCaller::NONE);
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: verified target `0x142324020` with matching 1-GPR Win64 ABI.
    let orig: unsafe extern "win64" fn(u64) -> u64 =
        unsafe { std::mem::transmute(base + MAP_GET_CAM_TARGET) };
    let cam = unsafe { orig(holder) };
    map_cam_returned(cam, caller);
    cam
}

/// Client-pixel drag to a world delta for `MapCam::AddTargetDelta`, turned
/// by the map's heading and scaled by its zoom (`[MapCam + 0x314]`).
fn map_drag_world_delta(dx_px: i32, dy_px: i32, heading_deg: f32, zoom: f32, sens: f32, invert: bool) -> [f32; 2] {
    if dx_px == 0 && dy_px == 0 {
        return [0.0, 0.0];
    }
    let sign = if invert { -1.0 } else { 1.0 };
    let u = -(dx_px as f32) * sign;
    let v = (dy_px as f32) * sign;
    let safe_zoom = if zoom.is_finite() && zoom > 0.05 { zoom } else { 1.0 };
    let scale = sens / safe_zoom;
    let rad = if heading_deg.is_finite() { heading_deg.to_radians() } else { 0.0 };
    let (sin_h, cos_h) = rad.sin_cos();
    [(u * cos_h + v * sin_h) * scale, (v * cos_h - u * sin_h) * scale]
}

fn clamp_drag_ray_pair(prev_norm: [f32; 2], cur_norm: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let in_safe_viewport = |p: [f32; 2]| (0.02..=0.98).contains(&p[0]) && (0.12..=0.98).contains(&p[1]);
    if in_safe_viewport(prev_norm) && in_safe_viewport(cur_norm) {
        return (prev_norm, cur_norm);
    }
    let dnx = (cur_norm[0] - prev_norm[0]).clamp(-0.8, 0.8);
    let dny = (cur_norm[1] - prev_norm[1]).clamp(-0.7, 0.7);
    ([0.5 - 0.5 * dnx, 0.5 - 0.5 * dny], [0.5 + 0.5 * dnx, 0.5 + 0.5 * dny])
}

/// The world points under the drag's two cursor positions, through the
/// map's own screen-to-world call: the map moves exactly with the mouse.
unsafe fn raycast_map_drag_world_delta(
    base: usize,
    map_cam: u64,
    prev_norm: [f32; 2],
    cur_norm: [f32; 2],
    sens: f32,
    invert: bool,
) -> Option<[f32; 2]> {
    if !RAYCAST_OK.load(Ordering::Relaxed)
        || prev_norm == cur_norm
        || !prev_norm.iter().chain(cur_norm.iter()).all(|v| v.is_finite())
    {
        return None;
    }
    // SAFETY: `map_cam` is a live `MapCam*`; the call's prologue matched at install.
    unsafe {
        let vp_ctx = ((map_cam + 0x1c0) as *const u64).read_unaligned();
        if !ptr_ok(vp_ctx) {
            return None;
        }
        let z_plane = ((map_cam + 0x308) as *const f32).read_unaligned();
        if !z_plane.is_finite() {
            return None;
        }
        type NormToWorldFn = unsafe extern "C" fn(u64, *const [f32; 4], f32, *mut [f32; 4]) -> u8;
        let to_world: NormToWorldFn = std::mem::transmute(base + MAP_SCREEN_NORM_TO_WORLD);
        let (safe_prev, safe_cur) = clamp_drag_ray_pair(prev_norm, cur_norm);
        let a = AlignedVec4([safe_prev[0], safe_prev[1], 0.0, 0.0]);
        let b = AlignedVec4([safe_cur[0], safe_cur[1], 0.0, 0.0]);
        let mut wa = AlignedVec4([f32::NAN; 4]);
        let mut wb = AlignedVec4([f32::NAN; 4]);
        if to_world(vp_ctx, &a.0, z_plane, &mut wa.0) == 0 || to_world(vp_ctx, &b.0, z_plane, &mut wb.0) == 0 {
            return None;
        }
        let sign = if invert { -1.0 } else { 1.0 };
        let user_mul = (sens / DEFAULT_MAP_DRAG_SENS) * sign;
        let dx = (wa.0[0] - wb.0[0]) * user_mul;
        let dy = (wa.0[1] - wb.0[1]) * user_mul;
        if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0) || dx.hypot(dy) > 8_000.0 {
            return None;
        }
        Some([dx, dy])
    }
}

/// Turns the map's cursor on if it is off, as `MapInputHandler::OnInputEvent` does.
unsafe fn ensure_map_cursor_ready(base: usize, handler: u64) {
    if !HELPERS_OK.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: a live handler on the map's thread; prologues matched at install.
    unsafe {
        if ((handler + 0x159) as *const u8).read() == 0 {
            type InitCursorFn = unsafe extern "C" fn(u64);
            type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
            let init_cursor: InitCursorFn = std::mem::transmute(base + MAP_INIT_CURSOR);
            let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
            init_cursor(handler);
            set_active(handler, 1);
        }
    }
}

/// Stops a pan the title is easing toward, so the drag wins.
unsafe fn cancel_map_pan_lerp(map_cam: u64) {
    // SAFETY: a live `MapCam*` on the map's thread.
    unsafe {
        if ((map_cam + 0x350) as *const u32).read_unaligned() != 0 {
            ((map_cam + 0x350) as *mut u32).write_unaligned(0);
            ((map_cam + 0x478) as *mut u32).write_unaligned(0);
        }
    }
}

/// Tells the map it was panned or zoomed (its idle timer, the "panned" flag).
unsafe fn notify_map_pan_or_zoom(base: usize, handler: u64) {
    if !HELPERS_OK.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: pointers validated before each call; prologues matched at install.
    unsafe {
        let map_mgr = ((base + MAP_MGR) as *const u64).read_unaligned();
        if ptr_ok(map_mgr) {
            type ResetIdleFn = unsafe extern "C" fn(u64);
            let reset_idle: ResetIdleFn = std::mem::transmute(base + MAP_MGR_RESET_IDLE);
            reset_idle(map_mgr);
        }
        type MarkPannedFn = unsafe extern "C" fn(u64, u8);
        let mark_panned: MarkPannedFn = std::mem::transmute(base + MAP_MARK_PANNED);
        mark_panned(handler, 1);
    }
}

unsafe fn after_pan_or_zoom(base: usize, map_cam: u64, handler: u64) {
    if !HELPERS_OK.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: the caller's live `MapCam*` and handler; prologues matched at install.
    unsafe {
        ((map_cam + 0x48b) as *mut u8).write(2);
        type OnDragPostFn = unsafe extern "C" fn(u64);
        let on_drag_post: OnDragPostFn = std::mem::transmute(base + MAP_ON_DRAG_POST);
        on_drag_post(map_cam);
        notify_map_pan_or_zoom(base, handler);
    }
}

fn take_map_inputs() -> (Option<DragStep>, i32) {
    (lock(&DRAG_STEP).take(), WHEEL_DELTA.swap(0, Ordering::AcqRel))
}

/// The map's `MapCam` getter returned (on the title's map thread): put the
/// map's cursor where the mouse is, and apply the drag and the wheel.
fn map_cam_returned(rax: u64, caller: GetterCaller) {
    let GetterCaller { handler, generation } = caller;
    if handler == 0
        || LIVE_MAP_HANDLER.load(Ordering::Relaxed) != handler as usize
        || INPUT_GENERATION.load(Ordering::Acquire) != generation
    {
        return;
    }
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(rax) || (rax & 0x0f) != 0 {
        discard_map_inputs();
        return;
    }
    // SAFETY: this getter runs inside the map update on the same thread; `rax` is live.
    let active = unsafe { is_map_handler_bound(base, handler) && is_map_active_at(handler, Some(rax)) == Some(true) };
    if !active {
        discard_map_inputs();
        return;
    }
    publish_map_activity(true);
    if !LOGGED_ACTIVE.swap(true, Ordering::Relaxed) {
        tracing::info!("mouse and keyboard: the world map is open (mouse cursor, click, drag and wheel on it)");
    }
    // While the map is still opening, keep what was queued.
    // SAFETY: `rax` is a validated live `MapCam*`.
    if unsafe { ((rax + 0x450) as *const u32).read_unaligned() } != 0 {
        return;
    }
    let (drag_step, wheel_delta) = take_map_inputs();
    let mouse_cursor = CURSOR_ACTIVE.load(Ordering::Relaxed);
    if !mouse_cursor && drag_step.is_none() && wheel_delta == 0 {
        return;
    }

    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `handler` and `rax` are validated this frame, and every
        // helper's prologue matched at install.
        unsafe {
            if HELPERS_OK.load(Ordering::Relaxed) && mouse_cursor {
                ensure_map_cursor_ready(base, handler);
                // Keeps the cursor from locking onto a blip or pulling the map toward it.
                ((rax + 0x48b) as *mut u8).write(2);
                let norm = cursor_norm();
                type SetCursorNormFn = unsafe extern "C" fn(u64, *const [f32; 2]);
                type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
                let set_norm: SetCursorNormFn = std::mem::transmute(base + MAP_SET_CURSOR_NORM);
                let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
                set_norm(handler, &norm);
                set_active(handler, 1);
            }

            if let Some(drag) = drag_step {
                ensure_map_cursor_ready(base, handler);
                cancel_map_pan_lerp(rax);
                let (sens, invert) = (*DRAG_SENS, *DRAG_INVERT);
                let world = raycast_map_drag_world_delta(base, rax, drag.prev_norm, drag.cur_norm, sens, invert)
                    .unwrap_or_else(|| {
                        let heading = ((rax + 0x238) as *const f32).read_unaligned();
                        let zoom = ((rax + 0x314) as *const f32).read_unaligned();
                        map_drag_world_delta(drag.dx_px, drag.dy_px, heading, zoom, sens, invert)
                    });
                if world[0].is_finite() && world[1].is_finite() && (world[0] != 0.0 || world[1] != 0.0) {
                    let delta = AlignedVec4([world[0], world[1], 0.0, 0.0]);
                    type AddTargetDeltaFn = unsafe extern "C" fn(u64, *const [f32; 4]) -> u8;
                    let add_delta: AddTargetDeltaFn = std::mem::transmute(base + MAP_ADD_TARGET_DELTA);
                    let _ = add_delta(rax, &delta.0);
                    after_pan_or_zoom(base, rax, handler);
                    if !LOGGED_DRAG.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            dx_px = drag.dx_px,
                            dy_px = drag.dy_px,
                            world_dx = world[0],
                            world_dy = world[1],
                            "mouse and keyboard: map dragged"
                        );
                    }
                }
            }

            if wheel_delta != 0 && ZOOM_OK.load(Ordering::Relaxed) {
                ensure_map_cursor_ready(base, handler);
                cancel_map_pan_lerp(rax);
                let in_interior = ((rax + 0x3cc) as *const u8).read() != 0;
                if in_interior {
                    // Wheel down in an interior's view: back to the world map.
                    if wheel_delta < 0 && HELPERS_OK.load(Ordering::Relaxed) {
                        let map_mgr = ((base + MAP_MGR) as *const u64).read_unaligned();
                        let locked = ptr_ok(map_mgr) && ((map_mgr + 0x486) as *const u8).read() != 0;
                        if !locked {
                            type SetInteriorFn = unsafe extern "C" fn(u64, u8, u8);
                            type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
                            let set_interior: SetInteriorFn = std::mem::transmute(base + MAP_SET_INTERIOR_MODE);
                            let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
                            set_interior(rax, 0, 1);
                            set_active(handler, 1);
                            notify_map_pan_or_zoom(base, handler);
                        }
                    }
                } else {
                    let steps = (wheel_delta as f32 / 120.0).clamp(-12.0, 12.0);
                    let factor = 1.24_f32.powf(steps);
                    if factor.is_finite() && factor > 0.0 {
                        let [nx, ny] = cursor_norm();
                        let pivot = AlignedVec4([nx, ny, 0.0, 0.0]);
                        type ZoomStepPivotFn = unsafe extern "C" fn(u64, f32, *const [f32; 4]) -> u8;
                        let zoom_step: ZoomStepPivotFn = std::mem::transmute(base + MAP_ZOOM_STEP_PIVOT);
                        let _ = zoom_step(rax, factor, &pivot.0);
                        after_pan_or_zoom(base, rax, handler);
                        if !LOGGED_ZOOM.swap(true, Ordering::Relaxed) {
                            tracing::info!(wheel_delta, factor, nx, ny, "mouse and keyboard: map zoomed at the cursor");
                        }
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// The mouse on the map (the window's thread, and the pad's poll).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Press {
    A,
    B,
    X,
    LeftShoulder,
    RightShoulder,
    LeftTrigger,
    RightTrigger,
}

#[derive(Clone, Copy, Debug)]
struct Pulse {
    press: Press,
    start_us: u64,
    polls: u32,
}

/// One mouse button held on the map: where it went down and was last seen.
#[derive(Clone, Copy, Debug)]
struct Held {
    origin: (i32, i32),
    last: (i32, i32),
    last_norm: [f32; 2],
    dragged: bool,
}

#[derive(Debug)]
struct Ui {
    /// The map was open at the last look.
    on_map: bool,
    lmb: Option<Held>,
    mmb: Option<Held>,
    /// Buttons held when the map opened: theirs until let go.
    swallow_lmb: bool,
    swallow_mmb: bool,
    swallow_rmb: bool,
    pulses: Vec<Pulse>,
}

impl Ui {
    const fn new() -> Self {
        Self {
            on_map: false,
            lmb: None,
            mmb: None,
            swallow_lmb: false,
            swallow_mmb: false,
            swallow_rmb: false,
            pulses: Vec::new(),
        }
    }

    fn push(&mut self, press: Press, now: u64) {
        self.pulses.retain(|p| p.press != press);
        self.pulses.push(Pulse {
            press,
            start_us: now,
            polls: 0,
        });
    }

    /// Follows the map opening and closing; true while it is open.
    fn sync(&mut self, on_map: bool) -> bool {
        if on_map != self.on_map {
            *self = Self::new();
            self.on_map = on_map;
            if on_map {
                CURSOR_ACTIVE.store(false, Ordering::Relaxed);
            }
        }
        on_map
    }

    /// A move to `(x, y)`: the drag it makes, if any, from `prev_norm`.
    fn moved(&mut self, x: i32, y: i32, norm: [f32; 2]) -> Option<(i32, i32, [f32; 2])> {
        let mut out = None;
        for held in [self.lmb.as_mut(), self.mmb.as_mut()].into_iter().flatten() {
            let step = if held.dragged {
                Some((x - held.last.0, y - held.last.1, held.last_norm))
            } else {
                let (dx, dy) = (x - held.origin.0, y - held.origin.1);
                (dx * dx + dy * dy >= MAP_DRAG_THRESHOLD_SQ).then(|| {
                    held.dragged = true;
                    (dx, dy, held.last_norm)
                })
            };
            if held.dragged {
                held.last = (x, y);
                held.last_norm = norm;
            }
            // Both buttons dragging: one of them moves the map.
            if out.is_none() {
                out = step;
            }
        }
        out
    }

    /// Lets go of the buttons a move's `wparam` no longer has down. Without
    /// mouse capture a button let go outside the window sends that window no
    /// `WM_*BUTTONUP`, so the next move back inside is the first word of it (`#6921`).
    fn drop_released(&mut self, wparam: usize) {
        const MK_LBUTTON: usize = 0x0001;
        const MK_RBUTTON: usize = 0x0002;
        const MK_MBUTTON: usize = 0x0010;
        if wparam & MK_LBUTTON == 0 {
            self.lmb = None;
            self.swallow_lmb = false;
        }
        if wparam & MK_RBUTTON == 0 {
            self.swallow_rmb = false;
        }
        if wparam & MK_MBUTTON == 0 {
            self.mmb = None;
            self.swallow_mmb = false;
        }
    }
}

fn client_norm(hwnd: HWND, x: i32, y: i32) -> Option<[f32; 2]> {
    let mut rect = RECT::default();
    // SAFETY: a plain query on a live window.
    if unsafe { wm::GetClientRect(hwnd, &mut rect) } == 0 {
        return None;
    }
    let (w, h) = (rect.right - rect.left, rect.bottom - rect.top);
    (w > 0 && h > 0).then(|| [(x as f32 / w as f32).clamp(0.0, 1.0), (y as f32 / h as f32).clamp(0.0, 1.0)])
}

/// Captures the active map input generation before routing a message or gesture.
/// Returns `None` when the map is not currently active.
pub(crate) fn active_input_generation() -> Option<u64> {
    // Load generation before timestamp so a newer generation cannot pair with an older timestamp.
    let generation = INPUT_GENERATION.load(Ordering::Acquire);
    is_map_active().then_some(generation)
}

fn active_ui(mut ui: MutexGuard<'static, Ui>, generation: u64) -> Option<MutexGuard<'static, Ui>> {
    if generation != INPUT_GENERATION.load(Ordering::Relaxed) {
        return None;
    }
    let active = is_map_active();
    if !active || ui.on_map {
        return ui.sync(active).then_some(ui);
    }
    // Query held mouse buttons outside `UI` on map open.
    drop(ui);
    // SAFETY: plain key state queries.
    let down = |vk: i32| unsafe {
        windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState(vk) < 0
    };
    let (left, right, middle) = (down(0x01), down(0x02), down(0x04));
    ui = lock(&UI);
    if generation != INPUT_GENERATION.load(Ordering::Relaxed) || !is_map_active() {
        return None;
    }
    if !ui.on_map {
        ui.sync(true);
        ui.swallow_lmb = left;
        ui.swallow_rmb = right;
        ui.swallow_mmb = middle;
    }
    Some(ui)
}

fn queue_map_input(generation: u64, enqueue: impl FnOnce(&mut Option<DragStep>)) {
    let mut drag = lock(&DRAG_STEP);
    if generation == INPUT_GENERATION.load(Ordering::Relaxed) {
        enqueue(&mut drag);
    }
}

fn accumulate_drag(step: &mut Option<DragStep>, dx: i32, dy: i32, prev_norm: [f32; 2], cur_norm: [f32; 2]) {
    match step.as_mut() {
        Some(s) => {
            s.cur_norm = cur_norm;
            s.dx_px = s.dx_px.saturating_add(dx);
            s.dy_px = s.dy_px.saturating_add(dy);
        }
        None => {
            *step = Some(DragStep {
                prev_norm,
                cur_norm,
                dx_px: dx,
                dy_px: dy,
            })
        }
    }
}

/// The window's mouse messages (its thread). The title still gets them.
pub(crate) fn on_message(generation: u64, hwnd: HWND, message: u32, wparam: usize, lparam: isize) {
    if BASE.load(Ordering::Relaxed) == 0 || KB_RETURN_GUARD.load(Ordering::Acquire) {
        return;
    }
    let (x, y) = ((lparam & 0xffff) as i16 as i32, ((lparam >> 16) & 0xffff) as i16 as i32);
    let norm = match message {
        wm::WM_MOUSEMOVE | wm::WM_LBUTTONDOWN | wm::WM_MBUTTONDOWN => client_norm(hwnd, x, y),
        _ => None,
    };
    let invert_wheel = message == wm::WM_MOUSEWHEEL && *WHEEL_INVERT;
    let Some(mut ui) = active_ui(lock(&UI), generation) else {
        return;
    };
    let now = now_us();
    match message {
        wm::WM_MOUSEMOVE => {
            ui.drop_released(wparam);
            let Some(norm) = norm else {
                return;
            };
            CURSOR_NX.store(norm[0].to_bits(), Ordering::Relaxed);
            CURSOR_NY.store(norm[1].to_bits(), Ordering::Relaxed);
            CURSOR_ACTIVE.store(true, Ordering::Relaxed);
            if let Some((dx, dy, prev_norm)) = ui.moved(x, y, norm)
                && (dx != 0 || dy != 0)
            {
                queue_map_input(generation, |drag| accumulate_drag(drag, dx, dy, prev_norm, norm));
            }
        }
        wm::WM_LBUTTONDOWN | wm::WM_MBUTTONDOWN => {
            let norm = norm.unwrap_or_else(cursor_norm);
            CURSOR_NX.store(norm[0].to_bits(), Ordering::Relaxed);
            CURSOR_NY.store(norm[1].to_bits(), Ordering::Relaxed);
            CURSOR_ACTIVE.store(true, Ordering::Relaxed);
            let held = Some(Held {
                origin: (x, y),
                last: (x, y),
                last_norm: norm,
                dragged: false,
            });
            if message == wm::WM_LBUTTONDOWN {
                if !ui.swallow_lmb {
                    ui.lmb = held;
                }
            } else if !ui.swallow_mmb {
                ui.mmb = held;
            }
        }
        wm::WM_LBUTTONUP => {
            ui.swallow_lmb = false;
            if let Some(held) = ui.lmb.take()
                && !held.dragged
            {
                ui.push(Press::A, now);
            }
        }
        wm::WM_MBUTTONUP => {
            ui.swallow_mmb = false;
            if let Some(held) = ui.mmb.take()
                && !held.dragged
            {
                ui.push(Press::X, now);
            }
        }
        wm::WM_RBUTTONDOWN => {
            if !ui.swallow_rmb {
                ui.push(Press::B, now);
            }
        }
        wm::WM_RBUTTONUP => ui.swallow_rmb = false,
        wm::WM_XBUTTONDOWN => match (wparam >> 16) & 0xffff {
            1 => ui.push(Press::LeftShoulder, now),
            2 => ui.push(Press::RightShoulder, now),
            _ => {}
        },
        wm::WM_MOUSEWHEEL => {
            let delta = i32::from(((wparam >> 16) & 0xffff) as i16);
            let delta = if invert_wheel { -delta } else { delta };
            CURSOR_ACTIVE.store(true, Ordering::Relaxed);
            if ZOOM_OK.load(Ordering::Relaxed) {
                queue_map_input(generation, |_| {
                    WHEEL_DELTA.fetch_add(delta, Ordering::Relaxed);
                });
            } else if delta != 0 {
                // No zoom call: the triggers zoom, one notch a press.
                ui.push(if delta > 0 { Press::RightTrigger } else { Press::LeftTrigger }, now);
            }
        }
        _ => {}
    }
}

fn accumulate_touchpad_drag(slot: &mut Option<DragStep>, dnx: f32, dny: f32) {
    if !dnx.is_finite() || !dny.is_finite() || (dnx == 0.0 && dny == 0.0) {
        return;
    }
    let dx_px = (dnx * TOUCHPAD_MAP_PX).round() as i32;
    let dy_px = (dny * TOUCHPAD_MAP_PX).round() as i32;
    match slot.as_mut() {
        Some(s) => {
            s.cur_norm[0] = (s.cur_norm[0] + dnx).clamp(0.05, 0.95);
            s.cur_norm[1] = (s.cur_norm[1] + dny).clamp(0.15, 0.95);
            s.dx_px = s.dx_px.saturating_add(dx_px);
            s.dy_px = s.dy_px.saturating_add(dy_px);
        }
        None => {
            *slot = Some(DragStep {
                prev_norm: [0.5, 0.5],
                cur_norm: [(0.5 + dnx).clamp(0.05, 0.95), (0.5 + dny).clamp(0.15, 0.95)],
                dx_px,
                dy_px,
            });
        }
    }
}

fn center_touchpad_cursor() {
    CURSOR_ACTIVE.store(false, Ordering::Relaxed);
    CURSOR_NX.store(0.5_f32.to_bits(), Ordering::Relaxed);
    CURSOR_NY.store(0.5_f32.to_bits(), Ordering::Relaxed);
}

/// Queues a PlayStation capacitive touchpad pan delta (normalized viewport units)
/// for the active world map camera (`27-cnf-kittygasm`).
pub(crate) fn on_touchpad_drag(generation: u64, dnx: f32, dny: f32) {
    if BASE.load(Ordering::Acquire) == 0
        || KB_RETURN_GUARD.load(Ordering::Acquire)
        || !is_map_active()
    {
        return;
    }
    if !dnx.is_finite() || !dny.is_finite() || (dnx == 0.0 && dny == 0.0) {
        return;
    }
    queue_map_input(generation, |drag| {
        center_touchpad_cursor();
        accumulate_touchpad_drag(drag, dnx, dny);
    });
}

/// Queues a PlayStation capacitive touchpad pinch-zoom delta (`WM_MOUSEWHEEL`
/// units, 120 = 1 notch) pivoted around screen center on the active world map.
pub(crate) fn on_touchpad_zoom(generation: u64, delta: i32) {
    if BASE.load(Ordering::Acquire) == 0
        || delta == 0
        || KB_RETURN_GUARD.load(Ordering::Acquire)
        || !is_map_active()
    {
        return;
    }
    let delta = if *WHEEL_INVERT { -delta } else { delta };
    queue_map_input(generation, |_| {
        center_touchpad_cursor();
        if ZOOM_OK.load(Ordering::Relaxed) {
            WHEEL_DELTA.fetch_add(delta, Ordering::Relaxed);
        }
    });
}

/// The window lost the focus: no button-up messages are coming.
pub(crate) fn on_focus_lost() {
    let mut ui = lock(&UI);
    let on_map = ui.on_map;
    *ui = Ui::new();
    ui.on_map = on_map;
    *lock(&DRAG_STEP) = None;
    WHEEL_DELTA.store(0, Ordering::Relaxed);
}

/// The map's share of one poll of the pad: the clicks' pulses.
pub(crate) fn pad() -> MapPad {
    let mut pad = MapPad::default();
    if BASE.load(Ordering::Relaxed) == 0 {
        return pad;
    }
    let ui = lock(&UI);
    let generation = INPUT_GENERATION.load(Ordering::Relaxed);
    let Some(mut ui) = active_ui(ui, generation) else {
        return pad;
    };
    let now = now_us();
    ui.pulses.retain(|p| {
        let age = now.saturating_sub(p.start_us);
        age < PULSE_MAX_US && (age < PULSE_MIN_US || p.polls < PULSE_MIN_POLLS)
    });
    for p in &mut ui.pulses {
        p.polls += 1;
        match p.press {
            Press::A => pad.a = true,
            Press::B => pad.b = true,
            Press::X => pad.x = true,
            Press::LeftShoulder => pad.left_shoulder = true,
            Press::RightShoulder => pad.right_shoulder = true,
            Press::LeftTrigger => pad.left_trigger = true,
            Press::RightTrigger => pad.right_trigger = true,
        }
    }
    pad
}

/// Places the map hooks when the image is build 1.0.2.1.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet. Every
/// hook's prologue is checked inside the image first, so another build
/// gets no hook.
pub unsafe fn install(base: usize) {
    if !*ON {
        return;
    }
    if !bytes_match(base, MAP_UPDATE_ENTRY, &MAP_UPDATE_PROLOGUE)
        || !bytes_match(base, MAP_BIND_INPUT, &MAP_BIND_PROLOGUE)
        || !bytes_match(base, MAP_DTOR_ENTRY, &MAP_DTOR_PROLOGUE)
    {
        tracing::info!("mouse and keyboard: not build 1.0.2.1's map: no mouse on the map");
        return;
    }
    if std::env::var("LARP_EXPERIMENTAL_VIRTUAL_HUD").as_deref() == Ok("1")
        && larp_core::NATIVE_OUTPUT.get().is_some()
    {
        // SAFETY: this is a checked call site in the mapped image, before title threads start.
        if let Err(e) = unsafe { callhook::redirect_call(base + 0x0232_3009, base + 0x0232_4d50, map_hover_coordinates) } {
            tracing::warn!(error = %e, "virtual HUD: map hover coordinate hook not placed");
        } else {
            tracing::info!("virtual HUD: map hover coordinate hook installed");
        }
    }
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `hook_entry` checks the prologue.
    if let Err(e) = unsafe { callhook::hook_entry(base + MAP_UPDATE_ENTRY, &MAP_UPDATE_PROLOGUE, map_update_entered) } {
        BASE.store(0, Ordering::Release);
        tracing::warn!(error = %e, "mouse and keyboard: no mouse on the map (its update differs)");
        return;
    }
    // SAFETY: as above, each checked.
    unsafe {
        if let Err(e) = callhook::hook_entry(base + MAP_BIND_INPUT, &MAP_BIND_PROLOGUE, map_bind_entered) {
            tracing::warn!(error = %e, "mouse and keyboard: map bind hook not placed");
        }
        if bytes_match(base, MAP_UNBIND_INPUT, &MAP_UNBIND_CHECK)
            && let Err(e) = callhook::hook_entry(base + MAP_UNBIND_INPUT, &MAP_UNBIND_PROLOGUE, map_unbind_or_dtor_entered)
        {
            tracing::warn!(error = %e, "mouse and keyboard: map unbind hook not placed");
        }
        if let Err(e) = callhook::hook_entry(base + MAP_DTOR_ENTRY, &MAP_DTOR_PROLOGUE, map_unbind_or_dtor_entered) {
            tracing::warn!(error = %e, "mouse and keyboard: map destructor hook not placed");
        }
    }
    if !bytes_match(base, MAP_ADD_TARGET_DELTA, &MAP_ADD_TARGET_DELTA_PROLOGUE) {
        tracing::warn!("mouse and keyboard: the map's pan call differs: clicks only, no cursor, drag or wheel zoom");
        return;
    }
    // SAFETY: the caller's promise; `call_site` checks the exact 5-byte call
    // encoding before patching, and `BASE` is already stored with `Release`.
    if let Err(e) = unsafe {
        larp_loader::call_site(
            base + MAP_GET_CAM_SITE,
            &MAP_GET_CAM_OLD,
            map_get_cam_wrapper as *const () as usize,
        )
    } {
        tracing::warn!(error = %e, "mouse and keyboard: map cursor, drag and zoom off (call site differs)");
        return;
    }
    let zoom_ok = bytes_match(base, MAP_ZOOM_STEP_PIVOT, &MAP_ZOOM_STEP_PIVOT_PROLOGUE);
    ZOOM_OK.store(zoom_ok, Ordering::Release);
    let raycast_ok = bytes_match(base, MAP_SCREEN_NORM_TO_WORLD, &MAP_SCREEN_NORM_TO_WORLD_PROLOGUE);
    RAYCAST_OK.store(raycast_ok, Ordering::Release);
    let helpers_ok = bytes_match(base, MAP_SET_INTERIOR_MODE, &MAP_SET_INTERIOR_MODE_PROLOGUE)
        && bytes_match(base, MAP_ON_DRAG_POST, &MAP_ON_DRAG_POST_PROLOGUE)
        && bytes_match(base, MAP_SET_CURSOR_NORM, &MAP_SET_CURSOR_NORM_PROLOGUE)
        && bytes_match(base, MAP_INIT_CURSOR, &MAP_INIT_CURSOR_PROLOGUE)
        && bytes_match(base, MAP_SET_CURSOR_ACTIVE, &MAP_SET_CURSOR_ACTIVE_PROLOGUE)
        && bytes_match(base, MAP_MARK_PANNED, &MAP_MARK_PANNED_PROLOGUE)
        && bytes_match(base, MAP_MGR_RESET_IDLE, &MAP_MGR_RESET_IDLE_PROLOGUE);
    HELPERS_OK.store(helpers_ok, Ordering::Release);
    let cursor_kept = helpers_ok
        // SAFETY: the caller's promise; `redirect_call` checks the call's target.
        && match unsafe {
            callhook::redirect_call(base + MAP_CENTER_CURSOR_SITE, base + MAP_SET_CURSOR_NORM, map_center_cursor_before)
        } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!(error = %e, "mouse and keyboard: map cursor centring hook not placed");
                false
            }
        };
    tracing::info!(
        at = format_args!("{:#x}", PREFERRED + MAP_GET_CAM_SITE),
        zoom_ok,
        raycast_ok,
        helpers_ok,
        cursor_kept,
        drag_sens = *DRAG_SENS,
        "mouse and keyboard: map mouse hooks installed (click = A, drag pans, wheel zooms, right click = B)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_hud_map_hover_uses_output_coordinates() {
        assert_eq!(map_stage_to_output([1920.0, 1080.0], (5160, 2160), (3440, 1440)), [1720.0, 720.0]);
        assert_eq!(map_stage_to_output([0.0, 0.0], (5160, 2160), (3440, 1440)), [440.0, 0.0]);
        assert_eq!(map_stage_to_output([3840.0, 2160.0], (5160, 2160), (3440, 1440)), [3000.0, 1440.0]);
    }

    #[test]
    fn a_short_press_is_no_drag() {
        let mut ui = Ui::new();
        ui.lmb = Some(Held {
            origin: (100, 100),
            last: (100, 100),
            last_norm: [0.5, 0.5],
            dragged: false,
        });
        assert_eq!(ui.moved(102, 102, [0.5, 0.5]), None);
        assert!(!ui.lmb.unwrap().dragged);
    }

    #[test]
    fn a_long_move_drags_from_the_origin_then_steps() {
        let mut ui = Ui::new();
        ui.lmb = Some(Held {
            origin: (100, 100),
            last: (100, 100),
            last_norm: [0.1, 0.1],
            dragged: false,
        });
        assert_eq!(ui.moved(105, 100, [0.2, 0.1]), Some((5, 0, [0.1, 0.1])));
        assert_eq!(ui.moved(107, 103, [0.3, 0.2]), Some((2, 3, [0.2, 0.1])));
    }

    #[test]
    fn the_drag_turns_with_the_map() {
        let d = map_drag_world_delta(10, 0, 0.0, 1.0, 1.0, false);
        assert!((d[0] + 10.0).abs() < 1e-4 && d[1].abs() < 1e-4);
        let d = map_drag_world_delta(10, 0, 90.0, 1.0, 1.0, false);
        assert!(d[0].abs() < 1e-3 && (d[1] - 10.0).abs() < 1e-3);
    }

    static MAPMOUSE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn handler_switch_clears_cursor_and_rejects_stale_generation_and_getter() {
        let _guard = lock(&MAPMOUSE_TEST_LOCK);
        #[repr(align(16))]
        struct Cam([u8; 0x480]);
        let mut cam = Cam([0; 0x480]);
        cam.0[..8].copy_from_slice(&0x10000_u64.to_ne_bytes());
        cam.0[0x153] = 1;
        cam.0[0x155] = 1;
        cam.0[0x1c0..0x1c8].copy_from_slice(&0x20000_u64.to_ne_bytes());
        cam.0[0x450] = 1; // opening: keep inputs untouched
        let holder = [0_u64, 0, cam.0.as_ptr() as u64];
        let mut handler_a = [0_u64; 10];
        handler_a[0] = (PREFERRED + MAP_INPUT_HANDLER_VTABLE) as u64;
        handler_a[0x30 / 8] = holder.as_ptr() as u64;
        handler_a[0x38 / 8] = 1 << 32;
        handler_a[0x48 / 8] = 0x30000;
        let handler_b = handler_a;

        let prev_zoom = ZOOM_OK.swap(true, Ordering::Relaxed);
        BASE.store(PREFERRED, Ordering::Release);
        // SAFETY: `Regs` is plain integers.
        let mut regs: Regs = unsafe { std::mem::zeroed() };
        regs.rcx = handler_a.as_ptr() as u64;
        // SAFETY: valid aligned test fixture.
        unsafe { map_update_entered(&mut regs) };
        let gen_a = active_input_generation().expect("map active for handler A");
        let stale_caller = GetterCaller {
            handler: handler_a.as_ptr() as u64,
            generation: gen_a,
        };
        CURSOR_ACTIVE.store(true, Ordering::Relaxed);
        on_touchpad_drag(gen_a, 0.25, 0.0);
        on_touchpad_zoom(gen_a, 120);
        assert!(lock(&DRAG_STEP).is_some());

        // Switching to handler B discards inputs, clears CURSOR_ACTIVE, and bumps generation.
        regs.rcx = handler_b.as_ptr() as u64;
        // SAFETY: valid aligned test fixture.
        unsafe { map_bind_entered(&mut regs) };
        let gen_b = active_input_generation().expect("map active for handler B");
        assert_ne!(gen_a, gen_b);
        assert!(!CURSOR_ACTIVE.load(Ordering::Relaxed));
        assert_eq!(take_map_inputs(), (None, 0));

        // Stale generation callbacks are rejected; current generation accepted.
        on_touchpad_drag(gen_a, 0.25, 0.0);
        on_touchpad_zoom(gen_a, 120);
        assert_eq!(take_map_inputs(), (None, 0));
        on_touchpad_zoom(gen_b, 120);
        assert_ne!(WHEEL_DELTA.load(Ordering::Relaxed), 0);

        // Unbind and same-address rebind of handler A; delayed null getter from gen_a is ignored.
        regs.rcx = handler_b.as_ptr() as u64;
        unsafe { map_unbind_or_dtor_entered(&mut regs) };
        assert!(!is_map_active());
        regs.rcx = handler_a.as_ptr() as u64;
        unsafe { map_update_entered(&mut regs) };
        let gen_a2 = active_input_generation().expect("map rebound at same address");
        assert_ne!(gen_a, gen_a2);
        on_touchpad_zoom(gen_a2, 120);
        map_cam_returned(0, stale_caller);
        assert!(is_map_active());
        assert_ne!(take_map_inputs().1, 0);

        forget_map();
        ZOOM_OK.store(prev_zoom, Ordering::Relaxed);
        BASE.store(0, Ordering::Release);
    }

    #[test]
    fn map_toggle_and_kb_return_guards_respect_phone_menu_and_text_input() {
        let _guard = lock(&MAPMOUSE_TEST_LOCK);
        assert!(can_toggle_world_map(false, false, false, false));
        assert!(can_toggle_world_map(true, false, false, false));
        assert!(can_toggle_world_map(true, true, false, false));
        // Opening is blocked by a non-map pause/shop menu.
        assert!(!can_toggle_world_map(false, true, false, false));
        // Phone (incl. phone camera app) and text input always block toggling.
        assert!(!can_toggle_world_map(false, false, true, false));
        assert!(!can_toggle_world_map(true, false, true, false));
        assert!(!can_toggle_world_map(false, false, false, true));
        assert!(!can_toggle_world_map(true, false, false, true));

        set_kb_return_guard(true);
        assert!(kb_return_guard());
        forget_map();
        assert!(!kb_return_guard());
    }
}
