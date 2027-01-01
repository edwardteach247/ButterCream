//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first suspends it (its suspend
//! routines run, and it has a second to save) and then ends the process.
//! Closing the title's window does the same here; a new launch then starts
//! `larp` again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread::ThreadId;
use std::time::Duration;

use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

#[path = "input_method.rs"]
pub mod input_method;

type Routine = extern "system" fn(quiesced: u8, context: *mut c_void);

// Port of VIctory's constrained-before-quiesced delivery. A desktop host
// does not deliver the constrained notification on a title window close.
type Registration = (usize, Routine, usize);
struct Subscribers {
    entries: Vec<Registration>,
    running: Vec<(usize, ThreadId)>,
}
struct Notifications {
    subscribers: Mutex<Subscribers>,
    done: Condvar,
}
impl Notifications {
    const fn new() -> Self {
        Self { subscribers: Mutex::new(Subscribers { entries: Vec::new(), running: Vec::new() }), done: Condvar::new() }
    }

    fn register(&self, routine: Option<Routine>, context: *mut c_void, out: *mut usize) -> u32 {
        let Some(routine) = routine else { return ERROR_INVALID_PARAMETER };
        if out.is_null() { return ERROR_INVALID_PARAMETER; }
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut state = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the title provides room for its token; publish it before the callback can run.
        unsafe { out.write(id) };
        state.entries.push((id, routine, context as usize));
        0
    }

    fn unregister(&self, id: usize) {
        let me = std::thread::current().id();
        let mut state = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
        state.entries.retain(|entry| entry.0 != id);
        while state.running.iter().any(|t| t.0 == id && t.1 != me) {
            state = self.done.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn notify(&self) {
        let ids: Vec<_> = self.subscribers.lock().unwrap_or_else(|e| e.into_inner()).entries.iter().map(|e| e.0).collect();
        let me = std::thread::current().id();
        for id in ids {
            let mut state = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
            let Some((_, routine, context)) = state.entries.iter().find(|e| e.0 == id).copied() else { continue };
            state.running.push((id, me));
            drop(state);
            routine(1, context as *mut c_void);
            let mut state = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = state.running.iter().rposition(|v| *v == (id, me)) { state.running.swap_remove(i); }
            drop(state);
            self.done.notify_all();
        }
    }
}

static CONSTRAINED: Notifications = Notifications::new();
static ROUTINES: Notifications = Notifications::new();

fn constrain_then_suspend(constrained: &Notifications, suspend: &Notifications) {
    constrained.notify();
    suspend.notify();
}

#[cfg(test)]
mod suspend_tests {
    use super::*;

    #[test]
    fn constrain_precedes_quiesce_and_can_cancel_a_later_callback() {
        struct State { suspend: Notifications, cancel: usize, calls: Mutex<Vec<u8>> }
        extern "system" fn prepare(flag: u8, ctx: *mut c_void) {
            // SAFETY: these callbacks run on this test's thread while the state lives.
            let s = unsafe { &*ctx.cast::<State>() };
            s.calls.lock().unwrap().push(flag);
            s.suspend.unregister(s.cancel);
        }
        extern "system" fn save(flag: u8, ctx: *mut c_void) {
            // SAFETY: same caller-owned test context as `prepare`.
            unsafe { &*ctx.cast::<State>() }.calls.lock().unwrap().push(1 + flag);
        }
        let mut s = State { suspend: Notifications::new(), cancel: 0, calls: Default::default() };
        let ctx = std::ptr::from_mut(&mut s).cast();
        let constrained = Notifications::new();
        let mut id = 0;
        assert_eq!(constrained.register(Some(prepare), ctx, &mut id), 0);
        assert_eq!(s.suspend.register(Some(save), ctx, &mut s.cancel), 0);
        assert_eq!(s.suspend.register(Some(save), ctx, &mut id), 0);
        constrain_then_suspend(&constrained, &s.suspend);
        assert_eq!(*s.calls.lock().unwrap(), [1, 2]);
    }
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    ROUTINES.register(routine, context, registration)
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    ROUTINES.unregister(registration);
}

pub extern "system" fn RegisterAppConstrainedChangeNotification(
    routine: Option<Routine>, context: *mut c_void, registration: *mut usize,
) -> u32 {
    CONSTRAINED.register(routine, context, registration)
}

pub extern "system" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    CONSTRAINED.unregister(registration);
}

/// The window procedure a title window had before ours.
const TITLE_PROC: PCWSTR = w!("larp.wndproc");
/// Timer id and cadence for feeding RAGE's watchdog while Windows runs the
/// modal move/size loop (`WM_ENTERSIZEMOVE`..`WM_EXITSIZEMOVE`).
const SIZE_MOVE_TIMER_ID: usize = 0x0850;
const SIZE_MOVE_HEARTBEAT_MS: u32 = 1_000;
const WM_POPUPSYSTEMMENU: u32 = 0x0313;
const WM_POWERBROADCAST: u32 = 0x0218;
const PBT_POWERSETTINGCHANGE: usize = 0x8013;
const DEVICE_NOTIFY_WINDOW_HANDLE: u32 = 0;
const POWER_NOTIFY_PROP: PCWSTR = w!("larp.powernotify");

#[repr(C)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

// `GUID_CONSOLE_DISPLAY_STATE` = `{6fe69556-704a-47a0-8f24-c28d936fda47}` (`W37-C03`).
const GUID_CONSOLE_DISPLAY_STATE: Guid = Guid {
    data1: 0x6fe6_9556,
    data2: 0x704a,
    data3: 0x47a0,
    data4: [0x8f, 0x24, 0xc2, 0x8d, 0x93, 0x6f, 0xda, 0x47],
};

#[repr(C)]
struct PowerBroadcastSetting {
    power_setting: Guid,
    data_length: u32,
    data: [u8; 1],
}

fn guid_eq(a: &Guid, b: &Guid) -> bool {
    a.data1 == b.data1 && a.data2 == b.data2 && a.data3 == b.data3 && a.data4 == b.data4
}

static WATCHDOG_HEARTBEAT_FN: AtomicUsize = AtomicUsize::new(0);
/// Nesting depth of active modal move/size or menu loops (`B-09`).
static MODAL_LOOP_DEPTH: AtomicUsize = AtomicUsize::new(0);

fn enter_modal_loop(hwnd: HWND) {
    if MODAL_LOOP_DEPTH.fetch_add(1, Ordering::AcqRel) == 0 {
        larp_gpu::watchdog::set_title_window_held(true);
        // SAFETY: valid hooked window on its owning thread.
        unsafe { wm::SetTimer(hwnd, SIZE_MOVE_TIMER_ID, SIZE_MOVE_HEARTBEAT_MS, None) };
    }
}

fn exit_modal_loop(hwnd: HWND) {
    let prev = MODAL_LOOP_DEPTH.fetch_update(Ordering::AcqRel, Ordering::Acquire, |d| {
        Some(d.saturating_sub(1))
    });
    if prev == Ok(1) {
        // SAFETY: valid hooked window on its owning thread.
        unsafe { wm::KillTimer(hwnd, SIZE_MOVE_TIMER_ID) };
        larp_gpu::watchdog::set_title_window_held(false);
    }
}

/// Registers the title's watchdog heartbeat callback (`title+0x221_59F0`,
/// `extern "C" fn()`) fired once per second during `WM_ENTERSIZEMOVE` so
/// dragging/resizing a window for >30 s never trips RAGE's hang detector.
pub fn register_watchdog_heartbeat(fn_ptr: usize) {
    WATCHDOG_HEARTBEAT_FN.store(fn_ptr, Ordering::Release);
}

fn feed_watchdog_during_sizemove() {
    let raw = WATCHDOG_HEARTBEAT_FN.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: stored exclusively via `register_watchdog_heartbeat` with the
        // title's no-arg watchdog heartbeat entry point (`title+0x221_59F0`).
        let heartbeat: extern "C" fn() = unsafe { std::mem::transmute(raw) };
        heartbeat();
    }
}

/// Messages that launch Windows' modal system-menu loop on the title's window
/// thread, freezing frames and input until dismissed (`121-cointosser` `window.rs`).
fn is_modal_menu_message(message: u32, wparam: WPARAM) -> bool {
    match message {
        wm::WM_SYSCOMMAND => matches!(
            (wparam & 0xFFF0) as u32,
            wm::SC_KEYMENU | wm::SC_MOUSEMENU
        ),
        wm::WM_NCLBUTTONDOWN => wparam as u32 == wm::HTSYSMENU,
        wm::WM_NCRBUTTONDOWN | wm::WM_NCRBUTTONUP | WM_POPUPSYSTEMMENU => true,
        _ => false,
    }
}

fn is_stretch_mode() -> bool {
    std::env::var("LARP_STRETCH").is_ok_and(|v| v.trim() == "1")
}

fn is_windowed_resizable(hwnd: HWND) -> bool {
    // SAFETY: plain style query on a live window handle.
    let style = unsafe { wm::GetWindowLongPtrW(hwnd, wm::GWL_STYLE) } as u32;
    (style & wm::WS_CAPTION) != 0 && (style & wm::WS_THICKFRAME) != 0
}

fn frame_of(hwnd: HWND) -> Option<[i32; 2]> {
    let (mut win, mut client) = (RECT::default(), RECT::default());
    // SAFETY: plain geometry queries on a live window handle.
    let ok = unsafe {
        wm::GetWindowRect(hwnd, &mut win) != 0 && wm::GetClientRect(hwnd, &mut client) != 0
    };
    ok.then(|| {
        [
            ((win.right - win.left) - (client.right - client.left)).max(0),
            ((win.bottom - win.top) - (client.bottom - client.top)).max(0),
        ]
    })
}

fn picture_size() -> Option<[i32; 2]> {
    let (w, h) = larp_gpu::overlay::perf::output_size();
    let (w, h) = if w > 0 && h > 0 {
        (w, h)
    } else {
        larp_core::NATIVE_OUTPUT.get().copied()?
    };
    (w > 0 && h > 0).then_some([w as i32, h as i32])
}

/// Adjusts a `WM_SIZING` window rectangle so its client area keeps `picture`'s
/// aspect ratio (`09-darner` `window.rs:125-146`), preventing letterbox bars
/// that break Streamline DLSS-FG in non-stretch windowed mode.
fn in_shape(to: &RECT, edge: u32, picture: [i32; 2], frame: [i32; 2]) -> RECT {
    if picture[0] <= 0 || picture[1] <= 0 {
        return *to;
    }
    let [pw, ph] = picture.map(i64::from);
    let [fw, fh] = frame.map(|n| n.max(0));
    let [across, down] = [
        ((to.right - to.left) - fw).max(1) as i64,
        ((to.bottom - to.top) - fh).max(1) as i64,
    ];
    let by_width = match edge {
        wm::WMSZ_LEFT | wm::WMSZ_RIGHT => true,
        wm::WMSZ_TOP | wm::WMSZ_BOTTOM => false,
        _ => across * ph >= down * pw,
    };
    let [client_w, client_h] = if by_width {
        [across, (across * ph / pw).max(1)]
    } else {
        [(down * pw / ph).max(1), down]
    };
    let [total_w, total_h] = [client_w as i32 + fw, client_h as i32 + fh];
    let mut r = *to;
    match edge {
        wm::WMSZ_LEFT | wm::WMSZ_TOPLEFT | wm::WMSZ_BOTTOMLEFT => r.left = r.right - total_w,
        _ => r.right = r.left + total_w,
    }
    match edge {
        wm::WMSZ_TOP | wm::WMSZ_TOPLEFT | wm::WMSZ_TOPRIGHT => r.top = r.bottom - total_h,
        _ => r.bottom = r.top + total_h,
    }
    r
}

/// Whether `text` is the guest title's raw codename window title (`"Americas"`).
fn is_americas_title(text: &str) -> bool {
    text.trim().eq_ignore_ascii_case("Americas")
}

/// Reads up to 64 UTF-16 code units from a NUL-terminated string pointer and
/// reports whether it matches [`is_americas_title`].
unsafe fn is_americas_title_utf16(ptr: PCWSTR) -> bool {
    if ptr.is_null() {
        return false;
    }
    let mut buf = [0u16; 64];
    let mut len = 0usize;
    while len < buf.len() {
        // SAFETY: caller guarantees `ptr` is a valid NUL-terminated UTF-16 string.
        let ch = unsafe { *ptr.add(len) };
        if ch == 0 {
            break;
        }
        buf[len] = ch;
        len += 1;
    }
    if len == buf.len() {
        return false;
    }
    let text = String::from_utf16_lossy(&buf[..len]);
    is_americas_title(&text)
}

/// Reads up to 64 bytes from a NUL-terminated ANSI string pointer and reports
/// whether it matches [`is_americas_title`].
unsafe fn is_americas_title_ansi(ptr: PCSTR) -> bool {
    if ptr.is_null() {
        return false;
    }
    let mut buf = [0u8; 64];
    let mut len = 0usize;
    while len < buf.len() {
        // SAFETY: caller guarantees `ptr` is a valid NUL-terminated byte string.
        let b = unsafe { *ptr.add(len) };
        if b == 0 {
            break;
        }
        buf[len] = b;
        len += 1;
    }
    if len == buf.len() {
        return false;
    }
    std::str::from_utf8(&buf[..len]).is_ok_and(is_americas_title)
}

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = if parent.is_null() && width >= 320 && height >= 200 {
        restore_window_geom(x, y, width, height).unwrap_or_else(|| fit(parent, x, y, width, height))
    } else {
        fit(parent, x, y, width, height)
    };
    // SAFETY: `name` is the title's NUL-terminated UTF-16 window caption.
    let name = if parent.is_null()
        && (style & wm::WS_CHILD) == 0
        && unsafe { is_americas_title_utf16(name) }
    {
        w!("ButterCream")
    } else {
        name
    };
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    hwnd
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = if parent.is_null() && width >= 320 && height >= 200 {
        restore_window_geom(x, y, width, height).unwrap_or_else(|| fit(parent, x, y, width, height))
    } else {
        fit(parent, x, y, width, height)
    };
    // SAFETY: `name` is the title's NUL-terminated ANSI window caption.
    let name = if parent.is_null()
        && (style & wm::WS_CHILD) == 0
        && unsafe { is_americas_title_ansi(name) }
    {
        c"ButterCream".as_ptr().cast()
    } else {
        name
    };
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    hwnd
}

/// A console title sizes its window to its render target (
/// the title: 3840x2160 on a Series X), which can exceed the host's screen.
/// A top-level window larger than the work area is shrunk to fit, keeping
/// its proportions, and centred; what it shows is scaled to it (the swap
/// chain stretches).
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let fitted = fit_into(&area, width, height);
    if !parent.is_null() || known == 0 || fitted == (width, height) {
        return (x, y, width, height);
    }
    tracing::debug!(width, height, to = ?fitted, "title window: fitted to the screen");
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

/// Parses persisted `window_geom.ini` (`x,y,w,h`), rejecting malformed or tiny boxes.
fn parse_window_geom(text: &str) -> Option<(i32, i32, i32, i32)> {
    let raw = text.lines().find_map(|l| {
        let t = l.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with(';') {
            return None;
        }
        t.strip_prefix("window_geom")
            .and_then(|rest| rest.trim_start().strip_prefix('='))
            .map(str::trim)
            .or(Some(t))
    })?;
    let mut parts = raw.split(',').map(|p| p.trim().parse::<i32>().ok());
    let (Some(x), Some(y), Some(w), Some(h)) = (
        parts.next().flatten(),
        parts.next().flatten(),
        parts.next().flatten(),
        parts.next().flatten(),
    ) else {
        return None;
    };
    if parts.next().is_some() || w < 320 || h < 200 {
        return None;
    }
    Some((x, y, w, h))
}

fn format_window_geom(x: i32, y: i32, w: i32, h: i32) -> String {
    format!("window_geom = {x},{y},{w},{h}\n")
}

/// Clamps a saved window rectangle onto a live monitor work area so off-screen
/// windows (e.g. after disconnecting a monitor) always open visibly.
fn clamp_window_geom_to_work_area(
    (x, y, w, h): (i32, i32, i32, i32),
    work: RECT,
) -> (i32, i32, i32, i32) {
    let max_w = (work.right - work.left).max(320);
    let max_h = (work.bottom - work.top).max(200);
    let cw = w.clamp(320, max_w);
    let ch = h.clamp(200, max_h);
    let max_x = work.right - cw;
    let max_y = work.bottom - ch;
    let cx = x.clamp(work.left, max_x.max(work.left));
    let cy = y.clamp(work.top, max_y.max(work.top));
    (cx, cy, cw, ch)
}

fn restore_window_geom(
    _x: i32,
    _y: i32,
    _width: i32,
    _height: i32,
) -> Option<(i32, i32, i32, i32)> {
    use windows_sys::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromRect,
    };
    if std::env::var("LARP_DISPLAY_MODE")
        .ok()
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("borderless"))
    {
        return None;
    }
    let path = crate::settings::window_geom_path()?;
    let text = std::fs::read_to_string(path).ok()?;
    let geom @ (gx, gy, gw, gh) = parse_window_geom(&text)?;
    let probe = RECT {
        left: gx,
        top: gy,
        right: gx.saturating_add(gw),
        bottom: gy.saturating_add(gh),
    };
    let mut info = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        rcMonitor: RECT::default(),
        rcWork: RECT::default(),
        dwFlags: 0,
    };
    // SAFETY: queries the nearest live monitor for the saved rectangle.
    let ok = unsafe {
        let mon = MonitorFromRect(&probe, MONITOR_DEFAULTTONEAREST);
        !mon.is_null() && GetMonitorInfoW(mon, &mut info) != 0
    };
    if !ok {
        return None;
    }
    let clamped = clamp_window_geom_to_work_area(geom, info.rcWork);
    tracing::debug!(saved = ?geom, restored = ?clamped, "title window: restored window_geom.ini");
    Some(clamped)
}

fn save_window_geom_if_windowed(hwnd: HWND) {
    if !larp_gpu::is_title_window(hwnd) {
        return;
    }
    let Some(path) = crate::settings::window_geom_path() else {
        return;
    };
    let mut rc = RECT::default();
    // SAFETY: plain queries on the live top-level title window.
    let eligible = unsafe {
        let style = wm::GetWindowLongPtrW(hwnd, wm::GWL_STYLE) as u32;
        let framed = (style & (wm::WS_CAPTION | wm::WS_THICKFRAME)) != 0;
        framed
            && wm::IsIconic(hwnd) == 0
            && wm::IsZoomed(hwnd) == 0
            && wm::GetWindowRect(hwnd, &mut rc) != 0
    };
    if !eligible {
        return;
    }
    let w = rc.right.saturating_sub(rc.left);
    let h = rc.bottom.saturating_sub(rc.top);
    if w < 320 || h < 200 {
        return;
    }
    let content = format_window_geom(rc.left, rc.top, w, h);
    let tmp = path.with_extension("ini.tmp");
    if std::fs::write(&tmp, content.as_bytes()).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window this thread just created. The title's procedure is
    // stored before ours can run.
    let hooked = unsafe {
        let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        if title == 0 {
            false
        } else {
            wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
            wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
            let power_handle = {
                use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
                let user32 = GetModuleHandleW(w!("user32.dll"));
                let func = if !user32.is_null() {
                    GetProcAddress(user32, c"RegisterPowerSettingNotification".as_ptr().cast())
                } else {
                    None
                };
                if let Some(f) = func {
                    let reg: extern "system" fn(HWND, *const Guid, u32) -> *mut c_void =
                        std::mem::transmute(f);
                    reg(hwnd, &GUID_CONSOLE_DISPLAY_STATE, DEVICE_NOTIFY_WINDOW_HANDLE)
                } else {
                    std::ptr::null_mut()
                }
            };
            if !power_handle.is_null() {
                wm::SetPropW(hwnd, POWER_NOTIFY_PROP, power_handle);
            }
            let brush = wm::GetClassLongPtrW(hwnd, wm::GCLP_HBRBACKGROUND);
            tracing::debug!(
                brush = format_args!("{brush:#x}"),
                "title window: its class's background brush (erased black instead)"
            );
            true
        }
    };
    if !hooked {
        return;
    }
    larp_gpu::note_title_window(hwnd);
    super::theme::apply(hwnd);
    larp_gpu::apply_window_icon(hwnd);
    detach_ime(hwnd);
}

/// Detaches the Windows IME from `hwnd` so CJK input methods (MS Pinyin,
/// Sogou, etc.) never pop up candidate boxes or intercept WASD/Shift keys
/// during gameplay. Opt out with `LARP_IME_DETACH=0`.
fn detach_ime(hwnd: HWND) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        std::env::var("LARP_IME_DETACH").ok().as_deref().map(str::trim) != Some("0")
    });
    if !enabled || hwnd.is_null() {
        return;
    }
    #[link(name = "imm32")]
    unsafe extern "system" {
        fn ImmAssociateContextEx(hwnd: HWND, himc: *mut c_void, flags: u32) -> i32;
    }
    // SAFETY: `hwnd` is a valid window handle on this thread; passing a null
    // HIMC with flags=0 detaches the IME only from this window.
    unsafe {
        let _ = ImmAssociateContextEx(hwnd, std::ptr::null_mut(), 0);
    }
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // Both direct `WM_CLOSE` (`Process.CloseMainWindow`, `taskkill` without
    // `/F`) and system close commands can arrive for any hooked window. Only
    // a close addressed to the title's presentation window ends the title (`#2205`).
    let close_target = is_close_request(message, wparam) && larp_gpu::is_title_window(hwnd);
    if let Some(why) = close_request(message, wparam, close_target) {
        save_window_geom_if_windowed(hwnd);
        end_title(why, Box::new(|| {}));
        return 0;
    }
    // Alt/F10, title-bar icon click, or non-client right-click opens a modal
    // system menu loop on the title thread, freezing frames and input until
    // dismissed and tripping the 30 s hang detector.
    if is_modal_menu_message(message, wparam) {
        return 0;
    }
    // Keep RAGE's watchdog alive while Windows owns a modal drag/resize or menu loop (`B-09`).
    if message == wm::WM_ENTERSIZEMOVE || message == wm::WM_ENTERMENULOOP {
        enter_modal_loop(hwnd);
    } else if message == wm::WM_EXITSIZEMOVE {
        exit_modal_loop(hwnd);
        save_window_geom_if_windowed(hwnd);
    } else if message == wm::WM_EXITMENULOOP {
        exit_modal_loop(hwnd);
    } else if message == wm::WM_TIMER && wparam == SIZE_MOVE_TIMER_ID {
        feed_watchdog_during_sizemove();
        return 0;
    }
    // Lock client aspect ratio in non-stretch windowed mode so letterbox bars
    // never break Streamline DLSS-FG.
    if message == wm::WM_SIZING
        && lparam != 0
        && larp_gpu::is_title_window(hwnd)
        && !is_stretch_mode()
        && is_windowed_resizable(hwnd)
        && let (Some(picture), Some(frame)) = (picture_size(), frame_of(hwnd))
    {
        // SAFETY: `WM_SIZING` passes a mutable `RECT*` in `lparam`.
        let to = unsafe { &mut *(lparam as *mut RECT) };
        *to = in_shape(to, wparam as u32, picture, frame);
        return 1;
    }
    // Alt+Enter is the layer's (a console title has no such key): the
    // window the picture is shown in becomes a borderless one over its
    // monitor, or goes back.
    if message == wm::WM_SETTINGCHANGE {
        super::theme::apply_for_setting(hwnd, lparam);
    }
    if message == wm::WM_SETFOCUS {
        detach_ime(hwnd);
    }
    // Pause Streamline DLSS-G when Windows powers down the display (`W37-C03`).
    if message == WM_POWERBROADCAST && wparam == PBT_POWERSETTINGCHANGE && lparam != 0 {
        // SAFETY: `PBT_POWERSETTINGCHANGE` passes a valid `POWERBROADCAST_SETTING*` in `lparam`.
        let setting = unsafe { &*(lparam as *const PowerBroadcastSetting) };
        if guid_eq(&setting.power_setting, &GUID_CONSOLE_DISPLAY_STATE)
            && setting.data_length >= 4
        {
            // SAFETY: `data_length >= 4` guarantees a full `u32` payload at `setting.data`.
            let state = unsafe { (setting.data.as_ptr() as *const u32).read_unaligned() };
            larp_gpu::slfg::set_display_sleep(state == 0);
        }
    }
    if larp_gpu::reflex::handle_window_message(message) {
        return 0;
    }
    if larp_gpu::alt_enter(hwnd, message, wparam, lparam) {
        return 0;
    }
    // Never the title class's brush (often white) under the picture.
    if larp_gpu::erase_background(hwnd, message, wparam) {
        return 1;
    }
    if super::gameinput::mouse::handle_window_message(hwnd, message, wparam, lparam) {
        return 0;
    }
    // With `LARP_KEEP_ACTIVE=1`, keep focus-loss messages from the title (our
    // mouse handler above already saw them and released the cursor) so the game
    // does not pause on a second monitor (`62-linkoarts 95b9c6ef0`).
    if keep_active() && swallowed_when_kept(message, wparam) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::info!("title window: deactivation kept from the title (LARP_KEEP_ACTIVE=1); it does not pause on focus loss");
        }
        return 0;
    }
    // Rewrite late `SetWindowText("Americas")` calls on top-level title windows to `"ButterCream"`.
    let lparam = if message == wm::WM_SETTEXT
        && lparam != 0
        && unsafe { (wm::GetWindowLongPtrW(hwnd, wm::GWL_STYLE) as u32 & wm::WS_CHILD) == 0 }
        && unsafe { is_americas_title_utf16(lparam as PCWSTR) }
    {
        w!("ButterCream") as isize
    } else {
        lparam
    };
    // SAFETY: the procedure `hook` stored, called the way the system would.
    unsafe {
        let title = wm::GetPropW(hwnd, TITLE_PROC);
        if message == wm::WM_NCDESTROY {
            wm::KillTimer(hwnd, SIZE_MOVE_TIMER_ID);
            let power_handle = wm::RemovePropW(hwnd, POWER_NOTIFY_PROP);
            if !power_handle.is_null() {
                use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
                let user32 = GetModuleHandleW(w!("user32.dll"));
                if !user32.is_null()
                    && let Some(f) =
                        GetProcAddress(user32, c"UnregisterPowerSettingNotification".as_ptr().cast())
                {
                    let unreg: extern "system" fn(*mut c_void) -> i32 = std::mem::transmute(f);
                    let _ = unreg(power_handle);
                }
            }
            larp_gpu::window_destroyed(hwnd);
            larp_gpu::forget_title_window(hwnd);
            wm::RemovePropW(hwnd, TITLE_PROC);
        }
        let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
        wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
    }
}

/// Whether `message` is a direct close or a masked system close command (`#2205`).
fn is_close_request(message: u32, wparam: WPARAM) -> bool {
    message == wm::WM_CLOSE
        || (message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize)
}

/// Whether `LARP_KEEP_ACTIVE` is enabled (`1`, `on`, `true`, `yes`).
pub(crate) fn keep_active() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_KEEP_ACTIVE")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    })
}

/// Messages telling a window it lost foreground or keyboard focus; suppressed
/// from the title when [`keep_active`] is set. Activation and all other messages pass.
fn swallowed_when_kept(message: u32, wparam: WPARAM) -> bool {
    match message {
        wm::WM_ACTIVATEAPP => wparam == 0,
        wm::WM_ACTIVATE => (wparam & 0xFFFF) as u32 == wm::WA_INACTIVE,
        wm::WM_KILLFOCUS => true,
        _ => false,
    }
}

#[cfg(test)]
mod keep_active_tests {
    use super::*;

    #[test]
    fn only_deactivation_is_kept_from_the_title() {
        assert!(swallowed_when_kept(wm::WM_ACTIVATEAPP, 0));
        assert!(!swallowed_when_kept(wm::WM_ACTIVATEAPP, 1));
        assert!(swallowed_when_kept(wm::WM_ACTIVATE, wm::WA_INACTIVE as usize));
        assert!(swallowed_when_kept(wm::WM_ACTIVATE, (7 << 16) | wm::WA_INACTIVE as usize));
        assert!(!swallowed_when_kept(wm::WM_ACTIVATE, wm::WA_ACTIVE as usize));
        assert!(!swallowed_when_kept(wm::WM_ACTIVATE, wm::WA_CLICKACTIVE as usize));
        assert!(swallowed_when_kept(wm::WM_KILLFOCUS, 0));
        assert!(!swallowed_when_kept(wm::WM_SETFOCUS, 0));
        assert!(!swallowed_when_kept(wm::WM_SIZE, 0));
    }

    #[test]
    fn modal_menu_messages_are_suppressed() {
        assert!(is_modal_menu_message(wm::WM_SYSCOMMAND, wm::SC_KEYMENU as usize));
        assert!(is_modal_menu_message(wm::WM_SYSCOMMAND, wm::SC_MOUSEMENU as usize));
        assert!(is_modal_menu_message(wm::WM_SYSCOMMAND, (wm::SC_MOUSEMENU | 3) as usize));
        assert!(!is_modal_menu_message(wm::WM_SYSCOMMAND, wm::SC_MINIMIZE as usize));
        assert!(is_modal_menu_message(wm::WM_NCLBUTTONDOWN, wm::HTSYSMENU as usize));
        assert!(!is_modal_menu_message(wm::WM_NCLBUTTONDOWN, wm::HTCAPTION as usize));
        assert!(is_modal_menu_message(wm::WM_NCRBUTTONDOWN, 0));
        assert!(is_modal_menu_message(wm::WM_NCRBUTTONUP, 0));
        assert!(is_modal_menu_message(WM_POPUPSYSTEMMENU, 0));
    }

    #[test]
    fn window_geom_roundtrip_and_monitor_clamp() {
        let text = format_window_geom(100, 120, 1920, 1080);
        assert_eq!(parse_window_geom(&text), Some((100, 120, 1920, 1080)));
        assert_eq!(parse_window_geom("10, 20, 1280, 720"), Some((10, 20, 1280, 720)));
        assert_eq!(parse_window_geom("window_geom = 0,0,100,100"), None);
        assert_eq!(parse_window_geom("bad"), None);
        let work = RECT { left: 0, top: 0, right: 1920, bottom: 1040 };
        assert_eq!(
            clamp_window_geom_to_work_area((5000, -500, 2560, 1440), work),
            (0, 0, 1920, 1040)
        );
        assert_eq!(
            clamp_window_geom_to_work_area((1500, 800, 1280, 720), work),
            (640, 320, 1280, 720)
        );
    }

    #[test]
    fn wm_sizing_locks_aspect_ratio_across_all_edges_and_frames() {
        let frame = [16, 39];
        let pic = [16, 9];
        let base = RECT { left: 100, top: 100, right: 100 + 1600 + 16, bottom: 100 + 1200 + 39 };
        // Right edge drives width -> height follows 16:9 (1600 -> 900).
        let r = in_shape(&base, wm::WMSZ_RIGHT, pic, frame);
        assert_eq!((r.left, r.top, r.right - r.left - 16, r.bottom - r.top - 39), (100, 100, 1600, 900));
        // Left edge anchors right.
        let l = in_shape(&base, wm::WMSZ_LEFT, pic, frame);
        assert_eq!((l.right, l.bottom - l.top - 39), (base.right, 900));
        // Bottom edge drives height -> width follows 16:9 (1200 -> 2133).
        let b = in_shape(&base, wm::WMSZ_BOTTOM, pic, frame);
        assert_eq!((b.top, b.right - b.left - 16, b.bottom - b.top - 39), (100, 2133, 1200));
        // Top-left corner anchors bottom-right and uses dominant axis.
        let tl = in_shape(&base, wm::WMSZ_TOPLEFT, pic, frame);
        assert_eq!((tl.right, tl.bottom), (base.right, base.bottom));
        assert_eq!((tl.right - tl.left - 16, tl.bottom - tl.top - 39), (2133, 1200));
        // Zero picture leaves rectangle untouched.
        assert_eq!(in_shape(&base, wm::WMSZ_RIGHT, [0, 9], frame).bottom, base.bottom);
    }

    #[test]
    fn watchdog_heartbeat_registration_fires_callback() {
        static HITS: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn bump() {
            HITS.fetch_add(1, Ordering::Relaxed);
        }
        let before = HITS.load(Ordering::Relaxed);
        register_watchdog_heartbeat(bump as *const () as usize);
        feed_watchdog_during_sizemove();
        assert_eq!(HITS.load(Ordering::Relaxed), before + 1);
        register_watchdog_heartbeat(0);
    }
}

/// How a close asked of the window is logged when sent to the title's primary window.
fn close_request(message: u32, wparam: WPARAM, close_target: bool) -> Option<&'static str> {
    match message {
        wm::WM_SYSCOMMAND if close_target && wparam & 0xFFF0 == wm::SC_CLOSE as usize => Some("window closed"),
        wm::WM_CLOSE if close_target => Some("window closed (WM_CLOSE)"),
        _ => None,
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
static ENDING: AtomicBool = AtomicBool::new(false);

/// Whether the process is already shutting down (`end_title` was entered).
pub fn is_ending() -> bool {
    ENDING.load(Ordering::Relaxed)
}

pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    tracing::info!("title: constraining then suspending ({why})");
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("title: ending ({how})");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    let refused = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    let suspending = on_thread(std::thread::Builder::new(), move || {
        larp_tracy::thread_name("larp: title suspend routines");
        super::placement::title_thread();
        constrain_then_suspend(&CONSTRAINED, &ROUTINES);
        finish("suspended");
    });
    if !suspending {
        refused("no thread for the suspend routines");
        return;
    }
    on_thread(std::thread::Builder::new(), move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("did not finish suspending in time");
    });
}

/// Runs `run` on a fresh OS thread; returns `false` if Windows refuses creation
/// (commit exhaustion) instead of panicking inside the title's close call
/// (`W23A-10(b)`, ref `11-larp-rtx c79ae378`, `GPL-3.0-or-later`).
fn on_thread(thread: std::thread::Builder, run: impl FnOnce() + Send + 'static) -> bool {
    thread
        .spawn(run)
        .inspect_err(|error| tracing::error!(%error, "title: no thread to end it on"))
        .is_ok()
}

#[cfg(test)]
#[test]
fn a_refused_thread_is_reported_and_does_not_panic() {
    let (ran, runs) = std::sync::mpsc::channel();
    let refused = ran.clone();
    let huge = std::thread::Builder::new().stack_size(1 << 47);
    assert!(!on_thread(huge, move || refused.send("refused").unwrap()));
    assert!(on_thread(std::thread::Builder::new(), move || ran.send("ran").unwrap()));
    assert_eq!(runs.recv_timeout(Duration::from_secs(5)), Ok("ran"));
    assert!(runs.recv_timeout(Duration::from_millis(200)).is_err());
}

/// Set in the environment of a relaunched `larp`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "LARP_RELAUNCHED_FROM";

/// Starts `larp` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    relaunch_without_env(args, Vec::new());
}

/// Starts `larp` again with `args`, stripping `remove_env` variables so the
/// relaunched run re-reads settings files (`27-cnf-kittygasm ae21fca`).
pub(crate) fn relaunch_without_env(
    args: Vec<std::ffi::OsString>,
    remove_env: Vec<&'static str>,
) {
    use windows_sys::Win32::Foundation::{CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        for var in &remove_env {
            command.env_remove(var);
        }
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunch: started"),
        Err(e) => tracing::warn!(%e, "relaunch: failed, the title just ends"),
    }
    if duplicated && !me.is_null() {
        // Our duplicate: the child has its own inherited copy by now (or never started) (#4970).
        // SAFETY: a handle `DuplicateHandle` made for us above.
        unsafe { CloseHandle(me) };
    }
}

/// In a relaunched `larp`: waits (30 s at most) for the process it
/// replaces to be gone, so the two never share the title's files.
pub fn wait_for_previous() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

/// In PGO-instrumented builds (`-C profile-generate`), resets LLVM profile counters
/// once startup pipeline warmup hold finishes (`LARP_PGO_RESET_AFTER_WARM=0` disables)
/// so Stage 1 PGO captures pure gameplay hot paths without boot-compile bias.
pub fn register_pgo_warm_reset() {
    if !larp_core::pgo::is_instrumented() || !larp_gpu::bench_ipc::pgo_reset_enabled() {
        return;
    }
    larp_gpu::pipeline::on_warm_hold_ended(|| {
        let _ = larp_gpu::bench_ipc::reset_pgo_counters("warm_hold_ended");
    });
}

/// Hooks that run once when an orderly shutdown begins. `end` runs them
/// before `TerminateProcess`, which skips any cleanup after `run` returns.
static ORDERLY_SHUTDOWN: Mutex<Vec<Box<dyn FnOnce() + Send>>> = Mutex::new(Vec::new());
static ORDERLY_SHUTDOWN_RAN: AtomicBool = AtomicBool::new(false);

/// Registers `hook` to run once when an orderly shutdown begins, before the
/// process terminates (`02-larpcity` Safe Mode crash marker cleanup).
pub fn on_orderly_shutdown(hook: Box<dyn FnOnce() + Send>) {
    ORDERLY_SHUTDOWN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(hook);
}

/// Runs registered orderly-shutdown hooks once, in registration order.
pub fn run_orderly_shutdown_hooks() {
    if ORDERLY_SHUTDOWN_RAN.swap(true, Ordering::SeqCst) {
        return;
    }
    let hooks = std::mem::take(&mut *ORDERLY_SHUTDOWN.lock().unwrap_or_else(|e| e.into_inner()));
    for hook in hooks {
        hook();
    }
}

/// Default hard shutdown teardown deadline (`WL2-A5`, `skuza-oss/vodka #4875`).
const DEFAULT_EXIT_DEADLINE_MS: u64 = 5_000;

fn parse_exit_deadline_ms(raw: Option<&str>) -> Duration {
    let ms = raw
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .unwrap_or(DEFAULT_EXIT_DEADLINE_MS);
    Duration::from_millis(ms)
}

fn exit_deadline() -> Duration {
    parse_exit_deadline_ms(std::env::var("LARP_EXIT_DEADLINE_MS").ok().as_deref())
}

struct ExitWatchdog {
    cancel_tx: Option<std::sync::mpsc::Sender<()>>,
}

impl ExitWatchdog {
    fn start(deadline: Duration, on_timeout: impl FnOnce() + Send + 'static) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new()
            .name("larp-exit-watchdog".to_owned())
            .spawn(move || {
                if matches!(
                    rx.recv_timeout(deadline),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                ) {
                    on_timeout();
                }
            });
        Self {
            cancel_tx: Some(tx),
        }
    }
}

impl Drop for ExitWatchdog {
    fn drop(&mut self) {
        if let Some(tx) = self.cancel_tx.take() {
            let _ = tx.send(());
        }
    }
}

fn end() {
    let deadline = exit_deadline();
    let deadline_ms = deadline.as_millis() as u64;
    tracing::info!(deadline_ms, "lifecycle: exit watchdog armed (LARP_EXIT_DEADLINE_MS)");
    let _watchdog = ExitWatchdog::start(deadline, move || {
        tracing::error!(
            deadline_ms,
            "lifecycle: shutdown teardown exceeded exit deadline; forcing TerminateProcess(0)"
        );
        // SAFETY: last-resort exit guard so a hung teardown thread cannot orphan larp.exe.
        unsafe { TerminateProcess(GetCurrentProcess(), 0) };
    });
    // Clear Safe Mode crash markers and other cleanup hooks before TerminateProcess.
    run_orderly_shutdown_hooks();
    // Log if XeSS-FG owns presentation so teardown skips unsafe swapchain release (`01-vodka 54f97e2`).
    if larp_gpu::dlssfg::xess_presents() {
        tracing::info!("lifecycle: XeSS-FG active at process end; terminating cleanly via TerminateProcess");
    }
    // Stop pad rumble / haptics / adaptive triggers cleanly before terminating.
    super::gameinput::shutdown();
    // Wait out accepted async game-save commits before terminating (`01-vodka`).
    super::xgamesave::shutdown();
    // Compiled host pipelines kept for the next run.
    larp_gpu::pipeline::save_pipeline_cache();
    // A profile-recording build writes its profile now: TerminateProcess skips the exit hook (`794cf4c` / S-11).
    if let Some(written) = larp_core::pgo::write_profile() {
        tracing::info!("PGO profile written (status {written})");
    }
    drop(_watchdog);
    // SAFETY: ends this process, as the console ends a suspended title.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
}

#[cfg(test)]
mod exit_watchdog_tests {
    use super::*;

    #[test]
    fn exit_deadline_parser_uses_default_on_invalid_or_zero() {
        assert_eq!(parse_exit_deadline_ms(None), Duration::from_millis(5_000));
        assert_eq!(parse_exit_deadline_ms(Some("")), Duration::from_millis(5_000));
        assert_eq!(parse_exit_deadline_ms(Some("0")), Duration::from_millis(5_000));
        assert_eq!(parse_exit_deadline_ms(Some("-10")), Duration::from_millis(5_000));
        assert_eq!(parse_exit_deadline_ms(Some("bad")), Duration::from_millis(5_000));
        assert_eq!(parse_exit_deadline_ms(Some(" 2500 ")), Duration::from_millis(2_500));
    }

    #[test]
    fn exit_watchdog_cancels_when_dropped_and_fires_on_timeout() {
        let (cancel_tx, cancel_rx) = std::sync::mpsc::channel();
        {
            let _wd = ExitWatchdog::start(Duration::from_millis(120), move || {
                let _ = cancel_tx.send(true);
            });
        }
        assert!(cancel_rx.recv_timeout(Duration::from_millis(220)).is_err());

        let (fire_tx, fire_rx) = std::sync::mpsc::channel();
        let _wd = ExitWatchdog::start(Duration::from_millis(30), move || {
            let _ = fire_tx.send(true);
        });
        assert_eq!(fire_rx.recv_timeout(Duration::from_millis(500)), Ok(true));
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(RegisterAppConstrainedChangeNotification),
            hle_export!(UnregisterAppConstrainedChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
        ],
    }
}

#[cfg(test)]
mod erase_tests {
    use super::*;
    use windows_sys::Win32::Graphics::Gdi::{
        CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC, GetPixel,
        GetStockObject, PatBlt, ReleaseDC, SelectObject, WHITE_BRUSH, WHITENESS,
    };
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;

    extern "system" fn default_proc(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        // SAFETY: the system's default procedure for the test window.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    #[test]
    fn a_title_window_with_a_white_class_brush_is_erased_black() {
        // SAFETY: a class and a hidden window of this test's thread, a
        // memory device context, all released before the test ends.
        unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            let class_name = w!("larp-test-white-brush");
            let class = wm::WNDCLASSEXW {
                cbSize: size_of::<wm::WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(default_proc),
                hInstance: instance,
                hbrBackground: GetStockObject(WHITE_BRUSH),
                lpszClassName: class_name,
                ..std::mem::zeroed()
            };
            assert_ne!(wm::RegisterClassExW(&class), 0);
            let hwnd = super::CreateWindowExW(
                0,
                class_name,
                w!("larp test"),
                wm::WS_OVERLAPPEDWINDOW,
                0,
                0,
                96,
                72,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                instance,
                std::ptr::null(),
            );
            assert!(!hwnd.is_null());
            assert_eq!(
                wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC),
                window_proc as *const () as isize,
                "the layer's CreateWindowExW hooked the window"
            );
            let title = wm::GetPropW(hwnd, TITLE_PROC) as isize;
            assert_eq!(title, default_proc as *const () as isize);
            let screen = GetDC(hwnd);
            let dc = CreateCompatibleDC(screen);
            let bitmap = CreateCompatibleBitmap(screen, 96, 72);
            let old = SelectObject(dc, bitmap);

            assert_ne!(PatBlt(dc, 0, 0, 96, 72, WHITENESS), 0);
            let title = std::mem::transmute::<isize, wm::WNDPROC>(title);
            assert_ne!(
                wm::CallWindowProcW(title, hwnd, wm::WM_ERASEBKGND, dc as usize, 0),
                0
            );
            assert_ne!(
                GetPixel(dc, 4, 4),
                0,
                "the title's own procedure paints its class's (white) brush"
            );

            assert_ne!(PatBlt(dc, 0, 0, 96, 72, WHITENESS), 0);
            assert_eq!(wm::SendMessageW(hwnd, wm::WM_ERASEBKGND, dc as usize, 0), 1);
            assert_eq!(
                GetPixel(dc, 4, 4),
                0,
                "erased black through the layer's procedure"
            );

            SelectObject(dc, old);
            DeleteObject(bitmap);
            DeleteDC(dc);
            ReleaseDC(hwnd, screen);
            wm::DestroyWindow(hwnd);
            wm::UnregisterClassW(class_name, instance);
        }
    }

    #[test]
    fn americas_window_title_becomes_buttercream_on_top_level_only() {
        let read_title = |hwnd: HWND| -> String {
            let mut buf = [0u16; 64];
            // SAFETY: valid window handle created by this test.
            let n = unsafe { wm::GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32) };
            String::from_utf16_lossy(&buf[..n.max(0) as usize])
        };
        // SAFETY: registers a hidden class and windows on this thread, destroyed before return.
        unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            let class_name = w!("larp-test-title-rename");
            let class = wm::WNDCLASSEXW {
                cbSize: size_of::<wm::WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(default_proc),
                hInstance: instance,
                lpszClassName: class_name,
                ..std::mem::zeroed()
            };
            assert_ne!(wm::RegisterClassExW(&class), 0);

            let top_w = super::CreateWindowExW(
                0,
                class_name,
                w!("Americas"),
                wm::WS_OVERLAPPEDWINDOW,
                0,
                0,
                96,
                72,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                instance,
                std::ptr::null(),
            );
            assert!(!top_w.is_null());
            assert_eq!(read_title(top_w), "ButterCream");

            // Late `WM_SETTEXT` with `"americas"` is rewritten; other titles pass through.
            wm::SendMessageW(top_w, wm::WM_SETTEXT, 0, w!("  americas  ") as isize);
            assert_eq!(read_title(top_w), "ButterCream");
            wm::SendMessageW(top_w, wm::WM_SETTEXT, 0, w!("Other Title") as isize);
            assert_eq!(read_title(top_w), "Other Title");

            let top_a = super::CreateWindowExA(
                0,
                c"larp-test-title-rename".as_ptr().cast(),
                c"Americas".as_ptr().cast(),
                wm::WS_OVERLAPPEDWINDOW,
                0,
                0,
                96,
                72,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                instance,
                std::ptr::null(),
            );
            assert!(!top_a.is_null());
            assert_eq!(read_title(top_a), "ButterCream");

            let child = super::CreateWindowExW(
                0,
                class_name,
                w!("Americas"),
                wm::WS_CHILD,
                0,
                0,
                32,
                24,
                top_w,
                std::ptr::null_mut(),
                instance,
                std::ptr::null(),
            );
            assert!(!child.is_null());
            assert_eq!(read_title(child), "Americas");

            wm::DestroyWindow(child);
            wm::DestroyWindow(top_a);
            wm::DestroyWindow(top_w);
            wm::UnregisterClassW(class_name, instance);
        }
    }
}
