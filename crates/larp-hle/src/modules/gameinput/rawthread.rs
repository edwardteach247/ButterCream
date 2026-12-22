//! `LARP_MOUSE_THREAD=1` (off by default for A/B): receives raw mouse input
//! on a dedicated `THREAD_PRIORITY_HIGHEST` message-only window (`RIDEV_INPUTSINK`)
//! so 1000-8000 Hz mouse packets do not wait behind the title's render loop.
//! Ported from `DropItLikeItsHot` (GPL-3.0-or-later; originally LarpCeption / Delusion).
//!
//! Windows allows only one raw mouse registration per process. While this thread
//! owns raw mouse input, `mouse::register_raw_mouse` delegates to [`take_over`]
//! instead of registering the game window HWND, while clicks, wheel, focus, and
//! hotkeys remain on the game window.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Once, OnceLock};

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::Input::{
    GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT,
    RIDEV_INPUTSINK, RIM_TYPEMOUSE, RegisterRawInputDevices,
};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

/// Re-registers raw input on this thread's message-only window.
const REGISTER_AGAIN: u32 = wm::WM_APP + 0x2c1;
/// Timer checking whether this thread still owns raw mouse input (`01-vodka ff08ad6`/`e9debac`).
const RAW_OWNER_TIMER: usize = 1;
const RAW_OWNER_CHECK_MS: u32 = 1000;
const RAW_OWNER_RECLAIM_MAX_STREAK: u8 = 3;
const RAW_OWNER_HEALTHY_RESET_TICKS: u8 = 2;
/// Foreground check cache window (µs) so high-rate packets avoid calling Win32 each packet.
const FRONT_CHECK_US: u64 = 4_000;

static OWNS: AtomicBool = AtomicBool::new(false);
static SINK: AtomicUsize = AtomicUsize::new(0);
static GAME_WINDOW: AtomicUsize = AtomicUsize::new(0);

pub(super) fn note_game_window(hwnd: HWND) {
    if !hwnd.is_null() {
        GAME_WINDOW.store(hwnd as usize, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MouseOwner {
    Ours,
    Other(usize),
    Unregistered,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OwnerAction {
    Keep,
    Wait,
    Reclaim,
    Yield,
}

#[derive(Default)]
struct ReclaimState {
    streak: u8,
    healthy_ticks: u8,
    parked_foreign: Option<usize>,
}

impl ReclaimState {
    fn step(
        &mut self,
        owner: &MouseOwner,
        game_window: usize,
        game_focused: bool,
        is_window: impl Fn(usize) -> bool,
    ) -> OwnerAction {
        match *owner {
            MouseOwner::Ours => {
                self.parked_foreign = None;
                if self.streak > 0 {
                    self.healthy_ticks = self.healthy_ticks.saturating_add(1);
                    if self.healthy_ticks >= RAW_OWNER_HEALTHY_RESET_TICKS {
                        self.streak = 0;
                        self.healthy_ticks = 0;
                    }
                }
                return OwnerAction::Keep;
            }
            MouseOwner::Other(0) => {
                self.parked_foreign = None;
                return OwnerAction::Yield;
            }
            _ => {}
        }
        if game_window == 0 {
            self.parked_foreign = None;
            return OwnerAction::Yield;
        }
        // An overlay that unregistered raw mouse input is done with it, window or not (#5182/#4069).
        if let Some(foreign) = self.parked_foreign
            && *owner != MouseOwner::Unregistered
            && is_window(foreign)
        {
            self.healthy_ticks = 0;
            return OwnerAction::Wait;
        }
        match *owner {
            MouseOwner::Other(hwnd) if hwnd != game_window => {
                self.healthy_ticks = 0;
                self.parked_foreign = Some(hwnd);
                if is_window(hwnd) {
                    OwnerAction::Wait
                } else {
                    self.reclaim_when_focused(game_focused)
                }
            }
            MouseOwner::Other(_) => {
                self.healthy_ticks = 0;
                self.reclaim_when_focused(game_focused)
            }
            MouseOwner::Unregistered => {
                self.healthy_ticks = 0;
                if self.parked_foreign.is_some() {
                    self.reclaim_when_focused(game_focused)
                } else {
                    OwnerAction::Yield
                }
            }
            MouseOwner::Ours => unreachable!(),
        }
    }

    fn reclaim_when_focused(&mut self, game_focused: bool) -> OwnerAction {
        if !game_focused {
            return OwnerAction::Wait;
        }
        if self.streak >= RAW_OWNER_RECLAIM_MAX_STREAK {
            self.parked_foreign = None;
            return OwnerAction::Yield;
        }
        self.parked_foreign = None;
        self.streak += 1;
        OwnerAction::Reclaim
    }
}

fn mouse_owner(devices: &[RAWINPUTDEVICE], ours: HWND) -> MouseOwner {
    let mouse = devices
        .iter()
        .find(|d| d.usUsagePage == 0x01 && d.usUsage == 0x02);
    match mouse {
        None => MouseOwner::Unregistered,
        Some(d) if d.hwndTarget == ours => MouseOwner::Ours,
        Some(d) => MouseOwner::Other(d.hwndTarget as usize),
    }
}

fn registered_raw_devices() -> Option<Vec<RAWINPUTDEVICE>> {
    use windows_sys::Win32::UI::Input::GetRegisteredRawInputDevices;
    let size = size_of::<RAWINPUTDEVICE>() as u32;
    let mut count = 0u32;
    // SAFETY: sizing query with null buffer.
    if unsafe { GetRegisteredRawInputDevices(std::ptr::null_mut(), &mut count, size) } == u32::MAX {
        return None;
    }
    let mut devices = vec![
        RAWINPUTDEVICE { usUsagePage: 0, usUsage: 0, dwFlags: 0, hwndTarget: std::ptr::null_mut() };
        count as usize
    ];
    if count > 0 {
        // SAFETY: buffer matches `count` elements of `RAWINPUTDEVICE`.
        if unsafe { GetRegisteredRawInputDevices(devices.as_mut_ptr(), &mut count, size) } == u32::MAX {
            return None;
        }
        devices.truncate(count as usize);
    }
    Some(devices)
}

fn window_alive(hwnd: usize) -> bool {
    // SAFETY: plain handle validity query.
    hwnd != 0 && unsafe { wm::IsWindow(hwnd as HWND) } != 0
}

fn check_raw_mouse_owner(ours: HWND, state: &mut ReclaimState) -> bool {
    let game_window = GAME_WINDOW.load(Ordering::Relaxed);
    // SAFETY: plain foreground window query.
    let game_focused = game_window != 0 && unsafe { wm::GetForegroundWindow() } as usize == game_window;
    let Some(devices) = registered_raw_devices() else {
        return true;
    };
    let owner = mouse_owner(&devices, ours);
    match state.step(&owner, game_window, game_focused, window_alive) {
        OwnerAction::Keep => {
            OWNS.store(true, Ordering::Release);
            true
        }
        OwnerAction::Wait => {
            OWNS.store(false, Ordering::Release);
            true
        }
        OwnerAction::Reclaim => {
            if register(ours) {
                OWNS.store(true, Ordering::Release);
                tracing::info!(attempt = state.streak, "mouse: reclaimed raw mouse input for dedicated thread");
                true
            } else {
                OWNS.store(false, Ordering::Release);
                tracing::warn!(error = %std::io::Error::last_os_error(), "mouse: failed to reclaim raw mouse input");
                false
            }
        }
        OwnerAction::Yield => {
            OWNS.store(false, Ordering::Release);
            tracing::warn!("mouse: another component took raw mouse input; dedicated thread yields");
            false
        }
    }
}

fn wanted_of(given: Option<&str>) -> bool {
    given.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted_of(std::env::var("LARP_MOUSE_THREAD").ok().as_deref()))
}

/// Starts the dedicated raw mouse thread when `LARP_MOUSE_THREAD=1` is set and
/// takes exclusive process ownership of raw mouse input. Returns `true` when the
/// thread owns raw mouse input (caller must NOT register the game HWND).
pub(super) fn take_over() -> bool {
    if !wanted() {
        return false;
    }
    static START: Once = Once::new();
    let mut first = false;
    START.call_once(|| {
        first = true;
        start();
    });
    if !OWNS.load(Ordering::Acquire) {
        return false;
    }
    if !first {
        // SAFETY: message to our own message-only window.
        unsafe { wm::PostMessageW(SINK.load(Ordering::Acquire) as HWND, REGISTER_AGAIN, 0, 0) };
    }
    true
}

/// Whether the dedicated raw mouse thread currently owns raw mouse input.
pub(super) fn owns() -> bool {
    OWNS.load(Ordering::Acquire)
}

fn register(hwnd: HWND) -> bool {
    let rid = RAWINPUTDEVICE {
        usUsagePage: 0x01,
        usUsage: 0x02,
        dwFlags: RIDEV_INPUTSINK,
        hwndTarget: hwnd,
    };
    // SAFETY: one valid RAWINPUTDEVICE for our message-only window.
    unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) != 0 }
}

fn in_front() -> bool {
    use std::cell::Cell;
    thread_local! {
        static LAST: Cell<(u64, bool)> = const { Cell::new((0, false)) };
    }
    let now = super::now();
    LAST.with(|last| {
        let (at, front) = last.get();
        if at != 0 && now.saturating_sub(at) < FRONT_CHECK_US {
            return front;
        }
        let front = super::host::focused();
        last.set((now.max(1), front));
        front
    })
}

fn raw_motion(lparam: isize) -> Option<(i32, i32)> {
    let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
    let mut size = size_of::<RAWINPUT>() as u32;
    // SAFETY: valid `WM_INPUT` `HRAWINPUT` handle and properly sized output struct.
    let got = unsafe {
        GetRawInputData(
            lparam as HRAWINPUT,
            RID_INPUT,
            raw.as_mut_ptr().cast(),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    if got == u32::MAX {
        return None;
    }
    // SAFETY: `GetRawInputData` initialized `raw`.
    let raw = unsafe { raw.assume_init() };
    if raw.header.dwType != RIM_TYPEMOUSE as u32 {
        return None;
    }
    // SAFETY: `dwType == RIM_TYPEMOUSE`.
    let m = unsafe { raw.data.mouse };
    if (m.usFlags & 1) != 0 {
        return None;
    }
    Some((m.lLastX, m.lLastY))
}

unsafe extern "system" fn sink(hwnd: HWND, message: u32, wparam: usize, lparam: isize) -> isize {
    match message {
        wm::WM_INPUT => {
            if let Some((dx, dy)) = raw_motion(lparam) {
                if in_front() {
                    let _ = std::panic::catch_unwind(|| super::mouse::thread_motion(dx, dy));
                }
            }
        }
        REGISTER_AGAIN => {
            if !register(hwnd) {
                tracing::warn!(
                    error = %std::io::Error::last_os_error(),
                    "mouse: raw input thread re-registration refused"
                );
            }
            return 0;
        }
        _ => {}
    }
    // SAFETY: default processing for our own message-only window.
    unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn start() {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(), &'static str>>(1);
    let spawned = std::thread::Builder::new()
        .name("larp raw mouse".into())
        .spawn(move || {
            // SAFETY: creates and pumps a private message-only window on this thread.
            unsafe {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
                let instance = GetModuleHandleW(std::ptr::null());
                let class: Vec<u16> = "LarpRawMouse\0".encode_utf16().collect();
                let wc = wm::WNDCLASSW {
                    lpfnWndProc: Some(sink),
                    hInstance: instance,
                    lpszClassName: class.as_ptr(),
                    ..std::mem::zeroed()
                };
                if wm::RegisterClassW(&wc) == 0 {
                    let _ = tx.send(Err("window class registration refused"));
                    return;
                }
                let hwnd = wm::CreateWindowExW(
                    0,
                    class.as_ptr(),
                    std::ptr::null(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    wm::HWND_MESSAGE,
                    std::ptr::null_mut(),
                    instance,
                    std::ptr::null(),
                );
                if hwnd.is_null() {
                    let _ = tx.send(Err("message-only window creation refused"));
                    return;
                }
                if !register(hwnd) {
                    wm::DestroyWindow(hwnd);
                    let _ = tx.send(Err("raw input registration refused"));
                    return;
                }
                SINK.store(hwnd as usize, Ordering::Release);
                OWNS.store(true, Ordering::Release);
                wm::SetTimer(hwnd, RAW_OWNER_TIMER, RAW_OWNER_CHECK_MS, None);
                let _ = tx.send(Ok(()));
                let mut reclaim = ReclaimState::default();
                let mut msg: wm::MSG = std::mem::zeroed();
                while wm::GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                    if msg.message == wm::WM_TIMER && msg.wParam == RAW_OWNER_TIMER {
                        if !check_raw_mouse_owner(hwnd, &mut reclaim) {
                            break;
                        }
                        continue;
                    }
                    wm::DispatchMessageW(&msg);
                }
                let _ = wm::KillTimer(hwnd, RAW_OWNER_TIMER);
                OWNS.store(false, Ordering::Release);
            }
        });
    if spawned.is_err() {
        tracing::warn!("mouse: raw input thread failed to spawn; keeping raw input on game window");
        return;
    }
    match rx.recv_timeout(std::time::Duration::from_secs(2)) {
        Ok(Ok(())) => tracing::info!(
            "mouse: raw mouse input on dedicated thread (LARP_MOUSE_THREAD=1); game window registers none"
        ),
        Ok(Err(why)) => tracing::warn!(why, "mouse: raw input thread did not start; using game window"),
        Err(_) => tracing::warn!("mouse: raw input thread timed out; using game window"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_mouse_thread_is_opt_in() {
        assert!(!wanted_of(None));
        assert!(!wanted_of(Some("0")));
        assert!(!wanted_of(Some("off")));
        assert!(!wanted_of(Some("")));
        assert!(wanted_of(Some("1")));
        assert!(wanted_of(Some(" On ")));
        assert!(wanted_of(Some("yes")));
    }

    #[test]
    fn reclaim_state_recovers_after_overlay_unregisters_or_closes() {
        let (game, overlay) = (0x2000usize, 0x9000usize);
        let mut s = ReclaimState::default();
        assert_eq!(s.step(&MouseOwner::Other(overlay), game, true, |h| h == overlay), OwnerAction::Wait);
        assert_eq!(s.step(&MouseOwner::Unregistered, game, false, |h| h == overlay), OwnerAction::Wait);
        assert_eq!(s.step(&MouseOwner::Unregistered, game, true, |h| h == overlay), OwnerAction::Reclaim);
        assert_eq!(s.streak, 1);
        assert_eq!(s.step(&MouseOwner::Ours, game, true, |_| true), OwnerAction::Keep);
        assert_eq!(s.step(&MouseOwner::Ours, game, true, |_| true), OwnerAction::Keep);
        assert_eq!(s.streak, 0);

        let mut contend = ReclaimState::default();
        for _ in 0..RAW_OWNER_RECLAIM_MAX_STREAK {
            assert_eq!(contend.step(&MouseOwner::Other(game), game, true, |_| false), OwnerAction::Reclaim);
        }
        assert_eq!(contend.step(&MouseOwner::Other(game), game, true, |_| false), OwnerAction::Yield);

        let mut fresh = ReclaimState::default();
        assert_eq!(fresh.step(&MouseOwner::Unregistered, game, true, |_| true), OwnerAction::Yield);
    }
}
