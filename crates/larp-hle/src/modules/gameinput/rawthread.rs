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
    GetRawInputBuffer, GetRawInputData, HRAWINPUT, MOUSE_MOVE_ABSOLUTE, RAWINPUT, RAWINPUTDEVICE,
    RAWINPUTHEADER, RAWMOUSE, RID_INPUT, RIDEV_INPUTSINK, RIM_TYPEMOUSE, RegisterRawInputDevices,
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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct RawBatch {
    dx: i32,
    dy: i32,
    moved: bool,
}

impl RawBatch {
    fn add(&mut self, dx: i32, dy: i32) {
        if dx == 0 && dy == 0 {
            return;
        }
        self.moved = true;
        self.dx = self.dx.wrapping_add(dx);
        self.dy = self.dy.wrapping_add(dy);
    }
}

/// Buffered raw mouse draining (`LARP_MOUSE_RAW_BATCH`, default ON for 2-8 kHz mice;
/// set `0|off|false|no` to disable).
fn batch_wanted_of(given: Option<&str>) -> bool {
    !given.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

fn batch_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| batch_wanted_of(std::env::var("LARP_MOUSE_RAW_BATCH").ok().as_deref()))
}

pub(super) fn raw_batch_enabled() -> bool {
    batch_wanted()
}

/// Decode one record without treating a short header, keyboard, or HID packet as RAWMOUSE.
fn add_raw_packet(batch: &mut RawBatch, bytes: &[u8]) -> Option<usize> {
    let header = bytes.get(..size_of::<RAWINPUTHEADER>())?;
    // SAFETY: complete header, unaligned load, no borrowed union fields.
    let header = unsafe { header.as_ptr().cast::<RAWINPUTHEADER>().read_unaligned() };
    let len = header.dwSize as usize;
    if len < size_of::<RAWINPUTHEADER>() || len > bytes.len() {
        return None;
    }
    if header.dwType == RIM_TYPEMOUSE {
        let offset = std::mem::offset_of!(RAWINPUT, data);
        let end = offset.checked_add(size_of::<RAWMOUSE>())?;
        let payload = bytes[..len].get(offset..end)?;
        // SAFETY: this mouse record includes the entire RAWMOUSE payload.
        let mouse = unsafe { payload.as_ptr().cast::<RAWMOUSE>().read_unaligned() };
        if (mouse.usFlags & MOUSE_MOVE_ABSOLUTE as u16) == 0 {
            batch.add(mouse.lLastX, mouse.lLastY);
        }
    }
    Some(len)
}

/// The return value counts records. The `size` parameter supplies capacity and
/// need not describe the bytes written on a successful `GetRawInputBuffer` call.
fn add_raw_records(batch: &mut RawBatch, mut bytes: &[u8], count: u32) -> Option<()> {
    for _ in 0..count {
        let len = add_raw_packet(batch, bytes)?;
        bytes = bytes.get(len.next_multiple_of(8)..)?;
    }
    Some(())
}

/// Bounded per-wake drain so focus changes and the reclaim timer keep running.
fn drain_raw_buffer(batch: &mut RawBatch) {
    #[repr(align(8))]
    struct Buffer([u8; 64 * 48]);
    let mut buf = Buffer([0; 64 * 48]);
    for _ in 0..4 {
        if !in_front() {
            return;
        }
        let mut size = buf.0.len() as u32;
        // SAFETY: aligned storage matching the supplied byte capacity.
        let count = unsafe {
            GetRawInputBuffer(
                buf.0.as_mut_ptr().cast(),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            )
        };
        if count == 0 || count == u32::MAX {
            return;
        }
        if add_raw_records(batch, &buf.0, count).is_none() {
            return;
        }
    }
}

fn raw_motion(lparam: isize, drain: bool) -> Option<(i32, i32)> {
    #[repr(align(8))]
    struct Packet([u8; 64]);
    let mut buf = Packet([0; 64]);
    let mut size = buf.0.len() as u32;
    // SAFETY: aligned storage and the handle passed with this `WM_INPUT`.
    let got = unsafe {
        GetRawInputData(
            lparam as HRAWINPUT,
            RID_INPUT,
            buf.0.as_mut_ptr().cast(),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    if got == u32::MAX {
        return None;
    }
    let mut batch = RawBatch::default();
    if let Some(bytes) = buf.0.get(..got as usize) {
        let _ = add_raw_packet(&mut batch, bytes);
    }
    if drain {
        drain_raw_buffer(&mut batch);
    }
    batch.moved.then_some((batch.dx, batch.dy))
}

unsafe extern "system" fn sink(hwnd: HWND, message: u32, wparam: usize, lparam: isize) -> isize {
    match message {
        wm::WM_INPUT => {
            if let Some((dx, dy)) = raw_motion(lparam, batch_wanted()) {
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

    #[test]
    fn raw_mouse_batch_is_default_on_and_bounds_short_packets_and_count() {
        assert!(batch_wanted_of(None));
        assert!(batch_wanted_of(Some("")));
        assert!(batch_wanted_of(Some("true")));
        assert!(batch_wanted_of(Some(" 1 ")));
        assert!(!batch_wanted_of(Some("0")));
        assert!(!batch_wanted_of(Some(" 0 ")));
        assert!(!batch_wanted_of(Some("off")));
        assert!(!batch_wanted_of(Some("FALSE")));
        assert!(!batch_wanted_of(Some("no")));

        let mut short_header = [0u8; size_of::<RAWINPUTHEADER>() - 1];
        short_header.fill(0xff);
        assert_eq!(add_raw_packet(&mut RawBatch::default(), &short_header), None);

        // Header claims mouse record, payload is truncated before end of RAWMOUSE.
        let mut short_payload = [0u8; size_of::<RAWINPUTHEADER>() + 4];
        let short_len = short_payload.len() as u32;
        short_payload[..4].copy_from_slice(&RIM_TYPEMOUSE.to_ne_bytes());
        short_payload[4..8].copy_from_slice(&short_len.to_ne_bytes());
        assert_eq!(add_raw_packet(&mut RawBatch::default(), &short_payload), None);

        // Non-mouse record skips cleanly without reading mouse fields.
        let mut keyboard = [0u8; size_of::<RAWINPUTHEADER>() + 8];
        let kb_len = keyboard.len() as u32;
        keyboard[..4].copy_from_slice(&1u32.to_ne_bytes());
        keyboard[4..8].copy_from_slice(&kb_len.to_ne_bytes());
        let mut batch = RawBatch::default();
        assert_eq!(add_raw_packet(&mut batch, &keyboard), Some(keyboard.len()));
        assert!(!batch.moved);

        // Valid relative mouse packet repeated twice; count > capacity fails cleanly.
        let mut packet = [0u8; size_of::<RAWINPUT>().next_multiple_of(8)];
        let x = std::mem::offset_of!(RAWINPUT, data) + std::mem::offset_of!(RAWMOUSE, lLastX);
        packet[..4].copy_from_slice(&RIM_TYPEMOUSE.to_ne_bytes());
        packet[4..8].copy_from_slice(&(size_of::<RAWINPUT>() as u32).to_ne_bytes());
        packet[x..x + 4].copy_from_slice(&3i32.to_ne_bytes());
        let storage = packet.repeat(2);
        for (count, result, dx, moved) in [
            (0, Some(()), 0, false),
            (1, Some(()), 3, true),
            (2, Some(()), 6, true),
            (3, None, 6, true),
        ] {
            let mut b = RawBatch::default();
            assert_eq!(add_raw_records(&mut b, &storage, count), result);
            assert_eq!((b.dx, b.moved), (dx, moved));
        }
    }
}
