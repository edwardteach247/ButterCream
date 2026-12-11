//! Keeps the display and system awake only while the presentation window is
//! active and visible (ported from `04-jaxe`, GPL-3.0-or-later).
//!
//! Uses `SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED)`
//! on the window-owning thread (via [`crate::host::alt_enter`]), scoped to
//! [`super::host`]'s presentation HWND. Cleared on focus loss, hide, minimize,
//! and destroy. No timer or polling loop.

use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Foundation::HWND;
use windows::Win32::System::Power::{
    ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED, SetThreadExecutionState,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, IsIconic, IsWindowVisible, SIZE_MINIMIZED, WA_INACTIVE, WM_ACTIVATE,
    WM_DESTROY, WM_NCDESTROY, WM_SHOWWINDOW, WM_SIZE,
};

/// Posted when the presentation HWND is first known so the window thread can
/// apply the display request (the render thread must not own that state).
pub(crate) const WM_APP_DISPLAY_AWAKE: u32 = 0x8000 + 0x4E;

/// Whether this thread currently holds a display keep-awake request.
static DISPLAY_REQUIRED: AtomicBool = AtomicBool::new(false);

/// Pure policy: require the display/system awake only for the shown,
/// foreground, visible, non-minimized window.
pub(crate) fn want_display_required(
    shown: bool,
    foreground: bool,
    minimized: bool,
    visible: bool,
) -> bool {
    shown && foreground && !minimized && visible
}

fn display_state(
    message: u32,
    wparam: usize,
    shown: bool,
    foreground: bool,
    minimized: bool,
    visible: bool,
) -> Option<bool> {
    if !shown {
        return None;
    }
    match message {
        WM_APP_DISPLAY_AWAKE => Some(want_display_required(true, foreground, minimized, visible)),
        WM_ACTIVATE => {
            let active = (wparam & 0xFFFF) != WA_INACTIVE as usize;
            Some(want_display_required(true, active, minimized, visible))
        }
        WM_SIZE => {
            if wparam as u32 == SIZE_MINIMIZED {
                Some(false)
            } else {
                Some(want_display_required(true, foreground, false, visible))
            }
        }
        WM_SHOWWINDOW => {
            let becoming_visible = wparam != 0;
            Some(want_display_required(
                true,
                foreground,
                minimized,
                becoming_visible,
            ))
        }
        WM_DESTROY | WM_NCDESTROY => Some(false),
        _ => None,
    }
}

fn apply(want: bool) {
    if DISPLAY_REQUIRED.load(Ordering::Relaxed) == want {
        return;
    }
    let flags = if want {
        ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED
    } else {
        ES_CONTINUOUS
    };
    // SAFETY: documented flags for this thread's display/system execution state request.
    let previous = unsafe { SetThreadExecutionState(flags) };
    if previous.0 == 0 {
        tracing::warn!("display power request could not be updated");
        return;
    }
    DISPLAY_REQUIRED.store(want, Ordering::Relaxed);
}

fn window_facts(hwnd: HWND) -> (bool, bool, bool) {
    // SAFETY: queries desktop foreground/iconic/visibility state for our live HWND.
    unsafe {
        (
            GetForegroundWindow() == hwnd,
            IsIconic(hwnd).as_bool(),
            IsWindowVisible(hwnd).as_bool(),
        )
    }
}

/// Clears any outstanding keep-awake request on the calling thread.
#[allow(dead_code)]
pub(crate) fn clear_for_thread() {
    apply(false);
}

/// Called from [`crate::host::alt_enter`] on every window message. Returns
/// `true` if `message` was [`WM_APP_DISPLAY_AWAKE`] and handled exclusively.
pub(crate) fn on_window_message(
    hwnd: *mut std::ffi::c_void,
    message: u32,
    wparam: usize,
    shown_in: usize,
) -> bool {
    if shown_in == 0 || hwnd as usize != shown_in {
        return false;
    }
    if !matches!(
        message,
        WM_APP_DISPLAY_AWAKE | WM_ACTIVATE | WM_SIZE | WM_SHOWWINDOW | WM_DESTROY | WM_NCDESTROY
    ) {
        return false;
    }
    let hwnd = HWND(hwnd);
    let (foreground, minimized, visible) = window_facts(hwnd);
    if let Some(want) = display_state(message, wparam, true, foreground, minimized, visible) {
        apply(want);
    }
    message == WM_APP_DISPLAY_AWAKE
}

#[cfg(test)]
mod tests {
    use super::{WM_APP_DISPLAY_AWAKE, display_state, want_display_required};
    use windows::Win32::UI::WindowsAndMessaging::{
        SIZE_MINIMIZED, WA_ACTIVE, WA_CLICKACTIVE, WA_INACTIVE, WM_ACTIVATE, WM_DESTROY,
        WM_NCDESTROY, WM_SHOWWINDOW, WM_SIZE,
    };

    #[test]
    fn display_request_needs_shown_foreground_visible_and_not_minimized() {
        assert!(want_display_required(true, true, false, true));
        assert!(!want_display_required(true, true, true, true));
        assert!(!want_display_required(true, false, false, true));
        assert!(!want_display_required(false, true, false, true));
        assert!(!want_display_required(true, true, false, false));
    }

    #[test]
    fn message_transitions_drive_display_request() {
        let cases: &[(u32, usize, bool, bool, bool, bool, Option<bool>)] = &[
            (WM_ACTIVATE, WA_ACTIVE as usize, true, false, false, true, Some(true)),
            (WM_ACTIVATE, WA_CLICKACTIVE as usize, true, false, false, true, Some(true)),
            (WM_ACTIVATE, WA_INACTIVE as usize, true, true, false, true, Some(false)),
            (WM_ACTIVATE, WA_ACTIVE as usize, true, false, true, true, Some(false)),
            (WM_ACTIVATE, WA_ACTIVE as usize, false, true, false, true, None),
            (WM_SIZE, SIZE_MINIMIZED as usize, true, true, false, true, Some(false)),
            (WM_SIZE, 0, true, true, false, true, Some(true)),
            (WM_SIZE, 0, true, false, false, true, Some(false)),
            (WM_SHOWWINDOW, 0, true, true, false, true, Some(false)),
            (WM_SHOWWINDOW, 1, true, true, false, false, Some(true)),
            (WM_SHOWWINDOW, 1, true, false, false, false, Some(false)),
            (WM_APP_DISPLAY_AWAKE, 0, true, true, false, true, Some(true)),
            (WM_APP_DISPLAY_AWAKE, 0, true, true, false, false, Some(false)),
            (WM_DESTROY, 0, true, true, false, true, Some(false)),
            (WM_NCDESTROY, 0, true, true, false, true, Some(false)),
            (0x000F, 0, true, true, false, true, None),
        ];
        for (i, &(message, wparam, shown, foreground, minimized, visible, expected)) in
            cases.iter().enumerate()
        {
            assert_eq!(
                display_state(message, wparam, shown, foreground, minimized, visible),
                expected,
                "case {i}: message={message:#x} wparam={wparam}"
            );
        }
    }
}
