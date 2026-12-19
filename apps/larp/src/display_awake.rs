//! Process-exit RAII cleanup for display keep-awake state (`W12E-4b`).
//!
//! Per-HWND `SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED)`
//! is driven on the presentation window's thread by `larp-gpu::display_awake` (acquired on
//! focus/restore and cleared on blur/minimize/hide/destroy). This module ensures the
//! main runner thread always clears `SetThreadExecutionState(ES_CONTINUOUS)` on exit or
//! early error return.

#[cfg(windows)]
const ES_CONTINUOUS: u32 = 0x8000_0000;
#[cfg(windows)]
const ES_DISPLAY_REQUIRED: u32 = 0x0000_0002;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadExecutionState(es_flags: u32) -> u32;
}

/// Computes the Win32 `SetThreadExecutionState` bitmask for an active foreground window
/// versus an inactive/blurred/minimized/exiting state (`W12E-4b`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const fn execution_state_flags(focused: bool, minimized: bool, visible: bool) -> u32 {
    #[cfg(windows)]
    {
        if focused && !minimized && visible {
            ES_CONTINUOUS | ES_DISPLAY_REQUIRED
        } else {
            ES_CONTINUOUS
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (focused, minimized, visible);
        0
    }
}

/// Clears any `ES_DISPLAY_REQUIRED` state held by the calling thread.
pub fn clear_for_thread() {
    #[cfg(windows)]
    // SAFETY: documented Win32 power-state clear for the calling thread.
    unsafe {
        let _ = SetThreadExecutionState(ES_CONTINUOUS);
    }
}

/// RAII exit guard guaranteeing display keep-awake state is cleared when `run` returns.
pub struct ExitGuard;

impl ExitGuard {
    pub fn new() -> Self {
        Self
    }
}

impl Drop for ExitGuard {
    fn drop(&mut self) {
        clear_for_thread();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_awake_flags_require_focused_visible_unminimized_window() {
        #[cfg(windows)]
        {
            assert_eq!(execution_state_flags(true, false, true), ES_CONTINUOUS | ES_DISPLAY_REQUIRED);
            assert_eq!(execution_state_flags(false, false, true), ES_CONTINUOUS);
            assert_eq!(execution_state_flags(true, true, true), ES_CONTINUOUS);
            assert_eq!(execution_state_flags(true, false, false), ES_CONTINUOUS);
        }
        let guard = ExitGuard::new();
        drop(guard);
    }
}
