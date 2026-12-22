//! Focus-scoped Chinese IME bypass for gameplay (`W14E-1`, adapted from
//! `76-kestrel-next` `6d6403d`, GPL-3.0-or-later).
//!
//! Disassociates IMM from only the focused presentation window and switches
//! the calling window thread's keyboard layout to an already-installed English
//! (non-IME) layout via `ActivateKeyboardLayout(wanted, 0)` — **never**
//! `KLF_SETFORPROCESS`, `KLF_REORDER`, or loading/installing new layouts.
//! Restores the original thread keyboard layout and IMM context on
//! `WM_KILLFOCUS`, `WM_ACTIVATE(WA_INACTIVE)`, `WM_ACTIVATEAPP(0)`, `WM_CLOSE`,
//! `WM_DESTROY`, and `WM_NCDESTROY`.
//!
//! Opt out with `LARP_KEEP_IME=1` (or `LARP_IME_DETACH=0`). Automatically
//! skipped under Wine where IMM/TSF handling differs.

#[cfg(windows)]
mod imp {
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId};
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        ActivateKeyboardLayout, GetFocus, GetKeyboardLayout, GetKeyboardLayoutList, HKL,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowThreadProcessId, PostMessageW, SC_CLOSE, WA_INACTIVE, WM_ACTIVATE, WM_ACTIVATEAPP,
        WM_APP, WM_CLOSE, WM_DESTROY, WM_IME_NOTIFY, WM_IME_SETCONTEXT, WM_INPUTLANGCHANGE,
        WM_KILLFOCUS, WM_NCDESTROY, WM_SETFOCUS, WM_SYSCOMMAND,
    };

    type Himc = *mut c_void;

    #[link(name = "imm32")]
    unsafe extern "system" {
        fn ImmAssociateContext(hwnd: HWND, himc: Himc) -> Himc;
        fn ImmGetContext(hwnd: HWND) -> Himc;
        fn ImmIsIME(hkl: HKL) -> i32;
        fn ImmReleaseContext(hwnd: HWND, himc: Himc) -> i32;
    }

    const REFRESH: u32 = WM_APP + 0x4D;
    const COOKIE: usize = 0x4243_494D; // "BCIM"
    const IMN_SETOPENSTATUS: usize = 0x0008;
    const LANG_CHINESE: usize = 0x04;
    const LANG_ENGLISH: usize = 0x09;
    const US_ENGLISH: usize = 0x0409;

    static ACTIVE_HWND: AtomicUsize = AtomicUsize::new(0);

    fn on_wine() -> bool {
        static WINE: OnceLock<bool> = OnceLock::new();
        *WINE.get_or_init(|| {
            let ntdll: [u16; 10] = [
                b'n' as u16, b't' as u16, b'd' as u16, b'l' as u16, b'l' as u16,
                b'.' as u16, b'd' as u16, b'l' as u16, b'l' as u16, 0,
            ];
            // SAFETY: NUL-terminated static DLL name and export name.
            unsafe {
                let h = GetModuleHandleW(ntdll.as_ptr());
                !h.is_null() && GetProcAddress(h, c"wine_get_version".as_ptr().cast()).is_some()
            }
        })
    }

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let keep_ime = std::env::var("LARP_KEEP_IME")
                .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
            let detach_off = std::env::var("LARP_IME_DETACH")
                .is_ok_and(|v| v.trim() == "0");
            !keep_ime && !detach_off && !on_wine()
        })
    }

    pub(super) fn is_chinese(layout: HKL) -> bool {
        // PRIMARYLANGID(LOWORD(hkl)); covers Simplified & Traditional Chinese,
        // including modern TSF layouts where `ImmIsIME` may return 0.
        (layout as usize & 0x03FF) == LANG_CHINESE
    }

    pub(super) fn pick_english(layouts: &[HKL], is_ime: impl Fn(HKL) -> bool) -> Option<HKL> {
        layouts
            .iter()
            .copied()
            .filter(|&h| (h as usize & 0x03FF) == LANG_ENGLISH && !is_ime(h))
            .min_by_key(|&h| (h as usize & 0xFFFF) != US_ENGLISH)
    }

    fn loaded_english() -> Option<HKL> {
        // Never call `LoadKeyboardLayoutW` (Windows 8+ can alter the system list).
        let mut list = [null_mut(); 64];
        // SAFETY: `list` holds exactly `list.len()` handles.
        let n = unsafe { GetKeyboardLayoutList(list.len() as i32, list.as_mut_ptr()) };
        let count = (n.max(0) as usize).min(list.len());
        pick_english(&list[..count], |h| {
            // SAFETY: handle just returned by `GetKeyboardLayoutList`.
            unsafe { ImmIsIME(h) != 0 }
        })
    }

    fn attached(hwnd: HWND) -> bool {
        // SAFETY: called on the HWND's owning thread; balances `ImmGetContext`
        // with `ImmReleaseContext`.
        unsafe {
            let ctx = ImmGetContext(hwnd);
            if ctx.is_null() {
                return false;
            }
            ImmReleaseContext(hwnd, ctx);
            true
        }
    }

    #[derive(Clone, Copy)]
    struct Session {
        hwnd: HWND,
        detached: Himc,
        switched: Option<(HKL, HKL)>,
    }

    impl Session {
        fn enter(hwnd: HWND, original: HKL) -> Self {
            // Disassociate only this window's HIMC (never mutate shared context flags).
            // SAFETY: focused live HWND owned by this thread.
            let detached = unsafe { ImmAssociateContext(hwnd, null_mut()) };
            let mut switched = None;
            if let Some(wanted) = loaded_english() {
                // SAFETY: thread-local only (`flags = 0`, NEVER `KLF_SETFORPROCESS`).
                let before = unsafe { ActivateKeyboardLayout(wanted, 0) };
                if !before.is_null() && before != wanted {
                    switched = Some((before, wanted));
                }
            }
            let mut state = Self {
                hwnd,
                detached,
                switched,
            };
            state.ensure_direct();
            let direct = !attached(hwnd);
            // SAFETY: query calling thread's active layout.
            let now = unsafe { GetKeyboardLayout(0) };
            tracing::info!(
                original = format_args!("{:04x}", original as usize & 0xFFFF),
                current = format_args!("{:04x}", now as usize & 0xFFFF),
                english_layout = switched.is_some(),
                direct_input = direct,
                "game input: focus-scoped Chinese IME bypass active (LARP_KEEP_IME=1 disables)"
            );
            state
        }

        fn ensure_direct(&mut self) {
            if attached(self.hwnd) {
                // SAFETY: focused live HWND owned by this thread.
                let prior = unsafe { ImmAssociateContext(self.hwnd, null_mut()) };
                if self.detached.is_null() {
                    self.detached = prior;
                }
            }
        }

        fn still_selected(&self, current: HKL) -> bool {
            // Respect a manual switch to another IME (e.g. Japanese) during play.
            is_chinese(current) || self.switched.is_some_and(|(_, chosen)| chosen == current)
        }

        fn leave(self) {
            // Restore only what we switched/detached if the user did not replace it.
            // SAFETY: still inside the window proc on the owning thread, before destroy completes.
            unsafe {
                if let Some((before, chosen)) = self.switched
                    && GetKeyboardLayout(0) == chosen
                {
                    ActivateKeyboardLayout(before, 0);
                }
                if !self.detached.is_null() && !attached(self.hwnd) {
                    ImmAssociateContext(self.hwnd, self.detached);
                }
            }
            tracing::debug!("game input: restored input layout/context after focus loss");
        }
    }

    thread_local! {
        static HELD: Cell<Option<Session>> = const { Cell::new(None) };
        static CHANGING: Cell<bool> = const { Cell::new(false) };
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Action {
        Ignore,
        Later,
        Check,
        Release,
    }

    pub(super) fn action(message: u32, wp: usize) -> Action {
        action_with_keep_active(message, wp, crate::modules::lifecycle::keep_active())
    }

    fn action_with_keep_active(message: u32, wp: usize, keep_active: bool) -> Action {
        match message {
            REFRESH if wp == COOKIE => Action::Check,
            WM_SETFOCUS => Action::Check,
            WM_IME_SETCONTEXT if wp != 0 => Action::Later,
            WM_IME_NOTIFY if wp == IMN_SETOPENSTATUS => Action::Later,
            WM_INPUTLANGCHANGE => Action::Later,
            WM_ACTIVATE if (wp & 0xFFFF) == WA_INACTIVE as usize => {
                if keep_active { Action::Ignore } else { Action::Release }
            }
            WM_ACTIVATEAPP if wp == 0 => {
                if keep_active { Action::Ignore } else { Action::Release }
            }
            WM_ACTIVATE | WM_ACTIVATEAPP => Action::Later,
            WM_KILLFOCUS => {
                if keep_active { Action::Ignore } else { Action::Release }
            }
            WM_CLOSE | WM_DESTROY | WM_NCDESTROY => Action::Release,
            WM_SYSCOMMAND if (wp & 0xFFF0) == SC_CLOSE as usize => Action::Release,
            _ => Action::Ignore,
        }
    }

    fn post(hwnd: HWND) {
        if hwnd.is_null() || !enabled() {
            return;
        }
        let mut owner = 0u32;
        // SAFETY: safe query; skips windows owned by other processes or already destroyed.
        if unsafe {
            GetWindowThreadProcessId(hwnd, &mut owner) == 0 || owner != GetCurrentProcessId()
        } {
            return;
        }
        // SAFETY: private message carrying a constant cookie, no pointers.
        let _ = unsafe { PostMessageW(hwnd, REFRESH, COOKIE, 0) };
    }

    /// Processes focus/IME/destroy messages on the game window's owning thread.
    /// Returns `true` only for our private `REFRESH` cookie message.
    pub(super) fn handle(hwnd: HWND, message: u32, wp: usize) -> bool {
        let op = action(message, wp);
        if op == Action::Ignore || hwnd.is_null() {
            return false;
        }
        let ours = message == REFRESH;
        let hwnd_addr = hwnd as usize;
        if op == Action::Check {
            ACTIVE_HWND.store(hwnd_addr, Ordering::Release);
        }
        let is_active = ACTIVE_HWND.load(Ordering::Acquire) == hwnd_addr;
        if !enabled()
            || CHANGING.get()
            || (!is_active && HELD.get().is_none_or(|s| s.hwnd != hwnd))
        {
            return ours;
        }
        // SAFETY: plain owning-thread check.
        if unsafe { GetWindowThreadProcessId(hwnd, null_mut()) != GetCurrentThreadId() } {
            return ours;
        }
        if op == Action::Later && is_active {
            post(hwnd);
            return false;
        }
        // SAFETY: `GetFocus` checks only the calling thread's input queue.
        let focused = || is_active && unsafe { GetFocus() == hwnd };
        CHANGING.set(true);
        let mut saved = HELD.take();
        if op == Action::Check && focused() {
            if let Some(old) = saved
                && old.hwnd != hwnd
            {
                old.leave();
                saved = None;
            }
            // SAFETY: reads calling thread's active keyboard layout.
            let current = unsafe { GetKeyboardLayout(0) };
            if let Some(s) = &mut saved {
                if s.still_selected(current) {
                    s.ensure_direct();
                } else {
                    s.leave();
                    saved = None;
                }
            } else if is_chinese(current) {
                saved = Some(Session::enter(hwnd, current));
            }
            if !focused()
                && let Some(s) = saved.take()
            {
                s.leave();
            }
        } else if let Some(s) = saved
            && s.hwnd == hwnd
        {
            s.leave();
            saved = None;
            if matches!(message, WM_DESTROY | WM_NCDESTROY) {
                let _ = ACTIVE_HWND.compare_exchange(hwnd_addr, 0, Ordering::AcqRel, Ordering::Relaxed);
            }
        }
        HELD.set(saved);
        CHANGING.set(false);
        ours
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn chinese_language_detection_covers_simplified_and_traditional() {
            let hkl = |v: usize| v as HKL;
            assert!(is_chinese(hkl(0x0804_0804))); // zh-CN
            assert!(is_chinese(hkl(0x0404_0404))); // zh-TW
            assert!(is_chinese(hkl(0x0C04_0C04))); // zh-HK
            assert!(!is_chinese(hkl(0x0409_0409))); // en-US
            assert!(!is_chinese(hkl(0x0411_0411))); // ja-JP
        }

        #[test]
        fn pick_english_prefers_us_non_ime_layout() {
            let hkl = |v: usize| v as HKL;
            let zh = hkl(0x0804_0804);
            let uk = hkl(0x0809_0809);
            let us_ime = hkl(0xE001_0409);
            let us = hkl(0x0409_0409);
            assert_eq!(pick_english(&[zh, uk, us_ime, us], |h| h == us_ime), Some(us));
            assert_eq!(pick_english(&[zh, uk, us_ime], |h| h == us_ime), Some(uk));
            assert_eq!(pick_english(&[zh, us_ime], |h| h == us_ime), None);
        }

        #[test]
        fn message_actions_scope_bypass_to_focus_and_release_on_loss_or_destroy() {
            assert_eq!(action(REFRESH, COOKIE), Action::Check);
            assert_eq!(action(REFRESH, 0), Action::Ignore);
            assert_eq!(action(WM_SETFOCUS, 0), Action::Check);
            assert_eq!(action(WM_INPUTLANGCHANGE, 0), Action::Later);
            assert_eq!(action(WM_IME_SETCONTEXT, 1), Action::Later);
            assert_eq!(action(WM_IME_SETCONTEXT, 0), Action::Ignore);
            assert_eq!(action(WM_IME_NOTIFY, IMN_SETOPENSTATUS), Action::Later);
            assert_eq!(action(WM_ACTIVATE, WA_INACTIVE as usize), Action::Release);
            assert_eq!(action(WM_ACTIVATE, 1), Action::Later);
            assert_eq!(action(WM_ACTIVATEAPP, 0), Action::Release);
            assert_eq!(action(WM_KILLFOCUS, 0), Action::Release);
            assert_eq!(action(WM_DESTROY, 0), Action::Release);
            assert_eq!(action(WM_NCDESTROY, 0), Action::Release);
            assert_eq!(action(WM_CLOSE, 0), Action::Release);
            assert_eq!(action(WM_SYSCOMMAND, SC_CLOSE as usize), Action::Release);
            // With `LARP_KEEP_ACTIVE=1`, focus-loss does not release english input,
            // while close/destroy still do (`62-linkoarts 95b9c6ef0`).
            assert_eq!(action_with_keep_active(WM_ACTIVATE, WA_INACTIVE as usize, true), Action::Ignore);
            assert_eq!(action_with_keep_active(WM_ACTIVATEAPP, 0, true), Action::Ignore);
            assert_eq!(action_with_keep_active(WM_KILLFOCUS, 0, true), Action::Ignore);
            assert_eq!(action_with_keep_active(WM_CLOSE, 0, true), Action::Release);
            assert_eq!(action_with_keep_active(WM_DESTROY, 0, true), Action::Release);
        }
    }
}

#[cfg(windows)]
pub(super) fn handle(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
) -> bool {
    imp::handle(hwnd, message, wparam)
}

#[cfg(not(windows))]
pub(super) fn handle(_hwnd: *mut core::ffi::c_void, _message: u32, _wparam: usize) -> bool {
    false
}
