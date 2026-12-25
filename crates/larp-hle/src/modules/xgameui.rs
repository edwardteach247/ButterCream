//! System dialogs a title opens (XGameUi). A profile card has nothing to
//! show and closes at once. Text entry opens a small host dialog (title,
//! description, default text, the length limit) on a thread of its own and
//! completes the call with what the user typed, or as cancelled (`E_ABORT`)
//! when the dialog is dismissed or cannot open.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::sync::Arc;

use super::xasync::{self, AsyncBlock, E_ABORT};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, text,
};

pub const PROVIDER: Guid = Guid::new(
    0xdfcd_4649,
    0x4ff8,
    0x4043,
    [0xba, 0x07, 0x35, 0xd6, 0x07, 0xdf, 0x98, 0xb0],
);
/// As the title (2026) asks for it; the slots it calls (0x38,
/// 0x40, 0x88-0x98) take the public API's arguments in the 2020 order.
pub const IID_2026: Guid = Guid::new(
    0xeaf6_69df,
    0x5542,
    0x4590,
    [0x99, 0xa3, 0x8d, 0xc0, 0x61, 0xf8, 0x37, 0xcc],
);

pub static OBJECT: Object = Object::new("game ui", &VTABLE);
pub const INTERFACES: &[Interface] = &[(PROVIDER, IID_2026, &OBJECT)];

type This = *const Object;

static PROFILE: u8 = 0;
static TEXT: u8 = 0;

extern "system" fn profile_card_async(
    _: This,
    block: *mut AsyncBlock,
    _user: *const c_void,
    xuid: u64,
) -> HRESULT {
    tracing::debug!(xuid, "profile card: nothing to show");
    xasync::finished(block, (&raw const PROFILE).cast(), S_OK)
}
extern "system" fn profile_card_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const PROFILE).cast(), 0, none, none.cast())
}

/// The title treats `E_ABORT` as cancelled and goes on; any
/// other failure as an error.
extern "system" fn text_entry_async(
    _: This,
    block: *mut AsyncBlock,
    title: *const c_char,
    description: *const c_char,
    default: *const c_char,
    _scope: u32,
    max_length: u32,
) -> HRESULT {
    let [title, description, default] = [title, description, default].map(|t| text(t).unwrap_or_default());
    tracing::debug!(title, description, max_length, "text entry: asked");
    let cancel = Arc::new(dialog::CancelState::default());
    let worker_cancel = Arc::clone(&cancel);
    xasync::pending_with(
        block,
        (&raw const TEXT).cast(),
        move || match dialog::ask(&title, &description, &default, max_length, worker_cancel) {
            Some(typed) => {
                tracing::debug!(length = typed.chars().count(), "text entry: done");
                let mut bytes = limit(&typed, max_length).into_bytes();
                bytes.push(0);
                Ok(bytes)
            }
            None => {
                tracing::debug!("text entry: cancelled");
                Err(E_ABORT)
            }
        },
        move || cancel.cancel(),
    )
}
/// Bytes of the result, its NUL included.
extern "system" fn text_entry_size(_: This, block: *mut AsyncBlock, out: *mut u32) -> HRESULT {
    let mut size = 0;
    let hr = xasync::XAsyncGetResultSize(block, &mut size);
    if hr < 0 {
        return hr;
    }
    put(out, size as u32)
}
extern "system" fn text_entry_result(
    _: This,
    block: *mut AsyncBlock,
    size: u32,
    buffer: *mut c_char,
    used: *mut u32,
) -> HRESULT {
    let mut written = 0;
    let identity = (&raw const TEXT).cast();
    let hr = xasync::XAsyncGetResult(block, identity, size as usize, buffer.cast(), &mut written);
    if hr < 0 || used.is_null() {
        return hr;
    }
    put(used, written as u32)
}

/// At most `max` characters (0: no limit).
fn limit(typed: &str, max: u32) -> String {
    match max {
        0 => typed.to_owned(),
        max => typed.chars().take(max as usize).collect(),
    }
}

mod dialog {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
    use windows_sys::Win32::Foundation::{HWND, LPARAM, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::SetFocus;
    use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, DLGTEMPLATE};

    const EDIT: i32 = 100;
    // Edit control messages (the controls headers).
    const EM_SETSEL: u32 = 0xb1;
    const EM_LIMITTEXT: u32 = 0xc5;

    /// Coordinates async cancellation with the dialog's owning thread (`02-larpcity 102514e1a`, `#1051`).
    #[derive(Default)]
    pub(super) struct CancelState {
        cancelled: AtomicBool,
        hwnd: AtomicIsize,
    }

    impl CancelState {
        /// Requests cancellation, closing an open dialog or preventing it from appearing.
        pub(super) fn cancel(&self) {
            // Dekker ordering with `WM_INITDIALOG`: only `SeqCst` prevents both threads missing each other.
            self.cancelled.store(true, Ordering::SeqCst);
            let hwnd = self.hwnd.load(Ordering::SeqCst);
            if hwnd != 0 {
                // SAFETY: `hwnd` was published by this dialog's `WM_INITDIALOG` and cleared in `WM_NCDESTROY`.
                unsafe { wm::PostMessageW(hwnd as HWND, wm::WM_CLOSE, 0, 0) };
            }
        }

        pub(super) fn is_cancelled(&self) -> bool {
            self.cancelled.load(Ordering::SeqCst)
        }
    }

    /// The dialog's state, behind its user data while it runs.
    struct Entry {
        max: u32,
        typed: Option<String>,
        cancel: Arc<CancelState>,
    }

    /// The description, an edit box with the default text, OK and Cancel,
    /// from an in-memory template (dialog units, the system font); Enter
    /// accepts, Esc cancels; `None` if dismissed.
    pub(super) fn ask(
        title: &str,
        description: &str,
        default: &str,
        max: u32,
        cancel: Arc<CancelState>,
    ) -> Option<String> {
        let mut t: Vec<u16> = Vec::new();
        fn dword(t: &mut Vec<u16>, v: u32) {
            t.extend([v as u16, (v >> 16) as u16]);
        }
        fn text(t: &mut Vec<u16>, s: &str) {
            t.extend(s.encode_utf16().filter(|&c| c != 0));
            t.push(0);
        }
        let style = wm::WS_POPUP | wm::WS_CAPTION | wm::WS_SYSMENU;
        let flags = (wm::DS_MODALFRAME | wm::DS_CENTER | wm::DS_SETFOREGROUND) as u32;
        dword(&mut t, style | flags);
        dword(&mut t, wm::WS_EX_TOPMOST);
        t.extend([4, 0, 0, 240, 62, 0, 0]); // items, x, y, cx, cy, no menu, default class
        text(&mut t, title);
        let mut item = |style: u32, rect: [u16; 4], id: u16, class: u16, caption: &str| {
            if t.len() % 2 == 1 {
                t.push(0); // items start on a DWORD
            }
            dword(&mut t, wm::WS_CHILD | wm::WS_VISIBLE | style);
            dword(&mut t, 0);
            t.extend(rect);
            t.extend([id, 0xffff, class]);
            text(&mut t, caption);
            t.push(0); // no creation data
        };
        let (button, edit, label) = (0x80, 0x81, 0x82);
        let tab = wm::WS_TABSTOP;
        item(0, [7, 7, 226, 10], 0xffff, label, description);
        let edit_style = wm::WS_BORDER | tab | wm::ES_AUTOHSCROLL as u32;
        item(edit_style, [7, 20, 226, 12], EDIT as u16, edit, default);
        let ok = wm::BS_DEFPUSHBUTTON as u32 | tab;
        item(ok, [129, 40, 50, 14], wm::IDOK as u16, button, "OK");
        let cancel_btn = wm::BS_PUSHBUTTON as u32 | tab;
        item(cancel_btn, [183, 40, 50, 14], wm::IDCANCEL as u16, button, "Cancel");
        // The template must start on a DWORD.
        let template: Vec<u32> = t
            .chunks(2)
            .map(|c| u32::from(c[0]) | u32::from(c.get(1).copied().unwrap_or(0)) << 16)
            .collect();
        let mut entry = Entry { max, typed: None, cancel };
        // SAFETY: a complete template and our dialog procedure; `entry`
        // outlives the modal dialog.
        unsafe {
            wm::DialogBoxIndirectParamW(
                GetModuleHandleW(std::ptr::null()),
                template.as_ptr().cast::<DLGTEMPLATE>(),
                std::ptr::null_mut(),
                Some(procedure),
                (&raw mut entry) as LPARAM,
            );
        }
        entry.typed
    }

    extern "system" fn procedure(dialog: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> isize {
        // SAFETY: our dialog; its user data is the `Entry` from `ask`,
        // stored at WM_INITDIALOG.
        unsafe {
            let edit = wm::GetDlgItem(dialog, EDIT);
            match message {
                wm::WM_INITDIALOG => {
                    wm::SetWindowLongPtrW(dialog, wm::GWLP_USERDATA, lparam);
                    if lparam != 0 {
                        let entry = &*(lparam as *const Entry);
                        // Publish `hwnd` before reading `cancelled` (both SeqCst; see `CancelState::cancel`).
                        entry.cancel.hwnd.store(dialog as isize, Ordering::SeqCst);
                        if entry.cancel.is_cancelled() {
                            wm::EndDialog(dialog, 0);
                            return 0;
                        }
                        if !edit.is_null() {
                            wm::SendMessageW(edit, EM_LIMITTEXT, entry.max as WPARAM, 0);
                            wm::SendMessageW(edit, EM_SETSEL, 0, -1);
                            SetFocus(edit);
                        }
                    }
                    0 // focus set here
                }
                wm::WM_CLOSE => {
                    wm::EndDialog(dialog, 0);
                    1
                }
                wm::WM_NCDESTROY => {
                    let user = wm::GetWindowLongPtrW(dialog, wm::GWLP_USERDATA);
                    if user != 0 {
                        let entry = &*(user as *const Entry);
                        entry.cancel.hwnd.store(0, Ordering::SeqCst);
                    }
                    0
                }
                wm::WM_COMMAND => {
                    let user = wm::GetWindowLongPtrW(dialog, wm::GWLP_USERDATA);
                    if user == 0 {
                        return 0;
                    }
                    let entry = &mut *(user as *mut Entry);
                    match (wparam & 0xffff) as i32 {
                        wm::IDOK => {
                            if !edit.is_null() {
                                let len = wm::GetWindowTextLengthW(edit).max(0) as usize;
                                let mut buffer = vec![0u16; len + 1];
                                let n = wm::GetWindowTextW(edit, buffer.as_mut_ptr(), buffer.len() as i32);
                                entry.typed = Some(String::from_utf16_lossy(&buffer[..n.max(0) as usize]));
                            }
                            wm::EndDialog(dialog, 1);
                        }
                        wm::IDCANCEL => {
                            wm::EndDialog(dialog, 0);
                        }
                        _ => return 0,
                    }
                    1
                }
                _ => 0,
            }
        }
    }
}

extern "system" fn missing_void(_: This) {}

static VTABLE: Methods<59> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),        // 0x18 message dialog
    missing::<4> as *const (),        // 0x20
    missing::<5> as *const (),        // 0x28 send invite
    missing::<6> as *const (),        // 0x30
    profile_card_async as *const (),  // 0x38
    profile_card_result as *const (), // 0x40
    missing::<9> as *const (),        // 0x48 achievements
    missing::<10> as *const (),       // 0x50
    missing::<11> as *const (),       // 0x58 player picker
    missing::<12> as *const (),       // 0x60
    missing::<13> as *const (),       // 0x68
    missing::<14> as *const (),       // 0x70 error dialog
    missing::<15> as *const (),       // 0x78
    missing::<16> as *const (),       // 0x80 notification position
    text_entry_async as *const (),    // 0x88
    text_entry_size as *const (),     // 0x90
    text_entry_result as *const (),   // 0x98
    missing::<20> as *const (),
    missing::<21> as *const (),
    missing::<22> as *const (),
    missing::<23> as *const (),
    missing::<24> as *const (),
    missing::<25> as *const (),
    missing::<26> as *const (),
    missing::<27> as *const (),
    missing::<28> as *const (),
    missing::<29> as *const (),
    missing::<30> as *const (),
    missing::<31> as *const (),
    missing::<32> as *const (),
    missing::<33> as *const (),
    missing::<34> as *const (),
    missing_void as *const (), // XGameUiTextEntryClose returns void
    missing::<36> as *const (),
    missing::<37> as *const (),
    missing::<38> as *const (),
    missing::<39> as *const (),
    missing::<40> as *const (),
    missing::<41> as *const (),
    missing::<42> as *const (),
    missing::<43> as *const (),
    missing::<44> as *const (),
    missing::<45> as *const (),
    missing::<46> as *const (),
    missing::<47> as *const (),
    missing::<48> as *const (),
    missing::<49> as *const (),
    missing::<50> as *const (),
    missing::<51> as *const (),
    missing::<52> as *const (),
    missing::<53> as *const (),
    missing::<54> as *const (),
    missing::<55> as *const (),
    missing::<56> as *const (),
    missing::<57> as *const (),
    missing::<58> as *const (),
]);

#[cfg(test)]
mod tests {
    use super::dialog::CancelState;

    #[test]
    fn cancel_state_records_cancellation_before_dialog_init() {
        let state = CancelState::default();
        assert!(!state.is_cancelled());
        state.cancel();
        assert!(state.is_cancelled());
    }
}
