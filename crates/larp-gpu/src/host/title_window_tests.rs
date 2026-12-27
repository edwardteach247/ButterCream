use super::{
    Candidate, CreateWindowExW, DestroyWindow, HWND, SW_HIDE, SW_SHOWMINIMIZED, SW_SHOWNA,
    ShowWindow, TITLE_WINDOW_TEST_LOCK, WINDOW_EX_STYLE, WINDOW_STYLE, WS_CHILD,
    WS_OVERLAPPEDWINDOW, WS_POPUP, WS_VISIBLE, adoptable_title_window, exclusive_after_event,
    forget_fallback_window, forget_title_window, is_noted_title_window, make_presenter_window,
    make_window, mark_title_window_unadoptable, note_title_window, pick_title_window,
    select_title_window, should_check_adopt_title_window, window_alive, window_client_dims,
    window_minimized, window_sized,
};
use std::sync::atomic::{AtomicBool, Ordering};
use windows::core::w;

fn window(hwnd: usize, hooked: bool, sized: bool) -> Candidate {
    Candidate { hwnd, hooked, sized }
}

struct TestWindow(HWND);

impl TestWindow {
    fn new(parent: Option<HWND>, style: WINDOW_STYLE, width: i32, height: i32) -> Self {
        // SAFETY: predefined STATIC class and NUL-terminated string owned by the test.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("larp title window test"),
                style,
                0,
                0,
                width,
                height,
                parent,
                None,
                None,
                None,
            )
        }
        .expect("create test window");
        Self(hwnd)
    }
}

impl Drop for TestWindow {
    fn drop(&mut self) {
        forget_title_window(self.0.0);
        forget_fallback_window(self.0.0);
        if window_alive(self.0) {
            // SAFETY: destroys this test's own window once.
            let _ = unsafe { DestroyWindow(self.0) };
        }
    }
}

#[test]
fn the_titles_window_wins_over_a_pseudo_console_above_it() {
    let found = [window(1, false, false), window(2, true, true)];
    assert_eq!(pick_title_window(&found), Some(2));
    assert_eq!(
        pick_title_window(&[window(1, false, false), window(2, true, false), window(3, true, true)]),
        Some(3)
    );
    assert_eq!(pick_title_window(&[window(1, true, false), window(2, false, true)]), Some(2));
    assert_eq!(pick_title_window(&[window(1, false, true), window(2, true, true)]), Some(2));
    assert_eq!(pick_title_window(&[window(1, false, false)]), None);
    assert_eq!(pick_title_window(&[window(1, true, false)]), None);
}

#[test]
fn foreign_window_filter_and_hidden_title_guard() {
    use super::{
        WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT, foreign_window_allowed,
        pick_window_with_hidden,
    };
    assert!(foreign_window_allowed(0, 1280, 720));
    assert!(foreign_window_allowed(0, 320, 200));
    assert!(!foreign_window_allowed(0, 319, 200));
    assert!(!foreign_window_allowed(0, 1, 1));
    assert!(!foreign_window_allowed(WS_EX_TOOLWINDOW.0, 1280, 720));
    assert!(!foreign_window_allowed(WS_EX_NOACTIVATE.0, 1280, 720));
    assert!(!foreign_window_allowed(WS_EX_TRANSPARENT.0, 1280, 720));

    assert_eq!(pick_window_with_hidden(&[window(10, false, true)], false), Some(10));
    assert_eq!(pick_window_with_hidden(&[window(10, false, true)], true), None);
    assert_eq!(
        pick_window_with_hidden(&[window(10, false, true), window(20, true, true)], true),
        Some(20)
    );
}

#[test]
fn title_window_registry_and_adoption_check() {
    let _lock = TITLE_WINDOW_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fake = 0x1_0001usize as *mut std::ffi::c_void;
    forget_title_window(fake);
    assert!(!is_noted_title_window(fake));
    note_title_window(std::ptr::null_mut());
    note_title_window(fake);
    note_title_window(fake);
    assert!(is_noted_title_window(fake));
    assert!(should_check_adopt_title_window(true, 1));
    assert!(!should_check_adopt_title_window(false, 1));
    assert!(!should_check_adopt_title_window(true, 0));
    forget_title_window(fake);
    assert!(!is_noted_title_window(fake));
}

#[test]
fn destroyed_title_window_falls_back_and_existing_fallback_remains_available() {
    let title = TestWindow::new(None, WS_POPUP, 320, 240);
    let fallback = TestWindow::new(None, WS_POPUP, 320, 240);
    let mut fallback_created = 0;
    let result = make_presenter_window(
        Some(window(title.0.0 as usize, true, true)),
        None,
        || {
            fallback_created += 1;
            Ok(fallback.0)
        },
        |hwnd, is_fallback| {
            if !is_fallback && hwnd == title.0 {
                // SAFETY: destroys the test's own window before checking liveness.
                unsafe { DestroyWindow(hwnd) }.expect("destroy title test window");
            }
            if !window_alive(hwnd) {
                return Err(windows::core::Error::empty());
            }
            Ok(if is_fallback { "fallback" } else { "title" })
        },
    )
    .expect("fallback window should succeed");
    assert_eq!(result, (fallback.0, true, "fallback"));
    assert_eq!(fallback_created, 1);

    let live_title = TestWindow::new(None, WS_POPUP, 320, 240);
    let reused = make_presenter_window(
        Some(window(live_title.0.0 as usize, true, true)),
        Some(fallback.0),
        || panic!("must reuse existing live fallback"),
        |hwnd, is_fallback| {
            if !is_fallback {
                Err(windows::core::Error::empty())
            } else {
                assert_eq!(hwnd, fallback.0);
                Ok("reused")
            }
        },
    )
    .expect("existing fallback should be reused");
    assert_eq!(reused, (fallback.0, true, "reused"));
}

#[test]
fn real_enum_windows_prefers_hooked_sized_and_minimized_over_zero_sized() {
    let _lock = TITLE_WINDOW_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let title = TestWindow::new(None, WS_OVERLAPPEDWINDOW | WS_VISIBLE, 320, 240);
    let child = TestWindow::new(Some(title.0), WS_CHILD | WS_VISIBLE, 128, 128);
    let hooked_zero = TestWindow::new(None, WS_POPUP | WS_VISIBLE, 0, 0);
    let pseudo_console = TestWindow::new(None, WS_POPUP | WS_VISIBLE, 0, 0);
    let fallback = TestWindow(make_window(64, 48).expect("fallback window"));

    assert!(window_sized(title.0));
    assert!(!window_sized(hooked_zero.0));
    assert!(!window_sized(pseudo_console.0));

    note_title_window(title.0.0);
    note_title_window(child.0.0);
    note_title_window(hooked_zero.0.0);

    let (picked, _) = select_title_window(None, false);
    assert_eq!(picked.map(|c| c.hwnd), Some(title.0.0 as usize));

    // SAFETY: `title.0` is a live window owned by this thread.
    unsafe {
        let _ = ShowWindow(title.0, SW_HIDE);
    }
    assert_eq!(adoptable_title_window(true, fallback.0), None);

    // SAFETY: `title.0` is a live window owned by this thread.
    unsafe {
        let _ = ShowWindow(title.0, SW_SHOWNA);
    }
    assert_eq!(adoptable_title_window(true, fallback.0), Some(title.0));

    mark_title_window_unadoptable(title.0.0);
    assert_eq!(adoptable_title_window(true, fallback.0), None);
    forget_title_window(title.0.0);
    note_title_window(title.0.0);
    assert_eq!(adoptable_title_window(true, fallback.0), Some(title.0));

    // Minimized hooked title window remains selectable and adoptable.
    // SAFETY: `title.0` is a live top-level window owned by this thread.
    unsafe {
        let _ = ShowWindow(title.0, SW_SHOWMINIMIZED);
    }
    assert!(window_minimized(title.0));
    assert_eq!(window_client_dims(title.0), Some((0, 0)));
    assert_eq!(select_title_window(None, false).0.map(|c| c.hwnd), Some(title.0.0 as usize));
    assert_eq!(adoptable_title_window(true, fallback.0), Some(title.0));
}

#[test]
fn dxgi_recovery_queries_once_per_event_and_requires_exclusive_mode() {
    let pending = AtomicBool::new(false);
    for state in [None, Some(false), Some(true)] {
        assert!(!exclusive_after_event(&pending, || panic!("unexpected DXGI query")));
        pending.store(true, Ordering::Relaxed);
        assert_eq!(exclusive_after_event(&pending, || state), state == Some(true));
        assert!(!pending.load(Ordering::Relaxed));
    }
}

#[test]
fn window_caption_replaces_americas_and_dedups_buttercream() {
    let to_u16 = |s: &str| -> Vec<u16> { s.encode_utf16().collect() };
    let from_u16 = |buf: &[u16]| -> String {
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end])
    };
    assert_eq!(
        from_u16(&super::format_window_caption(&to_u16("Americas"), 60.0, 16.7, 4.2, 3400.0)),
        "ButterCream | 60 fps 16.7 ms (prep 4.2 ms) 3400 draws"
    );
    assert_eq!(
        from_u16(&super::format_window_caption(&to_u16("  americas "), 60.0, 16.7, 4.2, 3400.0)),
        "ButterCream | 60 fps 16.7 ms (prep 4.2 ms) 3400 draws"
    );
    assert_eq!(
        from_u16(&super::format_window_caption(&to_u16("ButterCream"), 60.0, 16.7, 4.2, 3400.0)),
        "ButterCream | 60 fps 16.7 ms (prep 4.2 ms) 3400 draws"
    );
    assert_eq!(
        from_u16(&super::format_window_caption(&to_u16(""), 60.0, 16.7, 4.2, 3400.0)),
        "ButterCream | 60 fps 16.7 ms (prep 4.2 ms) 3400 draws"
    );
    assert_eq!(
        from_u16(&super::format_window_caption(&to_u16("larp"), 60.0, 16.7, 4.2, 3400.0)),
        "larp | ButterCream (larp fork) 60 fps 16.7 ms (prep 4.2 ms) 3400 draws"
    );
}
