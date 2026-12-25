use super::*;
use windows::Win32::Graphics::Gdi::{
    BLACK_BRUSH, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
    GetPixel, GetStockObject, PatBlt, ReleaseDC, SelectObject, WHITENESS,
};

#[test]
fn erase_background_answers_only_its_message_and_fills_black() {
    let hwnd = make_window(64, 48).expect("a window");
    // SAFETY: the test's own window, a memory device context, all
    // released before the test ends.
    unsafe {
        assert_eq!(
            GetClassLongPtrW(hwnd, GCLP_HBRBACKGROUND),
            GetStockObject(BLACK_BRUSH).0 as usize,
            "the layer's own window class erases black"
        );
        let screen = GetDC(Some(hwnd));
        let dc = CreateCompatibleDC(Some(screen));
        let bitmap = CreateCompatibleBitmap(screen, 64, 48);
        let old = SelectObject(dc, bitmap.into());
        assert!(PatBlt(dc, 0, 0, 64, 48, WHITENESS).as_bool());
        assert!(!erase_background(hwnd.0, WM_PAINT, dc.0 as usize));
        assert!(
            !erase_background(hwnd.0, WM_ERASEBKGND, 0),
            "no device context: nothing erased"
        );
        assert_ne!(
            GetPixel(dc, 4, 4).0,
            0,
            "other messages leave the surface alone"
        );
        assert!(erase_background(hwnd.0, WM_ERASEBKGND, dc.0 as usize));
        assert_eq!(GetPixel(dc, 4, 4).0, 0, "erased black");
        assert!(PatBlt(dc, 0, 0, 64, 48, WHITENESS).as_bool());
        assert_eq!(
            SendMessageW(hwnd, WM_ERASEBKGND, Some(WPARAM(dc.0 as usize)), None),
            LRESULT(1)
        );
        assert_eq!(
            GetPixel(dc, 4, 4).0,
            0,
            "the layer's window procedure erases black"
        );
        SelectObject(dc, old);
        let _ = DeleteObject(bitmap.into());
        let _ = DeleteDC(dc);
        ReleaseDC(Some(hwnd), screen);
        let _ = DestroyWindow(hwnd);
    }
}
