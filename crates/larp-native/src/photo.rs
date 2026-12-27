//! Photo mode's "Save photo". The title asks the console for a screenshot and only reads whether that worked; the
//! launchers have none and always refuse, so it never saved. Here the picture on the screen is written as a PNG into
//! `photos` beside the bindings, and the title is told it worked.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
use windows_sys::Win32::Graphics::Gdi::{
    BITMAPINFO, BITMAPINFOHEADER, BitBlt, ClientToScreen, CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC,
    DeleteObject, GdiFlush, GetDC, HBITMAP, ReleaseDC, SRCCOPY, SelectObject,
};
use windows_sys::Win32::Graphics::GdiPlus::{
    GdipCreateBitmapFromHBITMAP, GdipDisposeImage, GdipSaveImageToFile, GdiplusShutdown, GdiplusStartup, GdiplusStartupInput,
};

/// The title's `XAppCaptureTakeScreenshot(user, result)`. Its one caller (`0x223c9b0`, a job of its own) reads nothing
/// but the returned code.
const TAKE_SCREENSHOT: usize = 0x055d_e988;
/// `mov rax, rsp; push rdi; sub rsp, 30h`.
const TAKE_SCREENSHOT_ENTRY: [u8; 8] = [0x48, 0x8b, 0xc4, 0x57, 0x48, 0x83, 0xec, 0x30];
type Take = unsafe extern "system" fn(usize, usize) -> i32;
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// What was drawn when the title asked may still be on its way to the screen.
const ON_ITS_WAY: std::time::Duration = std::time::Duration::from_millis(150);

static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Before the title runs. Idempotent across repeat calls.
pub fn install(base: usize) {
    if !crate::claim_install_once(&INSTALLED) {
        return;
    }
    let hook: Take = take;
    // SAFETY: this build (native input checks its hash), three whole instructions no branch goes into, no title thread
    // runs yet, and `take` has the function's signature.
    match unsafe { larp_loader::detour(base + TAKE_SCREENSHOT, &TAKE_SCREENSHOT_ENTRY, &[], hook as usize, &ORIGINAL) } {
        Ok(()) => tracing::info!("native input: photo mode saves its photos"),
        Err(e) => tracing::warn!(error = %e, "native input: photo mode cannot save photos"),
    }
}

unsafe extern "system" fn take(user: usize, result: usize) -> i32 {
    std::thread::sleep(ON_ITS_WAY);
    match std::panic::catch_unwind(save) {
        Ok(Ok(file)) => {
            tracing::info!(file = %file.display(), "native input: photo saved");
            return 0;
        }
        Ok(Err(why)) => tracing::warn!(why, "native input: photo not saved"),
        Err(_) => tracing::warn!("native input: photo not saved (panicked)"),
    }
    // SAFETY: stored before the title could call this; the title's own arguments.
    unsafe { std::mem::transmute::<usize, Take>(ORIGINAL.load(Ordering::Acquire))(user, result) }
}

fn save() -> Result<PathBuf, &'static str> {
    use windows_sys::Win32::System::SystemInformation::GetLocalTime;
    let dir = larp_hle::native::bindings_file().parent().ok_or("no folder")?.join("photos");
    std::fs::create_dir_all(&dir).map_err(|_| "the photos folder cannot be made")?;
    // SAFETY: fills a plain structure.
    let t = unsafe {
        let mut t = std::mem::zeroed();
        GetLocalTime(&mut t);
        t
    };
    let file = dir.join(format!("{:04}-{:02}-{:02} {:02}-{:02}-{:02}-{:03}.png", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, t.wMilliseconds));
    let window = window().ok_or("the game's window is not in front")?;
    // Capture using physical pixels under Per-Monitor-Aware-V2 DPI awareness.
    let (at, width, height) = unsafe {
        use windows_sys::Win32::UI::HiDpi::{
            DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext,
        };
        let prev = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let rect = client(window);
        if !prev.is_null() {
            SetThreadDpiAwarenessContext(prev);
        }
        rect
    };
    shot(at, width, height, &file)?;
    Ok(file)
}

/// Where the inside of `window` begins on the screen, its width and its height.
fn client(window: HWND) -> (POINT, i32, i32) {
    let (mut client, mut at) = (RECT { left: 0, top: 0, right: 0, bottom: 0 }, POINT { x: 0, y: 0 });
    // SAFETY: plain queries of a window.
    unsafe {
        windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect(window, &mut client);
        ClientToScreen(window, &mut at);
    }
    (at, client.right, client.bottom)
}

fn window() -> Option<HWND> {
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    // SAFETY: plain queries.
    unsafe {
        let (window, mut pid) = (GetForegroundWindow(), 0);
        GetWindowThreadProcessId(window, &mut pid);
        (!window.is_null() && pid == GetCurrentProcessId()).then_some(window)
    }
}

/// The screen from `at`, `width` x `height`, into `file`.
fn shot(at: POINT, width: i32, height: i32, file: &Path) -> Result<(), &'static str> {
    if width <= 0 || height <= 0 {
        return Err("the window has no size");
    }
    // SAFETY: zero is a valid value; the fields that matter are set.
    let mut info: BITMAPINFO = unsafe { std::mem::zeroed() };
    info.bmiHeader = BITMAPINFOHEADER {
        biSize: size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: width,
        biHeight: -height,
        biPlanes: 1,
        biBitCount: 32,
        ..info.bmiHeader
    };
    // SAFETY: every object is checked or harmless when null, used while alive, and let go once; the bitmap's bits are
    // `width * height` pixels, read before it is deleted.
    unsafe {
        let screen = GetDC(std::ptr::null_mut());
        let memory = CreateCompatibleDC(screen);
        let mut bits = std::ptr::null_mut();
        let bitmap = CreateDIBSection(screen, &info, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        let copied = !bitmap.is_null() && !bits.is_null() && {
            let was = SelectObject(memory, bitmap);
            let ok = BitBlt(memory, 0, 0, width, height, screen, at.x, at.y, SRCCOPY) != 0;
            GdiFlush();
            SelectObject(memory, was);
            ok
        };
        let saved = if !copied {
            Err("the screen could not be read")
        } else if std::slice::from_raw_parts(bits.cast::<u32>(), width as usize * height as usize).iter().all(|p| p & 0x00ff_ffff == 0) {
            Err("the screen read back black")
        } else {
            png(bitmap, file)
        };
        DeleteObject(bitmap);
        DeleteDC(memory);
        ReleaseDC(std::ptr::null_mut(), screen);
        saved
    }
}

fn png(bitmap: HBITMAP, file: &Path) -> Result<(), &'static str> {
    use std::os::windows::ffi::OsStrExt;
    /// GDI+'s PNG encoder.
    const PNG: windows_sys::core::GUID = windows_sys::core::GUID::from_u128(0x557cf406_1a04_11d3_9a73_0000f81ef32e);
    let name: Vec<u16> = file.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: GDI+ started and stopped around its own objects; a live bitmap and an ended name.
    unsafe {
        let mut token = 0;
        let start = GdiplusStartupInput { GdiplusVersion: 1, ..std::mem::zeroed() };
        if GdiplusStartup(&mut token, &start, std::ptr::null_mut()) != 0 {
            return Err("GDI+ did not start");
        }
        let mut image = std::ptr::null_mut();
        let mut ok = GdipCreateBitmapFromHBITMAP(bitmap, std::ptr::null_mut(), &mut image) == 0;
        if ok {
            ok = GdipSaveImageToFile(image.cast(), name.as_ptr(), &PNG, std::ptr::null()) == 0;
            GdipDisposeImage(image.cast());
        }
        GdiplusShutdown(token);
        if ok { Ok(()) } else { Err("the PNG could not be written") }
    }
}

#[cfg(test)]
mod tests {
    /// Only tells the two apart on a screen with display scaling.
    #[test]
    fn a_scaled_thread_still_measures_real_pixels() {
        use windows_sys::Win32::Graphics::Gdi::{DESKTOPHORZRES, DESKTOPVERTRES, GetDC, GetDeviceCaps, ReleaseDC};
        use windows_sys::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_UNAWARE, SetThreadDpiAwarenessContext};
        use windows_sys::Win32::UI::WindowsAndMessaging::GetDesktopWindow;
        // SAFETY: this test's own thread, and plain queries of the main screen.
        unsafe {
            SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_UNAWARE);
            let screen = GetDC(std::ptr::null_mut());
            let real = (GetDeviceCaps(screen, DESKTOPHORZRES as i32), GetDeviceCaps(screen, DESKTOPVERTRES as i32));
            ReleaseDC(std::ptr::null_mut(), screen);
            let (_, width, height) = {
                use windows_sys::Win32::UI::HiDpi::{
                    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext,
                };
                let prev = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
                let rect = super::client(GetDesktopWindow());
                if !prev.is_null() {
                    SetThreadDpiAwarenessContext(prev);
                }
                rect
            };
            assert_eq!((width, height), real);
        }
    }

    #[test]
    fn a_bitmap_becomes_a_png_of_its_size() {
        use windows_sys::Win32::Graphics::Gdi::{CreateBitmap, DeleteObject};
        let pixels = [0xff20_4060_u32; 6];
        let file = std::env::temp_dir().join(format!("native-input-photo-{}.png", std::process::id()));
        // SAFETY: 3 x 2 pixels of 32 bits, deleted once.
        unsafe {
            let bitmap = CreateBitmap(3, 2, 1, 32, pixels.as_ptr().cast());
            super::png(bitmap, &file).unwrap();
            DeleteObject(bitmap);
        }
        let png = std::fs::read(&file).unwrap();
        std::fs::remove_file(&file).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[16..24], &[0, 0, 0, 3, 0, 0, 0, 2]);
    }
}
