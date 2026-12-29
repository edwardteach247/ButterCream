//! PIX on Windows (`LARP_PIX=1`): Microsoft's capture libraries loaded
//! before the host device is made.
//!
//! PIX takes a GPU capture (a frame's D3D12 calls, each timed when it is
//! replayed) or a timing capture of a program it launched, or of one that
//! loaded `WinPixGpuCapturer.dll` and `WinPixTimingCapturer.dll` itself
//! before its first D3D12 call: PIX then attaches to the running process.
//! They are loaded from the newest version folder of PIX's installation
//! (`%ProgramFiles%\Microsoft PIX\<version>`), as Microsoft's
//! `PIXLoadLatestWinPixGpuCapturerLibrary` does. Nothing is loaded without
//! the switch: the capturer hooks the device's calls.

use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the GPU capture library is in this process. The host then takes
/// only compiled pipelines that were made with it there, and without it
/// only those made without (`crate::pipeline`, the blobs' folder).
static CAPTURING: AtomicBool = AtomicBool::new(false);

/// Whether PIX's GPU capture library was loaded ([`load`]).
pub(crate) fn capturing() -> bool {
    CAPTURING.load(Ordering::Relaxed)
}

use windows_sys::Win32::System::LibraryLoader::{
    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};

/// Search flags ensuring `WinPixTimingCapturer.dll` resolves sibling DLLs
/// (`PixProxyStub.dll`, `WinPixSysMonController.dll`, `PixStorage.dll`,
/// `PixLiveMerge.dll`) from its own PIX installation folder.
#[inline]
const fn load_library_flags() -> u32 {
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
}

/// The newest version folder of PIX's installation.
fn installed() -> Option<PathBuf> {
    let root = PathBuf::from(std::env::var_os("ProgramFiles")?).join("Microsoft PIX");
    std::fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("WinPixGpuCapturer.dll").is_file())
        .max()
}

/// Parses `LARP_PIX`: enables PIX only for explicit truthy values
/// (`1`, `on`, `true`, `yes`, case-insensitive, trimmed).
pub(crate) fn env_enabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Loads the capture libraries if the switch is set; says which, or why not.
pub(crate) fn load() {
    let raw = std::env::var("LARP_PIX").ok();
    if !env_enabled(raw.as_deref()) {
        return;
    }
    let Some(folder) = installed() else {
        tracing::warn!("PIX (LARP_PIX): no WinPixGpuCapturer.dll under %ProgramFiles%\\Microsoft PIX; not loaded");
        return;
    };
    let flags = load_library_flags();
    for name in ["WinPixGpuCapturer.dll", "WinPixTimingCapturer.dll"] {
        let path = folder.join(name);
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: null-terminated path with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
        if module.is_null() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(path = %path.display(), %error, "PIX (LARP_PIX): a capture library did not load");
        } else {
            if name == "WinPixGpuCapturer.dll" {
                CAPTURING.store(true, Ordering::Relaxed);
            }
            tracing::debug!(path = %path.display(), "PIX (LARP_PIX): capture library loaded; PIX can attach to the process");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pix_load_flags_search_dll_directory_for_timing_deps() {
        let flags = load_library_flags();
        assert_ne!(flags & LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, 0);
        assert_ne!(flags & LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, 0);
    }

    #[test]
    fn pix_env_enabled_ignores_falsey_and_empty_values() {
        for off in [None, Some(""), Some("   "), Some("0"), Some("false"), Some("off"), Some("no"), Some("2")] {
            assert!(!env_enabled(off), "expected false for {off:?}");
        }
        for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some("True"), Some("yes"), Some(" YES ")] {
            assert!(env_enabled(on), "expected true for {on:?}");
        }
    }
}
