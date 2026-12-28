//! MFG Unlocker (github.com/dashdogy/MFG-Unlocker, MIT; someone else's mod,
//! not part of larp and not shipped with it): DLSS multi frame generation on
//! RTX 40, DLSS frame generation on RTX 30 and 20, and XeSS multi frame
//! generation on other cards, through the title's Streamline frame
//! generation. The player puts its release's `MFGUnlocker.dll` in
//! `bin\mfg`; it is loaded here under its own name, before the title makes
//! its device or Streamline loads, as Windows would load it in place of
//! `winmm.dll` beside a game.
//!
//! Loaded, it does what [`crate::mfg_unlock`] (larp's own RTX 40 unlock)
//! does and more, so that one stands aside: two changes to the same branch
//! of NVIDIA's model would not agree.
//!
//! It keeps its settings and logs beside `larp.exe` (`RTX40MFG-UI.ini`,
//! `RTXMFG-*.log`). Its menu key is Backspace, a key of the keyboard
//! layout (`bindings.ini`), so where the player has not picked one it is
//! set to F7 before the load.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};

/// The release's file name.
const DLL: &str = "MFGUnlocker.dll";
/// Its menu's key where the player has not picked one: F7.
const MENU_KEY: u32 = 0x76;
/// Its settings file, beside the program that loads it.
const SETTINGS: &str = "RTX40MFG-UI.ini";

/// What became of it at the start.
enum Start {
    /// Turned off (F10, MFG Unlocker).
    Off,
    /// Refused on Blackwell (RTX 50), which already has native MFG.
    Blackwell,
    /// Not in `bin\mfg`.
    Missing(PathBuf),
    Loaded(PathBuf),
    /// Windows' error code.
    Failed(PathBuf, u32),
}

static START: OnceLock<Start> = OnceLock::new();
static LOADED: AtomicBool = AtomicBool::new(false);

/// Whether it is loaded in this run.
pub fn loaded() -> bool {
    LOADED.load(Relaxed)
}

/// The menu's choice since the start, for the next one: 0 none made, 1
/// off, 2 on, 3 default.
static NEXT: AtomicU8 = AtomicU8::new(0);

/// Strictly opt-in (`LARP_MFG_UNLOCKER=1` or F10 `mfg_unlocker=on`): never auto-loaded
/// when unset so third-party DLL injection cannot occur unexpectedly.
fn env_opt_in() -> bool {
    std::env::var("LARP_MFG_UNLOCKER")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// At the start (the settings file read, before the title runs): loads it
/// only when explicitly opted in (`Some(true)` or `None` with `LARP_MFG_UNLOCKER=1`).
/// Only the first call loads; a later one (F10) takes effect on the next start.
pub fn start(on: Option<bool>) {
    if START.get().is_some() {
        NEXT.store(match on { Some(false) => 1, Some(true) => 2, None => 3 }, Relaxed);
        return;
    }
    START.get_or_init(|| {
        let want = match on {
            Some(true) => true,
            Some(false) => false,
            None => env_opt_in(),
        };
        if !want {
            if on == Some(false) {
                tracing::info!("MFG Unlocker: off (F10), not loaded");
            }
            return Start::Off;
        }
        let Some(dll) = find() else {
            let at = default_place().unwrap_or_else(|| PathBuf::from("bin\\mfg").join(DLL));
            let checked = exe_dir()
                .map(|dir| {
                    candidate_paths(&dir)
                        .into_iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_else(|| at.display().to_string());
            tracing::warn!("MFG Unlocker: opted in, but {DLL} was not found (checked: {checked}); running without it");
            return Start::Missing(at);
        };
        if primary_gpu_is_blackwell() {
            tracing::warn!(
                dll = %dll.display(),
                "MFG Unlocker (external) not loaded: Blackwell (RTX 50) already has native MFG; built-in unlocker remains available"
            );
            return Start::Blackwell;
        }
        if let Some(dir) = exe_dir() {
            menu_key(&dir.join(SETTINGS));
        }
        match load(&dll) {
            Ok(()) => {
                LOADED.store(true, Relaxed);
                tracing::info!(dll = %dll.display(), "MFG Unlocker: loaded; larp's own RTX 40 unlock stands aside");
                println!("mfg unlocker   loaded ({}); F7 opens its menu", dll.display());
                Start::Loaded(dll)
            }
            Err(code) => {
                tracing::warn!(dll = %dll.display(), code, "MFG Unlocker: did not load; running without it");
                Start::Failed(dll, code)
            }
        }
    });
}

/// Called before Streamline probes DLSS-G support: loads the unlocker only if
/// `LARP_MFG_UNLOCKER=1` was explicitly requested and settings did not already start it.
pub fn ensure_started() {
    if START.get().is_none() && env_opt_in() {
        start(Some(true));
    }
}

/// A line for the menu.
pub fn status() -> String {
    let now = now_status();
    match NEXT.load(Relaxed) {
        0 => now,
        1 => format!("{now} Next start: off."),
        2 => format!("{now} Next start: loaded if it is in bin\\mfg."),
        _ => format!("{now} Next start: off unless LARP_MFG_UNLOCKER=1."),
    }
}

/// How it stands in this run.
fn now_status() -> String {
    match START.get() {
        None => String::new(),
        Some(Start::Off) => "Off: not loaded in this run (opt-in via F10 or LARP_MFG_UNLOCKER=1).".to_owned(),
        Some(Start::Blackwell) => "Skipped: RTX 50 (Blackwell) already has native multi frame generation.".to_owned(),
        Some(Start::Missing(at)) => format!(
            "Not there: put MFGUnlocker.dll from its releases (github.com/dashdogy/MFG-Unlocker) at {}, then start again.",
            at.display()
        ),
        Some(Start::Loaded(dll)) if !crate::slfg::live() && !crate::skodar::ready() => format!(
            "Loaded ({}), but Streamline is not set up ({}): it has nothing to work through.",
            dll.display(),
            crate::slfg::status().unwrap_or_else(|| "not yet".to_owned())
        ),
        Some(Start::Loaded(_)) => {
            "Loaded: Streamline / Skodar DLSS FG enabled, up to 6x in Frame generation. F7 opens its own menu.".to_owned()
        }
        Some(Start::Failed(dll, code)) => format!("{} did not load (Windows error {code}); see play.log.", dll.display()),
    }
}

/// The folder of the program.
fn exe_dir() -> Option<PathBuf> {
    Some(std::env::current_exe().ok()?.parent()?.to_owned())
}

/// Probes DXGI before D3D12 device creation to mirror `apps/larp/src/mods.rs`'s
/// Blackwell refusal when `mfg_unlocker::start` / `ensure_started` runs directly.
fn primary_gpu_is_blackwell() -> bool {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};

    // SAFETY: standard read-only DXGI adapter enumeration.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return false;
    };
    let wanted = std::env::var("LARP_D3D12_ADAPTER")
        .or_else(|_| std::env::var("LARP_ADAPTER"))
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty());
    let wanted_index = wanted.as_deref().and_then(|s| s.parse::<u32>().ok());
    let wanted_sub = wanted
        .as_deref()
        .filter(|s| s.parse::<u32>().is_err())
        .map(str::to_ascii_lowercase);
    let mut best: Option<(u64, bool)> = None;
    for index in 0..32u32 {
        // SAFETY: `factory` is a valid `IDXGIFactory1`.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        // SAFETY: `adapter` is a valid `IDXGIAdapter1`.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
            continue;
        }
        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..end]);
        let blackwell = desc.VendorId == crate::vendor::NVIDIA
            && crate::vendor::classify_nvidia(&name, desc.DeviceId) == crate::vendor::NvidiaArch::Blackwell;
        if wanted_index == Some(index) {
            return blackwell;
        }
        if wanted_sub.as_deref().is_some_and(|sub| name.to_ascii_lowercase().contains(sub)) {
            return blackwell;
        }
        let vram = desc.DedicatedVideoMemory as u64;
        if best.is_none_or(|(best_vram, _)| vram > best_vram) {
            best = Some((vram, blackwell));
        }
    }
    best.is_some_and(|(_, blackwell)| blackwell)
}

/// `mfg\MFGUnlocker.dll` beside the executable (or `bin\mfg\MFGUnlocker.dll`
/// when `exe_dir` is not already `bin`, or `..\mfg\MFGUnlocker.dll` for `bin\tracy`).
fn candidate_paths(dir: &Path) -> Vec<PathBuf> {
    let mut paths = vec![dir.join("mfg").join(DLL)];
    if !dir.file_name().is_some_and(|n| n.eq_ignore_ascii_case("bin")) {
        paths.push(dir.join("bin").join("mfg").join(DLL));
    }
    if let Some(up) = dir.parent() {
        paths.push(up.join("mfg").join(DLL));
    }
    paths
}

/// The default expected location beside the program (using `..\mfg` when
/// running from a profiling subfolder like `bin\tracy`).
fn default_place() -> Option<PathBuf> {
    let dir = exe_dir()?;
    if dir.file_name().is_some_and(|n| n.eq_ignore_ascii_case("tracy"))
        && let Some(up) = dir.parent()
    {
        return Some(up.join("mfg").join(DLL));
    }
    Some(dir.join("mfg").join(DLL))
}

/// The DLL: `LARP_MFG_UNLOCKER_DLL`, else `mfg\`, `bin\mfg\`, or `..\mfg\`.
fn find() -> Option<PathBuf> {
    if let Some(named) = std::env::var_os("LARP_MFG_UNLOCKER_DLL").filter(|v| !v.is_empty()) {
        let named = PathBuf::from(named);
        return named.is_file().then_some(named);
    }
    let dir = exe_dir()?;
    candidate_paths(&dir).into_iter().find(|p| p.is_file())
}

/// Loads it for good; Windows' error code if not.
fn load(dll: &Path) -> Result<(), u32> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let name: Vec<u16> = dll.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: a terminated full path; the module stays loaded for the run.
    let module = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        // SAFETY: plain call.
        Err(unsafe { GetLastError() })
    } else {
        Ok(())
    }
}

/// Sets its menu key to F7 in `ini` where no key is there yet (Backspace,
/// its default, is a key of the keyboard layout). A key the player picked
/// in its menu stays.
fn menu_key(ini: &Path) {
    let text = std::fs::read_to_string(ini).unwrap_or_default();
    let Some(new) = with_menu_key(&text) else { return };
    match std::fs::write(ini, new) {
        Ok(()) => tracing::info!("MFG Unlocker: its menu key set to F7 in {}", ini.display()),
        Err(e) => tracing::warn!("MFG Unlocker: {} not written ({e}); its menu key stays Backspace", ini.display()),
    }
}

/// `text` with `ToggleKey` = F7 under `[Overlay]`, or `None` where a key is
/// set there already.
fn with_menu_key(text: &str) -> Option<String> {
    let mut in_overlay = false;
    let mut overlay_at = None;
    for (i, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.starts_with('[') {
            in_overlay = t.eq_ignore_ascii_case("[Overlay]");
            if in_overlay {
                overlay_at = Some(i);
            }
        } else if in_overlay && t.split('=').next().is_some_and(|k| k.trim().eq_ignore_ascii_case("ToggleKey")) {
            return None;
        }
    }
    let key = format!("ToggleKey={MENU_KEY}");
    let mut lines: Vec<&str> = text.lines().collect();
    match overlay_at {
        Some(i) => lines.insert(i + 1, &key),
        None => {
            lines.push("[Overlay]");
            lines.push(&key);
        }
    }
    Some(lines.join("\r\n") + "\r\n")
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{candidate_paths, with_menu_key};

    #[test]
    fn menu_key_added_once() {
        assert_eq!(with_menu_key("").as_deref(), Some("[Overlay]\r\nToggleKey=118\r\n"));
        assert_eq!(
            with_menu_key("[Overlay]\r\nScale=1\r\n[Keybinds]\r\nA=1\r\n").as_deref(),
            Some("[Overlay]\r\nToggleKey=118\r\nScale=1\r\n[Keybinds]\r\nA=1\r\n")
        );
        assert_eq!(with_menu_key("[Overlay]\r\nToggleKey = 45\r\n"), None);
        assert!(with_menu_key("[Keybinds]\r\nToggleKey=8\r\n").unwrap().ends_with("[Overlay]\r\nToggleKey=118\r\n"));
    }

    #[test]
    fn candidate_paths_skip_duplicate_bin_mfg() {
        let bin_paths = candidate_paths(Path::new(r"C:\x\bin"));
        assert!(
            !bin_paths
                .iter()
                .any(|p| p.to_string_lossy().to_ascii_lowercase().contains(r"bin\bin\mfg")),
            "unexpected duplicate bin\\bin\\mfg in {bin_paths:?}"
        );
        assert!(bin_paths.contains(&PathBuf::from(r"C:\x\bin\mfg\MFGUnlocker.dll")));
        assert!(bin_paths.contains(&PathBuf::from(r"C:\x\mfg\MFGUnlocker.dll")));

        let bin_upper = candidate_paths(Path::new(r"C:\x\BIN"));
        assert!(
            !bin_upper
                .iter()
                .any(|p| p.to_string_lossy().to_ascii_lowercase().contains(r"bin\bin\mfg")),
            "unexpected duplicate bin\\bin\\mfg in {bin_upper:?}"
        );

        let root_paths = candidate_paths(Path::new(r"C:\x"));
        assert!(root_paths.contains(&PathBuf::from(r"C:\x\bin\mfg\MFGUnlocker.dll")));
        assert!(root_paths.contains(&PathBuf::from(r"C:\x\mfg\MFGUnlocker.dll")));
    }
}
