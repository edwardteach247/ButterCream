//! Native mod DLL/ASI loader and MFG Unlocker loader for `larp`.
//!
//! - `LARP_MFG_UNLOCKER=1` or `LARP_MFG_UNLOCKER_DLL=<path>`: loads MFG Unlocker (`winmm.dll`)
//!   before the D3D12 device or Streamline initializes, unlocking DLSS Frame Generation / MFG
//!   on RTX 30-series GPUs.
//! - Built-in `mods\` loader (`20-tequila 50adb84..b5fd652` hardened):
//!   - Searches `LARP_MODS_DIR` (when set), `<larp-root>\mods`, `<exe-dir>\mods`, and
//!     `%LOCALAPPDATA%\larp\mods` (deduplicated by filename).
//!   - Honours `load-order.txt` (one filename per line, `#` comments, UTF-8 BOM safe),
//!     reports mods in `disabled\` without loading them, and disables all mods if
//!     `all-off.txt` exists in any mod folder (`LARP_NO_MODS=1` also disables).
//!   - Symlink / Windows reserved device name hardening (`CON`/`NUL`/`COM1`/`LPT1` etc.).
//!   - Leaves `.asi` files beside a plugin host (`ViceHook.dll`) to that host unless the
//!     host fails to load, in which case falls back to loading them directly.
//! - A `winmm.dll` proxy beside `larp.exe`: `winmm.dll` is delay-loaded (`build.rs`), so it is
//!   loaded here, first, by its full path.
//! - `LARP_HOST_NAME=<file name>` (`host_name`): main module goes by that name while mods load.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

const DISABLED_DIR: &str = "disabled";
const ORDER_FILE: &str = "load-order.txt";
const OFF_MARKER: &str = "all-off.txt";
/// Plugin hosts that load the `.asi` files beside them themselves.
const ASI_HOSTS: &[&str] = &["vicehook.dll"];

static MFG_LOADED: AtomicBool = AtomicBool::new(false);

#[allow(dead_code)]
pub fn mfg_loaded() -> bool {
    MFG_LOADED.load(Ordering::Relaxed)
}

#[derive(Debug, PartialEq, Eq)]
enum ModEvent {
    Loaded(PathBuf),
    Failed(PathBuf, u32),
    LeftToHost { asi: PathBuf, host: PathBuf },
    Disabled(PathBuf),
    SkippedUnsafe(PathBuf, &'static str),
    Off(PathBuf),
    Summary { loaded: usize, failed: usize, disabled: usize },
}

#[cfg(windows)]
fn load_library(path: &Path) -> Result<(), u32> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;

    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: NUL-terminated UTF-16 path.
    let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
    if handle.is_null() {
        Err(unsafe { GetLastError() })
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn load_library(_path: &Path) -> Result<(), u32> {
    Err(0)
}

fn has_ext(path: &Path, ext: &str) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn is_mod_ext(path: &Path) -> bool {
    has_ext(path, "dll") || has_ext(path, "asi")
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Rejects Windows reserved device names (`CON`, `NUL`, `PRN`, `AUX`, `COM0..9`, `LPT0..9`,
/// superscripts `¹²³`, or trailing dot/space) and path separators.
fn windows_reserved(name: &str) -> bool {
    if name.is_empty() || name.ends_with(['.', ' ']) || name.contains(['/', '\\', ':']) {
        return true;
    }
    let stem = name
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    let numbered = |prefix: &str| {
        stem.strip_prefix(prefix).is_some_and(|digit| {
            let mut chars = digit.chars();
            matches!(
                (chars.next(), chars.next()),
                (Some('0'..='9' | '\u{b9}' | '\u{b2}' | '\u{b3}'), None)
            )
        })
    };
    matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || numbered("COM")
        || numbered("LPT")
}

fn check_safe_mod_path(path: &Path) -> Result<(), &'static str> {
    let Some(name) = path.file_name().and_then(OsStr::to_str) else {
        return Err("invalid filename");
    };
    if windows_reserved(name) {
        return Err("Windows reserved device name");
    }
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err("symlink or reparse point");
    }
    Ok(())
}

fn parse_order(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    text.trim_start_matches('\u{feff}')
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter(|line| seen.insert(line.to_ascii_lowercase()))
        .map(str::to_owned)
        .collect()
}

fn read_order(dir: &Path) -> Vec<String> {
    let path = dir.join(ORDER_FILE);
    if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Vec::new();
    }
    fs::read(&path)
        .map(|bytes| parse_order(&String::from_utf8_lossy(&bytes)))
        .unwrap_or_default()
}

fn apply_order(order: &[String], files: &mut [PathBuf]) {
    files.sort();
    if order.is_empty() {
        return;
    }
    files.sort_by_key(|path| {
        let name = file_name(path);
        order
            .iter()
            .position(|listed| listed.eq_ignore_ascii_case(&name))
            .unwrap_or(usize::MAX)
    });
}

fn mod_files(folder: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(folder) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && is_mod_ext(path))
        .collect()
}

fn is_all_off(dir: &Path) -> bool {
    dir.join(OFF_MARKER).exists()
}

fn error_meaning(code: u32) -> Option<&'static str> {
    match code {
        126 => Some("a DLL it depends on was not found"),
        127 => Some("a function it needs is missing from a DLL it depends on"),
        193 => Some("not a valid 64-bit Windows DLL"),
        _ => None,
    }
}

fn load_folders(
    folders: Vec<(Vec<String>, Vec<PathBuf>)>,
    mut load: impl FnMut(&Path) -> Result<(), u32>,
    mut event: impl FnMut(ModEvent),
) {
    let lower = |p: &Path| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase());
    let mut seen: HashSet<String> = HashSet::new();
    let mut load_one = |path: PathBuf, event: &mut dyn FnMut(ModEvent)| -> bool {
        if let Err(reason) = check_safe_mod_path(&path) {
            event(ModEvent::SkippedUnsafe(path, reason));
            return false;
        }
        match load(&path) {
            Ok(()) => {
                event(ModEvent::Loaded(path));
                true
            }
            Err(code) => {
                event(ModEvent::Failed(path, code));
                false
            }
        }
    };
    for (order, mut files) in folders {
        apply_order(&order, &mut files);
        let host = files
            .iter()
            .find(|p| lower(p).is_some_and(|n| ASI_HOSTS.contains(&n.as_str()) && !seen.contains(&n)))
            .cloned();
        let mut waiting: Vec<PathBuf> = Vec::new();
        let mut host_loaded = false;
        for path in files {
            let Some(name) = lower(&path) else {
                continue;
            };
            if !seen.insert(name) {
                continue;
            }
            if host.is_some() && has_ext(&path, "asi") {
                waiting.push(path);
            } else if host.as_ref() == Some(&path) {
                host_loaded = load_one(path, &mut event);
            } else {
                load_one(path, &mut event);
            }
        }
        for asi in waiting {
            match &host {
                Some(host) if host_loaded => event(ModEvent::LeftToHost {
                    asi,
                    host: host.clone(),
                }),
                _ => {
                    load_one(asi, &mut event);
                }
            }
        }
    }
}

fn load_from(
    dirs: &[PathBuf],
    load: impl FnMut(&Path) -> Result<(), u32>,
    mut event: impl FnMut(ModEvent),
) {
    if let Some(dir) = dirs.iter().find(|dir| is_all_off(dir)) {
        event(ModEvent::Off(dir.join(OFF_MARKER)));
        return;
    }
    let folders = dirs
        .iter()
        .map(|dir| (read_order(dir), mod_files(dir)))
        .collect();
    let (mut loaded, mut failed, mut left, mut disabled) = (0, 0, 0, 0);
    load_folders(folders, load, |e| {
        match e {
            ModEvent::Loaded(_) => loaded += 1,
            ModEvent::Failed(..) => failed += 1,
            ModEvent::LeftToHost { .. } => left += 1,
            _ => {}
        }
        event(e);
    });
    for dir in dirs {
        let mut files = mod_files(&dir.join(DISABLED_DIR));
        files.sort();
        for path in files {
            disabled += 1;
            event(ModEvent::Disabled(path));
        }
    }
    if loaded + failed + left + disabled > 0 {
        event(ModEvent::Summary {
            loaded,
            failed,
            disabled,
        });
    }
}

fn mod_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |dir: PathBuf| {
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    };
    if let Some(dir) = std::env::var_os("LARP_MODS_DIR").filter(|v| !v.is_empty()) {
        push_unique(PathBuf::from(dir));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(bin_dir) = exe.parent()
    {
        if let Some(root) = bin_dir.parent() {
            push_unique(root.join("mods"));
        }
        push_unique(bin_dir.join("mods"));
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        push_unique(local.join("larp").join("mods"));
    }
    dirs
}

fn find_mfg_dll() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("LARP_MFG_UNLOCKER_DLL")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        return Some(explicit);
    }
    let enabled = std::env::var("LARP_MFG_UNLOCKER").is_ok_and(|v| v.trim() == "1");
    if !enabled {
        return None;
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(bin_dir) = exe.parent()
    {
        candidates.push(bin_dir.join("mfg").join("winmm.dll"));
        if let Some(root) = bin_dir.parent() {
            candidates.push(root.join("mfg").join("winmm.dll"));
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        candidates.push(local.join("larp").join("mfg").join("winmm.dll"));
        candidates.push(local.join("darner").join("mfg").join("winmm.dll"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Loads MFG Unlocker before D3D12 / Streamline initialization when requested.
pub fn load_mfg() {
    let Some(dll) = find_mfg_dll() else {
        if std::env::var("LARP_MFG_UNLOCKER").is_ok_and(|v| v.trim() == "1") {
            tracing::warn!(
                "LARP_MFG_UNLOCKER=1 set, but winmm.dll was not found in mfg\\, %LOCALAPPDATA%\\larp\\mfg\\, or %LOCALAPPDATA%\\darner\\mfg\\"
            );
        }
        return;
    };
    match load_library(&dll) {
        Ok(()) => {
            MFG_LOADED.store(true, Ordering::Relaxed);
            tracing::info!(path = %dll.display(), "MFG Unlocker loaded (Backspace opens its menu)");
            eprintln!("MFG Unlocker loaded ({}). Backspace opens its menu.", dll.display());
        }
        Err(code) => {
            tracing::warn!(path = %dll.display(), error = code, "MFG Unlocker failed to load");
            eprintln!("MFG Unlocker did not load (Windows error {code}): running without it.");
        }
    }
}

fn report(event: ModEvent) {
    match event {
        ModEvent::Loaded(dll) => {
            let name = file_stem(&dll);
            tracing::info!(mod_name = %name, path = %dll.display(), "mod loaded");
            eprintln!("Mod {name} loaded ({}).", dll.display());
        }
        ModEvent::Failed(dll, code) => {
            let name = file_stem(&dll);
            let meaning = error_meaning(code).map(|m| format!(": {m}")).unwrap_or_default();
            tracing::warn!(mod_name = %name, path = %dll.display(), error = code, "mod failed to load");
            eprintln!("Mod {name} did not load (Windows error {code}{meaning}): running without it.");
        }
        ModEvent::LeftToHost { asi, host } => {
            let name = file_stem(&asi);
            let host_file = file_name(&host);
            tracing::info!(mod_name = %name, path = %asi.display(), host = %host.display(), "mod left to its plugin host");
            eprintln!("Mod {name}: left to {host_file}, which loads the .asi files beside it.");
        }
        ModEvent::Disabled(dll) => {
            let name = file_stem(&dll);
            tracing::info!(mod_name = %name, path = %dll.display(), "mod skipped (disabled)");
            eprintln!("Mod {name}: skipped (disabled).");
        }
        ModEvent::SkippedUnsafe(dll, reason) => {
            let name = file_stem(&dll);
            tracing::warn!(mod_name = %name, path = %dll.display(), reason, "mod skipped (unsafe path)");
            eprintln!("Mod {name}: skipped ({reason}).");
        }
        ModEvent::Off(marker) => {
            tracing::info!(marker = %marker.display(), "mods: off");
            eprintln!("mods: off ({} exists)", marker.display());
        }
        ModEvent::Summary {
            loaded,
            failed,
            disabled,
        } => {
            tracing::info!(loaded, failed, disabled, "mods summary");
            eprintln!("mods: {loaded} loaded, {failed} failed, {disabled} disabled");
        }
    }
}

/// Loads `.dll` and `.asi` mods (honouring `load-order.txt`, `disabled\`, and `all-off.txt`),
/// unless `LARP_NO_MODS=1`.
pub fn load_mods() {
    if std::env::var("LARP_NO_MODS").is_ok_and(|v| v.trim() == "1") {
        tracing::info!("mods: off (LARP_NO_MODS=1)");
        return;
    }
    load_from(&mod_dirs(), load_library, report);
}

/// Returns whether `VISE_STATUS_TOGGLE_VK` should be defaulted to `"0"` so
/// VISE's bundled `vise-menu.asi` starts its diagnostic status overlay hidden
/// without stealing a hotkey (`08-victory-xmem` `f89a5870`, GPL-3.0-or-later).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn should_default_vise_status_vk(existing: Option<&OsStr>) -> bool {
    existing.is_none()
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn is_vise_mod_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "vicehook.dll"
        || (lower.starts_with("vise") && (lower.ends_with(".dll") || lower.ends_with(".asi")))
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn has_vise_payload(dirs: &[PathBuf], exe_dir: Option<&Path>) -> bool {
    if exe_dir.is_some_and(|d| {
        d.join("vise_core.dll").is_file() || d.join("vise").join("vise_core.dll").is_file()
    }) {
        return true;
    }
    if dirs.iter().any(|d| is_all_off(d)) {
        return false;
    }
    dirs.iter().any(|dir| {
        dir.join("vise").join("vise_core.dll").is_file()
            || mod_files(dir).iter().any(|p| is_vise_mod_name(&file_name(p)))
    })
}

/// Defaults `VISE_STATUS_TOGGLE_VK=0` (when unset by the user) if a VISE or
/// `ViceHook` payload is present, before loading any DLL so `set_var` runs
/// while startup is still single-threaded.
#[cfg(windows)]
fn ensure_vise_status_default() {
    if !should_default_vise_status_vk(std::env::var_os("VISE_STATUS_TOGGLE_VK").as_deref()) {
        return;
    }
    let mods_disabled = std::env::var("LARP_NO_MODS").is_ok_and(|v| v.trim() == "1");
    let dirs = if mods_disabled { Vec::new() } else { mod_dirs() };
    let exe = std::env::current_exe().ok();
    let exe_dir = exe.as_deref().and_then(Path::parent);
    if has_vise_payload(&dirs, exe_dir) {
        // SAFETY: called from `load_all` during single-threaded startup before
        // `load_winmm` / `load_mfg` / `load_mods` can spawn DLL threads.
        unsafe { std::env::set_var("VISE_STATUS_TOGGLE_VK", "0") };
        tracing::info!("mods: defaulted VISE_STATUS_TOGGLE_VK=0 (set explicitly to override)");
    }
}

/// Loads `winmm.dll` (a proxy beside `larp.exe`, else Windows' own), MFG
/// Unlocker and `mods\`, in that order.
pub fn load_all(host: crate::host_name::Guard) {
    #[cfg(windows)]
    ensure_vise_status_default();
    load_winmm(host.shown_as());
    load_mfg();
    load_mods();
    drop(host);
}

#[cfg(windows)]
fn load_winmm(host_name: Option<&str>) {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW, LoadLibraryW};
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

    fn wide(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(Some(0)).collect()
    }
    let beside = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|d| d.join("winmm.dll")))
        .filter(|p| p.is_file());
    let name = wide("winmm.dll".as_ref());
    // SAFETY: NUL-terminated name.
    let mut module = unsafe { GetModuleHandleW(name.as_ptr()) };
    let already = !module.is_null();
    if module.is_null() {
        let target = beside.as_ref().map_or(name.clone(), |p| wide(p.as_os_str()));
        // SAFETY: NUL-terminated path or name.
        module = unsafe { LoadLibraryW(target.as_ptr()) };
    }
    if module.is_null() {
        tracing::warn!("winmm.dll did not load");
        eprintln!("mods: winmm.dll did not load.");
        return;
    }
    let mut path = [0u16; 520];
    // SAFETY: our own buffer and its length.
    let n = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..n as usize]);
    let mut system = [0u16; 260];
    // SAFETY: our own buffer and its length.
    let n = unsafe { GetSystemDirectoryW(system.as_mut_ptr(), system.len() as u32) };
    let system = String::from_utf16_lossy(&system[..n as usize]).to_ascii_lowercase();
    let is_system = path.to_ascii_lowercase().starts_with(&system);
    let kind = if is_system { "Windows' own" } else { "proxy beside larp" };
    let when = if already { "already loaded at startup" } else { "loaded now" };
    let host = host_name.map_or("real name".to_owned(), |n| format!("shown as {n}"));
    tracing::info!(path = %path, kind, when, host = %host, "winmm.dll");
    println!("mods           winmm.dll: {path} ({kind}, {when}); program {host} while it loaded");
    if is_system && beside.is_some() {
        tracing::warn!("a winmm.dll beside larp.exe exists, but Windows' own is the one loaded");
        println!("mods           winmm.dll beside larp.exe NOT in use: Windows' own was loaded first");
    }
}

#[cfg(not(windows))]
fn load_winmm(_host_name: Option<&str>) {}

#[cfg(test)]
mod tests {
    use super::{
        ModEvent, error_meaning, has_vise_payload, load_folders, load_from,
        should_default_vise_status_vk, windows_reserved,
    };
    use std::path::{Path, PathBuf};

    fn run(folders: Vec<Vec<&str>>, fail: &[&str]) -> Vec<ModEvent> {
        let folders = folders
            .into_iter()
            .map(|f| (Vec::new(), f.into_iter().map(PathBuf::from).collect()))
            .collect();
        let mut events = Vec::new();
        load_folders(
            folders,
            |p| if fail.iter().any(|f| p.ends_with(f)) { Err(126) } else { Ok(()) },
            |e| events.push(e),
        );
        events
    }

    #[test]
    fn loads_dlls_and_asis_and_skips_duplicate_names() {
        let events = run(vec![vec!["a/menu.dll", "a/trainer.asi"], vec!["b/MENU.dll", "b/other.dll"]], &[]);
        assert_eq!(
            events,
            vec![
                ModEvent::Loaded("a/menu.dll".into()),
                ModEvent::Loaded("a/trainer.asi".into()),
                ModEvent::Loaded("b/other.dll".into()),
            ]
        );
    }

    #[test]
    fn asis_beside_vicehook_are_left_to_it_unless_it_fails() {
        let events = run(vec![vec!["m/x.asi", "m/ViceHook.dll"]], &[]);
        assert_eq!(
            events,
            vec![
                ModEvent::Loaded("m/ViceHook.dll".into()),
                ModEvent::LeftToHost {
                    asi: "m/x.asi".into(),
                    host: "m/ViceHook.dll".into()
                },
            ]
        );
        let events = run(vec![vec!["m/x.asi", "m/ViceHook.dll"]], &["ViceHook.dll"]);
        assert_eq!(
            events,
            vec![
                ModEvent::Failed("m/ViceHook.dll".into(), 126),
                ModEvent::Loaded("m/x.asi".into())
            ]
        );
    }

    struct Temp(PathBuf);

    impl Temp {
        fn new(test: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("larp-mods-{test}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Temp(dir)
        }

        fn write(&self, name: &str, text: &str) -> PathBuf {
            let path = self.0.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, text).unwrap();
            path
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn from(dirs: &[&Path], fail: &[&str]) -> Vec<ModEvent> {
        let dirs: Vec<PathBuf> = dirs.iter().map(|d| d.to_path_buf()).collect();
        let mut events = Vec::new();
        load_from(
            &dirs,
            |p| if fail.iter().any(|f| p.ends_with(f)) { Err(193) } else { Ok(()) },
            |e| events.push(e),
        );
        events
    }

    #[test]
    fn follows_load_order_skips_disabled_and_honors_all_off() {
        let temp = Temp::new("order");
        let a = temp.write("mods/a.dll", "");
        let b = temp.write("mods/b.asi", "");
        let c = temp.write("mods/c.dll", "");
        let off = temp.write("mods/disabled/d.dll", "");
        temp.write("mods/load-order.txt", "\u{feff}# first\r\nC.DLL\r\nunknown.dll\r\n");
        assert_eq!(
            from(&[&temp.0.join("mods")], &["a.dll"]),
            vec![
                ModEvent::Loaded(c),
                ModEvent::Failed(a, 193),
                ModEvent::Loaded(b),
                ModEvent::Disabled(off),
                ModEvent::Summary {
                    loaded: 2,
                    failed: 1,
                    disabled: 1
                },
            ]
        );
        let marker = temp.write("mods/all-off.txt", "");
        assert_eq!(from(&[&temp.0.join("mods")], &[]), vec![ModEvent::Off(marker)]);
    }

    #[test]
    fn rejects_windows_reserved_device_names() {
        for bad in ["CON.dll", "nul.asi", "COM1.dll", "lpt9.asi", "bad.", "bad "] {
            assert!(windows_reserved(bad), "{bad}");
        }
        for ok in ["ViceHook.dll", "menu.asi", "combat.dll"] {
            assert!(!windows_reserved(ok), "{ok}");
        }
        assert!(error_meaning(126).is_some());
        assert!(error_meaning(127).is_some());
        assert!(error_meaning(193).is_some());
        assert_eq!(error_meaning(5), None);
    }

    #[test]
    fn vise_status_vk_defaults_only_when_unset_and_payload_detected() {
        use std::ffi::OsStr;

        assert!(should_default_vise_status_vk(None));
        assert!(!should_default_vise_status_vk(Some(OsStr::new("HOME"))));
        assert!(!should_default_vise_status_vk(Some(OsStr::new("0"))));
        assert!(!should_default_vise_status_vk(Some(OsStr::new(""))));

        let temp = Temp::new("vise");
        let mods = temp.0.join("mods");
        let exe = temp.0.join("bin");
        assert!(!has_vise_payload(&[mods.clone()], Some(&exe)));

        temp.write("mods/other.dll", "");
        assert!(!has_vise_payload(&[mods.clone()], Some(&exe)));

        let hook = temp.write("mods/ViceHook.dll", "");
        assert!(has_vise_payload(&[mods.clone()], Some(&exe)));

        let marker = temp.write("mods/all-off.txt", "");
        assert!(!has_vise_payload(&[mods.clone()], Some(&exe)));
        std::fs::remove_file(marker).unwrap();
        std::fs::remove_file(hook).unwrap();

        let nested = temp.write("mods/vise/vise_core.dll", "");
        assert!(has_vise_payload(&[mods.clone()], Some(&exe)));
        std::fs::remove_file(nested).unwrap();

        temp.write("bin/vise_core.dll", "");
        assert!(has_vise_payload(&[mods], Some(&exe)));
    }
}
