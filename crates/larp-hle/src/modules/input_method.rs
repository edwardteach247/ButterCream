//! Disables Wine's X11 input method (`UseXIM`) for this executable before
//! `winex11.drv` reads it, so held keys at low FPS do not stall releases behind
//! `fcitx`/`ibus` round-trips (`W23E-1(c)`, adapted from `02-larpcity de9b8a6f3`
//! `#1369`, `GPL-3.0-or-later`).
//!
//! Opt out with `LARP_IME_DETACH=0` (which also removes our prior per-app entry).

use std::ffi::OsStr;

use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS, FILETIME};
use windows_sys::Win32::System::Registry::{
    HKEY_CURRENT_USER, KEY_QUERY_VALUE, REG_SZ, RRF_RT_REG_SZ, RegCloseKey, RegDeleteKeyValueW,
    RegGetValueW, RegOpenKeyExW, RegQueryInfoKeyW, RegSetKeyValueW,
};

const WINE: &str = r"Software\Wine";
const VALUE: &str = "UseXIM";
/// Wine inspects only the first byte; trailing marker distinguishes our entry.
const OURS: &str = "n (larp)";

pub(crate) fn detached() -> bool {
    detached_by(std::env::var("LARP_IME_DETACH").ok().as_deref())
}

fn detached_by(asked: Option<&str>) -> bool {
    asked.map(str::trim) != Some("0")
}

/// External XIM server named by `XMODIFIERS` (`@im=fcitx`, `@im=ibus`, ...).
fn server(modifiers: Option<&str>) -> Option<&str> {
    let (_, rest) = modifiers?.split_once("@im=")?;
    let name = rest.split('@').next().unwrap_or_default().trim();
    (!matches!(name, "" | "none" | "local")).then_some(name)
}

#[derive(Debug, PartialEq, Eq)]
pub enum Settled {
    Left,
    Off,
    NextStart,
    BackNextStart,
    Players,
    PlayersNextStart,
    Failed(u32),
}

impl Settled {
    pub fn log(&self) {
        match self {
            Self::Left => {}
            Self::Off => tracing::info!(
                "keyboard: Wine UseXIM disabled for this game (LARP_IME_DETACH=0 leaves it on)"
            ),
            Self::NextStart => tracing::warn!(
                "keyboard: Wine UseXIM disabled from next launch (winex11.drv loaded earlier)"
            ),
            Self::BackNextStart => tracing::warn!(
                "keyboard: Wine UseXIM re-enabled from next launch"
            ),
            Self::Players => tracing::info!(
                "keyboard: player UseXIM setting detected in Wine registry; left unchanged"
            ),
            Self::PlayersNextStart => tracing::warn!(
                "keyboard: player UseXIM setting restored from next launch"
            ),
            Self::Failed(error) => tracing::warn!(
                error,
                "keyboard: could not update Wine UseXIM; start with XMODIFIERS=@im=none to avoid XIM key stalls"
            ),
        }
    }
}

/// True when running under Wine/Proton (`ntdll!wine_get_version` present).
fn on_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    // SAFETY: static NUL-terminated module and export names.
    unsafe {
        let ntdll = GetModuleHandleW(wide("ntdll.dll").as_ptr());
        !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
    }
}

/// Disables Wine `UseXIM` for the current executable before any window or X11 driver init.
pub fn settle() -> Settled {
    if !on_wine() {
        return Settled::Left;
    }
    let Some(exe) = std::env::current_exe()
        .ok()
        .and_then(|p| Some(p.file_name()?.to_str()?.to_owned()))
    else {
        return Settled::Left;
    };
    let modifiers = std::env::var_os("XMODIFIERS");
    let wanted = detached() && server(modifiers.as_deref().and_then(OsStr::to_str)).is_some();
    settle_in(WINE, &exe, wanted, driver_loaded().then(process_began))
}

fn driver_loaded() -> bool {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    // SAFETY: NUL-terminated ASCII module name.
    unsafe { !GetModuleHandleW(wide("winex11.drv").as_ptr()).is_null() }
}

fn process_began() -> u64 {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let [mut began, mut ended, mut kernel, mut user] = [NO_TIME; 4];
    // SAFETY: valid process handle and writable FILETIME slots.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut began, &mut ended, &mut kernel, &mut user) };
    ticks(began)
}

fn settle_in(wine: &str, exe: &str, wanted: bool, driver_since: Option<u64>) -> Settled {
    let of_exe = format!(r"{wine}\AppDefaults\{exe}\X11 Driver");
    let set = read(&of_exe);
    let ours = set.as_deref() == Some(OURS);
    let players_global =
        wanted && (ours || set.is_none()) && read(&format!(r"{wine}\X11 Driver")).is_some();
    if !wanted || players_global {
        if !ours {
            return if players_global { Settled::Players } else { Settled::Left };
        }
        return match delete(&of_exe) {
            Ok(()) if players_global && driver_since.is_some() => Settled::PlayersNextStart,
            Ok(()) if players_global => Settled::Players,
            Ok(()) if driver_since.is_some() => Settled::BackNextStart,
            Ok(()) => Settled::Left,
            Err(error) => Settled::Failed(error),
        };
    }
    if !ours {
        if set.is_some() {
            return Settled::Players;
        }
        if let Err(error) = write(&of_exe) {
            return Settled::Failed(error);
        }
    }
    match driver_since {
        Some(began) if written(&of_exe) >= began => Settled::NextStart,
        _ => Settled::Off,
    }
}

const NO_TIME: FILETIME = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };

fn ticks(time: FILETIME) -> u64 {
    u64::from(time.dwHighDateTime) << 32 | u64::from(time.dwLowDateTime)
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn read(key: &str) -> Option<String> {
    let (key, value) = (wide(key), wide(VALUE));
    let mut text = [0u16; 64];
    let mut bytes = size_of_val(&text) as u32;
    // SAFETY: NUL-terminated names and valid output buffer.
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            text.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    match status {
        ERROR_FILE_NOT_FOUND => None,
        ERROR_SUCCESS => Some(String::from_utf16_lossy(
            text.split(|&c| c == 0).next().unwrap_or_default(),
        )),
        _ => Some(String::new()),
    }
}

fn written(key: &str) -> u64 {
    use std::ptr::{null, null_mut};
    let key = wide(key);
    let (mut open, mut time) = (null_mut(), NO_TIME);
    // SAFETY: NUL-terminated subkey name and writable handle slot.
    if unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, key.as_ptr(), 0, KEY_QUERY_VALUE, &mut open) }
        != ERROR_SUCCESS
    {
        return u64::MAX;
    }
    // SAFETY: `open` is closed immediately after querying last-write timestamp.
    let status = unsafe {
        let st = RegQueryInfoKeyW(
            open,
            null_mut(),
            null_mut(),
            null(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            &mut time,
        );
        RegCloseKey(open);
        st
    };
    if status == ERROR_SUCCESS { ticks(time) } else { u64::MAX }
}

fn write(key: &str) -> Result<(), u32> {
    let (key, value, text) = (wide(key), wide(VALUE), wide(OURS));
    // SAFETY: NUL-terminated names and UTF-16 value buffer.
    let status = unsafe {
        RegSetKeyValueW(
            HKEY_CURRENT_USER,
            key.as_ptr(),
            value.as_ptr(),
            REG_SZ,
            text.as_ptr().cast(),
            size_of_val(text.as_slice()) as u32,
        )
    };
    if status == ERROR_SUCCESS { Ok(()) } else { Err(status) }
}

fn delete(key: &str) -> Result<(), u32> {
    let (key, value) = (wide(key), wide(VALUE));
    // SAFETY: NUL-terminated names.
    let status = unsafe { RegDeleteKeyValueW(HKEY_CURRENT_USER, key.as_ptr(), value.as_ptr()) };
    if status == ERROR_SUCCESS || status == ERROR_FILE_NOT_FOUND {
        Ok(())
    } else {
        Err(status)
    }
}

#[cfg(test)]
mod tests {
    use windows_sys::Win32::System::Registry::RegDeleteTreeW;

    use super::*;

    #[test]
    fn only_external_xim_servers_trigger_detach() {
        for (modifiers, name) in [
            (Some("@im=fcitx"), Some("fcitx")),
            (Some("@im=ibus"), Some("ibus")),
            (Some("@foo=bar@im=SCIM@x=y"), Some("SCIM")),
            (Some("@im=none"), None),
            (Some("@im=local"), None),
            (Some("@im="), None),
            (Some(""), None),
            (Some("fcitx"), None),
            (None, None),
        ] {
            assert_eq!(server(modifiers), name, "XMODIFIERS={modifiers:?}");
        }
        assert!(!detached_by(Some("0")));
        assert!(!detached_by(Some("0 ")));
        assert!(detached_by(None));
        assert!(detached_by(Some("1")));
    }

    #[test]
    fn settle_in_respects_players_setting_and_cleans_up() {
        struct ScopedKey(String);
        impl Drop for ScopedKey {
            fn drop(&mut self) {
                // SAFETY: test-owned HKCU subtree.
                unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, wide(&self.0).as_ptr()) };
            }
        }
        let root = ScopedKey(format!(r"Software\larp-tests\{}-xim", std::process::id()));
        let app = format!(r"{}\AppDefaults\larp.exe\X11 Driver", root.0);
        assert_eq!(settle_in(&root.0, "larp.exe", false, None), Settled::Left);
        assert_eq!(settle_in(&root.0, "larp.exe", true, None), Settled::Off);
        assert_eq!(read(&app).as_deref(), Some(OURS));
        // Disable removes our own marker.
        assert_eq!(settle_in(&root.0, "larp.exe", false, None), Settled::Left);
        assert_eq!(read(&app), None);
        // Player override is never clobbered.
        let (k, v, t) = (wide(&app), wide(VALUE), wide("y"));
        unsafe {
            assert_eq!(
                RegSetKeyValueW(HKEY_CURRENT_USER, k.as_ptr(), v.as_ptr(), REG_SZ, t.as_ptr().cast(), size_of_val(t.as_slice()) as u32),
                ERROR_SUCCESS
            );
        }
        assert_eq!(settle_in(&root.0, "larp.exe", true, None), Settled::Players);
        assert_eq!(read(&app).as_deref(), Some("y"));
    }
}
