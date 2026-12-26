//! `LARP_D3D12_BACKGROUND` (off by default; `=1` leaves the runtime's
//! background shader compilation as it is): switches off D3D12's
//! "D3D Background Thread" re-compilation via
//! `ID3D12Device6::SetBackgroundProcessingMode` so it cannot consume
//! 30-150 ms/frame of CPU after pipelines load.
//!
//! Also exposes `larp windows-dev-mode` ([`command`]) to check/enable Windows
//! Developer Mode (`AllowDevelopmentWithoutDevLicense`) so D3D12 allows
//! `SetBackgroundProcessingMode` cleanly without falling back to `bgidle`.
//! Ported from `05-larp-dilih` / `09-darner` (GPL-3.0-or-later).

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK, D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
    ID3D12Device, ID3D12Device6,
};
use windows::core::Interface;

/// Where Windows keeps the Developer Mode setting (`HKEY_LOCAL_MACHINE`).
pub const DEV_MODE_KEY: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock";
/// The DWORD that is 1 when Developer Mode is enabled.
pub const DEV_MODE_VALUE: &str = "AllowDevelopmentWithoutDevLicense";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Off,
    LeftOn,
    NoDevice6,
    Refused,
}

impl Outcome {
    pub(crate) fn still_running_unasked(self) -> bool {
        matches!(self, Outcome::NoDevice6 | Outcome::Refused)
    }
}

/// Whether `SetBackgroundProcessingMode` was checked at device creation and
/// whether background shader compilation stayed active unasked (e.g. Windows
/// Developer Mode off).
static BG_CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static BG_STILL_RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Returns `Some(true)` once [`at_device`] ran and the runtime left background
/// shader work active unasked (`Refused` / `NoDevice6`), `Some(false)` when
/// switched off or explicitly kept via `LARP_D3D12_BACKGROUND=1`, and `None`
/// before device initialization.
pub(crate) fn still_running_unasked() -> Option<bool> {
    if !BG_CHECKED.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    Some(BG_STILL_RUNNING.load(std::sync::atomic::Ordering::Relaxed))
}

/// Called once the host device is made.
pub(crate) fn at_device(device: &ID3D12Device) {
    let outcome = switch_off(device);
    let unasked = outcome.still_running_unasked();
    BG_STILL_RUNNING.store(unasked, std::sync::atomic::Ordering::Relaxed);
    BG_CHECKED.store(true, std::sync::atomic::Ordering::Release);
    crate::bgidle::start(unasked);
}

fn switch_off(device: &ID3D12Device) -> Outcome {
    let keep = std::env::var("LARP_D3D12_BACKGROUND").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    });
    if keep {
        tracing::info!(
            "the runtime's background shader work is left as it is (LARP_D3D12_BACKGROUND=1)"
        );
        return Outcome::LeftOn;
    }
    let Ok(device6) = device.cast::<ID3D12Device6>() else {
        tracing::warn!(
            "LARP_D3D12_BACKGROUND: the device has no ID3D12Device6; background work left as it is"
        );
        return Outcome::NoDevice6;
    };
    // SAFETY: a plain device setting; no event or out value.
    let set = unsafe {
        device6.SetBackgroundProcessingMode(
            D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
            D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
            None,
            None,
        )
    };
    match set {
        Ok(()) => {
            tracing::info!(
                ok = true,
                "the runtime's background shader work is switched off, off by default (LARP_D3D12_BACKGROUND=1 turns it back on)"
            );
            Outcome::Off
        }
        Err(e) => {
            let dev = developer_mode();
            tracing::warn!(
                ok = false,
                error = %e,
                windows_developer_mode = developer_mode_word(dev),
                "{}",
                refused_text(dev)
            );
            Outcome::Refused
        }
    }
}

fn refused_text(dev: Option<bool>) -> &'static str {
    match dev {
        Some(true) => {
            "the runtime's background shader work could NOT be switched off, though Windows Developer Mode is on: \
             the graphics driver keeps compiling shaders again on its \"D3D Background\" threads for minutes after \
             pipelines load, beside the game; \
             LARP_D3D_BG_IDLE lowers those threads to idle priority"
        }
        _ => {
            "the runtime's background shader work could NOT be switched off: SetBackgroundProcessingMode needs Windows \
             Developer Mode, which is off on this PC. The graphics driver keeps compiling shaders again on its \"D3D \
             Background\" threads for minutes after pipelines load, beside the game (known to trigger \
             nvwgf2umx.dll+0xfd8ab9 0xC0000409 aborts in SetPipelineState on NVIDIA driver 621.47). Run \
             `larp windows-dev-mode` as Administrator (or Windows Settings > System > For developers, where it can be \
             turned off again); meanwhile LARP_D3D_BG_IDLE lowers those threads to idle priority and NVIDIA builds \
             enable striped SetPipelineState locking automatically (LARP_PSO_FIRST_BIND_LOCK=always|first|0 overrides)"
        }
    }
}

fn developer_mode_word(dev: Option<bool>) -> &'static str {
    match dev {
        Some(true) => "on",
        Some(false) => "off",
        None => "unknown (the registry value could not be read)",
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Windows Developer Mode as the registry has it: `Some(false)` when missing or 0,
/// `None` if the registry could not be queried for another reason.
pub fn developer_mode() -> Option<bool> {
    use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW};
    let (key, name) = (wide(DEV_MODE_KEY), wide(DEV_MODE_VALUE));
    let mut value = 0u32;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: NUL-terminated names and a DWORD-sized out value.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&raw mut value).cast(),
            &mut size,
        )
    };
    match status {
        ERROR_SUCCESS => Some(value != 0),
        ERROR_FILE_NOT_FOUND => Some(false),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnOn {
    WasOn,
    TurnedOn,
    NeedsAdministrator,
    Failed(u32),
}

fn turn_on() -> TurnOn {
    use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, REG_DWORD, RegSetKeyValueW};
    if developer_mode() == Some(true) {
        return TurnOn::WasOn;
    }
    let (key, name) = (wide(DEV_MODE_KEY), wide(DEV_MODE_VALUE));
    let one = 1u32;
    // SAFETY: NUL-terminated names and a DWORD's bytes; creates the key if missing.
    let status = unsafe {
        RegSetKeyValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            REG_DWORD,
            (&raw const one).cast(),
            size_of::<u32>() as u32,
        )
    };
    match status {
        ERROR_SUCCESS if developer_mode() == Some(true) => TurnOn::TurnedOn,
        ERROR_SUCCESS => TurnOn::Failed(0),
        ERROR_ACCESS_DENIED => TurnOn::NeedsAdministrator,
        other => TurnOn::Failed(other),
    }
}

/// `larp windows-dev-mode`: enables Windows Developer Mode.
/// Exit codes: `0` on (now or already), `1` failed, `2` needs Administrator rights.
pub fn command() -> i32 {
    match turn_on() {
        TurnOn::WasOn => {
            println!("Windows Developer Mode: on already");
            0
        }
        TurnOn::TurnedOn => {
            println!(
                "Windows Developer Mode: turned on (the game can switch the driver's background shader work off; \
                 Windows Settings > System > For developers turns it off again)"
            );
            0
        }
        TurnOn::NeedsAdministrator => {
            println!("Windows Developer Mode: turning it on needs administrator rights");
            2
        }
        TurnOn::Failed(code) => {
            println!("Windows Developer Mode: could not be turned on (registry error {code})");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_refused_or_missing_call_leaves_the_threads_unasked() {
        assert!(Outcome::Refused.still_running_unasked());
        assert!(Outcome::NoDevice6.still_running_unasked());
        assert!(!Outcome::Off.still_running_unasked());
        assert!(!Outcome::LeftOn.still_running_unasked());
    }

    #[test]
    fn the_warning_names_developer_mode_and_the_way_back() {
        let off = refused_text(Some(false));
        for want in ["Windows Developer Mode", "windows-dev-mode", "For developers", "LARP_D3D_BG_IDLE"] {
            assert!(off.contains(want), "{want}");
        }
        assert_eq!(refused_text(None), off);
        assert!(refused_text(Some(true)).contains("though Windows Developer Mode is on"));
    }

    #[test]
    fn this_pc_answers() {
        assert!(developer_mode().is_some());
    }
}
