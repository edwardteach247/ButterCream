//! Windows' timeout detection and recovery (TDR) for the host GPU, read once
//! when the host device is made (#1054).
//!
//! With `TdrLevel` 0 a GPU that stops answering is never reset: a slow or
//! hung world frame freezes the whole desktop, and the runtime never sees a
//! device removal it could report. With 1 the timeout is a blue screen. Both
//! are set by hand (often to keep slow frames from being reset), so the log
//! names them; raising `TdrDelay` is what gives slow frames room.

use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
use windows_sys::Win32::System::Registry::{
    HKEY_LOCAL_MACHINE, REG_DWORD, RRF_RT_REG_DWORD, RegDeleteKeyValueW, RegGetValueW,
    RegSetKeyValueW,
};

/// Where Windows keeps the values.
const KEY: &str = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers";

/// The TDR values in the registry; `None` where one is not set and Windows
/// uses its default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tdr {
    /// 0 off, 1 bugcheck, 2 recover to VGA, 3 recover (the default).
    pub(crate) level: Option<u32>,
    /// Seconds the GPU may take before it counts as hung (default 2).
    pub(crate) delay: Option<u32>,
    /// Seconds a driver call may take (default 5).
    pub(crate) ddi_delay: Option<u32>,
}

/// Whether Windows TDR registry keys should be probed (false under Wine/Proton,
/// `W12E-2` / `02-larpcity b4c43083f`).
fn should_probe_registry(on_wine: bool) -> bool {
    !on_wine
}

impl Tdr {
    #[cold]
    #[inline(never)]
    pub(crate) fn read() -> Option<Self> {
        Self::read_with(crate::host::on_wine(), dword)
    }

    #[cold]
    #[inline(never)]
    fn read_with(on_wine: bool, mut read_dword: impl FnMut(&str) -> Option<u32>) -> Option<Self> {
        if !should_probe_registry(on_wine) {
            return None;
        }
        Some(Tdr {
            level: read_dword("TdrLevel"),
            delay: read_dword("TdrDelay"),
            ddi_delay: read_dword("TdrDdiDelay"),
        })
    }

    /// What a hung GPU would do to the PC with these values, when that is
    /// worse than a device removal the runtime reports.
    #[cold]
    #[inline(never)]
    pub(crate) fn warning(&self) -> Option<&'static str> {
        match self.level {
            Some(0) => Some(
                "TdrLevel is 0: Windows never resets a hung GPU, so a GPU hang freezes \
                 the whole PC instead of ending the run with a device removal; delete \
                 TdrLevel (or set it to 3) and raise TdrDelay to give slow frames room",
            ),
            Some(1) => Some(
                "TdrLevel is 1: a GPU timeout stops Windows with a blue screen instead \
                 of ending the run with a device removal; delete TdrLevel (or set it \
                 to 3) and raise TdrDelay to give slow frames room",
            ),
            _ => None,
        }
    }
}

/// A DWORD value under [`KEY`]; `None` when it is missing or not a DWORD.
#[cold]
#[inline(never)]
fn dword(name: &str) -> Option<u32> {
    let key = wide(KEY);
    let name = wide(name);
    let mut value = 0u32;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: `key` and `name` are NUL-terminated UTF-16 strings that outlive
    // the call, and `value` has room for the `size` bytes a DWORD takes.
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
    (status == ERROR_SUCCESS).then_some(value)
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn shown(value: Option<u32>) -> String {
    value.map_or_else(|| "default".to_owned(), |v| v.to_string())
}

/// The `TdrDelay`, seconds, from which no hint is given on a removal, and the
/// value `larp tdr --delay` suggests (`larpcity/larp` #4990).
pub const ROOMY_DELAY: u32 = 10;

/// Windows' own `TdrDdiDelay` when the value is not set, seconds.
pub const DEFAULT_DDI_DELAY: u32 = 5;

/// `DXGI_ERROR_DEVICE_HUNG`, `DXGI_ERROR_DEVICE_RESET`, `DXGI_ERROR_DEVICE_REMOVED`,
/// and `DXGI_ERROR_DRIVER_INTERNAL_ERROR` (`02-larpcity 390b460b` `#130`, `47-clancy-larp b3c2885`).
pub(crate) const DXGI_DEVICE_REMOVED: u32 = 0x887A_0005;
pub(crate) const DXGI_DEVICE_HUNG: u32 = 0x887A_0006;
pub(crate) const DXGI_DEVICE_RESET: u32 = 0x887A_0007;
pub(crate) const DXGI_DRIVER_INTERNAL_ERROR: u32 = 0x887A_0020;

/// Friendly explanation for common DXGI device-removal HRESULTs (`W12E-2`, `47-clancy-larp b3c2885`).
pub(crate) fn removal_reason_label(reason: Option<u32>) -> Option<&'static str> {
    match reason? {
        DXGI_DEVICE_HUNG => Some("DEVICE_HUNG: the GPU stopped on a command or faulted and was reset"),
        DXGI_DEVICE_RESET => Some("DEVICE_RESET: the driver or Windows reset the GPU after a bad command"),
        DXGI_DRIVER_INTERNAL_ERROR => Some("DRIVER_INTERNAL_ERROR: the GPU driver encountered an internal failure"),
        DXGI_DEVICE_REMOVED => Some("DEVICE_REMOVED: the GPU was removed (driver update, restart, or disconnect)"),
        _ => None,
    }
}

/// Whether a `GetDeviceRemovedReason` HRESULT may have been caused by a Windows GPU TDR
/// timeout (`0x887A0006`, `0x887A0007`, or unknown `None`).
pub(crate) fn may_be_timeout(reason: Option<u32>) -> bool {
    matches!(reason, None | Some(DXGI_DEVICE_HUNG) | Some(DXGI_DEVICE_RESET))
}

/// Called on device removal with a short `TdrDelay` to suggest raising it
/// (legacy 0-arg wrapper used by `host.rs` after filtering via `may_be_timeout`).
#[allow(dead_code)]
#[cold]
#[inline(never)]
pub(crate) fn note_removal() {
    note_removal_reason(None);
}

/// Called on device removal with the DXGI removal reason (`02-larpcity 390b460b` `#130`):
/// suggests raising `TdrDelay` ONLY for `DXGI_ERROR_DEVICE_HUNG` (`0x887A0006`),
/// `DXGI_ERROR_DEVICE_RESET` (`0x887A0007`), or an unknown reason (`None`).
/// Skips Windows registry probes under Wine/Proton (`W12E-2`).
#[allow(dead_code)]
#[cold]
#[inline(never)]
pub(crate) fn note_removal_reason(reason: Option<u32>) {
    let label = removal_reason_label(reason).unwrap_or("unknown removal reason");
    let Some(tdr) = Tdr::read() else {
        tracing::error!(
            reason = %format_args!("{:#010X}", reason.unwrap_or_default()),
            kind = label,
            "device removal on Wine/Proton (skipping Windows TDR registry probe)"
        );
        return;
    };
    if !may_be_timeout(reason) {
        tracing::error!(
            reason = %format_args!("{:#010X}", reason.unwrap_or_default()),
            kind = label,
            delay = %shown(tdr.delay),
            "device removal with a reason a GPU timeout does not leave (that is \
             {DXGI_DEVICE_HUNG:#010X} or {DXGI_DEVICE_RESET:#010X}, with a display driver event 4101 in \
             Windows' System log): a longer TdrDelay is not expected to help this one"
        );
        return;
    }
    if tdr.delay.unwrap_or(2) >= ROOMY_DELAY {
        return;
    }
    tracing::error!(
        kind = label,
        delay = %shown(tdr.delay),
        "device removal with a short GPU timeout (TdrDelay): a frame slower than that is \
         reset by Windows; `larp tdr --delay {ROOMY_DELAY}` as Administrator raises it \
         (takes effect after a restart)"
    );
}

/// `TdrLevel`, `TdrDelay` and `TdrDdiDelay` as the registry has them (`None`:
/// not set, Windows' default), for `larp tdr`.
#[cold]
#[inline(never)]
pub fn read_values() -> [Option<u32>; 3] {
    read_values_with(dword)
}

#[cold]
#[inline(never)]
fn read_values_with(mut read_dword: impl FnMut(&str) -> Option<u32>) -> [Option<u32>; 3] {
    [
        read_dword("TdrLevel"),
        read_dword("TdrDelay"),
        read_dword("TdrDdiDelay"),
    ]
}

/// Writes the DWORD `name` under [`KEY`]. `Err` is the Win32 error (5: needs Administrator).
#[cold]
#[inline(never)]
pub fn set_value(name: &str, value: u32) -> Result<(), u32> {
    let key = wide(KEY);
    let name = wide(name);
    // SAFETY: NUL-terminated UTF-16 strings and the DWORD live through the call.
    let status = unsafe {
        RegSetKeyValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            REG_DWORD,
            (&raw const value).cast(),
            size_of::<u32>() as u32,
        )
    };
    if status == ERROR_SUCCESS { Ok(()) } else { Err(status) }
}

/// Deletes the value `name` under [`KEY`]; a missing value is not an error.
#[cold]
#[inline(never)]
pub fn delete_value(name: &str) -> Result<(), u32> {
    let key = wide(KEY);
    let name = wide(name);
    // SAFETY: NUL-terminated UTF-16 strings live through the call.
    let status = unsafe { RegDeleteKeyValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), name.as_ptr()) };
    if status == ERROR_SUCCESS || status == ERROR_FILE_NOT_FOUND {
        Ok(())
    } else {
        Err(status)
    }
}

/// Logs the values, and warns when a GPU hang would freeze the PC or stop
/// it with a blue screen. Skips registry probes on Wine/Proton (`W12E-2`).
#[cold]
#[inline(never)]
pub(crate) fn log() {
    let Some(tdr) = Tdr::read() else { return };
    tracing::info!(
        level = %shown(tdr.level),
        delay = %shown(tdr.delay),
        ddi_delay = %shown(tdr.ddi_delay),
        "GPU timeout detection (TdrLevel, TdrDelay, TdrDdiDelay)"
    );
    if let Some(warning) = tdr.warning() {
        tracing::warn!("{warning}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(level: Option<u32>) -> Tdr {
        Tdr {
            level,
            ..Tdr::default()
        }
    }

    #[test]
    fn off_and_bugcheck_warn() {
        assert!(level(Some(0)).warning().unwrap().contains("freezes"));
        assert!(level(Some(1)).warning().unwrap().contains("blue screen"));
    }

    #[test]
    fn recovery_and_the_default_do_not_warn() {
        for l in [None, Some(2), Some(3)] {
            assert_eq!(level(l).warning(), None, "TdrLevel {l:?}");
        }
    }

    #[test]
    fn delay_alone_does_not_warn() {
        let tdr = Tdr {
            level: Some(3),
            delay: Some(60),
            ddi_delay: Some(60),
        };
        assert_eq!(tdr.warning(), None);
    }

    #[test]
    fn a_missing_value_reads_as_the_default() {
        assert_eq!(dword("LarpTestNoSuchValue"), None);
    }

    #[test]
    fn shown_names_the_default() {
        assert_eq!(shown(None), "default");
        assert_eq!(shown(Some(60)), "60");
    }

    #[test]
    fn timeout_reason_filter_matches_hung_reset_and_unknown_only() {
        assert!(may_be_timeout(None));
        assert!(may_be_timeout(Some(DXGI_DEVICE_HUNG)));
        assert!(may_be_timeout(Some(DXGI_DEVICE_RESET)));
        assert!(!may_be_timeout(Some(0x887A_0005))); // DXGI_ERROR_DEVICE_REMOVED
        assert!(!may_be_timeout(Some(0x887A_0020))); // DXGI_ERROR_DRIVER_INTERNAL_ERROR
    }

    #[test]
    fn wine_skips_tdr_registry_probes_and_removal_reasons_are_friendly() {
        assert!(should_probe_registry(false));
        assert!(!should_probe_registry(true));
        let mut probed = 0usize;
        assert_eq!(
            Tdr::read_with(true, |_| {
                probed += 1;
                Some(0)
            }),
            None
        );
        assert_eq!(probed, 0);
        let native = Tdr::read_with(false, |name| match name {
            "TdrLevel" => Some(3),
            "TdrDelay" => Some(10),
            "TdrDdiDelay" => Some(15),
            _ => None,
        });
        assert_eq!(
            native,
            Some(Tdr { level: Some(3), delay: Some(10), ddi_delay: Some(15) })
        );
        assert!(removal_reason_label(Some(DXGI_DEVICE_HUNG)).is_some_and(|s| s.starts_with("DEVICE_HUNG:")));
        assert!(removal_reason_label(Some(DXGI_DEVICE_RESET)).is_some_and(|s| s.starts_with("DEVICE_RESET:")));
        assert!(
            removal_reason_label(Some(DXGI_DRIVER_INTERNAL_ERROR))
                .is_some_and(|s| s.starts_with("DRIVER_INTERNAL_ERROR:"))
        );
        assert!(removal_reason_label(Some(DXGI_DEVICE_REMOVED)).is_some_and(|s| s.starts_with("DEVICE_REMOVED:")));
        assert_eq!(removal_reason_label(Some(0x8000_4005)), None);
    }
}
