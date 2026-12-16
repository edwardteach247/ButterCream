//! Exact Hardware-Accelerated GPU Scheduling (HAGS) state via
//! `D3DKMTQueryAdapterInfo(KMTQAITYPE_WDDM_2_7_CAPS)` (`57-larp-more-better v0.6.1`).
//!
//! Distinguishes between HAGS actually running on the adapter, enabled in the
//! registry awaiting a Windows restart, disabled, or Windows 11 default when
//! the adapter cannot be queried (e.g. under Wine).

#![allow(dead_code)]

use std::ffi::c_void;
use windows::Win32::Foundation::LUID;
use windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW;

const KMTQAITYPE_WDDM_2_7_CAPS: i32 = 70;

#[repr(C)]
struct D3dkmtOpenAdapterFromLuid {
    adapter_luid: LUID,
    h_adapter: u32,
}

#[repr(C)]
struct D3dkmtQueryAdapterInfo {
    h_adapter: u32,
    r#type: i32,
    private_driver_data: *mut c_void,
    private_driver_data_size: u32,
}

#[repr(C)]
struct D3dkmtCloseAdapter {
    h_adapter: u32,
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn D3DKMTOpenAdapterFromLuid(param0: *mut D3dkmtOpenAdapterFromLuid) -> i32;
    fn D3DKMTQueryAdapterInfo(param0: *mut D3dkmtQueryAdapterInfo) -> i32;
    fn D3DKMTCloseAdapter(param0: *const D3dkmtCloseAdapter) -> i32;
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn RtlGetVersion(lp_version_information: *mut OSVERSIONINFOW) -> i32;
}

const HW_SCH_ENABLED: u32 = 1 << 1;
const MODE_OFF: u32 = 1;
const MODE_ON: u32 = 2;
const FIRST_WINDOWS_11_BUILD: u32 = 22000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hags {
    Running,
    AwaitingRestart,
    Off,
    SetOn,
    Windows11Default,
}

impl Hags {
    pub(crate) fn of(adapter: LUID) -> Self {
        resolve(running_on(adapter), graphics_drivers_dword("HwSchMode"), windows_build())
    }

    pub(crate) fn disabled_hint(self) -> &'static str {
        match self {
            Hags::Running => {
                " (Windows runs Hardware-accelerated GPU scheduling on this GPU, yet Streamline reads it off; \
                 update the NVIDIA driver and Streamline's files)"
            }
            Hags::AwaitingRestart => {
                " (Hardware-accelerated GPU scheduling is turned on in Windows' graphics settings and starts \
                 after Windows restarts)"
            }
            Hags::Off => {
                " (turn on Hardware-accelerated GPU scheduling in Windows' graphics settings, then restart Windows)"
            }
            Hags::SetOn | Hags::Windows11Default => {
                " (Windows' graphics settings have Hardware-accelerated GPU scheduling on; restart Windows if it \
                 was just turned on)"
            }
        }
    }
}

fn resolve(running: Option<bool>, mode: Option<u32>, build: u32) -> Hags {
    match (running, mode) {
        (Some(true), _) => Hags::Running,
        (Some(false), Some(MODE_ON)) => Hags::AwaitingRestart,
        (Some(false), _) => Hags::Off,
        (None, Some(MODE_ON)) => Hags::SetOn,
        (None, Some(0 | MODE_OFF)) => Hags::Off,
        (None, _) if build >= FIRST_WINDOWS_11_BUILD => Hags::Windows11Default,
        (None, _) => Hags::Off,
    }
}

fn enabled_in(caps: u32) -> bool {
    caps & HW_SCH_ENABLED != 0
}

fn graphics_drivers_dword(value_name: &str) -> Option<u32> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW};
    let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
    let key = wide(r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers");
    let name = wide(value_name);
    let mut val = 0u32;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: NUL-terminated registry paths and 4-byte output dword.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&raw mut val).cast(),
            &mut size,
        )
    };
    (status == 0 && size == size_of::<u32>() as u32).then_some(val)
}

fn running_on(adapter: LUID) -> Option<bool> {
    let mut open = D3dkmtOpenAdapterFromLuid {
        adapter_luid: adapter,
        h_adapter: 0,
    };
    // SAFETY: valid D3DKMT_OPENADAPTERFROMLUID struct.
    if unsafe { D3DKMTOpenAdapterFromLuid(&mut open) } < 0 {
        return None;
    }
    let mut caps = 0u32;
    let mut query = D3dkmtQueryAdapterInfo {
        h_adapter: open.h_adapter,
        r#type: KMTQAITYPE_WDDM_2_7_CAPS,
        private_driver_data: (&raw mut caps).cast(),
        private_driver_data_size: size_of::<u32>() as u32,
    };
    // SAFETY: valid opened adapter handle and 4-byte WDDM 2.7 caps buffer.
    let status = unsafe { D3DKMTQueryAdapterInfo(&mut query) };
    unsafe { D3DKMTCloseAdapter(&D3dkmtCloseAdapter { h_adapter: open.h_adapter }) };
    (status >= 0).then(|| enabled_in(caps))
}

fn windows_build() -> u32 {
    let mut info: OSVERSIONINFOW = unsafe { std::mem::zeroed() };
    info.dwOSVersionInfoSize = size_of::<OSVERSIONINFOW>() as u32;
    // SAFETY: sized OSVERSIONINFOW struct.
    if unsafe { RtlGetVersion(&mut info) } < 0 {
        return 0;
    }
    info.dwBuildNumber
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOWS_10: u32 = 19045;
    const WINDOWS_11_24H2: u32 = 26100;

    #[test]
    fn the_adapters_running_state_wins_over_the_setting() {
        for mode in [None, Some(0), Some(1), Some(2)] {
            for build in [WINDOWS_10, WINDOWS_11_24H2] {
                assert_eq!(resolve(Some(true), mode, build), Hags::Running, "{mode:?} {build}");
            }
        }
        for build in [WINDOWS_10, WINDOWS_11_24H2] {
            assert_eq!(resolve(Some(false), None, build), Hags::Off);
            assert_eq!(resolve(Some(false), Some(1), build), Hags::Off);
            assert_eq!(resolve(Some(false), Some(0), build), Hags::Off);
            assert_eq!(resolve(Some(false), Some(2), build), Hags::AwaitingRestart);
        }
    }

    #[test]
    fn missing_and_explicit_registry_modes_resolve_correctly() {
        assert_eq!(resolve(None, None, WINDOWS_11_24H2), Hags::Windows11Default);
        assert_eq!(resolve(None, None, FIRST_WINDOWS_11_BUILD), Hags::Windows11Default);
        assert_eq!(resolve(None, None, FIRST_WINDOWS_11_BUILD - 1), Hags::Off);
        assert_eq!(resolve(None, Some(2), WINDOWS_10), Hags::SetOn);
        assert_eq!(resolve(None, Some(1), WINDOWS_11_24H2), Hags::Off);
        assert!(enabled_in(0b0010));
        assert!(!enabled_in(0b0001));
        assert!(Hags::Off.disabled_hint().contains("turn on"));
        assert!(Hags::AwaitingRestart.disabled_hint().contains("after Windows restarts"));
    }

    #[test]
    fn querying_default_or_invalid_adapter_does_not_fail() {
        let _ = Hags::of(LUID { LowPart: u32::MAX, HighPart: i32::MAX });
    }
}
