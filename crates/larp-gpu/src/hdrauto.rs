//! Automatic Windows HDR toggle for the game monitor (`LARP_HDR=1` +
//! `LARP_HDR_AUTO` default ON, `45-larp-frontier`): switches Windows HDR on
//! before swap-chain creation if the game's monitor supports HDR and Windows
//! currently has it off, then restores it cleanly on exit ([`restore`]) only
//! when this run turned it on. `LARP_HDR_AUTO=0` disables.

use std::sync::Mutex;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Luid {
    low: u32,
    high: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Header {
    kind: u32,
    size: u32,
    adapter: Luid,
    id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PathInfo {
    source_adapter: Luid,
    source_id: u32,
    source_mode: u32,
    source_flags: u32,
    target_adapter: Luid,
    target_id: u32,
    target_rest: [u32; 9],
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ModeInfo {
    bytes: [u32; 16],
}

#[repr(C)]
struct ColorInfo {
    header: Header,
    value: u32,
    encoding: u32,
    bits: u32,
}

#[repr(C)]
struct ColorState {
    header: Header,
    value: u32,
}

#[repr(C)]
struct SourceName {
    header: Header,
    name: [u16; 32],
}

const QDC_ONLY_ACTIVE_PATHS: u32 = 2;
const GET_SOURCE_NAME: u32 = 1;
const GET_ADVANCED_COLOR_INFO: u32 = 9;
const SET_ADVANCED_COLOR_STATE: u32 = 10;

#[link(name = "user32")]
unsafe extern "system" {
    fn GetDisplayConfigBufferSizes(flags: u32, paths: *mut u32, modes: *mut u32) -> i32;
    fn QueryDisplayConfig(
        flags: u32,
        paths: *mut u32,
        path: *mut PathInfo,
        modes: *mut u32,
        mode: *mut ModeInfo,
        topology: *mut u32,
    ) -> i32;
    fn DisplayConfigGetDeviceInfo(packet: *mut Header) -> i32;
    fn DisplayConfigSetDeviceInfo(packet: *const Header) -> i32;
}

/// The target this run switched HDR on for (to switch it off at exit).
static TURNED_ON: Mutex<Option<(Luid, u32)>> = Mutex::new(None);

fn primary_device_name() -> String {
    use windows_sys::Win32::Graphics::Gdi::{
        DISPLAY_DEVICEW, DISPLAY_DEVICE_PRIMARY_DEVICE, EnumDisplayDevicesW,
    };
    let mut i = 0u32;
    loop {
        let mut dev: DISPLAY_DEVICEW = unsafe { std::mem::zeroed() };
        dev.cb = size_of::<DISPLAY_DEVICEW>() as u32;
        // SAFETY: sized DISPLAY_DEVICEW struct.
        if unsafe { EnumDisplayDevicesW(std::ptr::null(), i, &mut dev, 0) } == 0 {
            break;
        }
        if dev.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE != 0 {
            let end = dev.DeviceName.iter().position(|&c| c == 0).unwrap_or(dev.DeviceName.len());
            return String::from_utf16_lossy(&dev.DeviceName[..end]);
        }
        i += 1;
    }
    r"\\.\DISPLAY1".to_owned()
}

fn target_of(device: &str) -> Option<(Luid, u32)> {
    let (mut np, mut nm) = (0u32, 0u32);
    // SAFETY: Win32 display-config calls with sized buffers.
    unsafe {
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut np, &mut nm) != 0 {
            return None;
        }
        let mut paths = vec![
            PathInfo {
                source_adapter: Luid::default(),
                source_id: 0,
                source_mode: 0,
                source_flags: 0,
                target_adapter: Luid::default(),
                target_id: 0,
                target_rest: [0; 9],
                flags: 0,
            };
            np as usize
        ];
        let mut modes = vec![ModeInfo { bytes: [0; 16] }; nm as usize];
        if QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &mut np,
            paths.as_mut_ptr(),
            &mut nm,
            modes.as_mut_ptr(),
            std::ptr::null_mut(),
        ) != 0
        {
            return None;
        }
        for p in &paths[..np as usize] {
            let mut n = SourceName {
                header: Header {
                    kind: GET_SOURCE_NAME,
                    size: size_of::<SourceName>() as u32,
                    adapter: p.source_adapter,
                    id: p.source_id,
                },
                name: [0; 32],
            };
            if DisplayConfigGetDeviceInfo(&mut n.header) != 0 {
                continue;
            }
            let end = n.name.iter().position(|&c| c == 0).unwrap_or(32);
            if String::from_utf16_lossy(&n.name[..end]).eq_ignore_ascii_case(device) {
                return Some((p.target_adapter, p.target_id));
            }
        }
    }
    None
}

/// Returns `(supported, enabled)` for Windows HDR on display target `t`.
fn state(t: (Luid, u32)) -> Option<(bool, bool)> {
    let mut c = ColorInfo {
        header: Header {
            kind: GET_ADVANCED_COLOR_INFO,
            size: size_of::<ColorInfo>() as u32,
            adapter: t.0,
            id: t.1,
        },
        value: 0,
        encoding: 0,
        bits: 0,
    };
    // SAFETY: sized packet matching GET_ADVANCED_COLOR_INFO.
    (unsafe { DisplayConfigGetDeviceInfo(&mut c.header) } == 0)
        .then_some((c.value & 1 != 0, c.value & 2 != 0))
}

fn set(t: (Luid, u32), on: bool) -> bool {
    let s = ColorState {
        header: Header {
            kind: SET_ADVANCED_COLOR_STATE,
            size: size_of::<ColorState>() as u32,
            adapter: t.0,
            id: t.1,
        },
        value: u32::from(on),
    };
    // SAFETY: sized packet matching SET_ADVANCED_COLOR_STATE.
    unsafe { DisplayConfigSetDeviceInfo(&s.header) == 0 }
}

fn should_auto_toggle(hdr_enabled: bool, auto_env: Option<&str>) -> bool {
    hdr_enabled
        && !matches!(
            auto_env.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "off" | "false" | "no")
        )
}

/// At startup, before the swap chain is created: enables Windows HDR for the
/// game's monitor if HDR is enabled, the monitor supports HDR, and Windows
/// currently has HDR off.
pub fn start() {
    if crate::host::on_wine() {
        return;
    }
    let hdr = crate::hdr::hdr_enabled();
    if !should_auto_toggle(hdr, std::env::var("LARP_HDR_AUTO").ok().as_deref()) {
        return;
    }
    let device = crate::monitor::chosen_device()
        .map(str::to_owned)
        .unwrap_or_else(primary_device_name);
    let Some(t) = target_of(&device) else {
        tracing::info!(
            device,
            "HDR auto-toggle: monitor display path not found; Windows HDR left unchanged"
        );
        return;
    };
    match state(t) {
        Some((true, false)) => {
            if set(t, true) {
                *TURNED_ON.lock().unwrap_or_else(|e| e.into_inner()) = Some(t);
                tracing::info!(
                    device,
                    "HDR auto-toggle: Windows HDR enabled for game (restored on exit; LARP_HDR_AUTO=0 disables)"
                );
                std::thread::sleep(std::time::Duration::from_millis(1500));
            } else {
                tracing::warn!(device, "HDR auto-toggle: Windows refused to enable HDR");
            }
        }
        Some((false, _)) => {
            tracing::info!(device, "HDR auto-toggle: monitor does not support HDR; running in SDR");
        }
        Some((true, true)) => {
            tracing::info!(device, "HDR auto-toggle: Windows HDR already enabled");
        }
        None => {
            tracing::info!(device, "HDR auto-toggle: monitor HDR state could not be read");
        }
    }
}

/// At process exit: turns Windows HDR off again ONLY if [`start`] enabled it.
pub fn restore() {
    if let Some(t) = TURNED_ON.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = set(t, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_and_toggle_guard_match_win32_abi() {
        assert_eq!(size_of::<Header>(), 20);
        assert_eq!(size_of::<PathInfo>(), 72);
        assert_eq!(size_of::<ModeInfo>(), 64);
        assert_eq!(size_of::<ColorInfo>(), 32);
        assert_eq!(size_of::<ColorState>(), 24);
        assert_eq!(size_of::<SourceName>(), 84);
        assert!(!should_auto_toggle(false, None));
        assert!(should_auto_toggle(true, None));
        assert!(!should_auto_toggle(true, Some("0")));
        assert!(!should_auto_toggle(true, Some("off")));
        assert!(should_auto_toggle(true, Some("1")));
    }
}
