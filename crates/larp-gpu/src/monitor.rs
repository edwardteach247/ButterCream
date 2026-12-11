//! Monitor picker (`monitor` in settings.ini / `LARP_MONITOR`, ported from `05-larp-dilih`, GPL-3.0-or-later):
//! `primary` (default), a 1-based monitor index, or a Win32 display device name (`\\.\DISPLAY2`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Foundation::{LPARAM, RECT};
use windows::Win32::Graphics::Gdi::{
    EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO, MONITORINFOEXW,
};
use windows::core::BOOL;

#[derive(Clone, Debug)]
struct Monitor {
    device: String,
    area: RECT,
    primary: bool,
}

static ASKED: AtomicU32 = AtomicU32::new(0);

pub fn ask(number: u32) {
    ASKED.store(number, Relaxed);
}

fn all() -> Vec<Monitor> {
    unsafe extern "system" fn each(
        monitor: HMONITOR,
        _: HDC,
        _: *mut RECT,
        list: LPARAM,
    ) -> BOOL {
        // SAFETY: `list` points to the local `Vec<Monitor>` alive for the enumeration.
        let list = unsafe { &mut *(list.0 as *mut Vec<Monitor>) };
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        // SAFETY: properly sized `MONITORINFOEXW`.
        if unsafe { GetMonitorInfoW(monitor, std::ptr::from_mut(&mut info).cast::<MONITORINFO>()) }
            .as_bool()
        {
            let len = info
                .szDevice
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(info.szDevice.len());
            list.push(Monitor {
                device: String::from_utf16_lossy(&info.szDevice[..len]),
                area: info.monitorInfo.rcMonitor,
                primary: info.monitorInfo.dwFlags & 1 != 0,
            });
        }
        BOOL(1)
    }
    let mut list: Vec<Monitor> = Vec::new();
    // SAFETY: callback writes only into `list`.
    unsafe {
        let _ = EnumDisplayMonitors(
            None,
            None,
            Some(each),
            LPARAM(std::ptr::from_mut(&mut list) as isize),
        );
    }
    list
}

fn pick(asked: &str, devices: &[&str]) -> Option<Option<usize>> {
    let asked = asked.trim();
    if asked.is_empty() || asked == "0" || asked.eq_ignore_ascii_case("primary") {
        return Some(None);
    }
    match asked.parse::<usize>() {
        Ok(n) => (1..=devices.len()).contains(&n).then_some(Some(n - 1)),
        Err(_) => devices
            .iter()
            .position(|d| d.eq_ignore_ascii_case(asked))
            .map(Some),
    }
}

fn chosen() -> Option<&'static Monitor> {
    static CHOSEN: OnceLock<Option<Monitor>> = OnceLock::new();
    CHOSEN
        .get_or_init(|| {
            let asked =
                std::env::var("LARP_MONITOR").unwrap_or_else(|_| ASKED.load(Relaxed).to_string());
            let monitors = all();
            let devices: Vec<&str> = monitors.iter().map(|m| m.device.as_str()).collect();
            match pick(&asked, &devices) {
                Some(None) => None,
                Some(Some(i)) => {
                    let m = &monitors[i];
                    tracing::info!(
                        asked = asked.trim(),
                        device = %m.device,
                        area = format_args!(
                            "{}x{} at {},{}",
                            m.area.right - m.area.left,
                            m.area.bottom - m.area.top,
                            m.area.left,
                            m.area.top
                        ),
                        primary = m.primary,
                        "monitor: selected display (LARP_MONITOR / settings monitor)"
                    );
                    Some(m.clone())
                }
                None => {
                    tracing::warn!(
                        asked = asked.trim(),
                        there = ?devices,
                        "monitor: no such monitor; using primary"
                    );
                    None
                }
            }
        })
        .as_ref()
}

pub(crate) fn chosen_device() -> Option<&'static str> {
    chosen().map(|m| m.device.as_str())
}

pub(crate) fn window_origin(width: i32, height: i32) -> Option<(i32, i32)> {
    let m = chosen()?;
    let (w, h) = (m.area.right - m.area.left, m.area.bottom - m.area.top);
    Some((
        m.area.left + ((w - width) / 2).max(0),
        m.area.top + ((h - height) / 2).max(0),
    ))
}

#[cfg(test)]
mod tests {
    use super::pick;

    #[test]
    fn a_monitor_by_number_or_name() {
        let d = [r"\\.\DISPLAY1", r"\\.\DISPLAY2"];
        assert_eq!(pick("primary", &d), Some(None));
        assert_eq!(pick("0", &d), Some(None));
        assert_eq!(pick("", &d), Some(None));
        assert_eq!(pick("2", &d), Some(Some(1)));
        assert_eq!(pick(r" \\.\display2 ", &d), Some(Some(1)));
        assert_eq!(pick("3", &d), None);
    }
}
