//! Nintendo Switch Pro-style pads read straight from HID: the Switch Pro
//! Controller and the many pads that present as one when put in their
//! "Switch" mode, the GameSir Nova among them (`057e:2009`). Like the
//! PlayStation pads they are not XInput devices, so without a remapper
//! (Steam Input, BetterJoy) XInput never lists them.
//!
//! A scan thread looks for new pads every [`SCAN`]; each pad has a reader
//! thread that keeps its latest state until the pad goes away. On open the
//! reader does what the console does: over USB the `0x80` handshake (which
//! also stops the pad's 10 s timeout back to the short reports), then the
//! "set input report mode" sub-command asking for the standard `0x30`
//! report, which carries every button and both sticks at full resolution.
//! That report is the only one read. Over Bluetooth the pad starts with
//! short `0x3F` reports until it is asked for `0x30`, so the same request
//! goes out there too. A pad that never sends `0x30` is closed after a few
//! seconds and tried again on the next scan.
//!
//! Buttons are mapped by position, as SDL and the PlayStation reader do:
//! the Switch's `B` (south) is the console pad's `A`, its `A` (east) is
//! `B`, `Y` (west) is `X` and `X` (north) is `Y`. `-` is View, `+` is Menu.
//! Home, Capture and the SL/SR rail buttons have no console equivalent.
//! The ZL/ZR triggers are digital on these pads and read as 0 or 1.
//!
//! Not done: motion, HD rumble and the factory stick calibration (the
//! sticks use the usual 12-bit centre and span, [`CENTRE`] and [`SPAN`]).
//!
//! `LARP_SWITCH=0` reads no such pad. `LARP_SWITCH_IDS=vid:pid[,vid:pid]`
//! (hex) adds pads that speak this protocol under other ids.
//!
//! With `SDL3.dll` beside the executable SDL reads these pads itself
//! (its HIDAPI driver knows them); this reader is for the run without it,
//! where the pads come from XInput and HID.

use super::{
    A, B, DOWN, GUIDE, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

const NINTENDO: u16 = 0x057E;
/// Pro Controller; also what a GameSir Nova (and most third-party pads)
/// shows as in Switch mode.
const PRO_CONTROLLER: u16 = 0x2009;

/// A stick's 12-bit rest value and how far it travels either side of it
/// on a pad with the usual calibration.
const CENTRE: f32 = 2048.0;
const SPAN: f32 = 1500.0;

/// Pads this module reads, by vendor and product id.
pub(super) fn known(vendor: u16, product: u16) -> bool {
    (vendor, product) == (NINTENDO, PRO_CONTROLLER) || extra_ids().contains(&(vendor, product))
}

/// `LARP_SWITCH_IDS`: more `vid:pid` pairs in hex, read once.
fn extra_ids() -> &'static [(u16, u16)] {
    static IDS: std::sync::LazyLock<Vec<(u16, u16)>> = std::sync::LazyLock::new(|| {
        std::env::var("LARP_SWITCH_IDS")
            .map(|list| parse_ids(&list))
            .unwrap_or_default()
    });
    &IDS
}

fn parse_ids(list: &str) -> Vec<(u16, u16)> {
    list.split(',')
        .filter_map(|pair| {
            let (vendor, product) = pair.trim().split_once(':')?;
            let hex = |s: &str| u16::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
            Some((hex(vendor)?, hex(product)?))
        })
        .collect()
}

/// The pad a HID device path names by its vendor and product id:
/// `vid_057e&pid_2009` on USB, `vid&0002057e_pid&2009` on Bluetooth.
pub(super) fn in_path(path: &str) -> bool {
    let path = path.to_ascii_lowercase();
    let hex = |key: &str| -> Option<u16> {
        let at = path.find(key)? + key.len();
        u16::from_str_radix(path.get(at..at + 4)?, 16).ok()
    };
    let Some(vendor) = hex("vid_").or_else(|| hex("vid&0002")) else {
        return false;
    };
    let Some(product) = hex("pid_").or_else(|| hex("pid&")) else {
        return false;
    };
    known(vendor, product)
}

/// `LARP_SWITCH`: 0 reads no Switch pad.
#[cfg(windows)]
pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("LARP_SWITCH").as_deref() != Ok("0"));
    *ENABLED
}

/// Whether a Switch pad is connected, read from the HID device paths
/// alone, without opening one: the runner picks the prompt style with it.
#[cfg(windows)]
pub(super) fn present() -> bool {
    enabled()
        && super::playstation::hid_paths()
            .iter()
            .any(|path| in_path(&String::from_utf16_lossy(path)))
}

/// The report id of the standard full input report.
const STANDARD: u8 = 0x30;

/// Button bytes of the standard report (right, shared, left), their masks
/// and our bits. The D-pad is the left byte's low nibble; ZL and ZR (0x80
/// in the left and right bytes) are triggers, read apart. Home (0x10) maps
/// to host-only `GUIDE` (F10 menu toggle; masked out before title readings).
const BUTTONS: [(usize, u8, u32); 15] = [
    (0, 0x01, X), // Y, west
    (0, 0x02, Y), // X, north
    (0, 0x04, A), // B, south
    (0, 0x08, B), // A, east
    (0, 0x40, RIGHT_SHOULDER),
    (1, 0x01, VIEW), // minus
    (1, 0x02, MENU), // plus
    (1, 0x04, RIGHT_STICK),
    (1, 0x08, LEFT_STICK),
    (1, 0x10, GUIDE), // Home (host-only F10 toggle)
    (2, 0x01, DOWN),
    (2, 0x02, UP),
    (2, 0x04, RIGHT),
    (2, 0x08, LEFT),
    (2, 0x40, LEFT_SHOULDER),
];

/// A 12-bit stick pair at `bytes[..3]`: x then y, packed in three bytes.
fn stick(bytes: &[u8]) -> (f32, f32) {
    let x = u16::from(bytes[0]) | (u16::from(bytes[1]) & 0x0F) << 8;
    let y = u16::from(bytes[1]) >> 4 | u16::from(bytes[2]) << 4;
    let axis = |v: u16| ((f32::from(v) - CENTRE) / SPAN).clamp(-1.0, 1.0);
    // Up is the larger value on the pad, and positive here.
    (axis(x), axis(y))
}

/// The pad in one input report, `None` for a report of another kind or a
/// short one. Report layout (id first): `[0]` 0x30, `[1]` timer, `[2]`
/// battery and connection, `[3..6]` buttons, `[6..9]` left stick,
/// `[9..12]` right stick.
pub(super) fn parse(report: &[u8]) -> Option<PadState> {
    if report.len() < 12 || report[0] != STANDARD {
        return None;
    }
    let bytes = &report[3..6];
    let (left_x, left_y) = stick(&report[6..9]);
    let (right_x, right_y) = stick(&report[9..12]);
    let trigger = |byte: usize| if bytes[byte] & 0x80 != 0 { 1.0 } else { 0.0 };
    Some(PadState {
        buttons: BUTTONS
            .iter()
            .filter(|&&(byte, mask, _)| bytes[byte] & mask != 0)
            .fold(0, |all, &(_, _, bit)| all | bit),
        left_trigger: trigger(2),
        right_trigger: trigger(0),
        left_x,
        left_y,
        right_x,
        right_y,
    })
}

/// Output report 0x01: a neutral rumble frame, then one sub-command.
/// `length` is the device's output report length (49 on these pads), the
/// report being padded with zeros to it.
pub(super) fn subcommand(counter: u8, id: u8, argument: u8, length: usize) -> Vec<u8> {
    let mut report = vec![0u8; length.max(12)];
    report[0] = 0x01;
    report[1] = counter & 0x0F;
    // Neutral rumble for both sides: no amplitude.
    report[2..10].copy_from_slice(&[0x00, 0x01, 0x40, 0x40, 0x00, 0x01, 0x40, 0x40]);
    report[10] = id;
    report[11] = argument;
    report
}

/// Output report 0x80, the USB handshake family (`0x02` handshake, `0x04`
/// no timeout), padded to `length`.
pub(super) fn usb_command(command: u8, length: usize) -> Vec<u8> {
    let mut report = vec![0u8; length.max(2)];
    report[0] = 0x80;
    report[1] = command;
    report
}

#[cfg(windows)]
pub(super) use host::pads;

/// Ids of Switch pads are kept apart from the PlayStation reader's, whose
/// count starts at 0 (and from `u64::MAX`, the "no pad" mark).
pub(super) const ID_BASE: u64 = 1 << 62;

#[cfg(windows)]
mod host {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{LazyLock, Mutex, PoisonError};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Devices::HumanInterfaceDevice::{
        HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS, HidD_FreePreparsedData,
        HidD_GetAttributes, HidD_GetPreparsedData, HidP_GetCaps,
    };
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_IO_PENDING, GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE,
        INVALID_HANDLE_VALUE, WAIT_TIMEOUT,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
        ReadFile, WriteFile,
    };
    use windows_sys::Win32::System::IO::{
        CancelIoEx, GetOverlappedResult, GetOverlappedResultEx, OVERLAPPED,
    };
    use windows_sys::Win32::System::Threading::CreateEventW;

    use super::{ID_BASE, PadState, enabled, in_path, known, parse, subcommand, usb_command};
    use crate::modules::gameinput::playstation::hid_paths;

    /// How often to look for newly connected pads.
    const SCAN: Duration = Duration::from_secs(2);
    /// Silence this long on an open pad and it is taken as gone: a
    /// Switch pad on USB or Bluetooth sends at least 60 reports a second.
    const QUIET_MS: u32 = 1500;
    /// How long a new pad has to start sending standard reports.
    const START: Duration = Duration::from_secs(3);
    const WRITE_MS: u32 = 100;

    struct Pad {
        id: u64,
        path: Vec<u16>,
        state: Option<PadState>,
    }

    static PADS: Mutex<Vec<Pad>> = Mutex::new(Vec::new());

    fn lock() -> std::sync::MutexGuard<'static, Vec<Pad>> {
        PADS.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The open pads' latest states with their connection ids (all at or
    /// above [`ID_BASE`]), oldest first, without the pads yet to report;
    /// the first call starts looking for them.
    pub(in super::super) fn pads() -> Vec<(u64, PadState)> {
        if !enabled() {
            return Vec::new();
        }
        static STARTED: LazyLock<()> = LazyLock::new(|| {
            std::thread::spawn(|| {
                loop {
                    scan();
                    std::thread::sleep(SCAN);
                }
            });
        });
        LazyLock::force(&STARTED);
        lock()
            .iter()
            .filter_map(|pad| Some((pad.id, pad.state?)))
            .collect()
    }

    /// The device's input and output report lengths, `None` when it
    /// declares no input report.
    fn report_lengths(handle: HANDLE) -> Option<(usize, usize)> {
        let mut data = 0;
        // SAFETY: the device is open and the output is writable.
        if !unsafe { HidD_GetPreparsedData(handle, &mut data) } {
            return None;
        }
        let mut caps = HIDP_CAPS::default();
        // SAFETY: `data` was obtained above and is released after its last use.
        let status = unsafe { HidP_GetCaps(data, &mut caps) };
        unsafe { HidD_FreePreparsedData(data) };
        (status == HIDP_STATUS_SUCCESS && caps.InputReportByteLength != 0).then_some((
            usize::from(caps.InputReportByteLength),
            usize::from(caps.OutputReportByteLength),
        ))
    }

    fn open(path: &[u16]) -> Option<(HANDLE, usize, usize)> {
        let mut name = path.to_vec();
        name.push(0);
        // SAFETY: a terminated path; no security attributes or template.
        let handle = unsafe {
            CreateFileW(
                name.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED,
                std::ptr::null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return None;
        }
        let mut attributes = HIDD_ATTRIBUTES {
            Size: size_of::<HIDD_ATTRIBUTES>() as u32,
            ..Default::default()
        };
        // SAFETY: an open device and room for its attributes.
        if unsafe { HidD_GetAttributes(handle, &mut attributes) }
            && known(attributes.VendorID, attributes.ProductID)
            && let Some((input, output)) = report_lengths(handle)
        {
            return Some((handle, input, output));
        }
        // SAFETY: just opened.
        unsafe { CloseHandle(handle) };
        None
    }

    /// Writes one output report, waiting at most [`WRITE_MS`].
    fn write(handle: HANDLE, event: HANDLE, report: &[u8]) -> bool {
        // SAFETY: plain data; only the event is set.
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        overlapped.hEvent = event;
        let mut put = 0;
        // SAFETY: the report and `overlapped` outlive the write: every way
        // out below waits for it to end first.
        let started = unsafe {
            WriteFile(
                handle,
                report.as_ptr(),
                report.len() as u32,
                std::ptr::null_mut(),
                &mut overlapped,
            )
        };
        // SAFETY: plain query.
        if started == 0 && unsafe { GetLastError() } != ERROR_IO_PENDING {
            return false;
        }
        // SAFETY: the write started above.
        if unsafe { GetOverlappedResultEx(handle, &overlapped, &mut put, WRITE_MS, 0) } != 0 {
            return true;
        }
        // SAFETY: cancel the write and wait for it to end.
        unsafe {
            CancelIoEx(handle, &overlapped);
            GetOverlappedResult(handle, &overlapped, &mut put, 1);
        }
        false
    }

    /// Opens the pads not open yet, each with a reader thread.
    fn scan() {
        static NEXT_ID: AtomicU64 = AtomicU64::new(ID_BASE);
        for path in hid_paths() {
            if !in_path(&String::from_utf16_lossy(&path)) {
                continue;
            }
            if lock().iter().any(|pad| pad.path == path) {
                continue;
            }
            let Some((handle, input, output)) = open(&path) else {
                continue;
            };
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            lock().push(Pad {
                id,
                path: path.clone(),
                state: None,
            });
            tracing::info!(id, "Switch pad connected");
            let raw = handle as usize;
            if let Err(error) = std::thread::Builder::new()
                .name("Switch pad reader".into())
                .spawn(move || read(raw as HANDLE, id, input, output))
            {
                lock().retain(|pad| pad.id != id);
                // SAFETY: just opened, and no reader has it.
                unsafe { CloseHandle(handle) };
                tracing::warn!(%error, "could not start a Switch pad reader");
            }
        }
    }

    /// Asks the pad for standard reports: the USB handshake (a Bluetooth
    /// pad ignores it), then input report mode 0x30 and player light 1.
    fn start(handle: HANDLE, event: HANDLE, output: usize) {
        for command in [0x02, 0x04] {
            write(handle, event, &usb_command(command, output));
        }
        write(handle, event, &subcommand(0, 0x03, 0x30, output));
        write(handle, event, &subcommand(1, 0x30, 0x01, output));
    }

    fn read(handle: HANDLE, id: u64, input: usize, output: usize) {
        let set = |state: Option<PadState>| {
            if let Some(pad) = lock().iter_mut().find(|pad| pad.id == id) {
                pad.state = state;
            }
        };
        // SAFETY: unnamed manual-reset events; no security attributes.
        let (event, wrote) = unsafe {
            (
                CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()),
                CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()),
            )
        };
        let mut buffer = vec![0u8; input];
        let began = Instant::now();
        let mut standard = false;
        let mut asked: Option<Instant> = None;
        let why = 'pad: loop {
            if event.is_null() || wrote.is_null() {
                break 'pad "no event";
            }
            // Until standard reports flow, ask for them every few seconds.
            if !standard && asked.is_none_or(|at| at.elapsed() >= START) {
                if began.elapsed() >= START * 4 {
                    break 'pad "no standard reports";
                }
                start(handle, wrote, output);
                asked = Some(Instant::now());
            }
            // SAFETY: plain data; only the event is set.
            let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
            overlapped.hEvent = event;
            let mut got = 0;
            // SAFETY: the buffer and `overlapped` outlive the read: every
            // way out below waits for it to end first.
            let started = unsafe {
                ReadFile(
                    handle,
                    buffer.as_mut_ptr(),
                    buffer.len() as u32,
                    std::ptr::null_mut(),
                    &mut overlapped,
                )
            };
            // SAFETY: plain query.
            if started == 0 && unsafe { GetLastError() } != ERROR_IO_PENDING {
                break 'pad "read failed";
            }
            // SAFETY: the read started above.
            let done = unsafe { GetOverlappedResultEx(handle, &overlapped, &mut got, QUIET_MS, 0) };
            if done == 0 {
                // SAFETY: plain query.
                let timed_out = unsafe { GetLastError() } == WAIT_TIMEOUT;
                // SAFETY: cancel the read and wait for it to end, so nothing
                // writes into the buffer once we go on.
                unsafe {
                    CancelIoEx(handle, &overlapped);
                    GetOverlappedResult(handle, &overlapped, &mut got, 1);
                }
                set(None);
                if timed_out && !standard {
                    continue;
                }
                break 'pad if timed_out { "silent" } else { "read failed" };
            }
            if got == 0 {
                break 'pad "read nothing";
            }
            if let Some(state) = parse(&buffer[..got as usize]) {
                standard = true;
                set(Some(state));
            }
        };
        tracing::info!(why, "Switch pad disconnected");
        lock().retain(|pad| pad.id != id);
        // SAFETY: ours, and nothing uses them any more.
        unsafe {
            for event in [event, wrote] {
                if !event.is_null() {
                    CloseHandle(event);
                }
            }
            CloseHandle(handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A standard report with the three button bytes and the raw 12-bit
    /// sticks (left x, y, right x, y).
    fn report(buttons: [u8; 3], sticks: [u16; 4]) -> Vec<u8> {
        let pack = |x: u16, y: u16| {
            [
                x as u8,
                (x >> 8) as u8 & 0x0F | (y as u8 & 0x0F) << 4,
                (y >> 4) as u8,
            ]
        };
        let mut r = vec![0x30, 0, 0x90];
        r.extend(buttons);
        r.extend(pack(sticks[0], sticks[1]));
        r.extend(pack(sticks[2], sticks[3]));
        r.resize(49, 0);
        r
    }

    const REST: [u16; 4] = [2048; 4];

    #[test]
    fn a_pad_at_rest_reads_as_nothing_pressed() {
        let pad = parse(&report([0; 3], REST)).unwrap();
        assert_eq!(pad.buttons, 0);
        assert!(!pad.pressed());
    }

    #[test]
    fn face_buttons_are_mapped_by_position() {
        let pad = |b| parse(&report([b, 0, 0], REST)).unwrap().buttons;
        assert_eq!(pad(0x04), A); // Switch B, south
        assert_eq!(pad(0x08), B); // Switch A, east
        assert_eq!(pad(0x01), X); // Switch Y, west
        assert_eq!(pad(0x02), Y); // Switch X, north
    }

    #[test]
    fn menu_sticks_shoulders_and_dpad_read() {
        let shared = |b| parse(&report([0, b, 0], REST)).unwrap().buttons;
        assert_eq!(shared(0x01), VIEW);
        assert_eq!(shared(0x02), MENU);
        assert_eq!(shared(0x04), RIGHT_STICK);
        assert_eq!(shared(0x08), LEFT_STICK);
        // Home maps to host-only GUIDE (F10 toggle); Capture stays unmapped.
        assert_eq!(shared(0x10), GUIDE);
        assert_eq!(shared(0x20), 0);
        let left = |b| parse(&report([0, 0, b], REST)).unwrap().buttons;
        assert_eq!(left(0x01), DOWN);
        assert_eq!(left(0x02), UP);
        assert_eq!(left(0x04), RIGHT);
        assert_eq!(left(0x08), LEFT);
        assert_eq!(left(0x40), LEFT_SHOULDER);
        assert_eq!(left(0x03), DOWN | UP);
        assert_eq!(
            parse(&report([0x40, 0, 0], REST)).unwrap().buttons,
            RIGHT_SHOULDER
        );
        // The rail buttons of a Joy-Con are nothing here.
        assert_eq!(parse(&report([0x30, 0, 0x30], REST)).unwrap().buttons, 0);
    }

    #[test]
    fn zl_and_zr_are_triggers_not_buttons() {
        let pad = parse(&report([0x80, 0, 0x80], REST)).unwrap();
        assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 1.0));
        assert_eq!(pad.buttons, 0);
        let pad = parse(&report([0x80, 0, 0], REST)).unwrap();
        assert_eq!((pad.left_trigger, pad.right_trigger), (0.0, 1.0));
    }

    #[test]
    fn sticks_run_from_minus_one_to_one_with_up_positive() {
        let pad = parse(&report(
            [0; 3],
            [2048 + 1500, 2048 + 750, 2048 - 1500, 2048 - 750],
        ))
        .unwrap();
        assert_eq!((pad.left_x, pad.left_y), (1.0, 0.5));
        assert_eq!((pad.right_x, pad.right_y), (-1.0, -0.5));
        // Past the usual span clamps.
        let pad = parse(&report([0; 3], [4095, 0, 4095, 0])).unwrap();
        assert_eq!((pad.left_x, pad.left_y), (1.0, -1.0));
    }

    #[test]
    fn other_or_short_reports_are_not_a_pad() {
        // The short Bluetooth report and a sub-command reply.
        let mut r = report([0x04, 0, 0], REST);
        r[0] = 0x3F;
        assert!(parse(&r).is_none());
        r[0] = 0x21;
        assert!(parse(&r).is_none());
        assert!(parse(&[0x30; 11]).is_none());
        assert!(parse(&[]).is_none());
    }

    #[test]
    fn a_switch_pad_is_found_by_its_device_path() {
        let usb =
            r"\\?\HID#VID_057E&PID_2009#8&1a2b3c&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let bluetooth = r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002057e_pid&2009#9&2b3c4d&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        assert!(in_path(usb));
        assert!(in_path(bluetooth));
        // A DualSense, an Xbox pad and a path without ids.
        assert!(!in_path(r"\\?\HID#VID_054C&PID_0CE6#x"));
        assert!(!in_path(r"\\?\HID#VID_045E&PID_02FD#x"));
        assert!(!in_path("nothing"));
    }

    #[test]
    fn extra_ids_parse_as_hex_pairs() {
        assert_eq!(
            parse_ids("3537:100b, 0x057e:0x2017"),
            [(0x3537, 0x100B), (0x057E, 0x2017)]
        );
        assert_eq!(parse_ids("zz:1,,4:"), []);
        assert!(known(NINTENDO, PRO_CONTROLLER));
        assert!(!known(NINTENDO, 0x2006));
    }

    #[test]
    fn output_reports_carry_the_sub_command() {
        let r = subcommand(0x13, 0x03, 0x30, 49);
        assert_eq!(r.len(), 49);
        assert_eq!(&r[..2], [0x01, 0x03]); // counter wraps to a nibble
        assert_eq!(&r[2..6], [0x00, 0x01, 0x40, 0x40]);
        assert_eq!(&r[10..12], [0x03, 0x30]);
        let r = usb_command(0x02, 64);
        assert_eq!((r.len(), r[0], r[1]), (64, 0x80, 0x02));
    }
}
