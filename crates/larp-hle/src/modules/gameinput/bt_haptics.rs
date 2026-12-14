//! DualSense haptics over Bluetooth (`ds_bt_haptics`, `LARP_DS_BT_HAPTICS`; on by default since 1.3,
//! still a test, `0` / `off` turns it off; only with `ds_haptics` on). Over USB the game's haptics play
//! on the controller's audio device ([`super::haptics`]); over Bluetooth Windows gives the pad no audio device, so here the same stream, shaped
//! the same way ([`super::haptics::Shaper`]: the volume, boost, softening, plane turbulence, strength, comfort
//! and quiet menus of the DualSense page), goes to the pad in HID output reports, as a PS5 sends it:
//!
//! - Report 0x32, 142 bytes: the id; a 4-bit sequence in the high nibble of byte 1 (+1 a report); then sized
//!   packets, each a header byte (the packet id in bits 0-5, bit 7 set: sized), a length byte and the data:
//!   - packet 0x11 (header 0x91), 7 bytes: 0xFE (audio on, the microphone off), four zeros, the pad's audio
//!     buffer length (`LARP_DS_BT_HAPTICS_BUFFER`, 16 to 255, default 48), and a counter (+1 a report);
//!   - packet 0x12 (header 0x92), 64 bytes: 32 stereo frames of signed 8-bit PCM at 3000 Hz, left then right
//!     (the left and right actuators);
//!   - zeros up to byte 138, then a CRC-32 (IEEE) of bytes 0..138 seeded with 0xA2 (the Bluetooth HID output
//!     header), little-endian, as the 0x31 report carries it.
//! - One report each 32 / 3000 s (10.667 ms, 93.75 a second), from a thread of ours on a handle of its own,
//!   written as long as the device's longest output report (547 bytes; Windows wants that length) without
//!   waiting: up to [`SLOTS`] writes in flight, a report dropped when all are busy, a write stuck for a second
//!   cancelled. After 2 s of silence nothing is sent until the haptics play again.
//! - The game's mixer gives 48 kHz: low-passed (4th order Butterworth at 1.2 kHz) and every 16th frame kept.
//! - The 0x31 report (motors, triggers, light bar) still goes out from the pad's reader, unchanged, when its
//!   state changes; a haptics report carries no state, so nothing of it flickers.
//!
//! The format is egormanga's research (SAxense, <https://apps.sdore.me/SAxense>, MPL-2.0), with the buffer
//! length byte and the per-report counters as awalol's DS5Dongle (MIT) and PadForge's notes describe them,
//! and the buffer length's latency as vlue-c measured it for PadForge (#314: ~70 ms at 32, ~110 ms at 64).
//! Written here from that description; no code of theirs is taken.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError, TryLockError};
use std::time::Duration;

use super::haptics::Ring;

/// The haptics report's id and length (the CRC included).
pub(super) const REPORT_ID: u8 = 0x32;
pub(super) const REPORT_LEN: usize = 142;
/// Where the CRC starts.
const CRC_AT: usize = REPORT_LEN - 4;
/// The pad's haptic sample rate, and stereo frames a report.
pub(super) const PCM_RATE: u32 = 3_000;
pub(super) const FRAMES: usize = 32;
/// The mixer's rate over the pad's.
pub(super) const STEP: usize = 16;
/// Mixer frames a report.
pub(super) const INPUT_FRAMES: usize = FRAMES * STEP;
/// The time a report plays: 10.667 ms.
pub(super) const PERIOD: Duration = Duration::from_nanos(1_000_000_000 * FRAMES as u64 / PCM_RATE as u64);
/// The mixer's rate.
const MIXER_RATE: f32 = 48_000.0;
/// The pad's audio buffer length by default (DS5Dongle's and PadForge's).
const DEFAULT_BUFFER: u8 = 48;
/// Writes in flight at most (~85 ms of reports: Windows can take that long to finish a Bluetooth write).
#[cfg(windows)]
const SLOTS: usize = 8;

/// One haptics report: sequence `seq` (4 bits), counter `counter`, the pad's audio buffer length `buffer`,
/// and `pcm` (left, right) at 3000 Hz.
pub(super) fn report(seq: u8, counter: u8, buffer: u8, pcm: &[[i8; 2]; FRAMES]) -> [u8; REPORT_LEN] {
    let mut r = [0u8; REPORT_LEN];
    r[0] = REPORT_ID;
    r[1] = (seq & 0x0f) << 4;
    // Packet 0x11, sized, 7 bytes.
    r[2] = 0x80 | 0x11;
    r[3] = 7;
    r[4] = 0xfe;
    r[9] = buffer;
    r[10] = counter;
    // Packet 0x12, sized, 64 bytes of PCM.
    r[11] = 0x80 | 0x12;
    r[12] = (FRAMES * 2) as u8;
    for (i, frame) in pcm.iter().enumerate() {
        r[13 + 2 * i] = frame[0] as u8;
        r[14 + 2 * i] = frame[1] as u8;
    }
    let crc = super::playstation::crc32(&[&[0xa2], &r[..CRC_AT]]);
    r[CRC_AT..].copy_from_slice(&crc.to_le_bytes());
    r
}

/// A sample (-1 to 1) as the pad's signed 8 bits.
pub(super) fn to_i8(x: f32) -> i8 {
    if x.is_nan() {
        return 0;
    }
    (x.clamp(-1.0, 1.0) * 127.0).round() as i8
}

/// One second-order section (transposed direct form II), per channel.
#[derive(Clone, Copy)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    z: [[f32; 2]; 2],
}

impl Biquad {
    /// A low pass at `cutoff` Hz with quality `q` (the audio EQ cookbook's).
    fn lowpass(rate: f32, cutoff: f32, q: f32) -> Self {
        let w = 2.0 * std::f32::consts::PI * cutoff / rate;
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b1 = (1.0 - cos) / a0;
        Self { b: [b1 / 2.0, b1, b1 / 2.0], a: [-2.0 * cos / a0, (1.0 - alpha) / a0], z: [[0.0; 2]; 2] }
    }

    fn run(&mut self, ch: usize, x: f32) -> f32 {
        let z = &mut self.z[ch];
        let y = self.b[0] * x + z[0];
        z[0] = self.b[1] * x - self.a[0] * y + z[1];
        z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// 48 kHz to the pad's 3 kHz: a 4th order Butterworth low pass at 1.2 kHz (under the 1.5 kHz the pad's rate
/// holds), then every 16th frame. The phase carries over from call to call.
pub(super) struct Decimator {
    stages: [Biquad; 2],
    phase: usize,
}

impl Decimator {
    pub(super) fn new() -> Self {
        // The two sections of a 4th order Butterworth: Q = 1 / (2 cos(pi/8)) and 1 / (2 cos(3pi/8)).
        Self {
            stages: [Biquad::lowpass(MIXER_RATE, 1_200.0, 0.541_196_1), Biquad::lowpass(MIXER_RATE, 1_200.0, 1.306_563)],
            phase: 0,
        }
    }

    /// Filters `input` (48 kHz) and appends every 16th frame to `out`.
    pub(super) fn run(&mut self, input: &[[f32; 2]], out: &mut Vec<[f32; 2]>) {
        for frame in input {
            let mut y = *frame;
            for stage in &mut self.stages {
                for (ch, v) in y.iter_mut().enumerate() {
                    *v = stage.run(ch, *v);
                }
            }
            self.phase += 1;
            if self.phase == STEP {
                self.phase = 0;
                out.push(y);
            }
        }
    }
}

/// `ds_bt_haptics`, live (the F10 DualSense page, `LARP_DS_BT_HAPTICS`): on by default since 1.3.
static ENABLED: AtomicBool = AtomicBool::new(true);
/// The sender streams to a pad: the mixer's frames are copied for it.
static FEEDING: AtomicBool = AtomicBool::new(false);
/// The mixer's frames for the sender.
static RING: Mutex<Option<Ring>> = Mutex::new(None);
/// Mixer frames the mixer dropped because the sender held the ring (it never waits for it).
static CONTENDED: AtomicU64 = AtomicU64::new(0);

/// Whether the sender streams to a pad now (the mixer's hook copies frames for it only then).
pub(super) fn feeding() -> bool {
    FEEDING.load(Ordering::Relaxed)
}

/// `ds_bt_haptics` on or off, live.
#[allow(dead_code)]
pub(super) fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// On the title's mixer thread: a copy of the `PadHaptics` frame for the sender, when it streams. Never waits:
/// a frame is dropped while the sender holds the ring, and the oldest ones when the ring is full.
pub(super) fn feed(left: &[f32], right: &[f32]) {
    if !FEEDING.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = match RING.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => {
            CONTENDED.fetch_add(left.len() as u64, Ordering::Relaxed);
            return;
        }
    };
    if let Some(ring) = guard.as_mut() {
        ring.push(left, right);
    }
}

fn ring() -> std::sync::MutexGuard<'static, Option<Ring>> {
    RING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The pad's audio buffer length (`LARP_DS_BT_HAPTICS_BUFFER`, 16 to 255, default 48): lower plays sooner and
/// drops out sooner on a busy radio.
fn buffer_length() -> u8 {
    parse_buffer(std::env::var("LARP_DS_BT_HAPTICS_BUFFER").ok().as_deref())
}

fn parse_buffer(given: Option<&str>) -> u8 {
    given.and_then(|v| v.trim().parse::<u8>().ok()).filter(|v| *v >= 16).unwrap_or(DEFAULT_BUFFER)
}

/// The gain over the USB path's (`LARP_DS_BT_HAPTICS_GAIN_DB`, -20 to +20, default 0), linear.
fn extra_gain() -> f32 {
    let db = std::env::var("LARP_DS_BT_HAPTICS_GAIN_DB")
        .ok()
        .and_then(|v| v.trim().trim_end_matches("dB").trim().trim_start_matches('+').parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
        .clamp(-20.0, 20.0);
    10f32.powf(db / 20.0)
}

/// What one report period makes of the ring's frames: the 32 pad frames, and whether any is not silent.
pub(super) struct Period {
    shaper: super::haptics::Shaper,
    decimator: Decimator,
    input: Vec<[f32; 2]>,
    out: Vec<[f32; 2]>,
    gain: f32,
}

impl Period {
    pub(super) fn new(gain: f32) -> Self {
        Self {
            shaper: super::haptics::Shaper::new(MIXER_RATE),
            decimator: Decimator::new(),
            input: vec![[0.0; 2]; INPUT_FRAMES],
            out: Vec::with_capacity(FRAMES),
            gain,
        }
    }

    /// The pad's frames for `got` mixer frames at the head of [`Period::input`] (the rest silence); `true` with
    /// any not silent.
    fn make(&mut self, got: usize, pcm: &mut [[i8; 2]; FRAMES]) -> bool {
        let got = got.min(INPUT_FRAMES);
        self.input[got..].fill([0.0; 2]);
        let gain = self.shaper.process(&mut self.input[..got]) * self.gain;
        for f in &mut self.input[..got] {
            *f = [super::haptics::soft_clip(f[0] * gain), super::haptics::soft_clip(f[1] * gain)];
        }
        self.out.clear();
        self.decimator.run(&self.input, &mut self.out);
        let mut sound = false;
        for (p, f) in pcm.iter_mut().zip(self.out.iter().chain(std::iter::repeat(&[0.0; 2]))) {
            *p = [to_i8(f[0]), to_i8(f[1])];
            sound |= p[0] != 0 || p[1] != 0;
        }
        sound
    }
}

/// A warning at most once a minute.
#[cfg(windows)]
struct Warn(Option<std::time::Instant>);

#[cfg(windows)]
impl Warn {
    fn due(&mut self) -> bool {
        let due = self.0.is_none_or(|at| at.elapsed() >= Duration::from_secs(60));
        if due {
            self.0 = Some(std::time::Instant::now());
        }
        due
    }
}

/// Starts the sender once; it idles until `ds_bt_haptics` is on and a DualSense is on Bluetooth.
#[cfg(windows)]
pub(super) fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    if let Err(e) = std::thread::Builder::new().name("larp-bt-haptics".into()).spawn(sender::run) {
        tracing::warn!(error = %e, "haptics over Bluetooth: the sender thread did not start");
    }
}

#[cfg(windows)]
mod sender {
    use super::{
        CONTENDED, ENABLED, FEEDING, FRAMES, INPUT_FRAMES, PCM_RATE, PERIOD, Period, REPORT_LEN, Ring, SLOTS,
        Warn, buffer_length, extra_gain, report, ring,
    };
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Devices::HumanInterfaceDevice::{
        HIDP_CAPS, HIDP_STATUS_SUCCESS, HidD_FreePreparsedData, HidD_GetPreparsedData, HidP_GetCaps,
    };
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_IO_INCOMPLETE, ERROR_IO_PENDING, GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE,
        INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, WriteFile,
    };
    use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::CreateEventW;

    /// Mixer frames waiting before a stream (re)starts: a report and half a mixer frame's worth more, so the
    /// mixer's own jitter does not starve the first reports.
    const PRIME: usize = INPUT_FRAMES + 256;
    /// Mixer frames kept waiting at most (32 ms); older ones are dropped, so the latency stays bounded.
    const BACKLOG: usize = INPUT_FRAMES * 3;
    /// The ring's room (~85 ms).
    const RING_FRAMES: usize = 4096;
    /// Silence this long and the reports stop until the haptics play again.
    const IDLE_AFTER: Duration = Duration::from_secs(2);
    /// A write that has not finished in this long is cancelled.
    const STUCK: Duration = Duration::from_secs(1);
    /// The Bluetooth HID service's id in a device path.
    const BLUETOOTH_HID: &str = "{00001124-";

    pub(super) fn run() {
        let mut announced = false;
        // The warnings, at most once a minute over every stream.
        let mut warn = Warn(None);
        // The last stream failed soon after it started: the next start is not logged again.
        let mut failing = false;
        // Since the start or a HID device's last coming or going: the pace of the search.
        let mut since = Instant::now();
        loop {
            FEEDING.store(false, Ordering::Release);
            if super::super::haptics::stopping() {
                return;
            }
            if !ENABLED.load(Ordering::Relaxed) || super::super::haptics::usb_playing() {
                announced = false;
                std::thread::sleep(Duration::from_millis(500));
                continue;
            }
            let seen = super::super::hidwatch::changes();
            match find() {
                Some(mut pad) => {
                    announced = false;
                    let began = Instant::now();
                    let why = stream(&mut pad, &mut warn, failing);
                    drop(pad);
                    failing = why == FAILED && began.elapsed() < Duration::from_secs(10);
                    if why == FAILED {
                        // Not again at once: the pad may be going away.
                        std::thread::sleep(Duration::from_secs(1));
                    } else {
                        tracing::info!(why, "haptics over Bluetooth: stopped");
                    }
                }
                None => {
                    if !announced {
                        tracing::info!(
                            "haptics over Bluetooth: on, but no DualSense on Bluetooth yet (a pad on USB plays them through its audio device); looking again when a HID device comes or goes"
                        );
                        announced = true;
                    }
                    let wait = super::super::hidwatch::pace(Duration::from_secs(3), since.elapsed());
                    if super::super::hidwatch::wait(seen, wait) {
                        since = Instant::now();
                    }
                }
            }
        }
    }

    /// A write of ours: its buffer and `OVERLAPPED` stay put (boxed) while it is in flight.
    struct Slot {
        buf: Box<[u8]>,
        ov: Box<OVERLAPPED>,
        event: HANDLE,
        since: Option<Instant>,
    }

    /// A DualSense on Bluetooth, opened for writing.
    struct Pad {
        handle: HANDLE,
        /// What a write is long: the device's longest output report.
        len: usize,
        slots: Vec<Slot>,
        path: String,
    }

    /// What became of a write.
    enum Sent {
        Queued,
        /// Every slot busy: the report is dropped.
        Busy,
        Failed(u32),
    }

    impl Pad {
        fn open(path: &[u16], lower: String) -> Option<Pad> {
            let mut name = path.to_vec();
            name.push(0);
            let open = |access| {
                // SAFETY: a terminated path; no security attributes or template.
                unsafe {
                    CreateFileW(
                        name.as_ptr(),
                        access,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        std::ptr::null(),
                        OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED,
                        std::ptr::null_mut(),
                    )
                }
            };
            let mut handle = open(GENERIC_WRITE);
            if handle == INVALID_HANDLE_VALUE {
                handle = open(GENERIC_READ | GENERIC_WRITE);
            }
            if handle == INVALID_HANDLE_VALUE {
                return None;
            }
            let mut pad = Pad { handle, len: 0, slots: Vec::new(), path: lower };
            let mut data = 0;
            // SAFETY: an open device; the preparsed data is freed after its use.
            if unsafe { HidD_GetPreparsedData(handle, &mut data) } {
                let mut caps = HIDP_CAPS::default();
                // SAFETY: `data` from above.
                let status = unsafe { HidP_GetCaps(data, &mut caps) };
                // SAFETY: from `HidD_GetPreparsedData`, freed once.
                unsafe { HidD_FreePreparsedData(data) };
                if status == HIDP_STATUS_SUCCESS {
                    pad.len = usize::from(caps.OutputReportByteLength);
                }
            }
            // A pad on USB, or one with no room for the report: not ours.
            if pad.len < REPORT_LEN {
                return None;
            }
            for _ in 0..SLOTS {
                // SAFETY: an unnamed manual-reset event; no security attributes.
                let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
                if event.is_null() {
                    return None;
                }
                pad.slots.push(Slot {
                    buf: vec![0; pad.len].into_boxed_slice(),
                    // SAFETY: plain data.
                    ov: Box::new(unsafe { std::mem::zeroed() }),
                    event,
                    since: None,
                });
            }
            Some(pad)
        }

        /// Ends the writes that finished; cancels the ones stuck past [`STUCK`]. Returns how many were stuck and
        /// the error of one that failed.
        fn reap(&mut self) -> (u32, Option<u32>) {
            let (mut stuck, mut failed) = (0, None);
            for slot in &mut self.slots {
                let Some(since) = slot.since else { continue };
                let mut put = 0;
                // SAFETY: the write of this slot, started on this handle.
                if unsafe { GetOverlappedResult(self.handle, &*slot.ov, &mut put, 0) } != 0 {
                    slot.since = None;
                    continue;
                }
                // SAFETY: plain query.
                let error = unsafe { GetLastError() };
                if error == ERROR_IO_INCOMPLETE {
                    if since.elapsed() >= STUCK {
                        // SAFETY: cancel the write and wait for it to end, so its buffer is free again.
                        unsafe {
                            CancelIoEx(self.handle, &*slot.ov);
                            GetOverlappedResult(self.handle, &*slot.ov, &mut put, 1);
                        }
                        slot.since = None;
                        stuck += 1;
                    }
                    continue;
                }
                slot.since = None;
                failed = Some(error);
            }
            (stuck, failed)
        }

        /// Starts writing `report` (padded to the device's output length) in a free slot.
        fn send(&mut self, report: &[u8]) -> Sent {
            let handle = self.handle;
            let Some(slot) = self.slots.iter_mut().find(|slot| slot.since.is_none()) else {
                return Sent::Busy;
            };
            slot.buf.fill(0);
            slot.buf[..report.len()].copy_from_slice(report);
            // SAFETY: plain data; only the event is set.
            *slot.ov = unsafe { std::mem::zeroed() };
            slot.ov.hEvent = slot.event;
            // SAFETY: the buffer and `OVERLAPPED` are boxed and stay until the write ends ([`Pad::reap`], drop).
            let done = unsafe {
                WriteFile(handle, slot.buf.as_ptr(), slot.buf.len() as u32, std::ptr::null_mut(), &mut *slot.ov)
            };
            if done != 0 {
                return Sent::Queued;
            }
            // SAFETY: plain query.
            match unsafe { GetLastError() } {
                ERROR_IO_PENDING => {
                    slot.since = Some(Instant::now());
                    Sent::Queued
                }
                error => Sent::Failed(error),
            }
        }
    }

    impl Drop for Pad {
        fn drop(&mut self) {
            for slot in &mut self.slots {
                if slot.since.take().is_some() {
                    let mut put = 0;
                    // SAFETY: cancel the write and wait for it to end before its buffer goes.
                    unsafe {
                        CancelIoEx(self.handle, &*slot.ov);
                        GetOverlappedResult(self.handle, &*slot.ov, &mut put, 1);
                    }
                }
                // SAFETY: our event, used by nothing now.
                unsafe { CloseHandle(slot.event) };
            }
            // SAFETY: ours, and nothing uses it now.
            unsafe { CloseHandle(self.handle) };
        }
    }

    /// The first DualSense (or Edge) on Bluetooth that opens for writing.
    fn find() -> Option<Pad> {
        super::super::hidwatch::paths(Duration::from_secs(1)).iter().find_map(|path| {
            let lower = String::from_utf16_lossy(path).to_ascii_lowercase();
            (lower.contains(BLUETOOTH_HID)
                && super::super::playstation::in_path(&lower) == Some(super::super::playstation::Sony::DualSense))
            .then(|| Pad::open(path, lower))
            .flatten()
        })
    }

    /// Why a stream ended when a write failed.
    const FAILED: &str = "a write failed";

    /// Streams to `pad` until it goes away, the switch goes off or the USB player takes over; says why. `quiet`:
    /// the start is not logged (the last stream failed at once).
    fn stream(pad: &mut Pad, warn: &mut Warn, quiet: bool) -> &'static str {
        let buffer = buffer_length();
        let mut period = Period::new(extra_gain());
        *ring() = Some(Ring::new(RING_FRAMES));
        FEEDING.store(true, Ordering::Release);
        if !quiet {
            tracing::info!(
                report_id = "0x32",
                reports_per_s = 1.0 / PERIOD.as_secs_f32(),
                sample_rate = PCM_RATE,
                frames_per_report = FRAMES,
                buffer,
                write_bytes = pad.len,
                path = %pad.path,
                "haptics over Bluetooth: started (the PadHaptics stream as HID reports; LARP_DS_BT_HAPTICS)"
            );
        }
        let (mut seq, mut counter) = (0u8, 0u8);
        let mut pcm = [[0i8; 2]; FRAMES];
        let mut primed = false;
        let mut last_sound: Option<Instant> = None;
        // For the log (`LARP_HAPTICS_LOG=1` or `ds_debug_log`): every 5 s.
        let mut logged = Instant::now();
        let (mut sent, mut busy, mut stuck, mut short, mut late) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let mut next = Instant::now();
        let why = loop {
            if super::super::haptics::stopping() {
                break "the game is closing";
            }
            if !ENABLED.load(Ordering::Relaxed) {
                break "ds_bt_haptics is off";
            }
            if super::super::haptics::usb_playing() {
                break "the pad plays them over USB now";
            }
            next += PERIOD;
            let now = Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            } else if now - next > PERIOD * 4 {
                // Far behind (the thread was held up): start the clock again rather than send a burst.
                next = now;
                late += 1;
            }
            let (got, dropped) = {
                let mut guard = ring();
                let Some(ring) = guard.as_mut() else { break "no ring" };
                ring.trim(BACKLOG);
                let waiting = ring.len();
                let got = if primed || waiting >= PRIME { ring.pop_into(&mut period.input) } else { 0 };
                (got, ring.take_dropped())
            };
            if got == 0 {
                primed = false;
            } else {
                primed = true;
                if got < INPUT_FRAMES {
                    short += 1;
                }
            }
            let sound = period.make(got, &mut pcm);
            if sound {
                last_sound = Some(Instant::now());
            }
            let (now_stuck, failed) = pad.reap();
            stuck += u64::from(now_stuck);
            if let Some(error) = failed {
                if warn.due() {
                    tracing::warn!(error, "haptics over Bluetooth: a write failed; looking for the pad again");
                }
                break FAILED;
            }
            if now_stuck > 0 && warn.due() {
                tracing::warn!(stuck = now_stuck, "haptics over Bluetooth: a write took over a second and was cancelled (a busy or weak Bluetooth link)");
            }
            // Silent for a while: nothing to send.
            if last_sound.is_none_or(|at| at.elapsed() >= IDLE_AFTER) {
                continue;
            }
            match pad.send(&report(seq, counter, buffer, &pcm)) {
                Sent::Queued => {
                    seq = (seq + 1) & 0x0f;
                    counter = counter.wrapping_add(1);
                    sent += 1;
                }
                Sent::Busy => {
                    busy += 1;
                    if busy.is_power_of_two() && warn.due() {
                        tracing::warn!(dropped = busy, "haptics over Bluetooth: reports dropped, the writes before them had not gone out yet");
                    }
                }
                Sent::Failed(error) => {
                    if warn.due() {
                        tracing::warn!(error, "haptics over Bluetooth: a write failed; looking for the pad again");
                    }
                    break FAILED;
                }
            }
            if super::super::haptics::logging() && logged.elapsed() >= Duration::from_secs(5) {
                let secs = logged.elapsed().as_secs_f32();
                tracing::info!(
                    reports_per_s = sent as f32 / secs,
                    dropped_busy = busy,
                    stuck,
                    short_periods = short,
                    late,
                    ring_dropped = dropped,
                    mixer_contended = CONTENDED.swap(0, Ordering::Relaxed),
                    "haptics over Bluetooth: levels"
                );
                logged = Instant::now();
                (sent, busy, stuck, short, late) = (0, 0, 0, 0, 0);
            }
        };
        FEEDING.store(false, Ordering::Release);
        *ring() = None;
        why
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_is_laid_out_as_the_pad_reads_it() {
        let mut pcm = [[0i8; 2]; FRAMES];
        pcm[0] = [1, -1];
        pcm[31] = [127, -128];
        let r = report(0x13, 7, 48, &pcm);
        assert_eq!(r.len(), 142);
        assert_eq!(r[0], 0x32);
        // The sequence's low 4 bits in the high nibble.
        assert_eq!(r[1], 0x30);
        // Packet 0x11: sized, 7 bytes, audio on with the microphone off, the buffer length, the counter.
        assert_eq!(&r[2..11], &[0x91, 7, 0xfe, 0, 0, 0, 0, 48, 7]);
        // Packet 0x12: sized, 64 bytes, left then right.
        assert_eq!(&r[11..15], &[0x92, 64, 1, 0xff]);
        assert_eq!(&r[75..77], &[127, 0x80]);
        // Zeros after it, up to the CRC.
        assert!(r[77..138].iter().all(|&b| b == 0));
        // The CRC: IEEE, seeded with the output header 0xA2, little-endian at 138.
        let crc = super::super::playstation::crc32(&[&[0xa2], &r[..138]]);
        assert_eq!(r[138..], crc.to_le_bytes());
        // As SAxense seeds it: the CRC register after 0xA2 is !0xEADA2D49.
        let mut c = !0xeada_2d49u32;
        for &b in &r[..138] {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg());
            }
        }
        assert_eq!(!c, crc);
    }

    #[test]
    fn a_known_crc() {
        // CRC-32 (IEEE) of "123456789" is 0xCBF43926; the seeded form is the same CRC over 0xA2 first.
        assert_eq!(super::super::playstation::crc32(&[b"123456789"]), 0xcbf4_3926);
        assert_eq!(
            super::super::playstation::crc32(&[&[0xa2], b"123456789"]),
            super::super::playstation::crc32(&[b"\xa2123456789"])
        );
    }

    #[test]
    fn the_rate_and_lengths_fit() {
        assert_eq!(INPUT_FRAMES, 512);
        assert_eq!(PERIOD.as_nanos(), 10_666_666);
        assert_eq!(48_000 / PCM_RATE as usize, STEP);
        // 2 + (2 + 7) + (2 + 64) bytes of packets, then the CRC, within the report.
        const { assert!(2 + 9 + 2 + FRAMES * 2 <= REPORT_LEN - 4) };
    }

    fn sine(hz: f32, frames: usize, amp: f32) -> Vec<[f32; 2]> {
        (0..frames)
            .map(|i| {
                let v = amp * (2.0 * std::f32::consts::PI * hz * i as f32 / 48_000.0).sin();
                [v, -v]
            })
            .collect()
    }

    fn peak(frames: &[[f32; 2]]) -> f32 {
        frames.iter().map(|f| f[0].abs().max(f[1].abs())).fold(0.0, f32::max)
    }

    #[test]
    fn the_decimator_keeps_the_haptic_band_and_drops_the_rest() {
        // 48 kHz in, a 16th out, the phase carried across calls of odd sizes.
        let mut d = Decimator::new();
        let mut out = Vec::new();
        let input = sine(150.0, 48_000, 0.5);
        for chunk in input.chunks(333) {
            d.run(chunk, &mut out);
        }
        assert_eq!(out.len(), 3_000);
        // 150 Hz (an engine, a hit) passes at its level, both channels.
        let p = peak(&out[1_000..]);
        assert!((p - 0.5).abs() < 0.03, "{p}");
        assert!(out[1_000..].iter().all(|f| (f[0] + f[1]).abs() < 1e-4));
        // 6 kHz, which would fold down to 0 Hz at 3 kHz, is gone (under -40 dB).
        let mut d = Decimator::new();
        let mut out = Vec::new();
        d.run(&sine(6_000.0, 48_000, 0.5), &mut out);
        assert!(peak(&out[1_000..]) < 0.005, "{}", peak(&out[1_000..]));
        // Silence stays silence; DC passes.
        let mut d = Decimator::new();
        let mut out = Vec::new();
        d.run(&[[0.25f32; 2]; 4_800], &mut out);
        assert!((out[299][0] - 0.25).abs() < 1e-3);
    }

    #[test]
    fn samples_quantize_to_signed_8_bits() {
        assert_eq!(to_i8(0.0), 0);
        assert_eq!(to_i8(1.0), 127);
        assert_eq!(to_i8(-1.0), -127);
        assert_eq!(to_i8(3.0), 127);
        assert_eq!(to_i8(-3.0), -127);
        assert_eq!(to_i8(0.5), 64);
        assert_eq!(to_i8(f32::NAN), 0);
    }

    #[test]
    fn the_buffer_length_is_read_in_range() {
        assert_eq!(parse_buffer(None), 48);
        assert_eq!(parse_buffer(Some(" 32 ")), 32);
        assert_eq!(parse_buffer(Some("255")), 255);
        assert_eq!(parse_buffer(Some("8")), 48);
        assert_eq!(parse_buffer(Some("300")), 48);
        assert_eq!(parse_buffer(Some("lots")), 48);
    }

    #[test]
    fn the_feed_never_waits_and_drops_rather_than_blocks() {
        // Not streaming: nothing kept.
        FEEDING.store(false, Ordering::Release);
        *ring() = Some(Ring::new(8));
        feed(&[0.5; 4], &[0.5; 4]);
        assert_eq!(ring().as_ref().map(Ring::len), Some(0));
        // Streaming: kept; with the ring held by the sender, dropped and counted, never waited for.
        FEEDING.store(true, Ordering::Release);
        feed(&[0.5; 4], &[0.5; 4]);
        assert_eq!(ring().as_ref().map(Ring::len), Some(4));
        let before = CONTENDED.load(Ordering::Relaxed);
        {
            let _held = ring();
            feed(&[0.5; 4], &[0.5; 4]);
        }
        assert_eq!(CONTENDED.load(Ordering::Relaxed) - before, 4);
        // Full: the oldest go, the ring stays bounded.
        feed(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], &[0.0; 7]);
        let mut guard = ring();
        let r = guard.as_mut().unwrap();
        assert_eq!(r.len(), 8);
        assert_eq!(r.take_dropped(), 3);
        let mut out = [[0.0; 2]; 8];
        assert_eq!(r.pop_into(&mut out), 8);
        assert_eq!(out[7], [0.7, 0.0]);
        drop(guard);
        FEEDING.store(false, Ordering::Release);
        *ring() = None;
    }

    #[test]
    fn a_period_turns_mixer_frames_into_pad_frames() {
        let mut p = Period::new(1.0);
        let mut pcm = [[9i8; 2]; FRAMES];
        // Nothing from the mixer: silence, and said so.
        assert!(!p.make(0, &mut pcm));
        assert_eq!(pcm, [[0; 2]; FRAMES]);
        // A 150 Hz haptic at half scale, at 0 dB with the page's knobs at their defaults: about 64 of 127 on
        // the pad, the right actuator mirrored; 32 pad frames each period.
        super::super::haptics::set_gain_db(Some(0.0));
        let tone = sine(150.0, INPUT_FRAMES * 8, 0.5);
        let mut most = 0i8;
        for (i, chunk) in tone.chunks(INPUT_FRAMES).enumerate() {
            p.input.copy_from_slice(chunk);
            assert!(p.make(INPUT_FRAMES, &mut pcm));
            if i >= 2 {
                most = most.max(pcm.iter().map(|f| f[0]).max().unwrap());
                assert!(pcm.iter().all(|f| (i16::from(f[0]) + i16::from(f[1])).abs() <= 1));
            }
        }
        assert!((60..=66).contains(&most), "{most}");
        super::super::haptics::set_gain_db(None);
    }
}
