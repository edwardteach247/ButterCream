//! DualSense haptics (`LARP_DS_HAPTICS`, default on when a PlayStation
//! controller is detected; `0` disables): the PS5 build's haptic sounds,
//! played on the controller's actuators. Ported from lobomfz/VIctory-xmem#273
//! (`crates/victory-loader/src/haptics.rs`, f9b5585), Windows only.
//!
//! Sounds meant for the pad's actuators carry effect route 7, which both
//! builds' mixers send to the `PadHaptics` mix group. A mix group is one of
//! the title's software submixes: per channel, a buffer of 256 floats each
//! mixer frame (pointers at group+0x670, channel count at group+0x7d0). The
//! PS5 build hands that stereo submix to its pad's haptics port; the Xbox
//! build makes the same group but gives it no output (no sends, nothing at
//! group+0x7b0), so it reaches no speaker.
//!
//! A hook in front of the mixer's per-group output step (`0x144e59960`, run
//! on the title's mixer thread once per frame for each live group) copies
//! that group's two channels into a ring; a thread of ours plays the ring on
//! channels 3 and 4 (the actuators) of the controller's 4-channel USB audio
//! endpoint, "Speakers (DualSense Wireless Controller)", through WASAPI in
//! shared mode. Channels 1 and 2 (the pad's speaker) stay silent. When the
//! group has nothing to play the title skips it, and the endpoint plays
//! silence.
//!
//! Gain: the title's audio settings give haptics +14 dB on PC with a PS5
//! controller (`Haptics_PC_With_PS5_Controller_Gain`, our case: Windows
//! audio to the controller) and +20 dB on the PS5 (`Haptics_PS5_Gain`); the
//! Xbox build applies neither. The default is +8 dB: in play the group peaks
//! around -5 dBFS, so +14 clips the loudest events, and +8 felt right on a
//! wired pad. `LARP_HAPTICS_GAIN_DB` overrides it. `LARP_HAPTICS_LOG=1`
//! logs the group's state once and the levels and frame counts every few
//! seconds.

use std::f32::consts::TAU;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// The mixer's per-group output step (title offset) and its first 17 bytes
/// (`push rsi; push rdi; push rbx; sub rsp, 0xa0; mov rsi, [rcx+0x7b0]`, all
/// position independent).
const OUTPUT_STEP: usize = 0x4e5_9960;
const OUTPUT_PROLOGUE: [u8; 17] = [
    0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xa0, 0x00, 0x00, 0x00, 0x48, 0x8b, 0xb1, 0xb0, 0x07, 0x00,
    0x00,
];
/// The mix group manager (a pointer, title offset) and the `PadHaptics`
/// group's index (u16, a field of the audio engine object at 0x14aa31d00).
const MANAGER: usize = 0xa92_4088;
const PAD_HAPTICS_ID: usize = 0xaa3_6944;
/// In the manager: group count (u32) and the groups (pointer).
const GROUP_COUNT: usize = 0x14;
const GROUPS: usize = 0x18;
const GROUP_SIZE: usize = 0x820;
/// In a group: channel buffer pointers, channel count, output object,
/// output (send) count.
const GROUP_BUFFERS: usize = 0x670;
const GROUP_CHANNELS: usize = 0x7d0;
const GROUP_OUTPUT: usize = 0x7b0;
const GROUP_SENDS: usize = 0x7cc;

/// Samples per channel in a mixer frame.
const FRAME: usize = 256;
/// The mixer's and the controller's rate.
const RATE: u32 = 48_000;
/// Ring capacity in stereo frames (~85 ms); older audio is dropped beyond it.
const RING: usize = 4096;
/// Most frames kept waiting for the player (~43 ms).
const BACKLOG: usize = 2048;
const DEFAULT_GAIN_DB: f32 = 8.0;

static IMAGE: AtomicUsize = AtomicUsize::new(0);
static LOG: AtomicBool = AtomicBool::new(false);
static DESCRIBED: AtomicBool = AtomicBool::new(false);
/// Linear gain, as f32 bits.
static GAIN: AtomicU32 = AtomicU32::new(0);
/// True while WASAPI playback is actively streaming on the 4-ch USB DualSense endpoint.
static STREAMING: AtomicBool = AtomicBool::new(false);
static STOPPING: AtomicBool = AtomicBool::new(false);
/// Serializes player startup, streaming transitions, shutdown, and player exit.
/// Lock order: `PLAYER_STARTED` -> `RING_STATE` (`#6861`).
static PLAYER_STARTED: Mutex<bool> = Mutex::new(false);
/// Odd generations capture, even ones are suspended. Checked under `RING_STATE`
/// so a delayed mixer callback across disconnect/reconnect cannot enter the next session.
static CAPTURE_GENERATION: AtomicU64 = AtomicU64::new(0);
/// Latest scalar rumble levels from `SetRumbleState`, packed as `(low_u16 | (high_u16 << 16))`.
static RUMBLE_LEVELS: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
struct Capture(u64);

impl Capture {
    fn current() -> Option<Self> {
        let generation = CAPTURE_GENERATION.load(Ordering::Relaxed);
        (generation & 1 != 0).then_some(Self(generation))
    }

    fn try_push(self, left: &[f32], right: &[f32]) {
        if let Ok(mut guard) = RING_STATE.try_lock()
            && let Some(ring) = guard.as_mut()
            && Self::current() == Some(self)
        {
            ring.push(left, right);
        }
    }
}

fn player_started() -> std::sync::MutexGuard<'static, bool> {
    PLAYER_STARTED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn set_capture(active: bool) {
    // Caller holds `PLAYER_STARTED`.
    if Capture::current().is_some() == active {
        return;
    }
    let mut ring = lock();
    if let Some(ring) = ring.as_mut() {
        ring.clear();
    }
    let generation = CAPTURE_GENERATION.load(Ordering::Relaxed);
    CAPTURE_GENERATION.store(generation.wrapping_add(1), Ordering::Relaxed);
}

#[cfg(windows)]
fn player_exited() {
    let mut started = player_started();
    STREAMING.store(false, Ordering::Release);
    set_capture(false);
    *started = false;
}

#[cfg(windows)]
struct PlayerExit;

#[cfg(windows)]
impl Drop for PlayerExit {
    fn drop(&mut self) {
        player_exited();
    }
}

/// True while USB DualSense haptics audio is actively playing on channels 3 & 4.
pub(super) fn is_streaming() -> bool {
    STREAMING.load(Ordering::Acquire)
}

/// Alias used by `bt_haptics` to defer while USB 4-channel audio is playing.
pub(super) fn usb_playing() -> bool {
    is_streaming()
}

pub(super) fn stopping() -> bool {
    STOPPING.load(Ordering::Acquire)
}

pub(super) fn logging() -> bool {
    LOG.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn set_gain_db(db: Option<f32>) {
    let g = db.map_or_else(gain_from_env, |db| 10f32.powf(db / 20.0));
    GAIN.store(g.to_bits(), Ordering::Relaxed);
}

pub(super) fn shutdown() {
    let _started = player_started();
    STOPPING.store(true, Ordering::Release);
    STREAMING.store(false, Ordering::Release);
    set_capture(false);
}

/// Soft-clipper exposed to `bt_haptics`.
pub(super) fn soft_clip(x: f32) -> f32 {
    soft_limit(x)
}

/// Shaper adapter for `bt_haptics` matching the USB haptics gain path.
pub(super) struct Shaper {
    _rate: f32,
}

impl Shaper {
    pub(super) fn new(rate: f32) -> Self {
        Self { _rate: rate }
    }

    pub(super) fn process(&mut self, _frames: &mut [[f32; 2]]) -> f32 {
        let g = f32::from_bits(GAIN.load(Ordering::Relaxed));
        if g.is_finite() && g > 0.0 { g } else { 1.0 }
    }
}

/// Records the latest scalar `SetRumbleState` motor levels so `RumbleSynth`
/// can synthesize them into the USB audio stream without switching the pad
/// back to HID rumble mode.
pub(super) fn set_rumble(low: f32, high: f32) {
    let lo = (low.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u32;
    let hi = (high.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u32;
    RUMBLE_LEVELS.store(lo | (hi << 16), Ordering::Relaxed);
}

#[cfg(windows)]
fn rumble_levels() -> (f32, f32) {
    let packed = RUMBLE_LEVELS.load(Ordering::Relaxed);
    let inv = 1.0 / f32::from(u16::MAX);
    ((packed & 0xFFFF) as f32 * inv, (packed >> 16) as f32 * inv)
}

const DEFAULT_RUMBLE_MIX: f32 = 0.65;

#[cfg(windows)]
fn rumble_mix_from_env() -> f32 {
    match std::env::var("LARP_HAPTICS_RUMBLE_MIX") {
        Ok(v) => {
            let t = v.trim();
            if t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("none") || t == "0" {
                0.0
            } else {
                t.parse::<f32>()
                    .ok()
                    .filter(|m| m.is_finite() && *m >= 0.0)
                    .map_or(DEFAULT_RUMBLE_MIX, |m| m.min(2.0))
            }
        }
        Err(_) => DEFAULT_RUMBLE_MIX,
    }
}

/// C1 soft-knee limiter (linear below 0.75, smooth tanh saturation above).
fn soft_limit(x: f32) -> f32 {
    const LIMITER_KNEE: f32 = 0.75;
    const LIMITER_HEADROOM: f32 = 1.0 - LIMITER_KNEE;
    let a = x.abs();
    if a <= LIMITER_KNEE {
        x
    } else {
        let y = LIMITER_KNEE + LIMITER_HEADROOM * ((a - LIMITER_KNEE) / LIMITER_HEADROOM).tanh();
        y.copysign(x)
    }
}

/// Band-limited stereo VCM waveform synthesizer that fuses scalar
/// `SetRumbleState` levels into the 48 kHz DualSense actuator stream,
/// sidechain-ducked when authored `PadHaptics` is loud (`10-revictory`).
struct RumbleSynth {
    phase_low: f32,
    phase_high: f32,
    phase_high2: f32,
    env_low: f32,
    env_high: f32,
    pad_env: f32,
}

impl RumbleSynth {
    fn new() -> Self {
        Self {
            phase_low: 0.0,
            phase_high: 0.0,
            phase_high2: 0.0,
            env_low: 0.0,
            env_high: 0.0,
            pad_env: 0.0,
        }
    }

    fn is_active(&self, target_low: f32, target_high: f32, mix: f32) -> bool {
        mix > 0.0
            && (target_low > 0.0
                || target_high > 0.0
                || self.env_low >= 1e-4
                || self.env_high >= 1e-4)
    }

    fn process_frame(
        &mut self,
        pad: [f32; 2],
        pad_gain: f32,
        target_low: f32,
        target_high: f32,
        mix: f32,
    ) -> [f32; 2] {
        const ATTACK: f32 = 0.005_195;
        const RELEASE: f32 = 0.001_157;
        const PAD_ATTACK: f32 = 0.010_363;
        const PAD_RELEASE: f32 = 0.000_417;

        let c_low = if target_low > self.env_low { ATTACK } else { RELEASE };
        let c_high = if target_high > self.env_high { ATTACK } else { RELEASE };
        self.env_low += (target_low - self.env_low) * c_low;
        self.env_high += (target_high - self.env_high) * c_high;
        if self.env_low < 1e-5 && target_low == 0.0 {
            self.env_low = 0.0;
        }
        if self.env_high < 1e-5 && target_high == 0.0 {
            self.env_high = 0.0;
        }

        let pad_l = pad[0] * pad_gain;
        let pad_r = pad[1] * pad_gain;
        let pad_mag = pad_l.abs().max(pad_r.abs());
        let c_pad = if pad_mag > self.pad_env { PAD_ATTACK } else { PAD_RELEASE };
        self.pad_env += (pad_mag - self.pad_env) * c_pad;

        if mix <= 0.0 || (self.env_low < 1e-4 && self.env_high < 1e-4) {
            return [soft_limit(pad_l), soft_limit(pad_r)];
        }

        let duck = 1.0 - 0.65 * (self.pad_env / 0.35).clamp(0.0, 1.0);
        let inv_rate = 1.0 / RATE as f32;

        let f_low = 52.0 + 16.0 * self.env_low;
        self.phase_low = (self.phase_low + f_low * inv_rate).fract();
        let w_low =
            ((TAU * self.phase_low).sin() + 0.30 * (2.0 * TAU * self.phase_low).sin()) * 0.78;

        let f_high = 145.0 + 40.0 * self.env_high;
        self.phase_high = (self.phase_high + f_high * inv_rate).fract();
        self.phase_high2 = (self.phase_high2 + (f_high * 1.62) * inv_rate).fract();
        let w_high =
            ((TAU * self.phase_high).sin() + 0.28 * (TAU * self.phase_high2).sin()) * 0.78;

        let s_low = self.env_low * w_low;
        let s_high = self.env_high * w_high;
        let scale = mix * duck;
        let synth_l = (s_low * 1.0 + s_high * 0.80) * scale;
        let synth_r = (s_low * 0.85 + s_high * 1.0) * scale;

        [soft_limit(pad_l + synth_l), soft_limit(pad_r + synth_r)]
    }
}

/// Stateful linear resampler for endpoints whose Windows shared-mode mix rate
/// differs from 48 kHz (`10-revictory`).
struct Resampler {
    step: f64,
    pos: f64,
    prev: [f32; 2],
    has_prev: bool,
}

impl Resampler {
    fn new(out_rate: u32) -> Self {
        let step = if out_rate == 0 {
            1.0
        } else {
            f64::from(RATE) / f64::from(out_rate)
        };
        Self {
            step,
            pos: 0.0,
            prev: [0.0; 2],
            has_prev: false,
        }
    }

    fn process(&mut self, input: &[[f32; 2]], out: &mut [[f32; 2]]) -> usize {
        if input.is_empty() || out.is_empty() {
            return 0;
        }
        let mut written = 0;
        while written < out.len() {
            let idx = self.pos.floor() as isize;
            if idx >= input.len() as isize {
                break;
            }
            let frac = (self.pos - idx as f64) as f32;
            let a = if idx < 0 {
                if self.has_prev { self.prev } else { input[0] }
            } else {
                input[idx as usize]
            };
            let next_idx = idx + 1;
            let b = if next_idx < 0 {
                a
            } else if (next_idx as usize) < input.len() {
                input[next_idx as usize]
            } else {
                break;
            };
            out[written] = [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac];
            written += 1;
            self.pos += self.step;
        }
        if let Some(last) = input.last() {
            self.prev = *last;
            self.has_prev = true;
        }
        self.pos = (self.pos - input.len() as f64).max(-1.0);
        written
    }
}

/// Stereo frames from the mixer to the player.
pub(super) struct Ring {
    data: Box<[[f32; 2]]>,
    start: usize,
    len: usize,
    /// For the log: mixer frames seen, frames dropped, peak before gain.
    frames: u64,
    dropped: u64,
    peak: f32,
}

impl Ring {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            data: vec![[0.0; 2]; capacity].into_boxed_slice(),
            start: 0,
            len: 0,
            frames: 0,
            dropped: 0,
            peak: 0.0,
        }
    }

    /// Pushes a mixer frame's samples in contiguous runs (`02-larpcity #2436`):
    /// eliminates two integer divides per sample on the title's mixer thread.
    pub(super) fn push(&mut self, left: &[f32], right: &[f32]) {
        let cap = self.data.len();
        let total = left.len().min(right.len());
        let mut done = 0;
        while done < total {
            let overflow = (total - done).saturating_sub(cap - self.len);
            if overflow > 0 {
                let drop = overflow.min(self.len);
                self.start = (self.start + drop) % cap;
                self.len -= drop;
                self.dropped += drop as u64;
            }
            let head = (self.start + self.len) % cap;
            let take = (total - done).min(cap - self.len).min(cap - head);
            let (chunk_l, chunk_r) = (&left[done..done + take], &right[done..done + take]);
            for (i, (&l, &r)) in chunk_l.iter().zip(chunk_r).enumerate() {
                self.data[head + i] = [l, r];
                self.peak = self.peak.max(l.abs()).max(r.abs());
            }
            done += take;
            self.len += take;
        }
        self.frames += 1;
    }

    /// Takes up to `out.len()` frames; returns how many. At most two
    /// contiguous copies: to the end of the ring, then its wrapped start.
    pub(super) fn pop_into(&mut self, out: &mut [[f32; 2]]) -> usize {
        let n = out.len().min(self.len);
        let cap = self.data.len();
        let first = n.min(cap - self.start);
        out[..first].copy_from_slice(&self.data[self.start..self.start + first]);
        out[first..n].copy_from_slice(&self.data[..n - first]);
        self.start = (self.start + n) % cap;
        self.len -= n;
        n
    }

    /// Drops the oldest frames beyond `max`, so latency stays bounded when
    /// the mixer runs a little faster than the controller.
    pub(super) fn trim(&mut self, max: usize) {
        if self.len > max {
            let extra = self.len - max;
            self.start = (self.start + extra) % self.data.len();
            self.len = max;
            self.dropped += extra as u64;
        }
    }

    pub(super) fn clear(&mut self) {
        self.start = 0;
        self.len = 0;
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn take_dropped(&mut self) -> u64 {
        std::mem::take(&mut self.dropped)
    }
}

static RING_STATE: Mutex<Option<Ring>> = Mutex::new(None);

fn lock() -> std::sync::MutexGuard<'static, Option<Ring>> {
    RING_STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Writes `frames` (stereo, before gain) into `out`, an interleaved buffer of
/// `channels` channels, on channels 3 and 4; every other channel is zero.
fn interleave(frames: &[[f32; 2]], gain: f32, channels: usize, out: &mut [f32]) {
    out.fill(0.0);
    if channels < 4 {
        return;
    }
    for (frame, o) in frames.iter().zip(out.chunks_exact_mut(channels)) {
        o[2] = (frame[0] * gain).clamp(-1.0, 1.0);
        o[3] = (frame[1] * gain).clamp(-1.0, 1.0);
    }
}

fn gain_from_env() -> f32 {
    let db = std::env::var("LARP_HAPTICS_GAIN_DB")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|db| db.is_finite())
        .unwrap_or(DEFAULT_GAIN_DB);
    10f32.powf(db / 20.0)
}

/// Drops queued `PadHaptics` audio when the title's Vibration & Haptics Strength
/// slider is moved to 0 (#17).
pub(super) fn clear_pending() {
    if let Some(ring) = lock().as_mut() {
        ring.clear();
    }
    set_rumble(0.0, 0.0);
}

/// The `PadHaptics` group, once the title has made it.
///
/// # Safety
/// The title's image is mapped at `base`.
unsafe fn pad_haptics_group(base: usize) -> Option<usize> {
    // SAFETY: globals of the mapped image; the manager and its groups are the
    // title's, alive while its mixer runs.
    unsafe {
        let manager = std::ptr::read_volatile((base + MANAGER) as *const usize);
        if manager == 0 {
            return None;
        }
        let id = std::ptr::read_volatile((base + PAD_HAPTICS_ID) as *const u16);
        let count = std::ptr::read_volatile((manager + GROUP_COUNT) as *const u32);
        let groups = std::ptr::read_volatile((manager + GROUPS) as *const usize);
        (id != 0xffff && u32::from(id) < count && groups != 0)
            .then(|| groups + usize::from(id) * GROUP_SIZE)
    }
}

/// In front of the mixer's per-group output step, invoked through ButterCream's
/// 256-bit YMM-safe `callhook::hook_entry` thunk (`vmovdqu ymm0..ymm5` preserved).
#[cfg(windows)]
unsafe extern "C" fn output_step_before(regs: *mut larp_loader::callhook::Regs) {
    let base = IMAGE.load(Ordering::Relaxed);
    // SAFETY: `rcx` holds the `group` pointer at entry to `OUTPUT_STEP`.
    unsafe {
        let group = (*regs).rcx as usize;
        if pad_haptics_group(base) == Some(group) {
            let feedback = super::Feedback::current();
            if feedback.enabled() {
                take(group, feedback);
            }
        }
    }
}

/// Copies the group's frame into the ring.
///
/// # Safety
/// `group` is the title's `PadHaptics` group, during its output step.
unsafe fn take(group: usize, feedback: super::Feedback) {
    // SAFETY: fields of the title's group; its buffers hold FRAME floats each.
    unsafe {
        let channels = std::ptr::read_volatile((group + GROUP_CHANNELS) as *const u32) as usize;
        let buffers = (group + GROUP_BUFFERS) as *const *const f32;
        if LOG.load(Ordering::Relaxed) && !DESCRIBED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                group = format_args!("{group:#x}"),
                channels,
                output = format_args!(
                    "{:#x}",
                    std::ptr::read_volatile((group + GROUP_OUTPUT) as *const usize)
                ),
                sends = std::ptr::read_volatile((group + GROUP_SENDS) as *const u32),
                "haptics: first PadHaptics frame"
            );
        }
        if channels == 0 {
            return;
        }
        let left = *buffers;
        let right = if channels >= 2 { *buffers.add(1) } else { left };
        if left.is_null() || right.is_null() {
            return;
        }
        let capture = Capture::current();
        let bt = super::bt_haptics::feeding();
        if capture.is_none() && !bt {
            return;
        }
        if !feedback.allows() {
            return;
        }
        let left = std::slice::from_raw_parts(left, FRAME);
        let right = std::slice::from_raw_parts(right, FRAME);
        if let Some(capture) = capture {
            capture.try_push(left, right);
        }
        if bt {
            super::bt_haptics::feed(left, right);
        }
    }
}

/// Puts the hook in front of the mixer's output step and starts the player,
/// when enabled (on by default when a PlayStation controller is detected;
/// `LARP_DS_HAPTICS=0` disables it).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and nothing of it runs yet.
#[cfg(windows)]
pub(super) unsafe fn apply_asked(base: usize, size: usize) {
    let enabled = match std::env::var("LARP_DS_HAPTICS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => super::playstation::present(),
    };
    if !enabled {
        return;
    }
    let on = |name: &str| std::env::var_os(name).is_some_and(|v| v == "1");
    LOG.store(on("LARP_HAPTICS_LOG"), Ordering::Relaxed);
    if OUTPUT_STEP + OUTPUT_PROLOGUE.len() > size {
        return;
    }
    let at = base + OUTPUT_STEP;
    *lock() = Some(Ring::new(RING));
    GAIN.store(gain_from_env().to_bits(), Ordering::Relaxed);
    IMAGE.store(base, Ordering::Relaxed);
    // SAFETY: `at` is the mixer's per-group output step inside the mapped image before title code runs.
    // Uses ButterCream's 256-bit YMM-safe `callhook::hook_entry` (W^X, instruction-cache flushed).
    if let Err(e) = unsafe { larp_loader::callhook::hook_entry(at, &OUTPUT_PROLOGUE, output_step_before) } {
        *lock() = None;
        tracing::warn!(error = %e, "haptics: not hooked, the mixer's output step is not the expected code (another build?)");
        return;
    }
    {
        let mut started = player_started();
        if let Err(e) = std::thread::Builder::new()
            .name("larp-haptics".into())
            .spawn(|| {
                let _exit = PlayerExit;
                player::run();
            })
        {
            tracing::warn!(error = %e, "haptics: the player thread did not start");
            return;
        }
        *started = true;
    }
    super::bt_haptics::start();
    tracing::info!(
        gain_db = format_args!(
            "{:.1}",
            20.0 * f32::from_bits(GAIN.load(Ordering::Relaxed)).log10()
        ),
        log = LOG.load(Ordering::Relaxed),
        "haptics: the PadHaptics submix goes to the DualSense's actuators (YMM-safe, LARP_DS_HAPTICS, LARP_HAPTICS_GAIN_DB, LARP_HAPTICS_LOG)"
    );
}

/// Plays the ring on the controller's audio endpoint.
#[cfg(windows)]
mod player {
    use super::{
        BACKLOG, FRAME, GAIN, LOG, RATE, Resampler, RumbleSynth, STREAMING, interleave, lock,
        rumble_levels, rumble_mix_from_env,
    };
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    struct StreamingGuard;
    impl StreamingGuard {
        fn enter() -> Self {
            let _started = super::player_started();
            if !super::STOPPING.load(Ordering::Acquire) {
                STREAMING.store(true, Ordering::Release);
                super::set_capture(true);
            }
            Self
        }
    }
    impl Drop for StreamingGuard {
        fn drop(&mut self) {
            let _started = super::player_started();
            STREAMING.store(false, Ordering::Release);
            super::set_capture(false);
        }
    }

    use windows::Win32::Foundation::PROPERTYKEY;
    use windows::Win32::Media::Audio::{
        AUDCLNT_SHAREMODE_SHARED, DEVICE_STATE_ACTIVE, IAudioClient, IAudioRenderClient, IMMDevice,
        IMMDeviceEnumerator, MMDeviceEnumerator, eRender,
    };
    use windows::Win32::System::Com::StructuredStorage::PropVariantClear;
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        STGM_READ,
    };
    use windows::Win32::System::Variant::VT_LPWSTR;
    use windows::core::GUID;

    /// `PKEY_Device_FriendlyName`.
    const FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
        fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
        pid: 14,
    };
    /// `PKEY_Device_InstanceId` (matches Windows PnP USB hardware device ID).
    const INSTANCE_ID: PROPERTYKEY = PROPERTYKEY {
        fmtid: GUID::from_u128(0x78c34fc8_104a_4aca_9ea4_524d52996e57),
        pid: 256,
    };
    /// `PKEY_Device_ContainerId` (links HID & USB audio child functions of the same physical pad).
    const CONTAINER_ID: PROPERTYKEY = PROPERTYKEY {
        fmtid: GUID::from_u128(0x8c7ed206_3f8a_4827_b3ab_ae9e1faefc6c),
        pid: 2,
    };
    /// Buffer asked of WASAPI and how full we keep it (100 ns units / frames).
    const BUFFER_HNS: i64 = 400_000;
    const TARGET_FRAMES: u32 = RATE / 1000 * 25;
    /// `WAVE_FORMAT_IEEE_FLOAT` and `WAVE_FORMAT_EXTENSIBLE`.
    const FLOAT_TAG: u16 = 3;
    const EXTENSIBLE_TAG: u16 = 0xfffe;
    /// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT`.
    const FLOAT_SUBTYPE: GUID = GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);

    pub fn run() {
        // SAFETY: COM on this thread of ours.
        if let Err(e) = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok() {
            tracing::warn!(error = %e, "haptics: no COM; not played");
            return;
        }
        let mut announced = false;
        let mut ambiguous_announced = false;
        let mut since = Instant::now();
        while !super::STOPPING.load(Ordering::Acquire) {
            let seen = super::super::hidwatch::changes();
            let usb_ids = connected_usb_dualsense_ids(
                super::super::hidwatch::paths(Duration::from_secs(1)).iter().map(|p| String::from_utf16_lossy(p)),
            );
            if usb_ids.len() > 1 {
                if !ambiguous_announced {
                    tracing::warn!(
                        count = usb_ids.len(),
                        "haptics: ambiguous multiple wired DualSense pads connected; failing closed to main WASAPI output"
                    );
                    ambiguous_announced = true;
                }
            } else if usb_ids.len() == 1 {
                ambiguous_announced = false;
                let bound_hw_id = &usb_ids[0];
                // SAFETY: COM calls with parameters built here.
                match unsafe { find(bound_hw_id) } {
                    Ok(Some((device, name, endpoint_id))) => {
                        announced = false;
                        tracing::info!(
                            name,
                            endpoint_id,
                            hw_id = bound_hw_id,
                            route = ?speaker_route_from_env(),
                            "haptics: bound DualSense USB audio endpoint by hardware device ID"
                        );
                        // SAFETY: as above.
                        if let Err(e) = unsafe { play(&device, &name) } {
                            tracing::warn!(error = %e, "haptics: playback stopped; looking for the controller again");
                        }
                        since = Instant::now();
                    }
                    Ok(None) if !announced => {
                        tracing::warn!(
                            hw_id = bound_hw_id,
                            "haptics: no hardware-ID-verified 4-channel DualSense audio endpoint; failing closed to main WASAPI output"
                        );
                        announced = true;
                    }
                    Ok(None) => {}
                    Err(e) => tracing::warn!(error = %e, "haptics: could not list audio endpoints"),
                }
            } else {
                ambiguous_announced = false;
            }
            if let Some(ring) = lock().as_mut() {
                ring.clear();
            }
            if super::super::hidwatch::wait(
                seen,
                super::super::hidwatch::pace(Duration::from_secs(3), since.elapsed()),
            ) {
                since = Instant::now();
            }
        }
    }

    /// Speaker output routing mode (`LARP_DS_SPEAKER_ROUTE`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum SpeakerRoute {
        ControllerOnly,
        Both,
        MainOnly,
    }

    pub(super) fn parse_speaker_route(raw: Option<&str>) -> SpeakerRoute {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("controller" | "controller_only" | "pad" | "pad_only") => SpeakerRoute::ControllerOnly,
            Some("main" | "main_only" | "tv" | "off" | "0") => SpeakerRoute::MainOnly,
            _ => SpeakerRoute::Both,
        }
    }

    fn speaker_route_from_env() -> SpeakerRoute {
        parse_speaker_route(std::env::var("LARP_DS_SPEAKER_ROUTE").ok().as_deref())
    }

    /// Extracts a normalized physical USB DualSense hardware identity from a HID
    /// device interface path (stripping per-interface MI/collection suffixes so
    /// multiple interfaces of the same physical pad collapse to 1 unique ID).
    pub(super) fn usb_dualsense_hw_id(path: &str) -> Option<String> {
        let lower = path.to_ascii_lowercase();
        if lower.contains("{00001124-")
            || super::super::playstation::in_path(&lower)
                != Some(super::super::playstation::Sony::DualSense)
        {
            return None;
        }
        // Typical Windows HID path: `\\?\hid#vid_054c&pid_0ce6&mi_03#8&abc123&0&0000#{...}`.
        let parts: Vec<&str> = lower.split('#').collect();
        let vid_pid = parts.get(1).copied().unwrap_or(&lower);
        let base_vid_pid = vid_pid
            .split("&mi_")
            .next()
            .unwrap_or(vid_pid);
        let instance = parts
            .get(2)
            .copied()
            .map(|inst| inst.rsplit_once('&').map_or(inst, |(stem, _)| stem))
            .unwrap_or("");
        if instance.is_empty() {
            Some(base_vid_pid.to_owned())
        } else {
            Some(format!("{base_vid_pid}#{instance}"))
        }
    }

    /// Collects deduplicated physical USB DualSense hardware IDs across all HID paths.
    pub(super) fn connected_usb_dualsense_ids<I, S>(paths: I) -> Vec<String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut ids = Vec::new();
        for p in paths {
            if let Some(id) = usb_dualsense_hw_id(p.as_ref())
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        ids
    }

    /// Metadata extracted for strict hardware-ID audio endpoint binding (`W19A-4`).
    #[derive(Clone, Debug)]
    pub(super) struct EndpointCandidate {
        pub(super) name: String,
        pub(super) endpoint_id: String,
        pub(super) instance_id: String,
    }

    /// Returns true if an audio endpoint's PnP `instance_id` or `endpoint_id`
    /// identifies a genuine Sony USB DualSense / DualSense Edge audio function.
    pub(super) fn is_verified_dualsense_hw_id(instance_id: &str, endpoint_id: &str, expected_hw_id: &str) -> bool {
        if endpoint_id.is_empty() || expected_hw_id.is_empty() {
            return false;
        }
        let inst = instance_id.to_ascii_lowercase();
        let expected_vid_pid = expected_hw_id
            .split('#')
            .next()
            .unwrap_or(expected_hw_id)
            .to_ascii_lowercase();
        if inst.is_empty() {
            return false;
        }
        inst.contains("vid_054c")
            && (inst.contains("pid_0ce6") || inst.contains("pid_0df2"))
            && inst.contains(&expected_vid_pid)
    }

    /// Whether an endpoint name is the controller's.
    pub(super) fn is_dualsense(name: &str) -> bool {
        name.contains("DualSense") || name.contains("Wireless Controller")
    }

    /// Strict hardware-ID-bound endpoint selection (`W19A-4` fail-closed):
    /// accepts a candidate ONLY when `usb_pad_count == 1`, its PnP hardware ID
    /// matches the live wired DualSense (`VID_054C` `PID_0CE6`/`0DF2`), it has a
    /// non-empty unique `endpoint_id`, and probing returns exactly 4 channels.
    pub(super) fn select_bound_endpoint<D, E, I, F>(
        usb_pad_count: usize,
        expected_hw_id: &str,
        candidates: I,
        mut probe_channels: F,
    ) -> Option<(D, EndpointCandidate)>
    where
        I: IntoIterator<Item = (D, EndpointCandidate)>,
        F: FnMut(&D, &EndpointCandidate) -> Result<u16, E>,
        E: std::fmt::Display,
    {
        if usb_pad_count != 1 || expected_hw_id.is_empty() {
            return None;
        }
        let mut matched: Option<(D, EndpointCandidate)> = None;
        for (device, info) in candidates {
            if !is_dualsense(&info.name)
                || !is_verified_dualsense_hw_id(&info.instance_id, &info.endpoint_id, expected_hw_id)
            {
                continue;
            }
            match probe_channels(&device, &info) {
                Ok(4) => {
                    if matched.is_some() {
                        tracing::warn!(
                            hw_id = expected_hw_id,
                            "haptics: multiple 4-channel endpoints matched one DualSense hardware ID; failing closed"
                        );
                        return None;
                    }
                    matched = Some((device, info));
                }
                Ok(channels) => {
                    tracing::debug!(name = info.name, channels, "haptics: skipping non-4-channel controller endpoint");
                }
                Err(error) => {
                    tracing::debug!(name = info.name, %error, "haptics: skipping unavailable controller endpoint");
                }
            }
        }
        matched
    }

    /// Picks the first matching DualSense candidate whose probed channel count
    /// is 4, skipping non-DualSense endpoints and any candidate whose probe
    /// fails (e.g. a stale or asleep Bluetooth "Wireless Controller" endpoint).
    #[cfg(test)]
    pub(super) fn select_endpoint<D, E, I, F>(candidates: I, mut probe_channels: F) -> Option<(D, String)>
    where
        I: IntoIterator<Item = (D, String)>,
        F: FnMut(&D, &str) -> Result<u16, E>,
        E: std::fmt::Display,
    {
        for (device, name) in candidates {
            if !is_dualsense(&name) {
                continue;
            }
            match probe_channels(&device, &name) {
                Ok(4) => return Some((device, name)),
                Ok(channels) => {
                    tracing::debug!(name, channels, "haptics: skipping non-4-channel controller endpoint");
                }
                Err(error) => {
                    tracing::debug!(name, %error, "haptics: skipping unavailable controller endpoint");
                }
            }
        }
        None
    }

    /// The controller's endpoint: bound strictly by hardware device ID to one
    /// live wired DualSense with 4 channels (fail closed on unknown/ambiguous).
    unsafe fn find(expected_hw_id: &str) -> windows::core::Result<Option<(IMMDevice, String, String)>> {
        // SAFETY: COM calls with parameters built here; properties and mix
        // format are read, then freed.
        unsafe {
            let devices: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let list = devices.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)?;
            let count = list.GetCount()?;
            let mut candidates = Vec::with_capacity(count as usize);
            let read_str_prop = |store: &windows::Win32::UI::Shell::PropertiesSystem::IPropertyStore, key: &PROPERTYKEY| -> String {
                let Ok(mut value) = store.GetValue(key) else {
                    return String::new();
                };
                let inner = &value.Anonymous.Anonymous;
                let s = if inner.vt == VT_LPWSTR && !inner.Anonymous.pwszVal.is_null() {
                    inner.Anonymous.pwszVal.to_string().unwrap_or_default()
                } else {
                    String::new()
                };
                let _ = PropVariantClear(&mut value);
                s
            };
            for i in 0..count {
                let Ok(device) = list.Item(i) else {
                    continue;
                };
                let Ok(id_pwstr) = device.GetId() else {
                    continue;
                };
                let endpoint_id = id_pwstr.to_string().unwrap_or_default();
                CoTaskMemFree(Some(id_pwstr.as_ptr() as *const _));
                let Ok(store) = device.OpenPropertyStore(STGM_READ) else {
                    continue;
                };
                let name = read_str_prop(&store, &FRIENDLY_NAME);
                let mut instance_id = read_str_prop(&store, &INSTANCE_ID);
                if instance_id.is_empty() {
                    instance_id = read_str_prop(&store, &CONTAINER_ID);
                }
                candidates.push((
                    device,
                    EndpointCandidate {
                        name,
                        endpoint_id,
                        instance_id,
                    },
                ));
            }
            Ok(select_bound_endpoint(1, expected_hw_id, candidates, |device, _| {
                let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
                let format = client.GetMixFormat()?;
                if format.is_null() {
                    return Ok(0);
                }
                let channels = (*format).nChannels;
                CoTaskMemFree(Some(format as *const _));
                Ok::<u16, windows::core::Error>(channels)
            })
            .map(|(device, info)| (device, info.name, info.endpoint_id)))
        }
    }

    unsafe fn play(device: &IMMDevice, name: &str) -> windows::core::Result<()> {
        // SAFETY: COM calls with parameters built here; the render buffer is
        // written only between `GetBuffer` and `ReleaseBuffer`.
        unsafe {
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
            let format = client.GetMixFormat()?;
            if format.is_null() {
                tracing::warn!(name, "haptics: controller returned null mix format; retrying");
                return Ok(());
            }
            let f = *format;
            let float = f.wFormatTag == FLOAT_TAG
                || (f.wFormatTag == EXTENSIBLE_TAG && f.cbSize >= 22 && {
                    // WAVEFORMATEXTENSIBLE: SubFormat after the 18-byte header and 6 more bytes.
                    let sub = (format as *const u8)
                        .add(24)
                        .cast::<GUID>()
                        .read_unaligned();
                    sub == FLOAT_SUBTYPE
                });
            let channels = usize::from(f.nChannels);
            let rate = f.nSamplesPerSec;
            let bits = f.wBitsPerSample;
            let result =
                client.Initialize(AUDCLNT_SHAREMODE_SHARED, 0, BUFFER_HNS, 0, format, None);
            CoTaskMemFree(Some(format as *const _));
            result?;
            if !(float && bits == 32 || !float && bits == 16) {
                tracing::warn!(
                    bits,
                    float,
                    "haptics: the controller's mix format is not 32-bit float or 16-bit; not played"
                );
                return Ok(());
            }
            if rate != RATE {
                tracing::info!(
                    rate,
                    "haptics: controller mix rate differs from 48 kHz; linear resampling active"
                );
            }
            let size = client.GetBufferSize()?;
            let render: IAudioRenderClient = client.GetService()?;
            client.Start()?;
            let _streaming = StreamingGuard::enter();
            let mix = rumble_mix_from_env();
            tracing::info!(
                name,
                channels,
                rate,
                bits,
                buffer = size,
                rumble_mix = mix,
                "haptics: playing on the controller's channels 3 and 4"
            );
            let target = (rate / 1000 * 25).max(TARGET_FRAMES.min(size)).min(size);
            let in_cap = ((size as u64 * u64::from(RATE) / u64::from(rate.max(1))) as usize + 16)
                .max(size as usize);
            let mut frames = vec![[0f32; 2]; in_cap];
            let mut resampled = vec![[0f32; 2]; size as usize];
            let mut mixed = vec![0f32; size as usize * channels];
            let mut synth = RumbleSynth::new();
            let mut resampler = Resampler::new(rate);
            let mut logged = Instant::now();
            let (mut played, mut starved) = (0u64, 0u64);
            loop {
                std::thread::sleep(Duration::from_millis(3));
                let padding = client.GetCurrentPadding()?;
                if padding >= target {
                    continue;
                }
                let want_out = (target - padding) as usize;
                let want_in = if rate == RATE {
                    want_out
                } else {
                    ((want_out as f64 * f64::from(RATE) / f64::from(rate)).ceil() as usize)
                        .min(frames.len())
                };
                let (mut got, stats) = {
                    let mut guard = lock();
                    let Some(ring) = guard.as_mut() else {
                        return Ok(());
                    };
                    ring.trim(BACKLOG);
                    let got = ring.pop_into(&mut frames[..want_in]);
                    let stats = (ring.frames, ring.dropped, ring.peak);
                    if LOG.load(Ordering::Relaxed) && logged.elapsed() >= Duration::from_secs(5) {
                        ring.frames = 0;
                        ring.dropped = 0;
                        ring.peak = 0.0;
                    }
                    (got, stats)
                };
                let (low, high) = rumble_levels();
                let gain = f32::from_bits(GAIN.load(Ordering::Relaxed));
                if got == 0 && synth.is_active(low, high, mix) {
                    let synth_n = want_in.min(FRAME);
                    frames[..synth_n].fill([0.0, 0.0]);
                    got = synth_n;
                }
                if got > 0 {
                    for f in &mut frames[..got] {
                        *f = synth.process_frame(*f, gain, low, high, mix);
                    }
                    let (to_write, out_frames) = if rate == RATE {
                        let n = got.min(want_out);
                        (&frames[..n], n)
                    } else {
                        let n = resampler.process(&frames[..got], &mut resampled[..want_out]);
                        (&resampled[..n], n)
                    };
                    if out_frames > 0 {
                        let data = render.GetBuffer(out_frames as u32)?;
                        let out = &mut mixed[..out_frames * channels];
                        interleave(to_write, 1.0, channels, out);
                        if float {
                            std::ptr::copy_nonoverlapping(
                                out.as_ptr(),
                                data.cast::<f32>(),
                                out.len(),
                            );
                        } else {
                            let data =
                                std::slice::from_raw_parts_mut(data.cast::<i16>(), out.len());
                            for (d, &s) in data.iter_mut().zip(out.iter()) {
                                *d = (s * 32767.0) as i16;
                            }
                        }
                        render.ReleaseBuffer(out_frames as u32, 0)?;
                        played += out_frames as u64;
                    }
                } else if padding == 0 {
                    starved += 1;
                }
                if LOG.load(Ordering::Relaxed) && logged.elapsed() >= Duration::from_secs(5) {
                    let secs = logged.elapsed().as_secs_f32();
                    tracing::info!(
                        mixer_frames_per_s = stats.0 as f32 / secs,
                        dropped = stats.1,
                        peak_db = 20.0 * stats.2.max(1e-9).log10(),
                        played_per_s = played as f32 / secs,
                        starved,
                        "haptics: levels"
                    );
                    logged = Instant::now();
                    played = 0;
                    starved = 0;
                }
            }
        }
    }
}

/// Hooks the mixer when `LARP_DS_HAPTICS` is on (default on when a PlayStation
/// controller is detected; `0` disables), once, in the main image.
#[cfg(windows)]
pub(super) fn install() {
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    let Some(base) = crate::runtime::main_image() else {
        return;
    };
    // SAFETY: called while the HLE modules are set up, before the title runs.
    unsafe { apply_asked(base, crate::runtime::image_size(base)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_keeps_order_and_drops_oldest() {
        let mut r = Ring::new(4);
        r.push(&[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]);
        r.push(&[4.0, 5.0], &[-4.0, -5.0]);
        assert_eq!(r.dropped, 1);
        assert_eq!(r.frames, 2);
        assert_eq!(r.peak, 5.0);
        let mut out = [[0.0; 2]; 8];
        assert_eq!(r.pop_into(&mut out), 4);
        assert_eq!(
            out[..4],
            [[2.0, -2.0], [3.0, -3.0], [4.0, -4.0], [5.0, -5.0]]
        );
        assert_eq!(r.pop_into(&mut out), 0);
        r.push(&[1.0, 2.0, 3.0], &[0.0; 3]);
        r.trim(1);
        assert_eq!(r.pop_into(&mut out), 1);
        assert_eq!(out[0], [3.0, 0.0]);
    }

    #[test]
    fn ring_push_crosses_the_wrap_in_runs_without_losing_order() {
        let mut r = Ring::new(4);
        r.push(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]);
        r.push(&[4.0, 5.0, 6.0], &[4.0, 5.0, 6.0]);
        assert_eq!(r.dropped, 2);
        assert_eq!(r.peak, 6.0);
        let mut out = [[0.0; 2]; 4];
        assert_eq!(r.pop_into(&mut out), 4);
        assert_eq!(out, [[3.0, 3.0], [4.0, 4.0], [5.0, 5.0], [6.0, 6.0]]);
    }

    #[test]
    fn ring_pop_spans_the_wrap_in_two_copies() {
        let mut r = Ring::new(4);
        r.push(&[1.0, 2.0, 3.0, 4.0], &[0.0; 4]);
        let mut out = [[0.0; 2]; 8];
        assert_eq!(r.pop_into(&mut out[..3]), 3);
        r.push(&[5.0, 6.0], &[0.0; 2]);
        assert_eq!(r.pop_into(&mut out), 3);
        assert_eq!(out[..3], [[4.0, 0.0], [5.0, 0.0], [6.0, 0.0]]);
    }

    #[test]
    fn ring_push_takes_the_shorter_side_and_counts_one_frame() {
        let mut r = Ring::new(4);
        r.push(&[1.0, 2.0, 3.0], &[1.0, 2.0]);
        assert_eq!(r.frames, 1);
        let mut out = [[0.0; 2]; 4];
        assert_eq!(r.pop_into(&mut out), 2);
        assert_eq!(out[..2], [[1.0, 1.0], [2.0, 2.0]]);
    }

    #[test]
    fn ring_push_and_pop_match_the_per_sample_model_across_wraps() {
        struct Model {
            data: Vec<[f32; 2]>,
            start: usize,
            len: usize,
            dropped: u64,
            peak: f32,
        }
        impl Model {
            fn push(&mut self, left: &[f32], right: &[f32]) {
                let cap = self.data.len();
                for (&l, &r) in left.iter().zip(right) {
                    if self.len == cap {
                        self.start = (self.start + 1) % cap;
                        self.len -= 1;
                        self.dropped += 1;
                    }
                    self.data[(self.start + self.len) % cap] = [l, r];
                    self.len += 1;
                    self.peak = self.peak.max(l.abs()).max(r.abs());
                }
            }
            pub(super) fn pop_into(&mut self, out: &mut [[f32; 2]]) -> usize {
                let n = out.len().min(self.len);
                let cap = self.data.len();
                for (i, o) in out[..n].iter_mut().enumerate() {
                    *o = self.data[(self.start + i) % cap];
                }
                self.start = (self.start + n) % cap;
                self.len -= n;
                n
            }
        }
        let cap = 7;
        let mut ring = Ring::new(cap);
        let mut model = Model { data: vec![[0.0; 2]; cap], start: 0, len: 0, dropped: 0, peak: 0.0 };
        let mut state = 0x1234_5678u32;
        let next = |state: &mut u32| {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*state >> 16) as usize
        };
        let mut sample = 0.0f32;
        for _ in 0..300 {
            match next(&mut state) % 3 {
                0 => {
                    let n = next(&mut state) % 10;
                    let (left, right): (Vec<f32>, Vec<f32>) = (0..n)
                        .map(|_| {
                            sample += 1.0;
                            (sample, -sample)
                        })
                        .unzip();
                    ring.push(&left, &right);
                    model.push(&left, &right);
                }
                1 => {
                    let mut a = [[0.0; 2]; 8];
                    let mut b = [[0.0; 2]; 8];
                    let n = next(&mut state) % 8;
                    let got_ring = ring.pop_into(&mut a[..n]);
                    let got_model = model.pop_into(&mut b[..n]);
                    assert_eq!(got_ring, got_model);
                    assert_eq!(a[..got_ring], b[..got_model]);
                    ring.push(
                        &a[..got_ring].iter().map(|f| f[0]).collect::<Vec<_>>(),
                        &a[..got_ring].iter().map(|f| f[1]).collect::<Vec<_>>(),
                    );
                    model.push(
                        &b[..got_model].iter().map(|f| f[0]).collect::<Vec<_>>(),
                        &b[..got_model].iter().map(|f| f[1]).collect::<Vec<_>>(),
                    );
                }
                _ => {
                    let max = next(&mut state) % cap;
                    ring.trim(max);
                    if model.len > max {
                        let extra = model.len - max;
                        model.start = (model.start + extra) % cap;
                        model.len = max;
                        model.dropped += extra as u64;
                    }
                }
            }
            assert_eq!(ring.len, model.len);
            assert_eq!(ring.start, model.start);
            assert_eq!(ring.dropped, model.dropped);
            assert_eq!(ring.peak, model.peak);
        }
    }

    #[test]
    fn interleaves_on_channels_3_and_4() {
        let mut out = [9.0f32; 8];
        interleave(&[[0.1, -0.2], [0.5, 0.9]], 2.0, 4, &mut out);
        assert_eq!(out, [0.0, 0.0, 0.2, -0.4, 0.0, 0.0, 1.0, 1.0]);
        // Fewer than 4 channels: nothing is played.
        let mut out = [9.0f32; 4];
        interleave(&[[0.1, 0.2], [0.3, 0.4]], 1.0, 2, &mut out);
        assert_eq!(out, [0.0; 4]);
    }

    #[cfg(windows)]
    #[test]
    fn endpoint_names() {
        assert!(player::is_dualsense(
            "Speakers (DualSense Wireless Controller)"
        ));
        assert!(player::is_dualsense("Speakers (Wireless Controller)"));
        assert!(!player::is_dualsense("Speakers (Realtek(R) Audio)"));
    }

    #[cfg(windows)]
    #[test]
    fn hardware_id_binding_fails_closed_on_unknown_or_ambiguous_dualsense() {
        use player::{
            EndpointCandidate, SpeakerRoute, connected_usb_dualsense_ids, parse_speaker_route,
            select_bound_endpoint,
        };
        assert_eq!(parse_speaker_route(None), SpeakerRoute::Both);
        assert_eq!(parse_speaker_route(Some("controller_only")), SpeakerRoute::ControllerOnly);
        assert_eq!(parse_speaker_route(Some("main_only")), SpeakerRoute::MainOnly);

        let pad1_if0 = r"\\?\hid#vid_054c&pid_0ce6&mi_03#8&1111aaaa&0&0000#{4d1e55b2}";
        let pad1_if1 = r"\\?\hid#vid_054c&pid_0ce6&mi_03#8&1111aaaa&0&0001#{4d1e55b2}";
        let pad2 = r"\\?\hid#vid_054c&pid_0df2&mi_03#8&2222bbbb&0&0000#{4d1e55b2}";
        let bt_pad = r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6#9&abc";

        // Same physical USB pad across multiple HID interfaces deduplicates to 1.
        let one = connected_usb_dualsense_ids([pad1_if0, pad1_if1, bt_pad]);
        assert_eq!(one.len(), 1);
        // Two wired DualSense pads produce 2 distinct hardware IDs -> ambiguous.
        let two = connected_usb_dualsense_ids([pad1_if0, pad2]);
        assert_eq!(two.len(), 2);

        let good_cand = (
            1u32,
            EndpointCandidate {
                name: "Speakers (DualSense Wireless Controller)".into(),
                endpoint_id: "{0.0.0.00000000}.{pad-1}".into(),
                instance_id: r"USB\VID_054C&PID_0CE6&MI_00\7&1111AAAA&0&0000".into(),
            },
        );
        let unknown_cand = (
            2u32,
            EndpointCandidate {
                name: "Speakers (DualSense Wireless Controller)".into(),
                endpoint_id: "{0.0.0.00000000}.{spoof}".into(),
                instance_id: r"BTHENUM\VID_9999&PID_0001\0".into(),
            },
        );
        // Valid single pad binds cleanly.
        assert_eq!(
            select_bound_endpoint(1, &one[0], [unknown_cand.clone(), good_cand.clone()], |_, _| Ok::<u16, &str>(4))
                .map(|(d, _)| d),
            Some(1)
        );
        // Unknown device fails closed.
        assert!(
            select_bound_endpoint(1, &one[0], [unknown_cand], |_, _| Ok::<u16, &str>(4)).is_none()
        );
        // Two wired pads (ambiguous) fail closed to main WASAPI output.
        assert!(
            select_bound_endpoint(2, &one[0], [good_cand.clone()], |_, _| Ok::<u16, &str>(4)).is_none()
        );
        // Two 4-ch endpoints matching one ID fail closed.
        let dup_cand = (3u32, good_cand.1.clone());
        assert!(
            select_bound_endpoint(1, &one[0], [good_cand, dup_cand], |_, _| Ok::<u16, &str>(4)).is_none()
        );
    }
}
