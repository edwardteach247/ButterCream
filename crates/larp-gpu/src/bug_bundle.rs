//! Diagnostic bug bundle (`F12`, `Ctrl+F12` alias, or F10 Quick button; refused in bench runs;
//! `57-larp-more-better`, `W9E+-1`): captures a short consecutive frame burst (`f00..fN`,
//! default 4 frames; `screenshot.png` capped at 1920 px wide + uniform compact `burst/fNN.png`,
//! tone-mapped for HDR10/scRGB via [`crate::capture`] with dedicated `ID3D12Fence` waits),
//! player/camera/clock/weather/perf metadata (`metadata.json` + ready-to-paste `visual.txt` row),
//! always-on last-5-min log & 1 Hz perf rings, tails of active log files, settings/configs,
//! newest committed save (privacy-gated), and spawn-spot files, scrubs user/host PII, and writes
//! a non-overwriting atomic ZIP archive (`<= 24 MiB`) to `bug-reports/bug-repro-<UTC>[-N].zip`
//! on a dedicated worker thread.
//!
//! Present only records a readback copy when [`ARM.wants()`] is non-zero and
//! hands the readback buffer + graphics-queue fence to [`take_frame`]. If no frame
//! arrives within `60` presents or [`WATCHDOG`] (`5 s`), `screenshot_unavailable.txt`
//! is stored in place of `screenshot.png`.

use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, ID3D12Fence, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

/// Default cooldown between consecutive bug bundles (seconds).
pub const COOLDOWN_S: f64 = 3.0;
/// Default output directory name beside the install root.
pub const FOLDER: &str = "bug-reports";
/// Maximum wall time to wait for the first presented frame before saving without it.
pub const WATCHDOG: Duration = Duration::from_secs(5);

const MAX_ZIP: usize = 24 << 20;
const SUMMARY_ROOM: usize = 256 << 10;
const MARKER_ROOM: usize = 4 << 10;
const MAX_LOG: u64 = 2 << 20;
const RECENT_LOG_AGE: Duration = Duration::from_secs(300);
const RECENT_LOG_MAX: usize = 1 << 20;
const MAX_CONFIG: u64 = 1 << 20;
const MAX_SAVE: u64 = 8 << 20;
const COMPANION: u64 = 128 << 10;
const MAX_SPAWN: u64 = 512 << 10;
const SHOT_WIDTH: u32 = 1920;
const BURST_WIDTH: u32 = 1000;
const BURST_FRAMES_DEFAULT: u32 = 4;
const BURST_FRAMES_MAX: u32 = 8;
const BURST_INTER_FRAME_WAIT: Duration = Duration::from_millis(750);
const FENCE_WAIT: Duration = Duration::from_secs(3);
const PRESENTS: u32 = 60;
const LATE_FRAME: Duration = Duration::from_secs(1);
const SAVE_USER: &str = "0009000000000001";
const GENERIC_NAMES: [&str; 13] = [
    "user", "admin", "root", "test", "game", "play", "larp", "guest", "owner", "home", "data",
    "logs", "temp",
];
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;

/// User-facing status emitted once a bug bundle finishes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BundleNotice {
    Saved {
        file: String,
        default_dir: bool,
        with_screenshot: bool,
    },
    Failed(String),
}

/// Cooldown + bench-mode admission gate.
pub struct Gate {
    last_at: Option<f64>,
}

impl Gate {
    pub const fn new() -> Self {
        Self { last_at: None }
    }

    pub fn admit(&mut self, now_s: f64, bench: bool, busy: bool) -> bool {
        if bench || busy {
            return false;
        }
        if let Some(prev) = self.last_at
            && now_s >= prev
            && (now_s - prev) < COOLDOWN_S
        {
            return false;
        }
        self.last_at = Some(now_s);
        true
    }
}

impl Default for Gate {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) static ARM: Arm = Arm::new();
static BUSY: AtomicBool = AtomicBool::new(false);
static BENCH: AtomicBool = AtomicBool::new(false);
static GATE: Mutex<Gate> = Mutex::new(Gate::new());
static NOTICE: Mutex<Option<BundleNotice>> = Mutex::new(None);
static SETTINGS_FILE: Mutex<Option<PathBuf>> = Mutex::new(None);
static GPU: Mutex<Option<String>> = Mutex::new(None);
static COMMIT: OnceLock<&'static str> = OnceLock::new();
static SAVE_GUARD: OnceLock<fn(&mut dyn FnMut())> = OnceLock::new();
static SUMMARY_LINES: OnceLock<fn() -> Vec<String>> = OnceLock::new();
static START_TIME: OnceLock<Instant> = OnceLock::new();
static START_WALL: OnceLock<SystemTime> = OnceLock::new();

/// Grace window before process start so logs created right at launch stay eligible.
const STALE_LOG_GRACE: std::time::Duration = std::time::Duration::from_secs(60);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn elapsed_s() -> f64 {
    START_TIME.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn is_fresh_for_session(modified: SystemTime, session_start: Option<SystemTime>) -> bool {
    let Some(start) = session_start else {
        return true;
    };
    let cutoff = start.checked_sub(STALE_LOG_GRACE).unwrap_or(UNIX_EPOCH);
    modified >= cutoff
}

/// Marks this process as a benchmark run (disables bug-bundle capture).
pub fn set_bench_mode(bench: bool) {
    BENCH.store(bench, Release);
}

/// Registers an optional provider of extra human-readable settings/FPS lines for `summary.txt`.
pub fn set_summary_provider(provider: fn() -> Vec<String>) {
    let _ = SUMMARY_LINES.set(provider);
}

/// The title's settings file; saves live in the sibling `saves/` directory.
pub fn set_settings_file(path: PathBuf) {
    *lock(&SETTINGS_FILE) = Some(path);
}

/// Runs a closure while no save is being written so the newest save is read atomically.
pub fn set_save_guard(guard: fn(&mut dyn FnMut())) {
    let _ = SAVE_GUARD.set(guard);
}

/// The source commit this build was compiled from, for `summary.txt`.
pub fn set_commit(commit: &'static str) {
    let _ = START_WALL.set(SystemTime::now());
    let _ = COMMIT.set(commit);
}

/// Records the active GPU adapter name and VRAM size for `summary.txt`.
#[allow(dead_code)]
pub(crate) fn note_gpu(name: &str, vram_mb: usize) {
    *lock(&GPU) = Some(format!("{name} ({vram_mb} MB)"));
}

fn bench_env(vars: impl IntoIterator<Item = (String, String)>) -> bool {
    vars.into_iter().any(|(k, v)| {
        matches!(
            k.as_str(),
            "LARP_BENCH" | "LARP_BENCH_TOUR" | "LARP_TOUR" | "LARP_HEADLESS"
        ) && !v.trim().is_empty()
            && v.trim() != "0"
    })
}

fn admitted(
    gate: &mut Gate,
    t: f64,
    installed_bench: bool,
    vars: impl IntoIterator<Item = (String, String)>,
    busy: bool,
) -> bool {
    let bench = installed_bench || bench_env(vars);
    gate.admit(t, bench, busy)
}

/// Requests a bug bundle (`Ctrl+F12`). Returns `false` if refused (bench run,
/// already capturing, or within [`COOLDOWN_S`] seconds of the previous bundle).
#[cold]
#[inline(never)]
pub fn request() -> bool {
    let vars = std::env::vars_os()
        .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned()));
    let busy = BUSY.load(Acquire);
    if !admitted(&mut lock(&GATE), elapsed_s(), BENCH.load(Acquire), vars, busy) {
        tracing::info!(
            "bug bundle: not taken (a bench run, one being made, or within {COOLDOWN_S} s of the last)"
        );
        return false;
    }
    start()
}

/// Returns how the last bug bundle finished, once; `None` while still running.
pub fn take_notice() -> Option<BundleNotice> {
    lock(&NOTICE).take()
}

#[cold]
#[inline(never)]
fn burst_target_from_env() -> u32 {
    std::env::var("LARP_BUG_BUNDLE_BURST")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(BURST_FRAMES_DEFAULT, |n| n.clamp(1, BURST_FRAMES_MAX))
}

#[cold]
#[inline(never)]
fn start() -> bool {
    BUSY.store(true, Release);
    *lock(&NOTICE) = None;
    let burst_target = burst_target_from_env();
    // Capture live world/camera/weather/perf state immediately on trigger so coords match the player's press.
    let when = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let snap = capture_snapshot(when, burst_target);
    let (tx, rx) = sync_channel(BURST_FRAMES_MAX as usize + 1);
    let request = ARM.arm(tx, burst_target);
    let spawned = std::thread::Builder::new()
        .name("larp-bug-bundle".into())
        .spawn(move || {
            let notice = make(request, burst_target, snap, &rx);
            *lock(&NOTICE) = Some(notice);
            BUSY.store(false, Release);
        });
    if let Err(e) = spawned {
        ARM.disarm();
        BUSY.store(false, Release);
        tracing::warn!(error = %e, "bug bundle: not taken; no thread for it");
        return false;
    }
    tracing::info!(burst_target, "bug bundle: capturing");
    true
}

/// Signals a dedicated fence behind the submitted readback copy and hands the
/// frame to the waiting bundle thread so CPU `Map` never races GPU writes.
#[cold]
#[inline(never)]
#[allow(dead_code)]
pub(crate) fn take_frame(
    host: &crate::host::Host,
    request: u64,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    // SAFETY: plain D3D12 fence creation on the host device.
    let fence = match unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
        Ok(f) => f,
        Err(e) => {
            ARM.deliver_missing(request, format!("no readback fence ({e})"));
            return;
        }
    };
    if let Err(e) = host.signal_graphics(&fence, 1) {
        ARM.deliver_missing(request, format!("readback fence signal failed ({e})"));
        return;
    }
    ARM.deliver(request, footprint.Footprint.Format, || Shot::Frame {
        buffer: buffer.clone(),
        footprint: *footprint,
        fence,
    });
}

enum Shot {
    Frame {
        buffer: ID3D12Resource,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        fence: ID3D12Fence,
    },
    Missing(String),
}

/// Lock-free hot-path flag checked on present to trigger a multi-frame readback burst.
pub(crate) struct Arm {
    pub(crate) armed: AtomicBool,
    waited: AtomicU32,
    remaining: AtomicU32,
    requests: AtomicU64,
    shot: Mutex<Option<(u64, SyncSender<Shot>)>>,
}

impl Arm {
    const fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            waited: AtomicU32::new(0),
            remaining: AtomicU32::new(0),
            requests: AtomicU64::new(0),
            shot: Mutex::new(None),
        }
    }

    #[cold]
    #[inline(never)]
    fn arm(&self, tx: SyncSender<Shot>, burst_frames: u32) -> u64 {
        let count = burst_frames.clamp(1, BURST_FRAMES_MAX);
        let request = self.requests.fetch_add(1, Relaxed) + 1;
        let mut shot = lock(&self.shot);
        *shot = Some((request, tx));
        self.waited.store(0, Relaxed);
        self.remaining.store(count, Relaxed);
        self.armed.store(true, Release);
        request
    }

    #[cold]
    #[inline(never)]
    fn disarm(&self) {
        let mut shot = lock(&self.shot);
        self.armed.store(false, Release);
        self.remaining.store(0, Relaxed);
        shot.take();
    }

    /// Returns the active request ID if this present should read back a frame, or `0`.
    #[allow(dead_code)]
    pub(crate) fn wants(&self) -> u64 {
        if self.armed.load(Acquire) {
            self.counted()
        } else {
            0
        }
    }

    #[cold]
    #[inline(never)]
    fn deliver(&self, request: u64, format: DXGI_FORMAT, frame: impl FnOnce() -> Shot) {
        if crate::capture::can_read_format(format) {
            self.hand(request, frame, false);
        } else {
            self.hand(
                request,
                || Shot::Missing(format!("the frame's format ({}) is not one read", format.0)),
                true,
            );
        }
    }

    #[cold]
    #[inline(never)]
    fn deliver_missing(&self, request: u64, why: String) {
        self.hand(request, || Shot::Missing(why), true);
    }

    #[cold]
    #[inline(never)]
    fn counted(&self) -> u64 {
        let armed = lock(&self.shot);
        let Some(request) = armed.as_ref().map(|(r, _)| *r) else {
            return 0;
        };
        if self.waited.fetch_add(1, Relaxed) < PRESENTS {
            return request;
        }
        drop(armed);
        self.give_up(
            request,
            format!("no frame was read back in {PRESENTS} presents"),
        );
        0
    }

    #[cold]
    #[inline(never)]
    fn hand(&self, request: u64, shot: impl FnOnce() -> Shot, finish_now: bool) {
        let mut armed = lock(&self.shot);
        if armed.as_ref().is_none_or(|(r, _)| *r != request) {
            return;
        }
        let rem = self.remaining.load(Relaxed);
        let last = finish_now || rem <= 1;
        if last {
            self.armed.store(false, Release);
            self.remaining.store(0, Relaxed);
            if let Some((_, tx)) = armed.take() {
                drop(armed);
                let _ = tx.try_send(shot());
            }
        } else {
            self.remaining.store(rem - 1, Relaxed);
            let tx = armed.as_ref().map(|(_, tx)| tx.clone());
            drop(armed);
            if let Some(tx) = tx {
                let _ = tx.try_send(shot());
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn give_up(&self, request: u64, why: String) {
        self.hand(request, || Shot::Missing(why), true);
    }
}

struct BundleSnapshot {
    when: u64,
    burst_requested: u32,
    commit: &'static str,
    gpu: Option<String>,
    output: Option<(u32, u32)>,
    hdr: bool,
    world: Option<crate::overlay::perf::WorldTelemetry>,
    camera: Option<crate::overlay::perf::CameraPose>,
    weather: Option<crate::overlay::perf::WeatherTelemetry>,
    perf: crate::overlay::perf::ShotPerfStats,
    settings_lines: Vec<String>,
    visual_tour_line: Option<String>,
}

#[cold]
#[inline(never)]
fn capture_snapshot(when: u64, burst_requested: u32) -> BundleSnapshot {
    let world = crate::overlay::perf::world_telemetry();
    let camera = crate::overlay::perf::camera_pose();
    let weather = crate::overlay::perf::weather_telemetry();
    let perf = crate::overlay::perf::shot_perf_stats();
    let output = larp_core::NATIVE_OUTPUT
        .get()
        .copied()
        .or_else(|| (perf.output.0 > 0 && perf.output.1 > 0).then_some(perf.output));
    let hdr = crate::hdr::hdr_active();
    let visual_tour_line = build_visual_tour_line(when, world, camera, weather);
    let settings_lines = SUMMARY_LINES.get().map_or_else(Vec::new, |p| p());
    BundleSnapshot {
        when,
        burst_requested,
        commit: COMMIT.get().copied().unwrap_or("unknown"),
        gpu: lock(&GPU).clone(),
        output,
        hdr,
        world,
        camera,
        weather,
        perf,
        settings_lines,
        visual_tour_line,
    }
}

fn build_visual_tour_line(
    when: u64,
    world: Option<crate::overlay::perf::WorldTelemetry>,
    camera: Option<crate::overlay::perf::CameraPose>,
    weather: Option<crate::overlay::perf::WeatherTelemetry>,
) -> Option<String> {
    let pos = camera
        .map(|c| [c.x, c.y, c.z])
        .or_else(|| world.map(|w| [w.x, w.y, w.z]))?;
    let heading = camera
        .map(|c| c.yaw_deg)
        .or_else(|| world.map(|w| w.heading_deg))
        .unwrap_or(0.0);
    let pitch = camera.map_or(0.0, |c| c.pitch_deg);
    let fov = camera.map_or(58.0, |c| c.fov_deg.clamp(25.0, 120.0));
    let (hour, minute) = world.map_or((12, 0), |w| (w.hour, w.minute));
    let weather_hash = weather.and_then(|w| w.weather_hash).unwrap_or(0x36A8_3D84);
    let rain = weather.and_then(|w| w.rain).unwrap_or(0.0).clamp(0.0, 1.0);
    let (y, mo, d, h, mi, s) = utc(when);
    let id = format!("f12_{y:04}{mo:02}{d:02}_{h:02}{mi:02}{s:02}");
    let mut line = format!(
        "{id} | {:.3},{:.3},{:.3} | {:.1} | {hour:02}:{minute:02} | 0x{weather_hash:08X} | {rain:.2} | 1 | 0.0 | 0.0 | 4 | 4 | 6 | 0 | {fov:.1} | 0.0 | static",
        pos[0], pos[1], pos[2], heading.rem_euclid(360.0)
    );
    if pitch.abs() >= 0.05 {
        line.push_str(&format!(" | pitch:{pitch:.1}"));
    }
    line.push_str(" | exact_z | hide_player");
    Some(line)
}

#[cold]
#[inline(never)]
fn wait_for_shots(
    arm: &Arm,
    request: u64,
    rx: &Receiver<Shot>,
    target: u32,
    first_patience: Duration,
) -> Vec<Shot> {
    let mut out = Vec::with_capacity(target as usize);
    let first = match rx.recv_timeout(first_patience) {
        Ok(shot) => shot,
        Err(_) => {
            arm.give_up(
                request,
                format!("no frame was presented in {} s", first_patience.as_secs()),
            );
            rx.recv_timeout(LATE_FRAME)
                .unwrap_or_else(|_| Shot::Missing("no frame was presented".into()))
        }
    };
    let failed_first = matches!(first, Shot::Missing(_));
    out.push(first);
    if failed_first {
        return out;
    }
    while (out.len() as u32) < target {
        match rx.recv_timeout(BURST_INTER_FRAME_WAIT) {
            Ok(shot) => {
                let stop = matches!(shot, Shot::Missing(_));
                if !stop {
                    out.push(shot);
                } else {
                    break;
                }
            }
            Err(_) => {
                arm.disarm();
                break;
            }
        }
    }
    out
}

fn wait_fence(fence: &ID3D12Fence, value: u64, timeout: Duration) -> Result<(), String> {
    // SAFETY: plain Win32 event + D3D12 fence wait; handle always closed before return.
    unsafe {
        if fence.GetCompletedValue() >= value {
            return Ok(());
        }
        let event = CreateEventW(None, false, false, None)
            .map_err(|e| format!("could not create fence event ({e})"))?;
        let res = fence.SetEventOnCompletion(value, event);
        if let Err(e) = res {
            let _ = CloseHandle(event);
            return Err(format!("could not wait on readback fence ({e})"));
        }
        let ms = timeout.as_millis().min(u128::from(u32::MAX)) as u32;
        let rc = WaitForSingleObject(event, ms);
        let _ = CloseHandle(event);
        if rc == WAIT_OBJECT_0 {
            Ok(())
        } else {
            Err(format!("readback fence wait timed out ({rc:?})"))
        }
    }
}

struct Picture {
    size: (u32, u32),
    from: (u32, u32),
    png: Vec<u8>,
}

struct CapturedFrames {
    hero: Result<Picture, String>,
    burst: Vec<Picture>,
}

#[cold]
#[inline(never)]
fn encode_shots(shots: Vec<Shot>) -> CapturedFrames {
    let mut hero: Result<Picture, String> = Err("no frame was presented".into());
    let mut burst = Vec::with_capacity(shots.len());
    for (idx, shot) in shots.into_iter().enumerate() {
        let Shot::Frame { buffer, footprint, fence } = shot else {
            if idx == 0 {
                let Shot::Missing(why) = shot else { unreachable!() };
                hero = Err(why);
            }
            continue;
        };
        if let Err(why) = wait_fence(&fence, 1, FENCE_WAIT) {
            tracing::warn!(frame = idx, error = %why, "bug bundle: skipping frame; readback fence incomplete");
            // Never drop a readback buffer whose GPU copy may still be in flight.
            std::mem::forget(buffer);
            if idx == 0 {
                hero = Err(why);
            }
            break;
        }
        if idx == 0 {
            hero = crate::capture::encode_readback_png(&buffer, &footprint, SHOT_WIDTH)
                .map(|(size, from, png)| Picture { size, from, png });
        }
        if let Ok((size, from, png)) =
            crate::capture::encode_readback_png(&buffer, &footprint, BURST_WIDTH)
        {
            burst.push(Picture { size, from, png });
        }
    }
    CapturedFrames { hero, burst }
}

#[cold]
#[inline(never)]
fn make(
    request: u64,
    burst_target: u32,
    snap: BundleSnapshot,
    rx: &Receiver<Shot>,
) -> BundleNotice {
    let shots = wait_for_shots(&ARM, request, rx, burst_target, WATCHDOG);
    let frames = encode_shots(shots);
    let when = snap.when;
    let env_get = |k: &str| std::env::var(k).ok();
    let scrub = Scrub::from_env(&env_get);
    let places = Places::find(&env_get, &on_disk);
    let mut vars: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(k, v)| {
            let k = k.into_string().ok()?;
            k.starts_with("LARP_")
                .then(|| (k, v.to_string_lossy().into_owned()))
        })
        .collect();
    vars.sort();
    let recent_log = larp_core::logging::recent_logs(RECENT_LOG_AGE, RECENT_LOG_MAX);
    let perf_csv = crate::overlay::perf::recent_perf_csv();
    let bytes = build_zip(
        when,
        &snap,
        &frames,
        &recent_log,
        &perf_csv,
        &vars,
        &places,
        &scrub,
        &on_disk,
    );
    let with_screenshot = frames.hero.is_ok();
    match write_atomic(&places.out, when, &bytes, &on_disk) {
        Ok(path) => {
            let file = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            tracing::info!(
                path = %path.display(),
                bytes = bytes.len(),
                burst = frames.burst.len(),
                "bug bundle: saved"
            );
            BundleNotice::Saved {
                file,
                default_dir: places.default_out,
                with_screenshot,
            }
        }
        Err(e) => {
            tracing::warn!(error = %e, dir = %places.out.display(), "bug bundle: failed");
            BundleNotice::Failed(format!("could not write bundle ({e})"))
        }
    }
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn fmt_opt_f32(v: Option<f32>, prec: usize) -> String {
    v.filter(|x| x.is_finite())
        .map_or_else(|| "null".into(), |x| format!("{x:.prec$}"))
}

fn fmt_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "null".into(), |x| x.to_string())
}

#[cold]
#[inline(never)]
fn metadata_json(
    snap: &BundleSnapshot,
    frames: &CapturedFrames,
    vars: &[(String, String)],
    scrub: &Scrub,
) -> String {
    let (y, mo, d, h, mi, se) = utc(snap.when);
    let utc_iso = format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{se:02}Z");
    let player_json = snap.world.map_or_else(
        || "null".into(),
        |w| {
            format!(
                "{{\"x\":{:.3},\"y\":{:.3},\"z\":{:.3},\"heading_deg\":{:.2}}}",
                w.x, w.y, w.z, w.heading_deg
            )
        },
    );
    let camera_json = snap.camera.map_or_else(
        || "null".into(),
        |c| {
            format!(
                "{{\"x\":{:.3},\"y\":{:.3},\"z\":{:.3},\"yaw_deg\":{:.2},\"pitch_deg\":{:.2},\"roll_deg\":{:.2},\"fov_deg\":{:.2}}}",
                c.x, c.y, c.z, c.yaw_deg, c.pitch_deg, c.roll_deg, c.fov_deg
            )
        },
    );
    let clock_json = snap
        .world
        .map_or_else(|| "null".into(), |w| format!("\"{:02}:{:02}\"", w.hour, w.minute));
    let weather_json = snap.weather.map_or_else(
        || "null".into(),
        |w| {
            let hx = |o: Option<u32>| {
                o.map_or_else(|| "null".into(), |x| format!("\"0x{x:08X}\""))
            };
            let opt_u32 = |o: Option<u32>| o.map_or_else(|| "null".into(), |x| x.to_string());
            let opt_i32 = |o: Option<i32>| o.map_or_else(|| "null".into(), |x| x.to_string());
            format!(
                "{{\"hash_hex\":{},\"next_hash_hex\":{},\"interp\":{},\"rain\":{},\"cycle_idx\":{},\"season_idx\":{},\"forced_type_idx\":{},\"override_type_idx\":{}}}",
                hx(w.weather_hash),
                hx(w.next_weather_hash),
                fmt_opt_f32(w.interp, 3),
                fmt_opt_f32(w.rain, 3),
                opt_u32(w.cycle_idx),
                opt_u32(w.season_idx),
                opt_i32(w.forced_type_idx),
                opt_i32(w.override_type_idx),
            )
        },
    );
    let vram_used_mb = snap.perf.vram.map(|v| v[0][1] >> 20);
    let vram_budget_mb = snap.perf.vram.map(|v| v[0][0] >> 20);
    let shared_used_mb = snap.perf.vram.map(|v| v[1][1] >> 20);
    let shared_budget_mb = snap.perf.vram.map(|v| v[1][0] >> 20);
    let out_w = snap.output.map_or(0, |o| o.0);
    let out_h = snap.output.map_or(0, |o| o.1);
    let mut env_pairs = String::new();
    for (i, (k, v)) in vars.iter().enumerate() {
        if i > 0 {
            env_pairs.push(',');
        }
        env_pairs.push_str(&format!("\"{}\":\"{}\"", json_esc(k), json_esc(v)));
    }
    let mut settings_arr = String::new();
    for (i, l) in snap.settings_lines.iter().enumerate() {
        if i > 0 {
            settings_arr.push(',');
        }
        settings_arr.push_str(&format!("\"{}\"", json_esc(l)));
    }
    let tour_json = snap
        .visual_tour_line
        .as_deref()
        .map_or_else(|| "null".into(), |t| format!("\"{}\"", json_esc(t)));
    let gpu = snap.gpu.as_deref().unwrap_or("unknown");
    let raw = format!(
        "{{\n  \"schema\": \"buttercream.bug_bundle.v1\",\n  \"saved_utc\": \"{utc_iso}\",\n  \"unix_s\": {},\n  \"build_id\": \"{}\",\n  \"crate_version\": \"{}\",\n  \"gpu\": \"{}\",\n  \"output_w\": {out_w},\n  \"output_h\": {out_h},\n  \"hdr\": {},\n  \"burst_requested\": {},\n  \"burst_saved\": {},\n  \"has_screenshot\": {},\n  \"player\": {player_json},\n  \"camera\": {camera_json},\n  \"game_clock\": {clock_json},\n  \"weather\": {weather_json},\n  \"perf\": {{\"fps\":{},\"frame_ms\":{},\"low1_fps\":{},\"gpu_busy_pct\":{},\"vram_used_mb\":{},\"vram_budget_mb\":{},\"shared_used_mb\":{},\"shared_budget_mb\":{}}},\n  \"visual_tour_line\": {tour_json},\n  \"active_settings\": [{settings_arr}],\n  \"env\": {{{env_pairs}}}\n}}\n",
        snap.when,
        json_esc(snap.commit),
        json_esc(env!("CARGO_PKG_VERSION")),
        json_esc(gpu),
        if snap.hdr { "true" } else { "false" },
        snap.burst_requested,
        frames.burst.len(),
        if frames.hero.is_ok() { "true" } else { "false" },
        fmt_opt_f32(snap.perf.fps, 2),
        fmt_opt_f32(snap.perf.frame_ms, 2),
        fmt_opt_f32(snap.perf.low1_fps, 2),
        fmt_opt_f32(snap.perf.gpu_busy_pct, 1),
        fmt_opt_u64(vram_used_mb),
        fmt_opt_u64(vram_budget_mb),
        fmt_opt_u64(shared_used_mb),
        fmt_opt_u64(shared_budget_mb),
    );
    scrub.text(&raw)
}

#[cold]
#[inline(never)]
fn build_zip(
    when: u64,
    snap: &BundleSnapshot,
    frames: &CapturedFrames,
    recent_log: &[u8],
    perf_csv: &str,
    vars: &[(String, String)],
    places: &Places,
    scrub: &Scrub,
    look: &Look,
) -> Vec<u8> {
    let mut zip = Zip::new(MAX_ZIP - SUMMARY_ROOM - MARKER_ROOM);
    match &frames.hero {
        Ok(p) => {
            zip.add("screenshot.png", &p.png);
        }
        Err(why) => {
            zip.add_marker(
                "screenshot_unavailable.txt",
                format!("No screenshot was captured: {why}.\r\n").as_bytes(),
            );
            zip.note(format!("screenshot: unavailable ({why})"));
        }
    }
    let meta = metadata_json(snap, frames, vars, scrub);
    zip.add("metadata.json", meta.as_bytes());
    if !perf_csv.is_empty() {
        zip.add("telemetry/perf-5m.csv", perf_csv.as_bytes());
    }
    if !recent_log.is_empty() {
        let cleaned = scrub.text(&String::from_utf8_lossy(recent_log));
        zip.add("logs/recent-5m.log", cleaned.as_bytes());
    }
    collect_files(&mut zip, places, scrub, look);
    // Add compact burst frames last so critical metadata, logs, and hero PNG are never crowded out.
    for (idx, frame) in frames.burst.iter().enumerate() {
        zip.add(&format!("burst/f{idx:02}.png"), &frame.png);
    }
    let summary_entry = fitted_summary(&zip, vars.len(), |kept| {
        summary(snap, frames, &vars[..kept], vars.len(), scrub, &zip)
    });
    zip.put_first(summary_entry);
    zip.finish(when)
}

#[cold]
#[inline(never)]
fn collect_files(zip: &mut Zip, places: &Places, scrub: &Scrub, look: &Look) {
    let mut seen_logs: Vec<PathBuf> = Vec::new();
    for (entry_name, candidates) in places.logs(look) {
        let picked = candidates
            .into_iter()
            .find(|p| is_file(p, look) && !seen_logs.iter().any(|s| same_file(s, p)));
        match picked {
            Some(path) => {
                seen_logs.push(path.clone());
                zip.add_text(entry_name, &path, MAX_LOG, scrub, look);
            }
            None => zip.note(format!("{entry_name}: none found")),
        }
    }
    if let Some(settings) = places.settings.as_deref() {
        if is_file(settings, look) {
            zip.add_text("config/settings.ini", settings, MAX_CONFIG, scrub, look);
        } else {
            zip.note("config/settings.ini: none found".into());
        }
    } else {
        zip.note("config/settings.ini: none found".into());
    }
    if let Some(ini) = places.beside_root("larp.ini", look) {
        zip.add_text("config/larp.ini", &ini, MAX_CONFIG, scrub, look);
    }
    match spawn_spot_file(places.spawn_spot.clone(), &places.root, &places.exe_dir, look) {
        Some(path) => {
            zip.add_text("state/spawn_spot.json", &path, MAX_SPAWN, scrub, look);
            let log = path.with_extension("log");
            if is_file(&log, look) {
                zip.add_text("state/spawn_spot.log", &log, MAX_SPAWN, scrub, look);
            }
        }
        None => zip.note("state/spawn_spot.json: none found".into()),
    }
    let saves = places
        .settings
        .as_deref()
        .and_then(Path::parent)
        .map(|d| d.join("saves").join(SAVE_USER));
    let mut picked = Err(SaveSkip::NoneFound);
    let mut pick = || {
        picked = saves
            .as_deref()
            .map_or(Err(SaveSkip::NoneFound), |d| pick_save(d, scrub, look))
    };
    match SAVE_GUARD.get() {
        Some(guard) => guard(&mut pick),
        None => pick(),
    }
    let skipped = match picked {
        Ok(files) => {
            let files: Vec<(String, Vec<u8>)> = files
                .into_iter()
                .map(|(rel, bytes)| (format!("save/{rel}"), bytes))
                .collect();
            zip.add_all(&files).err().map(str::to_owned)
        }
        Err(skip) => Some(skip.reason()),
    };
    if let Some(why) = skipped {
        zip.add_marker(
            "save/skipped.txt",
            format!("The newest save was left out: {why}.\r\n").as_bytes(),
        );
        zip.note(format!("save: skipped ({why})"));
    }
}

#[cold]
#[inline(never)]
fn fitted_summary(zip: &Zip, vars: usize, build: impl Fn(usize) -> String) -> Entry {
    let mut kept = vars;
    loop {
        let entry = Entry::new("summary.txt", build(kept).as_bytes());
        if zip.size + entry.room() <= MAX_ZIP {
            return entry;
        }
        if kept == 0 {
            return Entry::new(
                "summary.txt",
                b"Bug bundle\r\nThe summary was left out: the bundle would pass its cap.\r\n",
            );
        }
        kept /= 2;
    }
}

#[cold]
#[inline(never)]
fn summary(
    snap: &BundleSnapshot,
    frames: &CapturedFrames,
    vars: &[(String, String)],
    all: usize,
    scrub: &Scrub,
    zip: &Zip,
) -> String {
    let mut s = String::new();
    let mut line = |text: String| {
        s.push_str(&text);
        s.push_str("\r\n");
    };
    let (y, mo, d, h, mi, se) = utc(snap.when);
    line("Bug bundle".into());
    line(format!("Saved (UTC): {y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{se:02}"));
    line(format!(
        "Build: commit {} (crate {})",
        snap.commit,
        env!("CARGO_PKG_VERSION")
    ));
    line(format!(
        "GPU: {}",
        snap.gpu.as_deref().unwrap_or("unknown")
    ));
    if let Some((w, h)) = snap.output {
        line(format!(
            "Output: {w} x {h}, HDR {}",
            if snap.hdr { "on" } else { "off" }
        ));
    }
    if let Some(w) = snap.world {
        line(format!(
            "Player: {:.3}, {:.3}, {:.3} (hdg {:.1} deg) | Clock {:02}:{:02}",
            w.x, w.y, w.z, w.heading_deg, w.hour, w.minute
        ));
    }
    if let Some(c) = snap.camera {
        line(format!(
            "Camera: {:.3}, {:.3}, {:.3} (yaw {:.1}, pitch {:.1}, roll {:.1}, fov {:.1})",
            c.x, c.y, c.z, c.yaw_deg, c.pitch_deg, c.roll_deg, c.fov_deg
        ));
    }
    if let Some(wx) = snap.weather {
        let h = wx
            .weather_hash
            .map_or_else(|| "unknown".into(), |v| format!("0x{v:08X}"));
        let r = wx
            .rain
            .map_or_else(|| "n/a".into(), |v| format!("{v:.2}"));
        line(format!(
            "Weather: hash={h} rain={r} cycle={:?} season={:?} forced={:?} override={:?}",
            wx.cycle_idx, wx.season_idx, wx.forced_type_idx, wx.override_type_idx
        ));
    }
    if let Some(tour) = snap.visual_tour_line.as_deref() {
        line(format!("Visual tour line: {tour}"));
    }
    if let Some(fps) = snap.perf.fps {
        line(format!(
            "Perf: {fps:.1} FPS ({:.2} ms), 1% low {:?}, GPU busy {:?}%",
            snap.perf.frame_ms.unwrap_or(0.0),
            snap.perf.low1_fps,
            snap.perf.gpu_busy_pct
        ));
    }
    for extra in &snap.settings_lines {
        line(extra.clone());
    }
    line(String::new());
    match &frames.hero {
        Ok(p) if zip.has("screenshot.png") => line(format!(
            "Screenshot: {} x {} (the frame was {} x {}) | Burst saved: {}/{}",
            p.size.0,
            p.size.1,
            p.from.0,
            p.from.1,
            frames.burst.len(),
            snap.burst_requested
        )),
        Ok(p) => line(format!(
            "Screenshot: left out, the bundle would pass {} MiB (the frame was {} x {})",
            MAX_ZIP >> 20,
            p.from.0,
            p.from.1
        )),
        Err(why) => line(format!("Screenshot: none ({why})")),
    }
    line(String::new());
    line("LARP_ environment".into());
    for (k, v) in vars {
        line(format!("  {k}={v}"));
    }
    if all > vars.len() {
        line(format!(
            "  {} more left out, the bundle would pass {} MiB",
            all - vars.len(),
            MAX_ZIP >> 20
        ));
    }
    line(String::new());
    line("Contents".into());
    for name in zip.names() {
        line(format!("  {name}"));
    }
    for note in &zip.notes {
        line(format!("  {note}"));
    }
    scrub.text(&s)
}

struct Places {
    exe_dir: PathBuf,
    root: PathBuf,
    settings: Option<PathBuf>,
    out: PathBuf,
    default_out: bool,
    std_err: Option<PathBuf>,
    std_out: Option<PathBuf>,
    log_file: Option<PathBuf>,
    spawn_spot: Option<PathBuf>,
}

impl Places {
    fn find(env: &dyn Fn(&str) -> Option<String>, look: &Look) -> Self {
        let exe = std::env::current_exe().unwrap_or_default();
        let exe_dir = exe
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let root = exe_dir
            .parent()
            .map_or_else(|| exe_dir.clone(), Path::to_path_buf);
        let settings = lock(&SETTINGS_FILE).clone().or_else(|| {
            let configured = larp_core::Config::load().ok().map(|c| c.data_dir);
            let explicit = env("LARP_DATA_DIR")
                .filter(|v| !v.trim().is_empty())
                .map(PathBuf::from);
            let dirs: Vec<PathBuf> = [explicit, configured, Some(root.join("data"))]
                .into_iter()
                .flatten()
                .collect();
            newest_title_settings(&dirs, look)
        });
        let out = out_dir(env("LARP_BUG_REPORTS"), &root);
        Self {
            default_out: out == root.join(FOLDER),
            exe_dir,
            settings,
            out,
            std_err: redirected(STD_ERROR),
            std_out: redirected(STD_OUTPUT),
            log_file: log_file(env("LARP_LOG_FILE")),
            spawn_spot: env("LARP_SPAWN_SPOT_FILE").map(PathBuf::from),
            root,
        }
    }

    fn logs(&self, look: &Look) -> [(&'static str, Vec<PathBuf>); 5] {
        let session_start = START_WALL.get().copied();
        let err = [
            self.std_err.clone(),
            self.log_file.clone(),
            self.fresh_log("play.log.err", session_start, look),
        ];
        let out = [
            self.std_out.clone(),
            self.fresh_log("play.log", session_start, look),
        ];
        let system = [&self.root, &self.exe_dir]
            .map(|d| d.join("logs").join("system.log"))
            .into_iter()
            .filter(|p| look(p).is_ok());
        let larp_play = self
            .newest_matching(&["larp-play-"], ".log", look)
            .into_iter()
            .collect();
        let launcher_logs = self
            .newest_matching(&["buttercreme-", "buttercream-"], ".log", look)
            .into_iter()
            .collect();
        [
            ("logs/play.log.err", err.into_iter().flatten().collect()),
            ("logs/play.log", out.into_iter().flatten().collect()),
            ("logs/system.log", system.collect()),
            ("logs/larp-play.log", larp_play),
            ("logs/buttercreme.log", launcher_logs),
        ]
    }

    fn newest_matching(&self, prefixes: &[&str], suffix: &str, look: &Look) -> Option<PathBuf> {
        let mut best: Option<(SystemTime, PathBuf)> = None;
        for dir in [
            self.root.join("logs"),
            self.exe_dir.join("logs"),
            self.root.clone(),
        ] {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let lower = name.to_ascii_lowercase();
                if !lower.ends_with(suffix) || !prefixes.iter().any(|p| lower.starts_with(p)) {
                    continue;
                }
                let Ok(kind) = look(&path) else {
                    continue;
                };
                if kind.link || !kind.file {
                    continue;
                }
                if best.as_ref().is_none_or(|(t, _)| kind.modified > *t) {
                    best = Some((kind.modified, path));
                }
            }
        }
        best.map(|(_, p)| p)
    }

    fn fresh_log(&self, file: &str, session_start: Option<SystemTime>, look: &Look) -> Option<PathBuf> {
        self.log(file, look).filter(|p| {
            look(p).is_ok_and(|k| is_fresh_for_session(k.modified, session_start))
        })
    }

    fn log(&self, file: &str, look: &Look) -> Option<PathBuf> {
        [
            self.root.join("logs"),
            self.root.clone(),
            self.exe_dir.join("logs"),
            self.exe_dir.clone(),
        ]
        .into_iter()
        .map(|d| d.join(file))
        .find(|p| is_file(p, look))
    }

    fn beside_root(&self, file: &str, look: &Look) -> Option<PathBuf> {
        [self.root.join(file), self.exe_dir.join(file)]
            .into_iter()
            .find(|p| is_file(p, look))
    }
}

fn log_file(value: Option<String>) -> Option<PathBuf> {
    value
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute() && !climbs(p) && larp_core::ensure_outside_repo(p).is_ok())
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a.as_os_str().eq_ignore_ascii_case(b.as_os_str()),
        _ => a.as_os_str().eq_ignore_ascii_case(b.as_os_str()),
    }
}

const STD_OUTPUT: u32 = -11i32 as u32;
const STD_ERROR: u32 = -12i32 as u32;

#[cfg(windows)]
fn redirected(stream: u32) -> Option<PathBuf> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(which: u32) -> isize;
        fn GetFileType(file: isize) -> u32;
        fn GetFinalPathNameByHandleW(file: isize, path: *mut u16, len: u32, flags: u32) -> u32;
    }
    const FILE_TYPE_DISK: u32 = 1;
    let mut path = vec![0u16; 2048];
    let len = unsafe {
        let file = GetStdHandle(stream);
        if file == 0 || file == -1 || GetFileType(file) != FILE_TYPE_DISK {
            return None;
        }
        GetFinalPathNameByHandleW(file, path.as_mut_ptr(), path.len() as u32, 0)
    } as usize;
    (len > 0 && len < path.len()).then(|| PathBuf::from(String::from_utf16_lossy(&path[..len])))
}

#[cfg(not(windows))]
fn redirected(_: u32) -> Option<PathBuf> {
    None
}

fn out_dir(explicit: Option<String>, root: &Path) -> PathBuf {
    explicit
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .filter(|p| !climbs(p))
        .unwrap_or_else(|| root.join(FOLDER))
}

fn climbs(path: &Path) -> bool {
    path.components().any(|c| matches!(c, Component::ParentDir))
}

#[derive(Clone, Copy, Debug)]
struct Kind {
    link: bool,
    dir: bool,
    file: bool,
    len: u64,
    modified: SystemTime,
}

type Look = dyn Fn(&Path) -> std::io::Result<Kind>;

fn on_disk(path: &Path) -> std::io::Result<Kind> {
    let meta = std::fs::symlink_metadata(path)?;
    Ok(Kind {
        link: refused(&meta),
        dir: meta.is_dir(),
        file: meta.is_file(),
        len: meta.len(),
        modified: meta.modified().unwrap_or(UNIX_EPOCH),
    })
}

fn plain(path: &Path, look: &Look) -> bool {
    !climbs(path)
        && path
            .ancestors()
            .filter(|a| !a.as_os_str().is_empty())
            .all(|a| look(a).is_ok_and(|k| !k.link))
}

fn is_file(path: &Path, look: &Look) -> bool {
    look(path).is_ok_and(|k| k.file && !k.link)
}

fn plain_dirs(dir: &Path, look: &Look) -> Vec<PathBuf> {
    if !plain(dir, look) {
        return Vec::new();
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    rd.flatten()
        .map(|e| e.path())
        .filter(|p| look(p).is_ok_and(|k| k.dir && !k.link))
        .collect()
}

fn open_plain(path: &Path, look: &Look) -> std::io::Result<File> {
    if !plain(path, look) {
        return Err(std::io::Error::other(
            "behind a link, a reparse point or a `..`",
        ));
    }
    let file = open_unfollowed(path)?;
    let meta = file.metadata()?;
    if refused(&meta) || !meta.is_file() {
        return Err(std::io::Error::other("a link or not a file"));
    }
    Ok(file)
}

#[cfg(windows)]
fn open_unfollowed(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    File::options()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
}

#[cfg(not(windows))]
fn open_unfollowed(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

fn title_dir_name(name: &str) -> bool {
    name.len() == 8 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

fn newest_title_settings(dirs: &[PathBuf], look: &Look) -> Option<PathBuf> {
    let mut best: Option<(SystemTime, PathBuf)> = None;
    for sub in dirs.iter().flat_map(|d| plain_dirs(d, look)) {
        if !sub
            .file_name()
            .is_some_and(|n| title_dir_name(&n.to_string_lossy()))
        {
            continue;
        }
        let file = sub.join("settings.ini");
        let at = [file.clone(), sub.join("saves")]
            .iter()
            .filter_map(|p| look(p).ok())
            .map(|k| k.modified)
            .max();
        if let Some(at) = at
            && best.as_ref().is_none_or(|(b, _)| at > *b)
        {
            best = Some((at, file));
        }
    }
    best.map(|(_, p)| p)
}

fn spawn_spot_file(
    explicit: Option<PathBuf>,
    root: &Path,
    exe_dir: &Path,
    look: &Look,
) -> Option<PathBuf> {
    explicit
        .filter(|p| !p.as_os_str().is_empty() && !climbs(p))
        .into_iter()
        .chain([
            root.join("mods").join("spawn_spot.json"),
            exe_dir.join("mods").join("spawn_spot.json"),
        ])
        .find(|p| is_file(p, look))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SaveSkip {
    NoneFound,
    TooLarge,
    Privacy,
    Unreadable,
    Manifest(ErrorKind),
}

impl SaveSkip {
    fn reason(self) -> String {
        match self {
            SaveSkip::NoneFound => "none found".into(),
            SaveSkip::TooLarge => "too large".into(),
            SaveSkip::Privacy => "privacy filter".into(),
            SaveSkip::Unreadable => "it could not be read whole".into(),
            SaveSkip::Manifest(kind) => format!("its manifest could not be read ({kind})"),
        }
    }
}

const MANIFEST: &str = "manifest";

type Snapshot = Vec<(String, Vec<u8>)>;

struct Committed {
    config: PathBuf,
    at: SystemTime,
    dir: PathBuf,
    files: Vec<String>,
    size: u64,
}

fn pick_save(user: &Path, scrub: &Scrub, look: &Look) -> Result<Snapshot, SaveSkip> {
    let mut found = Vec::new();
    let mut failed = None;
    for config in plain_dirs(user, look) {
        for container in containers(&config, look) {
            match committed(&container, look) {
                Ok(Some((at, dir, files, size))) => found.push(Committed {
                    config: config.clone(),
                    at,
                    dir,
                    files,
                    size,
                }),
                Ok(None) => {}
                Err(skip) => failed = failed.or(Some(skip)),
            }
        }
    }
    let active = found
        .iter()
        .max_by_key(|c| c.at)
        .map(|c| c.config.clone())
        .ok_or(failed.unwrap_or(SaveSkip::NoneFound))?;
    found.retain(|c| c.config == active);
    let main = found
        .iter()
        .filter(|c| c.size > COMPANION)
        .max_by_key(|c| c.at)
        .map(|c| c.dir.clone());
    found.retain(|c| c.size <= COMPANION || main.as_ref() == Some(&c.dir));
    found.sort_by(|a, b| a.dir.cmp(&b.dir));
    if found.iter().map(|c| c.size).sum::<u64>() > MAX_SAVE {
        return Err(SaveSkip::TooLarge);
    }
    let mut names = Vec::new();
    for c in &found {
        let rel = c
            .dir
            .strip_prefix(user)
            .ok()
            .filter(|r| safe_rel(r))
            .ok_or(SaveSkip::NoneFound)?;
        let rel = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        names.extend(c.files.iter().map(|f| (format!("{rel}/{f}"), c.dir.join(f))));
    }
    if names.iter().any(|(n, _)| scrub.text(n) != *n) {
        return Err(SaveSkip::Privacy);
    }
    let mut out = Vec::with_capacity(names.len());
    let mut total = 0;
    for (name, path) in names {
        let mut bytes = Vec::new();
        let f = open_plain(&path, look).map_err(|_| SaveSkip::Unreadable)?;
        f.take(MAX_SAVE + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| SaveSkip::Unreadable)?;
        total += bytes.len() as u64;
        if total > MAX_SAVE {
            return Err(SaveSkip::TooLarge);
        }
        if scrub.binary_hit(&bytes) {
            return Err(SaveSkip::Privacy);
        }
        out.push((name, bytes));
    }
    Ok(out)
}

fn containers(config: &Path, look: &Look) -> Vec<PathBuf> {
    let mut dirs = plain_dirs(config, look);
    dirs.retain(|d| d.extension().is_none_or(|e| !e.eq_ignore_ascii_case("gone")));
    dirs
}

fn container_folder(name: &str) -> String {
    let hash = name
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
    let mut readable: String = name
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect();
    readable.truncate(100);
    format!("{readable}~{hash:016x}")
}

fn committed(
    container: &Path,
    look: &Look,
) -> Result<Option<(SystemTime, PathBuf, Vec<String>, u64)>, SaveSkip> {
    let mut versions: Vec<(u64, PathBuf)> = plain_dirs(container, look)
        .into_iter()
        .filter_map(|d| Some((version_number(&d.file_name()?.to_string_lossy())?, d)))
        .collect();
    versions.sort_unstable_by_key(|v| std::cmp::Reverse(v.0));
    let folder = container
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    for (_, dir) in versions {
        let manifest = match read_manifest(&dir.join(MANIFEST), look) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(SaveSkip::Manifest(e.kind())),
        };
        let Some(names) = manifest_names(&manifest) else {
            continue;
        };
        if !container_folder(&names[0]).eq_ignore_ascii_case(&folder) {
            continue;
        }
        let files: Vec<String> = std::iter::once(MANIFEST.to_owned())
            .chain((0..names.len() - 2).map(|i| i.to_string()))
            .collect();
        let kinds: Option<Vec<Kind>> = files
            .iter()
            .map(|f| look(&dir.join(f)).ok().filter(|k| k.file && !k.link))
            .collect();
        let Some(kinds) = kinds else { continue };
        let size = kinds
            .iter()
            .try_fold(0u64, |total, k| total.checked_add(k.len));
        if let (Some(at), Some(size)) = (kinds.iter().map(|k| k.modified).max(), size) {
            return Ok(Some((at, dir, files, size)));
        }
    }
    Ok(None)
}

fn read_manifest(path: &Path, look: &Look) -> std::io::Result<Vec<u8>> {
    look(path)?;
    let mut bytes = Vec::new();
    open_plain(path, look)?.take(MAX_SAVE).read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn version_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix('v')?;
    if digits.is_empty()
        || digits.starts_with('0')
        || !digits.bytes().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    digits.parse().ok()
}

fn manifest_names(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len) as usize;
        out.push(String::from_utf8(tail.get(..len)?.to_vec()).ok()?);
        rest = &tail[len..];
    }
    (out.len() >= 2).then_some(out)
}

fn refused(meta: &std::fs::Metadata) -> bool {
    refused_kind(meta.file_type().is_symlink(), attributes(meta))
}

fn refused_kind(symlink: bool, attributes: u32) -> bool {
    symlink || attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(windows)]
fn attributes(meta: &std::fs::Metadata) -> u32 {
    std::os::windows::fs::MetadataExt::file_attributes(meta)
}

#[cfg(not(windows))]
fn attributes(_: &std::fs::Metadata) -> u32 {
    0
}

fn safe_rel(rel: &Path) -> bool {
    rel.components().all(|c| matches!(c, Component::Normal(_)))
        && rel.components().next().is_some()
}

fn read_tail(mut f: File, cap: u64) -> std::io::Result<String> {
    let len = f.metadata()?.len();
    let mut head = [0u8; 2];
    let bom = if len >= 2 && f.read_exact(&mut head).is_ok() {
        head
    } else {
        [0, 0]
    };
    let utf16 = matches!(bom, [0xFF, 0xFE] | [0xFE, 0xFF]);
    let mut start = len.saturating_sub(cap);
    if utf16 {
        start = (start.max(2) + 1) & !1;
    }
    f.seek(SeekFrom::Start(start))?;
    let mut bytes = Vec::with_capacity((len - start) as usize);
    f.take(len - start).read_to_end(&mut bytes)?;
    let text = match bom {
        [0xFF, 0xFE] => String::from_utf16_lossy(
            &bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect::<Vec<_>>(),
        ),
        [0xFE, 0xFF] => String::from_utf16_lossy(
            &bytes
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect::<Vec<_>>(),
        ),
        _ => String::from_utf8_lossy(bytes.strip_prefix(b"\xEF\xBB\xBF".as_slice()).unwrap_or(&bytes))
            .into_owned(),
    };
    let cut = start > if utf16 { 2 } else { 0 };
    Ok(match (cut, text.find('\n')) {
        (true, Some(nl)) => text[nl + 1..].to_owned(),
        _ => text,
    })
}

/// PII scrubber removing home folders, `/Users/<name>`, `/home/<name>`, host
/// name, and distinctive account names from text and binary save payloads.
struct Scrub {
    homes: Vec<String>,
    host: Option<String>,
    canary: Option<String>,
}

impl Scrub {
    fn from_env(get: &dyn Fn(&str) -> Option<String>) -> Self {
        let mut homes: Vec<String> = Vec::new();
        for key in ["USERPROFILE", "HOME", "HOMEPATH"] {
            let Some(v) = get(key).map(|v| v.trim().trim_end_matches(['\\', '/']).to_owned())
            else {
                continue;
            };
            if v.len() < 3 || bare_root(&v) {
                continue;
            }
            for form in [
                v.clone(),
                v.replace('\\', "/"),
                v.replace('/', "\\"),
                v.replace(['/', '\\'], "\\\\"),
            ] {
                if !homes.iter().any(|h| h.eq_ignore_ascii_case(&form)) {
                    homes.push(form);
                }
            }
        }
        homes.sort_by_key(|h| std::cmp::Reverse(h.len()));
        let host = get("COMPUTERNAME")
            .map(|v| v.trim().to_owned())
            .filter(|v| v.len() >= 2);
        let canary = ["USERNAME", "USER"]
            .into_iter()
            .filter_map(get)
            .map(|v| v.trim().to_owned())
            .find(|v| canary_ok(v));
        Self {
            homes,
            host,
            canary,
        }
    }

    fn text(&self, s: &str) -> String {
        let mut s = scrub_user_dirs(&replace_homes(s, &self.homes));
        if let Some(host) = &self.host {
            s = replace_ci(&s, host, "<HOST>");
        }
        if let Some(name) = &self.canary {
            s = replace_ci(&s, name, "<USER>");
        }
        s
    }

    fn binary_hit(&self, bytes: &[u8]) -> bool {
        self.homes.iter().chain(&self.canary).any(|needle| {
            let ascii = needle.as_bytes().to_vec();
            let wide: Vec<u8> = needle.encode_utf16().flat_map(u16::to_le_bytes).collect();
            contains_ci(bytes, &ascii) || contains_ci(bytes, &wide)
        })
    }
}

fn canary_ok(name: &str) -> bool {
    name.chars().count() >= 4 && !GENERIC_NAMES.iter().any(|g| g.eq_ignore_ascii_case(name))
}

fn contains_ci(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w.eq_ignore_ascii_case(needle))
}

fn replace_ci(hay: &str, needle: &str, with: &str) -> String {
    if needle.is_empty() {
        return hay.to_owned();
    }
    if !needle.is_ascii() {
        return hay.replace(needle, with);
    }
    let (h, n) = (hay.as_bytes(), needle.as_bytes());
    let mut out = String::with_capacity(hay.len());
    let (mut i, mut copied) = (0, 0);
    while i + n.len() <= h.len() {
        if h[i..i + n.len()].eq_ignore_ascii_case(n) {
            out.push_str(&hay[copied..i]);
            out.push_str(with);
            i += n.len();
            copied = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&hay[copied..]);
    out
}

fn replace_homes(hay: &str, homes: &[String]) -> String {
    let h = hay.as_bytes();
    let home_at = |at: usize| homes.iter().any(|home| matches_at(h, at, home.as_bytes()));
    let mut out = String::with_capacity(hay.len());
    let (mut i, mut copied) = (0, 0);
    while i < h.len() {
        let end = homes
            .iter()
            .filter(|home| matches_at(h, i, home.as_bytes()))
            .map(|home| (home, home_end(h, i + home.len(), &home_at)))
            .find(|(home, end)| !only_a_root(home, h, i, *end))
            .map(|(_, end)| end);
        let Some(end) = end else {
            i += 1;
            continue;
        };
        out.push_str(&hay[copied..i]);
        out.push_str("<HOME>");
        i = end;
        copied = end;
    }
    out.push_str(&hay[copied..]);
    out
}

fn matches_at(b: &[u8], at: usize, needle: &[u8]) -> bool {
    b.get(at..at + needle.len())
        .is_some_and(|w| w.eq_ignore_ascii_case(needle))
}

fn home_end(b: &[u8], from: usize, home_at: &dyn Fn(usize) -> bool) -> usize {
    let end = user_name_end(b, from);
    let path_after = |j: usize| {
        let next = (j + 1..b.len())
            .find(|&k| !matches!(b[k], b' ' | b'\t'))
            .unwrap_or(b.len());
        home_at(next) || path_starts(b, next)
    };
    match (from..end).find(|&j| (b[j] == b';' && path_after(j)) || home_at(j)) {
        Some(stop) => (from..stop)
            .rev()
            .find(|&j| !b[j].is_ascii_whitespace())
            .map_or(from, |j| j + 1),
        None => end,
    }
}

fn path_starts(b: &[u8], at: usize) -> bool {
    let drive = b.get(at).is_some_and(u8::is_ascii_alphabetic) && b.get(at + 1) == Some(&b':');
    b.get(if drive { at + 2 } else { at })
        .is_some_and(|&c| is_sep(c))
}

fn only_a_root(home: &str, b: &[u8], start: usize, end: usize) -> bool {
    let folder = (start..end)
        .rev()
        .find(|&j| is_sep(b[j]))
        .map_or(start, |j| j + 1);
    folder_names(home).count() == 1
        && std::str::from_utf8(&b[folder..end]).is_ok_and(root_folder)
}

fn root_folder(name: &str) -> bool {
    ["users", "home"]
        .iter()
        .any(|root| name.eq_ignore_ascii_case(root))
}

fn folder_names(path: &str) -> impl Iterator<Item = &str> {
    let rest = path
        .strip_prefix(|c: char| c.is_ascii_alphabetic())
        .and_then(|r| r.strip_prefix(':'))
        .unwrap_or(path);
    rest.split(['\\', '/']).filter(|f| !f.is_empty())
}

fn bare_root(path: &str) -> bool {
    let mut folders = folder_names(path);
    folders.next().is_some_and(root_folder) && folders.next().is_none()
}

fn is_sep(b: u8) -> bool {
    b == b'/' || b == b'\\'
}

fn user_folder_end(b: &[u8], i: usize) -> Option<usize> {
    let mut j = i;
    while j < b.len() && is_sep(b[j]) {
        j += 1;
    }
    for word in [b"users".as_slice(), b"home".as_slice()] {
        let mut k = j + word.len();
        if k < b.len() && b[j..k].eq_ignore_ascii_case(word) && is_sep(b[k]) {
            while k < b.len() && is_sep(b[k]) {
                k += 1;
            }
            return Some(k);
        }
    }
    None
}

fn user_name_end(b: &[u8], start: usize) -> usize {
    let end = (start..b.len())
        .find(|&j| is_sep(b[j]) || matches!(b[j], b'\r' | b'\n' | b'"' | 0))
        .unwrap_or(b.len());
    if end < b.len() && is_sep(b[end]) {
        return end;
    }
    (start..end)
        .rev()
        .find(|&j| !b[j].is_ascii_whitespace())
        .map_or(start, |j| j + 1)
}

fn scrub_user_dirs(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let (mut i, mut copied) = (0, 0);
    while i < b.len() {
        if is_sep(b[i])
            && let Some(start) = user_folder_end(b, i)
        {
            let end = user_name_end(b, start);
            if end > start && &s[start..end] != "<USER>" {
                out.push_str(&s[copied..start]);
                out.push_str("<USER>");
                copied = end;
                i = end;
                continue;
            }
            i = start.max(i + 1);
            continue;
        }
        i += 1;
    }
    out.push_str(&s[copied..]);
    out
}

/// Self-contained deflate/store ZIP builder capped at `cap` bytes.
struct Zip {
    entries: Vec<Entry>,
    notes: Vec<String>,
    size: usize,
    cap: usize,
}

struct Entry {
    name: String,
    method: u16,
    crc: u32,
    raw_len: u32,
    data: Vec<u8>,
}

impl Entry {
    fn new(name: &str, raw: &[u8]) -> Self {
        let mut out = vec![0u8; zlib_rs::compress_bound(raw.len()) + 64];
        let config = zlib_rs::DeflateConfig {
            level: 6,
            method: zlib_rs::Method::Deflated,
            window_bits: -15,
            mem_level: 8,
            strategy: zlib_rs::Strategy::Default,
        };
        let (deflated, rc) = zlib_rs::compress_slice(&mut out, raw, config);
        let (method, data) = if rc == zlib_rs::ReturnCode::Ok && deflated.len() < raw.len() {
            (8, deflated.to_vec())
        } else {
            (0, raw.to_vec())
        };
        Self {
            name: name.to_owned(),
            method,
            crc: zlib_rs::crc32::crc32(0, raw),
            raw_len: raw.len() as u32,
            data,
        }
    }

    fn room(&self) -> usize {
        30 + 46 + 2 * self.name.len() + self.data.len()
    }
}

impl Zip {
    fn new(cap: usize) -> Self {
        Self {
            entries: Vec::new(),
            notes: Vec::new(),
            size: 22,
            cap,
        }
    }

    fn add(&mut self, name: &str, raw: &[u8]) -> bool {
        if !countable(self.entries.len(), 1) {
            self.note(format!(
                "{name}: left out, the bundle already lists as many files as a zip can"
            ));
            return false;
        }
        let entry = Entry::new(name, raw);
        if self.size + entry.room() > self.cap {
            self.note(format!(
                "{name}: left out, the bundle would pass {} MiB",
                MAX_ZIP >> 20
            ));
            return false;
        }
        self.size += entry.room();
        self.entries.push(entry);
        true
    }

    fn add_all(&mut self, files: &[(String, Vec<u8>)]) -> Result<(), &'static str> {
        if !countable(self.entries.len(), files.len()) {
            return Err("it has more files than a zip lists");
        }
        let entries: Vec<Entry> = files.iter().map(|(name, raw)| Entry::new(name, raw)).collect();
        let room: usize = entries.iter().map(Entry::room).sum();
        if self.size + room > self.cap {
            return Err("the bundle would pass its 16 MiB");
        }
        self.size += room;
        self.entries.extend(entries);
        Ok(())
    }

    fn add_marker(&mut self, name: &str, raw: &[u8]) -> bool {
        self.cap += MARKER_ROOM;
        let added = self.add(name, raw);
        self.cap -= MARKER_ROOM;
        added
    }

    fn has(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.name == name)
    }

    fn add_text(&mut self, name: &str, path: &Path, cap: u64, scrub: &Scrub, look: &Look) {
        match text_of(path, cap, look) {
            Ok(text) => {
                self.add(name, scrub.text(&text).as_bytes());
            }
            Err(e) => self.note(format!("{name}: not read ({e})")),
        }
    }

    fn put_first(&mut self, entry: Entry) {
        self.size += entry.room();
        self.entries.insert(0, entry);
    }

    fn note(&mut self, note: String) {
        self.notes.push(note);
    }

    fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.name.as_str())
    }

    fn finish(&self, when: u64) -> Vec<u8> {
        let (time, date) = dos_time(when);
        let mut out = Vec::with_capacity(self.size);
        let mut central = Vec::new();
        for e in &self.entries {
            let offset = out.len() as u32;
            let fixed = |v: &mut Vec<u8>| {
                v.extend_from_slice(&20u16.to_le_bytes());
                v.extend_from_slice(&(1u16 << 11).to_le_bytes());
                v.extend_from_slice(&e.method.to_le_bytes());
                v.extend_from_slice(&time.to_le_bytes());
                v.extend_from_slice(&date.to_le_bytes());
                v.extend_from_slice(&e.crc.to_le_bytes());
                v.extend_from_slice(&(e.data.len() as u32).to_le_bytes());
                v.extend_from_slice(&e.raw_len.to_le_bytes());
                v.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
                v.extend_from_slice(&0u16.to_le_bytes());
            };
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            fixed(&mut out);
            out.extend_from_slice(e.name.as_bytes());
            out.extend_from_slice(&e.data);
            central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            fixed(&mut central);
            central.extend_from_slice(&[0; 6]);
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(e.name.as_bytes());
        }
        let at = out.len() as u32;
        let count = self.entries.len() as u16;
        out.extend_from_slice(&central);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&(central.len() as u32).to_le_bytes());
        out.extend_from_slice(&at.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }
}

fn countable(entries: usize, more: usize) -> bool {
    entries + more < usize::from(u16::MAX)
}

fn text_of(path: &Path, cap: u64, look: &Look) -> std::io::Result<String> {
    open_plain(path, look).and_then(|f| read_tail(f, cap))
}

fn utc(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (
        y,
        m,
        d,
        (rem / 3600) as u32,
        (rem / 60 % 60) as u32,
        (rem % 60) as u32,
    )
}

fn dos_time(secs: u64) -> (u16, u16) {
    let (y, mo, d, h, mi, s) = utc(secs);
    let year = (y.clamp(1980, 2107) - 1980) as u16;
    (
        ((h << 11) | (mi << 5) | (s / 2)) as u16,
        (year << 9) | ((mo << 5) | d) as u16,
    )
}

fn base_name(secs: u64) -> String {
    let (y, mo, d, h, mi, s) = utc(secs);
    format!("bug-repro-{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}")
}

fn make_plain_dir(dir: &Path, look: &Look) -> std::io::Result<()> {
    if climbs(dir) {
        return Err(std::io::Error::other("output path contains `..`"));
    }
    let mut cur = PathBuf::new();
    for comp in dir.components() {
        cur.push(comp);
        match look(&cur) {
            Ok(k) if k.link => {
                return Err(std::io::Error::other("output folder is a link or reparse point"));
            }
            Ok(k) if k.dir => {}
            Ok(_) => {
                return Err(std::io::Error::other("output folder is blocked by a file"));
            }
            Err(_) => {
                std::fs::create_dir(&cur)?;
            }
        }
    }
    Ok(())
}

fn publish(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    if std::fs::hard_link(tmp, dst).is_ok() {
        let _ = std::fs::remove_file(tmp);
        return Ok(());
    }
    if dst.exists() {
        return Err(std::io::Error::from(ErrorKind::AlreadyExists));
    }
    std::fs::rename(tmp, dst)
}

#[cold]
#[inline(never)]
fn write_atomic(dir: &Path, secs: u64, bytes: &[u8], look: &Look) -> std::io::Result<PathBuf> {
    larp_core::ensure_outside_repo(dir).map_err(std::io::Error::other)?;
    make_plain_dir(dir, look)?;
    let base = base_name(secs);
    for n in 1..10_000 {
        let path = if n == 1 {
            dir.join(format!("{base}.zip"))
        } else {
            dir.join(format!("{base}-{n}.zip"))
        };
        if look(&path).is_ok() {
            continue;
        }
        let tmp = path.with_extension("zip.tmp");
        let mut file = match File::options().write(true).create_new(true).open(&tmp) {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        };
        let written = file.write_all(bytes).and_then(|()| file.sync_all());
        drop(file);
        match written.and_then(|()| publish(&tmp, &path)) {
            Ok(()) => return Ok(path),
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                if e.kind() != ErrorKind::AlreadyExists {
                    return Err(e);
                }
            }
        }
    }
    Err(std::io::Error::other("no free name"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_enforces_cooldown_busy_and_bench_mode() {
        let mut gate = Gate::new();
        assert!(!admitted(&mut gate, 10.0, true, [], false));
        assert!(!admitted(
            &mut gate,
            10.0,
            false,
            [("LARP_BENCH".into(), "1".into())],
            false
        ));
        assert!(!admitted(&mut gate, 10.0, false, [], true));
        assert!(admitted(&mut gate, 10.0, false, [], false));
        assert!(!admitted(&mut gate, 11.5, false, [], false));
        assert!(admitted(&mut gate, 13.5, false, [], false));
    }

    #[test]
    fn scrub_redacts_home_user_dirs_host_and_canary_in_text_and_binary() {
        let env = |k: &str| -> Option<String> {
            match k {
                "USERPROFILE" => Some(r"C:\Users\AlicePlayer".into()),
                "COMPUTERNAME" => Some("WORKSTATION99".into()),
                "USERNAME" => Some("AlicePlayer".into()),
                _ => None,
            }
        };
        let scrub = Scrub::from_env(&env);
        let cleaned = scrub.text(
            r"Log at C:\Users\AlicePlayer\AppData\Local and /home/BobTester/game on WORKSTATION99 by aliceplayer",
        );
        assert!(!cleaned.to_ascii_lowercase().contains("aliceplayer"), "{cleaned}");
        assert!(!cleaned.contains("WORKSTATION99"), "{cleaned}");
        assert!(!cleaned.contains("BobTester"), "{cleaned}");
        assert!(cleaned.contains("<HOME>"), "{cleaned}");
        assert!(cleaned.contains("<USER>"), "{cleaned}");
        assert!(cleaned.contains("<HOST>"), "{cleaned}");
        assert!(scrub.binary_hit(b"save owned by AlicePlayer here"));
        let wide: Vec<u8> = "AlicePlayer"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert!(scrub.binary_hit(&wide));
        assert!(!scrub.binary_hit(b"clean binary save blob"));
    }

    #[test]
    fn arm_counts_presents_and_gives_up_after_limit() {
        let arm = Arm::new();
        let (tx, rx) = sync_channel(4);
        let req = arm.arm(tx, 1);
        assert_ne!(req, 0);
        for _ in 0..PRESENTS {
            assert_eq!(arm.wants(), req);
        }
        assert_eq!(arm.wants(), 0);
        let shot = rx.try_recv().unwrap();
        assert!(matches!(shot, Shot::Missing(ref m) if m.contains("60 presents")));
    }

    #[test]
    fn arm_burst_keeps_armed_until_remaining_hits_zero() {
        let arm = Arm::new();
        let (tx, rx) = sync_channel(4);
        let req = arm.arm(tx, 3);
        arm.hand(req, || Shot::Missing("f0".into()), false);
        assert_ne!(arm.wants(), 0);
        arm.hand(req, || Shot::Missing("f1".into()), false);
        assert_ne!(arm.wants(), 0);
        arm.hand(req, || Shot::Missing("f2".into()), false);
        assert_eq!(arm.wants(), 0);
        assert!(rx.try_recv().is_ok());
        assert!(rx.try_recv().is_ok());
        assert!(rx.try_recv().is_ok());
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn visual_tour_line_and_metadata_json_format_cleanly() {
        let snap = BundleSnapshot {
            when: 1_765_843_200,
            burst_requested: 4,
            commit: "abc123",
            gpu: Some("RTX 3080 Ti (12288 MB)".into()),
            output: Some((2560, 1440)),
            hdr: false,
            world: Some(crate::overlay::perf::WorldTelemetry {
                x: -10.5,
                y: 20.25,
                z: 3.5,
                heading_deg: 180.0,
                hour: 14,
                minute: 30,
            }),
            camera: Some(crate::overlay::perf::CameraPose {
                x: -11.0,
                y: 22.0,
                z: 5.0,
                yaw_deg: 175.0,
                pitch_deg: -6.5,
                roll_deg: 0.0,
                fov_deg: 58.0,
            }),
            weather: Some(crate::overlay::perf::WeatherTelemetry {
                weather_hash: Some(0x36A8_3D84),
                next_weather_hash: None,
                interp: Some(0.0),
                rain: Some(0.25),
                cycle_idx: Some(1),
                season_idx: Some(2),
                day_idx: None,
                forced_type_idx: None,
                override_type_idx: None,
            }),
            perf: crate::overlay::perf::ShotPerfStats {
                fps: Some(60.0),
                frame_ms: Some(16.67),
                low1_fps: Some(48.0),
                gpu_busy_pct: Some(85.0),
                vram: None,
                output: (2560, 1440),
            },
            settings_lines: vec!["Upscaler: DLSS".into()],
            visual_tour_line: build_visual_tour_line(
                1_765_843_200,
                Some(crate::overlay::perf::WorldTelemetry {
                    x: -10.5,
                    y: 20.25,
                    z: 3.5,
                    heading_deg: 180.0,
                    hour: 14,
                    minute: 30,
                }),
                Some(crate::overlay::perf::CameraPose {
                    x: -11.0,
                    y: 22.0,
                    z: 5.0,
                    yaw_deg: 175.0,
                    pitch_deg: -6.5,
                    roll_deg: 0.0,
                    fov_deg: 58.0,
                }),
                Some(crate::overlay::perf::WeatherTelemetry {
                    weather_hash: Some(0x36A8_3D84),
                    next_weather_hash: None,
                    interp: Some(0.0),
                    rain: Some(0.25),
                    cycle_idx: Some(1),
                    season_idx: Some(2),
                    day_idx: None,
                    forced_type_idx: None,
                    override_type_idx: None,
                }),
            ),
        };
        let frames = CapturedFrames {
            hero: Err("unit test".into()),
            burst: Vec::new(),
        };
        let scrub = Scrub::from_env(&|_| None);
        let json = metadata_json(&snap, &frames, &[("LARP_TEST".into(), "1".into())], &scrub);
        assert!(json.contains("\"schema\": \"buttercream.bug_bundle.v1\""));
        assert!(json.contains("0x36A83D84"));
        assert!(json.contains("pitch:-6.5"));
        assert!(json.contains("14:30"));
        assert!(snap.visual_tour_line.as_deref().unwrap().contains("exact_z | hide_player"));
    }

    #[test]
    fn zip_writes_valid_headers_and_atomic_write_avoids_overwrite() {
        let mut zip = Zip::new(MAX_ZIP);
        assert!(zip.add("summary.txt", b"Bug bundle test payload repeated repeated repeated"));
        let bytes = zip.finish(1_765_843_200);
        assert_eq!(&bytes[0..4], &0x0403_4b50u32.to_le_bytes());
        let eocd = bytes.len() - 22;
        assert_eq!(&bytes[eocd..eocd + 4], &0x0605_4b50u32.to_le_bytes());

        let dir = std::env::temp_dir().join(format!("larp-bug-bundle-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let first = write_atomic(&dir, 1_765_843_200, &bytes, &on_disk).unwrap();
        let second = write_atomic(&dir, 1_765_843_200, &bytes, &on_disk).unwrap();
        assert_ne!(first, second);
        assert!(first.is_file() && second.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fresh_log_skips_stale_previous_day_play_log() {
        let now = UNIX_EPOCH + std::time::Duration::from_secs(1_800_000_000);
        let stale = now - std::time::Duration::from_secs(86_400);
        let just_before_start = now - std::time::Duration::from_secs(30);
        let after_start = now + std::time::Duration::from_secs(120);
        assert!(!is_fresh_for_session(stale, Some(now)));
        assert!(is_fresh_for_session(just_before_start, Some(now)));
        assert!(is_fresh_for_session(after_start, Some(now)));
        assert!(is_fresh_for_session(stale, None));
    }
}
