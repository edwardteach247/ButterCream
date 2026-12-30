//! The performance panel, in the output's top left corner
//! ([`super::show_in_corner`]): the title's frame rate and frame time over
//! the last second (with the rate frame generation presents at, while it
//! runs, in brackets after the title's) and a graph of the last frames'
//! times, the same pair
//! for the slowest hundredth and thousandth of the last minute's frames and
//! for its longest frame, how busy the card is and what a frame copies, the
//! process's and the card's memory (the card's as use / the limit of the
//! kept textures / budget), what of the card's memory each of the layer's
//! pools holds (`crate::hostmem`), and the host pipelines made and being
//! made. Toggled with F9 (`larp_hle`'s
//! gameinput), shown from the start with `LARP_PERF_OVERLAY=1`. The
//! settings menu, in the middle, shows beside it.
//!
//! Hidden, a present reads one atomic here. Shown, each of the title's
//! frames at the host's present notes its time ([`frame`]), and four times a
//! second the panel is made anew from counts kept elsewhere: atomics, the
//! frame line's per-second figures ([`second`]) and the system's memory
//! queries; no lock of the submission path is taken.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Runtime health of the active frame generator (`57-larp-more-better af6892c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FgHealth {
    Off,
    Active,
    Paused,
    Fallback,
}

impl FgHealth {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Active => "active",
            Self::Paused => "paused",
            Self::Fallback => "fallback",
        }
    }
}

/// Snapshot of active frame-generation health, multiplier, and backend name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FgStatus {
    pub health: FgHealth,
    pub factor: u8,
    pub name: &'static str,
}

pub(crate) enum FgSource {
    Streamline { shown: u32, asked: u32, on: bool },
    Xe { shown: u32, on: bool },
    Skodar { shown: u32, asked: u32 },
    Host(crate::dlssfg::Generator, u32),
    Waiting { asked: u32, name: &'static str },
    Off,
}

pub(crate) fn fg_status_from(source: FgSource) -> FgStatus {
    let active = |shown: u32, name| FgStatus { health: FgHealth::Active, factor: shown.min(255) as u8, name };
    let paused = |asked: u32, name| FgStatus { health: FgHealth::Paused, factor: (asked.min(5) + 1) as u8, name };
    match source {
        FgSource::Streamline { shown, .. } if shown > 1 => active(shown, "DLSS"),
        FgSource::Streamline { asked, on: true, .. } if asked > 0 => {
            FgStatus { health: FgHealth::Fallback, factor: 1, name: "DLSS" }
        }
        FgSource::Streamline { asked, .. } if asked > 0 => paused(asked, "DLSS"),
        FgSource::Xe { shown, .. } if shown > 1 => active(shown, "XeSS"),
        FgSource::Xe { on: true, .. } => paused(1, "XeSS"),
        FgSource::Skodar { shown, .. } if shown > 1 => active(shown, crate::dlssfg::Generator::Skodar.name()),
        FgSource::Skodar { asked, .. } if asked > 0 => paused(asked, crate::dlssfg::Generator::Skodar.name()),
        FgSource::Host(g, each) if each > 0 => active(each.saturating_add(1), g.name()),
        FgSource::Waiting { asked, name } if asked > 0 => paused(asked, name),
        _ => FgStatus { health: FgHealth::Off, factor: 1, name: "" },
    }
}

/// Queries the current live frame-generation health across Streamline, XeSS-FG, Skodar, and host FG.
pub fn fg_status() -> FgStatus {
    let source = if crate::slfg::live() {
        FgSource::Streamline {
            shown: crate::slfg::shown_per_frame(),
            asked: crate::dlssfg::asked_count(),
            on: crate::slfg::asked_per_frame() > 1,
        }
    } else if crate::xefg::presents() || crate::xefg::on() {
        FgSource::Xe {
            shown: if crate::xefg::presents() { crate::xefg::shown_each() } else { 1 },
            on: crate::xefg::on(),
        }
    } else {
        match crate::dlssfg::running() {
            Some(crate::dlssfg::Generator::Skodar) => FgSource::Skodar {
                shown: crate::skodar::shown_each(),
                asked: crate::dlssfg::asked_count(),
            },
            Some(g) => FgSource::Host(g, crate::dlssfg::generated_each()),
            None => {
                let asked = crate::dlssfg::asked_count();
                if asked > 0 {
                    FgSource::Waiting {
                        asked,
                        name: crate::dlssfg::requested_name(),
                    }
                } else {
                    FgSource::Off
                }
            }
        }
    };
    fg_status_from(source)
}

/// Honest compact FG status pill for sleek/hero F9 overlays when FG is requested
/// but not actively generating (`generation().0 <= 1`), styled with ButterCream tokens.
pub(super) fn fg_pill_for(
    fg: FgStatus,
    upscaler_on: bool,
    pal: &super::OverlayPalette,
) -> Option<(String, [u8; 3])> {
    match fg.health {
        FgHealth::Off | FgHealth::Active => None,
        FgHealth::Paused if !upscaler_on => Some(("FG off (upscaler off)".to_owned(), pal.warn)),
        FgHealth::Paused => Some((format!("FG {}x (waiting)", fg.factor.max(2)), pal.warn)),
        FgHealth::Fallback => Some(("FG fallback".to_owned(), pal.danger)),
    }
}

/// Detailed FG status label for Full F9, classic F9 (`COLUMNS = 30`), and screenshot telemetry.
pub(crate) fn fg_detail_for(
    fg: FgStatus,
    upscaler_on: bool,
    pal: &super::OverlayPalette,
) -> Option<(String, [u8; 3])> {
    match fg.health {
        FgHealth::Off => None,
        FgHealth::Active => Some((format!("{} {}x", fg.name, fg.factor.max(2)), pal.ok)),
        FgHealth::Paused if !upscaler_on => {
            Some((format!("{} {}x (no upscaler)", fg.name, fg.factor.max(2)), pal.warn))
        }
        FgHealth::Paused => Some((format!("{} {}x (waiting)", fg.name, fg.factor.max(2)), pal.warn)),
        FgHealth::Fallback => Some((format!("{} fallback", fg.name), pal.danger)),
    }
}

/// Compact DLSS 5 NR F9 badge mapped strictly to Whipped ButterCream status colors.
/// Emits `None` when OFF, waiting, or unavailable so F9 stays uncluttered.
pub(super) fn dlssnr_badge_for(
    state: crate::dlssnr::StatusKind,
    pal: &super::OverlayPalette,
) -> Option<(&'static str, [u8; 3])> {
    match state {
        crate::dlssnr::StatusKind::Active => Some(("DLSS5", pal.ok)),
        crate::dlssnr::StatusKind::DisabledOom => Some(("DLSS5 OOM", pal.danger)),
        crate::dlssnr::StatusKind::SkippedFgConflict => Some(("DLSS5 FG?", pal.warn)),
        _ => None,
    }
}

/// Live DLSS 5 NR badge for F9 panels (~0 ns two-atomic fast path when OFF).
pub(super) fn dlssnr_badge() -> Option<(&'static str, [u8; 3])> {
    if !crate::dlssnr::enabled() && !crate::dlssnr::oom_tripped() {
        return None;
    }
    let pal = super::palette();
    dlssnr_badge_for(crate::dlssnr::status().state, &pal)
}

/// Mean absolute frame-to-frame delta (ms) over valid samples (`57-larp-more-better af6892c`).
pub fn jitter_ms(samples: impl IntoIterator<Item = f32>) -> f32 {
    let mut prev: Option<f32> = None;
    let mut sum = 0.0f64;
    let mut pairs = 0u64;
    for ms in samples {
        if !ms.is_finite() || ms <= 0.0 {
            continue;
        }
        if let Some(p) = prev {
            sum += f64::from((ms - p).abs());
            pairs += 1;
        }
        prev = Some(ms);
    }
    if pairs > 0 { (sum / pairs as f64) as f32 } else { 0.0 }
}

/// Last completed CPU frame time (excluding present wait) from `larp_core::flight`.
pub fn cpu_frame_ms() -> Option<f32> {
    let ms = larp_core::flight::last_cpu_ms();
    (ms.is_finite() && ms > 0.0).then_some(ms)
}

/// Warmup duration after leaving a loading screen before 1% / 0.1% lows resume accumulating.
pub(super) const WARMUP_AFTER_LOAD: Duration = Duration::from_secs(2);
static LOADING: AtomicBool = AtomicBool::new(false);
static LOADING_EPOCH: AtomicU32 = AtomicU32::new(0);

/// Pauses and clears 1% / 0.1% low windows while `loading` is true, and triggers a
/// 2 s warmup window when loading finishes (`57-larp-more-better af6892c`).
pub fn set_loading(loading: bool) {
    if LOADING.swap(loading, Ordering::AcqRel) != loading {
        LOADING_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
}

/// Whether the title is currently flagged as loading (1% low sampling paused).
#[inline]
pub fn is_loading() -> bool {
    LOADING.load(Ordering::Acquire)
}

#[inline]
pub(super) fn loading_epoch() -> u32 {
    LOADING_EPOCH.load(Ordering::Acquire)
}

/// Tracks loading transitions and the 2 s post-load warmup for 1% / 0.1% low sampling.
#[derive(Clone, Copy, Debug)]
struct LowGate {
    epoch: u32,
    warmup_until: Option<Instant>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LowGateStep {
    cleared: bool,
    record: bool,
    label: Option<&'static str>,
}

impl LowGate {
    fn new(epoch: u32) -> Self {
        Self { epoch, warmup_until: None }
    }

    fn observe(&mut self, now: Instant, loading: bool, epoch: u32) -> LowGateStep {
        let mut cleared = false;
        if loading || epoch != self.epoch {
            cleared = true;
            self.epoch = epoch;
            self.warmup_until = if loading { None } else { Some(now + WARMUP_AFTER_LOAD) };
        }
        if loading {
            return LowGateStep { cleared, record: false, label: Some("loading") };
        }
        if let Some(until) = self.warmup_until {
            if now < until {
                return LowGateStep { cleared, record: false, label: Some("warmup") };
            }
            self.warmup_until = None;
            cleared = true;
        }
        LowGateStep { cleared, record: true, label: None }
    }
}

/// Latency telemetry source reported to the F9 Full panel (`02-larpcity #6897`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LatencySource {
    None = 0,
    PresentQueue = 1,
    Reflex = 2,
    Streamline = 3,
}

impl LatencySource {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::PresentQueue,
            2 => Self::Reflex,
            3 => Self::Streamline,
            _ => Self::None,
        }
    }
}

/// Lock-free sampled latency snapshot (`#6897`):
/// - `LATENCY_META`: bits 0..2 = `LatencySource`, bits 2..32 = OS queue time in 0.1 ms units,
///   bits 32..64 = total PC/display latency in 0.1 ms units.
static LATENCY_META: AtomicU64 = AtomicU64::new(0);

/// Publishes sampled Reflex NVAPI, Streamline, or OS-queue frame latency (milliseconds)
/// for the F9 Full overlay (`02-larpcity 330871d2` `#6897`). Lock-free relaxed store.
pub fn record_latency(source: LatencySource, total_ms: f32, os_queue_ms: f32) {
    if source == LatencySource::None || !total_ms.is_finite() || total_ms <= 0.0 {
        return;
    }
    let tot10 = (total_ms.clamp(0.0, 9999.9) * 10.0).round() as u64;
    let q10 = if os_queue_ms.is_finite() && os_queue_ms >= 0.0 {
        (os_queue_ms.clamp(0.0, 9999.9) * 10.0).round() as u64
    } else {
        0
    };
    let packed = (tot10 << 32) | ((q10 & 0x3fff_ffff) << 2) | u64::from(source as u8);
    LATENCY_META.store(packed, Ordering::Relaxed);
}

/// Fallback present-queue timing sample from `host.rs` when neither Reflex NVAPI nor
/// Streamline has published a newer hardware latency sample.
pub(crate) fn record_present_queue_ms(queue_ms: f32) {
    let cur = LATENCY_META.load(Ordering::Relaxed);
    let src = LatencySource::from_u8((cur & 3) as u8);
    if matches!(src, LatencySource::Reflex | LatencySource::Streamline) {
        return;
    }
    if queue_ms.is_finite() && queue_ms > 0.0 {
        record_latency(LatencySource::PresentQueue, queue_ms, queue_ms);
    }
}

fn latency_snapshot() -> Option<(LatencySource, f32, f32)> {
    let packed = LATENCY_META.load(Ordering::Relaxed);
    let src = LatencySource::from_u8((packed & 3) as u8);
    if src == LatencySource::None {
        return None;
    }
    let total_ms = (packed >> 32) as f32 / 10.0;
    let queue_ms = ((packed >> 2) & 0x3fff_ffff) as f32 / 10.0;
    Some((src, total_ms, queue_ms))
}

/// DXGI swap-chain presentation composition state (`-1` unknown, `0` desktop composed,
/// `1` hardware overlay, `2` hardware independent flip, `3` composition failure).
static FLIP_DXGI: AtomicIsize = AtomicIsize::new(-1);
/// Streamline RSYNC `fullscreen iFlip is <0|1>` report (`45-larp-frontier ae94d13`):
/// `1` independent flip, `0` desktop composed, `-1` unset. Wins over DXGI when Streamline
/// proxies the swap chain (DXGI `GetFrameStatisticsMedia` does not answer through Streamline).
static FLIP_SL: AtomicIsize = AtomicIsize::new(-1);

/// Records Streamline's RSYNC independent-flip state (`45-larp-frontier ae94d13`).
pub fn flip_from_streamline(independent: bool) {
    let v = isize::from(independent);
    if FLIP_SL.swap(v, Ordering::Relaxed) != v {
        tracing::info!(independent, "swap chain: presentation flip mode (Streamline RSYNC)");
    }
}

/// Parses Streamline's RSYNC log line (`"... fullscreen iFlip is 1"` / `"0"`).
pub fn parse_streamline_iflip_line(text: &str) -> Option<bool> {
    let at = text.find("fullscreen iFlip is ")?;
    match text[at + 20..].trim_start().as_bytes().first() {
        Some(b'1') => Some(true),
        Some(b'0') => Some(false),
        _ => None,
    }
}

/// Samples DXGI `IDXGISwapChainMedia::GetFrameStatisticsMedia` at most once per second
/// when the F9 Full panel is visible (zero cost while hidden).
pub(crate) fn sample_dxgi_flip(swap_chain: &windows::Win32::Graphics::Dxgi::IDXGISwapChain3) {
    if !full_visible() {
        return;
    }
    static LAST_NS: AtomicU64 = AtomicU64::new(0);
    let now_ns = crate::host::now_us().saturating_mul(1000);
    let prev = LAST_NS.load(Ordering::Relaxed);
    if now_ns.saturating_sub(prev) < 1_000_000_000 {
        return;
    }
    if LAST_NS
        .compare_exchange(prev, now_ns, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    use windows::Win32::Graphics::Dxgi::{DXGI_FRAME_STATISTICS_MEDIA, IDXGISwapChainMedia};
    use windows::core::Interface;
    let Ok(media) = swap_chain.cast::<IDXGISwapChainMedia>() else {
        return;
    };
    let mut stats = DXGI_FRAME_STATISTICS_MEDIA::default();
    // SAFETY: valid swap-chain media interface and properly sized output struct.
    if unsafe { media.GetFrameStatisticsMedia(&mut stats) }.is_ok() {
        FLIP_DXGI.store(stats.ApprovedPresentDuration as isize * 0 + stats.CompositionMode.0 as isize, Ordering::Relaxed);
    }
}

/// World position, heading (degrees), and game time of day (`HH:MM`) for the Full F9 panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldTelemetry {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub heading_deg: f32,
    pub hour: u32,
    pub minute: u32,
}

/// Read-only live weather snapshot for diagnostics/bug bundles (no mutex locks).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WeatherTelemetry {
    pub weather_hash: Option<u32>,
    pub next_weather_hash: Option<u32>,
    pub interp: Option<f32>,
    pub rain: Option<f32>,
    pub cycle_idx: Option<u32>,
    pub season_idx: Option<u32>,
    pub day_idx: Option<u32>,
    pub forced_type_idx: Option<i32>,
    pub override_type_idx: Option<i32>,
}

/// Actual rendered camera pose in world space (`Pos` + orientation + vertical FOV)
/// for Full F9 debug/viewpoint alignment (`CamPos`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPose {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
}

/// Converts a RAGE camera-to-world matrix (rows: `right`, `up`, `back`, `pos`) and vertical
/// FOV (degrees) into a validated [`CameraPose`], rejecting non-finite or non-orthonormal data.
pub fn camera_pose_from_matrix(matrix: [[f32; 4]; 4], fov_deg: f32) -> Option<CameraPose> {
    let axis = |i: usize| [matrix[i][0], matrix[i][1], matrix[i][2]];
    let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
    if ![right, up, back, at].iter().flatten().all(|v| v.is_finite())
        || !fov_deg.is_finite()
        || !(1.0..=170.0).contains(&fov_deg)
    {
        return None;
    }
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if (dot(right, right) - 1.0).abs() > 0.05
        || (dot(up, up) - 1.0).abs() > 0.05
        || (dot(back, back) - 1.0).abs() > 0.05
    {
        return None;
    }
    // Look direction is `-back` in right-handed Z-up RAGE camera matrices.
    let (fx, fy, fz) = (-back[0], -back[1], -back[2]);
    let horiz = (fx * fx + fy * fy).sqrt();
    // Match `vehicle::world_telemetry` heading convention: 0° = +Y (North), CCW positive.
    let yaw_deg = if horiz > 1e-4 {
        (-fx).atan2(fy).to_degrees().rem_euclid(360.0)
    } else {
        0.0
    };
    let pitch_deg = fz.atan2(horiz).to_degrees();
    // Roll angle of camera `right` relative to horizontal world right.
    let world_up = [0.0f32, 0.0, 1.0];
    let flat_rx = fy * world_up[2] - fz * world_up[1];
    let flat_ry = fz * world_up[0] - fx * world_up[2];
    let flat_rz = fx * world_up[1] - fy * world_up[0];
    let flat_len = (flat_rx * flat_rx + flat_ry * flat_ry + flat_rz * flat_rz).sqrt();
    let roll_deg = if flat_len > 1e-4 {
        let fr = [flat_rx / flat_len, flat_ry / flat_len, flat_rz / flat_len];
        let sin_r = dot(up, fr);
        let cos_r = dot(right, fr);
        sin_r.atan2(cos_r).to_degrees()
    } else {
        0.0
    };
    Some(CameraPose {
        x: at[0],
        y: at[1],
        z: at[2],
        yaw_deg,
        pitch_deg,
        roll_deg,
        fov_deg,
    })
}

static CAMERA_POSE_SAMPLE: std::sync::Mutex<Option<(Instant, CameraPose)>> =
    std::sync::Mutex::new(None);
static CAMERA_READER: OnceLock<fn() -> Option<CameraPose>> = OnceLock::new();

/// Publishes the active camera pose from `dlssfg::camera_now()` (called only while Full F9 is open).
pub(crate) fn record_camera_pose(matrix: [[f32; 4]; 4], fov_deg: f32) {
    let Some(pose) = camera_pose_from_matrix(matrix, fov_deg) else {
        return;
    };
    *CAMERA_POSE_SAMPLE.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), pose));
}

/// Registers a fallback camera pose reader used when no upscaler/FG calls `dlssfg::camera_now()`.
pub fn set_camera_reader(reader: fn() -> Option<CameraPose>) {
    let _ = CAMERA_READER.set(reader);
}

/// Returns the latest camera pose (prefers fresh `dlssfg::camera_now()` sample, else fallback reader).
pub(crate) fn camera_pose() -> Option<CameraPose> {
    if let Some((at, pose)) = *CAMERA_POSE_SAMPLE.lock().unwrap_or_else(|e| e.into_inner())
        && at.elapsed() <= Duration::from_millis(500)
    {
        return Some(pose);
    }
    CAMERA_READER.get().and_then(|f| f())
}

/// System-wide physical memory usage `(used_gb, total_gb, pct)` via `GlobalMemoryStatusEx`.
pub(super) fn system_ram() -> Option<(f64, f64, f32)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: properly sized `MEMORYSTATUSEX`.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 || status.ullTotalPhys == 0 {
        return None;
    }
    let total = status.ullTotalPhys as f64;
    let avail = status.ullAvailPhys.min(status.ullTotalPhys) as f64;
    let used = total - avail;
    let gb = f64::from(1u32 << 30);
    Some((used / gb, total / gb, ((used / total) * 100.0).clamp(0.0, 100.0) as f32))
}

static WORLD_READER: OnceLock<fn() -> Option<WorldTelemetry>> = OnceLock::new();
static WEATHER_READER: OnceLock<fn() -> Option<WeatherTelemetry>> = OnceLock::new();

/// Registers the reader queried at 4 Hz only while the Full F9 panel is visible.
pub fn set_world_reader(reader: fn() -> Option<WorldTelemetry>) {
    let _ = WORLD_READER.set(reader);
}

/// Registers a lock-free read-only weather snapshot reader for diagnostic bug bundles.
pub fn set_weather_reader(reader: fn() -> Option<WeatherTelemetry>) {
    let _ = WEATHER_READER.set(reader);
}

/// Size of the F9 performance panel (`Off`, `Small` painted compact card, `Full` painted dashboard,
/// or `Medium` classic text-grid fallback / F2 Advisor-only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Size {
    Off,
    Small,
    Full,
    Medium,
}

/// Visual style of the Simple/Small F9 bar (`LARP_PANEL_STYLE=sleek|classic`).
/// `Sleek` renders the GDI dark-glass 1-line telemetry pill (`overlay/painted`);
/// `Classic` uses the monospace panel.
static PANEL_STYLE: AtomicU8 = AtomicU8::new(u8::MAX);
const STYLE_SLEEK: u8 = 0;
const STYLE_CLASSIC: u8 = 1;

fn sleek_bar_enabled() -> bool {
    let mut s = PANEL_STYLE.load(Ordering::Relaxed);
    if s == u8::MAX {
        s = match std::env::var("LARP_PANEL_STYLE").ok().as_deref().map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("classic") || v.eq_ignore_ascii_case("text") => STYLE_CLASSIC,
            _ => STYLE_SLEEK,
        };
        PANEL_STYLE.store(s, Ordering::Relaxed);
    }
    s == STYLE_SLEEK
}

/// Switches the F9 Simple/Small bar between `"sleek"` (painted dark-glass pill) and `"classic"`.
pub fn set_panel_style(style: &str) {
    let next = if style.trim().eq_ignore_ascii_case("classic") || style.trim().eq_ignore_ascii_case("text") {
        STYLE_CLASSIC
    } else {
        STYLE_SLEEK
    };
    PANEL_STYLE.store(next, Ordering::Relaxed);
    super::painted::sized(size());
}

pub fn panel_style() -> &'static str {
    if sleek_bar_enabled() { "sleek" } else { "classic" }
}

/// Latest GPU edge and hotspot temperatures in °C (`i32::MIN` = unavailable).
static GPU_EDGE_C: AtomicI32 = AtomicI32::new(i32::MIN);
static GPU_HOTSPOT_C: AtomicI32 = AtomicI32::new(i32::MIN);

pub(crate) fn set_gpu_temps(edge: Option<i32>, hotspot: Option<i32>) {
    GPU_EDGE_C.store(edge.unwrap_or(i32::MIN), Ordering::Relaxed);
    GPU_HOTSPOT_C.store(hotspot.unwrap_or(i32::MIN), Ordering::Relaxed);
}

pub(crate) fn gpu_temps() -> (Option<i32>, Option<i32>) {
    let read = |a: &AtomicI32| {
        let v = a.load(Ordering::Relaxed);
        (v != i32::MIN).then_some(v)
    };
    (read(&GPU_EDGE_C), read(&GPU_HOTSPOT_C))
}

/// Returns `(multiplier, unused, amd_fg, streamline)` for the painted sleek F9 bar.
pub(crate) fn generation() -> (u32, bool, bool, bool) {
    let sl = crate::slfg::live();
    let sl_mult = if sl {
        crate::slfg::shown_per_frame().max(crate::slfg::asked_per_frame())
    } else {
        1
    };
    let each = crate::dlssfg::generated_each();
    let times = if sl && sl_mult > 1 {
        sl_mult
    } else if each > 0 {
        each + 1
    } else if crate::xefg::presents() {
        crate::xefg::shown_each()
    } else {
        1
    };
    let amd = crate::dlssfg::running() == Some(crate::dlssfg::Generator::Fsr);
    (times, false, amd, sl)
}

/// Frame-time threshold (ms) at or above which a sample is treated as an
/// OS / Alt-Tab / modal pause and excluded from 1% / 0.1% low calculations.
pub(super) const PAUSE_THRESHOLD_MS: f32 = 417.0;
/// Number of post-pause settle frames excluded alongside each pause sample
/// so resume spikes do not poison the rolling 1% / 0.1% low window.
pub(super) const PAUSE_SETTLE_FRAMES: u8 = 3;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PauseFilter {
    settle_remaining: u8,
}

impl PauseFilter {
    #[inline]
    pub(super) fn accept(&mut self, ms: f32) -> bool {
        if !ms.is_finite() || ms <= 0.0 {
            return false;
        }
        if ms >= PAUSE_THRESHOLD_MS {
            self.settle_remaining = PAUSE_SETTLE_FRAMES;
            return false;
        }
        if self.settle_remaining > 0 {
            self.settle_remaining -= 1;
            return false;
        }
        true
    }

    #[inline]
    pub(super) fn reset(&mut self) {
        self.settle_remaining = 0;
    }
}

/// Computes `[1% low ms, 0.1% low ms, longest ms]` from a frame-time iterator (needs >= 100 valid samples).
/// Excludes `>= 417 ms` OS / Alt-Tab / modal pauses plus a 3-frame post-pause settle window.
pub(crate) fn frame_lows(iter: impl Iterator<Item = f32>) -> Option<[f32; 3]> {
    let mut filter = PauseFilter::default();
    let mut times: Vec<f32> = iter.filter(|&ms| filter.accept(ms)).collect();
    if times.len() < 100 {
        return None;
    }
    let k1 = ((times.len() as f32 * 0.01).ceil() as usize).max(1).min(times.len());
    let k01 = ((times.len() as f32 * 0.001).ceil() as usize).max(1).min(k1);
    times.select_nth_unstable_by(k1 - 1, |a, b| b.total_cmp(a));
    let l1 = times[..k1].iter().sum::<f32>() / k1 as f32;
    times[..k1].select_nth_unstable_by(k01 - 1, |a, b| b.total_cmp(a));
    let l01 = times[..k01].iter().sum::<f32>() / k01 as f32;
    let longest = times[..k01].iter().copied().fold(0.0f32, f32::max);
    Some([l1, l01, longest])
}

/// Mode of the F9 panel: 0 = Off, 1 = Simple, 2 = Full.
/// Stored as `toggles`, where `toggles % 3` is the current mode.
static TOGGLES: AtomicU32 = AtomicU32::new(UNREAD);
const UNREAD: u32 = u32::MAX;
/// Live Bottleneck Advisor (F2) toggle: appends plain-English diagnostics (or shows alone when F9 is off).
static ADVISOR: AtomicBool = AtomicBool::new(false);
/// Epoch incremented by `reset_lows()` (`F9+R`) so the 1%/0.1%/worst minute window clears immediately.
static RESET_EPOCH: AtomicU32 = AtomicU32::new(0);

/// [`TOGGLES`], read from the environment the first time.
fn toggles() -> u32 {
    let t = TOGGLES.load(Ordering::Acquire);
    if t != UNREAD {
        return t;
    }
    let init = match std::env::var("LARP_PERF_OVERLAY") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" => 0,
            "1" | "simple" | "compact" => 1,
            _ => 2,
        },
        Err(_) => 0,
    };
    let _ = TOGGLES.compare_exchange(UNREAD, init, Ordering::AcqRel, Ordering::Acquire);
    TOGGLES.load(Ordering::Acquire)
}

fn mode() -> u32 {
    toggles() % 3
}

/// Active painted-bar size (`Small` on sleek Simple without Advisor, `Full` on sleek Full).
pub(crate) fn size() -> Size {
    match mode() {
        0 => Size::Off,
        1 if sleek_bar_enabled() && !ADVISOR.load(Ordering::Acquire) => Size::Small,
        2 if sleek_bar_enabled() => Size::Full,
        _ => Size::Medium,
    }
}

/// Whether the painted F9 Full dashboard is currently active (gates 1 Hz thread sampler).
pub(super) fn full_painted_visible() -> bool {
    size() == Size::Full
}

#[inline]
pub(super) fn reset_epoch() -> u32 {
    RESET_EPOCH.load(Ordering::Acquire)
}

#[inline]
pub(super) fn advisor_enabled() -> bool {
    ADVISOR.load(Ordering::Acquire)
}

/// Returns `(copied_mb, prep_ms)` from the latest 1 s host meter sample when available.
pub(super) fn meter_extras() -> (Option<f32>, Option<f32>) {
    let copied = f32::from_bits(COPIED.load(Ordering::Relaxed));
    let prep = f32::from_bits(PREP_MS.load(Ordering::Relaxed));
    (
        (copied.is_finite() && copied >= 0.0).then_some(copied),
        (prep.is_finite() && prep >= 0.0).then_some(prep),
    )
}

/// 1 Hz throttled DXGI `QueryVideoMemoryInfo` cache shared by painted Full and classic panels.
pub(super) fn cached_vram() -> Option<[[u64; 4]; 2]> {
    use std::sync::Mutex;
    static VRAM_CACHE: Mutex<(Option<Instant>, Option<[[u64; 4]; 2]>)> = Mutex::new((None, None));
    let mut cache = VRAM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let t = Instant::now();
    let due = cache
        .0
        .is_none_or(|prev| t.saturating_duration_since(prev) >= Duration::from_secs(1));
    if due {
        cache.1 = crate::host::host().and_then(|h| h.video_memory_groups());
        cache.0 = Some(t);
    }
    cache.1
}

pub(super) fn effective_output_size() -> Option<(u32, u32)> {
    let (gw, gh) = (GAME_W.load(Ordering::Relaxed), GAME_H.load(Ordering::Relaxed));
    let (ow, oh) = if gw > 0 && gh > 0 {
        (gw, gh)
    } else {
        (OUTPUT_W.load(Ordering::Relaxed), OUTPUT_H.load(Ordering::Relaxed))
    };
    (ow > 0 && oh > 0).then_some((ow, oh))
}

pub(super) fn latency_text(pal: &super::OverlayPalette) -> Option<(String, [u8; 3])> {
    let (src, total_ms, queue_ms) = latency_snapshot()?;
    let text = match src {
        LatencySource::Reflex if queue_ms > 0.05 => format!("{total_ms:.1}ms (Q {queue_ms:.1})"),
        LatencySource::Reflex => format!("{total_ms:.1}ms (RFX)"),
        LatencySource::Streamline if queue_ms > 0.05 => format!("{total_ms:.1}ms (SL {queue_ms:.1})"),
        LatencySource::Streamline => format!("{total_ms:.1}ms (SL)"),
        LatencySource::PresentQueue => format!("{queue_ms:.1}ms (OS Q)"),
        LatencySource::None => return None,
    };
    let col = if total_ms <= 20.0 {
        pal.ok
    } else if total_ms <= 45.0 {
        pal.accent
    } else {
        pal.danger
    };
    Some((text, col))
}

pub(super) fn shown_text(pal: &super::OverlayPalette) -> Option<(String, [u8; 3])> {
    let sl = FLIP_SL.load(Ordering::Relaxed);
    let dxgi = FLIP_DXGI.load(Ordering::Relaxed);
    let (text, col) = match sl {
        1 => ("iFlip (SL)", pal.ok),
        0 => ("composed (SL)", pal.warn),
        _ => match dxgi {
            2 => ("iFlip", pal.ok),
            1 => ("overlay", pal.accent),
            0 => ("composed", pal.warn),
            3 => ("comp fail", pal.danger),
            _ => return None,
        },
    };
    Some((text.to_owned(), col))
}

pub(super) fn pad_text(pal: &super::OverlayPalette) -> Option<(String, [u8; 3])> {
    let (text, tone) = pad_line(PAD_STATE.load(Ordering::Relaxed))?;
    let col = match tone {
        super::Tone::Rgb(c) => c,
        super::Tone::Later => pal.warn,
        super::Tone::Value => pal.accent,
        _ => pal.fg,
    };
    Some((text, col))
}

pub(crate) fn world_telemetry() -> Option<WorldTelemetry> {
    WORLD_READER.get().and_then(|f| f())
}

pub(crate) fn weather_telemetry() -> Option<WeatherTelemetry> {
    WEATHER_READER.get().and_then(|f| f())
}

/// Concise Bottleneck Advisor items `(label, value, color)` for the painted Full F9 card.
pub(super) fn advisor_summary(
    fps: f32,
    _ms: f32,
    busy: f32,
    making: u64,
    vram: Option<[[u64; 4]; 2]>,
    pal: &super::OverlayPalette,
) -> Vec<(&'static str, String, [u8; 3])> {
    let mut out = Vec::new();
    if let Some(left) = sampler::commit_left_gb_pub()
        && left < 2.0
    {
        out.push(("LOW COMMIT", format!("{left:.1} GB free"), pal.danger));
    }
    if let Some(g) = vram {
        if g[1][0] > 0 && (g[1][1] as f64) >= (g[1][0] as f64) * 0.90 {
            out.push((
                "SHARED VRAM",
                format!("{:.1}/{:.1} GB", g[1][1] as f64 / f64::from(1u32 << 30), g[1][0] as f64 / f64::from(1u32 << 30)),
                pal.danger,
            ));
        }
        if g[0][1] > g[0][0] {
            out.push(("OVER VRAM", "Lower tex detail".to_owned(), pal.danger));
        }
    }
    if making > 0 {
        out.push(("SHADERS", format!("{making} compiling"), pal.warn));
    }
    let cap = crate::framecap::cap_fps() as f32;
    if cap > 0.0 && fps >= cap * 0.95 {
        out.push(("LIMIT", format!("Frame cap ({cap:.0})"), pal.ok));
    } else if !busy.is_nan() && busy > 90.0 {
        out.push(("LIMIT", format!("GPU bound ({busy:.0}%)"), pal.danger));
    } else if !busy.is_nan() && busy > 50.0 {
        out.push(("LIMIT", format!("GPU busy ({busy:.0}%)"), pal.warn));
    } else if !busy.is_nan() && busy > 0.0 {
        out.push(("LIMIT", format!("CPU bound (GPU {busy:.0}%)"), pal.accent));
    }
    if out.is_empty() {
        out.push(("STATUS", "Healthy / balanced".to_owned(), pal.ok));
    }
    out
}

/// Whether the corner overlay (F9 Simple/Full or F2 Advisor) is visible.
#[inline]
pub(crate) fn visible() -> bool {
    mode() != 0 || ADVISOR.load(Ordering::Acquire)
}

/// Whether the F9 Full panel is active (gates 1 Hz thread/NVML samplers and camera pose publish).
pub(crate) fn full_visible() -> bool {
    mode() == 2
}

/// Cycles F9 performance panel: Off -> Simple -> Full -> Off.
pub fn toggle() {
    toggles();
    let _sampler = sampler::lock();
    let next = TOGGLES.fetch_add(1, Ordering::AcqRel).wrapping_add(1) % 3;
    super::painted::sized(size());
    if next == 0 && !ADVISOR.load(Ordering::Acquire) {
        super::hide_corner();
    }
}

/// Sets F9 performance panel mode directly (`0` = Off, `1` = Compact, `2` = Full; `Q-0.7`).
pub fn set_mode(new_mode: u8) {
    let clamped = u32::from(new_mode.min(2));
    let _sampler = sampler::lock();
    TOGGLES.store(clamped, Ordering::Release);
    super::painted::sized(size());
    if clamped == 0 && !ADVISOR.load(Ordering::Acquire) {
        super::hide_corner();
    }
}

/// Returns the current F9 overlay mode (`0` = Off, `1` = Compact, `2` = Full).
pub fn current_mode() -> u8 {
    mode() as u8
}

/// Toggles the F2 Live Bottleneck Advisor overlay.
pub fn toggle_advisor() {
    toggles();
    let _sampler = sampler::lock();
    let now = !ADVISOR.fetch_xor(true, Ordering::AcqRel);
    super::painted::sized(size());
    if !now && mode() == 0 {
        super::hide_corner();
    }
}

/// Resets the 1% / 0.1% low and worst frame-time history (`F9+R`).
pub fn reset_lows() {
    RESET_EPOCH.fetch_add(1, Ordering::Release);
    let sz = size();
    if matches!(sz, Size::Small | Size::Full) {
        super::painted::sized(Size::Off);
        super::painted::sized(sz);
    }
}

/// Sets the F9 overlay corner (`F9+Arrows`: tl/tr/bl/br).
pub fn set_corner(right: bool, bottom: bool) {
    super::copy::set_corner(right, bottom);
    let corner = match (right, bottom) {
        (false, false) => "top-left",
        (true, false) => "top-right",
        (false, true) => "bottom-left",
        (true, true) => "bottom-right",
    };
    super::panels::set("panel_corner", corner);
}

/// Steps the F9 overlay scale up or down (`F9+Plus` / `F9+Minus`).
pub fn step_scale(delta: i32) {
    super::copy::step_scale(delta);
    let cur = (super::panels::scale() * 100.0).round() as i32;
    let next = (cur + delta * 10).clamp(50, 200);
    super::panels::set("panel_scale", &next.to_string());
}

/// Swap chain presents so far, on either path (the title's frames, and
/// frame generation's own with them).
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// A swap chain present was made.
pub(crate) fn presented() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// The presents counted so far (`#5120`).
#[cfg(test)]
pub(crate) fn presents() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

/// Additional frames presented by Streamline / Skodar frame generation on a single present.
pub(crate) fn presented_more(count: u64) {
    if count != 0 {
        PRESENTS.fetch_add(count, Ordering::Relaxed);
    }
}

/// The frame line's figures of its last second, as f32 bits (NaN before
/// the first): the card's busy share in percent, and the megabytes of title
/// memory a frame copied.
static BUSY: AtomicU32 = AtomicU32::new(u32::MAX);
static COPIED: AtomicU32 = AtomicU32::new(u32::MAX);
static PREP_MS: AtomicU32 = AtomicU32::new(u32::MAX);
static OUTPUT_W: AtomicU32 = AtomicU32::new(0);
static OUTPUT_H: AtomicU32 = AtomicU32::new(0);
static GAME_W: AtomicU32 = AtomicU32::new(0);
static GAME_H: AtomicU32 = AtomicU32::new(0);

/// Live controller kind & battery readout (`04-jaxe`, updated by `padcfg` every 5 s):
/// `u32::MAX` = no pad; low byte = percent (255 unknown), bits 8..12 = power
/// (1 battery, 2 charging, 3 full, 4 wired), bits 12..16 = kind (1 Xbox, 2 PS, 3 other/Switch),
/// bit 16 = approximate XInput tier.
static PAD_STATE: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn set_pad(value: u32) {
    PAD_STATE.store(value, Ordering::Relaxed);
}

fn pad_line(v: u32) -> Option<(String, super::Tone)> {
    use super::Tone;
    if v == u32::MAX {
        return None;
    }
    let kind = match (v >> 12) & 0xF {
        1 => "XBOX",
        2 => "PS",
        _ => "PAD",
    };
    let percent = v & 0xFF;
    let power = (v >> 8) & 0xF;
    let mut text = kind.to_owned();
    if percent <= 100 {
        text.push_str(&format!(" {}{percent}%", if v & (1 << 16) != 0 { "~" } else { "" }));
    }
    match power {
        2 => text.push_str(" CHG"),
        3 => text.push_str(" FULL"),
        4 => text.push_str(" WIRED"),
        _ => {}
    }
    let tone = match (percent, power) {
        (0..=15, 1) => Tone::Rgb(super::danger_rgb()),
        (16..=30, 1) => Tone::Later,
        (_, 2 | 3 | 4) => Tone::Rgb(super::ok_rgb()),
        _ => Tone::Value,
    };
    Some((text, tone))
}

/// Records the swapchain output resolution for the performance panel.
pub(crate) fn output(width: u32, height: u32) {
    OUTPUT_W.store(width, Ordering::Relaxed);
    OUTPUT_H.store(height, Ordering::Relaxed);
}

/// Returns the latest swapchain output resolution recorded on present.
pub fn output_size() -> (u32, u32) {
    (OUTPUT_W.load(Ordering::Relaxed), OUTPUT_H.load(Ordering::Relaxed))
}

/// Records the title's 3D scene output resolution for the performance panel.
pub fn set_game_resolution(width: u32, height: u32) {
    GAME_W.store(width, Ordering::Relaxed);
    GAME_H.store(height, Ordering::Relaxed);
}

static LAST_FPS_BITS: AtomicU32 = AtomicU32::new(u32::MAX);
static LAST_MS_BITS: AtomicU32 = AtomicU32::new(u32::MAX);
static LAST_LOW1_FPS_BITS: AtomicU32 = AtomicU32::new(u32::MAX);
static LAST_LOW1_AT_MS: AtomicU64 = AtomicU64::new(0);
static LAST_PRESENT_US: AtomicU64 = AtomicU64::new(0);
static BUCKET_MAX_FRAME_US: AtomicU32 = AtomicU32::new(0);
static LAST_SECOND_SAMPLE: std::sync::Mutex<Option<(Instant, u64)>> = std::sync::Mutex::new(None);
static EPOCH_ORIGIN: OnceLock<Instant> = OnceLock::new();
static TELEMETRY_RING: OnceLock<std::sync::Mutex<std::collections::VecDeque<PerfRingSample>>> =
    OnceLock::new();
const TELEMETRY_RING_CAP: usize = 300; // 5 minutes at 1 Hz (~16 KiB)

#[derive(Clone, Copy, Debug)]
struct PerfRingSample {
    unix_s: u64,
    fps: f32,
    avg_frame_ms: f32,
    max_frame_ms: f32,
    low1_fps: Option<f32>,
    gpu_busy_pct: Option<f32>,
    vram_used_mb: Option<u64>,
    vram_budget_mb: Option<u64>,
    shared_used_mb: Option<u64>,
    shared_budget_mb: Option<u64>,
    ram_used_gb: Option<f64>,
    ram_total_gb: Option<f64>,
}

fn telemetry_ring() -> &'static std::sync::Mutex<std::collections::VecDeque<PerfRingSample>> {
    TELEMETRY_RING.get_or_init(|| std::sync::Mutex::new(std::collections::VecDeque::with_capacity(TELEMETRY_RING_CAP)))
}

fn record_present_gap() {
    let now_us = EPOCH_ORIGIN.get_or_init(Instant::now).elapsed().as_micros() as u64;
    let prev = LAST_PRESENT_US.swap(now_us, Ordering::Relaxed);
    if prev != 0 && now_us > prev {
        let dt_us = (now_us - prev).min(u64::from(u32::MAX)) as u32;
        BUCKET_MAX_FRAME_US.fetch_max(dt_us, Ordering::Relaxed);
    }
}

/// Returns the always-on last 5 minutes of 1 Hz perf/VRAM/RAM telemetry as CSV.
pub(crate) fn recent_perf_csv() -> String {
    let guard = telemetry_ring().lock().unwrap_or_else(|e| e.into_inner());
    let mut out = String::with_capacity(128 + guard.len() * 84);
    out.push_str(
        "unix_s,fps,avg_frame_ms,max_frame_ms,low1_fps,gpu_busy_pct,vram_used_mb,vram_budget_mb,shared_used_mb,shared_budget_mb,ram_used_gb,ram_total_gb\n",
    );
    for s in guard.iter() {
        let opt_f = |v: Option<f32>| v.map_or_else(String::new, |x| format!("{x:.2}"));
        let opt_u = |v: Option<u64>| v.map_or_else(String::new, |x| x.to_string());
        let opt_d = |v: Option<f64>| v.map_or_else(String::new, |x| format!("{x:.2}"));
        out.push_str(&format!(
            "{},{:.2},{:.2},{:.2},{},{},{},{},{},{},{},{}\n",
            s.unix_s,
            s.fps,
            s.avg_frame_ms,
            s.max_frame_ms,
            opt_f(s.low1_fps),
            opt_f(s.gpu_busy_pct),
            opt_u(s.vram_used_mb),
            opt_u(s.vram_budget_mb),
            opt_u(s.shared_used_mb),
            opt_u(s.shared_budget_mb),
            opt_d(s.ram_used_gb),
            opt_d(s.ram_total_gb),
        ));
    }
    out
}

fn epoch_ms_now() -> u64 {
    EPOCH_ORIGIN.get_or_init(Instant::now).elapsed().as_millis() as u64
}

pub(crate) fn note_low1_fps(low1_fps: f32) {
    if low1_fps.is_finite() && low1_fps > 0.0 {
        LAST_LOW1_FPS_BITS.store(low1_fps.to_bits(), Ordering::Relaxed);
        LAST_LOW1_AT_MS.store(epoch_ms_now(), Ordering::Relaxed);
    }
}

/// Lightweight 1 Hz perf snapshot for F12 screenshot debug cards (zero per-frame overhead).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ShotPerfStats {
    pub(crate) fps: Option<f32>,
    pub(crate) frame_ms: Option<f32>,
    pub(crate) low1_fps: Option<f32>,
    pub(crate) gpu_busy_pct: Option<f32>,
    pub(crate) vram: Option<[[u64; 4]; 2]>,
    pub(crate) output: (u32, u32),
}

pub(crate) fn shot_perf_stats() -> ShotPerfStats {
    let f = |a: &AtomicU32| {
        let v = f32::from_bits(a.load(Ordering::Relaxed));
        (v.is_finite() && v > 0.0).then_some(v)
    };
    let low1_fps = {
        let at = LAST_LOW1_AT_MS.load(Ordering::Relaxed);
        (at != 0 && epoch_ms_now().saturating_sub(at) <= 2_500)
            .then(|| f(&LAST_LOW1_FPS_BITS))
            .flatten()
    };
    let gpu_busy_pct = {
        let v = f32::from_bits(BUSY.load(Ordering::Relaxed));
        (v.is_finite() && (0.0..=100.0).contains(&v)).then_some(v)
    };
    ShotPerfStats {
        fps: f(&LAST_FPS_BITS),
        frame_ms: f(&LAST_MS_BITS),
        low1_fps,
        gpu_busy_pct,
        vram: cached_vram(),
        output: effective_output_size().unwrap_or_else(output_size),
    }
}

/// The frame line's figures of the second just counted (`host`'s meter).
pub(crate) fn second(busy_percent: f64, copied_mb: f64, prep_ms: f64) {
    BUSY.store((busy_percent as f32).to_bits(), Ordering::Relaxed);
    COPIED.store((copied_mb as f32).to_bits(), Ordering::Relaxed);
    PREP_MS.store((prep_ms as f32).to_bits(), Ordering::Relaxed);
    let now = Instant::now();
    let presents = PRESENTS.load(Ordering::Relaxed);
    let mut prev = LAST_SECOND_SAMPLE.lock().unwrap_or_else(|e| e.into_inner());
    let mut recorded_fps = None;
    if let Some((last_at, last_presents)) = *prev {
        let dt = now.duration_since(last_at).as_secs_f64();
        let dp = presents.saturating_sub(last_presents);
        if dt >= 0.25 && dp > 0 {
            let fps = (dp as f64 / dt) as f32;
            LAST_FPS_BITS.store(fps.to_bits(), Ordering::Relaxed);
            LAST_MS_BITS.store((1000.0 / fps).to_bits(), Ordering::Relaxed);
            recorded_fps = Some(fps);
            *prev = Some((now, presents));
        }
    } else {
        *prev = Some((now, presents));
    }
    drop(prev);
    if let Some(fps) = recorded_fps {
        let max_frame_us = BUCKET_MAX_FRAME_US.swap(0, Ordering::Relaxed);
        let avg_ms = if fps > 0.0 { 1000.0 / fps } else { 0.0 };
        let max_frame_ms = if max_frame_us > 0 {
            max_frame_us as f32 / 1000.0
        } else {
            avg_ms
        };
        let vram = cached_vram();
        let ram = system_ram();
        let low1_fps = {
            let at = LAST_LOW1_AT_MS.load(Ordering::Relaxed);
            let raw = f32::from_bits(LAST_LOW1_FPS_BITS.load(Ordering::Relaxed));
            (at != 0 && epoch_ms_now().saturating_sub(at) <= 2_500 && raw.is_finite() && raw > 0.0)
                .then_some(raw)
        };
        let unix_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let sample = PerfRingSample {
            unix_s,
            fps,
            avg_frame_ms: avg_ms,
            max_frame_ms,
            low1_fps,
            gpu_busy_pct: (busy_percent.is_finite() && (0.0..=100.0).contains(&busy_percent))
                .then_some(busy_percent as f32),
            vram_used_mb: vram.map(|v| v[0][1] >> 20),
            vram_budget_mb: vram.map(|v| v[0][0] >> 20),
            shared_used_mb: vram.map(|v| v[1][1] >> 20),
            shared_budget_mb: vram.map(|v| v[1][0] >> 20),
            ram_used_gb: ram.map(|r| r.0),
            ram_total_gb: ram.map(|r| r.1),
        };
        let mut ring = telemetry_ring().lock().unwrap_or_else(|e| e.into_inner());
        if ring.len() >= TELEMETRY_RING_CAP {
            ring.pop_front();
        }
        ring.push_back(sample);
    }
}

/// GPU busy fraction in `[0.0, 1.0]` from the latest 1 s host meter sample, or `None` before the first.
pub fn busy_share() -> Option<f32> {
    let v = f32::from_bits(BUSY.load(Ordering::Relaxed));
    (v.is_finite() && (0.0..=100.0).contains(&v)).then_some(v / 100.0)
}

pub(crate) use sampler::frame;

mod sampler {
    use std::collections::VecDeque;
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    use super::super::{Band, Panel, Row, Span, Tone};
    use crate::hostmem::{Place, Pool};
    use super::{
        ADVISOR, BUSY, COPIED, GAME_H, GAME_W, OUTPUT_H, OUTPUT_W, Ordering, PREP_MS, PRESENTS,
        RESET_EPOCH, TOGGLES, full_visible, mode, visible,
    };

    /// The panel's width in characters. The graph has a bar for each three
    /// pixels of it before scaling ([`GRAPH`] frames).
    const COLUMNS: u16 = 30;
    const GRAPH: usize = COLUMNS as usize * 4;
    /// How often the panel is made anew.
    const REFRESH: Duration = Duration::from_millis(250);
    /// The frames the rate and the time are of: the last second's.
    const RATE_OVER_MS: f32 = 1000.0;
    /// The frames the lows and the longest frame are of: the last minute's.
    const LOWS_OVER_MS: f32 = 60_000.0;
    /// The lows have a figure from this many frames on.
    const LOWS_LEAST: usize = 100;
    /// The samples of the presents' count the presented rate is over (the
    /// last second's, at [`REFRESH`]).
    const PRESENT_SAMPLES: usize = 5;

    /// What the panel is made from, kept while it shows.
    pub(super) struct Sampler {
        /// The [`TOGGLES`] it was started at: shown again, it starts anew.
        toggles: u32,
        reset_epoch: u32,
        last: Instant,
        /// The last frames' times, milliseconds, oldest first.
        times: VecDeque<f32>,
        /// The times of the last [`LOWS_OVER_MS`] of frames, oldest first,
        /// and their sum.
        minute: VecDeque<f32>,
        minute_ms: f32,
        refreshed: Option<Instant>,
        /// The presents' count at the last refreshes, oldest first.
        presents: VecDeque<(Instant, u64)>,
        /// Loading pause/clear + 2 s post-load warmup gate for 1% / 0.1% lows.
        low_gate: super::LowGate,
        low_label: Option<&'static str>,
        /// Excludes `>= 417 ms` OS/Alt-Tab/modal pauses + 3 settle frames from `minute`.
        pause_filter: super::PauseFilter,
        /// Smoothed CPU frame time (ms, excluding present wait) from `larp_core::flight`.
        cpu_ms: Option<f32>,
    }

    static SAMPLER: Mutex<Option<Sampler>> = Mutex::new(None);

    pub(super) fn lock() -> MutexGuard<'static, Option<Sampler>> {
        SAMPLER.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One of the title's frames reached the host's present (on either
    /// path).
    pub(crate) fn frame() {
        super::record_present_gap();
        super::super::corebusy::record_accepted_present();
        if !visible() {
            return;
        }
        if matches!(super::size(), super::Size::Small | super::Size::Full) {
            crate::gpustats::poll_temps();
            super::super::painted::frame(PRESENTS.load(Ordering::Relaxed));
            return;
        }
        let mut held = lock();
        if !visible() {
            return;
        }
        let t = TOGGLES.load(Ordering::Acquire);
        let reset = RESET_EPOCH.load(Ordering::Acquire);
        let now = Instant::now();
        if held.as_ref().is_none_or(|s| (s.toggles == 0 && t != 0) || s.reset_epoch != reset) {
            *held = Some(Sampler {
                toggles: t,
                reset_epoch: reset,
                last: now,
                times: VecDeque::with_capacity(GRAPH + 1),
                minute: VecDeque::new(),
                minute_ms: 0.0,
                refreshed: None,
                presents: VecDeque::with_capacity(PRESENT_SAMPLES + 1),
                low_gate: super::LowGate::new(super::loading_epoch()),
                low_label: None,
                pause_filter: super::PauseFilter::default(),
                cpu_ms: None,
            });
        }
        let s = held.as_mut().expect("made above");
        s.toggles = t;
        // `W11E+-1-wire`: pause 1% / 0.1% lows during both explicit compile/load
        // banners (`set_loading`) and early quiet startup/movie frames (`frame < 120`).
        let loading = super::is_loading()
            || (crate::frame::current() < 120 && crate::draw::is_quiet_frame());
        let gate = s.low_gate.observe(now, loading, super::loading_epoch());
        s.low_label = gate.label;
        if gate.cleared {
            s.minute.clear();
            s.minute_ms = 0.0;
            s.pause_filter.reset();
            if loading {
                s.times.clear();
                s.cpu_ms = None;
            }
        }
        if !loading && s.refreshed.is_some() {
            let ms = now.duration_since(s.last).as_secs_f32() * 1000.0;
            s.times.push_back(ms);
            if s.times.len() > GRAPH {
                s.times.pop_front();
            }
            if gate.record && s.pause_filter.accept(ms) {
                s.minute.push_back(ms);
                s.minute_ms += ms;
                while s.minute.len() > 1 && s.minute_ms - s.minute[0] >= LOWS_OVER_MS {
                    s.minute_ms -= s.minute.pop_front().unwrap_or(0.0);
                }
            }
            if let Some(cpu) = super::cpu_frame_ms() {
                s.cpu_ms = Some(s.cpu_ms.map_or(cpu, |prev| prev * 0.8 + cpu * 0.2));
            }
        }
        s.last = now;
        if s.refreshed.is_some_and(|at| now.duration_since(at) < REFRESH) {
            return;
        }
        s.refreshed = Some(now);
        // Keep transient 5 s undo toast state expired on refresh ticks (`W11E+-1-wire`).
        let _ = super::super::panels::undo_toast_remaining();
        s.presents.push_back((now, PRESENTS.load(Ordering::Relaxed)));
        if s.presents.len() > PRESENT_SAMPLES {
            s.presents.pop_front();
        }
        super::super::show_in_corner(s.panel());
    }

    fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
        Span {
            column,
            text: text.into(),
            tone,
        }
    }

    /// A span that ends at the panel's right edge.
    fn right(text: impl Into<String>, tone: Tone) -> Span {
        let text = text.into();
        span(COLUMNS.saturating_sub(larp_core::i18n::display_width(&text) as u16), text, tone)
    }

    /// Branded F9 header row (`Band::BrandTitle`) with cupcake logo + `"ButterCream vX.Y.Z"`.
    fn brand_header_row(compact: bool) -> Row {
        let brand = "ButterCream";
        let version = super::super::logo::version_label();
        let text_col = 3u16;
        Row {
            band: Band::BrandTitle { compact },
            spans: vec![
                span(text_col, brand, Tone::Value),
                span(text_col + brand.len() as u16 + 1, version, Tone::Heading),
            ],
        }
    }

    /// A row of a label at the left and its value at the right.
    fn line(label: &str, value: impl Into<String>, tone: Tone) -> Row {
        Row {
            band: Band::Plain,
            spans: vec![span(0, label, Tone::Dim), right(value, tone)],
        }
    }

    /// DLSS 5 Neural Rendering status row (`None` when OFF or unavailable).
    fn dlssnr_row(badge: Option<(&'static str, [u8; 3])>) -> Option<Row> {
        let (text, rgb) = badge?;
        Some(line("NR", text, Tone::Rgb(rgb)))
    }

    /// Frame-generation health row styled strictly with ButterCream semantic status tokens.
    fn fg_row(fg: super::FgStatus, upscaler_on: bool) -> Option<Row> {
        let pal = super::super::palette();
        let (text, rgb) = super::fg_detail_for(fg, upscaler_on, &pal)?;
        Some(line("FG", text, Tone::Rgb(rgb)))
    }

    /// Frame-pacing jitter row styled strictly with ButterCream semantic status tokens.
    fn pacing_row(jitter: f32) -> Row {
        let tone = if jitter <= 1.0 {
            Tone::Rgb(super::super::ok_rgb())
        } else if jitter <= 3.0 {
            Tone::Rgb(super::super::warn_rgb())
        } else {
            Tone::Rgb(super::super::danger_rgb())
        };
        line("Pacing", format!("{jitter:.1} ms jtr"), tone)
    }

    /// Integrity row directly under pipelines (`37-legend 4357d25`): session draws/dispatches/
    /// indirect drops and shader cache misses. Uses ButterCream `OverlayPalette` tokens:
    /// `Tone::Value` (`#F4C97A` gold) when `0 / 0`, `Tone::Fixed` (`#F06E9C` berry) otherwise.
    fn integrity_row(drops: u64, misses: u64) -> Row {
        let tone = if drops == 0 && misses == 0 { Tone::Value } else { Tone::Fixed };
        line("drops / misses", format!("{drops} / {misses}"), tone)
    }

    /// Sampled latency row (`02-larpcity #6897`) formatted strictly within `COLUMNS` (30 cols)
    /// using ButterCream `OverlayPalette` tones (`Tone::Now` / `Tone::Value` / `Tone::Fixed`).
    fn latency_row(src: super::LatencySource, total_ms: f32, queue_ms: f32) -> Row {
        let text = match src {
            super::LatencySource::Reflex => {
                if queue_ms > 0.05 {
                    format!("{total_ms:.1} ms (Q {queue_ms:.1})")
                } else {
                    format!("{total_ms:.1} ms (RFX)")
                }
            }
            super::LatencySource::Streamline => {
                if queue_ms > 0.05 {
                    format!("{total_ms:.1} ms (SL {queue_ms:.1})")
                } else {
                    format!("{total_ms:.1} ms (SL)")
                }
            }
            super::LatencySource::PresentQueue => format!("{queue_ms:.1} ms (OS Q)"),
            super::LatencySource::None => "-".to_owned(),
        };
        let tone = if total_ms <= 20.0 {
            Tone::Now
        } else if total_ms <= 45.0 {
            Tone::Value
        } else {
            Tone::Fixed
        };
        line("Latency", text, tone)
    }

    /// Swap-chain composition / Streamline RSYNC iFlip row (`45-larp-frontier ae94d13`),
    /// styled strictly with ButterCream `OverlayPalette` tones.
    fn shown_row(sl: isize, dxgi: isize) -> Option<Row> {
        let (text, tone) = match sl {
            1 => ("iFlip (SL)", Tone::Now),
            0 => ("composed (SL)", Tone::Fixed),
            _ => match dxgi {
                2 => ("iFlip", Tone::Now),
                1 => ("overlay", Tone::Value),
                0 => ("composed", Tone::Fixed),
                3 => ("comp fail", Tone::Fixed),
                _ => return None,
            },
        };
        Some(line("Shown", text, tone))
    }

    /// A frame time as the rate it makes and itself, in the columns every
    /// such row shares: "<rate> fps  <time> ms", the time with a decimal
    /// under 100 ms.
    fn rate_and_time(ms: f32) -> String {
        let time = if ms < 99.95 { format!("{ms:.1}") } else { format!("{ms:.0}") };
        format!("{:>3.0} fps {time:>6} ms", 1000.0 / ms.max(0.001))
    }

    fn gb(bytes: u64) -> f64 {
        bytes as f64 / f64::from(1u32 << 30)
    }

    /// A size as the pools' rows give it: GB with a decimal from 1 GB on,
    /// else MB.
    fn size(bytes: u64) -> String {
        if bytes >= 1 << 30 { format!("{:.1} GB", gb(bytes)) } else { format!("{} MB", bytes >> 20) }
    }

    /// A pool's colour, distinct from the others' on the panel's dark
    /// ground.
    fn colour(pool: Pool) -> [u8; 3] {
        match pool {
            Pool::Streamed => [86, 156, 255],
            Pool::Textures => [255, 146, 72],
            Pool::Copies => [96, 206, 124],
            Pool::FedHeap => [236, 206, 76],
            Pool::Geometry => [184, 124, 255],
            Pool::RayTracing => [255, 98, 124],
            Pool::Bind => [80, 214, 214],
            Pool::FrameGen => [244, 124, 206],
            Pool::Sharpen => [140, 232, 176],
            Pool::Upload => [168, 196, 92],
            Pool::ReadBack => [204, 164, 126],
            Pool::Diagnostics => [164, 164, 196],
            Pool::AliasPool => [226, 232, 120],
            Pool::RayReconstruction => [118, 224, 212],
        }
    }

    /// A pool with less than this on the card has no row of its own.
    const ROW_LEAST: u64 = 64 << 20;

    /// The card's memory by the layer's pools, under the `VRAM` row: a bar
    /// of the pools and the free space of the layer's heaps stacked,
    /// largest first, and the memory no pool names after them, on a scale
    /// whose whole width is the larger of `budget` and `used` (or of what
    /// the pools hold), with a mark at the budget; then, largest first, a
    /// row for each of these of [`ROW_LEAST`] or more, its name in its
    /// colour and its size, with a bar of its share of the same scale
    /// under it; the smaller ones, whatever they are, in one row.
    fn memory(rows: &mut Vec<Row>, budget: u64, used: u64) {
        let free_col = super::super::free_rgb();
        let other_col = super::super::other_rgb();
        let unnamed_col = super::super::unnamed_rgb();
        let a = crate::hostmem::now();
        let mut parts: Vec<(&str, u64, [u8; 3])> =
            a.largest(Place::Card).into_iter().map(|(p, bytes)| (p.name(), bytes, colour(p))).collect();
        if a.free[Place::Card as usize] > 0 {
            parts.push((larp_core::i18n::text("perf.heaps_free"), a.free[Place::Card as usize], free_col));
        }
        parts.sort_by_key(|&(_, bytes, _)| std::cmp::Reverse(bytes));
        let named = a.total(Place::Card);
        let unnamed = used.saturating_sub(named);
        let scale = budget.max(used).max(named).max(1);
        let share = |bytes: u64| (u128::from(bytes) * u128::from(u16::MAX) / u128::from(scale)) as u16;
        let meter = |parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8| Row {
            band: Band::Meter { parts, mark, thick },
            spans: Vec::new(),
        };
        let stacked = parts.iter().map(|&(_, bytes, c)| (share(bytes), c)).chain([(share(unnamed), unnamed_col)]).collect();
        rows.push(meter(stacked, Some(share(budget)), 4));
        if unnamed > 0 {
            let at = parts.iter().position(|p| p.1 < unnamed).unwrap_or(parts.len());
            parts.insert(at, (larp_core::i18n::text("perf.unnamed_vram"), unnamed, unnamed_col));
        }
        let small: u64 = parts.iter().filter(|p| p.1 < ROW_LEAST).map(|p| p.1).sum();
        parts.retain(|p| p.1 >= ROW_LEAST);
        if small > 0 {
            parts.push((larp_core::i18n::text("perf.smaller_pools"), small, other_col));
        }
        for (name, bytes, c) in parts {
            // The remainder's name in the panel's dim tone: its colour is
            // dimmer, as its bar's place is.
            let tone = if c == unnamed_col { Tone::Dim } else { Tone::Rgb(c) };
            let spans = vec![span(0, name, tone), right(size(bytes), Tone::Text)];
            rows.push(Row { band: Band::Plain, spans });
            rows.push(meter(vec![(share(bytes), c)], None, 2));
        }
    }

    /// Frame-time threshold colour for classic `Band::Bars`:
    /// green (`>= 30 FPS`), yellow (`15..30 FPS`), red (`< 15 FPS`).
    fn classic_frametime_tone(ms: f32) -> Tone {
        if !ms.is_finite() || ms <= 0.0 {
            return Tone::Now;
        }
        let fps = 1000.0 / ms;
        if fps < 15.0 {
            Tone::Rgb(super::super::danger_rgb())
        } else if fps < 30.0 {
            Tone::Rgb(super::super::warn_rgb())
        } else {
            Tone::Rgb(super::super::ok_rgb())
        }
    }

    /// CPU/GPU load colour for classic `Band::Meter`:
    /// green (`<= 50%`), yellow (`50..=90%`), red (`> 90%`).
    fn classic_load_color(pct: f32) -> [u8; 3] {
        if pct > 90.0 {
            super::super::danger_rgb()
        } else if pct > 50.0 {
            super::super::warn_rgb()
        } else {
            super::super::ok_rgb()
        }
    }

    fn classic_load_meter(pct: f32) -> Row {
        let clamped = pct.clamp(0.0, 100.0);
        let fill = (clamped / 100.0 * f32::from(u16::MAX)).round() as u16;
        Row {
            band: Band::Meter {
                parts: vec![(fill, classic_load_color(clamped))],
                mark: None,
                thick: 4,
            },
            spans: Vec::new(),
        }
    }

    pub(super) fn commit_left_gb_pub() -> Option<f64> {
        commit_left_gb()
    }

    fn commit_left_gb() -> Option<f64> {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        // SAFETY: properly sized `MEMORYSTATUSEX`.
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
            return None;
        }
        Some(status.ullAvailPageFile as f64 / f64::from(1u32 << 30))
    }

    fn advisor_rows(
        rows: &mut Vec<Row>,
        fps: f32,
        ms: f32,
        busy: f32,
        making: u64,
        vram: Option<[[u64; 4]; 2]>,
    ) {
        rows.push(Row { band: Band::Rule, spans: Vec::new() });
        rows.push(line("Advisor (F2)", format!("{fps:.0} fps  {ms:.1} ms"), Tone::Heading));
        let mut notes = 0usize;
        if let Some(left) = commit_left_gb()
            && left < 2.0
        {
            rows.push(line("LOW COMMIT", format!("{left:.1} GB free"), Tone::Fixed));
            notes += 1;
        }
        if let Some(g) = vram {
            if g[1][0] > 0 && (g[1][1] as f64) >= (g[1][0] as f64) * 0.90 {
                rows.push(line("SHARED VRAM", format!("{:.1}/{:.1} GB", gb(g[1][1]), gb(g[1][0])), Tone::Fixed));
                notes += 1;
            }
            if g[0][1] > g[0][0] {
                rows.push(line("OVER VRAM", "Lower tex detail", Tone::Fixed));
                notes += 1;
            }
        }
        if making > 0 {
            rows.push(line("SHADERS", format!("{making} compiling"), Tone::Fixed));
            notes += 1;
        }
        let cap = crate::framecap::cap_fps() as f32;
        if cap > 0.0 && fps >= cap * 0.95 {
            rows.push(line("LIMIT", format!("Frame cap ({cap:.0})"), Tone::Now));
            notes += 1;
        } else if !busy.is_nan() && busy >= 90.0 {
            rows.push(line("LIMIT", format!("GPU bound ({busy:.0}%)"), Tone::Value));
            notes += 1;
        } else if !busy.is_nan() && busy > 0.0 {
            rows.push(line("LIMIT", format!("CPU bound (GPU {busy:.0}%)"), Tone::Value));
            notes += 1;
        }
        if notes == 0 {
            rows.push(line("STATUS", "Healthy / balanced", Tone::Now));
        }
    }

    impl Sampler {
        fn panel(&self) -> Panel {
            let panel_mode = mode();
            let advisor_on = ADVISOR.load(Ordering::Acquire);
            let (mut n, mut sum) = (0u32, 0.0f32);
            for &ms in self.times.iter().rev() {
                if sum >= RATE_OVER_MS {
                    break;
                }
                (n, sum) = (n + 1, sum + ms);
            }
            let avg_ms = if n > 0 { sum / n as f32 } else { 0.0 };
            let avg_fps = if n > 0 { n as f32 * 1000.0 / sum } else { 0.0 };
            let each = crate::dlssfg::generated_each();
            let sl_mult = if crate::slfg::live() {
                crate::slfg::shown_per_frame().max(crate::slfg::asked_per_frame())
            } else {
                1
            };
            let shown = if sl_mult > 1 && n > 0 {
                Some(f64::from(avg_fps) * f64::from(sl_mult))
            } else {
                match (self.presents.front(), self.presents.back()) {
                    (Some(&(t0, c0)), Some(&(t1, c1)))
                        if (each > 0 || crate::xefg::presents()) && t1 > t0 =>
                    {
                        Some((c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64())
                    }
                    _ => None,
                }
            };
            let longest = self.times.iter().copied().fold(0.0f32, f32::max);
            let [busy, copied, prep] = [&BUSY, &COPIED, &PREP_MS].map(|v| f32::from_bits(v.load(Ordering::Relaxed)));
            // W8A-4 (#1060): Throttle `QueryVideoMemoryInfo` (`video_memory_groups`) to 1 Hz
            // so opening the F9 overlay never triggers DXGI kernel stalls (-13% p95/p99).
            let vram = super::cached_vram();
            let [made, loaded, making, waiting] = crate::pipeline::host_counts();

            // F2 Advisor-only mode when F9 overlay is Off.
            if panel_mode == 0 && advisor_on {
                let mut rows = Vec::new();
                advisor_rows(&mut rows, avg_fps, avg_ms, busy, making, vram);
                return Panel { columns: COLUMNS, rows };
            }

            let mut head = Vec::new();
            if n > 0 {
                let rate = format!("{avg_fps:.0}");
                let mut after = rate.chars().count() as u16 * 2 + 1;
                head.push(span(0, rate, Tone::Heading));
                if let Some(shown) = shown {
                    let shown = format!("({shown:.0})");
                    let width = shown.chars().count() as u16;
                    head.push(span(after, shown, Tone::Rgb(super::super::ok_rgb())));
                    after += width + 1;
                }
                head.push(span(after, "fps", Tone::Dim));
                head.push(right(format!("{avg_ms:.1} ms"), Tone::Value));
            } else {
                head.push(span(0, "-", Tone::Dim));
                head.push(span(3, "fps", Tone::Dim));
            }
            let mut rows = vec![
                brand_header_row(panel_mode == 1),
                Row { band: Band::Head, spans: head },
            ];

            let lows = (self.minute.len() >= LOWS_LEAST)
                .then(|| super::frame_lows(self.minute.iter().copied()))
                .flatten();
            if let Some([l1, _, _]) = lows {
                super::note_low1_fps(l1);
            }
            let low = |share: f32| match lows {
                Some([l1, l01, _]) => if share <= 0.002 { l01 } else { l1 },
                None => 0.0,
            };

            // Simple mode (F9 press 1): compact FPS + lows + GPU + VRAM + RAM.
            if panel_mode == 1 {
                if lows.is_some() {
                    rows.push(line(larp_core::i18n::text("perf.1pct_low"), rate_and_time(low(0.01)), Tone::Value));
                    rows.push(line(larp_core::i18n::text("perf.01pct_low"), rate_and_time(low(0.001)), Tone::Value));
                }
                if !busy.is_nan() {
                    rows.push(line("GPU", format!("{busy:.0}%"), Tone::Rgb(classic_load_color(busy))));
                    rows.push(classic_load_meter(busy));
                }
                if let Some(g) = vram {
                    let over = if g[0][1] > g[0][0] { Tone::Fixed } else { Tone::Value };
                    rows.push(line("VRAM", format!("{:.1} / {:.1} GB", gb(g[0][1]), gb(g[0][0])), over));
                }
                rows.push(line("RAM", format!("{:.1} GB", gb(crate::host::private_resident())), Tone::Value));
                if let Some(split) = super::super::corebusy::core_split() {
                    rows.push(line("CPU", split.format_short(), Tone::Dim));
                }
                if let Some(warn_key) = super::super::corebusy::active_compact_warn() {
                    rows.push(line("WARN", warn_key, Tone::Fixed));
                }
                if advisor_on {
                    advisor_rows(&mut rows, avg_fps, avg_ms, busy, making, vram);
                }
                return Panel { columns: COLUMNS, rows };
            }

            // Full mode (classic fallback): frame-time graph (G/Y/R) + load bars + memory pools + CPU threads.
            let peak_ft = self
                .times
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .fold(0.0f32, f32::max);
            let top = if peak_ft > 72.0 {
                (peak_ft * 1.12).clamp(80.0, 160.0)
            } else if peak_ft > 1000.0 / 30.0 {
                (peak_ft * 1.25).clamp(50.0, 82.0)
            } else {
                45.0
            };
            let bars = self
                .times
                .iter()
                .map(|&ms| {
                    let tone = classic_frametime_tone(ms);
                    ((ms / top * 255.0).clamp(0.0, 255.0) as u8, tone)
                })
                .collect();
            let _ = longest;
            rows.push(Row {
                band: Band::Bars(bars),
                spans: Vec::new(),
            });
            if let Some([_, _, longest_min]) = lows {
                rows.push(line(larp_core::i18n::text("perf.1pct_low"), rate_and_time(low(0.01)), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.01pct_low"), rate_and_time(low(0.001)), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.longest"), rate_and_time(longest_min), Tone::Dim));
            } else {
                let placeholder = self.low_label.unwrap_or("-");
                for key in ["perf.1pct_low", "perf.01pct_low", "perf.longest"] {
                    rows.push(line(larp_core::i18n::text(key), placeholder, Tone::Dim));
                }
            }
            if !busy.is_nan() {
                rows.push(line("GPU", format!("{busy:.0}%  {copied:.0} MB/f"), Tone::Rgb(classic_load_color(busy))));
                rows.push(classic_load_meter(busy));
            }
            let gpu_lines = crate::gpustats::lines();
            if !gpu_lines.is_empty() {
                for (lbl, val) in gpu_lines {
                    rows.push(line(lbl, val, Tone::Value));
                }
            } else {
                let (edge, hot) = super::gpu_temps();
                let temp_text = match (edge, hot) {
                    (Some(e), Some(h)) => Some(format!("{e} C  hot {h} C")),
                    (Some(e), None) => Some(format!("{e} C")),
                    (None, Some(h)) => Some(format!("hot {h} C")),
                    (None, None) => None,
                };
                if let Some(t) = temp_text {
                    rows.push(line("GPU temp", t, Tone::Value));
                }
            }
            if !prep.is_nan() {
                rows.push(line("CPU prep", format!("{prep:.1} ms"), Tone::Value));
            }
            if let Some(cpu) = self.cpu_ms.or_else(super::cpu_frame_ms) {
                rows.push(line("CPU frame", format!("{cpu:.1} ms"), Tone::Value));
            }
            if let Some(fg) = fg_row(super::fg_status(), crate::dlss::on()) {
                rows.push(fg);
            }
            if let Some(nr) = dlssnr_row(super::dlssnr_badge()) {
                rows.push(nr);
            }
            if self.times.len() >= 4 {
                let tail = self.times.len().saturating_sub(60);
                rows.push(pacing_row(super::jitter_ms(self.times.iter().skip(tail).copied())));
            }
            if let Some((src, total_ms, queue_ms)) = super::latency_snapshot() {
                rows.push(latency_row(src, total_ms, queue_ms));
            }
            if let Some(shown) = shown_row(
                super::FLIP_SL.load(Ordering::Relaxed),
                super::FLIP_DXGI.load(Ordering::Relaxed),
            ) {
                rows.push(shown);
            }
            if let Some(cpu) = super::super::threads::figures(full_visible) {
                let total_cores = std::thread::available_parallelism().map_or(1, |n| n.get());
                let _ = super::super::corebusy::publish_thread_samples(
                    cpu.top.iter().map(|t| (t.name.as_str(), t.percent)),
                    total_cores,
                );
                let proc_lbl = super::super::corebusy::core_split()
                    .map_or_else(|| format!("{:.0}%", cpu.process), |s| s.format_short());
                rows.push(line("CPU proc", proc_lbl, Tone::Rgb(classic_load_color(cpu.process))));
                rows.push(classic_load_meter(cpu.process));
                rows.push(line(
                    "Accepted",
                    format!("{}", super::super::corebusy::accepted_presents()),
                    Tone::Dim,
                ));
                for t in cpu.top.iter().take(2) {
                    let short: String = t.name.chars().take(18).collect();
                    rows.push(line(&short, format!("{:.0}%", t.percent), Tone::Dim));
                }
                if let Some(sub) = &cpu.submitter
                    && !cpu.top.iter().take(2).any(|t| t.id == sub.id)
                {
                    rows.push(line("larp submit", format!("{:.0}%", sub.percent), Tone::Dim));
                }
            }
            if let Some(g) = vram {
                let pct = if g[0][0] > 0 {
                    ((g[0][1] as f64 / g[0][0] as f64) * 100.0).clamp(0.0, 100.0) as f32
                } else {
                    0.0
                };
                rows.push(line("VRAM", format!("{pct:.0}%"), Tone::Rgb(classic_load_color(pct))));
                rows.push(classic_load_meter(pct));
                let target = crate::cardmem::figures().map_or(g[0][0], |f| f.target());
                rows.push(line(
                    "VRAM use",
                    format!("{:.1}/{:.1}G (t {:.1})", gb(g[0][1]), gb(g[0][0]), gb(target)),
                    Tone::Dim,
                ));
                if super::super::panels::shows(super::super::panels::Part::AdvancedInfo) {
                    memory(&mut rows, g[0][0], g[0][1]);
                }
                if g[1][1] >= 1 << 29 {
                    let over = if g[1][1] > g[1][0] { Tone::Fixed } else { Tone::Dim };
                    rows.push(line(
                        larp_core::i18n::text("perf.shared"),
                        format!("{:.1} / {:.1} GB", gb(g[1][1]), gb(g[1][0])),
                        over,
                    ));
                }
            }
            let proc_ram_gb = gb(crate::host::private_resident());
            if let Some((sys_used, sys_total, sys_pct)) = super::system_ram() {
                rows.push(line("RAM", format!("{sys_pct:.0}%"), Tone::Rgb(classic_load_color(sys_pct))));
                rows.push(classic_load_meter(sys_pct));
                rows.push(line("RAM use", format!("{proc_ram_gb:.1}G ({sys_used:.1}/{sys_total:.0}G)"), Tone::Dim));
            } else {
                rows.push(line("RAM", format!("{proc_ram_gb:.1} GB"), Tone::Value));
            }
            let (gw, gh) = (GAME_W.load(Ordering::Relaxed), GAME_H.load(Ordering::Relaxed));
            let (ow, oh) = if gw > 0 && gh > 0 {
                (gw, gh)
            } else {
                (OUTPUT_W.load(Ordering::Relaxed), OUTPUT_H.load(Ordering::Relaxed))
            };
            if ow > 0 && oh > 0 {
                rows.push(line("Output", format!("{ow}x{oh}"), Tone::Value));
            }
            let (kind, sizes, scale) = crate::dlss::perf_scaling();
            let scaling = if kind == "Native" {
                "Native".to_owned()
            } else if sizes[0] > 0 && sizes[1] > 0 {
                let pct = if sizes[2] > 0 {
                    (f64::from(sizes[0]) / f64::from(sizes[2]) * 100.0).round() as u32
                } else {
                    (scale * 100.0).round() as u32
                };
                format!("{kind} {}x{} ({pct}%)", sizes[0], sizes[1])
            } else {
                format!("{kind} ({:.0}%)", scale * 100.0)
            };
            rows.push(line("Scale", scaling, if kind == "Native" { Tone::Dim } else { Tone::Value }));
            if let Some(rr_backend) = crate::rr::active_backend() {
                let (used, fell) = crate::rr::counts();
                let label = match rr_backend {
                    crate::rr::Backend::FsrRr => "FSR-RR",
                    crate::rr::Backend::WrongGpu => "WG-RR",
                    _ => "RR",
                };
                let text = if used > 0 {
                    format!("{label} ({used}f)")
                } else if fell > 0 {
                    format!("{label} fallback ({fell}f)")
                } else {
                    format!("{label} armed")
                };
                rows.push(line("Ray Regen", text, if used > 0 { Tone::Now } else { Tone::Dim }));
            }
            // W8C-3 (`39-larp-amd` `cf78829`): honest Anti-Lag 2 runtime state on AMD GPUs
            // or whenever Anti-Lag 2 is requested (uses centralized ButterCream Tone tokens).
            if crate::antilag::amd_card() || crate::antilag::panel_status().is_some() {
                use crate::antilag::State;
                match crate::antilag::panel_status() {
                    Some((State::On, paced)) => {
                        rows.push(line(
                            "Anti-Lag 2",
                            format!("{} ({paced})", larp_core::i18n::text("menu.choice.on")),
                            Tone::Value,
                        ));
                    }
                    Some((State::Paused, _)) => rows.push(line("Anti-Lag 2", "paused (frame gen)", Tone::Dim)),
                    Some((State::Unavailable, _)) => rows.push(line("Anti-Lag 2", "not available (driver)", Tone::Dim)),
                    Some((State::Waiting, _)) => rows.push(line("Anti-Lag 2", "waiting", Tone::Dim)),
                    None => rows.push(line("Anti-Lag 2", larp_core::i18n::text("menu.choice.off"), Tone::Dim)),
                }
            }
            rows.push(line(larp_core::i18n::text("perf.pipelines"), format!("{}", made + loaded), Tone::Value));
            rows.push(integrity_row(
                crate::draw::dropped_total() + crate::list::indirect_dropped_total(),
                crate::shader_cache::counts().1,
            ));
            if waiting > 0 {
                let queued = waiting.saturating_sub(making);
                rows.push(line(
                    larp_core::i18n::text("perf.compiling"),
                    larp_core::i18n::format("perf.compiling_detail", &[&making, &queued]),
                    Tone::Fixed,
                ));
            }
            if let Some((pad_text, pad_tone)) = super::pad_line(super::PAD_STATE.load(Ordering::Relaxed)) {
                rows.push(line("PAD", pad_text, pad_tone));
            }
            if let Some(wt) = super::WORLD_READER.get().and_then(|f| f()) {
                rows.push(line("Pos", format!("{:.1},{:.1},{:.1}", wt.x, wt.y, wt.z), Tone::Value));
                rows.push(line(
                    "Hdg / Time",
                    format!("{:.1} deg  {:02}:{:02}", wt.heading_deg, wt.hour, wt.minute),
                    Tone::Value,
                ));
            }
            if let Some(cp) = super::camera_pose() {
                rows.push(line("CamPos", format!("{:.1},{:.1},{:.1}", cp.x, cp.y, cp.z), Tone::Value));
                rows.push(line(
                    "Cam h/p/fov",
                    format!("{:.0}/{:.0}/{:.0} deg", cp.yaw_deg, cp.pitch_deg, cp.fov_deg),
                    Tone::Dim,
                ));
            }
            if let Some(pt) = super::super::playtime::line() {
                rows.push(line("Playtime", pt, Tone::Dim));
            }
            if advisor_on {
                advisor_rows(&mut rows, avg_fps, avg_ms, busy, making, vram);
            }
            Panel { columns: COLUMNS, rows }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn camera_pose_extracts_position_yaw_pitch_and_rejects_bad_matrices() {
            // Facing North (+Y), level horizon.
            let north = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [124.5, -88.25, 16.0, 1.0],
            ];
            let p = super::super::camera_pose_from_matrix(north, 50.0).expect("valid north pose");
            assert_eq!((p.x, p.y, p.z), (124.5, -88.25, 16.0));
            assert!(p.yaw_deg.abs() < 1e-3, "north yaw should be 0, got {}", p.yaw_deg);
            assert!(p.pitch_deg.abs() < 1e-3, "level pitch should be 0, got {}", p.pitch_deg);
            assert!(p.roll_deg.abs() < 1e-3, "level roll should be 0, got {}", p.roll_deg);
            assert_eq!(p.fov_deg, 50.0);

            // Facing East (+X): back = (-1, 0, 0), right = (0, -1, 0), up = (0, 0, 1) -> yaw 270 deg.
            let east = [
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [1.0, 2.0, 3.0, 1.0],
            ];
            let pe = super::super::camera_pose_from_matrix(east, 60.0).expect("valid east pose");
            assert!((pe.yaw_deg - 270.0).abs() < 1e-3, "east yaw got {}", pe.yaw_deg);

            // Non-unit / NaN / invalid FOV must fail closed.
            let mut bad = north;
            bad[0][0] = 5.0;
            assert!(super::super::camera_pose_from_matrix(bad, 50.0).is_none());
            assert!(super::super::camera_pose_from_matrix(north, 0.0).is_none());
            assert!(super::super::camera_pose_from_matrix(north, f32::NAN).is_none());
        }

        #[test]
        fn brand_header_row_shows_cupcake_band_brand_and_version_within_columns() {
            for compact in [false, true] {
                let row = brand_header_row(compact);
                assert_eq!(row.band, Band::BrandTitle { compact });
                assert_eq!(row.spans.len(), 2);
                assert_eq!(row.spans[0].column, 3);
                assert_eq!(row.spans[0].text, "ButterCream");
                assert_eq!(row.spans[0].tone, Tone::Value);
                assert!(row.spans[1].text.starts_with('v'));
                assert!(
                    row.spans[1].text.len() >= 2
                        && row.spans[1].text.as_bytes()[1].is_ascii_digit(),
                    "version must look like vX.Y.Z, got {}",
                    row.spans[1].text
                );
                assert_eq!(row.spans[1].tone, Tone::Heading);
                assert!(
                    row.spans[1].column + row.spans[1].text.len() as u16 <= COLUMNS,
                    "header must fit within COLUMNS ({COLUMNS})"
                );
            }
        }

        #[test]
        #[ignore = "writes preview PPMs; run with LARP_BRAND_SHOT_DIR"]
        fn brand_f9_panels_shot() {
            let Some(dir) = std::env::var_os("LARP_BRAND_SHOT_DIR") else { return };
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            super::super::super::set_theme("buttercream");
            let write_ppm = |name: &str, panel: &Panel, sc: f32| {
                let pic = super::super::super::raster(panel, super::super::super::Look::corner(sc));
                let mut ppm = format!("P6\n{} {}\n255\n", pic.width, pic.height).into_bytes();
                for p in &pic.pixels {
                    ppm.extend_from_slice(p);
                }
                std::fs::write(dir.join(name), ppm).unwrap();
            };
            let simple = Panel {
                columns: COLUMNS,
                rows: vec![
                    brand_header_row(true),
                    Row {
                        band: Band::Head,
                        spans: vec![
                            span(0, "64", Tone::Heading),
                            span(5, "(128)", Tone::Rgb(super::super::super::ok_rgb())),
                            span(11, "fps", Tone::Dim),
                            right("15.6 ms", Tone::Value),
                        ],
                    },
                    line("1% low", rate_and_time(19.2), Tone::Value),
                    line("0.1% low", rate_and_time(24.8), Tone::Value),
                    line("GPU", "94%", Tone::Value),
                    line("VRAM", "8.4 / 12.0 GB", Tone::Value),
                    line("RAM", "14.2 GB", Tone::Value),
                ],
            };
            write_ppm("f9-classic-simple-1x.ppm", &simple, 1.0);
            write_ppm("f9-classic-simple-075x.ppm", &simple, 0.75);

            let full = Panel {
                columns: COLUMNS,
                rows: vec![
                    brand_header_row(false),
                    Row {
                        band: Band::Head,
                        spans: vec![
                            span(0, "64", Tone::Heading),
                            span(5, "(128)", Tone::Rgb(super::super::super::ok_rgb())),
                            span(11, "fps", Tone::Dim),
                            right("15.6 ms", Tone::Value),
                        ],
                    },
                    Row {
                        band: Band::Bars(
                            (0..COLUMNS as usize * 4)
                                .map(|i| {
                                    let h = 110u8.saturating_add(((i * 19) % 45) as u8);
                                    let tone = if i == 42 || i == 90 { Tone::Fixed } else { Tone::Value };
                                    (if i == 42 || i == 90 { 220 } else { h }, tone)
                                })
                                .collect(),
                        ),
                        spans: Vec::new(),
                    },
                    line("1% low", rate_and_time(19.2), Tone::Value),
                    line("0.1% low", rate_and_time(24.8), Tone::Value),
                    line("GPU", "94%  118 MB/f", Tone::Value),
                    line("VRAM", "8.4 / 10.6 / 12.0 GB", Tone::Value),
                ],
            };
            write_ppm("f9-full-1x.ppm", &full, 1.0);
            write_ppm("f9-full-075x.ppm", &full, 0.75);
        }

        #[test]
        fn integrity_row_formats_clean_and_warn_within_columns() {
            let clean = integrity_row(0, 0);
            assert_eq!(clean.spans[0].text, "drops / misses");
            assert_eq!(clean.spans[0].tone, Tone::Dim);
            assert_eq!(clean.spans[1].text, "0 / 0");
            assert_eq!(clean.spans[1].tone, Tone::Value);
            assert_eq!(clean.spans[1].column + 5, COLUMNS);

            for (drops, misses, text) in [(3, 0, "3 / 0"), (0, 12, "0 / 12"), (999_999, 99_999, "999999 / 99999")] {
                let row = integrity_row(drops, misses);
                assert_eq!(row.spans[1].text, text);
                assert_eq!(row.spans[1].tone, Tone::Fixed);
                assert!(row.spans[1].column >= 16);
                assert_eq!(row.spans[1].column + text.len() as u16, COLUMNS);
            }
        }

        #[test]
        fn latency_and_shown_rows_use_palette_tones_and_fit_columns() {
            let rfx = latency_row(super::super::LatencySource::Reflex, 14.2, 1.8);
            assert_eq!(rfx.spans[0].text, "Latency");
            assert_eq!(rfx.spans[1].text, "14.2 ms (Q 1.8)");
            assert_eq!(rfx.spans[1].tone, Tone::Now);
            assert_eq!(rfx.spans[1].column + rfx.spans[1].text.len() as u16, COLUMNS);

            let sl = latency_row(super::super::LatencySource::Streamline, 32.5, 2.1);
            assert_eq!(sl.spans[1].text, "32.5 ms (SL 2.1)");
            assert_eq!(sl.spans[1].tone, Tone::Value);

            let slow = latency_row(super::super::LatencySource::PresentQueue, 55.0, 55.0);
            assert_eq!(slow.spans[1].tone, Tone::Fixed);

            assert_eq!(super::super::parse_streamline_iflip_line("[sl.reflex] RSYNC fullscreen iFlip is 1"), Some(true));
            assert_eq!(super::super::parse_streamline_iflip_line("[sl.reflex] RSYNC fullscreen iFlip is 0"), Some(false));
            assert_eq!(super::super::parse_streamline_iflip_line("unrelated log line"), None);

            assert_eq!(shown_row(-1, -1), None);
            let iflip_sl = shown_row(1, 0).expect("SL overrides DXGI");
            assert_eq!(iflip_sl.spans[1].text, "iFlip (SL)");
            assert_eq!(iflip_sl.spans[1].tone, Tone::Now);
            let composed = shown_row(-1, 0).expect("DXGI composed");
            assert_eq!(composed.spans[1].text, "composed");
            assert_eq!(composed.spans[1].tone, Tone::Fixed);
        }

        #[test]
        fn low_gate_pauses_and_clears_on_loading_then_warms_up_two_seconds() {
            let t0 = Instant::now();
            let mut gate = super::super::LowGate::new(0);
            assert_eq!(gate.observe(t0, false, 0), super::super::LowGateStep { cleared: false, record: true, label: None });
            assert_eq!(
                gate.observe(t0 + Duration::from_millis(100), true, 1),
                super::super::LowGateStep { cleared: true, record: false, label: Some("loading") }
            );
            assert_eq!(
                gate.observe(t0 + Duration::from_millis(500), false, 2),
                super::super::LowGateStep { cleared: true, record: false, label: Some("warmup") }
            );
            assert_eq!(
                gate.observe(t0 + Duration::from_millis(2499), false, 2),
                super::super::LowGateStep { cleared: false, record: false, label: Some("warmup") }
            );
            assert_eq!(
                gate.observe(t0 + Duration::from_millis(2500), false, 2),
                super::super::LowGateStep { cleared: true, record: true, label: None }
            );
            assert_eq!(
                gate.observe(t0 + Duration::from_millis(2600), false, 2),
                super::super::LowGateStep { cleared: false, record: true, label: None }
            );
        }

        #[test]
        fn fg_health_and_jitter_pacing_classify_cleanly_within_columns() {
            use super::super::{FgHealth, FgSource, FgStatus, fg_status_from, jitter_ms};
            assert_eq!(
                fg_status_from(FgSource::Streamline { shown: 4, asked: 3, on: true }),
                FgStatus { health: FgHealth::Active, factor: 4, name: "DLSS" }
            );
            assert_eq!(
                fg_status_from(FgSource::Streamline { shown: 1, asked: 2, on: true }),
                FgStatus { health: FgHealth::Fallback, factor: 1, name: "DLSS" }
            );
            assert_eq!(
                fg_status_from(FgSource::Streamline { shown: 1, asked: 2, on: false }),
                FgStatus { health: FgHealth::Paused, factor: 3, name: "DLSS" }
            );
            assert_eq!(
                fg_status_from(FgSource::Xe { shown: 2, on: true }),
                FgStatus { health: FgHealth::Active, factor: 2, name: "XeSS" }
            );
            assert_eq!(
                fg_status_from(FgSource::Xe { shown: 1, on: true }),
                FgStatus { health: FgHealth::Paused, factor: 2, name: "XeSS" }
            );
            assert_eq!(fg_status_from(FgSource::Off).health, FgHealth::Off);
            assert!(fg_row(fg_status_from(FgSource::Off), true).is_none());
            let fb = fg_row(fg_status_from(FgSource::Streamline { shown: 1, asked: 1, on: true }), true).unwrap();
            assert_eq!(fb.spans[1].text, "DLSS fallback");
            assert!(fb.spans[1].column + fb.spans[1].text.len() as u16 <= COLUMNS);

            // `BNT-113`: requested FG with upscaler=off or waiting (not running yet) MUST NOT vanish.
            let pal = super::super::super::palette();
            let waiting = fg_status_from(FgSource::Waiting { asked: 1, name: "DLSS" });
            assert_eq!(waiting, FgStatus { health: FgHealth::Paused, factor: 2, name: "DLSS" });
            assert_eq!(
                super::super::fg_pill_for(waiting, false, &pal),
                Some(("FG off (upscaler off)".to_owned(), pal.warn))
            );
            assert_eq!(
                super::super::fg_pill_for(waiting, true, &pal),
                Some(("FG 2x (waiting)".to_owned(), pal.warn))
            );
            assert_eq!(
                super::super::fg_pill_for(
                    fg_status_from(FgSource::Streamline { shown: 1, asked: 1, on: true }),
                    true,
                    &pal,
                ),
                Some(("FG fallback".to_owned(), pal.danger))
            );
            assert_eq!(
                super::super::fg_pill_for(fg_status_from(FgSource::Streamline { shown: 2, asked: 1, on: true }), true, &pal),
                None
            );
            let no_upsc_row = fg_row(waiting, false).unwrap();
            assert_eq!(no_upsc_row.spans[1].text, "DLSS 2x (no upscaler)");
            assert!(no_upsc_row.spans[1].column + no_upsc_row.spans[1].text.len() as u16 <= COLUMNS);
            let skodar_no_upsc = fg_row(fg_status_from(FgSource::Waiting { asked: 3, name: "Skodar" }), false).unwrap();
            assert_eq!(skodar_no_upsc.spans[1].text, "Skodar 4x (no upscaler)");
            assert!(skodar_no_upsc.spans[1].column + skodar_no_upsc.spans[1].text.len() as u16 <= COLUMNS);
            let sl_paused_no_upsc = fg_status_from(FgSource::Streamline { shown: 1, asked: 1, on: false });
            assert_eq!(
                super::super::fg_pill_for(sl_paused_no_upsc, false, &pal),
                Some(("FG off (upscaler off)".to_owned(), pal.warn))
            );

            assert_eq!(jitter_ms([16.0, 16.0, 16.0]), 0.0);
            assert!((jitter_ms([10.0, 14.0, 10.0, f32::NAN, -1.0]) - 4.0).abs() < 1e-5);
            let p_row = pacing_row(1.4);
            assert_eq!(p_row.spans[1].text, "1.4 ms jtr");
            assert_eq!(p_row.spans[1].column + p_row.spans[1].text.len() as u16, COLUMNS);
            assert_eq!(
                super::super::dlssnr_badge_for(crate::dlssnr::StatusKind::Active, &pal),
                Some(("DLSS5", pal.ok))
            );
            assert_eq!(
                super::super::dlssnr_badge_for(crate::dlssnr::StatusKind::DisabledOom, &pal),
                Some(("DLSS5 OOM", pal.danger))
            );
            assert_eq!(
                super::super::dlssnr_badge_for(crate::dlssnr::StatusKind::SkippedFgConflict, &pal),
                Some(("DLSS5 FG?", pal.warn))
            );
            for hidden in [
                crate::dlssnr::StatusKind::OffReady,
                crate::dlssnr::StatusKind::UnavailableNonNvidia,
                crate::dlssnr::StatusKind::UnavailableArch,
                crate::dlssnr::StatusKind::UnavailableDriver,
                crate::dlssnr::StatusKind::UnavailableMissingDll,
                crate::dlssnr::StatusKind::Backoff,
            ] {
                assert_eq!(super::super::dlssnr_badge_for(hidden, &pal), None);
            }
            let nr_oom = dlssnr_row(Some(("DLSS5 OOM", pal.danger))).unwrap();
            assert_eq!(nr_oom.spans[1].text, "DLSS5 OOM");
            assert!(nr_oom.spans[1].column + nr_oom.spans[1].text.len() as u16 <= COLUMNS);
        }

        #[test]
        fn frame_lows_keeps_normal_hitches_and_excludes_pauses_plus_settle_frames() {
            // Normal hitch just below 417 ms is preserved accurately.
            let mut with_hitch = vec![16.0f32; 100];
            with_hitch.push(416.9);
            let [l1, l01, longest] = super::super::frame_lows(with_hitch.into_iter()).unwrap();
            assert!((l1 - (416.9 + 16.0) * 0.5).abs() < 1e-3, "l1={l1}");
            assert!((l01 - 416.9).abs() < 1e-3, "l01={l01}");
            assert!((longest - 416.9).abs() < 1e-3, "longest={longest}");

            // Pause >= 417 ms plus 3 settle frames are excluded; 4th frame after pause counts.
            let mut with_pause = vec![16.0f32; 100];
            with_pause.extend([417.0, 220.0, 180.0, 120.0, 32.0]);
            let [l1, l01, longest] = super::super::frame_lows(with_pause.into_iter()).unwrap();
            assert!((l1 - (32.0 + 16.0) * 0.5).abs() < 1e-3, "l1={l1}");
            assert!((l01 - 32.0).abs() < 1e-3, "l01={l01}");
            assert!((longest - 32.0).abs() < 1e-3, "longest={longest}");

            // Back-to-back pause inside the settle window re-arms the 3-frame settle window.
            let mut overlapping = vec![16.0f32; 100];
            overlapping.extend([500.0, 150.0, 600.0, 140.0, 110.0, 90.0, 24.0]);
            let [l1, l01, longest] = super::super::frame_lows(overlapping.into_iter()).unwrap();
            assert!((l1 - (24.0 + 16.0) * 0.5).abs() < 1e-3, "l1={l1}");
            assert!((l01 - 24.0).abs() < 1e-3, "l01={l01}");
            assert!((longest - 24.0).abs() < 1e-3, "longest={longest}");
        }
    }
}
