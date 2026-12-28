//! Unified non-blocking screenshots:
//! - **F12** (`ask()`): saves the next presented frame to `screenshots\larp-<date>_<time>.png`
//!   (plus HDR10 64-bit scRGB `.jxr` + tone-mapped SDR `.png` companion when presenting HDR10/scRGB).
//! - **Photo Mode** (`ask_photo()`): answers `XAppCaptureTakeScreenshot` with a full-res `.png`
//!   in `Pictures\ButterCream Photos` (fallback `screenshots\`).
//! - **Shift+2** (`ask_clipboard()`): copies the next frame to the Windows clipboard as `CF_DIB`
//!   and flashes a brief top-of-screen confirmation banner.
//!
//! Zero waiting on game or present threads: `Host::present` only records one `CopyTextureRegion`
//! into a readback buffer and signals a dedicated fence on the graphics queue; a background thread
//! (`larp-screenshot`) waits on the fence and runs WIC encoding / clipboard transfer.
//!
//! Ported from `06-cnf` (`screenshot.rs`) + `04-jaxe` (`CF_DIB` clipboard) + `05-larp-dilih`
//! (Photo Mode `take_screenshot`), GPL-3.0-or-later.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, GENERIC_WRITE, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Gdi::{BI_RGB, BITMAPINFOHEADER};
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{GUID, IUnknown, PCWSTR};

use crate::host::Host;
use crate::hostmem::Pool;
use crate::overlay::{Band, Panel, Row, Span, Tone};

const MODE_NONE: u8 = 0;
pub(crate) const MODE_FILE: u8 = 1;
const MODE_PHOTO: u8 = 2;
const MODE_CLIPBOARD: u8 = 3;
pub(crate) const MODE_CHECKPOINT: u8 = 4;

/// Controls debug/pose telemetry embedded into interactive F12 screenshots (`LARP_SHOT_DEBUG_INFO`).
/// Visual-guard checkpoints (`MODE_CHECKPOINT`) and Photo Mode (`MODE_PHOTO`) are never stamped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ShotDebugMode {
    Compact = 0,
    F9 = 1,
    Off = 2,
}

impl ShotDebugMode {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::F9,
            2 => Self::Off,
            _ => Self::Compact,
        }
    }

    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "no" | "none" => Self::Off,
            "f9" | "full" | "box" | "overlay" => Self::F9,
            _ => Self::Compact,
        }
    }
}

static DEBUG_INFO_MODE: AtomicU8 = AtomicU8::new(u8::MAX);

/// Updates the live F12 debug overlay mode from the F10 settings menu.
pub fn set_debug_info_mode(value: &str) {
    DEBUG_INFO_MODE.store(ShotDebugMode::parse(value) as u8, Ordering::Release);
}

/// Active F12 debug overlay mode (defaults to `Compact` when `LARP_SHOT_DEBUG_INFO` is unset).
pub fn debug_info_mode() -> ShotDebugMode {
    let raw = DEBUG_INFO_MODE.load(Ordering::Acquire);
    if raw != u8::MAX {
        return ShotDebugMode::from_u8(raw);
    }
    let parsed = std::env::var("LARP_SHOT_DEBUG_INFO")
        .ok()
        .map_or(ShotDebugMode::Compact, |v| ShotDebugMode::parse(&v));
    let _ = DEBUG_INFO_MODE.compare_exchange(
        u8::MAX,
        parsed as u8,
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    ShotDebugMode::from_u8(DEBUG_INFO_MODE.load(Ordering::Acquire))
}

/// Whether `F12` (`MODE_FILE`) should capture after `overlay::record()` so the live F9 box appears.
pub(crate) fn include_live_overlay() -> bool {
    debug_info_mode() == ShotDebugMode::F9
}

fn should_stamp_debug_info(mode: u8, cfg: ShotDebugMode, overlay_baked: bool) -> bool {
    mode == MODE_FILE && !overlay_baked && cfg != ShotDebugMode::Off
}

#[derive(Clone, Debug, Default, PartialEq)]
struct DebugSnapshot {
    version: String,
    output: (u32, u32),
    scale_label: String,
    hdr: bool,
    fps: Option<f32>,
    frame_ms: Option<f32>,
    low1_fps: Option<f32>,
    gpu_busy_pct: Option<f32>,
    vram_used_gb: Option<f64>,
    vram_budget_gb: Option<f64>,
    drops: u64,
    misses: u64,
    fg: Option<String>,
    compiling: Option<(u64, u64)>,
    world: Option<crate::overlay::perf::WorldTelemetry>,
    cam: Option<crate::overlay::perf::CameraPose>,
}

fn capture_debug_snapshot(fallback_size: [u32; 2]) -> DebugSnapshot {
    let perf = crate::overlay::perf::shot_perf_stats();
    let output = if perf.output.0 > 0 && perf.output.1 > 0 {
        perf.output
    } else {
        (fallback_size[0], fallback_size[1])
    };
    let (kind, sizes, scale) = crate::dlss::perf_scaling();
    let scale_label = if kind == "Native" {
        "Native".to_owned()
    } else if sizes[0] > 0 && sizes[1] > 0 {
        let pct = if sizes[2] > 0 {
            (f64::from(sizes[0]) / f64::from(sizes[2]) * 100.0).round() as u32
        } else {
            (scale * 100.0).round() as u32
        };
        format!("{kind} {pct}%")
    } else {
        format!("{kind} {:.0}%", scale * 100.0)
    };
    let (vram_used_gb, vram_budget_gb) = match perf.vram {
        Some(g) => {
            let gb = f64::from(1u32 << 30);
            (Some(g[0][1] as f64 / gb), Some(g[0][0] as f64 / gb))
        }
        None => (None, None),
    };
    let fg_status = crate::overlay::perf::fg_status();
    let fg = match fg_status.health {
        crate::overlay::perf::FgHealth::Off => None,
        crate::overlay::perf::FgHealth::Active => {
            Some(format!("{} {}x", fg_status.name, fg_status.factor.max(2)))
        }
        crate::overlay::perf::FgHealth::Paused => Some(format!("{} paused", fg_status.name)),
        crate::overlay::perf::FgHealth::Fallback => Some(format!("{} fallback", fg_status.name)),
    };
    let [_made, _loaded, making, waiting] = crate::pipeline::host_counts();
    let compiling = (waiting > 0).then(|| (making, waiting.saturating_sub(making)));
    DebugSnapshot {
        version: crate::overlay::version_label(),
        output,
        scale_label,
        hdr: crate::hdr::hdr_active(),
        fps: perf.fps,
        frame_ms: perf.frame_ms,
        low1_fps: perf.low1_fps,
        gpu_busy_pct: perf.gpu_busy_pct,
        vram_used_gb,
        vram_budget_gb,
        drops: crate::draw::dropped_total() + crate::list::indirect_dropped_total(),
        misses: crate::shader_cache::counts().1,
        fg,
        compiling,
        world: crate::overlay::perf::world_telemetry(),
        cam: crate::overlay::perf::camera_pose(),
    }
}

fn build_debug_panel(snap: &DebugSnapshot) -> Panel {
    let brand = "ButterCream";
    let header_end = 3 + brand.len() + 1 + snap.version.len();
    let mut out_val = format!(
        "{}x{} {} {}",
        snap.output.0,
        snap.output.1,
        snap.scale_label,
        if snap.hdr { "HDR" } else { "SDR" }
    );
    if let (Some(fps), Some(ms)) = (snap.fps, snap.frame_ms) {
        out_val.push_str(&format!("  {fps:.0}fps {ms:.1}ms"));
    }
    if let Some(low1) = snap.low1_fps {
        out_val.push_str(&format!(" 1%:{low1:.0}"));
    }
    if let Some(busy) = snap.gpu_busy_pct {
        out_val.push_str(&format!("  GPU {busy:.0}%"));
    }
    let pos_val = match snap.world {
        Some(w) => format!(
            "{:.1}, {:.1}, {:.1}  hdg {:.0}  {:02}:{:02}",
            w.x, w.y, w.z, w.heading_deg, w.hour, w.minute
        ),
        None => "n/a".to_owned(),
    };
    let cam_val = match snap.cam {
        Some(c) if c.roll_deg.abs() >= 0.5 => format!(
            "{:.1}, {:.1}, {:.1}  h {:.0} p {:.0} r {:.0} f {:.0}",
            c.x, c.y, c.z, c.yaw_deg, c.pitch_deg, c.roll_deg, c.fov_deg
        ),
        Some(c) => format!(
            "{:.1}, {:.1}, {:.1}  h {:.0} p {:.0} f {:.0}",
            c.x, c.y, c.z, c.yaw_deg, c.pitch_deg, c.fov_deg
        ),
        None => "n/a".to_owned(),
    };
    let mut mem_val = match (snap.vram_used_gb, snap.vram_budget_gb) {
        (Some(used), Some(budget)) => format!("VRAM {used:.1}/{budget:.1}G"),
        _ => "VRAM n/a".to_owned(),
    };
    mem_val.push_str(&format!("  D/M {}/{}", snap.drops, snap.misses));
    if let Some(fg) = &snap.fg {
        mem_val.push_str(&format!("  FG {fg}"));
    }
    if let Some((making, queued)) = snap.compiling {
        mem_val.push_str(&format!("  PSO {making}+{queued}"));
    }

    let max_val = [out_val.len(), pos_val.len(), cam_val.len(), mem_val.len()]
        .into_iter()
        .max()
        .unwrap_or(0);
    let columns = (5 + max_val).max(header_end).clamp(36, 96) as u16;
    let mem_tone = if snap.drops == 0 && snap.misses == 0 {
        Tone::Value
    } else {
        Tone::Fixed
    };
    let row = |label: &str, value: String, tone: Tone| Row {
        band: Band::Plain,
        spans: vec![
            Span {
                column: 0,
                text: label.to_owned(),
                tone: Tone::Dim,
            },
            Span {
                column: 5,
                text: value,
                tone,
            },
        ],
    };
    Panel {
        columns,
        rows: vec![
            Row {
                band: Band::BrandTitle { compact: true },
                spans: vec![
                    Span {
                        column: 3,
                        text: brand.to_owned(),
                        tone: Tone::Value,
                    },
                    Span {
                        column: (3 + brand.len() + 1) as u16,
                        text: snap.version.clone(),
                        tone: Tone::Heading,
                    },
                ],
            },
            row("OUT", out_val, Tone::Value),
            row("POS", pos_val, if snap.world.is_some() { Tone::Text } else { Tone::Dim }),
            row("CAM", cam_val, if snap.cam.is_some() { Tone::Text } else { Tone::Dim }),
            row("MEM", mem_val, mem_tone),
        ],
    }
}

fn debug_panel_scale([width, height]: [u32; 2]) -> f32 {
    let by_h = height as f32 / 1080.0;
    let by_w = width as f32 / 1920.0;
    by_h.min(by_w).clamp(0.5, 2.2)
}

fn blend_panel_bottom_left(sdr: &mut [u8], [width, height]: [u32; 2], pic: &crate::overlay::Picture) {
    let (w, h) = (width as usize, height as usize);
    let (pw, ph) = (pic.width as usize, pic.height as usize);
    if w == 0 || h == 0 || pw == 0 || ph == 0 || sdr.len() < w * h * 3 || pic.pixels.len() < pw * ph {
        return;
    }
    let margin = ((height as f32 / 1080.0) * 16.0).round() as usize;
    let x0 = margin.min(w.saturating_sub(pw));
    let y0 = h.saturating_sub(ph.saturating_add(margin));
    let copy_w = pw.min(w.saturating_sub(x0));
    let copy_h = ph.min(h.saturating_sub(y0));
    const ALPHA: u32 = 230;
    const INV: u32 = 255 - ALPHA;
    for py in 0..copy_h {
        let src_row = &pic.pixels[py * pw..][..copy_w];
        let dst_row = &mut sdr[((y0 + py) * w + x0) * 3..][..copy_w * 3];
        for (px, &[r, g, b]) in src_row.iter().enumerate() {
            let i = px * 3;
            dst_row[i] = ((u32::from(b) * ALPHA + u32::from(dst_row[i]) * INV + 127) / 255) as u8;
            dst_row[i + 1] = ((u32::from(g) * ALPHA + u32::from(dst_row[i + 1]) * INV + 127) / 255) as u8;
            dst_row[i + 2] = ((u32::from(r) * ALPHA + u32::from(dst_row[i + 2]) * INV + 127) / 255) as u8;
        }
    }
}

fn stamp_debug_panel(sdr: &mut [u8], size: [u32; 2], snap: &DebugSnapshot) {
    let panel = build_debug_panel(snap);
    let look = crate::overlay::Look::corner(debug_panel_scale(size));
    let pic = crate::overlay::raster(&panel, look);
    blend_panel_bottom_left(sdr, size, &pic);
}

const MAX_QUEUED_CHECKPOINTS: usize = 32;

#[derive(Clone, Debug)]
struct CheckpointReq {
    path: PathBuf,
    alias_path: Option<PathBuf>,
}

pub(crate) struct Request {
    pub(crate) mode: u8,
    checkpoint: Option<CheckpointReq>,
}

struct SaverState {
    jobs: VecDeque<Job>,
    active: bool,
}

static ASKED: AtomicU8 = AtomicU8::new(MODE_NONE);
static BUSY: AtomicBool = AtomicBool::new(false);
static FOLDER: OnceLock<PathBuf> = OnceLock::new();
static PENDING_CHECKPOINTS: Mutex<VecDeque<CheckpointReq>> = Mutex::new(VecDeque::new());
static PENDING_CHECKPOINT_COUNT: AtomicU32 = AtomicU32::new(0);
static INFLIGHT_JOBS: AtomicUsize = AtomicUsize::new(0);
static SAVER_STATE: Mutex<SaverState> = Mutex::new(SaverState {
    jobs: VecDeque::new(),
    active: false,
});
static JOB_READY: Condvar = Condvar::new();
static SAVER_IDLE: Condvar = Condvar::new();
static CLIPBOARD_LOCK: Mutex<()> = Mutex::new(());

const COPY_WAIT_MS: u32 = 10_000;
const CF_DIB: u32 = 8;
const CF_UNICODETEXT: u32 = 13;

/// Whether `LARP_CAPTURE_HUDLESS` enables pre-UI (`hudless`) checkpoint captures.
/// Cached once via `OnceLock<bool>` so checking is free when OFF.
pub(crate) fn hudless_checkpoint() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_CAPTURE_HUDLESS").is_ok_and(|v| {
            let t = v.trim();
            t == "1"
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("on")
                || t.eq_ignore_ascii_case("yes")
        })
    })
}

/// Sets the screenshots output directory (called at startup from `apps/larp`).
pub fn save_in(dir: PathBuf) {
    let _ = FOLDER.set(dir);
}

fn photo_folder() -> PathBuf {
    if let Ok(profile) = std::env::var("USERPROFILE")
        && !profile.trim().is_empty()
    {
        return PathBuf::from(profile).join("Pictures").join("ButterCream Photos");
    }
    FOLDER
        .get()
        .cloned()
        .unwrap_or_else(|| PathBuf::from("screenshots"))
}

fn ask_mode(mode: u8, label: &str) {
    if BUSY.swap(true, Ordering::AcqRel) {
        tracing::info!("screenshot: {label} ignored, previous shot still in progress");
        return;
    }
    ASKED.store(mode, Ordering::Release);
    tracing::debug!("screenshot: {label} queued for next presented frame");
}

/// F12: save SDR `.png` (and HDR `.jxr` under HDR10/scRGB) to `screenshots\`.
pub fn ask() {
    ask_mode(MODE_FILE, "F12");
}

/// Photo Mode (`XAppCaptureTakeScreenshot`): save full-res PNG to `Pictures\ButterCream Photos`.
pub fn ask_photo() -> PathBuf {
    ask_mode(MODE_PHOTO, "Photo Mode");
    photo_folder()
}

/// Shift+2: copy next frame to Windows clipboard (`CF_DIB`).
pub fn ask_clipboard() {
    ask_mode(MODE_CLIPBOARD, "Shift+2 clipboard");
}

/// Non-blocking visual verification checkpoint: queues the next presented frame to
/// be saved to `path` via the async `larp-screenshot` fence thread (ZERO GPU drain /
/// sync stall!). Supports bounded FIFO queuing so burst frames are never dropped while
/// WIC encodes in the background. When `alias_path` is `Some`, the saved PNG is also
/// copied to `alias_path` on the background thread without an extra GPU readback.
pub fn ask_checkpoint_with_alias(path: PathBuf, alias_path: Option<PathBuf>) {
    let mut q = PENDING_CHECKPOINTS.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= MAX_QUEUED_CHECKPOINTS {
        tracing::debug!(
            path = %path.display(),
            queued = q.len(),
            "screenshot: checkpoint skipped (queue full)"
        );
        return;
    }
    q.push_back(CheckpointReq { path, alias_path });
    PENDING_CHECKPOINT_COUNT.store(q.len() as u32, Ordering::Release);
}

/// Non-blocking visual verification checkpoint: saves the next presented frame directly
/// to `path` via the async `larp-screenshot` fence thread (ZERO GPU drain / sync stall!).
pub fn ask_checkpoint(path: PathBuf) {
    ask_checkpoint_with_alias(path, None);
}

/// Checks and claims any pending screenshot request for the frame being presented.
/// Interactive modes take priority over queued checkpoints.
pub(crate) fn take_request() -> Option<Request> {
    if ASKED.load(Ordering::Relaxed) != MODE_NONE {
        let claimed = ASKED.swap(MODE_NONE, Ordering::AcqRel);
        if claimed != MODE_NONE {
            return Some(Request {
                mode: claimed,
                checkpoint: None,
            });
        }
    }
    if PENDING_CHECKPOINT_COUNT.load(Ordering::Relaxed) != 0
        && INFLIGHT_JOBS.load(Ordering::Relaxed) < MAX_QUEUED_CHECKPOINTS
    {
        let mut q = PENDING_CHECKPOINTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(req) = q.pop_front() {
            PENDING_CHECKPOINT_COUNT.store(q.len() as u32, Ordering::Release);
            return Some(Request {
                mode: MODE_CHECKPOINT,
                checkpoint: Some(req),
            });
        }
        PENDING_CHECKPOINT_COUNT.store(0, Ordering::Release);
    }
    None
}

/// Releases interactive single-shot busy state if `record()` failed.
pub(crate) fn cancel(mode: u8) {
    if mode != MODE_CHECKPOINT {
        done();
    }
}

/// Waits up to `timeout` for all submitted screenshot encode/alias jobs to finish.
pub fn drain(timeout: Duration) {
    let deadline = std::time::Instant::now() + timeout;
    let mut state = SAVER_STATE.lock().unwrap_or_else(|e| e.into_inner());
    while !state.jobs.is_empty() || state.active {
        let now = std::time::Instant::now();
        if now >= deadline {
            tracing::warn!(
                pending = state.jobs.len(),
                active = state.active,
                "screenshot: drain timed out before all jobs finished"
            );
            return;
        }
        let (next, _) = SAVER_IDLE
            .wait_timeout(state, deadline - now)
            .unwrap_or_else(|e| e.into_inner());
        state = next;
    }
}

fn done() {
    BUSY.store(false, Ordering::Release);
}

pub(crate) struct Taken {
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    kind: Kind,
    paper_white: u32,
    mode: u8,
    checkpoint: Option<CheckpointReq>,
    debug_snap: Option<DebugSnapshot>,
}

struct Job {
    taken: Taken,
    fence: ID3D12Fence,
}

// SAFETY: D3D12 objects are free-threaded; buffer is read on one thread after fence signals.
unsafe impl Send for Job {}

/// Records a non-blocking GPU readback copy of `picture` (in `COPY_SOURCE` state).
pub(crate) fn record(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    picture: &ID3D12Resource,
    format: DXGI_FORMAT,
    req: &Request,
) -> Option<Taken> {
    record_with_overlay(host, list, picture, format, req, false)
}

/// Like [`record`], with `overlay_baked = true` when the live F9 overlay was already
/// rendered into `picture` before copying (prevents double-stamping the compact card).
pub(crate) fn record_with_overlay(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    picture: &ID3D12Resource,
    format: DXGI_FORMAT,
    req: &Request,
    overlay_baked: bool,
) -> Option<Taken> {
    let pq = format == DXGI_FORMAT_R10G10B10A2_UNORM && crate::hdr::hdr_pq_active();
    let Some(kind) = Kind::of(format, pq) else {
        tracing::warn!(format = format.0, "screenshot: unsupported back-buffer format");
        return None;
    };
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    // SAFETY: live texture and valid out pointers.
    unsafe {
        let desc = picture.GetDesc();
        host.device
            .GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
    }
    let Some(buffer) = host.read_back_buffer(Pool::ReadBack, total) else {
        tracing::warn!(bytes = total, "screenshot: could not allocate readback buffer");
        return None;
    };
    // SAFETY: open command list, source in COPY_SOURCE, destination readback buffer in COPY_DEST.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(picture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    let debug_snap = should_stamp_debug_info(req.mode, debug_info_mode(), overlay_baked)
        .then(|| capture_debug_snapshot([footprint.Footprint.Width, footprint.Footprint.Height]));
    Some(Taken {
        buffer,
        footprint,
        kind,
        paper_white: crate::hdr::paper_white().round() as u32,
        mode: req.mode,
        checkpoint: req.checkpoint.clone(),
        debug_snap,
    })
}

/// Signals a dedicated fence behind the submitted copy and hands the job to the saver thread.
pub(crate) fn sent(host: &Host, taken: Taken) {
    // SAFETY: plain D3D12 fence creation.
    let fence = match unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
        Ok(f) => f,
        Err(e) => return unsent(taken, format_args!("no fence ({e})")),
    };
    if let Err(e) = host.signal_graphics(&fence, 1) {
        return unsent(taken, format_args!("fence signal failed ({e})"));
    }
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        std::thread::Builder::new()
            .name("larp-screenshot".into())
            .spawn(saver)
            .is_ok()
    });
    if !started {
        return unsent(taken, format_args!("failed to spawn saver thread"));
    }
    let mut state = SAVER_STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.jobs.push_back(Job { taken, fence });
    INFLIGHT_JOBS.fetch_add(1, Ordering::AcqRel);
    drop(state);
    JOB_READY.notify_one();
}

pub(crate) fn unsent(taken: Taken, why: std::fmt::Arguments) {
    tracing::warn!("screenshot not saved: {why}");
    let mode = taken.mode;
    std::mem::forget(taken);
    if mode != MODE_CHECKPOINT {
        done();
    }
}

fn saver() {
    // SAFETY: COM initialized once on our dedicated saver thread.
    let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    loop {
        let job = {
            let mut state = SAVER_STATE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = state.jobs.pop_front() {
                    state.active = true;
                    break job;
                }
                state.active = false;
                SAVER_IDLE.notify_all();
                state = JOB_READY.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        let mode = job.taken.mode;
        let _zone = larp_tracy::zone!("screenshot: save");
        save(job);
        INFLIGHT_JOBS.fetch_sub(1, Ordering::AcqRel);
        if mode != MODE_CHECKPOINT {
            done();
        }
    }
}

fn save(job: Job) {
    let Job { taken, fence } = job;
    if let Err(why) = wait(&fence) {
        tracing::warn!("screenshot not saved: {why}");
        std::mem::forget(taken);
        return;
    }
    let Taken {
        buffer,
        footprint,
        kind,
        paper_white,
        mode,
        checkpoint,
        debug_snap,
    } = taken;
    let f = footprint.Footprint;
    let size = [f.Width, f.Height];
    let pitch = f.RowPitch as usize;
    let len = pitch * (f.Height as usize).saturating_sub(1) + f.Width as usize * kind.bytes();
    let mut data = std::ptr::null_mut();
    // SAFETY: copy fence completed; mapping spans readback rows.
    let mut pictures = unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            tracing::warn!("screenshot: readback buffer map failed");
            return;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
        let pictures = convert(kind, size, pitch, rows, paper_white as f32);
        buffer.Unmap(0, None);
        pictures
    };
    drop(buffer);

    if mode == MODE_FILE
        && let Some(snap) = debug_snap.as_ref()
    {
        stamp_debug_panel(&mut pictures.sdr, size, snap);
    }

    if mode == MODE_CLIPBOARD {
        if copy_bgr24_to_clipboard(&pictures.sdr, size) {
            tracing::info!(width = size[0], height = size[1], "screenshot: copied to clipboard");
            show_note("Screenshot copied to clipboard");
        }
        return;
    }

    let (png, jxr, alias, show_banner) = if mode == MODE_CHECKPOINT {
        let Some(target) = checkpoint else {
            return;
        };
        if let Some(parent) = target.path.parent()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            tracing::warn!(error = %e, folder = %parent.display(), "screenshot: cannot create checkpoint folder");
            return;
        }
        let jxr = target.path.with_extension("jxr");
        (target.path, jxr, target.alias_path, false)
    } else {
        let folder = if mode == MODE_PHOTO {
            photo_folder()
        } else {
            FOLDER
                .get()
                .cloned()
                .unwrap_or_else(|| PathBuf::from("screenshots"))
        };
        if let Err(e) = std::fs::create_dir_all(&folder) {
            tracing::warn!(error = %e, folder = %folder.display(), "screenshot: cannot create folder");
            return;
        }
        let mut now = windows_sys::Win32::Foundation::SYSTEMTIME::default();
        // SAFETY: fills local time struct.
        unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut now) };
        let prefix = if mode == MODE_PHOTO { "photo" } else { "larp" };
        let stem = free_stem(&stem(prefix, &now), |s| {
            ["png", "jxr"].iter().any(|ext| folder.join(format!("{s}.{ext}")).exists())
        });
        (folder.join(format!("{stem}.png")), folder.join(format!("{stem}.jxr")), None, true)
    };
    let factory = match wic() {
        Ok(factory) => factory,
        Err(e) => {
            tracing::warn!(error = %e, "screenshot: WIC factory unavailable");
            return;
        }
    };
    let png_saved = encode(
        &factory,
        &png,
        &GUID_ContainerFormatPng,
        &GUID_WICPixelFormat24bppBGR,
        size,
        3,
        &pictures.sdr,
    )
    .inspect_err(|e| tracing::warn!(error = %e, path = %png.display(), "screenshot: PNG save failed"))
    .is_ok();
    if png_saved
        && let Some(alias) = alias.as_ref()
    {
        if let Some(parent) = alias.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(e) = std::fs::copy(&png, alias) {
            tracing::warn!(
                error = %e,
                from = %png.display(),
                to = %alias.display(),
                "screenshot: checkpoint alias copy failed"
            );
        }
    }
    let jxr_saved = if mode == MODE_FILE {
        pictures.hdr.as_ref().map(|half| {
            encode(
                &factory,
                &jxr,
                &GUID_ContainerFormatWmp,
                &GUID_WICPixelFormat64bppRGBAHalf,
                size,
                8,
                half,
            )
            .inspect_err(|e| tracing::warn!(error = %e, path = %jxr.display(), "screenshot: JXR save failed"))
            .is_ok()
        })
    } else {
        None
    };
    match (png_saved, jxr_saved) {
        (true, None) => {
            tracing::info!(path = %png.display(), width = size[0], height = size[1], "screenshot saved");
            if show_banner {
                show_note(if mode == MODE_PHOTO { "Photo saved" } else { "Screenshot saved" });
            }
        }
        (true, Some(true)) => {
            tracing::info!(
                path = %jxr.display(),
                png = %png.display(),
                width = size[0],
                height = size[1],
                paper_white,
                "screenshot saved (HDR .jxr + tone-mapped .png)"
            );
            show_note("HDR screenshot saved (.jxr + .png)");
        }
        (false, Some(true)) => {
            tracing::info!(path = %jxr.display(), "screenshot saved (HDR .jxr only)");
            show_note("HDR screenshot saved (.jxr)");
        }
        (true, Some(false)) => {
            tracing::info!(path = %png.display(), "screenshot saved (.png; .jxr failed)");
            show_note("Screenshot saved (.png)");
        }
        (false, _) => {}
    }
}

/// Shows a temporary top-of-screen banner on a background thread so input handlers
/// never block sleeping for the banner lifetime.
pub(crate) fn show_banner_note(text: String) {
    let _ = std::thread::Builder::new()
        .name("larp-banner".into())
        .spawn(move || show_note(&text));
}

fn show_note(text: &str) {
    let panel = Panel {
        columns: text.len() as u16,
        rows: vec![Row {
            band: Band::Plain,
            spans: vec![Span {
                column: 0,
                text: text.to_owned(),
                tone: Tone::Now,
            }],
        }],
    };
    let id = crate::overlay::show_at_top_numbered(panel);
    std::thread::sleep(Duration::from_secs(2));
    crate::overlay::hide_top_if(id);
}

fn set_clipboard_handle(format: u32, hmem: *mut c_void) -> bool {
    use windows_sys::Win32::Foundation::GlobalFree;
    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut opened = false;
    for attempt in 0..10 {
        // SAFETY: associates clipboard with current task.
        if unsafe { OpenClipboard(None) }.is_ok() {
            opened = true;
            break;
        }
        if attempt + 1 < 10 {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    if !opened {
        // SAFETY: not transferred to clipboard.
        unsafe { GlobalFree(hmem) };
        return false;
    }
    // SAFETY: clipboard open on this thread.
    let ok = unsafe { EmptyClipboard().is_ok() && SetClipboardData(format, Some(HANDLE(hmem))).is_ok() };
    // SAFETY: matches OpenClipboard.
    let _ = unsafe { CloseClipboard() };
    if !ok {
        // SAFETY: SetClipboardData did not take ownership.
        unsafe { GlobalFree(hmem) };
    }
    ok
}

/// Copies UTF-8 `text` to the Windows clipboard as `CF_UNICODETEXT` (UTF-16LE + NUL).
pub(crate) fn copy_text_to_clipboard(text: &str) -> bool {
    use windows_sys::Win32::Foundation::GlobalFree;
    use windows_sys::Win32::System::Memory::{
        GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock,
    };
    let mut utf16: Vec<u16> = text.encode_utf16().collect();
    utf16.push(0);
    let Some(total_bytes) = utf16.len().checked_mul(size_of::<u16>()) else {
        return false;
    };
    // SAFETY: Win32 movable global allocation transferred to clipboard on success.
    let hmem = unsafe { GlobalAlloc(GMEM_MOVEABLE, total_bytes) };
    if hmem.is_null() {
        return false;
    }
    // SAFETY: freshly allocated HGLOBAL.
    let ptr = unsafe { GlobalLock(hmem) };
    if ptr.is_null() {
        // SAFETY: unowned allocation.
        unsafe { GlobalFree(hmem) };
        return false;
    }
    // SAFETY: `ptr` has `total_bytes` writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(utf16.as_ptr(), ptr.cast::<u16>(), utf16.len());
        GlobalUnlock(hmem);
    }
    set_clipboard_handle(CF_UNICODETEXT, hmem)
}

fn copy_bgr24_to_clipboard(bgr24: &[u8], [width, height]: [u32; 2]) -> bool {
    use windows_sys::Win32::Foundation::GlobalFree;
    use windows_sys::Win32::System::Memory::{
        GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock,
    };
    let (w, h) = (width as usize, height as usize);
    let header_size = size_of::<BITMAPINFOHEADER>();
    let Some(pixel_bytes) = w.checked_mul(h).and_then(|n| n.checked_mul(4)) else {
        return false;
    };
    let Ok(image_size) = u32::try_from(pixel_bytes) else {
        return false;
    };
    let Some(total_size) = header_size.checked_add(pixel_bytes) else {
        return false;
    };
    let header = BITMAPINFOHEADER {
        biSize: header_size as u32,
        biWidth: width as i32,
        biHeight: height as i32, // bottom-up DIB
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB.0,
        biSizeImage: image_size,
        biXPelsPerMeter: 0,
        biYPelsPerMeter: 0,
        biClrUsed: 0,
        biClrImportant: 0,
    };
    // SAFETY: Win32 movable global allocation transferred to clipboard on success.
    let hmem = unsafe { GlobalAlloc(GMEM_MOVEABLE, total_size) };
    if hmem.is_null() {
        return false;
    }
    // SAFETY: freshly allocated HGLOBAL.
    let ptr = unsafe { GlobalLock(hmem) };
    if ptr.is_null() {
        // SAFETY: unowned allocation.
        unsafe { GlobalFree(hmem) };
        return false;
    }
    // SAFETY: `ptr` has `total_size` writable bytes.
    unsafe {
        ptr.cast::<BITMAPINFOHEADER>().write_unaligned(header);
        let dst = std::slice::from_raw_parts_mut(ptr.cast::<u8>().add(header_size), pixel_bytes);
        for y in 0..h {
            let src_row = &bgr24[(h - 1 - y) * w * 3..][..w * 3];
            let dst_row = &mut dst[y * w * 4..][..w * 4];
            for x in 0..w {
                dst_row[x * 4] = src_row[x * 3];
                dst_row[x * 4 + 1] = src_row[x * 3 + 1];
                dst_row[x * 4 + 2] = src_row[x * 3 + 2];
                dst_row[x * 4 + 3] = 255;
            }
        }
        GlobalUnlock(hmem);
    }
    set_clipboard_handle(CF_DIB, hmem)
}

fn wait(fence: &ID3D12Fence) -> Result<(), String> {
    if crate::host::fence_completed_value(fence) >= 1 {
        return Ok(());
    }
    // SAFETY: live fence and owned Win32 event closed before returning.
    unsafe {
        let event = CreateEventW(None, false, false, None).map_err(|e| format!("no event ({e})"))?;
        let waited = fence
            .SetEventOnCompletion(1, event)
            .map_err(|e| format!("SetEventOnCompletion failed ({e})"))
            .map(|()| WaitForSingleObject(event, COPY_WAIT_MS));
        let _ = CloseHandle(event);
        match waited? {
            WAIT_OBJECT_0 => Ok(()),
            _ => Err(format!("copy timed out after {} s", COPY_WAIT_MS / 1000)),
        }
    }
}

fn stem(prefix: &str, t: &windows_sys::Win32::Foundation::SYSTEMTIME) -> String {
    format!(
        "{prefix}-{:04}-{:02}-{:02}_{:02}-{:02}-{:02}",
        t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond
    )
}

fn free_stem(stem: &str, taken: impl Fn(&str) -> bool) -> String {
    (1..1000)
        .map(|n| if n == 1 { stem.to_owned() } else { format!("{stem}-{n}") })
        .find(|s| !taken(s))
        .unwrap_or_else(|| format!("{stem}-1000"))
}

fn wic() -> anyhow::Result<IWICImagingFactory> {
    // SAFETY: COM initialized on saver thread.
    Ok(unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None::<&IUnknown>, CLSCTX_INPROC_SERVER) }?)
}

fn encode(
    factory: &IWICImagingFactory,
    path: &Path,
    container: &GUID,
    format: &GUID,
    [width, height]: [u32; 2],
    bytes: u32,
    pixels: &[u8],
) -> anyhow::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp_path = PathBuf::from(tmp);
    let wide: Vec<u16> = tmp_path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: live WIC objects on saver thread; `pixels` holds `height * width * bytes` bytes.
    let written = unsafe {
        (|| -> anyhow::Result<()> {
            let stream = factory.CreateStream()?;
            stream.InitializeFromFilename(PCWSTR(wide.as_ptr()), GENERIC_WRITE.0)?;
            let encoder = factory.CreateEncoder(container, std::ptr::null())?;
            encoder.Initialize(&stream, WICBitmapEncoderNoCache)?;
            let (mut frame, mut options) = (None, None);
            encoder.CreateNewFrame(&mut frame, &mut options)?;
            let frame = frame.ok_or_else(|| anyhow::anyhow!("WIC gave no frame"))?;
            frame.Initialize(options.as_ref())?;
            frame.SetSize(width, height)?;
            let mut given = *format;
            frame.SetPixelFormat(&mut given)?;
            anyhow::ensure!(given == *format, "WIC rejected pixel format {format:?}");
            let stride = width * bytes;
            anyhow::ensure!(pixels.len() == stride as usize * height as usize, "pixel buffer size mismatch");
            frame.WritePixels(height, stride, pixels)?;
            frame.Commit()?;
            encoder.Commit()?;
            drop(frame);
            drop(encoder);
            drop(stream);
            Ok(())
        })()
    };
    if let Err(err) = written {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Rgba8,
    Bgra8,
    Rgb10,
    Pq10,
    ScRgb16,
}

impl Kind {
    fn of(format: DXGI_FORMAT, pq: bool) -> Option<Kind> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Kind::Rgba8,
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Kind::Bgra8,
            DXGI_FORMAT_R10G10B10A2_UNORM if pq => Kind::Pq10,
            DXGI_FORMAT_R10G10B10A2_UNORM => Kind::Rgb10,
            DXGI_FORMAT_R16G16B16A16_FLOAT => Kind::ScRgb16,
            _ => return None,
        })
    }

    fn bytes(self) -> usize {
        if self == Kind::ScRgb16 { 8 } else { 4 }
    }
}

struct Pictures {
    sdr: Vec<u8>,
    hdr: Option<Vec<u8>>,
}

fn convert(kind: Kind, [width, height]: [u32; 2], pitch: usize, rows: &[u8], paper_white: f32) -> Pictures {
    let (w, h) = (width as usize, height as usize);
    let mut sdr = Vec::with_capacity(w * h * 3);
    let hdr_kind = matches!(kind, Kind::Pq10 | Kind::ScRgb16);
    let mut hdr = Vec::with_capacity(if hdr_kind { w * h * 8 } else { 0 });
    let pq = if kind == Kind::Pq10 { pq_scrgb_table() } else { Vec::new() };
    let srgb = srgb_table();
    let scale = SCRGB_NITS / paper_white.max(1.0);
    for y in 0..h {
        let row = &rows[y * pitch..];
        for x in 0..w {
            match kind {
                Kind::Rgba8 => {
                    let p = &row[x * 4..x * 4 + 4];
                    sdr.extend([p[2], p[1], p[0]]);
                }
                Kind::Bgra8 => sdr.extend_from_slice(&row[x * 4..x * 4 + 3]),
                Kind::Rgb10 => {
                    let v = u32::from_le_bytes([row[x * 4], row[x * 4 + 1], row[x * 4 + 2], row[x * 4 + 3]]);
                    let c = |shift: u32| ((((v >> shift) & 1023) * 255 + 511) / 1023) as u8;
                    sdr.extend([c(20), c(10), c(0)]);
                }
                Kind::Pq10 | Kind::ScRgb16 => {
                    let (linear, halves) = if kind == Kind::Pq10 {
                        let v = u32::from_le_bytes([row[x * 4], row[x * 4 + 1], row[x * 4 + 2], row[x * 4 + 3]]);
                        let c = pq_to_scrgb(v, &pq);
                        (c, c.map(to_half))
                    } else {
                        let p = &row[x * 8..x * 8 + 6];
                        let halves = [0, 2, 4].map(|i| u16::from_le_bytes([p[i], p[i + 1]]));
                        (halves.map(from_half), halves)
                    };
                    for v in halves.into_iter().chain([HALF_ONE]) {
                        hdr.extend(v.to_le_bytes());
                    }
                    let [r, g, b] = linear.map(|c| srgb_byte(tone_map(c * scale), &srgb));
                    sdr.extend([b, g, r]);
                }
            }
        }
    }
    Pictures {
        sdr,
        hdr: hdr_kind.then_some(hdr),
    }
}

const SCRGB_NITS: f32 = 80.0;
const HALF_ONE: u16 = 0x3c00;
const P2020_TO_P709: [[f64; 3]; 3] = [
    [1.6604910, -0.5876411, -0.0728499],
    [-0.1245505, 1.1328999, -0.0083494],
    [-0.0181508, -0.1005789, 1.1187297],
];

/// SMPTE ST 2084 PQ EOTF: code in `[0, 1]` -> luminance in nits (`[0, 10000]`).
fn pq_decode(code: f64) -> f64 {
    if !code.is_finite() || code <= 0.0 {
        return 0.0;
    }
    let e = code.min(1.0);
    const M1: f64 = 0.1593017578125;
    const M2: f64 = 78.84375;
    const C1: f64 = 0.8359375;
    const C2: f64 = 18.8515625;
    const C3: f64 = 18.6875;
    let p = e.powf(1.0 / M2);
    let num = (p - C1).max(0.0);
    let den = (C2 - C3 * p).max(1e-12);
    (num / den).powf(1.0 / M1) * 10_000.0
}

fn pq_scrgb_table() -> Vec<f64> {
    (0..1024)
        .map(|code| pq_decode(f64::from(code) / 1023.0) / f64::from(SCRGB_NITS))
        .collect()
}

fn pq_to_scrgb(word: u32, table: &[f64]) -> [f32; 3] {
    let c = [word & 1023, (word >> 10) & 1023, (word >> 20) & 1023].map(|code| table[code as usize]);
    P2020_TO_P709.map(|row| (row[0] * c[0] + row[1] * c[1] + row[2] * c[2]) as f32)
}

const KNEE: f32 = 0.75;

fn tone_map(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 {
        0.0
    } else if x <= KNEE {
        x
    } else if x >= 1.0 {
        1.0
    } else {
        let t = (x - KNEE) / (1.0 - KNEE);
        1.0 - (1.0 - KNEE) * (1.0 - t) * (1.0 - t) * (1.0 + t)
    }
}

fn srgb_encode(linear: f32) -> f32 {
    if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

const SRGB_STEPS: usize = 1 << 14;

fn srgb_table() -> Vec<u8> {
    (0..=SRGB_STEPS)
        .map(|i| (srgb_encode(i as f32 / SRGB_STEPS as f32) * 255.0).round() as u8)
        .collect()
}

fn srgb_byte(v: f32, table: &[u8]) -> u8 {
    table[(v.clamp(0.0, 1.0) * SRGB_STEPS as f32).round() as usize]
}

fn to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let round = |kept: u32, rest: u32, half: u32| {
        kept + u32::from(rest > half || (rest == half && kept & 1 == 1))
    };
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        return sign | round(m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1)) as u16;
    }
    sign | round(((e as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000) as u16
}

fn from_half(h: u16) -> f32 {
    let (exp, man) = (i32::from((h >> 10) & 0x1f), f32::from(h & 0x3ff));
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if h & 0x8000 != 0 { -v } else { v }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_and_half_and_sdr_conversion_work() {
        assert_eq!(pq_decode(0.0), 0.0);
        assert!((pq_decode(1.0) - 10_000.0).abs() < 1e-3);
        assert!((pq_decode(0.5081) - 100.0).abs() < 0.2);
        assert_eq!(to_half(1.0), 0x3c00);
        assert_eq!(to_half(125.0), 0x57d0);
        let rows = [10u8, 20, 30, 255, 40, 50, 60, 0];
        let out = convert(Kind::Rgba8, [2, 1], 8, &rows, 150.0);
        assert_eq!(out.sdr, [30, 20, 10, 60, 50, 40]);
        assert!(out.hdr.is_none());
    }

    #[test]
    fn shot_debug_mode_parse_and_stamp_gating() {
        assert_eq!(ShotDebugMode::parse("compact"), ShotDebugMode::Compact);
        assert_eq!(ShotDebugMode::parse("1"), ShotDebugMode::Compact);
        assert_eq!(ShotDebugMode::parse("f9"), ShotDebugMode::F9);
        assert_eq!(ShotDebugMode::parse("FULL"), ShotDebugMode::F9);
        assert_eq!(ShotDebugMode::parse("box"), ShotDebugMode::F9);
        assert_eq!(ShotDebugMode::parse("off"), ShotDebugMode::Off);
        assert_eq!(ShotDebugMode::parse("0"), ShotDebugMode::Off);
        assert_eq!(ShotDebugMode::parse("unknown"), ShotDebugMode::Compact);

        assert!(should_stamp_debug_info(MODE_FILE, ShotDebugMode::Compact, false));
        assert!(should_stamp_debug_info(MODE_FILE, ShotDebugMode::F9, false));
        assert!(!should_stamp_debug_info(MODE_FILE, ShotDebugMode::F9, true));
        assert!(!should_stamp_debug_info(MODE_FILE, ShotDebugMode::Off, false));
        // Hard invariant: visual-guard checkpoints, Photo Mode, and clipboard stay unstamped.
        for cfg in [ShotDebugMode::Compact, ShotDebugMode::F9, ShotDebugMode::Off] {
            for mode in [MODE_CHECKPOINT, MODE_PHOTO, MODE_CLIPBOARD] {
                assert!(!should_stamp_debug_info(mode, cfg, false));
                assert!(!should_stamp_debug_info(mode, cfg, true));
            }
        }
    }

    #[test]
    fn debug_panel_formats_pose_and_blends_without_oob() {
        let snap = DebugSnapshot {
            version: "v6.11.1".into(),
            output: (1920, 1080),
            scale_label: "DLSS 67%".into(),
            hdr: true,
            fps: Some(62.4),
            frame_ms: Some(16.0),
            low1_fps: Some(48.2),
            gpu_busy_pct: Some(96.0),
            vram_used_gb: Some(6.8),
            vram_budget_gb: Some(12.0),
            drops: 0,
            misses: 0,
            fg: Some("DLSS 2x".into()),
            compiling: Some((2, 9)),
            world: Some(crate::overlay::perf::WorldTelemetry {
                x: 124.2,
                y: -88.5,
                z: 14.1,
                heading_deg: 45.0,
                hour: 12,
                minute: 30,
            }),
            cam: Some(crate::overlay::perf::CameraPose {
                x: 127.8,
                y: -91.2,
                z: 16.0,
                yaw_deg: 44.0,
                pitch_deg: -12.0,
                roll_deg: 2.0,
                fov_deg: 55.0,
            }),
        };
        let panel = build_debug_panel(&snap);
        assert_eq!(panel.rows.len(), 5);
        assert!(panel.rows[1].spans[1].text.contains("HDR"));
        assert!(panel.rows[2].spans[1].text.contains("124.2, -88.5, 14.1"));
        assert!(panel.rows[2].spans[1].text.contains("12:30"));
        assert!(panel.rows[3].spans[1].text.contains("r 2"));
        assert!(panel.rows[4].spans[1].text.contains("PSO 2+9"));

        // Verify bottom-left blend alters corner pixels while leaving top-right untouched.
        let mut sdr = vec![200u8; 1280 * 720 * 3];
        stamp_debug_panel(&mut sdr, [1280, 720], &snap);
        let top_right = (1279) * 3;
        assert_eq!(&sdr[top_right..top_right + 3], &[200, 200, 200]);
        let bot_left = (720 - 20) * 1280 * 3 + 20 * 3;
        assert_ne!(&sdr[bot_left..bot_left + 3], &[200, 200, 200]);

        // Tiny image safety: must clip cleanly without panicking.
        let mut tiny = vec![10u8; 4 * 4 * 3];
        stamp_debug_panel(&mut tiny, [4, 4], &snap);
    }
}
