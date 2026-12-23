//! Opt-in NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX Feature ID 15).
//!
//! Strictly opt-in (`LARP_FRAME_WARP=1`, default **OFF**) with zero VRAM and negligible
//! idle overhead when disabled. Every candidate `nvngx_latewarp.dll` is fail-closed verified
//! via [`crate::dlssnr::verify_nvidia_signature`] (`WinVerifyTrust` + `NVIDIA Corporation`
//! signer) before NGX ever touches it.
//!
//! Attribution:
//! - Analytic distortion field (`field.rs`), mirrored edge padding (`margin.rs`), camera
//!   tuning defaults, and NGX Feature 15 integration adapted from `01-vodka` `b97d1a94` /
//!   `tomk134/vodka-fw` (`GPL-3.0-or-later`).
//! - Online axis gain/sign estimator ([`AxisGainEstimator`]) is a clean-room bounded
//!   implementation written from scratch (trimmed central mean + consistency gate +
//!   asymmetric confidence EMA).
//! - Uses D3D12 Enhanced Barriers exclusively (`barriers::bracket`, `record_textures`,
//!   `record_state_transitions`; zero legacy `ResourceBarrier`).

use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::host::Host;

pub mod field;
mod margin;

/// NVIDIA NGX Feature ID 15 (`NVSDK_NGX_Feature_Reserved15` = Reflex 2 Latewarp).
pub const NGX_FEATURE_LATEWARP: i32 = 15;

/// Row-major, row-vector (`v_row * M`) camera matrices for Reflex 2 Frame Warp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub to_world: [[f64; 4]; 4],
    pub from_world: [[f64; 4]; 4],
    pub to_clip: [[f64; 4]; 4],
    pub from_clip: [[f64; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov: f32,
    pub aspect: f32,
}

fn mul4(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum())
    })
}

impl View {
    /// Computes the clip-space transform mapping clip coordinates from `self` into `target`.
    pub fn clip_to_clip_of(&self, target: &Self) -> [[f64; 4]; 4] {
        let to_world = mul4(&self.from_clip, &self.to_world);
        let to_target_view = mul4(&to_world, &target.from_world);
        mul4(&to_target_view, &target.to_clip)
    }
}

/// Selection mode (`LARP_FRAME_WARP` or settings UI).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    On = 1,
}

impl Mode {
    pub fn from_u8(v: u8) -> Self {
        if v == 0 { Self::Off } else { Self::On }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "disabled" | "default" => Some(Self::Off),
            "1" | "on" | "true" | "yes" | "enabled" | "auto" | "nvidia" | "reflex2" | "latewarp" => {
                Some(Self::On)
            }
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::On => "Reflex 2",
        }
    }
}

static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static ENV_INIT: OnceLock<CameraTuning> = OnceLock::new();
static WITH_FG: AtomicBool = AtomicBool::new(true);
const DEFAULT_REACH_DEG: f32 = 1.9;
static MAX_DEG_BITS: AtomicU32 = AtomicU32::new(DEFAULT_REACH_DEG.to_bits());
static INPUT_DELAY_MS_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());

#[derive(Clone, Copy, Debug, PartialEq)]
struct CameraTuning {
    orbit: f64,
    stick_pitch: f64,
}

impl CameraTuning {
    fn parse(orbit: Option<&str>, stick_pitch: Option<&str>) -> Self {
        fn fraction(value: Option<&str>) -> f64 {
            value
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map_or(0.0, |v| v.clamp(0.0, 1.0))
        }
        Self { orbit: fraction(orbit), stick_pitch: fraction(stick_pitch) }
    }
}

fn switch(value: Option<&str>, default: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "0" | "off" | "false" | "no") => false,
        Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes") => true,
        _ => default,
    }
}

pub fn parse_reach_env(text: &str) -> Option<f32> {
    text.trim().parse::<f32>().ok().filter(|d| d.is_finite()).map(|d| d.clamp(0.5, 15.0))
}

fn resolve_reach(env: Option<&str>, setting: Option<f32>) -> f32 {
    env.and_then(parse_reach_env)
        .or(setting.filter(|d| d.is_finite()))
        .unwrap_or(DEFAULT_REACH_DEG)
        .clamp(0.5, 15.0)
}

pub fn set_reach(degrees: Option<f32>) {
    let env = std::env::var("LARP_FRAME_WARP_MAX_DEG").ok();
    let reach = resolve_reach(env.as_deref(), degrees);
    if MAX_DEG_BITS.swap(reach.to_bits(), Ordering::Relaxed) != reach.to_bits() {
        tracing::info!(max_deg = reach, "frame warp: reach changed");
    }
}

/// Reason Frame Warp is active or paused as of the last presented frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WarpState {
    Ready = 0,
    Active = 1,
    MissingDll = 2,
    NgxFailed = 3,
    BlockedByFg = 4,
    FieldRefused = 5,
    Stretched = 6,
    CalibratingMouse = 7,
    NoUiPlane = 8,
}

impl WarpState {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Active,
            2 => Self::MissingDll,
            3 => Self::NgxFailed,
            4 => Self::BlockedByFg,
            5 => Self::FieldRefused,
            6 => Self::Stretched,
            7 => Self::CalibratingMouse,
            8 => Self::NoUiPlane,
            _ => Self::Ready,
        }
    }
}

static STATE: AtomicU8 = AtomicU8::new(WarpState::Ready as u8);
static NGX_FAILED: AtomicBool = AtomicBool::new(false);
static WARP_INITIALIZED: AtomicBool = AtomicBool::new(false);
static BLOCK_LOCKED: AtomicBool = AtomicBool::new(false);
static MENU_LOCKED: AtomicBool = AtomicBool::new(false);
static FIRST_PERSON: AtomicBool = AtomicBool::new(false);
static VEHICLE: AtomicBool = AtomicBool::new(false);
static TRACE: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(1);
static TIMING_PUBLICATION: Mutex<()> = Mutex::new(());
static LAST_GPU_US: AtomicU32 = AtomicU32::new(0);
static LAST_AGE_MS_X10: AtomicU32 = AtomicU32::new(0);
static LAST_WARP_DEG_X100: AtomicU32 = AtomicU32::new(0);
static WARPED_FRAMES: AtomicU64 = AtomicU64::new(0);
static SKIPPED_FRAMES: AtomicU64 = AtomicU64::new(0);

#[inline]
fn look_locked() -> bool {
    BLOCK_LOCKED.load(Ordering::Acquire) || MENU_LOCKED.load(Ordering::Acquire)
}

pub(crate) fn reserve_active() -> bool {
    active() && WARP_INITIALIZED.load(Ordering::Relaxed) && !NGX_FAILED.load(Ordering::Relaxed)
}

pub fn note(state: WarpState) {
    if active() {
        STATE.store(state as u8, Ordering::Relaxed);
    }
}

fn clear_state(state: WarpState) {
    let _ = STATE.compare_exchange(state as u8, WarpState::Ready as u8, Ordering::Relaxed, Ordering::Relaxed);
}

pub fn clear_field_refused() {
    clear_state(WarpState::FieldRefused);
}

/// UI-plane protection: refuses direct warp when HUD is baked into the scene buffer.
pub fn direct_inputs<T>(has_ui_plane: bool, inputs: Option<T>) -> Option<T> {
    if !has_ui_plane {
        if inputs.is_some() {
            note(WarpState::NoUiPlane);
        }
        return None;
    }
    if inputs.is_none() && STATE.load(Ordering::Relaxed) == WarpState::NoUiPlane as u8 {
        clear_state(WarpState::NoUiPlane);
    }
    inputs
}

fn backend_blocker(dll_present: bool, failed: bool) -> Option<WarpState> {
    if !dll_present {
        Some(WarpState::MissingDll)
    } else if failed {
        Some(WarpState::NgxFailed)
    } else {
        None
    }
}

fn current_state() -> WarpState {
    if let Some(reason) = backend_blocker(latewarp_dll().is_some(), NGX_FAILED.load(Ordering::Relaxed)) {
        return reason;
    }
    if crate::xefg::presents() {
        return WarpState::BlockedByFg;
    }
    WarpState::from_u8(STATE.load(Ordering::Relaxed))
}

/// Initializes opt-in `LARP_FRAME_WARP` (default OFF) and tuning overrides once.
pub fn init_from_env() {
    camera_tuning();
    if switch(std::env::var("LARP_FRAME_WARP").ok().as_deref(), false) {
        set_mode(Mode::On);
    }
}

fn camera_tuning() -> &'static CameraTuning {
    ENV_INIT.get_or_init(|| {
        TRACE.store(std::env::var("LARP_FRAME_WARP_TRACE").as_deref() == Ok("1"), Ordering::Relaxed);
        let with_fg = std::env::var("LARP_FRAME_WARP_WITH_FG").ok();
        WITH_FG.store(switch(with_fg.as_deref(), true), Ordering::Relaxed);
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_MAX_DEG")
            && let Some(deg) = parse_reach_env(&v)
        {
            MAX_DEG_BITS.store(deg.to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_INPUT_DELAY_MS")
            && let Ok(ms) = v.trim().parse::<f32>()
            && ms.is_finite()
        {
            INPUT_DELAY_MS_BITS.store(ms.clamp(0.0, 50.0).to_bits(), Ordering::Relaxed);
        }
        let orbit = std::env::var("LARP_FRAME_WARP_ORBIT").ok();
        let pitch = std::env::var("LARP_FRAME_WARP_PITCH").ok();
        let tuning = CameraTuning::parse(orbit.as_deref(), pitch.as_deref());
        tracing::info!(
            with_fg = WITH_FG.load(Ordering::Relaxed),
            fg_field = fg_field(),
            orbit = tuning.orbit,
            stick_pitch = tuning.stick_pitch,
            edge_pad = edge_pad(),
            max_deg = f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)),
            "frame warp: tuning initialized (opt-in LARP_FRAME_WARP=1)"
        );
        tuning
    })
}

pub fn set_mode(mode: Mode) {
    camera_tuning();
    let _publication = TIMING_PUBLICATION.lock().unwrap_or_else(|e| e.into_inner());
    let prev = MODE.swap(mode as u8, Ordering::AcqRel);
    if prev != mode as u8 {
        GENERATION.fetch_add(1, Ordering::AcqRel);
        STATE.store(WarpState::Ready as u8, Ordering::Relaxed);
        if mode == Mode::Off {
            WARP_INITIALIZED.store(false, Ordering::Relaxed);
            WARPED_FRAMES.store(0, Ordering::Relaxed);
            SKIPPED_FRAMES.store(0, Ordering::Relaxed);
            LAST_GPU_US.store(0, Ordering::Relaxed);
            LAST_AGE_MS_X10.store(0, Ordering::Relaxed);
            LAST_WARP_DEG_X100.store(0, Ordering::Relaxed);
            TRIM_DISABLED.store(true, Ordering::Release);
        }
    }
}

#[inline]
pub fn mode() -> Mode {
    Mode::from_u8(MODE.load(Ordering::Relaxed))
}

#[inline]
pub fn active() -> bool {
    MODE.load(Ordering::Relaxed) != Mode::Off as u8
}

#[inline]
pub fn wants_inputs() -> bool {
    active() && backend_blocker(latewarp_dll().is_some(), NGX_FAILED.load(Ordering::Relaxed)).is_none()
}

#[inline]
pub fn with_fg_active() -> bool {
    active() && WITH_FG.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WarpPath {
    Direct,
    FrameGeneration,
    RotationField,
}

impl WarpPath {
    pub fn for_generation(has_ui_plane: bool, field: bool, refused: bool) -> Option<Self> {
        if !has_ui_plane {
            return None;
        }
        match (field, refused) {
            (false, _) => Some(Self::FrameGeneration),
            (true, false) => Some(Self::RotationField),
            (true, true) => None,
        }
    }

    fn radius(self, radius: f64) -> f64 {
        if self == Self::RotationField { 0.0 } else { radius }
    }
}

pub fn generation_path(has_ui_plane: bool, refused: bool) -> Option<WarpPath> {
    if !with_fg_active() {
        return None;
    }
    WarpPath::for_generation(has_ui_plane, fg_field(), refused)
}

fn fg_field() -> bool {
    static FIELD: OnceLock<bool> = OnceLock::new();
    *FIELD.get_or_init(|| switch(std::env::var("LARP_FRAME_WARP_FG_FIELD").ok().as_deref(), true))
}

const DEFAULT_EDGE_PAD: u32 = 96;

fn margin_pixels(value: Option<&str>) -> u32 {
    value
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_EDGE_PAD)
        .min(256)
        / 8
        * 8
}

fn edge_pad() -> u32 {
    static PAD: OnceLock<u32> = OnceLock::new();
    *PAD.get_or_init(|| margin_pixels(std::env::var("LARP_FRAME_WARP_EDGE_PAD").ok().as_deref()))
}

#[derive(Clone, Copy, Debug)]
pub struct OverlayStats {
    pub state: WarpState,
    pub with_fg: bool,
    pub gpu_us: u64,
    pub age_ms: f32,
    pub warp_deg: f32,
}

impl OverlayStats {
    fn now() -> Self {
        Self {
            state: current_state(),
            with_fg: WITH_FG.load(Ordering::Relaxed),
            gpu_us: u64::from(LAST_GPU_US.load(Ordering::Relaxed)),
            age_ms: LAST_AGE_MS_X10.load(Ordering::Relaxed) as f32 / 10.0,
            warp_deg: LAST_WARP_DEG_X100.load(Ordering::Relaxed) as f32 / 100.0,
        }
    }

    fn status(&self) -> String {
        match self.state {
            WarpState::MissingDll => "Signed nvngx_latewarp.dll missing or untrusted".to_owned(),
            WarpState::NgxFailed => "NVIDIA Reflex 2 unavailable: NGX feature 15 failed".to_owned(),
            WarpState::BlockedByFg if !self.with_fg => "Paused: frame gen active and LARP_FRAME_WARP_WITH_FG=0".to_owned(),
            WarpState::BlockedByFg => "Paused: FSR/XeSS frame generation active".to_owned(),
            WarpState::FieldRefused => "Paused: DLSS-G refused distortion field (until resize)".to_owned(),
            WarpState::Stretched => "Paused: picture stretched to the window".to_owned(),
            WarpState::NoUiPlane => "Paused: no separate UI plane (HUD baked in scene)".to_owned(),
            WarpState::CalibratingMouse => "NVIDIA Reflex 2 (estimating mouse gain...)".to_owned(),
            WarpState::Ready => "NVIDIA Reflex 2 ready (warps while camera turns)".to_owned(),
            WarpState::Active if self.gpu_us > 0 => format!(
                "NVIDIA Reflex 2 | {} us GPU | age {:.1} ms | {:.2} deg",
                self.gpu_us, self.age_ms, self.warp_deg
            ),
            WarpState::Active => "NVIDIA Reflex 2 active".to_owned(),
        }
    }
}

#[inline]
pub fn overlay_stats() -> Option<OverlayStats> {
    active().then(OverlayStats::now)
}

pub fn status() -> String {
    overlay_stats().map(|s| s.status()).unwrap_or_default()
}

// ============================================================================
// 1. Coherent Input Watermarks & Clean-Room Online Axis Gain/Sign Estimator
// ============================================================================

const STICK_SCALE: f64 = 1_000_000.0;
const STICK_FRESH_NS: u64 = 50_000_000;
static EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn now_ns() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ConsumedInput {
    mouse_ts: u64,
    stick_ts: u64,
    stick_epoch: u64,
    scale: [f64; 2],
    generation: u64,
    first: bool,
    vehicle: bool,
    frame_ns: u64,
    pub mouse_x: i64,
    pub mouse_y: i64,
    pub stick_x: i64,
    pub stick_y: i64,
}

impl ConsumedInput {
    fn compatible(self, other: Self) -> bool {
        self.generation == other.generation && self.first == other.first && self.vehicle == other.vehicle
    }
}

pub fn snapshot_consumed() -> ConsumedInput {
    if !active() {
        return ConsumedInput::default();
    }
    let tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    ConsumedInput {
        generation: GENERATION.load(Ordering::Acquire),
        first: FIRST_PERSON.load(Ordering::Relaxed),
        vehicle: VEHICLE.load(Ordering::Relaxed),
        frame_ns: now_ns(),
        ..tracker.consumed
    }
}

#[inline]
pub fn record_mouse_counts(dx: i32, dy: i32) {
    if !active() || (dx == 0 && dy == 0) || look_locked() {
        return;
    }
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    let (x, y) = tracker.live_mouse;
    tracker.push_mouse(now_ns(), x + i64::from(dx), y + i64::from(dy));
}

pub fn mark_input_consumed(scale: [f32; 2]) {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        tracker.consumed.scale = scale.map(f64::from);
        tracker.consume_mouse(now_ns());
    }
}

pub fn discard_mouse() {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        if tracker.live_mouse != (tracker.consumed.mouse_x, tracker.consumed.mouse_y) {
            tracker.consume_mouse(now_ns());
            GENERATION.fetch_add(1, Ordering::AcqRel);
        }
    }
}

#[inline]
pub fn set_look_locked(locked: bool) {
    if BLOCK_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

#[inline]
pub fn set_menu_locked(locked: bool) {
    if MENU_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

#[inline]
pub fn set_first_person(on: bool) {
    FIRST_PERSON.store(on, Ordering::Relaxed);
}

#[inline]
pub fn set_vehicle(on: bool) {
    VEHICLE.store(on, Ordering::Relaxed);
}

pub fn record_stick(rx: f32, ry: f32) {
    if !active() || look_locked() {
        return;
    }
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    if active() && !look_locked() {
        let generation = GENERATION.load(Ordering::Acquire);
        tracker.integrate_stick(now_ns(), generation, rx, ry);
    }
}

fn stick_curve(rx: f32, ry: f32) -> (f64, f64) {
    const DEADZONE: f64 = 0.12;
    let (x, y) = (f64::from(rx), f64::from(ry));
    let mag = x.hypot(y);
    if mag <= DEADZONE || !mag.is_finite() {
        return (0.0, 0.0);
    }
    let norm = ((mag - DEADZONE) / (1.0 - DEADZONE)).min(1.0);
    let shaped = norm * (0.45 + 0.55 * norm);
    let s = shaped / mag;
    (x * s, y * s)
}

/// Clean-room minimal bounded online axis gain/sign estimator.
///
/// Collects signed `angle_rad / input_delta` ratios inside a 12-slot ring, computes a
/// trimmed central mean after discarding the outer quartiles, gates confidence `[0.0, 1.0]`
/// on relative spread and residual prediction error, and resets cleanly on sign flip or
/// sensitivity jump.
#[derive(Clone, Debug)]
pub struct AxisGainEstimator {
    ring: [f64; 12],
    filled: usize,
    cursor: usize,
    gain: f64,
    confidence: f64,
    min_delta: f64,
    max_delta: f64,
    min_gain: f64,
    max_gain: f64,
}

impl AxisGainEstimator {
    pub fn new(min_delta: f64, max_delta: f64, min_gain: f64, max_gain: f64) -> Self {
        Self {
            ring: [0.0; 12],
            filled: 0,
            cursor: 0,
            gain: 0.0,
            confidence: 0.0,
            min_delta,
            max_delta,
            min_gain,
            max_gain,
        }
    }

    pub fn reset(&mut self) {
        self.filled = 0;
        self.cursor = 0;
        self.gain = 0.0;
        self.confidence = 0.0;
    }

    pub fn seed_scale(&mut self, next_scale: f64, prev_scale: f64) {
        if !next_scale.is_finite() {
            return;
        }
        let mag = next_scale.abs();
        if !(self.min_gain..=self.max_gain).contains(&mag) {
            return;
        }
        if self.gain == 0.0
            || prev_scale == 0.0
            || (next_scale - prev_scale).abs() > 0.10 * prev_scale.abs()
            || next_scale * self.gain < 0.0
        {
            self.reset();
            self.gain = next_scale;
            self.confidence = 0.35;
        }
    }

    pub fn update(&mut self, delta: f64, angle_rad: f64) {
        if !delta.is_finite() || !angle_rad.is_finite() {
            return;
        }
        if delta.abs() < 1e-6 {
            // Uncommanded camera rotation decays confidence.
            if angle_rad.abs() > 0.01 {
                self.confidence *= 0.5;
            }
            return;
        }
        if self.gain != 0.0 {
            let predicted = self.gain * delta;
            let residual = (angle_rad - predicted).abs();
            let band = (2.0 * self.gain.abs()).min(0.003) + 0.25 * predicted.abs();
            if residual <= band {
                self.confidence += (1.0 - self.confidence) * 0.25;
            } else {
                self.confidence *= 0.5;
            }
        }
        let abs_d = delta.abs();
        if abs_d < self.min_delta || abs_d > self.max_delta {
            return;
        }
        let ratio = angle_rad / delta;
        if !ratio.is_finite() || !(self.min_gain..=self.max_gain).contains(&ratio.abs()) {
            return;
        }
        self.ring[self.cursor] = ratio;
        self.cursor = (self.cursor + 1) % self.ring.len();
        self.filled = (self.filled + 1).min(self.ring.len());
        if self.filled < 6 {
            return;
        }
        let mut sorted = [0.0f64; 12];
        sorted[..self.filled].copy_from_slice(&self.ring[..self.filled]);
        sorted[..self.filled].sort_by(f64::total_cmp);
        let trim = self.filled / 4;
        let core = &sorted[trim..self.filled - trim];
        if core.is_empty() {
            return;
        }
        let mean = core.iter().sum::<f64>() / core.len() as f64;
        let spread = core[core.len() - 1] - core[0];
        if mean.abs() >= self.min_gain && spread <= 0.25 * mean.abs() {
            if self.gain != 0.0 && mean * self.gain < 0.0 {
                self.confidence = 0.2;
            }
            self.gain = mean.clamp(-self.max_gain, self.max_gain);
            if self.confidence < 0.25 {
                self.confidence = 0.25;
            }
        }
    }

    pub fn effective_gain(&self) -> f64 {
        if self.confidence < 0.15 { 0.0 } else { self.gain * self.confidence }
    }

    pub fn confidence(&self) -> f64 {
        self.confidence
    }

    pub fn is_ready(&self) -> bool {
        self.gain != 0.0 && self.confidence >= 0.55
    }
}

#[derive(Clone, Copy, Debug)]
struct MouseSample {
    ts_ns: u64,
    x: i64,
    y: i64,
}

struct PoseTracker {
    tuning: CameraTuning,
    consumed: ConsumedInput,
    live_mouse: (i64, i64),
    correction: [f64; 2],
    orbit: Orbit,
    latest: Option<(View, ConsumedInput)>,
    budget: f64,
    mouse_history: VecDeque<MouseSample>,
    stick_generation: u64,
    stick_rx: f32,
    stick_ry: f32,
    mouse_yaw: AxisGainEstimator,
    mouse_pitch: AxisGainEstimator,
    cam_rate: [f64; 2],
    cam_rate_ns: u64,
    frame_s: f64,
    stick_mean: [f64; 2],
    suppressed_cam_sign: [f64; 2],
    span: f64,
    prev_view: Option<View>,
    prev_consumed: Option<ConsumedInput>,
}

impl PoseTracker {
    fn new(tuning: CameraTuning) -> Self {
        Self {
            tuning,
            consumed: ConsumedInput::default(),
            live_mouse: (0, 0),
            correction: [0.0; 2],
            orbit: Orbit::default(),
            latest: None,
            budget: 0.7,
            mouse_history: VecDeque::with_capacity(512),
            stick_generation: 0,
            stick_rx: 0.0,
            stick_ry: 0.0,
            mouse_yaw: AxisGainEstimator::new(4.0, 4000.0, 2e-5, 0.05),
            mouse_pitch: AxisGainEstimator::new(4.0, 4000.0, 2e-5, 0.05),
            cam_rate: [0.0; 2],
            cam_rate_ns: 0,
            frame_s: 0.0,
            stick_mean: [0.0; 2],
            suppressed_cam_sign: [0.0; 2],
            span: 0.0,
            prev_view: None,
            prev_consumed: None,
        }
    }

    fn consume_mouse(&mut self, ts: u64) {
        (self.consumed.mouse_x, self.consumed.mouse_y) = self.live_mouse;
        self.consumed.mouse_ts = ts;
    }

    fn push_mouse(&mut self, ts_ns: u64, x: i64, y: i64) {
        self.live_mouse = (x, y);
        if self.mouse_history.len() >= 512 {
            self.mouse_history.pop_front();
        }
        self.mouse_history.push_back(MouseSample { ts_ns, x, y });
    }

    fn live_mouse_at(&self, target: u64, base: ConsumedInput) -> (i64, i64) {
        self.mouse_history
            .iter()
            .rev()
            .find(|s| s.ts_ns <= target && s.ts_ns > base.mouse_ts)
            .map_or((base.mouse_x, base.mouse_y), |s| (s.x, s.y))
    }

    fn integrate_stick(&mut self, ts_ns: u64, generation: u64, rx: f32, ry: f32) {
        let prev_ts = self.consumed.stick_ts;
        if ts_ns == 0 || ts_ns < prev_ts {
            return;
        }
        let elapsed = ts_ns - prev_ts;
        if prev_ts == 0 || generation != self.stick_generation || elapsed > STICK_FRESH_NS {
            self.consumed.stick_epoch = self.consumed.stick_epoch.wrapping_add(1);
        } else if elapsed != 0 {
            let dt = elapsed as f64 * 1e-9;
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            self.consumed.stick_x += (sx * dt * STICK_SCALE).round() as i64;
            self.consumed.stick_y += (sy * dt * STICK_SCALE).round() as i64;
        }
        self.consumed.stick_ts = ts_ns;
        self.stick_generation = generation;
        self.stick_rx = rx;
        self.stick_ry = ry;
    }

    fn reset_prediction(&mut self) {
        self.orbit = Orbit::default();
        self.correction = [0.0; 2];
        self.cam_rate = [0.0; 2];
        self.cam_rate_ns = 0;
        self.frame_s = 0.0;
        self.stick_mean = [0.0; 2];
        self.suppressed_cam_sign = [0.0; 2];
        self.span = 0.0;
        self.mouse_history.clear();
        self.mouse_yaw.reset();
        self.mouse_pitch.reset();
    }

    fn mouse_rate(&self, cutoff: u64) -> Option<[f64; 2]> {
        let mut iter = self.mouse_history.iter().rev().skip_while(|s| s.ts_ns > cutoff);
        let last = iter.next()?;
        let gap = cutoff.saturating_sub(last.ts_ns);
        if gap >= 80_000_000 {
            return None;
        }
        let mut first = last;
        let mut reports = 0u64;
        for s in iter {
            let span = last.ts_ns.saturating_sub(s.ts_ns);
            if span > 150_000_000 {
                break;
            }
            first = s;
            reports += 1;
            let travel = ((last.x - s.x) as f64).hypot((last.y - s.y) as f64);
            if travel >= 16.0 && span >= 8_000_000 {
                break;
            }
        }
        let span = last.ts_ns.saturating_sub(first.ts_ns);
        if reports == 0 || span < 8_000_000 || gap > (3 * span / reports).max(12_000_000) {
            return None;
        }
        let counts = [(last.x - first.x) as f64, (last.y - first.y) as f64];
        if counts == [0.0; 2] {
            return None;
        }
        let seconds = span.max(cutoff.saturating_sub(first.ts_ns).saturating_sub(2_000_000)) as f64 * 1e-9;
        Some([
            self.mouse_yaw.effective_gain() * counts[0] / seconds,
            self.mouse_pitch.effective_gain() * counts[1] / seconds,
        ])
    }

    fn stick_rate(&self, now: u64) -> [f64; 2] {
        if self.consumed.stick_ts == 0
            || now.saturating_sub(self.consumed.stick_ts) >= STICK_FRESH_NS
            || self.cam_rate_ns == 0
            || now.saturating_sub(self.cam_rate_ns) >= 150_000_000
        {
            return [0.0; 2];
        }
        let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
        let held = |v: f64, mean: f64| {
            if mean.abs() < 0.02 || v * mean <= 0.0 { 0.0 } else { (v / mean).min(1.25) }
        };
        let rate = [
            self.cam_rate[0] * held(sx, self.stick_mean[0]),
            self.cam_rate[1] * held(sy, self.stick_mean[1]) * self.tuning.stick_pitch,
        ];
        let part = slow_fade(rate[0].hypot(rate[1]));
        rate.map(|r| r * part)
    }

    fn missed_present(&mut self) {
        self.prev_view = None;
        self.prev_consumed = None;
        self.latest = None;
        self.reset_prediction();
    }

    fn predict(&mut self, view: &View, c: ConsumedInput, now: u64, delay: u64, reset: bool) -> Prediction {
        let prev = self.prev_view.zip(self.prev_consumed);
        self.prev_view = Some(*view);
        self.prev_consumed = Some(c);
        let Some((v, p)) = prev else { return Prediction::default() };
        let (yaw, pitch, jump) = observed_camera_delta(&v, view);
        let dt = c.frame_ns.saturating_sub(p.frame_ns);
        if reset
            || !c.compatible(p)
            || dt == 0
            || dt > 120_000_000
            || yaw.hypot(pitch) > 0.61
            || jump > 6.0
            || (v.fov - view.fov).abs() > 0.12
            || dot3(axis(&v, 1), axis(view, 1)) < 0.9
        {
            self.reset_prediction();
            return Prediction::default();
        }
        let mouse = [(c.mouse_x - p.mouse_x) as f64, (c.mouse_y - p.mouse_y) as f64];
        let stick = [(c.stick_x - p.stick_x) as f64 / STICK_SCALE, (c.stick_y - p.stick_y) as f64 / STICK_SCALE];
        if stick == [0.0; 2] {
            self.mouse_yaw.seed_scale(c.scale[0], p.scale[0]);
            self.mouse_pitch.seed_scale(c.scale[1], p.scale[1]);
            self.mouse_yaw.update(mouse[0], yaw);
            self.mouse_pitch.update(mouse[1], pitch);
        }
        let seconds = dt as f64 * 1e-9;
        self.frame_s = if self.frame_s == 0.0 { seconds } else { self.frame_s + (seconds - self.frame_s) * 0.1 };
        let frame_s = self.frame_s.max(1e-4);
        let seen = [yaw / frame_s, pitch / frame_s];
        let fresh = self.cam_rate_ns != 0 && now.saturating_sub(self.cam_rate_ns) < 150_000_000;
        let speed = seen[0].hypot(seen[1]).max(self.cam_rate[0].hypot(self.cam_rate[1])).to_degrees();
        let quick = ((speed - 4.0) / 36.0).clamp(0.0, 1.0);
        let follow = if fresh { 1.0 - (-seconds / (0.27 - 0.233 * quick)).exp() } else { 1.0 };
        let prev_stick_mean = self.stick_mean;
        let continuous = c.stick_epoch == p.stick_epoch && p.stick_ts != 0;
        let sampled = continuous && c.stick_ts > p.stick_ts;
        let unchanged = continuous && c.stick_ts == p.stick_ts && stick == [0.0; 2] && now.saturating_sub(c.stick_ts) < STICK_FRESH_NS;
        let new_stick_mean = if sampled {
            let stick_s = (c.stick_ts - p.stick_ts) as f64 * 1e-9;
            stick.map(|a| a / stick_s)
        } else if unchanged {
            prev_stick_mean
        } else if p.stick_ts == 0 && c.stick_ts == 0 {
            stick.map(|a| a / seconds)
        } else {
            [0.0; 2]
        };
        for i in 0..2 {
            let stick_reversed = prev_stick_mean[i] * new_stick_mean[i] < 0.0;
            if self.suppressed_cam_sign[i] != 0.0 {
                if new_stick_mean[i].abs() < 0.02 || stick_reversed {
                    self.suppressed_cam_sign[i] = 0.0;
                } else if seen[i] * self.suppressed_cam_sign[i] > 0.0 || (unchanged && seen[i] == 0.0) {
                    self.cam_rate[i] = 0.0;
                    continue;
                } else {
                    self.suppressed_cam_sign[i] = 0.0;
                    self.cam_rate[i] = seen[i];
                    continue;
                }
            }
            if self.cam_rate[i] * seen[i] < 0.0 {
                self.cam_rate[i] = seen[i];
            } else if stick_reversed {
                self.suppressed_cam_sign[i] = if self.cam_rate[i] != 0.0 {
                    self.cam_rate[i].signum()
                } else {
                    seen[i].signum()
                };
                self.cam_rate[i] = 0.0;
            } else {
                self.cam_rate[i] += (seen[i] - self.cam_rate[i]) * follow;
            }
        }
        self.cam_rate_ns = now;
        self.stick_mean = new_stick_mean;
        if !c.first && !c.vehicle {
            self.orbit.observe(&v, view, mouse != [0.0; 2] || stick != [0.0; 2]);
        }
        let newer = self.latest.filter(|(n, b)| {
            let (x, y, d) = observed_camera_delta(view, n);
            delay == 0
                && b.compatible(c)
                && b.frame_ns > c.frame_ns
                && b.frame_ns <= now
                && b.frame_ns - c.frame_ns < 55_000_000
                && (n.fov - view.fov).abs() < 0.015
                && (b.mouse_x != c.mouse_x || b.mouse_y != c.mouse_y || b.stick_x != c.stick_x || b.stick_y != c.stick_y)
                && x.hypot(y) < 0.15
                && d < 0.6
                && dot3(axis(n, 1), axis(view, 1)) > 0.99
        });
        let (base, b) = newer.unwrap_or((*view, c));
        let (lx, ly, _) = observed_camera_delta(view, &base);
        let (mx, my) = if delay == 0 { self.live_mouse } else { self.live_mouse_at(now.saturating_sub(delay), b) };
        let remaining = [(mx - b.mouse_x) as f64, (my - b.mouse_y) as f64];
        let mut pad = [
            (self.consumed.stick_x - b.stick_x) as f64 / STICK_SCALE,
            (self.consumed.stick_y - b.stick_y) as f64 / STICK_SCALE,
        ];
        let elapsed = now.saturating_sub(self.consumed.stick_ts);
        if self.consumed.stick_ts != 0 && elapsed < STICK_FRESH_NS {
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            let s = elapsed.min(35_000_000) as f64 * 1e-9;
            pad[0] += sx * s;
            pad[1] += sy * s;
        }
        let use_mouse = remaining != [0.0; 2]
            || (pad == [0.0; 2] && (mouse != [0.0; 2] || (stick == [0.0; 2] && b.mouse_ts >= b.stick_ts)));
        let ts = if use_mouse { b.mouse_ts } else { b.stick_ts };
        let consumed = if use_mouse { c.mouse_ts } else { c.stick_ts };
        let span = now.saturating_sub(consumed) as f64 * 1e-9;
        let mut even = 1.0;
        if consumed > 0 && span > 0.002 && span < 0.1 {
            self.span = if self.span == 0.0 { span } else { self.span + (span - self.span) * 0.08 };
            even = (self.span / span).clamp(0.6, 1.6);
        }
        let mut raw = [lx, ly];
        if ts > 0 && now.saturating_sub(ts) < 100_000_000 {
            let whole = if self.span > 0.0 { self.span } else { span.min(0.1) };
            let reach = if span > 0.0 {
                whole * (now.saturating_sub(ts) as f64 * 1e-9 / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let turn = if use_mouse {
                let rate = self.mouse_rate(now.saturating_sub(delay)).unwrap_or([0.0; 2]);
                let exact = ((remaining[0].hypot(remaining[1]) - 2.0) / 6.0).clamp(0.0, 1.0);
                let g = [self.mouse_yaw.effective_gain(), self.mouse_pitch.effective_gain()];
                let t: [f64; 2] = std::array::from_fn(|i| {
                    exact * g[i] * remaining[i] * even + (1.0 - exact) * rate[i] * reach
                });
                let part = if reach > 0.0 { slow_fade(t[0].hypot(t[1]) / reach) } else { 1.0 };
                t.map(|v| v * part)
            } else if pad != [0.0; 2] && sampled && self.consumed.stick_epoch == c.stick_epoch {
                self.stick_rate(now).map(|r| r * reach)
            } else {
                [0.0; 2]
            };
            raw[0] += turn[0];
            raw[1] += turn[1];
        }
        let response = if c.first { 0.006 } else if c.vehicle { 0.022 } else { 0.013 };
        let alpha = 1.0 - (-seconds / response).exp();
        let time_gain = (0.0167 / seconds).clamp(0.45, 1.0);
        self.budget += (time_gain - self.budget) * 0.2;
        let profile = if c.first { 1.0 } else if c.vehicle { 0.36 } else { 0.68 };
        let zoom = (view.fov as f64 / 0.95).clamp(0.45, 1.0);
        let limit = (f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)) as f64).to_radians()
            * profile
            * self.budget
            * zoom;
        let goal = radial_clamp(raw, limit);
        for i in 0..2 {
            let old = self.correction[i];
            let weight = if old * goal[i] < 0.0 || goal[i] == 0.0 { alpha.max(0.88) } else { alpha };
            self.correction[i] += (goal[i] - old) * weight;
        }
        let mag = self.correction[0].hypot(self.correction[1]);
        if mag > limit {
            self.correction = self.correction.map(|x| x * limit / mag);
        }
        let trusted = newer.is_some()
            || !use_mouse
            || self.mouse_yaw.is_ready()
            || self.mouse_pitch.is_ready();
        Prediction {
            turn: self.correction,
            radius: self.orbit.effective() * self.tuning.orbit,
            calibrating: !trusted && !self.mouse_history.is_empty(),
            age_ms: if ts == 0 { 0.0 } else { (now.saturating_sub(ts) as f64 * 1e-6).min(100.0) },
        }
    }
}

pub fn clear_view() {
    POSE.lock().unwrap_or_else(|e| e.into_inner()).latest = None;
}

pub fn publish_view(view: Option<View>, c: ConsumedInput) {
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    tracker.latest = view.map(|v| (v, c));
}

pub fn missed_present() {
    POSE.lock().unwrap_or_else(|e| e.into_inner()).missed_present();
}

#[derive(Default)]
struct Prediction {
    turn: [f64; 2],
    radius: f64,
    age_ms: f64,
    calibrating: bool,
}

fn slow_fade(speed: f64) -> f64 {
    let t = ((speed.to_degrees() - 1.0) / 3.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn radial_clamp(turn: [f64; 2], limit: f64) -> [f64; 2] {
    let mag = turn[0].hypot(turn[1]);
    if !mag.is_finite() || mag < 1e-10 {
        return [0.0; 2];
    }
    turn.map(|x| x * soft_clamp(mag, limit) / mag)
}

fn axis(v: &View, row: usize) -> [f64; 3] {
    std::array::from_fn(|i| v.to_world[row][i])
}

#[derive(Default)]
struct Orbit {
    radius: f64,
    confidence: f64,
}

impl Orbit {
    fn observe(&mut self, prev: &View, cur: &View, driven: bool) {
        let back = std::array::from_fn(|i| cur.to_world[2][i] - prev.to_world[2][i]);
        let moved = std::array::from_fn(|i| cur.to_world[3][i] - prev.to_world[3][i]);
        let angle_sq = dot3(back, back);
        if !driven || angle_sq < 0.003_f64.powi(2) {
            if dot3(moved, moved) > 0.0004 {
                self.confidence *= 0.65;
            }
            return;
        }
        let r = dot3(moved, back) / angle_sq;
        let residual = std::array::from_fn(|i| moved[i] - r * back[i]);
        if !(0.45..=6.0).contains(&r) || dot3(residual, residual) > 0.12 * dot3(moved, moved) {
            self.confidence *= 0.55;
        } else if self.confidence < 0.05 {
            self.radius = r;
            self.confidence = 0.1;
        } else if (r - self.radius).abs() > 0.35 * self.radius {
            self.confidence *= 0.5;
        } else {
            self.radius += (r - self.radius) * 0.18;
            self.confidence = (self.confidence + 0.14).min(1.0);
        }
    }

    fn effective(&self) -> f64 {
        self.radius * ((self.confidence - 0.25) / 0.75).clamp(0.0, 1.0)
    }
}

struct LazyPose(OnceLock<Mutex<PoseTracker>>);
impl LazyPose {
    const fn new() -> Self {
        Self(OnceLock::new())
    }
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, PoseTracker>> {
        self.0.get_or_init(|| Mutex::new(PoseTracker::new(*camera_tuning()))).lock()
    }
}
static POSE: LazyPose = LazyPose::new();

// ============================================================================
// 2. Camera Geometry Helpers
// ============================================================================

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0; 3] }
}

fn rotate_axis(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(k, v);
    let kdv = dot3(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

#[inline]
pub(crate) fn soft_clamp(x: f64, limit: f64) -> f64 {
    if limit <= 0.0 {
        return 0.0;
    }
    let knee = limit * 0.75;
    let a = x.abs();
    if a <= knee {
        x
    } else {
        let excess = a - knee;
        let span = limit - knee;
        (knee + span * (excess / (excess + span))).copysign(x)
    }
}

pub(crate) fn observed_camera_delta(prev: &View, cur: &View) -> (f64, f64, f64) {
    let f_prev = axis(prev, 2).map(|x| -x);
    let f_cur = axis(cur, 2).map(|x| -x);
    let dyaw = (f_prev[1] * f_cur[0] - f_prev[0] * f_cur[1]).atan2(f_prev[0] * f_cur[0] + f_prev[1] * f_cur[1]);
    let elevation = |f: [f64; 3]| f[2].atan2(f[0].hypot(f[1]));
    let dpitch = elevation(f_cur) - elevation(f_prev);
    let d = std::array::from_fn::<f64, 3, _>(|i| cur.to_world[3][i] - prev.to_world[3][i]);
    (dyaw, dpitch, dot3(d, d).sqrt())
}

fn orbit_view(rendered: &View, yaw_right_rad: f64, pitch_up_rad: f64, radius: f64) -> View {
    let right0 = axis(rendered, 0);
    let back0 = axis(rendered, 2);
    let fwd0 = back0.map(|x| -x);
    let pos0 = axis(rendered, 3);
    let w_up = [0.0, 0.0, 1.0];
    let right1 = norm3(rotate_axis(right0, w_up, -yaw_right_rad));
    let fwd1 = norm3(rotate_axis(fwd0, w_up, -yaw_right_rad));
    let cur_pitch = dot3(fwd1, w_up).clamp(-1.0, 1.0).asin();
    let bound = 1.48_f64.max(cur_pitch.abs());
    let clamped_dp = (cur_pitch + pitch_up_rad).clamp(-bound, bound) - cur_pitch;
    let fwd2 = norm3(rotate_axis(fwd1, right1, clamped_dp));
    let up2 = norm3(cross3(right1, fwd2));
    let right2 = norm3(cross3(fwd2, up2));
    let back2 = fwd2.map(|x| -x);
    let shift = std::array::from_fn(|i| radius * (back2[i] - back0[i]));
    let gain = 0.05 / dot3(shift, shift).sqrt().max(0.05);
    let pos = std::array::from_fn(|i| pos0[i] + gain * shift[i]);
    View {
        to_world: [
            [right2[0], right2[1], right2[2], 0.0],
            [up2[0], up2[1], up2[2], 0.0],
            [back2[0], back2[1], back2[2], 0.0],
            [pos[0], pos[1], pos[2], 1.0],
        ],
        from_world: [
            [right2[0], up2[0], back2[0], 0.0],
            [right2[1], up2[1], back2[1], 0.0],
            [right2[2], up2[2], back2[2], 0.0],
            [-dot3(pos, right2), -dot3(pos, up2), -dot3(pos, back2), 1.0],
        ],
        ..*rendered
    }
}

#[inline]
fn to_f32_16(m: &[[f64; 4]; 4]) -> [f32; 16] {
    std::array::from_fn(|i| m[i / 4][i % 4] as f32)
}

// ============================================================================
// 3. Strictly Signed NVIDIA Reflex 2 (`nvngx_latewarp.dll`) Discovery & NGX
// ============================================================================

pub fn latewarp_dll_path() -> Option<PathBuf> {
    latewarp_dll().map(Path::to_path_buf)
}

pub fn latewarp_search_dir() -> Option<String> {
    latewarp_dll_path().and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
}

fn verify_candidate_dll(path: &Path) -> bool {
    match crate::dlssnr::verify_nvidia_signature(path) {
        Ok(()) => {
            tracing::info!(path = %path.display(), "frame warp: verified NVIDIA Authenticode signature on nvngx_latewarp.dll");
            true
        }
        Err(crate::dlssnr::VerifyError::MissingFile(_)) => false,
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                ?err,
                "frame warp: rejected nvngx_latewarp.dll (failed WinVerifyTrust / NVIDIA Corporation signer check)"
            );
            false
        }
    }
}

fn latewarp_dll() -> Option<&'static Path> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            let mut candidates: Vec<PathBuf> = Vec::new();
            for var in ["LARP_LATEWARP_PATH", "LARP_DLSS_PATH", "LARP_STREAMLINE_DIR"] {
                if let Ok(val) = std::env::var(var) {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        candidates.push(PathBuf::from(trimmed));
                    }
                }
            }
            if let Ok(exe) = std::env::current_exe()
                && let Some(dir) = exe.parent()
            {
                candidates.push(dir.to_path_buf());
                candidates.push(dir.join("dlss"));
                candidates.push(dir.join("streamline"));
            }
            for dir in &candidates {
                let dll = dir.join("nvngx_latewarp.dll");
                if verify_candidate_dll(&dll) {
                    return Some(dll);
                }
            }
            let ota_root = Path::new(r"C:\ProgramData\NVIDIA\NGX\models\latewarp");
            find_verified_recursive(ota_root, "nvngx_latewarp.dll", 4)
        })
        .as_deref()
}

fn find_verified_recursive(dir: &Path, target: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 || !dir.is_dir() {
        return None;
    }
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(target))
            && verify_candidate_dll(&p)
        {
            return Some(p);
        }
        if p.is_dir()
            && let Some(hit) = find_verified_recursive(&p, target, max_depth - 1)
        {
            return Some(hit);
        }
    }
    None
}

struct NgxLatewarpState {
    params: *mut crate::dlss::Params,
    handle: *mut c_void,
    width: u32,
    height: u32,
    frame_id: u32,
    mats: [[f32; 16]; 4],
    failed: bool,
}

// SAFETY: Accessed strictly under `ENGINE` mutex and `dlss::lock()`.
unsafe impl Send for NgxLatewarpState {}

impl NgxLatewarpState {
    fn new() -> Option<Self> {
        let dll = latewarp_dll()?;
        let state = Self::allocate(dll);
        if state.is_none() {
            NGX_FAILED.store(true, Ordering::Relaxed);
        }
        state
    }

    fn allocate(dll: &Path) -> Option<Self> {
        // Re-verify signature immediately before initializing NGX Feature 15.
        if crate::dlssnr::verify_nvidia_signature(dll).is_err() {
            tracing::warn!(dll = %dll.display(), "frame warp: signature re-check failed");
            return None;
        }
        let ngx = crate::dlss::ngx()?;
        let _guard = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: NGX core export under `dlss::lock()`.
        let r = unsafe { (ngx.allocate)(&mut params) };
        if !crate::dlss::succeeded(r) || params.is_null() {
            tracing::warn!(result = format_args!("{r:#x}"), "frame warp: AllocateParameters failed");
            return None;
        }
        Some(Self {
            params,
            handle: std::ptr::null_mut(),
            width: 0,
            height: 0,
            frame_id: 0,
            mats: [[0.0; 16]; 4],
            failed: false,
        })
    }

    fn release_feature(&mut self) {
        if !self.handle.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: live handle produced by `ngx.create`.
            unsafe { (ngx.release)(self.handle) };
        }
        self.handle = std::ptr::null_mut();
        self.width = 0;
        self.height = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        hudless: &ID3D12Resource,
        depth: &ID3D12Resource,
        output: &ID3D12Resource,
        out_size: [u32; 2],
        depth_size: [u32; 2],
        depth_inverted: bool,
        target: &View,
        rendered: &View,
    ) -> bool {
        if self.failed {
            return false;
        }
        let Some(ngx) = crate::dlss::ngx() else {
            self.failed = true;
            return false;
        };
        let _guard = crate::dlss::lock();
        let map = crate::dlss::Map { params: self.params, layout: ngx.layout };
        if self.handle.is_null() || self.width != out_size[0] || self.height != out_size[1] {
            if !self.handle.is_null() {
                unsafe { (ngx.release)(self.handle) };
                self.handle = std::ptr::null_mut();
            }
            map.set_u32(c"Latewarp.Output.Width", out_size[0]);
            map.set_u32(c"Latewarp.Output.Height", out_size[1]);
            let mut handle = std::ptr::null_mut();
            // SAFETY: live list, feature ID 15, live params.
            let r = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_LATEWARP, self.params, &mut handle) };
            if !crate::dlss::succeeded(r) || handle.is_null() {
                tracing::warn!(result = format_args!("{r:#x}"), "frame warp: CreateFeature(15) failed");
                self.failed = true;
                return false;
            }
            self.handle = handle;
            self.width = out_size[0];
            self.height = out_size[1];
        }
        self.mats[0] = to_f32_16(&target.from_world);
        self.mats[1] = to_f32_16(&target.to_clip);
        self.mats[2] = to_f32_16(&rendered.from_world);
        self.mats[3] = to_f32_16(&rendered.to_clip);
        map.set_resource(c"Latewarp.HudlessColor", hudless.as_raw());
        map.set_resource(c"Depth", depth.as_raw());
        map.set_resource(c"Output", output.as_raw());
        map.set_resource(c"Latewarp.Backbuffer", std::ptr::null_mut());
        map.set_resource(c"Latewarp.UIColorAlpha", std::ptr::null_mut());
        map.set_resource(c"MotionVectors", std::ptr::null_mut());
        map.set_resource(c"Latewarp.NoWarpMask", std::ptr::null_mut());
        map.set_resource(c"Latewarp.MatrixBuffer", std::ptr::null_mut());
        map.set_pointer(c"Latewarp.WorldToViewMatrix", self.mats[0].as_ptr().cast());
        map.set_pointer(c"Latewarp.ViewToClipMatrix", self.mats[1].as_ptr().cast());
        map.set_pointer(c"Latewarp.PrevRenderedWorldToViewMatrix", self.mats[2].as_ptr().cast());
        map.set_pointer(c"Latewarp.PrevRenderedViewToClipMatrix", self.mats[3].as_ptr().cast());
        for (bx, by, bw, bh, w, h) in [
            (
                c"Latewarp.HudlessColor.Subrect.Base.X",
                c"Latewarp.HudlessColor.Subrect.Base.Y",
                c"Latewarp.HudlessColor.Subrect.Width",
                c"Latewarp.HudlessColor.Subrect.Height",
                out_size[0],
                out_size[1],
            ),
            (
                c"Latewarp.Output.Subrect.Base.X",
                c"Latewarp.Output.Subrect.Base.Y",
                c"Latewarp.Output.Subrect.Width",
                c"Latewarp.Output.Subrect.Height",
                out_size[0],
                out_size[1],
            ),
            (
                c"Latewarp.Depth.Subrect.Base.X",
                c"Latewarp.Depth.Subrect.Base.Y",
                c"Latewarp.Depth.Subrect.Width",
                c"Latewarp.Depth.Subrect.Height",
                depth_size[0],
                depth_size[1],
            ),
        ] {
            map.set_u32(bx, 0);
            map.set_u32(by, 0);
            map.set_u32(bw, w);
            map.set_u32(bh, h);
        }
        map.set_i32(c"Latewarp.DepthInverted", i32::from(depth_inverted));
        map.set_i32(c"Latewarp.IsRenderedFrame", 0);
        map.set_u32(c"Latewarp.EvalFlags", 0);
        map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
        self.frame_id = self.frame_id.wrapping_add(1);
        map.set_u32(c"Latewarp.FrameID", self.frame_id);
        // SAFETY: inputs in NON_PIXEL_SHADER_RESOURCE, output in UNORDERED_ACCESS, mats alive.
        let r = unsafe { (ngx.evaluate)(list.as_raw(), self.handle, self.params, std::ptr::null()) };
        if !crate::dlss::succeeded(r) {
            tracing::warn!(result = format_args!("{r:#x}"), "frame warp: EvaluateFeature failed");
            self.failed = true;
            return false;
        }
        true
    }
}

impl Drop for NgxLatewarpState {
    fn drop(&mut self) {
        self.release_feature();
        if !self.params.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            unsafe { (ngx.destroy)(self.params) };
        }
    }
}

// ============================================================================
// 4. GPU Timestamp Timer & Frame Warp Engine
// ============================================================================

#[derive(Debug, PartialEq, Eq)]
enum Gate<F> {
    Reserved,
    Private { owner: F, sent: u64 },
    Direct { before: u64 },
    Sealed(u64),
    Quarantined,
}

impl<F: PartialEq> Gate<F> {
    fn private_ready(&self, fence: &F, finished: u64) -> bool {
        matches!(self, Self::Private { owner, sent } if owner == fence && finished != u64::MAX && finished >= *sent)
    }

    fn direct_ready(&mut self, live: bool, started: u64, finished: u64) -> bool {
        if let Self::Direct { before } = *self {
            *self = if live && started > before && started != u64::MAX {
                Self::Sealed(started)
            } else {
                Self::Quarantined
            };
        }
        matches!(*self, Self::Sealed(bound) if finished != u64::MAX && finished >= bound)
    }
}

struct Ticket {
    serial: u64,
    _heap: ID3D12QueryHeap,
    _readback: ID3D12Resource,
}

struct Sample<T, F> {
    ticket: Weak<T>,
    serial: u64,
    generation: u64,
    publish: bool,
    gate: Gate<F>,
}

impl<T, F: PartialEq> Sample<T, F> {
    fn abandoned(&self) -> bool {
        self.gate == Gate::Reserved && self.ticket.upgrade().is_none()
    }
    fn matches(&self, ticket: &Arc<T>, serial: u64) -> bool {
        self.serial == serial && self.ticket.as_ptr() == Arc::as_ptr(ticket) && self.gate == Gate::Reserved
    }
    fn read(self, generation: u64, read: impl FnOnce() -> Option<[u64; 2]>, freq: u64) -> Option<u32> {
        if !self.publish || self.generation != generation {
            return None;
        }
        sample_us(read()?, freq)
    }
}

fn sample_us([start, end]: [u64; 2], freq: u64) -> Option<u32> {
    if freq == 0 || end <= start {
        return None;
    }
    let us = ((end - start) as f64 * 1_000_000.0 / freq as f64).round() as u32;
    (us <= 50_000).then_some(us)
}

struct GpuTimer {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    freq: u64,
    pending: Option<Sample<Ticket, ID3D12Fence>>,
}

impl GpuTimer {
    fn new(host: &Host, freq: u64) -> Option<Self> {
        if freq == 0 {
            return None;
        }
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: valid device & query heap desc.
        unsafe {
            host.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 },
                &mut heap,
            )
        }
        .ok()?;
        let heap = heap?;
        let readback = host.read_back_buffer(crate::hostmem::Pool::ReadBack, 16)?;
        Some(Self { heap, readback, freq, pending: None })
    }

    fn reserve(&mut self, serial: u64, path: WarpPath, generation: u64) -> Option<Arc<Ticket>> {
        if let Some(sample) = &self.pending {
            if !sample.abandoned() {
                return None;
            }
            self.pending = None;
        }
        let ticket = Arc::new(Ticket { serial, _heap: self.heap.clone(), _readback: self.readback.clone() });
        self.pending = Some(Sample {
            ticket: Arc::downgrade(&ticket),
            serial,
            generation,
            publish: false,
            gate: if path == WarpPath::Direct {
                Gate::Direct { before: crate::host::started() }
            } else {
                Gate::Reserved
            },
        });
        Some(ticket)
    }

    fn harvest(&mut self) {
        let Some(sample) = self.pending.take() else { return };
        let generation = GENERATION.load(Ordering::Acquire);
        if let Some(us) = sample.read(generation, || self.read_ticks(), self.freq) {
            let _publication = TIMING_PUBLICATION.lock().unwrap_or_else(|e| e.into_inner());
            if active() && generation == GENERATION.load(Ordering::Acquire) {
                LAST_GPU_US.store(us, Ordering::Relaxed);
            }
        }
    }

    fn read_ticks(&self) -> Option<[u64; 2]> {
        let range = D3D12_RANGE { Begin: 0, End: 16 };
        let mut ptr = std::ptr::null_mut();
        unsafe {
            if self.readback.Map(0, Some(&range), Some(&mut ptr)).is_err() {
                return None;
            }
            let data = (!ptr.is_null()).then(|| ptr.cast::<[u64; 2]>().read_unaligned());
            self.readback.Unmap(0, Some(&D3D12_RANGE::default()));
            data
        }
    }
}

pub struct WarpFrameInputs {
    pub depth: ID3D12Resource,
    pub depth_size: [u32; 2],
    pub depth_inverted: bool,
    pub reset: bool,
    pub view: View,
    pub consumed: ConsumedInput,
}

#[derive(Default)]
pub struct WarpWork {
    pub output: Option<ID3D12Resource>,
    margin: Option<margin::Hold>,
    ticket: Option<Arc<Ticket>>,
}

impl WarpWork {
    pub fn bind_private(&self, fence: &ID3D12Fence, sent: u64, ran: bool) {
        let Some(ticket) = &self.ticket else { return };
        with_timer(|timer| {
            let Some(sample) = timer.pending.as_mut() else { return };
            if sample.matches(ticket, ticket.serial) {
                if ran {
                    sample.gate = Gate::Private { owner: fence.clone(), sent };
                } else {
                    timer.pending = None;
                }
            }
        });
    }
}

fn with_timer(f: impl FnOnce(&mut GpuTimer)) {
    if let Some(engine) = ENGINE.get() {
        let mut engine = engine.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(timer) = &mut engine.timer {
            f(timer);
        }
    }
}

pub fn finish_private(fence: &ID3D12Fence, finished: u64) {
    with_timer(|timer| {
        if timer.pending.as_ref().is_some_and(|s| s.gate.private_ready(fence, finished)) {
            timer.harvest();
        }
    });
}

pub(crate) fn finish_direct(host: &Host) {
    with_timer(|timer| {
        let Some(sample) = &mut timer.pending else { return };
        if sample.gate.direct_ready(sample.ticket.upgrade().is_some(), crate::host::started(), crate::host::finished()) {
            if let Err(error) = unsafe { host.device.GetDeviceRemovedReason() } {
                crate::host::fail(format_args!("frame warp direct timestamp: device removed ({error})"));
            }
            timer.harvest();
        }
    });
}

pub fn discard_timing() {
    with_timer(|timer| timer.pending = None);
}

struct FrameWarpEngine {
    margin: margin::Margin,
    ngx: Option<NgxLatewarpState>,
    output: Option<ID3D12Resource>,
    out_size: [u32; 2],
    out_fmt: DXGI_FORMAT,
    timer: Option<GpuTimer>,
    frame_counter: u64,
    last_log: Option<Instant>,
}

unsafe impl Send for FrameWarpEngine {}

impl FrameWarpEngine {
    fn new() -> Self {
        Self {
            margin: margin::Margin::default(),
            ngx: None,
            output: None,
            out_size: [0, 0],
            out_fmt: DXGI_FORMAT_UNKNOWN,
            timer: None,
            frame_counter: 0,
            last_log: None,
        }
    }

    fn ensure_output(&mut self, device: &ID3D12Device, size: [u32; 2], fmt: DXGI_FORMAT) -> bool {
        if self.output.is_some() && self.out_size == size && self.out_fmt == fmt {
            return true;
        }
        self.output = None;
        let uav_fmt = match fmt {
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
            other => other,
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: uav_fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        if unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_SOURCE, None, &mut out)
        }
        .is_err()
        {
            return false;
        }
        let Some(texture) = out else { return false };
        crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &texture);
        self.output = Some(texture);
        self.out_size = size;
        self.out_fmt = fmt;
        true
    }

    fn before_resize(&mut self) {
        WARP_INITIALIZED.store(false, Ordering::Relaxed);
        self.margin.before_resize();
        if let Some(ref mut ngx) = self.ngx {
            ngx.release_feature();
        }
        self.output = None;
        self.out_size = [0, 0];
    }
}

static ENGINE: OnceLock<Mutex<FrameWarpEngine>> = OnceLock::new();
static TRIM_DISABLED: AtomicBool = AtomicBool::new(false);

pub fn trim_disabled() {
    if !TRIM_DISABLED.load(Ordering::Acquire) || active() {
        return;
    }
    let Some(engine) = ENGINE.get() else { return };
    let output = {
        let mut engine = engine.lock().unwrap_or_else(|e| e.into_inner());
        if active() {
            return;
        }
        let busy = engine.margin.trim_idle_targets();
        TRIM_DISABLED.store(busy, Ordering::Release);
        engine.out_size = [0, 0];
        engine.output.take()
    };
    drop(output);
}

pub fn before_resize() {
    if let Some(engine) = ENGINE.get()
        && let Ok(mut eng) = engine.lock()
    {
        eng.before_resize();
    }
}

/// Records opt-in Reflex 2 Frame Warp on `list` using BC Enhanced Barriers.
/// Returns the target camera [`View`] only when `work.output` is ready in `COPY_SOURCE`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_warp(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    shown: &crate::resource::HostTexture,
    out_size: [u32; 2],
    color_fmt: DXGI_FORMAT,
    inputs: &WarpFrameInputs,
    path: WarpPath,
    ts_freq: Option<u64>,
    work: &mut WarpWork,
) -> Option<View> {
    if mode() == Mode::Off {
        return None;
    }
    if path != WarpPath::Direct && !WITH_FG.load(Ordering::Relaxed) {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        note(WarpState::BlockedByFg);
        return None;
    }
    let now = now_ns();
    let delay_ns = (f32::from_bits(INPUT_DELAY_MS_BITS.load(Ordering::Relaxed)) as f64 * 1_000_000.0) as u64;
    let c = inputs.consumed;
    let pred = {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        let reset = inputs.reset
            || look_locked()
            || c.generation != GENERATION.load(Ordering::Acquire)
            || c.first != FIRST_PERSON.load(Ordering::Relaxed)
            || c.vehicle != VEHICLE.load(Ordering::Relaxed);
        tracker.predict(&inputs.view, c, now, delay_ns, reset)
    };
    note(if NGX_FAILED.load(Ordering::Relaxed) {
        WarpState::NgxFailed
    } else if pred.calibrating {
        WarpState::CalibratingMouse
    } else {
        WarpState::Ready
    });
    let [dyaw, dpitch] = pred.turn;
    let turn_deg = dyaw.hypot(dpitch).to_degrees();
    LAST_AGE_MS_X10.store((pred.age_ms * 10.0).round() as u32, Ordering::Relaxed);
    LAST_WARP_DEG_X100.store((turn_deg * 100.0).round() as u32, Ordering::Relaxed);
    if turn_deg < 0.02 {
        return None;
    }

    let mut eng = ENGINE
        .get_or_init(|| Mutex::new(FrameWarpEngine::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !active() {
        return None;
    }
    if let Some(reason) = backend_blocker(latewarp_dll().is_some(), NGX_FAILED.load(Ordering::Relaxed)) {
        note(reason);
        return None;
    }
    if !eng.ensure_output(&host.device, out_size, color_fmt) {
        return None;
    }
    let output = eng.output.as_ref()?.clone();
    let target_view = orbit_view(&inputs.view, dyaw, dpitch, path.radius(pred.radius));
    work.output = Some(output.clone());
    eng.frame_counter = eng.frame_counter.wrapping_add(1);
    let serial = eng.frame_counter;
    if eng.timer.is_none()
        && let Some(freq) = ts_freq
    {
        eng.timer = GpuTimer::new(host, freq);
    }
    if serial.is_multiple_of(8)
        && let Some(timer) = &mut eng.timer
    {
        work.ticket = timer.reserve(serial, path, c.generation);
    }
    let time_this = work.ticket.is_some();

    let hudless_tex = &shown.texture;
    let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
    crate::barriers::record_textures(list, &read);
    crate::barriers::record_state_transitions(
        list,
        &[(&output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)],
    );
    if time_this && let Some(ref timer) = eng.timer {
        unsafe { list.EndQuery(&timer.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0) };
    }
    let pad = edge_pad();
    let padded = if pad == 0 {
        None
    } else {
        eng.margin.record(host, list, hudless_tex, &output, inputs, &target_view, pad)
    };
    let padded = padded.map(|(ok, hold)| {
        work.margin = Some(hold);
        ok
    });
    let ok = if let Some(ok) = padded {
        ok
    } else if NGX_FAILED.load(Ordering::Relaxed) {
        false
    } else {
        let ngx = match &mut eng.ngx {
            Some(s) => s,
            None => match NgxLatewarpState::new() {
                Some(s) => eng.ngx.insert(s),
                None => return None,
            },
        };
        let ok = ngx.evaluate(
            list,
            hudless_tex,
            &inputs.depth,
            &output,
            out_size,
            inputs.depth_size,
            inputs.depth_inverted,
            &target_view,
            &inputs.view,
        );
        if !ok {
            NGX_FAILED.store(true, Ordering::Relaxed);
        }
        ok
    };
    WARP_INITIALIZED.store(ok, Ordering::Relaxed);
    if time_this && let Some(ref mut timer) = eng.timer {
        unsafe {
            list.EndQuery(&timer.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(&timer.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &timer.readback, 0);
        }
        if let Some(sample) = &mut timer.pending {
            sample.publish = ok;
        }
    }
    crate::barriers::record_state_transitions(
        list,
        &[(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)],
    );
    crate::barriers::record_textures(list, &unread);
    if !ok {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        if NGX_FAILED.load(Ordering::Relaxed) {
            note(WarpState::NgxFailed);
        }
        return None;
    }
    note(WarpState::Active);
    let warped = WARPED_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if eng.last_log.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(5)) {
        eng.last_log = Some(Instant::now());
        tracing::info!(
            gpu_us = LAST_GPU_US.load(Ordering::Relaxed),
            age_ms = format_args!("{:.1}", pred.age_ms),
            warp_deg = format_args!("{turn_deg:.2}"),
            warped,
            "frame warp (Reflex 2): telemetry"
        );
    }
    Some(target_view)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn test_view(pos: [f64; 3], yaw_right: f64, pitch_up: f64) -> View {
        let base = View {
            to_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [pos[0], pos[1], pos[2], 1.0],
            ],
            from_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-pos[0], -pos[2], pos[1], 1.0],
            ],
            to_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.7777778, 0.0, 0.0],
                [0.0, 0.0, 0.0001, -1.0],
                [0.0, 0.0, 0.1, 0.0],
            ],
            from_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.5625, 0.0, 0.0],
                [0.0, 0.0, 0.0, 10.0],
                [0.0, 0.0, -1.0, 0.001],
            ],
            near: 0.1,
            far: 1000.0,
            fov: 1.0,
            aspect: 16.0 / 9.0,
        };
        if yaw_right == 0.0 && pitch_up == 0.0 {
            base
        } else {
            orbit_view(&base, yaw_right, pitch_up, 0.0)
        }
    }

    #[test]
    fn defaults_off_signature_gated_and_enhanced_barriers_only() {
        assert_eq!(mode(), Mode::Off);
        assert!(!active());
        let src = include_str!("mod.rs").split("#[cfg(test)]").next().unwrap();
        assert!(!src.contains(".ResourceBarrier("));
        assert!(!src.contains("LoadLibraryW"));
        assert!(src.contains("verify_nvidia_signature"));
        assert_eq!(Mode::parse("off"), Some(Mode::Off));
        assert_eq!(Mode::parse("reflex2"), Some(Mode::On));
        assert_eq!(Mode::parse("bogus"), None);
    }

    #[test]
    fn clean_room_axis_gain_estimator_learns_clamps_and_resets() {
        let mut est = AxisGainEstimator::new(4.0, 4000.0, 2e-5, 0.05);
        assert!(!est.is_ready());
        assert_eq!(est.effective_gain(), 0.0);
        let gain = -0.0015;
        for _ in 0..16 {
            est.update(20.0, 20.0 * gain);
        }
        assert!(est.is_ready());
        assert!((est.effective_gain() - gain * est.confidence()).abs() < 1e-9);
        assert!((est.gain - gain).abs() < 1e-6);

        // Outlier rejection: one spike must not flip sign or jump gain.
        est.update(20.0, 20.0 * 0.04);
        assert!(est.gain < 0.0 && (est.gain - gain).abs() < 1e-4);

        // Unpredicted jumps decay confidence cleanly.
        for _ in 0..8 {
            est.update(20.0, -20.0 * gain * 3.0);
        }
        assert!(!est.is_ready());

        // Sensitivity seed change resets cleanly.
        est.seed_scale(0.002, 0.001);
        assert!((est.gain - 0.002).abs() < 1e-9);
    }

    #[test]
    fn ui_plane_protection_and_generation_paths() {
        assert_eq!(WarpPath::for_generation(false, false, false), None);
        assert_eq!(WarpPath::for_generation(true, false, false), Some(WarpPath::FrameGeneration));
        assert_eq!(WarpPath::for_generation(true, true, false), Some(WarpPath::RotationField));
        assert_eq!(WarpPath::for_generation(true, true, true), None);
        assert_eq!(direct_inputs(false, Some(7)), None);
        assert_eq!(direct_inputs(true, Some(7)), Some(7));
    }

    #[test]
    fn radial_clamp_reach_and_orbit_math() {
        assert_eq!(resolve_reach(None, None), 1.9);
        assert_eq!(resolve_reach(Some("3.2"), Some(2.0)), 3.2);
        assert_eq!(resolve_reach(Some("99"), None), 15.0);
        assert_eq!(margin_pixels(None), 96);
        assert_eq!(margin_pixels(Some("0")), 0);
        assert_eq!(margin_pixels(Some("99")), 96);
        let lim = 1.9_f64.to_radians();
        let [x, y] = radial_clamp([0.2, -0.1], lim);
        assert!(x.hypot(y) < lim && x.hypot(y) > 0.95 * lim);
        let v0 = test_view([5.0, 10.0, 2.0], 0.0, 0.0);
        let v1 = orbit_view(&v0, 0.03, 0.015, 0.0);
        let (dyaw, dpitch, jump) = observed_camera_delta(&v0, &v1);
        assert!((dyaw - 0.03).abs() < 1e-5 && (dpitch - 0.015).abs() < 1e-5 && jump < 1e-9);
    }

    #[test]
    fn missed_present_clears_prediction_state_and_timers_gate_once() {
        let mut t = PoseTracker::new(CameraTuning::parse(None, None));
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c = ConsumedInput { first: true, frame_ns: 10_000_000, ..Default::default() };
        t.predict(&v, c, c.frame_ns, 0, false);
        t.cam_rate = [0.5, -0.2];
        t.cam_rate_ns = c.frame_ns;
        t.missed_present();
        assert!(t.prev_view.is_none() && t.cam_rate == [0.0; 2] && t.cam_rate_ns == 0);

        let mut g = Gate::Private { owner: 1u64, sent: 5 };
        assert!(!g.direct_ready(true, 9, 9));
        assert!(g.private_ready(&1, 5));
        assert!(!g.private_ready(&2, 5));
        assert_eq!(sample_us([10, 20], 1_000_000), Some(10));
        assert_eq!(sample_us([10, 60_000], 1_000_000), None);
    }
}
