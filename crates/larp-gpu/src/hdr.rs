//! HDR10 (`R10G10B10A2_UNORM` PQ / BT.2020) and scRGB (`R16G16B16A16_FLOAT` linear)
//! presentation (`LARP_HDR=1` or F10 Settings): multi-monitor/multi-GPU DXGI HDR
//! output detection (`IDXGIOutput6::GetDesc1`), swap-chain color space selection,
//! `IDXGISwapChain4::SetHDRMetaData`, and live paper-white/luminance controls.

use std::sync::{Once, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use windows::Win32::Foundation::{HWND, LUID, POINT};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
    DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_HDR_METADATA_HDR10, DXGI_HDR_METADATA_TYPE_HDR10,
    DXGI_HDR_METADATA_TYPE_NONE, DXGI_OUTPUT_DESC1, IDXGIFactory1, IDXGIOutput6, IDXGISwapChain3,
    IDXGISwapChain4,
};
use windows::Win32::Graphics::Gdi::{
    HMONITOR, MONITOR_DEFAULTTONEAREST, MONITOR_DEFAULTTOPRIMARY, MonitorFromPoint,
    MonitorFromWindow,
};
use windows::core::Interface;

/// Active swap-chain HDR presentation mode.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrMode {
    Off = 0,
    Hdr10Pq = 1,
    ScRgb = 2,
}

static INIT_ENV: Once = Once::new();
static HDR_ENABLED: AtomicBool = AtomicBool::new(false);
/// `0` means automatic (Windows SDR content brightness via `QueryDisplayConfig`, fallback `150.0` nits).
static PAPER_WHITE_BITS: AtomicU32 = AtomicU32::new(0);
/// Cached Windows SDR white level in nits (`0` = unknown / not queried).
static DISPLAY_SDR_WHITE_BITS: AtomicU32 = AtomicU32::new(0);
static SDR_WHITE_QUERIED: AtomicBool = AtomicBool::new(false);
/// `f32::NAN` means automatic (use monitor EDID min luminance); `0.0` is a valid OLED black-floor override.
static MIN_NITS_OVERRIDE_BITS: AtomicU32 = AtomicU32::new(f32::NAN.to_bits());
/// `0.0` means automatic (use monitor EDID max luminance).
static MAX_NITS_OVERRIDE_BITS: AtomicU32 = AtomicU32::new(0);
/// `0.0` means automatic (use monitor EDID max full-frame luminance).
static FULL_FRAME_NITS_OVERRIDE_BITS: AtomicU32 = AtomicU32::new(0);
static HDR_MODE: AtomicU8 = AtomicU8::new(HdrMode::Off as u8);
/// The presenter serializes creation and resize. Publish one HDR10 negotiation
/// result for the title, F10, and compositors while keeping display capability
/// separate so later 10-bit chains retry (`01-vodka 72eb4356`, `#4134`).
const PENDING: u8 = 0;
const NOT_TEN_BIT: u8 = 1;
const REFUSED: u8 = 2;
const ACTIVE: u8 = 3;
static SWAP_CHAIN: AtomicU8 = AtomicU8::new(PENDING);
static DISPLAY_QUERY_FAILED: AtomicBool = AtomicBool::new(false);
/// Startup one-frame HDR refresh flag (`01-vodka 1c0235c`): arms when HDR is
/// initially applied and clears on the first present refresh so DWM latches
/// PQ/scRGB metadata reliably after the first swap-chain flip.
static STARTUP_REFRESH_PENDING: AtomicBool = AtomicBool::new(false);
/// True once retail renderer init stage 2 (`0x1E7_77E0`) completes and HDR
/// settings listeners are registered (`W18A-7 #7`, `L1-pengvin 2aba0df`).
static STAGE2_CALIBRATION_READY: AtomicBool = AtomicBool::new(false);
/// Latched `larp_shader::emit::hdr_join` settings (`W9D-15`, 0 SDR impact).
static HDR_JOIN_LATCHED: OnceLock<(bool, bool, bool)> = OnceLock::new();
/// Lock-free continuous world-draw tracker for startup HDR refresh (`01-vodka 1c0235c`).
struct WorldDraws {
    last: AtomicU64,
    since_ms: AtomicU64,
    epoch: OnceLock<std::time::Instant>,
}

impl WorldDraws {
    const fn new() -> Self {
        Self {
            last: AtomicU64::new(0),
            since_ms: AtomicU64::new(0),
            epoch: OnceLock::new(),
        }
    }

    fn presented(&self, drawn: u64) -> bool {
        let frame_draws = drawn.saturating_sub(self.last.swap(drawn, Ordering::Relaxed));
        let world = frame_draws >= 500;
        if world != (self.since_ms.load(Ordering::Relaxed) != 0) {
            let stamp = if world {
                self.epoch.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
            } else {
                0
            };
            self.since_ms.store(stamp, Ordering::Release);
        }
        world
    }

    fn elapsed(&self) -> Option<std::time::Duration> {
        let start = self.since_ms.load(Ordering::Acquire).checked_sub(1)?;
        Some(self.epoch.get()?.elapsed().saturating_sub(std::time::Duration::from_millis(start)))
    }
}

static WORLD_DRAWS: WorldDraws = WorldDraws::new();

/// Records the cumulative host draw count at each present for [`world_drawn_for`]
/// (`01-vodka 1c0235c`). Returns whether this frame drew world geometry (`>= 500` draws).
#[allow(dead_code)]
pub(crate) fn note_world_draws(drawn: u64) -> bool {
    WORLD_DRAWS.presented(drawn)
}

/// How long the title has continuously drawn its 3D world (`>= 500` draws/frame),
/// excluding menus and loading screens (`01-vodka 1c0235c`).
pub fn world_drawn_for() -> Option<std::time::Duration> {
    WORLD_DRAWS.elapsed()
}

/// Marks renderer init stage 2 HDR calibration listeners ready (`W18A-7 #7`).
/// Re-arms a one-shot swap-chain metadata refresh if HDR is already active so
/// calibrated peak/paper-white metadata latches cleanly after the launch race.
#[allow(dead_code)]
pub fn mark_stage2_calibration_ready() {
    if !STAGE2_CALIBRATION_READY.swap(true, Ordering::AcqRel) && hdr_active() {
        STARTUP_REFRESH_PENDING.store(true, Ordering::Release);
    }
}

/// True once renderer init stage 2 completed (`W18A-7 #7`).
#[allow(dead_code)]
pub fn stage2_calibration_ready() -> bool {
    STAGE2_CALIBRATION_READY.load(Ordering::Acquire)
}

/// True when `frame_end` may hand the interface plane before the video plane
/// (HDR output mode documented in `planes.rs:21`).
#[allow(dead_code)]
pub(crate) fn prefers_ui_plane_first_check() -> bool {
    hdr_active()
}

/// Alias for [`hdr_active`] used by W3 startup HDR refresh callers (`01-vodka 1c0235c`).
pub fn active() -> bool {
    hdr_active()
}

fn hdr_join_settings_from(
    output: bool,
    tonemap: Option<&str>,
    join: Option<&str>,
    vignette: Option<&str>,
    no_vignette: Option<&str>,
    hdr_vignette: Option<&str>,
) -> (bool, bool, bool) {
    let asked_on = |v: &str| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes");
    let tonemap_on = output && !tonemap.is_some_and(|v| v.trim().eq_ignore_ascii_case("off"));
    // Zero SDR impact: `join` is only true when HDR output + tonemap are active and not opted out.
    let join_on = tonemap_on && !join.is_some_and(|v| v.trim() == "0");
    let vignette_off = match vignette.map(str::trim) {
        Some("0") => true,
        Some("1") => false,
        _ => {
            no_vignette.is_some_and(asked_on)
                || hdr_vignette.and_then(|v| v.trim().parse::<f32>().ok()) == Some(0.0)
        }
    };
    (tonemap_on, join_on, vignette_off)
}

/// Latches `larp_shader::emit::hdr_join::set(join, vignette_off)` once after startup
/// settings/env are known, guaranteeing 0 SDR cache impact when HDR is off.
fn latch_hdr_join(output: bool) -> (bool, bool, bool) {
    *HDR_JOIN_LATCHED.get_or_init(|| {
        let get = |name| std::env::var(name).ok();
        let (tonemap_on, join_on, vignette_off) = hdr_join_settings_from(
            output,
            get("LARP_HDR_TONEMAP").as_deref(),
            get("LARP_HDR_JOIN").as_deref(),
            get("LARP_VIGNETTE").as_deref(),
            get("LARP_NO_VIGNETTE").as_deref(),
            get("LARP_HDR_VIGNETTE").as_deref(),
        );
        larp_shader::emit::hdr_join::set(join_on, vignette_off);
        (tonemap_on, join_on, vignette_off)
    })
}

#[allow(dead_code)]
pub(crate) fn tonemap_enabled() -> bool {
    latch_hdr_join(hdr_enabled()).0
}

#[allow(dead_code)]
pub(crate) fn vignette_off() -> bool {
    latch_hdr_join(hdr_enabled()).2
}

/// Pre-slider env paper-white preserved for neural-rendering input stability (`01-vodka 1c0235c`).
#[allow(dead_code)]
pub(crate) fn scene_paper_white() -> f32 {
    static ENV: OnceLock<f32> = OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var("LARP_HDR_PAPER_WHITE")
            .or_else(|_| std::env::var("DARNER_HDR_PAPER_WHITE"))
            .ok()
            .as_deref()
            .and_then(parse_paper_white)
            .unwrap_or(DEFAULT_PAPER_WHITE)
    })
}

/// Fallback SDR paper white when Windows SDR white level is unavailable.
const DEFAULT_PAPER_WHITE: f32 = 150.0;

/// Cached raw monitor capabilities (lock-free read on frame-gen hot path).
static DISPLAY_QUERIED: AtomicBool = AtomicBool::new(false);
static DISPLAY_IS_HDR: AtomicBool = AtomicBool::new(false);
static DISPLAY_MIN_NITS: AtomicU32 = AtomicU32::new(0.001f32.to_bits());
static DISPLAY_MAX_NITS: AtomicU32 = AtomicU32::new(1000.0f32.to_bits());
static DISPLAY_MAX_FULL_NITS: AtomicU32 = AtomicU32::new(1000.0f32.to_bits());

fn ensure_env_init() {
    INIT_ENV.call_once(|| {
        let on = std::env::var("LARP_HDR")
            .or_else(|_| std::env::var("DARNER_HDR"))
            .ok()
            .is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
            });
        HDR_ENABLED.store(on, Ordering::Relaxed);

        if let Some(pw) = std::env::var("LARP_HDR_PAPER_WHITE")
            .or_else(|_| std::env::var("DARNER_HDR_PAPER_WHITE"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
        {
            PAPER_WHITE_BITS.store(pw.clamp(80.0, 2000.0).to_bits(), Ordering::Relaxed);
        }

        if let Some(min_nits) = std::env::var("LARP_HDR_MIN_NITS")
            .or_else(|_| std::env::var("DARNER_HDR_MIN_NITS"))
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && (0.0..=0.1).contains(v))
        {
            MIN_NITS_OVERRIDE_BITS.store(min_nits.to_bits(), Ordering::Relaxed);
        }

        if let Some(max_nits) = std::env::var("LARP_HDR_MAX_NITS")
            .or_else(|_| std::env::var("DARNER_HDR_MAX_NITS"))
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            MAX_NITS_OVERRIDE_BITS.store(max_nits.clamp(200.0, 10_000.0).to_bits(), Ordering::Relaxed);
        }

        if let Some(full_nits) = std::env::var("LARP_HDR_FULL_FRAME_NITS")
            .or_else(|_| std::env::var("DARNER_HDR_FULL_FRAME_NITS"))
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            FULL_FRAME_NITS_OVERRIDE_BITS.store(full_nits.clamp(100.0, 10_000.0).to_bits(), Ordering::Relaxed);
        }
    });
}

/// Sets whether HDR output is requested (takes effect at the next start for
/// `XDisplayTryEnableHdrMode` / swap-chain creation).
pub fn ask_hdr(enabled: bool) {
    ensure_env_init();
    HDR_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Parses a user-supplied paper-white string in nits (`80..=2000`, `01-vodka 1c0235c`).
pub fn parse_paper_white(text: &str) -> Option<f32> {
    text.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.clamp(80.0, 2000.0))
}

/// Sets the live SDR UI paper-white brightness in nits (`None` = Windows SDR
/// white level with 150 nits fallback, `Some(v)` clamped to `80..=2000`).
pub fn ask_paper_white(nits: Option<f32>) {
    ensure_env_init();
    let bits = nits
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0, |v| v.clamp(80.0, 2000.0).to_bits());
    PAPER_WHITE_BITS.store(bits, Ordering::Relaxed);
}

/// Sets the minimum black-floor luminance override in nits (`None` = auto EDID,
/// `Some(v)` clamped to `0.0..=0.1` so `0.0` works for OLEDs).
pub fn ask_min_nits(nits: Option<f32>) {
    ensure_env_init();
    let stored = nits
        .filter(|v| v.is_finite())
        .map_or(f32::NAN, |v| v.clamp(0.0, 0.1));
    MIN_NITS_OVERRIDE_BITS.store(stored.to_bits(), Ordering::Relaxed);
}

/// Sets the peak mastering/tone-map luminance override in nits (`<= 0` = auto EDID,
/// otherwise clamped to `200..=10000`).
pub fn ask_max_nits(nits: f32) {
    ensure_env_init();
    let stored = if nits.is_finite() && nits > 0.0 { nits.clamp(200.0, 10_000.0) } else { 0.0 };
    MAX_NITS_OVERRIDE_BITS.store(stored.to_bits(), Ordering::Relaxed);
}

/// Sets the max full-frame luminance override in nits (`None` or `<= 0` = auto EDID,
/// otherwise clamped to `100..=10000`).
pub fn ask_full_frame_nits(nits: Option<f32>) {
    ensure_env_init();
    let stored = nits
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| v.clamp(100.0, 10_000.0));
    FULL_FRAME_NITS_OVERRIDE_BITS.store(stored.to_bits(), Ordering::Relaxed);
}

/// Whether HDR output is opted in (`LARP_HDR=1` or F10 `hdr = on`).
/// Also latches `larp_shader::emit::hdr_join::set(...)` on first query.
pub fn hdr_enabled() -> bool {
    ensure_env_init();
    let on = HDR_ENABLED.load(Ordering::Relaxed);
    let _ = latch_hdr_join(on);
    on
}

/// Current active swap-chain HDR presentation mode.
pub fn hdr_mode() -> HdrMode {
    match HDR_MODE.load(Ordering::Relaxed) {
        1 => HdrMode::Hdr10Pq,
        2 => HdrMode::ScRgb,
        _ => HdrMode::Off,
    }
}

/// Whether the swap chain is currently presenting in any HDR mode (PQ or scRGB).
pub fn hdr_active() -> bool {
    hdr_mode() != HdrMode::Off
}

/// Whether the swap chain is currently presenting in HDR10 PQ / BT.2020.
pub fn hdr_pq_active() -> bool {
    hdr_mode() == HdrMode::Hdr10Pq
}

/// Whether the swap chain is currently presenting in linear scRGB (FP16 / BT.709).
pub fn hdr_scrgb_active() -> bool {
    hdr_mode() == HdrMode::ScRgb
}

/// Converts Windows `DISPLAYCONFIG_SDR_WHITE_LEVEL.SDRWhiteLevel` (1000 = 80 nits)
/// into clamped SDR paper-white nits (`80..=2000`).
fn sdr_white_level_to_nits(raw: u32) -> Option<f32> {
    if raw == 0 {
        return None;
    }
    Some((raw as f32 * 0.08).clamp(80.0, 2000.0))
}

/// Queries Windows' SDR Content Brightness slider for the display matching
/// `device_name` (`DXGI_OUTPUT_DESC1::DeviceName`).
fn windows_sdr_white(device_name: &[u16; 32]) -> Option<f32> {
    use windows::Win32::Devices::Display::*;
    let (mut path_count, mut mode_count) = (0u32, 0u32);
    // SAFETY: count pointers are writable and buffer sizes match the counts passed to QueryDisplayConfig.
    unsafe {
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut path_count, &mut mode_count).is_err()
            || path_count == 0
        {
            return None;
        }
        let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); path_count as usize];
        let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); mode_count as usize];
        if QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &mut path_count,
            paths.as_mut_ptr(),
            &mut mode_count,
            modes.as_mut_ptr(),
            None,
        )
        .is_err()
        {
            return None;
        }
        for path in paths.iter().take(path_count as usize) {
            let mut source = DISPLAYCONFIG_SOURCE_DEVICE_NAME::default();
            source.header = DISPLAYCONFIG_DEVICE_INFO_HEADER {
                r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                size: std::mem::size_of_val(&source) as u32,
                adapterId: path.sourceInfo.adapterId,
                id: path.sourceInfo.id,
            };
            if DisplayConfigGetDeviceInfo(&mut source.header) != 0
                || source.viewGdiDeviceName != *device_name
            {
                continue;
            }
            let mut level = DISPLAYCONFIG_SDR_WHITE_LEVEL::default();
            level.header = DISPLAYCONFIG_DEVICE_INFO_HEADER {
                r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
                size: std::mem::size_of_val(&level) as u32,
                adapterId: path.targetInfo.adapterId,
                id: path.targetInfo.id,
            };
            if DisplayConfigGetDeviceInfo(&mut level.header) == 0
                && let Some(nits) = sdr_white_level_to_nits(level.SDRWhiteLevel)
            {
                tracing::info!(nits, raw = level.SDRWhiteLevel, "HDR: SDR UI paper white read from Windows");
                return Some(nits);
            }
        }
    }
    None
}

/// SDR UI paper white brightness in nits on an HDR output (`80..=2000`;
/// default reads Windows' SDR Content Brightness slider, fallback `150.0`).
pub fn paper_white() -> f32 {
    ensure_env_init();
    let manual = PAPER_WHITE_BITS.load(Ordering::Relaxed);
    if manual != 0 {
        return f32::from_bits(manual);
    }
    if !SDR_WHITE_QUERIED.load(Ordering::Acquire) {
        if let Some(desc) = output_desc()
            && let Some(nits) = windows_sdr_white(&desc.DeviceName)
        {
            DISPLAY_SDR_WHITE_BITS.store(nits.to_bits(), Ordering::Relaxed);
        }
        SDR_WHITE_QUERIED.store(true, Ordering::Release);
    }
    let win = DISPLAY_SDR_WHITE_BITS.load(Ordering::Relaxed);
    if win != 0 { f32::from_bits(win) } else { DEFAULT_PAPER_WHITE }
}

/// Optional minimum black-floor luminance override in nits (`Some(0.0)` is valid for OLEDs).
pub fn min_nits_override() -> Option<f32> {
    ensure_env_init();
    let v = f32::from_bits(MIN_NITS_OVERRIDE_BITS.load(Ordering::Relaxed));
    (v.is_finite() && (0.0..=0.1).contains(&v)).then_some(v)
}

/// Optional peak luminance override in nits (`None` when automatic EDID luminance is used).
pub fn max_nits_override() -> Option<f32> {
    ensure_env_init();
    let v = f32::from_bits(MAX_NITS_OVERRIDE_BITS.load(Ordering::Relaxed));
    (v > 0.0 && v.is_finite()).then_some(v)
}

/// Optional max full-frame luminance override in nits (`None` when automatic EDID is used).
pub fn full_frame_nits_override() -> Option<f32> {
    ensure_env_init();
    let v = f32::from_bits(FULL_FRAME_NITS_OVERRIDE_BITS.load(Ordering::Relaxed));
    (v > 0.0 && v.is_finite()).then_some(v)
}

/// Host display HDR luminance `[min, max, max_full_frame]` for title queries.
/// Allows HDR before the first 10-bit picture (including an 8-bit startup
/// screen), and reports SDR after a 10-bit swap chain refused HDR10 until a
/// later 10-bit chain succeeds (`01-vodka 72eb4356`, `#4134`).
pub fn title_display_info() -> Option<[f32; 3]> {
    let info = display_info()?;
    title_info(info, SWAP_CHAIN.load(Ordering::Relaxed))
}

fn title_info(info: [f32; 3], state: u8) -> Option<[f32; 3]> {
    (state != REFUSED).then_some(info)
}

/// Remember a refusal across the resulting SDR pictures. A new 10-bit
/// chain always negotiates against `display_info`, even after a refusal.
fn chain_after(before: u8, display: bool, ten_bit: bool, ok: bool) -> u8 {
    match (display, ten_bit, ok) {
        (false, ..) => PENDING,
        (true, true, true) => ACTIVE,
        (true, true, false) => REFUSED,
        (true, false, _) if before == REFUSED => REFUSED,
        (true, false, _) => NOT_TEN_BIT,
    }
}

/// Why HDR10 output is not active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoHdr10 {
    NotAsked,
    NoDisplay,
    WindowsHdrOff,
    NotTenBit,
    Refused,
}

/// Status string for the F10 settings menu.
pub fn status() -> String {
    let mode = hdr_mode();
    let pw = paper_white();
    let max = if mode == HdrMode::Hdr10Pq {
        display_info().map_or(1000, |d| d[1].round() as u32)
    } else {
        1000
    };
    let why = if mode != HdrMode::Off {
        None
    } else if !hdr_enabled() {
        Some(NoHdr10::NotAsked)
    } else {
        match SWAP_CHAIN.load(Ordering::Relaxed) {
            NOT_TEN_BIT => Some(NoHdr10::NotTenBit),
            REFUSED => Some(NoHdr10::Refused),
            _ if DISPLAY_QUERY_FAILED.load(Ordering::Relaxed) => Some(NoHdr10::NoDisplay),
            _ if DISPLAY_QUERIED.load(Ordering::Relaxed) && !DISPLAY_IS_HDR.load(Ordering::Relaxed) => {
                Some(NoHdr10::WindowsHdrOff)
            }
            _ => None,
        }
    };
    status_text(mode, max, why, pw)
}

fn status_text(mode: HdrMode, max_nits: u32, why: Option<NoHdr10>, paper_white: f32) -> String {
    let pw = paper_white.round() as u32;
    match mode {
        HdrMode::Hdr10Pq => format!("Active: HDR10 PQ ({max_nits} nits peak, {pw} nits paper white)."),
        HdrMode::ScRgb => format!("Active: scRGB linear HDR ({pw} nits paper white)."),
        HdrMode::Off => match why {
            None | Some(NoHdr10::NotAsked) => String::new(),
            Some(NoHdr10::NoDisplay) => {
                "Requested, but the display could not be queried (presenting SDR).".to_owned()
            }
            Some(NoHdr10::WindowsHdrOff) => {
                "Windows HDR was off on this monitor (presenting SDR).".to_owned()
            }
            Some(NoHdr10::NotTenBit) => "The current picture is not 10-bit (presenting SDR).".to_owned(),
            Some(NoHdr10::Refused) => "The swap chain refused HDR10 (presenting SDR).".to_owned(),
        },
    }
}

fn output_desc_for_monitor(target: HMONITOR) -> Option<DXGI_OUTPUT_DESC1> {
    if target.0.is_null() {
        return None;
    }
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let mut ai = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(ai) {
            let mut oi = 0u32;
            while let Ok(output) = adapter.EnumOutputs(oi) {
                if let Ok(output6) = output.cast::<IDXGIOutput6>()
                    && let Ok(desc) = output6.GetDesc1()
                    && desc.Monitor == target
                {
                    return Some(desc);
                }
                oi += 1;
            }
            ai += 1;
        }
    }
    None
}

fn output_desc_for_adapter_luid(luid: LUID) -> Option<DXGI_OUTPUT_DESC1> {
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let mut ai = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(ai) {
            if let Ok(ad) = adapter.GetDesc1()
                && ad.AdapterLuid.LowPart == luid.LowPart
                && ad.AdapterLuid.HighPart == luid.HighPart
            {
                let mut first = None;
                let mut oi = 0u32;
                while let Ok(output) = adapter.EnumOutputs(oi) {
                    if let Ok(output6) = output.cast::<IDXGIOutput6>()
                        && let Ok(desc) = output6.GetDesc1()
                    {
                        if desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
                            return Some(desc);
                        }
                        if first.is_none() {
                            first = Some(desc);
                        }
                    }
                    oi += 1;
                }
                if first.is_some() {
                    return first;
                }
            }
            ai += 1;
        }
    }
    None
}

fn output_desc_for_hwnd(hwnd: HWND) -> Option<DXGI_OUTPUT_DESC1> {
    if hwnd.0.is_null() {
        return None;
    }
    // SAFETY: valid window handle query.
    let monitor = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    output_desc_for_monitor(monitor)
}

fn output_desc_for_swap_chain(sc: &IDXGISwapChain3) -> Option<DXGI_OUTPUT_DESC1> {
    unsafe {
        if let Ok(output) = sc.GetContainingOutput()
            && let Ok(output6) = output.cast::<IDXGIOutput6>()
            && let Ok(desc) = output6.GetDesc1()
        {
            return Some(desc);
        }
        if let Ok(hwnd) = sc.GetHwnd()
            && let Some(desc) = output_desc_for_hwnd(hwnd)
        {
            return Some(desc);
        }
    }
    output_desc()
}

fn output_desc() -> Option<DXGI_OUTPUT_DESC1> {
    if let Some(hwnd) = crate::host::window_hwnd()
        && let Some(desc) = output_desc_for_hwnd(hwnd)
    {
        return Some(desc);
    }
    // SAFETY: primary monitor lookup before a presentation window exists.
    let primary = unsafe { MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY) };
    if let Some(desc) = output_desc_for_monitor(primary) {
        if desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
            return Some(desc);
        }
        // If primary isn't HDR, check if the host D3D12 adapter has an HDR output attached.
        if let Some(host) = crate::host::host() {
            // SAFETY: valid D3D12 device.
            let luid = unsafe { host.device.GetAdapterLuid() };
            if let Some(ad) = output_desc_for_adapter_luid(luid)
                && ad.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
            {
                return Some(ad);
            }
        }
        return Some(desc);
    }
    if let Some(host) = crate::host::host() {
        // SAFETY: valid D3D12 device.
        let luid = unsafe { host.device.GetAdapterLuid() };
        if let Some(ad) = output_desc_for_adapter_luid(luid) {
            return Some(ad);
        }
    }
    if let Some((_, luid)) = crate::host::chosen_adapter()
        && let Some(ad) = output_desc_for_adapter_luid(luid)
    {
        return Some(ad);
    }
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let output = adapter.EnumOutputs(0).ok()?;
        let output6: IDXGIOutput6 = output.cast().ok()?;
        output6.GetDesc1().ok()
    }
}

fn sanitize_luminance(d: &DXGI_OUTPUT_DESC1) -> [f32; 3] {
    let min = if d.MinLuminance > 0.0 && d.MinLuminance.is_finite() { d.MinLuminance } else { 0.001 };
    let max = if d.MaxLuminance > 100.0 && d.MaxLuminance.is_finite() { d.MaxLuminance } else { 1000.0 };
    let max_full = if d.MaxFullFrameLuminance > 100.0 && d.MaxFullFrameLuminance.is_finite() {
        d.MaxFullFrameLuminance
    } else {
        max
    };
    [min, max, max_full]
}

fn record_display_desc(d: Option<DXGI_OUTPUT_DESC1>, log: bool) {
    let Some(d) = d else {
        DISPLAY_IS_HDR.store(false, Ordering::Relaxed);
        DISPLAY_QUERY_FAILED.store(true, Ordering::Relaxed);
        DISPLAY_QUERIED.store(true, Ordering::Release);
        if log {
            tracing::warn!("HDR: could not query DXGI output; falling back to SDR");
        }
        return;
    };
    DISPLAY_QUERY_FAILED.store(false, Ordering::Relaxed);
    let is_hdr = d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    let [min, max, max_full] = sanitize_luminance(&d);
    DISPLAY_MIN_NITS.store(min.to_bits(), Ordering::Relaxed);
    DISPLAY_MAX_NITS.store(max.to_bits(), Ordering::Relaxed);
    DISPLAY_MAX_FULL_NITS.store(max_full.to_bits(), Ordering::Relaxed);
    if let Some(sdr_nits) = windows_sdr_white(&d.DeviceName) {
        DISPLAY_SDR_WHITE_BITS.store(sdr_nits.to_bits(), Ordering::Relaxed);
    }
    SDR_WHITE_QUERIED.store(true, Ordering::Release);
    DISPLAY_IS_HDR.store(is_hdr, Ordering::Relaxed);
    DISPLAY_QUERIED.store(true, Ordering::Release);
    if log {
        tracing::info!(
            color_space = d.ColorSpace.0,
            min_nits = d.MinLuminance,
            max_nits = d.MaxLuminance,
            max_full_nits = d.MaxFullFrameLuminance,
            hdr_capable = is_hdr,
            "HDR display output queried via DXGI"
        );
        if !is_hdr {
            tracing::warn!(
                color_space = d.ColorSpace.0,
                "HDR: Windows display is not in HDR mode; falling back to SDR"
            );
        }
    }
}

fn effective_luminance() -> [f32; 3] {
    let min = min_nits_override().unwrap_or_else(|| f32::from_bits(DISPLAY_MIN_NITS.load(Ordering::Relaxed)));
    let mut max = f32::from_bits(DISPLAY_MAX_NITS.load(Ordering::Relaxed));
    let max_full = full_frame_nits_override()
        .unwrap_or_else(|| f32::from_bits(DISPLAY_MAX_FULL_NITS.load(Ordering::Relaxed)));
    if let Some(m) = max_nits_override() {
        max = m;
    }
    [min, max, max_full.min(max)]
}

/// Host display HDR luminance `[min, max, max_full_frame]` in nits when
/// HDR is enabled (`LARP_HDR=1` or F10 `hdr = on`) and the display is in HDR mode.
pub fn display_info() -> Option<[f32; 3]> {
    if !hdr_enabled() {
        return None;
    }
    if !DISPLAY_QUERIED.load(Ordering::Acquire) {
        record_display_desc(output_desc(), true);
    }
    if !DISPLAY_IS_HDR.load(Ordering::Relaxed) {
        return None;
    }
    Some(effective_luminance())
}

/// Builds `DXGI_HDR_METADATA_HDR10` with BT.2020 mastering primaries and exact DXGI units:
/// `MaxMasteringLuminance` in whole nits (`u32`), `MinMasteringLuminance` in `0.0001` nits (`u32`),
/// `MaxContentLightLevel` and `MaxFrameAverageLightLevel` in whole nits (`u16`).
fn build_hdr10_metadata(min_nits: f32, max_nits: f32, max_full_nits: f32) -> DXGI_HDR_METADATA_HDR10 {
    let max_whole = max_nits.clamp(1.0, 10_000.0).round() as u32;
    let min_ten_thousandths = (min_nits.clamp(0.0, 10.0) * 10_000.0).round() as u32;
    let max_cll = max_whole.min(u16::MAX as u32) as u16;
    let max_fall = (max_full_nits.clamp(1.0, max_nits.max(1.0)).round() as u32).min(u16::MAX as u32) as u16;
    DXGI_HDR_METADATA_HDR10 {
        // BT.2020 chromaticity primaries × 50,000 (SMPTE ST 2086).
        RedPrimary: [35_400, 14_600],
        GreenPrimary: [8_500, 39_850],
        BluePrimary: [6_550, 2_300],
        // D65 white point × 50,000.
        WhitePoint: [15_635, 16_450],
        MaxMasteringLuminance: max_whole,
        MinMasteringLuminance: min_ten_thousandths,
        MaxContentLightLevel: max_cll,
        MaxFrameAverageLightLevel: max_fall,
    }
}

fn set_hdr10_metadata(swap_chain: &IDXGISwapChain3, min_nits: f32, max_nits: f32, max_full_nits: f32) {
    let Ok(sc4) = swap_chain.cast::<IDXGISwapChain4>() else {
        return;
    };
    let meta = build_hdr10_metadata(min_nits, max_nits, max_full_nits);
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (&raw const meta).cast::<u8>(),
            std::mem::size_of::<DXGI_HDR_METADATA_HDR10>(),
        )
    };
    // SAFETY: `meta` lives across the call and matches `DXGI_HDR_METADATA_TYPE_HDR10`.
    let res = unsafe { sc4.SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, Some(bytes)) };
    if let Err(e) = res {
        tracing::debug!(error = %e, "swap chain: SetHDRMetaData(HDR10) unsupported or ignored");
    }
}

fn clear_hdr_metadata(swap_chain: &IDXGISwapChain3) {
    let Ok(sc4) = swap_chain.cast::<IDXGISwapChain4>() else {
        return;
    };
    // SAFETY: `DXGI_HDR_METADATA_TYPE_NONE` takes no payload.
    let _ = unsafe { sc4.SetHDRMetaData(DXGI_HDR_METADATA_TYPE_NONE, None) };
}

/// Configures the swap chain color space and HDR10 metadata for the swap chain's
/// actual monitor: HDR10 PQ on `R10G10B10A2_UNORM`, scRGB linear on
/// `R16G16B16A16_FLOAT`, or SDR (`G22_NONE_P709`) otherwise.
pub(crate) fn apply_swap_chain(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT) {
    let want_hdr = hdr_enabled();
    if want_hdr {
        record_display_desc(output_desc_for_swap_chain(swap_chain), true);
    }
    let display_hdr = want_hdr && DISPLAY_IS_HDR.load(Ordering::Relaxed);
    let (target_mode, cs) = if display_hdr && format == DXGI_FORMAT_R10G10B10A2_UNORM {
        (HdrMode::Hdr10Pq, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
    } else if display_hdr && format == DXGI_FORMAT_R16G16B16A16_FLOAT {
        (HdrMode::ScRgb, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709)
    } else {
        (HdrMode::Off, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709)
    };
    let ok = unsafe { swap_chain.SetColorSpace1(cs) }.is_ok();
    let active_mode = if ok { target_mode } else { HdrMode::Off };
    let hdr_pic = matches!(format, DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R16G16B16A16_FLOAT);
    let before = SWAP_CHAIN.load(Ordering::Relaxed);
    SWAP_CHAIN.store(chain_after(before, display_hdr, hdr_pic, ok), Ordering::Relaxed);
    HDR_MODE.store(active_mode as u8, Ordering::Relaxed);
    if active_mode != HdrMode::Off {
        STARTUP_REFRESH_PENDING.store(true, Ordering::Release);
    }
    match active_mode {
        HdrMode::Hdr10Pq => {
            let [min, max, max_full] = effective_luminance();
            set_hdr10_metadata(swap_chain, min, max, max_full);
            tracing::info!(
                min_nits = min,
                max_nits = max,
                max_full_nits = max_full,
                paper_white = paper_white(),
                "swap chain: HDR10 PQ (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) active"
            );
        }
        HdrMode::ScRgb => {
            clear_hdr_metadata(swap_chain);
            tracing::info!(
                paper_white = paper_white(),
                "swap chain: scRGB linear HDR (DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709) active"
            );
        }
        HdrMode::Off => {
            clear_hdr_metadata(swap_chain);
            if target_mode != HdrMode::Off && !ok {
                tracing::warn!(?target_mode, "swap chain: SetColorSpace1 failed; presenting SDR");
            }
        }
    }
}

/// Returns `true` once after initial HDR swap-chain configuration so the first
/// in-flight frame can re-apply color space & HDR10 metadata (`01-vodka 1c0235c`).
#[allow(dead_code)]
pub(crate) fn refresh_swap_chain_once(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT) -> bool {
    if !STARTUP_REFRESH_PENDING.swap(false, Ordering::AcqRel) {
        return false;
    }
    if hdr_mode() == HdrMode::Off {
        return false;
    }
    apply_swap_chain(swap_chain, format);
    // Clear again because `apply_swap_chain` re-arms `STARTUP_REFRESH_PENDING`.
    STARTUP_REFRESH_PENDING.store(false, Ordering::Release);
    true
}

/// Live HDR→SDR monitor-move fallback state (`128-claudetheftauto-hustler` Tier B `#8c`, `Q-2.3`):
/// true only when HDR10 PQ was active on an HDR monitor earlier this session and the window has
/// since moved onto a non-HDR display (or Windows HDR was toggled off mid-run).
static EVER_HDR10_PQ: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SDR_FALLBACK_FROM_PQ: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_OUTPUT_POLL_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_POLLED_MONITOR: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);

/// Pure helper deciding whether PQ→BT.709 SDR fallback should be engaged.
const fn should_engage_pq_sdr_fallback(ever_pq: bool, display_hdr: bool, format_is_10bit: bool) -> bool {
    ever_pq && !display_hdr && format_is_10bit
}

/// Whether `planes.rs` should convert HDR10 PQ title frames to BT.709 SDR for an SDR display.
pub fn sdr_fallback_from_pq() -> bool {
    SDR_FALLBACK_FROM_PQ.load(Ordering::Relaxed)
}

/// 4 Hz (`250 ms`) DXGI/monitor poll (`MonitorFromWindow` + `IDXGIOutput6::GetDesc1`).
/// When a borderless HDR10 window is dragged onto an SDR monitor (or Windows HDR toggles off),
/// switches the swap chain to `G22_NONE_P709`, clears HDR10 metadata, and enables PQ→BT.709 SDR
/// fallback until HDR returns. Zero `.dxil`, zero `isfinite()`.
#[allow(dead_code)]
pub(crate) fn poll_swap_chain_output(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT, now_ms: u64) -> bool {
    if !hdr_enabled() {
        return false;
    }
    if hdr_mode() == HdrMode::Hdr10Pq {
        EVER_HDR10_PQ.store(true, Ordering::Relaxed);
    }
    let last = LAST_OUTPUT_POLL_MS.load(Ordering::Relaxed);
    if last != 0 && now_ms.saturating_sub(last) < 250 {
        return false;
    }
    LAST_OUTPUT_POLL_MS.store(now_ms, Ordering::Relaxed);
    let monitor = unsafe {
        swap_chain
            .GetHwnd()
            .ok()
            .filter(|h| !h.0.is_null())
            .map_or(0isize, |h| MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST).0 as isize)
    };
    let prev_mon = LAST_POLLED_MONITOR.swap(monitor, Ordering::Relaxed);
    let was_hdr = DISPLAY_IS_HDR.load(Ordering::Relaxed);
    let desc = output_desc_for_swap_chain(swap_chain);
    let now_hdr = desc.is_some_and(|d| d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
    if prev_mon == monitor && was_hdr == now_hdr {
        return false;
    }
    record_display_desc(desc, true);
    let ever_pq = EVER_HDR10_PQ.load(Ordering::Relaxed);
    let is_10bit = format == DXGI_FORMAT_R10G10B10A2_UNORM;
    let fallback = should_engage_pq_sdr_fallback(ever_pq, now_hdr, is_10bit);
    SDR_FALLBACK_FROM_PQ.store(fallback, Ordering::Release);
    apply_swap_chain(swap_chain, format);
    if fallback {
        tracing::info!("HDR monitor-move fallback: window moved to SDR display; presenting G22_NONE_P709 with PQ->BT.709 tonemap");
    } else if now_hdr && ever_pq {
        SDR_FALLBACK_FROM_PQ.store(false, Ordering::Release);
        tracing::info!("HDR monitor-move fallback: window returned to HDR display; HDR10 PQ restored");
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr10_metadata_uses_exact_dxgi_units() {
        let meta = build_hdr10_metadata(0.005, 1000.0, 400.0);
        assert_eq!(meta.RedPrimary, [35_400, 14_600]);
        assert_eq!(meta.GreenPrimary, [8_500, 39_850]);
        assert_eq!(meta.BluePrimary, [6_550, 2_300]);
        assert_eq!(meta.WhitePoint, [15_635, 16_450]);
        assert_eq!(meta.MaxMasteringLuminance, 1000);
        assert_eq!(meta.MinMasteringLuminance, 50); // 0.005 nits = 50 * 0.0001 nits
        assert_eq!(meta.MaxContentLightLevel, 1000);
        assert_eq!(meta.MaxFrameAverageLightLevel, 400);
    }

    #[test]
    fn oled_zero_min_nits_override_does_not_collapse_to_auto() {
        ask_min_nits(None);
        assert_eq!(min_nits_override(), None);
        ask_min_nits(Some(0.0));
        assert_eq!(min_nits_override(), Some(0.0));
        assert_eq!(effective_luminance()[0], 0.0);
        ask_min_nits(Some(0.05));
        assert_eq!(min_nits_override(), Some(0.05));
        ask_min_nits(None);
        assert_eq!(min_nits_override(), None);
    }

    #[test]
    fn windows_sdr_white_level_converts_to_nits() {
        assert_eq!(sdr_white_level_to_nits(0), None);
        assert_eq!(sdr_white_level_to_nits(1000), Some(80.0));
        assert_eq!(sdr_white_level_to_nits(2500), Some(200.0));
        assert_eq!(sdr_white_level_to_nits(3000), Some(240.0));
        assert_eq!(sdr_white_level_to_nits(500), Some(80.0));
        assert_eq!(sdr_white_level_to_nits(100_000), Some(2000.0));
        assert_eq!(parse_paper_white("203"), Some(203.0));
        assert_eq!(parse_paper_white(" 40 "), Some(80.0));
        assert_eq!(parse_paper_white("9999"), Some(2000.0));
        assert_eq!(parse_paper_white("NaN"), None);
        assert_eq!(parse_paper_white("-5"), None);
    }

    #[test]
    fn world_draws_and_hdr_join_settings_behave_cleanly() {
        let wd = WorldDraws::new();
        assert_eq!(wd.elapsed(), None);
        assert!(!wd.presented(499));
        assert!(wd.presented(999));
        assert!(wd.elapsed().is_some());
        assert!(!wd.presented(1200));
        assert_eq!(wd.elapsed(), None);

        // SDR default leaves hdr_join completely off (0 SDR cache impact).
        assert_eq!(hdr_join_settings_from(false, None, None, None, None, None), (false, false, false));
        // HDR on enables join unless LARP_HDR_JOIN=0 or LARP_HDR_TONEMAP=off.
        assert_eq!(hdr_join_settings_from(true, None, None, None, None, None), (true, true, false));
        assert_eq!(hdr_join_settings_from(true, None, Some("0"), None, None, None), (true, false, false));
        assert_eq!(hdr_join_settings_from(true, Some("off"), None, None, None, None), (false, false, false));
        assert_eq!(hdr_join_settings_from(false, None, None, Some("0"), None, None), (false, false, true));
    }

    #[test]
    fn a_refusal_holds_until_a_ten_bit_picture_asks_again() {
        let info = [0.001, 1000.0, 400.0];
        assert_eq!(title_info(info, PENDING), Some(info));
        let startup = chain_after(PENDING, true, false, true);
        assert_eq!(startup, NOT_TEN_BIT);
        assert_eq!(title_info(info, startup), Some(info));

        let refused = chain_after(startup, true, true, false);
        assert_eq!(title_info(info, refused), None);
        let fallback = chain_after(refused, true, false, true);
        assert_eq!(title_info(info, fallback), None);
        let recovered = chain_after(fallback, true, true, true);
        assert_eq!(recovered, ACTIVE);
        assert_eq!(title_info(info, recovered), Some(info));
        assert_eq!(chain_after(recovered, true, true, false), REFUSED);
        assert_eq!(chain_after(recovered, true, false, true), NOT_TEN_BIT);
        assert_eq!(chain_after(refused, false, true, true), PENDING);
    }

    #[test]
    fn hdr_status_says_why_hdr10_is_not_active() {
        assert_eq!(
            status_text(HdrMode::Hdr10Pq, 1000, None, 203.0),
            "Active: HDR10 PQ (1000 nits peak, 203 nits paper white)."
        );
        assert_eq!(
            status_text(HdrMode::ScRgb, 1000, None, 203.0),
            "Active: scRGB linear HDR (203 nits paper white)."
        );
        assert_eq!(status_text(HdrMode::Off, 0, None, 203.0), "");
        assert_eq!(status_text(HdrMode::Off, 0, Some(NoHdr10::NotAsked), 203.0), "");
        for (why, says) in [
            (NoHdr10::NoDisplay, "could not be queried"),
            (NoHdr10::WindowsHdrOff, "was off"),
            (NoHdr10::NotTenBit, "not 10-bit"),
            (NoHdr10::Refused, "refused HDR10"),
        ] {
            assert!(status_text(HdrMode::Off, 0, Some(why), 203.0).contains(says), "{why:?}");
        }
    }

    #[test]
    fn stage2_calibration_ready_transitions_once() {
        STAGE2_CALIBRATION_READY.store(false, Ordering::Release);
        assert!(!stage2_calibration_ready());
        mark_stage2_calibration_ready();
        assert!(stage2_calibration_ready());
        mark_stage2_calibration_ready();
        assert!(stage2_calibration_ready());
    }

    #[test]
    fn hdr_monitor_move_pq_sdr_fallback_never_triggers_on_plain_sdr() {
        assert!(!should_engage_pq_sdr_fallback(false, false, true));
        assert!(!should_engage_pq_sdr_fallback(false, true, true));
        assert!(should_engage_pq_sdr_fallback(true, false, true));
        assert!(!should_engage_pq_sdr_fallback(true, true, true));
        assert!(!should_engage_pq_sdr_fallback(true, false, false));
    }
}
