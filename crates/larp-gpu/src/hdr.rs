//! HDR10 (`R10G10B10A2_UNORM` PQ / BT.2020) and scRGB (`R16G16B16A16_FLOAT` linear)
//! presentation (`LARP_HDR=1` or F10 Settings): multi-monitor/multi-GPU DXGI HDR
//! output detection (`IDXGIOutput6::GetDesc1`), swap-chain color space selection,
//! `IDXGISwapChain4::SetHDRMetaData`, and live paper-white/luminance controls.

use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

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
static PAPER_WHITE_BITS: AtomicU32 = AtomicU32::new(150.0f32.to_bits());
/// 0.0 means automatic (use the monitor's EDID max luminance).
static MAX_NITS_OVERRIDE_BITS: AtomicU32 = AtomicU32::new(0);
static HDR_MODE: AtomicU8 = AtomicU8::new(HdrMode::Off as u8);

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
            PAPER_WHITE_BITS.store(pw.clamp(80.0, 500.0).to_bits(), Ordering::Relaxed);
        }

        if let Some(max_nits) = std::env::var("LARP_HDR_MAX_NITS")
            .or_else(|_| std::env::var("DARNER_HDR_MAX_NITS"))
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            MAX_NITS_OVERRIDE_BITS.store(max_nits.clamp(200.0, 10_000.0).to_bits(), Ordering::Relaxed);
        }
    });
}

/// Sets whether HDR output is requested (takes effect at the next start for
/// `XDisplayTryEnableHdrMode` / swap-chain creation).
pub fn ask_hdr(enabled: bool) {
    ensure_env_init();
    HDR_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Sets the live SDR UI paper-white brightness in nits (`80..=500`, default `150`).
pub fn ask_paper_white(nits: f32) {
    ensure_env_init();
    let clamped = if nits.is_finite() { nits.clamp(80.0, 500.0) } else { 150.0 };
    PAPER_WHITE_BITS.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Sets the peak mastering/tone-map luminance override in nits (`<= 0` = auto EDID,
/// otherwise clamped to `200..=10000`).
pub fn ask_max_nits(nits: f32) {
    ensure_env_init();
    let stored = if nits.is_finite() && nits > 0.0 { nits.clamp(200.0, 10_000.0) } else { 0.0 };
    MAX_NITS_OVERRIDE_BITS.store(stored.to_bits(), Ordering::Relaxed);
}

/// Whether HDR output is opted in (`LARP_HDR=1` or F10 `hdr = on`).
pub fn hdr_enabled() -> bool {
    ensure_env_init();
    HDR_ENABLED.load(Ordering::Relaxed)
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

/// SDR UI paper white brightness in nits on an HDR output (`80..=500`, default `150`).
pub fn paper_white() -> f32 {
    ensure_env_init();
    f32::from_bits(PAPER_WHITE_BITS.load(Ordering::Relaxed))
}

/// Optional peak luminance override in nits (`None` when automatic EDID luminance is used).
pub fn max_nits_override() -> Option<f32> {
    ensure_env_init();
    let v = f32::from_bits(MAX_NITS_OVERRIDE_BITS.load(Ordering::Relaxed));
    (v > 0.0 && v.is_finite()).then_some(v)
}

/// Status string for the F10 settings menu.
pub fn status() -> String {
    let pw = paper_white().round() as u32;
    match hdr_mode() {
        HdrMode::Hdr10Pq => {
            let max = display_info().map_or(1000, |d| d[1].round() as u32);
            format!("Active: HDR10 PQ ({max} nits peak, {pw} nits paper white).")
        }
        HdrMode::ScRgb => format!("Active: scRGB linear HDR ({pw} nits paper white)."),
        HdrMode::Off => {
            if hdr_enabled() {
                if DISPLAY_QUERIED.load(Ordering::Relaxed) && !DISPLAY_IS_HDR.load(Ordering::Relaxed) {
                    "Requested, but Windows HDR is off on this monitor (presenting SDR).".to_owned()
                } else {
                    "Requested (takes effect at the next start).".to_owned()
                }
            } else {
                String::new()
            }
        }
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
        DISPLAY_QUERIED.store(true, Ordering::Release);
        if log {
            tracing::warn!("HDR: could not query DXGI output; falling back to SDR");
        }
        return;
    };
    let is_hdr = d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    let [min, max, max_full] = sanitize_luminance(&d);
    DISPLAY_MIN_NITS.store(min.to_bits(), Ordering::Relaxed);
    DISPLAY_MAX_NITS.store(max.to_bits(), Ordering::Relaxed);
    DISPLAY_MAX_FULL_NITS.store(max_full.to_bits(), Ordering::Relaxed);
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
    let min = f32::from_bits(DISPLAY_MIN_NITS.load(Ordering::Relaxed));
    let mut max = f32::from_bits(DISPLAY_MAX_NITS.load(Ordering::Relaxed));
    let mut max_full = f32::from_bits(DISPLAY_MAX_FULL_NITS.load(Ordering::Relaxed));
    if let Some(m) = max_nits_override() {
        max = m;
        max_full = max_full.min(m);
    }
    [min, max, max_full]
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
    HDR_MODE.store(active_mode as u8, Ordering::Relaxed);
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
}
