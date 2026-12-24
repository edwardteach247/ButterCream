// Ported from 01-vodka `ce38f2db` (somacoder #3069 / 7ed45974), GPL-3.0-or-later.
//! Live linear-light yellow-cast reduction (`LARP_COLOR_FILTER`, `0..=100`, default `0%`).
//!
//! At `0%` (the default) no GPU pass or copy runs. When non-zero (`1..=100`),
//! [`crate::postfx`] executes [`HLSL_FUNCTIONS`] right after the title's final
//! composite pixel shader (`PS_Composite`, before any HUD/UI plane is drawn),
//! covering both `copy_first=true` and `planes`-composited presents without
//! touching `host.rs`.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
};

/// Environment variable controlling yellow-cast reduction (`0..=100`, default `0`).
pub(crate) const SWITCH: &str = "LARP_COLOR_FILTER";

/// Bit 0: input/output is SMPTE ST 2084 PQ HDR10 (BT.2020 nits).
pub(crate) const FLAG_PQ: u32 = 1;
/// Bit 1: input/output is linear (scRGB `R16G16B16A16_FLOAT` or hardware `_SRGB` view).
pub(crate) const FLAG_LINEAR: u32 = 2;

const UNSET: u8 = u8::MAX;
static REDUCTION: AtomicU8 = AtomicU8::new(UNSET);
static LOGGED_FIRST: AtomicBool = AtomicBool::new(false);
static APPLIED_PASSES: AtomicU64 = AtomicU64::new(0);

/// Parses `LARP_COLOR_FILTER` (`0..=100`, optional trailing `%`).
/// Unset, empty, or invalid text returns `0` (`invalid` is `true` for bad non-empty text).
pub(crate) fn parse_percent(raw: Option<&str>) -> (u8, bool) {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (0, false);
    };
    let num = text.strip_suffix('%').map_or(text, str::trim);
    match num.parse::<f64>() {
        Ok(v) if v.is_finite() => (v.clamp(0.0, 100.0).round() as u8, false),
        _ => (0, true),
    }
}

/// Sets the live yellow-cast reduction percentage (`0..=100`, `None` or non-finite = `0`).
pub fn ask(value: Option<f64>) {
    let percent = match value {
        Some(v) if v.is_finite() => v.clamp(0.0, 100.0).round() as u8,
        _ => 0,
    };
    REDUCTION.store(percent, Ordering::Relaxed);
    if percent > 0 {
        tracing::info!(percent, "color filter: LARP_COLOR_FILTER set to {percent}%");
    }
}

/// Active yellow-cast reduction percentage (`0..=100`). Lazily reads `LARP_COLOR_FILTER` once.
pub fn reduction_percent() -> u8 {
    let cur = REDUCTION.load(Ordering::Relaxed);
    if cur != UNSET {
        return cur;
    }
    let raw = std::env::var(SWITCH).ok();
    let (parsed, invalid) = parse_percent(raw.as_deref());
    if invalid {
        tracing::warn!(
            value = raw.as_deref().unwrap_or(""),
            "{SWITCH}: expected 0..100 (optional %); 0% is used"
        );
    }
    match REDUCTION.compare_exchange(UNSET, parsed, Ordering::AcqRel, Ordering::Relaxed) {
        Ok(_) => {
            if parsed > 0 {
                tracing::info!(percent = parsed, "color filter: enabled via {SWITCH}={parsed}%");
            }
            parsed
        }
        Err(existing) => existing,
    }
}

/// Active yellow-cast reduction normalized to `0.0..=1.0`.
#[inline]
pub fn reduction() -> f32 {
    f32::from(reduction_percent()) / 100.0
}

/// Status string for the settings menu.
pub fn status() -> String {
    let pct = reduction_percent();
    if pct == 0 {
        String::new()
    } else {
        format!("Yellow-cast reduction active ({pct}%).")
    }
}

/// Returns [`FLAG_PQ`] / [`FLAG_LINEAR`] bits matching a render-target view `format`.
#[inline]
pub(crate) fn flags_for(format: DXGI_FORMAT, hdr_pq: bool) -> u32 {
    if matches!(
        format,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            | DXGI_FORMAT_R16G16B16A16_FLOAT
    ) {
        FLAG_LINEAR
    } else if hdr_pq {
        FLAG_PQ
    } else {
        0
    }
}

/// Stage 0 active-path counter for non-zero color-filter executions.
pub(crate) fn note_applied(format: DXGI_FORMAT, cf_flags: u32, percent: u8) {
    let count = APPLIED_PASSES.fetch_add(1, Ordering::Relaxed) + 1;
    if !LOGGED_FIRST.swap(true, Ordering::Relaxed) {
        let space = if cf_flags & FLAG_PQ != 0 {
            "HDR10 PQ"
        } else if cf_flags & FLAG_LINEAR != 0 {
            "linear"
        } else {
            "SDR sRGB"
        };
        tracing::info!(
            percent,
            format = format.0,
            space,
            count,
            "color filter: first linear-light yellow-cast pass recorded"
        );
    }
}

/// Total recorded non-zero color-filter passes since startup.
#[cfg(test)]
pub(crate) fn applied_passes() -> u64 {
    APPLIED_PASSES.load(Ordering::Relaxed)
}

/// Shared SM5-safe HLSL transfer functions and linear-light yellow-cast reduction.
/// Uses bitwise IEEE-754 exponent checks only (zero `isfinite()` calls).
pub(crate) const HLSL_FUNCTIONS: &str = r#"
float cf_clean_channel(float x) {
    return ((asuint(x) & 0x7F800000u) != 0x7F800000u) ? max(x, 0.0) : 0.0;
}

float3 cf_clean_rgb(float3 v) {
    return float3(cf_clean_channel(v.r), cf_clean_channel(v.g), cf_clean_channel(v.b));
}

float3 cf_srgb_to_linear(float3 v) {
    v = saturate(v);
    return lerp(v / 12.92, pow((v + 0.055) / 1.055, 2.4), step(0.04045, v));
}

float3 cf_linear_to_srgb(float3 v) {
    v = saturate(v);
    return lerp(v * 12.92, 1.055 * pow(max(v, 1e-8), 1.0 / 2.4) - 0.055, step(0.0031308, v));
}

static const float CF_PQ_M1 = 0.1593017578125;
static const float CF_PQ_M2 = 78.84375;
static const float CF_PQ_C1 = 0.8359375;
static const float CF_PQ_C2 = 18.8515625;
static const float CF_PQ_C3 = 18.6875;

float3 cf_pq_to_nits(float3 e) {
    float3 p = pow(saturate(e), 1.0 / CF_PQ_M2);
    return 10000.0 * pow(max(p - CF_PQ_C1, 0.0) / max(CF_PQ_C2 - CF_PQ_C3 * p, 1e-6), 1.0 / CF_PQ_M1);
}

float3 cf_nits_to_pq(float3 nits) {
    float3 y = pow(saturate(nits / 10000.0), CF_PQ_M1);
    return pow((CF_PQ_C1 + CF_PQ_C2 * y) / (1.0 + CF_PQ_C3 * y), CF_PQ_M2);
}

float3 cf_reduce_yellow_cast(float3 src, float strength, uint cf_flags) {
    float3 clean = cf_clean_rgb(src);
    if (strength <= 0.0) {
        return clean;
    }
    bool hdr_pq = (cf_flags & 1u) != 0u;
    bool is_linear = (cf_flags & 2u) != 0u;
    float3 rgb = hdr_pq ? cf_pq_to_nits(clean) : (is_linear ? clean : cf_srgb_to_linear(clean));
    // Only neutralise the excess shared by red and green. Limit the
    // blue lift to 30% of its light so saturated yellows stay yellow.
    float lift = saturate(strength) * clamp(min(rgb.r, rgb.g) - rgb.b, 0.0, 0.30 * rgb.b);
    if (lift <= 0.0) {
        return clean;
    }
    // Subtract the added luminance in BT.2020 (PQ) or BT.709 (SDR/linear).
    rgb = max(rgb + lift * (float3(0.0, 0.0, 1.0) - (hdr_pq ? 0.0593 : 0.0722)), 0.0);
    return hdr_pq ? cf_nits_to_pq(rgb) : (is_linear ? rgb : cf_linear_to_srgb(rgb));
}
"#;

/// CPU mirror of [`HLSL_FUNCTIONS`]'s `cf_reduce_yellow_cast` for unit tests.
#[cfg(test)]
pub(crate) fn apply_cpu(src: [f32; 3], strength: f32, cf_flags: u32) -> [f32; 3] {
    let clean = |x: f32| {
        if (x.to_bits() & 0x7F80_0000) != 0x7F80_0000 { x.max(0.0) } else { 0.0 }
    };
    let s = src.map(clean);
    if strength <= 0.0 {
        return s;
    }
    let hdr_pq = cf_flags & FLAG_PQ != 0;
    let is_linear = cf_flags & FLAG_LINEAR != 0;
    let srgb_to_lin = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        if v >= 0.04045 { ((v + 0.055) / 1.055).powf(2.4) } else { v / 12.92 }
    };
    let lin_to_srgb = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        if v >= 0.0031308 { 1.055 * v.max(1e-8).powf(1.0 / 2.4) - 0.055 } else { v * 12.92 }
    };
    let pq_m1 = 0.1593017578125f32;
    let pq_m2 = 78.84375f32;
    let pq_c1 = 0.8359375f32;
    let pq_c2 = 18.8515625f32;
    let pq_c3 = 18.6875f32;
    let pq_to_nits = |e: f32| {
        let p = e.clamp(0.0, 1.0).powf(1.0 / pq_m2);
        10000.0 * ((p - pq_c1).max(0.0) / (pq_c2 - pq_c3 * p).max(1e-6)).powf(1.0 / pq_m1)
    };
    let nits_to_pq = |nits: f32| {
        let y = (nits / 10000.0).clamp(0.0, 1.0).powf(pq_m1);
        ((pq_c1 + pq_c2 * y) / (1.0 + pq_c3 * y)).powf(pq_m2)
    };
    let rgb = if hdr_pq {
        s.map(pq_to_nits)
    } else if is_linear {
        s
    } else {
        s.map(srgb_to_lin)
    };
    let lift = strength.clamp(0.0, 1.0) * (rgb[0].min(rgb[1]) - rgb[2]).clamp(0.0, 0.30 * rgb[2]);
    if lift <= 0.0 {
        return s;
    }
    let luma_loss = lift * if hdr_pq { 0.0593 } else { 0.0722 };
    let out = [
        (rgb[0] - luma_loss).max(0.0),
        (rgb[1] - luma_loss).max(0.0),
        (rgb[2] + lift - luma_loss).max(0.0),
    ];
    if hdr_pq {
        out.map(nits_to_pq)
    } else if is_linear {
        out
    } else {
        out.map(lin_to_srgb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM,
    };

    #[test]
    fn no_isfinite_in_color_filter_hlsl_or_source() {
        assert!(!HLSL_FUNCTIONS.contains("isfinite("));
        assert!(!HLSL_FUNCTIONS.contains("isnan("));
        assert!(!HLSL_FUNCTIONS.contains("isinf("));
        assert!(HLSL_FUNCTIONS.contains("(asuint(x) & 0x7F800000u) != 0x7F800000u"));
    }

    #[test]
    fn parse_percent_defaults_zero_and_clamps() {
        assert_eq!(parse_percent(None), (0, false));
        assert_eq!(parse_percent(Some("")), (0, false));
        assert_eq!(parse_percent(Some("0")), (0, false));
        assert_eq!(parse_percent(Some(" 45% ")), (45, false));
        assert_eq!(parse_percent(Some("74.6")), (75, false));
        assert_eq!(parse_percent(Some("150")), (100, false));
        assert_eq!(parse_percent(Some("-20")), (0, false));
        assert_eq!(parse_percent(Some("NaN")), (0, true));
        assert_eq!(parse_percent(Some("inf")), (0, true));
        assert_eq!(parse_percent(Some("warm")), (0, true));
    }

    #[test]
    fn flags_for_selects_linear_pq_or_sdr() {
        assert_eq!(flags_for(DXGI_FORMAT_R8G8B8A8_UNORM, false), 0);
        assert_eq!(flags_for(DXGI_FORMAT_R10G10B10A2_UNORM, true), FLAG_PQ);
        assert_eq!(flags_for(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, false), FLAG_LINEAR);
        assert_eq!(flags_for(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, true), FLAG_LINEAR);
        assert_eq!(flags_for(DXGI_FORMAT_R16G16B16A16_FLOAT, true), FLAG_LINEAR);
        assert_eq!(flags_for(DXGI_FORMAT_R16G16B16A16_FLOAT, false), FLAG_LINEAR);
    }

    #[test]
    fn yellow_cast_reduction_preserves_grey_yellow_and_zero_and_lifts_cast() {
        let warm_lin = [0.9f32, 0.8, 0.4];
        for flags in [0, FLAG_LINEAR, FLAG_PQ] {
            assert_eq!(apply_cpu(warm_lin, 0.0, flags), warm_lin);
            // Neutral grey and saturated yellow (b == 0) stay bit-for-bit identical.
            for keep in [[0.5f32, 0.5, 0.5], [1.0, 1.0, 0.0]] {
                assert_eq!(apply_cpu(keep, 1.0, flags), keep);
            }
            // NaN / Inf / negative channels sanitize to 0.0.
            let bad = apply_cpu([f32::NAN, f32::INFINITY, -0.5], 1.0, flags);
            assert_eq!(bad, [0.0, 0.0, 0.0]);
        }
        // Linear BT.709 check: min(0.9, 0.8) - 0.4 = 0.4, clamped to 0.30 * 0.4 = 0.12.
        let got = apply_cpu(warm_lin, 1.0, FLAG_LINEAR);
        let loss = 0.12 * 0.0722;
        assert!((got[0] - (0.9 - loss)).abs() < 1e-6);
        assert!((got[1] - (0.8 - loss)).abs() < 1e-6);
        assert!((got[2] - (0.4 + 0.12 - loss)).abs() < 1e-6);
        // Luminance stays preserved.
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!((luma(got) - luma(warm_lin)).abs() < 1e-5);
        // At 50%, lift is halved.
        let half = apply_cpu(warm_lin, 0.5, FLAG_LINEAR);
        assert!((half[2] - (0.4 + 0.06 - 0.06 * 0.0722)).abs() < 1e-6);
    }

    #[test]
    fn ask_and_applied_counter_round_trip() {
        let prev = reduction_percent();
        ask(Some(35.4));
        assert_eq!(reduction_percent(), 35);
        assert!((reduction() - 0.35).abs() < 1e-6);
        assert!(status().contains("35%"));
        ask(Some(f64::NAN));
        assert_eq!(reduction_percent(), 0);
        assert_eq!(status(), "");
        ask(Some(f64::from(prev)));
        let _ = applied_passes();
    }
}
