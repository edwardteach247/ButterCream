//! Opt-in late-latched camera reprojection / Frame Warp state, pose prediction, and
//! F9 ButterCreme status telemetry (`W8E-3` / `W9E-2` / `W9E+-1`: `57-larp-more-better`,
//! `12-funk-larp`, `09-darner`, `26-mandy`).
//!
//! Off by default (`LARP_FRAME_WARP` unset/`0`/`off`) with zero runtime cost.
//! Enable via `LARP_FRAME_WARP=native|ngx|1` (`LARP_FRAME_WARP_BACKEND=native|ngx`,
//! `LARP_FRAME_WARP_MAX_DEG=<0.1..=10.0>`, `LARP_FRAME_WARP_WITH_FG=0|1`).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Native,
    Ngx,
}

fn parse_mode(value: Option<&str>, backend: Option<&str>) -> Mode {
    let value = value.map(|v| v.trim().to_ascii_lowercase());
    match value.as_deref() {
        Some("ngx") => Mode::Ngx,
        Some("1" | "on" | "true" | "yes" | "native") => {
            if backend.is_some_and(|v| v.trim().eq_ignore_ascii_case("ngx")) {
                Mode::Ngx
            } else {
                Mode::Native
            }
        }
        _ => Mode::Off,
    }
}

pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        parse_mode(
            std::env::var("LARP_FRAME_WARP").ok().as_deref(),
            std::env::var("LARP_FRAME_WARP_BACKEND").ok().as_deref(),
        )
    })
}

/// Enabled once at startup (`LARP_FRAME_WARP=native|ngx|1`). When off, does not read
/// guest input or allocate GPU resources.
#[inline]
pub fn wanted() -> bool {
    mode() != Mode::Off
}

/// Whether Frame Warp is allowed to pair with active frame generation (`LARP_FRAME_WARP_WITH_FG`,
/// default ON; `0`/`off` pauses warp while FG is active).
pub fn allow_with_fg() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_FRAME_WARP_WITH_FG")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Searches `reflex2\`, `streamline\`, and `C:\ProgramData\NVIDIA\NGX\models\latewarp`
/// for `nvngx_latewarp.dll` (`26-mandy 3d9e64054`).
pub fn ngx_dir() -> Option<PathBuf> {
    if mode() != Mode::Ngx {
        return None;
    }
    if let Some(base) = std::env::current_exe().ok().and_then(|e| e.parent().map(PathBuf::from)) {
        for sub in ["reflex2", "streamline"] {
            let cand = base.join(sub);
            if cand.join("nvngx_latewarp.dll").is_file() {
                return Some(cand);
            }
        }
    }
    let pd = PathBuf::from(r"C:\ProgramData\NVIDIA\NGX\models\latewarp");
    pd.join("nvngx_latewarp.dll").is_file().then_some(pd)
}

/// Checks whether the D3D12 device supports typed UAV stores for swap-chain format `format`.
#[allow(dead_code)]
pub(crate) fn typed_store(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: plain format-support query.
    let ok = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                std::mem::size_of_val(&support) as u32,
            )
            .is_ok()
    };
    ok && (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW).0 != 0
}

#[derive(Clone, Copy, Default, Debug)]
pub struct MouseAnchor {
    pub time_us: u64,
    pub counts: [i32; 2],
    pub epoch: u64,
    pub gain: [f64; 2],
}

impl MouseAnchor {
    pub fn valid(self, now: u64) -> bool {
        self.time_us != 0 && now.saturating_sub(self.time_us) <= 100_000
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Input {
    pub time_us: u64,
    pub mouse_us: u64,
    pub mouse: [i32; 2],
    pub mouse_phase: [f64; 2],
    pub anchor: MouseAnchor,
    pub stick: [f64; 2],
    pub stick_age_us: u64,
    pub gameplay: bool,
    pub first_person: bool,
}

static SOURCE: OnceLock<fn() -> Input> = OnceLock::new();

pub fn set_input_source(source: fn() -> Input) {
    let _ = SOURCE.set(source);
}

#[allow(dead_code)]
pub(crate) fn sample() -> Option<Input> {
    if !wanted() {
        return None;
    }
    Some((SOURCE.get()?)())
}

/// Soft-knee rotational clamp (`09-darner 8df092de`): smooth 1.9° knee up to `max_deg`
/// (default `2.0°` third-person / `3.0°` first-person, overridable via `LARP_FRAME_WARP_MAX_DEG`).
pub fn max_degrees(first_person: bool) -> f64 {
    static LIMIT: OnceLock<Option<f64>> = OnceLock::new();
    LIMIT
        .get_or_init(|| {
            std::env::var("LARP_FRAME_WARP_MAX_DEG")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|f| (0.1..=10.0).contains(f))
        })
        .unwrap_or(if first_person { 3.0 } else { 2.0 })
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Prediction {
    pub active: bool,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub degrees: f64,
    pub aim_us: u64,
    pub used_mouse: bool,
}

/// Computes a soft-knee clamped camera delta `(yaw_deg, pitch_deg)` from late-latched input.
pub fn predict(input: &Input, frame_start_us: u64) -> Prediction {
    if !input.gameplay {
        return Prediction::default();
    }
    let cap = max_degrees(input.first_person);
    let knee = (1.9f64).min(cap * 0.85);
    let (raw_yaw, raw_pitch, used_mouse, aim_us) = if input.anchor.valid(input.time_us) {
        let dx = f64::from(input.mouse[0] - input.anchor.counts[0]);
        let dy = f64::from(input.mouse[1] - input.anchor.counts[1]);
        let gx = if input.anchor.gain[0].is_finite() && input.anchor.gain[0] != 0.0 {
            input.anchor.gain[0]
        } else {
            0.022
        };
        let gy = if input.anchor.gain[1].is_finite() && input.anchor.gain[1] != 0.0 {
            input.anchor.gain[1]
        } else {
            0.022
        };
        (dx * gx, dy * gy, true, input.time_us.saturating_sub(frame_start_us))
    } else if input.stick_age_us <= 50_000 && (input.stick[0].abs() > 1e-4 || input.stick[1].abs() > 1e-4) {
        let dt_s = (input.time_us.saturating_sub(frame_start_us) as f64 / 1_000_000.0).clamp(0.0, 0.033);
        (input.stick[0] * dt_s, input.stick[1] * dt_s, false, input.time_us.saturating_sub(frame_start_us))
    } else {
        return Prediction::default();
    };
    let mag = raw_yaw.hypot(raw_pitch);
    if !mag.is_finite() || mag < 1e-4 {
        return Prediction::default();
    }
    let clamped = if mag <= knee {
        mag
    } else {
        let room = (cap - knee).max(1e-4);
        knee + room * ((mag - knee) / room).tanh()
    };
    let scale = clamped / mag;
    Prediction {
        active: true,
        yaw_deg: raw_yaw * scale,
        pitch_deg: raw_pitch * scale,
        degrees: clamped,
        aim_us,
        used_mouse,
    }
}

/// Packed telemetry word: bits 0..2 = active state (0 bypass, 1 native, 2 ngx),
/// bits 2..32 = angle in millidegrees, bits 32..64 = aim age in microseconds.
static TELEMETRY: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub fn idle() {
    TELEMETRY.store(0, Relaxed);
}

#[allow(dead_code)]
pub fn note_prediction(ngx: bool, prediction: &Prediction) {
    let active = if !prediction.active {
        0
    } else if ngx {
        2
    } else {
        1
    };
    let age = prediction.aim_us.min(u64::from(u32::MAX));
    let angle = (prediction.degrees * 1_000.0).round().clamp(0.0, 1_000_000.0) as u64;
    TELEMETRY.store((age << 32) | (angle << 2) | active, Relaxed);
}

/// Human-readable status string for logs/diagnostics.
#[allow(dead_code)]
pub fn status() -> Option<String> {
    if !wanted() {
        return None;
    }
    let packed = TELEMETRY.load(Relaxed);
    let m = match packed & 3 {
        1 => "native",
        2 => "ngx",
        _ => "bypass",
    };
    let deg = ((packed >> 2) & 0x3fff_ffff) as f64 / 1_000.0;
    let ms = (packed >> 32) as f64 / 1_000.0;
    Some(format!("frame warp: {m} | aim age {ms:.2} ms | {deg:.2} deg"))
}

/// Compact 30-column-safe F9 overlay readout `(value_text, is_active)`.
pub(crate) fn f9_row() -> Option<(String, bool)> {
    if !wanted() {
        return None;
    }
    let packed = TELEMETRY.load(Relaxed);
    let active_bits = packed & 3;
    let deg = ((packed >> 2) & 0x3fff_ffff) as f64 / 1_000.0;
    match active_bits {
        1 => Some((format!("native {deg:.2}d"), true)),
        2 => Some((format!("NGX {deg:.2}d"), true)),
        _ => {
            let tag = if mode() == Mode::Ngx { "NGX bypass" } else { "bypass" };
            Some((tag.to_owned(), false))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parsing_defaults_off_and_respects_backend() {
        assert_eq!(parse_mode(None, None), Mode::Off);
        assert_eq!(parse_mode(Some("0"), None), Mode::Off);
        assert_eq!(parse_mode(Some("1"), None), Mode::Native);
        assert_eq!(parse_mode(Some("native"), None), Mode::Native);
        assert_eq!(parse_mode(Some("1"), Some("ngx")), Mode::Ngx);
        assert_eq!(parse_mode(Some("ngx"), None), Mode::Ngx);
    }

    #[test]
    fn predict_soft_knee_clamps_rotation_cleanly() {
        let inp = Input {
            time_us: 20_000,
            mouse_us: 20_000,
            mouse: [500, 0],
            anchor: MouseAnchor { time_us: 10_000, counts: [0, 0], epoch: 1, gain: [0.05, 0.05] },
            gameplay: true,
            first_person: false,
            ..Default::default()
        };
        let p = predict(&inp, 10_000);
        assert!(p.active);
        assert!(p.used_mouse);
        // Raw 25 deg gets smoothly compressed below 2.0 deg cap.
        assert!(p.degrees > 1.9 && p.degrees <= 2.0001, "got {}", p.degrees);
        assert_eq!(p.aim_us, 10_000);

        let menu = Input { gameplay: false, ..inp };
        assert!(!predict(&menu, 10_000).active);
    }
}
