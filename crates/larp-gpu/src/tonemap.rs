//! HDR tone mapping and grading before the interface, natively: the
//! replacements of the game's final composite (`PS_Composite*`,
//! `shaders/replace-hdr/7c649c422f6208e4.pixel.hdr.hlsl`) and of its PQ output's
//! highlight shoulder (`6c948c6e56430fb7.pixel.hdr.hlsl`) read their settings
//! from the layer's constants, `b13 space50`, 16 dwords
//! ([`LAYER_CONSTANTS_REGISTER`]): a root parameter the layer adds to the
//! pipelines of replacements that bind it (`crate::pipeline::host`) and fills
//! at each draw (`crate::draw`).
//!
//! Off by default: only where HDR is on (`LARP_HDR=1`) and a tone mapper is
//! asked for at the start (`hdr_tonemap` in settings.ini or F10's Display page,
//! `LARP_HDR_TONEMAP`) are the `.hdr.dxil` replacements read at all
//! (`crate::shader_replace`).

pub(crate) mod dof;
pub use dof::{enabled as dof_enabled, set_enabled as set_dof_enabled};

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// The register and space of the layer's constants in a replacement.
pub(crate) const LAYER_CONSTANTS_REGISTER: u32 = 13;
pub(crate) const LAYER_CONSTANTS_SPACE: u32 = 50;
/// Their legacy root-constant size in dwords (kept at 16 for existing `draw.rs` /
/// `pipeline/host.rs` callers; use [`EXTENDED_CONSTANTS_DWORDS`] + [`extended_constants`]
/// for the full 32-dword `RenoDXConfig` root CBV).
pub(crate) const LAYER_CONSTANTS_DWORDS: u32 = 16;
/// Full 32-dword `RenoDXConfig` buffer size (fields `0..=25` + padding; `57-larp-more-better af6892c`).
pub(crate) const EXTENDED_CONSTANTS_DWORDS: u32 = 32;

/// The dwords, as the shaders' `RenoDXConfig` lays them out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Field {
    /// 0 the game's own curve, 1 RenoDRT, 2 ACES, 3 DICE, 4 Reinhard, 5 RenoDX (RenoDRT), 6 RenoDX (PsychoV-22).
    ToneMapper = 0,
    PeakNits = 1,
    GameNits = 2,
    /// The view heap's slot for a list word with bit 31 set (dynamically
    /// populated from `larp_shader::emit::heap_view_slot()`, supporting both
    /// 1M and 2M descriptor heaps).
    HeapViewSlot = 3,
    Exposure = 4,
    Highlights = 5,
    Shadows = 6,
    Contrast = 7,
    Saturation = 8,
    HighlightSaturation = 9,
    Blowout = 10,
    Flare = 11,
    HueCorrection = 12,
    GradeStrength = 13,
    Vignette = 14,
    /// Above 0.5: on.
    Flags = 15,
    /// RenoDX RenoDRT white clip (`LARP_HDR_WHITE_CLIP`, default 100.0, range 1.0..=500.0).
    WhiteClip = 16,
    /// 0 none, 1 sRGB to 2.2, 2 sRGB to 2.4 (`LARP_HDR_GAMMA_CORRECTION`).
    GammaCorrection = 17,
    /// 0 OKLab, 1 ICtCp, 2 darktable UCS (`LARP_HDR_HUE_PROCESSOR`).
    HueProcessor = 18,
    /// Above 0.5: per-channel tone mapping (`LARP_HDR_PER_CHANNEL`).
    PerChannel = 19,
    /// Per-channel blowout restoration toward scene (`LARP_HDR_BLOWOUT_RESTORATION`, 0.0..=1.0).
    BlowoutRestoration = 20,
    /// Per-channel saturation correction (`LARP_HDR_SATURATION_CORRECTION`, 0.0..=1.0).
    SaturationCorrection = 21,
    /// Per-channel grade hue correction (`LARP_HDR_GRADE_HUE_CORRECTION`, 0.0..=1.0).
    GradeHueCorrection = 22,
    /// Above 0.5: RenoDX `UpgradeToneMap`; else composite LUT2 decompression (`LARP_HDR_RENODX_UPGRADE`).
    RenoDxUpgrade = 23,
    /// HDR10 output dither in 10-bit steps (`LARP_HDR_DITHER`, default 1.0, range 0.0..=4.0).
    Dither = 24,
    /// Non-zero when screen vignette is overridden off (`LARP_VIGNETTE=0`).
    VignetteOverride = 25,
}

static VALUES: [AtomicU32; EXTENDED_CONSTANTS_DWORDS as usize] =
    [const { AtomicU32::new(0) }; EXTENDED_CONSTANTS_DWORDS as usize];
/// The values the start gave (the variables'), for a setting put back to its default.
static DEFAULTS: [AtomicU32; EXTENDED_CONSTANTS_DWORDS as usize] =
    [const { AtomicU32::new(0) }; EXTENDED_CONSTANTS_DWORDS as usize];
static PEAK_GIVEN_AT_START: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The peak was given (not the display's).
static PEAK_GIVEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static STARTED: std::sync::Once = std::sync::Once::new();
/// The settings file asked for a tone mapper (not off) at its load (`ask`, before [`wanted`]).
static FILE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite())
}

/// The tone mapper's number for a name (`renodrt`, `aces`, `dice`, `reinhard`,
/// `vanilla`, `renodx`, `psychov`); `off` and unknown names: `None`.
pub fn tone_mapper_of(name: &str) -> Option<f32> {
    match name.trim().to_ascii_lowercase().as_str() {
        "vanilla" | "native" | "game" => Some(0.0),
        "renodrt" | "reference" | "default" => Some(1.0),
        "aces" => Some(2.0),
        "dice" | "neutral" => Some(3.0),
        "reinhard" => Some(4.0),
        "renodx" | "renodx-renodrt" => Some(5.0),
        "psychov" | "psychov-22" | "renodx-psychov" => Some(6.0),
        _ => None,
    }
}

/// Whether screen vignette starts disabled (`LARP_VIGNETTE=0`).
pub fn vignette_off() -> bool {
    crate::hdr::vignette_off()
}

/// Composite variants with both vignette masks (`57-larp-more-better af6892c`).
#[allow(dead_code)]
pub(crate) const COMPOSITE_VARIANTS: &[&str] = &[
    "04162eaed327d750",
    "0d516ef9c316e80e",
    "21da915f3071c7a5",
    "31d25b75128c30a0",
    "5970ee6dbc47ec61",
    "6318f669e4f17d65",
    "7a5b7c591df68abf",
    "7c649c422f6208e4",
    "7e423c68e6346a24",
    "be9c4e3519c1360a",
    "bfd618d6a92d6fbd",
    "edc1d860ca8cdb6f",
];

fn clamp_field(index: usize, value: f32) -> f32 {
    match index {
        0 => value.clamp(0.0, 6.0),
        1 => value.clamp(100.0, 10_000.0),
        2 => value.clamp(40.0, 1000.0),
        4 => value.clamp(0.05, 8.0),
        5..=9 => value.clamp(0.0, 4.0),
        10..=12 => value.clamp(0.0, 1.0),
        13 | 14 => value.clamp(0.0, 2.0),
        16 => value.clamp(1.0, 500.0),
        17 | 18 => value.clamp(0.0, 2.0),
        19..=23 | 25 => value.clamp(0.0, 1.0),
        24 => value.clamp(0.0, 4.0),
        _ => value,
    }
}

fn put(field: Field, value: f32) {
    VALUES[field as usize].store(value.to_bits(), Relaxed);
}

fn get(field: Field) -> f32 {
    f32::from_bits(VALUES[field as usize].load(Relaxed))
}

/// The settings from the variables, once (hdr-larp's "Reference (RenoDRT)"
/// preset where none is given).
fn start() {
    STARTED.call_once(|| {
        let mapper = std::env::var("LARP_HDR_TONEMAP").unwrap_or_default();
        let off = tone_mapper_of(&mapper).is_none();
        put(Field::ToneMapper, tone_mapper_of(&mapper).unwrap_or(1.0));
        let peak = env_f32("LARP_HDR_PEAK_NITS").filter(|&n| n > 0.0);
        PEAK_GIVEN.store(peak.is_some(), Relaxed);
        put(Field::PeakNits, peak.unwrap_or(1000.0).clamp(100.0, 10_000.0));
        put(Field::GameNits, env_f32("LARP_HDR_GAME_NITS").unwrap_or(203.0).clamp(40.0, 1000.0));
        VALUES[Field::HeapViewSlot as usize].store(larp_shader::emit::heap_view_slot(), Relaxed);
        for (field, name, default, lo, hi) in [
            (Field::Exposure, "LARP_HDR_EXPOSURE", 1.0, 0.05, 8.0),
            (Field::Highlights, "LARP_HDR_HIGHLIGHTS", 1.0, 0.0, 4.0),
            (Field::Shadows, "LARP_HDR_SHADOWS", 1.0, 0.0, 4.0),
            (Field::Contrast, "LARP_HDR_CONTRAST", 1.0, 0.0, 4.0),
            (Field::Saturation, "LARP_HDR_SATURATION", 1.0, 0.0, 4.0),
            (Field::HighlightSaturation, "LARP_HDR_HIGHLIGHT_SATURATION", 1.0, 0.0, 4.0),
            (Field::Blowout, "LARP_HDR_BLOWOUT", 0.0, 0.0, 1.0),
            (Field::Flare, "LARP_HDR_FLARE", 0.0, 0.0, 1.0),
            (Field::HueCorrection, "LARP_HDR_HUE_CORRECTION", 0.5, 0.0, 1.0),
            (Field::GradeStrength, "LARP_HDR_GRADE_STRENGTH", 1.0, 0.0, 2.0),
        ] {
            put(field, env_f32(name).unwrap_or(default).clamp(lo, hi));
        }
        let vig_off = vignette_off();
        put(Field::VignetteOverride, f32::from(vig_off));
        put(
            Field::Vignette,
            if vig_off { 0.0 } else { env_f32("LARP_HDR_VIGNETTE").unwrap_or(0.0).clamp(0.0, 2.0) },
        );
        put(Field::WhiteClip, env_f32("LARP_HDR_WHITE_CLIP").unwrap_or(100.0).clamp(1.0, 500.0));
        let gamma = std::env::var("LARP_HDR_GAMMA_CORRECTION").unwrap_or_default();
        put(
            Field::GammaCorrection,
            match gamma.trim() {
                "2.2" | "1" => 1.0,
                "2.4" | "2" => 2.0,
                _ => 0.0,
            },
        );
        let hue = std::env::var("LARP_HDR_HUE_PROCESSOR").unwrap_or_default();
        put(
            Field::HueProcessor,
            match hue.trim().to_ascii_lowercase().as_str() {
                "ictcp" | "1" => 1.0,
                "dtucs" | "darktable" | "2" => 2.0,
                _ => 0.0,
            },
        );
        put(
            Field::PerChannel,
            if std::env::var("LARP_HDR_PER_CHANNEL")
                .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
            {
                1.0
            } else {
                0.0
            },
        );
        for (field, name, default) in [
            (Field::BlowoutRestoration, "LARP_HDR_BLOWOUT_RESTORATION", 0.0),
            (Field::SaturationCorrection, "LARP_HDR_SATURATION_CORRECTION", 1.0),
            (Field::GradeHueCorrection, "LARP_HDR_GRADE_HUE_CORRECTION", 0.0),
        ] {
            put(field, env_f32(name).unwrap_or(default).clamp(0.0, 1.0));
        }
        put(
            Field::RenoDxUpgrade,
            if std::env::var("LARP_HDR_RENODX_UPGRADE")
                .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"))
            {
                0.0
            } else {
                1.0
            },
        );
        put(Field::Dither, env_f32("LARP_HDR_DITHER").unwrap_or(1.0).clamp(0.0, 4.0));
        put(Field::Flags, if off { 0.0 } else { 1.0 });
        for (d, v) in DEFAULTS.iter().zip(&VALUES) {
            d.store(v.load(Relaxed), Relaxed);
        }
        PEAK_GIVEN_AT_START.store(peak.is_some(), Relaxed);
        tracing::info!(
            on = !off,
            tone_mapper = get(Field::ToneMapper),
            peak_nits = if peak.is_some() { format!("{}", get(Field::PeakNits)) } else { "the display's".to_owned() },
            "HDR tone mapping before the interface (hdr-larp / RenoDX, native): settings"
        );
    });
}

/// [`wanted`], once decided.
static WANTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Whether the run loads the tone mapping's replacements (`<hash>.<stage>.hdr.dxil`,
/// `crate::shader_replace`): HDR asked for (`LARP_HDR=1`) and a tone mapper asked for at the
/// start (`LARP_HDR_TONEMAP`, else settings.ini's `hdr_tonemap`).
pub(crate) fn wanted() -> bool {
    *WANTED.get_or_init(|| {
        let asked = match std::env::var("LARP_HDR_TONEMAP") {
            Ok(v) => tone_mapper_of(&v).is_some(),
            Err(_) => FILE_ON.load(Relaxed),
        };
        let on = crate::hdr::hdr_enabled() && asked;
        if asked {
            tracing::info!(on, "HDR tone mapping before the interface: asked for; on only with HDR (LARP_HDR=1)");
        }
        on
    })
}

/// Whether this run read the tone mapping's replacements ([`wanted`], decided at startup).
pub fn shaders_read() -> bool {
    WANTED.get().copied().unwrap_or(false)
}

/// Whether the settings file asked for a tone mapper (not off) so far ([`ask`]).
pub fn asked_in_file() -> bool {
    FILE_ON.load(Relaxed)
}

/// Full 32-dword `RenoDXConfig` buffer for a root-CBV draw (fields `0..=25`).
pub(crate) fn extended_constants() -> [u32; EXTENDED_CONSTANTS_DWORDS as usize] {
    start();
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!("HDR tone mapping: a replacement draws with the layer's constants (b13 space50)"));
    let mut values = VALUES.each_ref().map(|v| v.load(Relaxed));
    // Dynamically match active 1M or 2M view heap layout.
    values[Field::HeapViewSlot as usize] = larp_shader::emit::heap_view_slot();
    // The display's peak as Windows reports it (with `LARP_HDR_MAX_NITS`),
    // unless one was given.
    if !PEAK_GIVEN.load(Relaxed)
        && let Some([_, max, _]) = crate::hdr::display_info()
    {
        values[Field::PeakNits as usize] = max.clamp(100.0, 10_000.0).to_bits();
    }
    if !crate::hdr::hdr_enabled() {
        values[Field::Flags as usize] = 0;
        values[Field::Vignette as usize] = 0;
    }
    values
}

/// The first 16 dwords of the layer's constants (compatible with existing `draw.rs`
/// `cb[..16]` and `pipeline/host.rs` `LAYER_CONSTANTS_DWORDS`).
pub(crate) fn constants() -> [u32; LAYER_CONSTANTS_DWORDS as usize] {
    let full = extended_constants();
    full[..LAYER_CONSTANTS_DWORDS as usize].try_into().expect("16 <= 32")
}

/// The peak the tone mapper takes highlights to now, in nits (the display's where none is set).
pub fn peak_in_use() -> f32 {
    start();
    f32::from_bits(extended_constants()[Field::PeakNits as usize])
}

/// Changes one setting (the F10 menu); taken at the next draw.
pub fn set(field: Field, value: f32) {
    start();
    if !value.is_finite() {
        return;
    }
    match field {
        Field::HeapViewSlot => {}
        Field::PeakNits => {
            PEAK_GIVEN.store(value > 0.0, Relaxed);
            if value > 0.0 {
                put(field, value.clamp(100.0, 10_000.0));
            }
        }
        _ => put(field, clamp_field(field as usize, value)),
    }
}

/// The F10 menu's setting `field` ([`Field`]'s number): `value`, or the
/// start's where `None`. The tone mapper's -1 is off (the game's picture).
pub fn ask(field: u8, value: Option<f64>) {
    start();
    let i = usize::from(field);
    if i > Field::VignetteOverride as usize || i == Field::HeapViewSlot as usize {
        return;
    }
    if i == Field::ToneMapper as usize && value.is_some_and(|v| v >= 0.0) {
        FILE_ON.store(true, Relaxed);
    }
    let Some(v) = value.map(|v| v as f32).filter(|v| v.is_finite()) else {
        VALUES[i].store(DEFAULTS[i].load(Relaxed), Relaxed);
        if i == Field::ToneMapper as usize {
            VALUES[Field::Flags as usize].store(DEFAULTS[Field::Flags as usize].load(Relaxed), Relaxed);
        }
        if i == Field::PeakNits as usize {
            PEAK_GIVEN.store(PEAK_GIVEN_AT_START.load(Relaxed), Relaxed);
        }
        return;
    };
    if i == Field::ToneMapper as usize {
        put(Field::Flags, if v < 0.0 { 0.0 } else { 1.0 });
        put(Field::ToneMapper, v.clamp(0.0, 6.0));
        return;
    }
    if i == Field::PeakNits as usize {
        PEAK_GIVEN.store(v > 0.0, Relaxed);
        if v > 0.0 {
            put(Field::PeakNits, v.clamp(100.0, 10_000.0));
        }
        return;
    }
    VALUES[i].store(clamp_field(i, v).to_bits(), Relaxed);
}

/// For the F10 menu: whether the tone mapping runs in this run, and with what.
pub fn status() -> String {
    if !crate::hdr::hdr_enabled() {
        return "Not in this run: it needs HDR on (LARP_HDR=1).".to_owned();
    }
    if !wanted() {
        return "Not in this run: a tone mapper chosen now takes effect at the next start (its shaders are read once, at start)."
            .to_owned();
    }
    let draws = DRAWS.load(Relaxed);
    let values = constants();
    let peak = f32::from_bits(values[Field::PeakNits as usize]);
    let mapper = [
        "the game's curve",
        "RenoDRT",
        "ACES",
        "DICE",
        "Reinhard",
        "RenoDX (RenoDRT)",
        "RenoDX (PsychoV-22)",
    ]
    .get(get(Field::ToneMapper).round() as usize)
    .copied()
    .unwrap_or("?");
    if get(Field::Flags) < 0.5 {
        return "Off: the game's own picture.".to_owned();
    }
    if draws == 0 {
        return format!("{mapper} to {peak:.0} nits, waiting for the game's HDR picture.");
    }
    format!("{mapper} to {peak:.0} nits, paper white {:.0}.", f32::from_bits(values[Field::GameNits as usize]))
}

/// One setting as it stands (the F10 menu); the peak 0 while it is the display's.
pub fn value(field: Field) -> f32 {
    start();
    if field == Field::PeakNits && !PEAK_GIVEN.load(Relaxed) {
        return 0.0;
    }
    get(field)
}

/// Draws of replacements given the constants, since the start (the log).
pub(crate) static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_dwords_in_the_shaders_order() {
        assert_eq!(Field::Flags as usize + 1, LAYER_CONSTANTS_DWORDS as usize);
        assert_eq!(Field::VignetteOverride as usize, 25);
        assert_eq!(Field::HeapViewSlot as usize, 3);
        assert_eq!(constants().len(), 16);
        assert_eq!(extended_constants().len(), 32);
        assert_eq!(tone_mapper_of("RenoDRT"), Some(1.0));
        assert_eq!(tone_mapper_of("renodx"), Some(5.0));
        assert_eq!(tone_mapper_of("psychov-22"), Some(6.0));
        assert_eq!(tone_mapper_of("off"), None);
        assert_eq!(constants()[Field::HeapViewSlot as usize], larp_shader::emit::heap_view_slot());
    }

    #[test]
    fn extended_renodx_fields_and_wider_clamps_round_trip() {
        ask(Field::WhiteClip as u8, Some(250.0));
        assert_eq!(f32::from_bits(extended_constants()[Field::WhiteClip as usize]), 250.0);
        ask(Field::WhiteClip as u8, Some(999.0));
        assert_eq!(value(Field::WhiteClip), 500.0);
        ask(Field::PeakNits as u8, Some(10_000.0));
        assert_eq!(value(Field::PeakNits), 10_000.0);
        ask(Field::GameNits as u8, Some(1000.0));
        assert_eq!(value(Field::GameNits), 1000.0);
        ask(Field::Exposure as u8, Some(8.0));
        assert_eq!(value(Field::Exposure), 8.0);
        ask(Field::Dither as u8, Some(3.5));
        assert_eq!(value(Field::Dither), 3.5);
        ask(Field::ToneMapper as u8, Some(6.0));
        assert_eq!(value(Field::ToneMapper), 6.0);
        for f in [
            Field::WhiteClip,
            Field::PeakNits,
            Field::GameNits,
            Field::Exposure,
            Field::Dither,
            Field::ToneMapper,
        ] {
            ask(f as u8, None);
        }
    }
}
