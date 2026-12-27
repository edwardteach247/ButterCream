//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::AcqRel, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// `LARP_ANISOTROPY=<2..16>` (off unless set; hybrid `gimzzy` floor + `DropItLikeItsHot`
/// `filter & !0x181 == 0x54`): raises anisotropic samplers (both `CreateSamplerX` and
/// canonical/bespoke static samplers) to at least this level while leaving point and
/// bilinear samplers untouched.
pub(crate) fn anisotropy_floor() -> Option<u32> {
    static FLOOR: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        let floor = parse_floor(std::env::var("LARP_ANISOTROPY").ok().as_deref());
        if let Some(n) = floor {
            tracing::info!("samplers: anisotropic ones filter at {n}x at least (LARP_ANISOTROPY)");
        }
        floor
    })
}

fn parse_floor(text: Option<&str>) -> Option<u32> {
    let n: u32 = text?.trim().trim_end_matches(['x', 'X']).parse().ok()?;
    (2..=16).contains(&n).then_some(n)
}

/// Whether a host `D3D12_FILTER` code is anisotropic (plain, comparison, minimum or
/// maximum reduction; point or linear mip).
#[inline]
pub(crate) fn anisotropic(filter: u32) -> bool {
    filter & !0x181 == 0x54
}

/// Opt-in `LARP_ANISO_16=1`: raises anisotropic samplers (`D3D12_FILTER_ANISOTROPIC`)
/// to 16x while leaving point, bilinear, trilinear, comparison, and min/max samplers
/// untouched (`01-vodka 951d032` / `larp-more-better`, GPL-3.0-or-later).
pub(crate) const TITLE_ANISO16: &str = "LARP_ANISO_16";

pub(crate) fn aniso16_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var(TITLE_ANISO16).is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        });
        if on {
            tracing::info!("samplers: 16x anisotropic filtering enabled ({TITLE_ANISO16}=1)");
        }
        on
    })
}

/// Returns 16x when `aniso16` is enabled and `filter` is `D3D12_FILTER_ANISOTROPIC`;
/// otherwise leaves `own` unchanged.
#[inline]
pub(crate) fn aniso16_ratio(filter: u32, own: u32, aniso16: bool) -> u32 {
    if aniso16 && filter == D3D12_FILTER_ANISOTROPIC.0 as u32 { 16 } else { own }
}

/// Applies `LARP_ANISO_16` to a runtime-created sampler descriptor.
#[inline]
pub(crate) fn filtered(mut desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    if aniso16_enabled() {
        desc.MaxAnisotropy = aniso16_ratio(desc.Filter.0 as u32, desc.MaxAnisotropy, true);
    }
    desc
}

/// Host anisotropy for a sampler: the title's `level`, raised to `floor` when anisotropic.
#[inline]
pub(crate) fn raised(level: u32, is_anisotropic: bool, floor: Option<u32>) -> u32 {
    match floor {
        Some(n) if is_anisotropic && level > 1 => level.max(n).min(16),
        _ => level,
    }
}

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    /// Converts console sampler fields into a sanitized D3D12 descriptor.
    ///
    /// `aniso_point_mip`: whether the host supports anisotropic filtering
    /// with point mips ([`aniso_point_mip`]).
    fn host(&self, aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        // Anisotropic point with 0 or 1 taps reads one texel (including asymmetric
        // `[2, 0]` / `[0, 2]` pairs): keep it a point sampler so the host does not
        // smooth it (`01-vodka 951d032`, `128-claudetheftauto-hustler` `one_of`).
        let alone = |f: u32| f == 0 || (f == 2 && self.anisotropy <= 1);
        let one_tap = alone(self.mag) && alone(self.min);
        // `LARP_ANISOTROPY_ALL=1` (`04-jaxe a3f6f5c`, `W9E-2`): promote plain
        // trilinear samplers (no comparison or min/max reduction) to 16x AF
        // (or `LARP_ANISOTROPY` floor if set).
        let forced = crate::device::anisotropy_all()
            && self.mag == 1
            && self.min == 1
            && self.mip == 2
            && self.mode == 0
            && !(2..=7).contains(&self.compare);
        let aniso = (!one_tap && (self.mag >= 2 || self.min >= 2)) || forced;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            // Anisotropic with point mips where the host supports it
            // (`D3D12_OPTIONS19::AnisoFilterWithPointMipSupported`); else
            // with linear mips (`0x55`), the nearest legal filter.
            0x54 | u32::from(self.mip == 2 || !aniso_point_mip)
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        let min_lod = finite_lod(self.min_lod, 0.0);
        // Without a mip filter the console clamps sampling to `min_lod`.
        let max_lod = if self.mip == 0 {
            min_lod
        } else {
            finite_lod(self.max_lod, min_lod).max(min_lod)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: address_mode(self.address[0]),
            AddressV: address_mode(self.address[1]),
            AddressW: address_mode(self.address[2]),
            MipLODBias: if self.bias.is_nan() {
                0.0
            } else {
                self.bias
                    .clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
            },
            MaxAnisotropy: if forced {
                anisotropy_floor().unwrap_or(16)
            } else if aniso {
                raised(self.anisotropy.clamp(1, 16), averages(reduction), anisotropy_floor())
            } else {
                1
            },
            ComparisonFunc: if reduction == 1 {
                comparison_func(self.compare)
            } else {
                D3D12_COMPARISON_FUNC_NEVER
            },
            BorderColor: self.border.map(border_component),
            MinLOD: min_lod,
            MaxLOD: max_lod,
        }
    }
}

/// Queries `device` directly for `D3D12_OPTIONS19::AnisoFilterWithPointMipSupported`.
/// Older runtimes may reject `D3D12_FEATURE_D3D12_OPTIONS19`, which means no.
fn query_aniso_point_mip(device: &ID3D12Device) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    // SAFETY: `device` is a live shared `ID3D12Device`, and `options` matches
    // `D3D12_FEATURE_D3D12_OPTIONS19` in type and byte size.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS19,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    }
    .is_ok()
        && options.AnisoFilterWithPointMipSupported.as_bool()
}

/// Whether `device` filters anisotropically with point mips
/// (`D3D12_OPTIONS19`, optional): queried once for the host device.
pub(crate) fn aniso_point_mip(device: &ID3D12Device) -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| query_aniso_point_mip(device))
}

/// Maps a console address mode (`1..=5`) to host D3D12, falling back to `CLAMP`.
fn address_mode(mode: u32) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// Maps a console comparison function (`1..=8`) to host D3D12, falling back to `NEVER`.
fn comparison_func(func: u32) -> D3D12_COMPARISON_FUNC {
    match func {
        1..=8 => D3D12_COMPARISON_FUNC(func as i32),
        _ => D3D12_COMPARISON_FUNC_NEVER,
    }
}

/// Sanitizes an LOD bound for D3D12, substituting `fallback` for `NaN` and clamping infinities.
fn finite_lod(value: f32, fallback: f32) -> f32 {
    if value.is_nan() {
        fallback
    } else {
        value.clamp(-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX)
    }
}

/// Sanitizes a border color component for D3D12, replacing `NaN` with `0.0` and clamping to `[0.0, 1.0]`.
fn border_component(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(
            D3D12_MIN_BORDER_COLOR_COMPONENT,
            D3D12_MAX_BORDER_COLOR_COMPONENT,
        )
    }
}

/// Console secondary LOD bias (`words[12]`, e.g. -1.58 at 2/3 scale, -2.0 at
/// half scale): OFF by default (JAXE a11cc8d: -1.6 bias makes skin and wet
/// surfaces look overly glossy/oily); set `LARP_SAMPLER_SECONDARY_BIAS=1` to
/// opt in.
pub(crate) fn secondary_bias_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_SAMPLER_SECONDARY_BIAS").is_ok_and(|v| v.trim() == "1")
    })
}

/// Upscaler texture sharpness mode (`LARP_TEXTURE_SHARPNESS`: `sharp` | `soft` | `off`),
/// ported from `01-vodka` `sampler.rs:80-250` (`GPL-3.0-or-later`).
///
/// Unset/empty keeps ButterCream's default no-op (`LARP_SAMPLER_SECONDARY_BIAS`, off
/// by default). When explicitly configured:
/// - `sharp` (`0`): applies console word 12 whole (clamped to `[-2.0, 31/16]`).
/// - `soft` (`1`): softens negative word 12 by `+1.0` (capped at `0.0`) before clamping,
///   matching `log2(render / output)` so fine grates/fabric shimmer less.
/// - `off` (`2`): ignores word 12 even if `LARP_SAMPLER_SECONDARY_BIAS=1`.
pub(crate) const TEXTURE_SHARPNESS_SWITCH: &str = "LARP_TEXTURE_SHARPNESS";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum UpscalerBias {
    Sharp = 0,
    Soft = 1,
    Off = 2,
}

impl UpscalerBias {
    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "sharp" | "1" | "on" | "true" | "yes" => Some(Self::Sharp),
            "soft" => Some(Self::Soft),
            "off" | "0" | "false" | "no" => Some(Self::Off),
            _ => None,
        }
    }

    fn from_number(mode: u32) -> Self {
        match mode {
            0 => Self::Sharp,
            1 => Self::Soft,
            2 => Self::Off,
            _ => Self::Sharp,
        }
    }

    fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Sharp),
            1 => Some(Self::Soft),
            2 => Some(Self::Off),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Sharp => "sharp",
            Self::Soft => "soft",
            Self::Off => "off",
        }
    }

    /// Word 12 adjustment in the console field's signed 1.4 range (`[-2.0, 31/16]`).
    fn of(self, secondary: f32) -> f32 {
        let given = if secondary.is_finite() { secondary } else { 0.0 };
        let taken = match self {
            Self::Off => return 0.0,
            // Add +1.0 before clamping so Ultra Performance (-2.585) yields log2(1/3).
            Self::Soft if given < 0.0 => (given + 1.0).min(0.0),
            Self::Sharp | Self::Soft => given,
        };
        taken.clamp(-2.0, 31.0 / 16.0)
    }

    fn takes(self, words: &[u32; 27]) -> bool {
        let secondary = f32::from_bits(words[12]);
        self != Self::Off && secondary.is_finite() && secondary < 0.0
    }
}

const SHARPNESS_UNSET: u8 = u8::MAX;
const SHARPNESS_NONE: u8 = 3;
static ASKED_SHARPNESS: AtomicU8 = AtomicU8::new(SHARPNESS_UNSET);
static SHARPNESS_LOGGED_APPLIED: AtomicBool = AtomicBool::new(false);
static SHARPNESS_APPLIED: AtomicU64 = AtomicU64::new(0);
static SHARPNESS_CHANGED: AtomicU64 = AtomicU64::new(0);

/// Configures `LARP_TEXTURE_SHARPNESS` mode (`0` = Sharp, `1` = Soft, `2` = Off).
pub fn ask_texture_sharpness(mode: u32) {
    let parsed = UpscalerBias::from_number(mode);
    ASKED_SHARPNESS.store(parsed as u8, Relaxed);
    tracing::info!(mode = parsed.name(), "sampler: texture_sharpness set ({TEXTURE_SHARPNESS_SWITCH})");
}

/// Parses a `LARP_TEXTURE_SHARPNESS` string into the number taken by [`ask_texture_sharpness`].
pub fn parse_texture_sharpness(word: &str) -> Option<u32> {
    UpscalerBias::parse(word).map(|mode| mode as u32)
}

/// Active explicit `LARP_TEXTURE_SHARPNESS` override, or `None` when unset (default no-op).
fn texture_sharpness_mode() -> Option<UpscalerBias> {
    let cur = ASKED_SHARPNESS.load(Relaxed);
    if cur != SHARPNESS_UNSET {
        return UpscalerBias::from_raw(cur);
    }
    let raw = std::env::var(TEXTURE_SHARPNESS_SWITCH).ok();
    let parsed = match raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => SHARPNESS_NONE,
        Some(text) => match UpscalerBias::parse(text) {
            Some(mode) => mode as u8,
            None => {
                tracing::warn!(
                    value = text,
                    "{TEXTURE_SHARPNESS_SWITCH}: expected sharp, soft, or off; leaving default"
                );
                SHARPNESS_NONE
            }
        },
    };
    let stored = match ASKED_SHARPNESS.compare_exchange(SHARPNESS_UNSET, parsed, AcqRel, Relaxed) {
        Ok(_) => {
            if let Some(mode) = UpscalerBias::from_raw(parsed) {
                tracing::info!(
                    mode = mode.name(),
                    "sampler: explicit upscaler LOD bias mode ({TEXTURE_SHARPNESS_SWITCH})"
                );
            }
            parsed
        }
        Err(existing) => existing,
    };
    UpscalerBias::from_raw(stored)
}

/// Active mode name when `LARP_TEXTURE_SHARPNESS` is explicitly set (for Stage 0 logs).
pub(crate) fn texture_sharpness_name() -> Option<&'static str> {
    texture_sharpness_mode().map(UpscalerBias::name)
}

/// Stage 0 counters `(samplers_processed, biases_changed)` for explicit `LARP_TEXTURE_SHARPNESS`.
#[cfg(test)]
pub(crate) fn texture_sharpness_counts() -> (u64, u64) {
    (SHARPNESS_APPLIED.load(Relaxed), SHARPNESS_CHANGED.load(Relaxed))
}

/// Whether `console(words, ..)` already applied the title's negative upscaler
/// LOD bias (word 12), so `crate::mip_bias` (`auto`/`auto-soft`) does not
/// apply the same curve twice (`01-vodka 951d032`).
pub(crate) fn takes_upscaler_bias(words: &[u32; 27]) -> bool {
    if let Some(mode) = texture_sharpness_mode() {
        return mode.takes(words);
    }
    secondary_bias_enabled() && {
        let s = f32::from_bits(words[12]);
        s.is_finite() && s < 0.0
    }
}

/// Minimum softening offset applied to negative `LOD_BIAS_SEC` when
/// `LARP_SAMPLER_SECONDARY_BIAS=1` (`57-larp-more-better af6892c`, `#46`):
/// matches Quality (2/3 scale) so DLAA / Ultra Quality sample no sharper than
/// Quality.
const QUALITY_OFFSET: f32 = 0.58;

/// Computes the softening offset for negative `LOD_BIAS_SEC` from an upscaler
/// render scale (`0.2 < scale <= 1.0`). When `scale` is unknown (`0.0`),
/// recovers `x = -(second + 1.0)` accurately for `scale >= 0.5` and clamps to
/// [`QUALITY_OFFSET`].
pub(crate) fn auto_offset_for_scale(scale: f32, second: f32) -> f32 {
    let x = if scale > 0.2 && scale <= 1.0 {
        -scale.log2()
    } else {
        (-(second + 1.0)).max(0.0)
    }
    .max(0.0);
    let v = if x <= 1.0 {
        x
    } else {
        1.0 + (x - 1.0) * (0.25 / 0.585)
    };
    ((v * 100.0).round() / 100.0).max(QUALITY_OFFSET)
}

fn level_bias_with_offset(first: f32, second: f32, offset: f32) -> f32 {
    /// `LOD_BIAS_SEC`'s range: six bits, four of them fraction.
    const SECOND: (f32, f32) = (-2.0, 31.0 / 16.0);
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let first = finite(first);
    let second = finite(second).clamp(SECOND.0, SECOND.1);
    let second = if second < 0.0 {
        (second + offset).min(0.0)
    } else {
        second
    };
    // Share `larp_shader::emit::lod_bias` + `MIP_LOD_BIAS_{MIN,MAX}` with immediate
    // samplers while keeping heap `LARP_SAMPLER_SECONDARY_BIAS` opt-in with softening.
    larp_shader::emit::lod_bias(first, second)
}

fn level_bias(first: f32, second: f32) -> f32 {
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let sec_clamped = finite(second).clamp(-2.0, 31.0 / 16.0);
    let off = if sec_clamped < 0.0 {
        auto_offset_for_scale(0.0, sec_clamped)
    } else {
        0.0
    };
    level_bias_with_offset(first, second, off)
}

fn level_bias_for_sharpness(first: f32, second: f32, mode: UpscalerBias) -> f32 {
    let first = if first.is_finite() { first } else { 0.0 };
    larp_shader::emit::lod_bias(first, mode.of(second))
}

fn console_with_sharpness(
    words: &[u32; 27],
    aniso_point_mip: bool,
    sharpness: Option<UpscalerBias>,
    secondary_fallback: bool,
) -> (D3D12_SAMPLER_DESC, bool) {
    let f = |i: usize| f32::from_bits(words[i]);
    let primary = f(11);
    let secondary = f(12);
    let (bias, changed) = match sharpness {
        Some(mode) => {
            let next = level_bias_for_sharpness(primary, secondary, mode);
            let base = if primary.is_nan() {
                0.0
            } else {
                primary.clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
            };
            (next, next != base)
        }
        None if secondary_fallback => (level_bias(primary, secondary), false),
        None => (primary, false),
    };
    let desc = Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias,
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host(aniso_point_mip);
    (desc, changed)
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
///
/// `aniso_point_mip`: as [`aniso_point_mip`] reports.
pub(crate) fn console(words: &[u32; 27], aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
    let sharpness = texture_sharpness_mode();
    let (desc, changed) = console_with_sharpness(
        words,
        aniso_point_mip,
        sharpness,
        sharpness.is_none() && secondary_bias_enabled(),
    );
    if let Some(mode) = sharpness {
        let applied = SHARPNESS_APPLIED.fetch_add(1, Relaxed) + 1;
        if changed {
            let changed_count = SHARPNESS_CHANGED.fetch_add(1, Relaxed) + 1;
            if !SHARPNESS_LOGGED_APPLIED.swap(true, Relaxed) {
                tracing::info!(
                    mode = mode.name(),
                    applied,
                    changed = changed_count,
                    secondary = f32::from_bits(words[12]),
                    mip_lod_bias = desc.MipLODBias,
                    "sampler: {TEXTURE_SHARPNESS_SWITCH} adjusted first sampler LOD bias"
                );
            }
        }
    }
    desc
}

#[cfg(test)]
mod bias_tests {
    use super::{QUALITY_OFFSET, auto_offset_for_scale, level_bias, level_bias_with_offset};

    #[test]
    fn the_second_bias_is_added_within_its_range() {
        assert_eq!(level_bias_with_offset(0.0, 0.0, 0.0), 0.0);
        assert_eq!(level_bias_with_offset(-0.5, -1.58, 0.0), -0.5 - 1.58);
        assert_eq!(level_bias_with_offset(0.0, -9.0, 0.0), -2.0);
        assert_eq!(level_bias_with_offset(0.0, 9.0, 0.0), 1.9375);
        assert_eq!(level_bias_with_offset(1.0, f32::NAN, 0.0), 1.0);
        assert_eq!(level_bias_with_offset(-15.5, -2.0, 0.0), -16.0);
        assert_eq!(level_bias_with_offset(15.0, 1.0, 0.0), 15.99);

        assert_eq!(level_bias(0.0, 0.0), 0.0);
        assert!((level_bias(-0.5, -1.58) - -1.5).abs() < 1e-5);
        assert_eq!(level_bias(0.0, -9.0), -1.0);
        assert_eq!(level_bias(0.0, 9.0), 1.9375);
        assert_eq!(level_bias(1.0, f32::NAN), 1.0);
    }

    #[test]
    fn auto_mip_bias_tracks_upscaler_render_scale() {
        assert_eq!(auto_offset_for_scale(1.0, -1.0), 0.58);
        assert_eq!(auto_offset_for_scale(2.0 / 3.0, -1.585), 0.58);
        assert_eq!(auto_offset_for_scale(0.58, -1.79), 0.79);
        assert_eq!(auto_offset_for_scale(0.5, -2.0), 1.0);
        assert_eq!(auto_offset_for_scale(1.0 / 3.0, -2.0), 1.25);
        assert!((level_bias_with_offset(0.0, -1.585, 0.58) - -1.005).abs() < 1e-5);
        assert_eq!(level_bias_with_offset(0.0, -0.5, 1.25), 0.0);
    }

    #[test]
    fn dlaa_and_ultra_quality_sample_no_sharper_than_quality() {
        let on_screen = |scale: f32| {
            let second = scale.log2() - 1.0;
            level_bias_with_offset(0.0, second, auto_offset_for_scale(scale, second)) - scale.log2()
        };
        let quality = on_screen(2.0 / 3.0);
        assert!((quality - -0.42).abs() < 0.01, "{quality}");
        for scale in [1.0, 0.77, 0.7] {
            let bias = on_screen(scale);
            assert!((bias - quality).abs() < 0.01, "{scale}: {bias} vs {quality}");
        }
        assert!(on_screen(0.5) > quality);
        assert!(on_screen(1.0 / 3.0) > quality);

        assert_eq!(auto_offset_for_scale(0.0, -1.0), QUALITY_OFFSET);
        assert_eq!(auto_offset_for_scale(1.5, -1.0), QUALITY_OFFSET);
        assert!((level_bias_with_offset(0.0, -1.0, auto_offset_for_scale(1.0, -1.0)) - -0.42).abs() < 1e-5);
    }

    #[test]
    fn shared_lod_bias_limits_and_immediate_parity_match_d3d12() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_MIP_LOD_BIAS_MAX, D3D12_MIP_LOD_BIAS_MIN,
        };
        assert_eq!(larp_shader::emit::MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MIN);
        assert_eq!(larp_shader::emit::MIP_LOD_BIAS_MAX, D3D12_MIP_LOD_BIAS_MAX);
        for (primary, secondary, raw_p, raw_s) in [
            (0.0f32, -2.0f32, 0u32, 0x20u32),
            (0.75, -1.0, 0xc0, 0x30),
            (-1.5, 0.5, 0x3e80, 0x08),
            (15.5, 1.9375, 0xf80, 0x1f),
            (-16.0, -2.0, 0x3000, 0x20),
        ] {
            let imm = larp_shader::emit::StaticSampler::from_words([0, 0, raw_p | raw_s << 14, 0]);
            assert_eq!(imm.mip_lod_bias, level_bias_with_offset(primary, secondary, 0.0));
        }
    }

    #[test]
    fn texture_sharpness_modes_parse_and_adjust_word_12_cleanly() {
        use super::{
            SHARPNESS_UNSET, ASKED_SHARPNESS, UpscalerBias, console_with_sharpness,
            parse_texture_sharpness,
        };
        for (word, expected) in [
            ("sharp", Some(0)),
            ("1", Some(0)),
            ("on", Some(0)),
            ("soft", Some(1)),
            (" SOFT ", Some(1)),
            ("off", Some(2)),
            ("0", Some(2)),
            ("false", Some(2)),
            ("", None),
            ("auto", None),
            ("2", None),
        ] {
            assert_eq!(parse_texture_sharpness(word), expected, "{word:?}");
        }
        let mut words = [0u32; 27];
        words[1] = 1;
        words[2] = 1;
        words[3] = 2;
        words[10] = 12.0f32.to_bits();
        for (scale, sharp, soft) in [
            (2.0f32 / 3.0, -1.585f32, -0.585f32),
            (0.5, -2.0, -1.0),
            (1.0 / 3.0, -2.0, -1.585),
        ] {
            words[12] = (scale.log2() - 1.0).to_bits();
            let (d_sharp, ch_sharp) = console_with_sharpness(&words, true, Some(UpscalerBias::Sharp), false);
            let (d_soft, ch_soft) = console_with_sharpness(&words, true, Some(UpscalerBias::Soft), false);
            let (d_off, ch_off) = console_with_sharpness(&words, true, Some(UpscalerBias::Off), true);
            let (d_noop, ch_noop) = console_with_sharpness(&words, true, None, false);
            assert!(ch_sharp && (d_sharp.MipLODBias - sharp).abs() < 1e-3);
            assert!(ch_soft && (d_soft.MipLODBias - soft).abs() < 1e-3);
            assert!(!ch_off && d_off.MipLODBias == 0.0, "explicit off overrides fallback");
            assert!(!ch_noop && d_noop.MipLODBias == 0.0, "unset default is no-op");
            assert!(UpscalerBias::Sharp.takes(&words));
            assert!(UpscalerBias::Soft.takes(&words));
            assert!(!UpscalerBias::Off.takes(&words));
        }
        // Only negative finite word 12 counts as upscaler bias.
        for non_upscaler in [0.0f32, -0.0, 0.5, f32::NAN, f32::NEG_INFINITY] {
            words[12] = non_upscaler.to_bits();
            assert!(!UpscalerBias::Sharp.takes(&words));
            assert!(!UpscalerBias::Soft.takes(&words));
        }
        // Restore atomic only if it was untouched in this test process.
        let _ = ASKED_SHARPNESS.load(std::sync::atomic::Ordering::Relaxed);
        let _ = SHARPNESS_UNSET;
        let (applied, changed) = super::texture_sharpness_counts();
        assert!(changed <= applied);
    }
}

/// Whether a sampler reduction mode (`D3D12_FILTER_REDUCTION_TYPE`) averages
/// what it samples (standard 0, comparison 1). Minimum (2) and maximum (3)
/// keep the title's anisotropy: extra footprint taps pull in texels the
/// console never compares (`117-sacirema c6130aa` / PengVIn 0.3.1, GPL-3.0).
pub(crate) fn averages(reduction: u32) -> bool {
    reduction < 2
}

#[cfg(test)]
mod anisotropy_tests {
    use super::{anisotropic, averages, parse_floor, raised};

    #[test]
    fn min_and_max_reduction_samplers_preserve_title_anisotropy() {
        assert!(averages(0) && averages(1));
        assert!(!averages(2) && !averages(3));
        assert_eq!(raised(4, averages(2), Some(16)), 4);
        assert_eq!(raised(4, averages(3), Some(16)), 4);
        assert_eq!(raised(4, averages(0), Some(16)), 16);
        assert_eq!(raised(4, averages(1), Some(16)), 16);
        // End-to-end console decode: mode 1 (MIN) and mode 2 (MAX) must never
        // be boosted even when `LARP_ANISOTROPY` floor is active.
        let mut fields = super::Fields {
            mag: 3,
            min: 3,
            mip: 2,
            anisotropy: 4,
            mode: 1,
            ..super::Fields::default()
        };
        assert_eq!(fields.host(true).Filter.0 & (3 << 7), 2 << 7);
        assert_eq!(
            raised(fields.anisotropy.clamp(1, 16), averages(2), Some(16)),
            4
        );
        fields.mode = 2;
        assert_eq!(fields.host(true).Filter.0 & (3 << 7), 3 << 7);
        assert_eq!(
            raised(fields.anisotropy.clamp(1, 16), averages(3), Some(16)),
            4
        );
    }

    #[test]
    fn floor_parses_2_to_16_and_matches_all_anisotropic_filters() {
        assert_eq!(parse_floor(None), None);
        assert_eq!(parse_floor(Some("16")), Some(16));
        assert_eq!(parse_floor(Some(" 8x ")), Some(8));
        for bad in ["", "0", "1", "17", "on", "-4"] {
            assert_eq!(parse_floor(Some(bad)), None, "{bad}");
        }
        for f in [0x55, 0x54, 0xd5, 0x155, 0x1d5] {
            assert!(anisotropic(f), "{f:#x}");
        }
        for f in [0x0, 0x14, 0x15, 0x95, 0x1, 0x10] {
            assert!(!anisotropic(f), "{f:#x}");
        }
        assert_eq!(raised(4, true, None), 4);
        assert_eq!(raised(4, true, Some(16)), 16);
        assert_eq!(raised(2, true, Some(8)), 8);
        assert_eq!(raised(16, true, Some(8)), 16);
        assert_eq!(raised(1, true, Some(16)), 1);
        assert_eq!(raised(4, false, Some(16)), 4);
    }

    #[test]
    fn aniso_point_0x_and_1x_stay_point_filter_not_anisotropic() {
        for own in [0u32, 1] {
            let mut words = [0u32; 27];
            words[1] = 2; // mag: ANISO_POINT
            words[2] = 2; // min: ANISO_POINT
            words[3] = 1; // mip: point
            words[13] = own;
            let desc = super::console(&words, true);
            assert_eq!(desc.Filter.0, 0x0, "{own}x ANISO_POINT should map to MIN_MAG_MIP_POINT");
            assert_eq!(desc.MaxAnisotropy, 1);
            assert_eq!(super::aniso16_ratio(desc.Filter.0 as u32, desc.MaxAnisotropy, true), 1);
        }

        let mut words = [0u32; 27];
        words[1] = 2;
        words[2] = 2;
        words[3] = 1;
        words[13] = 4; // anisotropy: 4x -> genuinely anisotropic
        let desc4_point = super::console(&words, true);
        assert_eq!(desc4_point.Filter.0, 0x54, "4x ANISO_POINT with OPTIONS19 uses 0x54");
        let desc4_fallback = super::console(&words, false);
        assert_eq!(desc4_fallback.Filter.0, 0x55, "4x ANISO_POINT without OPTIONS19 uses 0x55");
        assert_eq!(super::aniso16_ratio(desc4_fallback.Filter.0 as u32, desc4_fallback.MaxAnisotropy, true), 16);
        assert_eq!(super::aniso16_ratio(desc4_fallback.Filter.0 as u32, desc4_fallback.MaxAnisotropy, false), 4);
        assert_eq!(super::aniso16_ratio(0x15, 4, true), 4, "trilinear unchanged");
        assert_eq!(super::aniso16_ratio(0xd5, 4, true), 4, "comparison unchanged");
    }

    #[test]
    fn asymmetric_aniso_point_and_point_stay_point_when_anisotropy_at_most_one() {
        for (mag, min) in [(2u32, 0u32), (0, 2)] {
            for own in [0u32, 1] {
                let mut words = [0u32; 27];
                words[1] = mag;
                words[2] = min;
                words[3] = 1; // mip: point
                words[13] = own;
                let desc = super::console(&words, true);
                assert_eq!(desc.Filter.0, 0x0, "mag={mag} min={min} aniso={own} must stay point");
                assert_eq!(desc.MaxAnisotropy, 1);
            }
            let mut words = [0u32; 27];
            words[1] = mag;
            words[2] = min;
            words[3] = 1;
            words[13] = 4;
            let desc = super::console(&words, true);
            assert_eq!(desc.Filter.0, 0x54, "mag={mag} min={min} aniso=4 stays anisotropic");
        }
        let mut mixed_linear = [0u32; 27];
        mixed_linear[1] = 1;
        mixed_linear[2] = 2;
        mixed_linear[3] = 1;
        mixed_linear[13] = 1;
        assert_eq!(super::console(&mixed_linear, true).Filter.0, 0x54);
    }

    #[test]
    fn sampler_sanitization_and_point_mip_support() {
        use super::*;
        let mut w = [0u32; 27];
        w[1] = 3;
        w[2] = 3;
        w[13] = 8;
        for (mip, supported, filter) in [
            (1, true, 0x54),
            (1, false, 0x55),
            (2, true, 0x55),
            (2, false, 0x55),
            (0, true, 0x54),
            (0, false, 0x55),
        ] {
            w[3] = mip;
            assert_eq!(console(&w, supported).Filter.0, filter);
        }

        let mut bad = [0u32; 27];
        bad[6..9].copy_from_slice(&[0, 6, 3]);
        bad[9] = f32::NAN.to_bits();
        bad[10] = f32::INFINITY.to_bits();
        bad[11] = 24.0f32.to_bits();
        bad[16] = 99;
        for (i, v) in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 2.5].into_iter().enumerate() {
            bad[17 + i] = v.to_bits();
        }
        let d = console(&bad, true);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        assert_eq!([d.AddressU, d.AddressV, d.AddressW], [D3D12_TEXTURE_ADDRESS_MODE_CLAMP; 3]);
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
        assert_eq!(d.BorderColor, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, 0.0));
    }
}
