//! `LARP_MIP_BIAS`: an opt-in texture LOD bias added to the samplers the title
//! makes (`CreateSampler` and `CreateSamplerX`), off by default. Unset or
//! empty: the title's own bias, the descriptor untouched.
//!
//! - `auto`: NVIDIA's advice for DLSS (Programming Guide 3.5, `DlssMipLevelBias
//!   = NativeBias + log2(render width / display width) - 1.0`): the title's
//!   bias plus `log2(ratio) - 1`, only while an upscaler (DLSS/FSR) is active
//!   (else nothing). At 720 to 1080, 1440, 2160: -1.585, -2.0, -2.585.
//! - `auto-soft`: `log2(ratio)` only (the guide's bound when `auto` flickers;
//!   Intel's XeSS / AMD FSR formula): -0.585, -1.0, -1.585.
//! - a number (`-1.5`, `0.5`): that offset.
//!
//! The offset is added to the title's incoming `desc.MipLODBias` (so it stacks
//! on top of any in-game `manual_mip_bias` or title upscaler bias already
//! written into the descriptor) and the sum is clamped to the D3D12 range.
//! Kept as the title made them: comparison samplers, minimum and maximum
//! reduction samplers, samplers whose LOD range is flat (no mip filter, or
//! `min_lod >= max_lod`), and point samplers (point minification and
//! magnification, not anisotropic).
//!
//! Timing: `auto` and `auto-soft` read the active render/display ratio at the
//! moment `host::make` builds the sampler (`dlss::resetting` / `dlss::dispatch`
//! populate the ratio). Samplers created before the first upscaler reset or
//! dispatch receive offset `0.0` until recreated; static samplers in root
//! signatures are not touched. One INFO line logs the mode; once, after 30 s
//! or 256 samplers, a second logs the histogram of incoming title biases and
//! changed/kept counts, after which the enabled path is lock-free.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The environment variable name.
pub(crate) const SWITCH: &str = "LARP_MIP_BIAS";
/// Opt-out env var restoring Series S negative (`<= -1.0`) mip bias while an
/// upscaler (DLSS/FSR/XeSS) is active (`W20A-14`). Default off (suppressed).
pub(crate) const SERIES_S_UPSCALER_SWITCH: &str = "LARP_SERIES_S_MIP_BIAS_UPSCALER";

/// Stage 0 counter: Series S negative mip biases suppressed while an upscaler was active.
static SERIES_S_SUPPRESSED: AtomicU64 = AtomicU64::new(0);

fn allow_series_s_mip_bias_with_upscaler() -> bool {
    static ALLOW: OnceLock<bool> = OnceLock::new();
    *ALLOW.get_or_init(|| {
        std::env::var(SERIES_S_UPSCALER_SWITCH).ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        })
    })
}

/// Suppresses Series S's aggressive negative mip bias (`<= -1.0`, typically `-1.5`)
/// while an upscaler is active (`W20A-14`), unless `LARP_SERIES_S_MIP_BIAS_UPSCALER=1`.
fn suppress_series_s_upscaler_bias(
    mut desc: D3D12_SAMPLER_DESC,
    ratio: Option<f32>,
    allow_series_s_bias: bool,
) -> (D3D12_SAMPLER_DESC, bool) {
    if allow_series_s_bias || ratio.is_none() || !desc.MipLODBias.is_finite() || desc.MipLODBias > -1.0 {
        return (desc, false);
    }
    let filter = desc.Filter.0;
    let reduction = (filter >> 7) & 3;
    if reduction != 0
        || desc.ComparisonFunc != D3D12_COMPARISON_FUNC_NEVER
        || desc.MinLOD >= desc.MaxLOD
        || desc.MaxLOD <= 1.0
        || desc.AddressU != D3D12_TEXTURE_ADDRESS_MODE_WRAP
        || desc.AddressV != D3D12_TEXTURE_ADDRESS_MODE_WRAP
        || (filter & 0x40 == 0 && filter & 0x14 == 0)
    {
        return (desc, false);
    }
    desc.MipLODBias = 0.0;
    (desc, true)
}

/// Samplers seen after which the summary is logged (or [`SUMMARY_AFTER`]).
const SUMMARY_SAMPLERS: u64 = 256;
const SUMMARY_AFTER: Duration = Duration::from_secs(30);
/// The most an offset can be (the D3D12 range's size).
const MAX_OFFSET: f32 = 16.0;

/// The scene's width over the display's width while DLSS/FSR is active, as f32
/// bits (`0`: upscaler off or unknown). Updated by `crate::dlss` via [`set_scale`].
static RENDER_RATIO: AtomicU32 = AtomicU32::new(0);
/// Set once the one-time histogram summary has been logged so steady-state
/// sampler creation never touches the stats mutex.
static SUMMARISED: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Off,
    Auto,
    AutoSoft,
    Offset(f32),
}

/// The mode a value names; anything unreadable is off.
pub(crate) fn parse(value: &str) -> Mode {
    let value = value.trim();
    if value.eq_ignore_ascii_case("auto") {
        return Mode::Auto;
    }
    if value.eq_ignore_ascii_case("auto-soft") {
        return Mode::AutoSoft;
    }
    match value.parse::<f32>() {
        Ok(v) if v.is_finite() => Mode::Offset(v.clamp(-MAX_OFFSET, MAX_OFFSET)),
        _ => Mode::Off,
    }
}

/// The mode configured by `LARP_MIP_BIAS` at startup.
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| std::env::var(SWITCH).map_or(Mode::Off, |v| parse(&v)))
}

/// Updates the render-to-display width ratio used by `LARP_MIP_BIAS=auto`
/// and `auto-soft`. Pass `Some(render_width / display_width)` while an
/// upscaler is active, or `None` when off.
pub(crate) fn set_scale(ratio: Option<f32>) {
    let bits = ratio.filter(|r| r.is_finite() && *r > 0.0).map_or(0, f32::to_bits);
    RENDER_RATIO.store(bits, Relaxed);
}

fn render_ratio() -> Option<f32> {
    let bits = RENDER_RATIO.load(Relaxed);
    (bits != 0).then(|| f32::from_bits(bits))
}

fn describe(mode: Mode) -> String {
    match mode {
        Mode::Off => "off, the title's own bias".into(),
        Mode::Auto => "auto, log2(render/display) - 1 (eased to -0.25 above 0.85 ratio) with upscaler on, else 0".into(),
        Mode::AutoSoft => "auto-soft, log2(render/display) with upscaler on, else 0".into(),
        Mode::Offset(v) => format!("offset {v:+.3}"),
    }
}

/// The offset to add for `mode`, given the scene's width over the display's
/// (`None`: upscaler off). Always finite.
///
/// For `Mode::Auto`, high render ratios (`> 0.85`, near-native / DLAA / ultrawide)
/// smoothly ease the extra `-1.0` DLSS shift toward `-0.25` (`41-allan ef5385f` /
/// LMB #46) so native textures stay sharp without fine-pattern moiré shimmer.
pub(crate) fn offset(mode: Mode, ratio: Option<f32>) -> f32 {
    let log = |ratio: Option<f32>| ratio.filter(|r| r.is_finite() && *r > 0.0).map(f32::log2);
    let v = match mode {
        Mode::Off => 0.0,
        Mode::Auto => ratio.filter(|r| r.is_finite() && *r > 0.0).map_or(0.0, |r| {
            let extra = if r > 0.85 {
                let t = ((r - 0.85) / 0.15).clamp(0.0, 1.0);
                1.0 - 0.75 * t
            } else {
                1.0
            };
            r.log2() - extra
        }),
        Mode::AutoSoft => log(ratio).map_or(0.0, |l| l.clamp(-1.0, 0.0)),
        Mode::Offset(v) => v,
    };
    if v.is_finite() {
        v.clamp(-MAX_OFFSET, MAX_OFFSET)
    } else {
        0.0
    }
}

/// [`offset`] for one sampler. `biased`: the sampler already carries the
/// title's negative upscaler bias (`sampler::takes_upscaler_bias`), which
/// `auto` and `auto-soft` would otherwise add a second time (`01-vodka 951d032`).
fn offset_beside(mode: Mode, ratio: Option<f32>, biased: bool) -> f32 {
    match mode {
        Mode::Auto | Mode::AutoSoft if biased => 0.0,
        _ => offset(mode, ratio),
    }
}

/// What became of one sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Changed,
    /// The offset was 0 or the sum clamped back to the same bias.
    Same,
    Comparison,
    Reduction,
    FlatLod,
    SingleMip,
    NonWrap,
    Point,
}

/// `desc` with `offset` added to its bias, or as it was when it is one of the
/// kinds kept. Restricts negative mip bias to wrapping (`WRAP` U/V) multi-mip
/// (`MaxLOD > 1.0`) world samplers (`07-oceandrive 8fd64ecc`, prevents DLSS
/// squares on `CLAMP` LUT/post-process samplers).
fn apply(mut desc: D3D12_SAMPLER_DESC, offset: f32) -> (D3D12_SAMPLER_DESC, Verdict) {
    let filter = desc.Filter.0;
    let reduction = (filter >> 7) & 3;
    let verdict = if reduction == 1 || desc.ComparisonFunc != D3D12_COMPARISON_FUNC_NEVER {
        Verdict::Comparison
    } else if reduction != 0 {
        Verdict::Reduction
    } else if desc.MinLOD >= desc.MaxLOD {
        Verdict::FlatLod
    } else if desc.MaxLOD <= 1.0 {
        Verdict::SingleMip
    } else if desc.AddressU != D3D12_TEXTURE_ADDRESS_MODE_WRAP
        || desc.AddressV != D3D12_TEXTURE_ADDRESS_MODE_WRAP
    {
        Verdict::NonWrap
    } else if filter & 0x40 == 0 && filter & 0x14 == 0 {
        Verdict::Point
    } else if offset == 0.0 {
        Verdict::Same
    } else {
        let bias = if desc.MipLODBias.is_nan() { 0.0 } else { desc.MipLODBias };
        let new = (bias + offset).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
        if new == desc.MipLODBias {
            Verdict::Same
        } else {
            desc.MipLODBias = new;
            Verdict::Changed
        }
    };
    (desc, verdict)
}

/// Bucket edges of the title's own biases (upper bounds, the last open).
const EDGES: [f32; 6] = [-1.0, -0.5, -0.01, 0.01, 0.5, 1.0];
const LABELS: [&str; 7] = ["<-1", "-1..-0.5", "-0.5..0", "0", "0..0.5", "0.5..1", ">1"];

#[derive(Default)]
struct Stats {
    first: Option<Instant>,
    announced: bool,
    summarised: bool,
    total: u64,
    buckets: [u64; 7],
    changed: u64,
    same: u64,
    kept: [u64; 6],
}

impl Stats {
    fn add(&mut self, own: f32, verdict: Verdict) {
        self.total += 1;
        let own = if own.is_nan() { 0.0 } else { own };
        self.buckets[EDGES.iter().position(|&e| own < e).unwrap_or(EDGES.len())] += 1;
        match verdict {
            Verdict::Changed => self.changed += 1,
            Verdict::Same => self.same += 1,
            Verdict::Comparison => self.kept[0] += 1,
            Verdict::Reduction => self.kept[1] += 1,
            Verdict::FlatLod => self.kept[2] += 1,
            Verdict::Point => self.kept[3] += 1,
            Verdict::NonWrap => self.kept[4] += 1,
            Verdict::SingleMip => self.kept[5] += 1,
        }
    }

    fn summary(&self) -> String {
        let hist = LABELS
            .iter()
            .zip(self.buckets)
            .map(|(l, n)| format!("{l}: {n}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "LARP_MIP_BIAS: {} samplers; the title's own biases {hist}; changed {}, unchanged by the sum {}, kept: comparison {}, min/max {}, flat LOD range {}, point {}, non-wrap {}, single-mip {}",
            self.total, self.changed, self.same, self.kept[0], self.kept[1], self.kept[2], self.kept[3], self.kept[4], self.kept[5]
        )
    }
}

fn stats() -> &'static Mutex<Stats> {
    static STATS: OnceLock<Mutex<Stats>> = OnceLock::new();
    STATS.get_or_init(Mutex::default)
}

pub(crate) fn adjust_console(words: &[u32; 27], aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
    adjust_beside(
        crate::sampler::console(words, aniso_point_mip),
        || crate::sampler::takes_upscaler_bias(words),
    )
}

/// Active host mip-bias offset (`<= 0.0` when sharpening/upscaling) for `W22D-5`.
pub fn world_mip_bias() -> f32 {
    offset(mode(), render_ratio())
}

/// The sampler the title made, with opt-in `LARP_ANISO_16` and the switch's
/// offset on its bias. Off (the default): `desc` as it came, at the cost of
/// `OnceLock` reads.
pub(crate) fn adjust(desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    adjust_beside(desc, || false)
}

/// [`adjust`], skipping `auto`/`auto-soft` when `biased()` reports the
/// sampler already carries the title's upscaler bias.
fn adjust_beside(desc: D3D12_SAMPLER_DESC, biased: impl FnOnce() -> bool) -> D3D12_SAMPLER_DESC {
    let desc = crate::sampler::filtered(desc);
    let mode = mode();
    if mode == Mode::Off {
        if crate::sampler::texture_sharpness_name().is_none() {
            let (out, suppressed) = suppress_series_s_upscaler_bias(
                desc,
                render_ratio(),
                allow_series_s_mip_bias_with_upscaler(),
            );
            if suppressed {
                let n = SERIES_S_SUPPRESSED.fetch_add(1, Relaxed) + 1;
                if n == 1 {
                    tracing::info!(
                        bias = desc.MipLODBias,
                        "LARP_MIP_BIAS: suppressed Series S negative mip bias while upscaler is active ({SERIES_S_UPSCALER_SWITCH}=1 keeps it)"
                    );
                }
            }
            return out;
        }
        return desc;
    }
    let ratio = render_ratio();
    let (out, verdict) = apply(desc, offset_beside(mode, ratio, biased()));
    if SUMMARISED.load(Relaxed) {
        return out;
    }
    let mut stats = stats().lock().unwrap_or_else(|e| e.into_inner());
    let first = *stats.first.get_or_insert_with(Instant::now);
    if !stats.announced {
        stats.announced = true;
        let sharpness = crate::sampler::texture_sharpness_name().unwrap_or("default");
        tracing::info!(
            "LARP_MIP_BIAS: {}; offset now {:+.3} (render/display {}, texture_sharpness {sharpness})",
            describe(mode),
            offset(mode, ratio),
            ratio.map_or("n/a, upscaler off".to_string(), |r| format!("{r:.3}"))
        );
    }
    stats.add(desc.MipLODBias, verdict);
    if !stats.summarised && (stats.total >= SUMMARY_SAMPLERS || first.elapsed() >= SUMMARY_AFTER) {
        stats.summarised = true;
        SUMMARISED.store(true, Relaxed);
        tracing::info!("{}", stats.summary());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(words: impl FnOnce(&mut [u32; 27])) -> D3D12_SAMPLER_DESC {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear
        w[2] = 1;
        w[3] = 2; // linear mips
        w[6] = 1; // WRAP U
        w[7] = 1; // WRAP V
        w[8] = 1; // WRAP W
        w[10] = 1000.0f32.to_bits();
        words(&mut w);
        crate::sampler::console(&w, true)
    }

    #[test]
    fn the_switch_parses() {
        assert_eq!(parse(""), Mode::Off);
        assert_eq!(parse("nonsense"), Mode::Off);
        assert_eq!(parse("NaN"), Mode::Off);
        assert_eq!(parse("inf"), Mode::Off);
        assert_eq!(parse(" auto "), Mode::Auto);
        assert_eq!(parse("AUTO-SOFT"), Mode::AutoSoft);
        assert_eq!(parse("-1.5"), Mode::Offset(-1.5));
        assert_eq!(parse("0.5"), Mode::Offset(0.5));
        assert_eq!(parse("-99"), Mode::Offset(-MAX_OFFSET));
    }

    #[test]
    fn the_offsets_follow_the_guide() {
        let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
        let r = |render: f32, display: f32| Some(render / display);
        assert!(close(offset(Mode::Auto, r(720.0, 1080.0)), -1.585));
        assert!(close(offset(Mode::Auto, r(720.0, 1440.0)), -2.0));
        assert!(close(offset(Mode::Auto, r(720.0, 2160.0)), -2.585));
        // Near-native / DLAA ratios (> 0.85) ease the extra -1.0 shift toward -0.25.
        assert!(close(offset(Mode::Auto, Some(0.85)), 0.85f32.log2() - 1.0));
        assert!(close(offset(Mode::Auto, Some(0.925)), 0.925f32.log2() - 0.625));
        assert!(close(offset(Mode::Auto, Some(1.0)), -0.25));
        assert!(close(offset(Mode::Auto, Some(1.5)), 1.5f32.log2() - 0.25));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 1080.0)), -0.585));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 1440.0)), -1.0));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 2160.0)), -1.0));
        // Without upscaler, or an unusable ratio: nothing.
        for ratio in [None, Some(0.0), Some(-1.0), Some(f32::NAN), Some(f32::INFINITY)] {
            assert_eq!(offset(Mode::Auto, ratio), 0.0, "{ratio:?}");
            assert_eq!(offset(Mode::AutoSoft, ratio), 0.0, "{ratio:?}");
        }
        assert_eq!(offset(Mode::Offset(0.5), None), 0.5);
        assert_eq!(offset(Mode::Offset(f32::NAN), None), 0.0);
        assert_eq!(offset(Mode::Off, r(720.0, 1080.0)), 0.0);
    }

    #[test]
    fn the_curve_is_not_added_to_the_titles_own_and_a_number_is() {
        let ratio = Some(0.5);
        for mode in [Mode::Auto, Mode::AutoSoft] {
            assert_eq!(offset_beside(mode, ratio, true), 0.0, "{mode:?}");
            assert_eq!(offset_beside(mode, ratio, false), offset(mode, ratio), "{mode:?}");
        }
        for biased in [false, true] {
            assert_eq!(offset_beside(Mode::Offset(0.5), ratio, biased), 0.5);
            assert_eq!(offset_beside(Mode::Off, ratio, biased), 0.0);
        }
        // When explicit LARP_TEXTURE_SHARPNESS applies word 12, auto skips double-biasing.
        assert_eq!(offset_beside(Mode::Auto, Some(2.0 / 3.0), true), 0.0);
        assert_eq!(offset_beside(Mode::AutoSoft, Some(0.5), true), 0.0);
    }

    #[test]
    fn the_offset_adds_to_the_titles_bias_and_clamps() {
        let own = desc(|w| w[11] = (-0.5f32).to_bits());
        let (d, v) = apply(own, -1.5);
        assert_eq!((d.MipLODBias, v), (-2.0, Verdict::Changed));
        // Everything else is as it was.
        let mut back = d;
        back.MipLODBias = own.MipLODBias;
        assert_eq!(format!("{back:?}"), format!("{own:?}"));
        let (d, _) = apply(own, -100.0);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        let (d, _) = apply(own, 100.0);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        let (d, v) = apply(own, 0.0);
        assert_eq!((d.MipLODBias, v), (-0.5, Verdict::Same));
        // A bias already at the end the offset pushes towards stays.
        let at_min = desc(|w| w[11] = (-16.0f32).to_bits());
        assert_eq!(apply(at_min, -1.0).1, Verdict::Same);
    }

    #[test]
    fn the_kinds_kept_keep_the_titles_bias() {
        let bias = 0.25f32.to_bits();
        let kept = |d: D3D12_SAMPLER_DESC, why: Verdict| {
            let (out, v) = apply(d, -2.0);
            assert_eq!(v, why);
            assert_eq!(out.MipLODBias, 0.25);
        };
        kept(desc(|w| (w[11], w[16]) = (bias, 4)), Verdict::Comparison);
        kept(desc(|w| (w[11], w[5]) = (bias, 1)), Verdict::Reduction);
        kept(desc(|w| (w[11], w[5]) = (bias, 2)), Verdict::Reduction);
        kept(desc(|w| (w[11], w[3]) = (bias, 0)), Verdict::FlatLod);
        kept(desc(|w| (w[11], w[9], w[10]) = (bias, 3.0f32.to_bits(), 3.0f32.to_bits())), Verdict::FlatLod);
        kept(desc(|w| (w[11], w[10]) = (bias, 1.0f32.to_bits())), Verdict::SingleMip);
        kept(desc(|w| (w[11], w[6], w[7]) = (bias, 3, 3)), Verdict::NonWrap);
        kept(desc(|w| (w[11], w[6], w[7]) = (bias, 1, 3)), Verdict::NonWrap);
        kept(desc(|w| (w[11], w[1], w[2]) = (bias, 0, 0)), Verdict::Point);
        // Point magnification alone, or anisotropic, are biased.
        assert_eq!(apply(desc(|w| (w[11], w[1], w[2]) = (bias, 0, 1)), -2.0).1, Verdict::Changed);
        assert_eq!(apply(desc(|w| (w[11], w[1], w[2], w[13]) = (bias, 3, 3, 8)), -2.0).1, Verdict::Changed);
    }

    /// Off (the default) hands the description back as it came.
    #[test]
    fn unset_leaves_the_descriptor_alone() {
        if mode() != Mode::Off {
            return; // the environment sets it
        }
        for d in [
            desc(|w| w[11] = (-0.75f32).to_bits()),
            desc(|w| w[16] = 4),
            desc(|w| w[3] = 0),
        ] {
            assert_eq!(format!("{:?}", adjust(d)), format!("{d:?}"));
        }
        assert_eq!(stats().lock().unwrap_or_else(|e| e.into_inner()).total, 0);
    }

    #[test]
    fn the_histogram_buckets_the_titles_biases() {
        let mut s = Stats::default();
        for (own, v) in [
            (-2.0, Verdict::Changed),
            (-1.0, Verdict::Changed),
            (0.0, Verdict::Same),
            (0.0, Verdict::Point),
            (0.4, Verdict::Comparison),
            (7.0, Verdict::Reduction),
            (f32::NAN, Verdict::FlatLod),
        ] {
            s.add(own, v);
        }
        assert_eq!(s.buckets, [1, 1, 0, 3, 1, 0, 1]);
        assert_eq!((s.total, s.changed, s.same, s.kept), (7, 2, 1, [1, 1, 1, 1, 0, 0]));
        assert!(s.summary().contains("7 samplers"));
    }

    #[test]
    fn set_scale_updates_and_clears_render_ratio() {
        set_scale(Some(0.6667));
        assert_eq!(render_ratio(), Some(0.6667));
        set_scale(Some(0.0));
        assert_eq!(render_ratio(), None);
        set_scale(Some(-0.5));
        assert_eq!(render_ratio(), None);
        set_scale(Some(f32::NAN));
        assert_eq!(render_ratio(), None);
        set_scale(Some(0.5));
        assert_eq!(render_ratio(), Some(0.5));
        set_scale(None);
        assert_eq!(render_ratio(), None);
    }

    #[test]
    fn suppresses_series_s_negative_bias_only_when_upscaler_active() {
        let s = desc(|w| w[11] = (-1.5f32).to_bits());
        // Upscaler active, opt-out off: suppressed to 0.0.
        assert_eq!(suppress_series_s_upscaler_bias(s, Some(0.67), false), (D3D12_SAMPLER_DESC { MipLODBias: 0.0, ..s }, true));
        // Opt-out on: preserved.
        assert_eq!(suppress_series_s_upscaler_bias(s, Some(0.67), true), (s, false));
        // Upscaler off: preserved.
        assert_eq!(suppress_series_s_upscaler_bias(s, None, false), (s, false));
        // Gentle material bias (-0.5 > -1.0): preserved.
        let gentle = desc(|w| w[11] = (-0.5f32).to_bits());
        assert_eq!(suppress_series_s_upscaler_bias(gentle, Some(0.67), false), (gentle, false));
        // Comparison/non-wrap samplers: preserved.
        let cmp = desc(|w| (w[11], w[16]) = ((-1.5f32).to_bits(), 4));
        assert_eq!(suppress_series_s_upscaler_bias(cmp, Some(0.67), false), (cmp, false));
    }
}
