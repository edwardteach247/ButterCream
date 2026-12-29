//! Multi-backend Ray Reconstruction / Ray Regeneration for AMD (and NVIDIA) GPUs.
//!
//! Converts the title's G-buffer targets into linear diffuse albedo (`RGBA16F`),
//! integrated specular albedo (`RGBA16F`, `EnvBRDFApprox2`), and world-space normals + linear
//! roughness (`RGBA16F`, decoded from 24-bit octahedral normals and `1 - gloss`), then feeds
//! them to one of two open-source/official translation backends:
//!
//! - **AMD FSR Ray Regeneration (`fsr_rr`)**: calls AMD's official MIT FidelityFX Denoiser
//!   (`amd_fidelityfx_denoiser_dx12.dll` via `crate::ffx`) to denoise specular & diffuse radiance
//!   at render resolution before FSR 4 / FSR 3.1 upscaling.
//! - **WrongGPU DLSS-RR (`wronggpu`)**: calls WrongGPU's MIT clean-room Preset F runtime
//!   (`wronggpu_runtime.dll`, `WrongGPU_RrRuntimeV1`) on RDNA 4 GPUs using locally converted
//!   weights (`model.wgcm`), performing denoising + upscaling in one pass.
//!
//! Falls back transparently to normal FSR upscaling on any frame whose G-buffer, HDR input,
//! or runtime backend is absent or still compiling kernels.

mod convert;
pub(crate) mod fsr_rr;
pub(crate) mod gbuffer;
pub(crate) mod hit;
pub(crate) mod lean;
pub(crate) mod motion;
pub(crate) mod projection;
pub(crate) mod sources;
pub(crate) mod water;
pub(crate) mod wronggpu;
pub mod wronggpu_sr;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::HostList;

pub use hit::set_full_res_reflections;

/// Independent DLSS Ray Reconstruction render-scale preset (`rr_mode` /
/// `LARP_DLSS_RR_SCALE`, `57-larp-more-better af6892c`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RrMode {
    /// Follow the main upscaler quality/scale setting.
    #[default]
    Auto,
    Native,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl RrMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "default" => Some(Self::Auto),
            "native" | "dlaa" => Some(Self::Native),
            "quality" => Some(Self::Quality),
            "balanced" => Some(Self::Balanced),
            "performance" | "perf" => Some(Self::Performance),
            "ultra performance" | "ultra-performance" | "ultra_performance" | "ultraperf" => {
                Some(Self::UltraPerformance)
            }
            _ => None,
        }
    }

    pub const fn scale(self) -> Option<f64> {
        match self {
            Self::Auto => None,
            Self::Native => Some(1.0),
            Self::Quality => Some(2.0 / 3.0),
            Self::Balanced => Some(0.58),
            Self::Performance => Some(0.5),
            Self::UltraPerformance => Some(1.0 / 3.0),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Native => "Native",
            Self::Quality => "Quality",
            Self::Balanced => "Balanced",
            Self::Performance => "Performance",
            Self::UltraPerformance => "Ultra Perf",
        }
    }

    /// Applies this mode to [`crate::dlss::ask_rr_scale`].
    pub fn apply(self) {
        crate::dlss::ask_rr_scale(self.scale());
    }
}

pub const BUILT_IN: &str = "pass:29/28/28/28/34/28,albedo:0,specular:2f0sq,normals:1oct24,roughness:1gloss";

const FFX_HDR: u32 = 1 << 0;
const GIVE_UP_AFTER: u64 = 30;
const MAX_FRESH_FRAMES: u64 = 4;

/// Selected Ray Reconstruction / Ray Regeneration backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Backend {
    Off = 0,
    /// Prefer WrongGPU DLSS-RR if ready, otherwise AMD FSR Ray Regeneration.
    Auto = 1,
    /// AMD FidelityFX Ray Regeneration (`amd_fidelityfx_denoiser_dx12.dll`) + FSR upscaling.
    FsrRr = 2,
    /// WrongGPU clean-room DLSS-RR Preset F (`wronggpu_runtime.dll`) on RDNA 4.
    WrongGpu = 3,
}

impl Backend {
    pub fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Auto,
            2 => Self::FsrRr,
            3 => Self::WrongGpu,
            _ => Self::Off,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "none" => Some(Self::Off),
            "1" | "on" | "true" | "auto" => Some(Self::Auto),
            "2" | "fsr" | "fsrrr" | "fsr_rr" | "fsr-rr" | "denoiser" => Some(Self::FsrRr),
            "3" | "wronggpu" | "wg" | "dlssrr" | "dlss_rr" | "dlss-rr" => Some(Self::WrongGpu),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Auto => "Auto",
            Self::FsrRr => "AMD FSR Ray Regeneration",
            Self::WrongGpu => "WrongGPU DLSS-RR",
        }
    }
}

fn guide_age_limit(value: &str) -> u64 {
    value.trim().parse::<u64>().unwrap_or(MAX_FRESH_FRAMES).clamp(1, MAX_FRESH_FRAMES)
}

pub(super) fn fresh_frames() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| guide_age_limit(&std::env::var("LARP_RR_FRESH_FRAMES").unwrap_or_default()))
}

pub(super) fn checking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag("LARP_RR_CHECK") == Some(true))
}

pub(super) fn said_once(why: String) {
    static LAST: Mutex<String> = Mutex::new(String::new());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != why {
        tracing::warn!("Ray Reconstruction: {why}");
        *last = why;
    }
}

/// Override from `settings.rs`: `u8::MAX` = unset (use env), else `Backend as u8`.
static BACKEND_OVERRIDE: AtomicU8 = AtomicU8::new(u8::MAX);
static GIVEN_UP: AtomicBool = AtomicBool::new(false);
static FAILED_IN_A_ROW: AtomicU64 = AtomicU64::new(0);
static USED: AtomicU64 = AtomicU64::new(0);
static FELL_BACK: AtomicU64 = AtomicU64::new(0);
static LAST_TAKEN: AtomicU8 = AtomicU8::new(0);
static SWITCHES: AtomicU64 = AtomicU64::new(0);
static HIT: Mutex<Option<(usize, u64)>> = Mutex::new(None);
static VIEW: Mutex<Option<(View, u64)>> = Mutex::new(None);

fn env_flag(name: &str) -> Option<bool> {
    let v = std::env::var(name).ok()?;
    let t = v.trim();
    if t.eq_ignore_ascii_case("1") || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true") {
        Some(true)
    } else if t.eq_ignore_ascii_case("0") || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

/// Configures the desired RR backend from `settings.rs` (`None` reverts to `LARP_RR` env).
pub fn ask_backend(backend: Option<Backend>) {
    let code = backend.map_or(u8::MAX, |b| b as u8);
    let prev = BACKEND_OVERRIDE.swap(code, Relaxed);
    if prev != code {
        GIVEN_UP.store(false, Relaxed);
        FAILED_IN_A_ROW.store(0, Relaxed);
    }
    if !asked() {
        release_guides();
    }
}

/// Convenience boolean setter kept for compatibility (`true` -> `Auto`, `false` -> `Off`).
pub fn ask(on: Option<bool>) {
    ask_backend(on.map(|b| if b { Backend::Auto } else { Backend::Off }));
}

/// The requested backend (from settings override, else `LARP_RR` / `DARNER_RR`, else `Off`).
pub fn requested_backend() -> Backend {
    let ov = BACKEND_OVERRIDE.load(Relaxed);
    if ov != u8::MAX {
        return Backend::from_code(ov);
    }
    static ENV: OnceLock<Backend> = OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var("LARP_RR")
            .or_else(|_| std::env::var("DARNER_RR"))
            .ok()
            .and_then(|s| Backend::parse(&s))
            .unwrap_or(Backend::Off)
    })
}

pub fn asked() -> bool {
    // Nothing else cleans the title's reflections in a run with raw reflections.
    crate::rrraw::running() || own_choice()
}

/// The player's choice, independent of whether raw reflections hold RR active.
pub(crate) fn own_choice() -> bool {
    requested_backend() != Backend::Off
}

pub(crate) fn given_up() -> bool {
    GIVEN_UP.load(Relaxed)
}

/// Whether the guides should capture the title's water prepass ([`water`]).
/// Raw reflections inject their own water distance from the same programs.
pub(crate) fn wants_water() -> bool {
    ready() && water::enabled() && !crate::rrraw::state::boot_surfaces()
}

/// Records specular motion vectors into `history` for converted guides that lack them.
pub(crate) fn record_motion(
    history: &mut motion::History,
    list: &HostList,
    guides: &Guides,
    input: motion::Inputs<'_>,
) -> Option<ID3D12Resource> {
    history.record(list, guides, input)
}

/// Prepares both RR backends (WrongGPU + AMD FSR Ray Regeneration) once the host device is live.
/// Returns human-readable status lines for startup logging.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    match wronggpu::prepare() {
        Ok(line) => lines.push(format!("wronggpu-rr: {line}")),
        Err(why) => tracing::debug!(why, "wronggpu-rr: not active"),
    }
    match wronggpu_sr::prepare() {
        Ok(line) => lines.push(format!("wronggpu-sr: {line}")),
        Err(why) => tracing::debug!(why, "wronggpu-sr: not active"),
    }
    match fsr_rr::prepare() {
        Ok(line) => lines.push(format!("fsr-rr: {line}")),
        Err(why) => tracing::debug!(why, "fsr-rr: not active"),
    }
    lines
}

/// Which concrete backend should run right now (`FsrRr` or `WrongGpu`), or `None` if off/unavailable.
pub fn active_backend() -> Option<Backend> {
    if GIVEN_UP.load(Relaxed) {
        return None;
    }
    match requested_backend() {
        Backend::Off => None,
        Backend::WrongGpu => wronggpu::available().then_some(Backend::WrongGpu),
        Backend::FsrRr => fsr_rr::available().then_some(Backend::FsrRr),
        Backend::Auto => {
            if wronggpu::available() {
                Some(Backend::WrongGpu)
            } else if fsr_rr::available() {
                Some(Backend::FsrRr)
            } else {
                None
            }
        }
    }
}

pub fn any_available() -> bool {
    wronggpu::available() || fsr_rr::available()
}

pub(crate) fn ready() -> bool {
    active_backend().is_some()
}

pub(crate) fn counts() -> (u64, u64) {
    (USED.load(Relaxed), FELL_BACK.load(Relaxed))
}

pub fn status() -> String {
    let req = requested_backend();
    if req == Backend::Off {
        let mut avail = Vec::new();
        if wronggpu::available() {
            avail.push("WrongGPU");
        }
        if fsr_rr::available() {
            avail.push("FSR-RR");
        }
        return if avail.is_empty() {
            "Off (install FSR-RR or WrongGPU via launcher to enable).".to_owned()
        } else {
            format!("Off (ready: {}).", avail.join(", "))
        };
    }
    if GIVEN_UP.load(Relaxed) {
        return "Fell back to standard upscaling after repeated backend errors.".to_owned();
    }
    let Some(active) = active_backend() else {
        return match req {
            Backend::WrongGpu => format!("Unavailable ({}).", wronggpu::unavailable_reason()),
            Backend::FsrRr => format!("Unavailable ({}).", fsr_rr::unavailable_reason()),
            _ => format!(
                "Unavailable (WrongGPU: {}; FSR-RR: {}).",
                wronggpu::unavailable_reason(),
                fsr_rr::unavailable_reason()
            ),
        };
    };
    let used = USED.load(Relaxed);
    let fell = FELL_BACK.load(Relaxed);
    if active == Backend::WrongGpu && wronggpu::is_preparing() {
        return "WrongGPU DLSS-RR compiling RDNA 4 kernels (passing through to FSR)...".to_owned();
    }
    if used > 0 {
        format!("{} active ({used} frames, {fell} fallbacks).", active.label())
    } else {
        format!("{} armed (waiting for G-buffer pass).", active.label())
    }
}

pub(crate) const RR_PRESET_E: u32 = 5;
pub(crate) const RR_PRESET_F: u32 = 6;
const RR_PRESET_F_MIN_DRIVER: u32 = 58_000;

fn parse_rr_preset(name: &str) -> Option<u32> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "" | "default" | "0" => 0,
        "a" | "1" => 1,
        "b" | "2" => 2,
        "c" | "3" => 3,
        "d" | "4" => 4,
        "e" | "5" => RR_PRESET_E,
        "f" | "6" => RR_PRESET_F,
        "g" | "7" => 7,
        "j" | "10" => 10,
        "k" | "11" => 11,
        "l" | "12" => 12,
        "m" | "13" => 13,
        _ => return None,
    })
}

/// Unified DLSS-RR / WrongGPU model preset resolver with the native NVIDIA
/// `< 580.00` Preset F -> E driver guard (`01-vodka 07f9db8`, `W16A-5`).
/// Unknown or Wine-emulated driver versions leave selection untouched.
pub(crate) fn resolve_rr_preset_for(
    raw: &str,
    wine: bool,
    driver: impl FnOnce() -> Option<u32>,
) -> (u32, Option<u32>, bool) {
    let trimmed = raw.trim().to_ascii_lowercase();
    let Some(requested) = parse_rr_preset(&trimmed) else {
        return (0, None, false);
    };
    if requested != 0 && requested != RR_PRESET_F {
        return (requested, None, true);
    }
    match (!wine).then(driver).flatten() {
        Some(v) if v != 0 && v < RR_PRESET_F_MIN_DRIVER => (RR_PRESET_E, Some(v), true),
        _ => (requested, None, true),
    }
}

fn resolve_preset(raw: &str, driver: Option<u32>) -> u32 {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed == "default" || trimmed == "0" {
        return 0;
    }
    let (preset, _, valid) = resolve_rr_preset_for(&trimmed, false, || driver);
    if valid && preset != 0 {
        preset
    } else if driver.is_some_and(|v| v != 0 && v < RR_PRESET_F_MIN_DRIVER) {
        RR_PRESET_E
    } else {
        RR_PRESET_F
    }
}

/// Unified DLSS-RR model preset selector (`LARP_DLSS_RR_PRESET`, falling back to
/// legacy `LARP_RR_PRESET`, matching `crate::dlss` driver guard).
pub(crate) fn preset() -> u32 {
    static PRESET: OnceLock<u32> = OnceLock::new();
    *PRESET.get_or_init(|| {
        let raw = std::env::var("LARP_DLSS_RR_PRESET")
            .or_else(|_| std::env::var("LARP_RR_PRESET"))
            .unwrap_or_default();
        resolve_preset(&raw, crate::dlss::driver_version())
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Roughness {
    Packed,
    Slot(usize),
    Gloss(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Normals {
    Plain,
    Oct24,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Specular {
    Albedo,
    F0,
    F0Squared,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Map {
    pub pass: Vec<u32>,
    pub albedo: usize,
    pub specular: usize,
    pub specular_kind: Specular,
    pub normals: usize,
    pub normals_kind: Normals,
    pub roughness: Roughness,
    pub specular_motion: Option<usize>,
}

fn slot_and_suffix(key: &str, value: &str) -> Result<(usize, String), String> {
    let digits = value.chars().take_while(char::is_ascii_digit).count();
    let slot = value[..digits].parse::<usize>().map_err(|_| format!("{key}: `{value}` is not a slot number"))?;
    Ok((slot, value[digits..].trim().to_ascii_lowercase()))
}

impl Map {
    pub(crate) fn parse(spec: &str) -> Result<Map, String> {
        let mut pass = None;
        let (mut albedo, mut specular, mut normals, mut roughness, mut specular_motion) = (None, None, None, None, None);
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (key, value) = part.split_once(':').ok_or_else(|| format!("`{part}` is not key:value"))?;
            let (key, value) = (key.trim().to_ascii_lowercase(), value.trim());
            let plain = |v: &str| match slot_and_suffix(&key, v)? {
                (n, s) if s.is_empty() => Ok(n),
                (_, s) => Err(format!("{key}: `{s}` after the slot means nothing here")),
            };
            match key.as_str() {
                "pass" => {
                    let formats = value
                        .split('/')
                        .map(|f| match f.trim() {
                            "_" => Ok(0),
                            f => f.parse::<u32>().map_err(|_| format!("pass: `{f}` is not a format number")),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    pass = Some(formats);
                }
                "albedo" => albedo = Some(plain(value)?),
                "specular" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    let kind = match s.as_str() {
                        "" => Specular::Albedo,
                        "f0" => Specular::F0,
                        "f0sq" => Specular::F0Squared,
                        _ => return Err(format!("specular: `{s}` is not f0 or f0sq")),
                    };
                    specular = Some((n, kind));
                }
                "normals" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    let kind = match s.as_str() {
                        "" => Normals::Plain,
                        "oct24" => Normals::Oct24,
                        _ => return Err(format!("normals: `{s}` is not oct24")),
                    };
                    normals = Some((n, kind));
                }
                "roughness" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    if !matches!(s.as_str(), "" | "a" | "gloss") {
                        return Err(format!("roughness: `{s}` is not a or gloss"));
                    }
                    roughness = Some((n, s));
                }
                "specmv" => specular_motion = Some(plain(value)?),
                _ => return Err(format!("unknown key `{key}`")),
            }
        }
        let missing = |name: &str| format!("no {name}");
        let pass = pass.ok_or_else(|| missing("pass"))?;
        let albedo = albedo.ok_or_else(|| missing("albedo"))?;
        let (specular, specular_kind) = specular.ok_or_else(|| missing("specular"))?;
        let (normals, normals_kind) = normals.ok_or_else(|| missing("normals"))?;
        let (rough_slot, how) = roughness.ok_or_else(|| missing("roughness"))?;
        let red_free = normals_kind == Normals::Oct24;
        let roughness = match (how.as_str(), rough_slot == normals) {
            ("a", true) if red_free => return Err(format!("roughness:{rough_slot}a conflicts with oct24 normals")),
            ("a", true) => Roughness::Packed,
            ("a", false) => return Err(format!("roughness:{rough_slot}a must match normals slot ({normals})")),
            (_, true) if !red_free => return Err(format!("roughness:{rough_slot} collides with plain normals")),
            ("gloss", _) => Roughness::Gloss(rough_slot),
            _ => Roughness::Slot(rough_slot),
        };
        let map = Map { pass, albedo, specular, specular_kind, normals, normals_kind, roughness, specular_motion };
        for (name, slot) in map.slots() {
            match map.pass.get(slot) {
                None => return Err(format!("{name}:{slot}: slot past pass length {}", map.pass.len())),
                Some(0) => return Err(format!("{name}:{slot}: null slot")),
                Some(_) => {}
            }
        }
        Ok(map)
    }

    fn slots(&self) -> impl Iterator<Item = (&'static str, usize)> {
        let roughness = match self.roughness {
            Roughness::Packed => None,
            Roughness::Slot(s) | Roughness::Gloss(s) => Some(("roughness", s)),
        };
        [("albedo", self.albedo), ("specular", self.specular), ("normals", self.normals)]
            .into_iter()
            .chain(roughness)
            .chain(self.specular_motion.map(|s| ("specmv", s)))
    }

    fn roughness_slot(&self) -> usize {
        match self.roughness {
            Roughness::Packed => self.normals,
            Roughness::Slot(s) | Roughness::Gloss(s) => s,
        }
    }

    pub(crate) fn converts(&self) -> bool {
        self.normals_kind != Normals::Plain
            || self.specular_kind != Specular::Albedo
            || matches!(self.roughness, Roughness::Gloss(_))
            || self.roughness_slot() == self.normals && self.roughness != Roughness::Packed
            || self.pass.get(self.albedo).is_some_and(|&f| srgb(f))
    }

    fn plain_normals_refused(&self, format: u32) -> Option<String> {
        (self.normals_kind == Normals::Plain && !matches!(format, 2 | 6 | 10))
            .then(|| format!("format {format} is not RGB16F, RGBA16F or RGBA32F"))
    }
}

pub(super) fn map() -> Option<Result<&'static Map, &'static str>> {
    static MAP: OnceLock<Option<Result<Map, String>>> = OnceLock::new();
    MAP.get_or_init(|| {
        let raw = std::env::var("LARP_RR_GBUFFER")
            .or_else(|_| std::env::var("DARNER_RR_GBUFFER"))
            .ok();
        let spec = raw.as_deref().unwrap_or(BUILT_IN).trim();
        if spec.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(Map::parse(spec))
        }
    })
    .as_ref()
    .map(|r| r.as_ref().map_err(String::as_str))
}

fn srgb(format: u32) -> bool {
    matches!(format, 29 | 72 | 75 | 78 | 91 | 93 | 99)
}

pub(crate) fn typeless(format: u32) -> bool {
    matches!(format, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 83 | 90 | 92 | 94 | 97)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct View {
    pub world_to_view: [[f32; 4]; 4],
    pub view_to_world: [[f32; 4]; 4],
    pub position: [f32; 3],
    pub scale: [f32; 2],
    /// W8A-7 (`LARP_RR_PROJECTION=title`): unjittered title view-to-clip matrix (`block(16)`).
    pub projection: Option<projection::Matrix>,
}

impl View {
    pub(crate) fn of_constants(words: &[u32]) -> Option<View> {
        if words.len() < 51 {
            return None;
        }
        let w = |i: usize| f32::from_bits(words[i]);
        let block = |at: usize| -> [[f32; 4]; 4] { std::array::from_fn(|r| std::array::from_fn(|c| w(at + r * 4 + c))) };
        let (rotation, inverse) = (block(0), block(32));
        let projection = projection::unjittered(block(16));
        let dot = |a: &[f32; 4], b: &[f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let rotation_rows = (0..3).all(|i| {
            (0..3).all(|j| (dot(&rotation[i], &rotation[j]) - f32::from(u8::from(i == j))).abs() < 1e-3) && rotation[i][3] == 0.0
        });
        let no_translation = rotation[3] == [0.0, 0.0, 0.0, 1.0] && inverse[3] == [0.0, 0.0, 0.0, 1.0];
        let transposed = (0..3).all(|i| (0..3).all(|j| (rotation[i][j] - inverse[j][i]).abs() < 1e-4));
        let scale = [w(16), w(21)].map(|s| if s.is_finite() && s > 0.0 { s } else { 0.0 });
        if !(rotation_rows && no_translation && transposed) {
            return None;
        }
        let position = [w(48), w(49), w(50)];
        if !position.iter().all(|p| p.is_finite()) {
            return None;
        }
        let mut world_to_view = rotation;
        // Row-vector convention (`v_row * M`): row 3 holds `-pos * R` so `[pos, 1] * WTV == [0, 0, 0, 1]`.
        for j in 0..3 {
            world_to_view[3][j] = -(position[0] * rotation[0][j] + position[1] * rotation[1][j] + position[2] * rotation[2][j]);
        }
        world_to_view[3][3] = 1.0;
        Some(View { world_to_view, view_to_world: inverse, position, scale, projection })
    }

    /// Builds a row-major, row-vector (`v' = v * M`) perspective projection matrix matching
    /// DirectX's LH or RH clip space (`z in [0, 1]`), supporting reverse-Z (`depth_inverted`).
    pub(crate) fn projection_row_major(fov_y: f32, aspect: f32, near: f32, far: f32, depth_inverted: bool, right_handed: bool) -> [f32; 16] {
        let fov = fov_y.clamp(0.05, std::f32::consts::PI - 0.05);
        let aspect = if aspect.is_finite() && aspect > 0.05 { aspect } else { 16.0 / 9.0 };
        let near = if near.is_finite() && near > 1e-4 { near } else { 0.1 };
        let far = if far.is_finite() && far > near + 1.0 { far.min(100_000.0) } else { 10_000.0 };
        let sy = 1.0 / (0.5 * fov).tan();
        let sx = sy / aspect;
        let z_sign = if right_handed { -1.0 } else { 1.0 };
        let (a, b) = if depth_inverted {
            // z_clip = a * z_view + b, w_clip = z_sign * z_view -> z_ndc = 1 at near, 0 at far
            let f_minus_n = far - near;
            (-z_sign * near / f_minus_n, (far * near) / f_minus_n)
        } else {
            let f_minus_n = far - near;
            (z_sign * far / f_minus_n, -(far * near) / f_minus_n)
        };
        [
            sx, 0.0, 0.0, 0.0,
            0.0, sy, 0.0, 0.0,
            0.0, 0.0, a, z_sign,
            0.0, 0.0, b, 0.0,
        ]
    }

    /// Flattens `world_to_view` into 16 contiguous row-major floats (`v_row * M`).
    pub(crate) fn world_to_view_flat(&self) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            out[r * 4..r * 4 + 4].copy_from_slice(&self.world_to_view[r]);
        }
        out
    }

    /// Row-major `view_to_world` with camera translation in row 3 (`[pos, 1]`).
    pub(crate) fn view_to_world_flat(&self) -> [f32; 16] {
        let mut m = self.view_to_world;
        m[3] = [self.position[0], self.position[1], self.position[2], 1.0];
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            out[r * 4..r * 4 + 4].copy_from_slice(&m[r]);
        }
        out
    }
}

pub(crate) fn note_view(words: &[u32]) {
    if let Some(view) = View::of_constants(words) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(forward = ?view.view_to_world[2], position = ?view.position, "Ray Reconstruction: captured camera view");
        }
        sources::resolve_view(view);
        *VIEW.lock().unwrap_or_else(|e| e.into_inner()) = Some((view, crate::queue::presented() + 1));
    }
}

pub(crate) fn note_hit_distance(resource: usize) {
    sources::filter_hit(resource);
    *HIT.lock().unwrap_or_else(|e| e.into_inner()) = Some((resource, crate::queue::presented() + 1));
}

fn turned_off(cell: &OnceLock<bool>, larp: &str, darner: Option<&str>) -> bool {
    *cell.get_or_init(|| env_flag(larp).or_else(|| darner.and_then(env_flag)) == Some(false))
}

fn camera_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    turned_off(&OFF, "LARP_RR_CAMERA", None)
}

fn translation_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    turned_off(&OFF, "LARP_RR_TRANSLATION", None)
}

pub(super) fn hit_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    turned_off(&OFF, "LARP_RR_HIT", Some("DARNER_RR_HIT"))
}

fn view(fresh: &std::ops::RangeInclusive<u64>) -> Option<View> {
    if camera_off() {
        return None;
    }
    let mut v = if let Some((v, frame)) = *VIEW.lock().unwrap_or_else(|e| e.into_inner())
        && fresh.contains(&frame)
    {
        v
    } else {
        sources::best_view(fresh)?
    };
    if translation_off() {
        v.world_to_view[3] = [0.0, 0.0, 0.0, 1.0];
    }
    Some(v)
}

fn has_evaluated() -> bool {
    LAST_TAKEN.load(Relaxed) != 0
}

pub(crate) fn switching(by_rr: bool) -> bool {
    let want = if by_rr { 2 } else { 1 };
    let last = LAST_TAKEN.load(Relaxed);
    last != 0 && last != want
}

pub(crate) fn took(by_rr: bool) {
    let want = if by_rr { 2 } else { 1 };
    let before = LAST_TAKEN.swap(want, Relaxed);
    if before != 0 && before != want {
        let switches = SWITCHES.fetch_add(1, Relaxed) + 1;
        if switches <= 10 || switches.is_multiple_of(100) {
            tracing::info!(
                switches,
                to = if by_rr { "Ray Reconstruction" } else { "Standard Upscaler" },
                "upscaler: switched denoiser"
            );
        }
    }
}

pub(crate) fn eval_succeeded() {
    FAILED_IN_A_ROW.store(0, Relaxed);
    USED.fetch_add(1, Relaxed);
}

static CAMERA_CUT_PENDING: AtomicBool = AtomicBool::new(false);

pub(crate) fn camera_cut_pending() -> bool {
    CAMERA_CUT_PENDING.load(Acquire)
}

pub(crate) fn take_camera_cut() -> bool {
    CAMERA_CUT_PENDING.swap(false, AcqRel)
}

pub(crate) fn reset_guides(keep_frame: Option<u64>) {
    gbuffer::reset(keep_frame);
    sources::reset(keep_frame);
    water::forget(|frame| Some(frame) != keep_frame);
    let _ = HIT.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, frame)| Some(*frame) != keep_frame);
    let _ = VIEW.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, frame)| Some(*frame) != keep_frame);
    if keep_frame.is_none() {
        CAMERA_CUT_PENDING.store(true, Release);
        hit::invalidate();
        crate::rrraw::clear();
    }
}

/// Dedicated `R16_FLOAT` hit-distance target for `LARP_RR_RAW` (`W17D-1`).
pub(crate) fn hit_target(render: [u32; 2]) -> Option<ID3D12Resource> {
    convert::hit_target(render)
}

/// Releases the picture buffer raw reflections clean ahead of Ray Reconstruction.
pub(crate) fn release_raw_picture() {
    convert::release_targets();
}

/// Called when NGX refuses to create a Ray Reconstruction feature.
pub(crate) fn creation_failed() {
    let _ = fallback("NGX could not create the Ray Reconstruction feature");
    // A refused request is not made again: nothing would clean unfiltered reflections.
    crate::rrraw::state::stand_down("Ray Reconstruction could not be made");
}

/// Minimum local VRAM headroom required to keep cached RR guide targets alive
/// across skipped/menu frames (`02-larpcity aeee6dc0`).
const ROOM_TO_KEEP: u64 = 256 << 20;
/// Consecutive low-headroom checks required before shedding cached RR guides so
/// transient single-frame VRAM spikes never thrash guide textures.
const PRESSURE_GRACE_FRAMES: u64 = 120;

#[derive(Default)]
struct PressureGrace {
    streak: u64,
}

impl PressureGrace {
    fn should_shed(&mut self, headroom: Option<u64>) -> bool {
        if under_pressure(headroom) {
            self.streak = self.streak.saturating_add(1);
            self.streak >= PRESSURE_GRACE_FRAMES
        } else {
            self.streak = 0;
            false
        }
    }
}

/// Current local VRAM headroom in bytes when known.
pub(crate) fn vram_headroom() -> Option<u64> {
    crate::cardmem::figures().map(|f| f.budget.saturating_sub(f.used))
}

/// True when reported VRAM headroom is below [`ROOM_TO_KEEP`].
pub(crate) fn under_pressure(headroom: Option<u64>) -> bool {
    headroom.is_some_and(|room| room < ROOM_TO_KEEP)
}

/// Drops cached convert / FSR-RR guide targets after sustained VRAM pressure
/// ([`PRESSURE_GRACE_FRAMES`]) while leaving any in-flight command-list
/// references intact (`02-larpcity aeee6dc0`).
pub(crate) fn shed_guides_if_pressured(headroom: Option<u64>) -> bool {
    static GRACE: Mutex<PressureGrace> = Mutex::new(PressureGrace { streak: 0 });
    static PRESSURE_SHEDS: AtomicU64 = AtomicU64::new(0);
    if GRACE.lock().unwrap_or_else(|e| e.into_inner()).should_shed(headroom) {
        convert::release_targets();
        fsr_rr::release_targets();
        hit::release();
        let sheds = PRESSURE_SHEDS.fetch_add(1, Relaxed) + 1;
        if sheds <= 8 || sheds.is_multiple_of(64) {
            tracing::info!(
                rr_guide_pressure_sheds = sheds,
                headroom_mb = headroom.map(|b| b >> 20),
                "Ray Reconstruction: shed cached guides after 120f sustained VRAM pressure"
            );
        }
        true
    } else {
        false
    }
}

static RR_DETACHED_GUIDES: AtomicU64 = AtomicU64::new(0);

/// Returns `true` when cached RR guides should be detached immediately:
/// always after leaving DLSS (no context can reuse them), or under VRAM
/// pressure while RR is not actively evaluating (`NS3-9.1` / `20-tequila a02f74d5`).
#[inline]
pub(crate) fn should_detach_guides(dlss_active: bool, rr_active: bool, short: bool) -> bool {
    !dlss_active || (short && !(dlss_active && rr_active))
}

/// Immediately releases cached RR guide targets when leaving DLSS without
/// disturbing references held by in-flight command lists.
pub(crate) fn detach_guides_if_left_dlss(dlss_active: bool) {
    if should_detach_guides(dlss_active, false, false) {
        release_guides();
        let n = RR_DETACHED_GUIDES.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_multiple_of(64) {
            tracing::info!(
                rr_guides_detached = n,
                "Ray Reconstruction: detached cached guide resources after leaving DLSS (rr_guides_detached)"
            );
        }
    }
}

pub(crate) fn release_guides() {
    reset_guides(None);
    convert::release_targets();
    fsr_rr::release_targets();
    hit::release();
    water::release();
}

pub(crate) fn eval_failed(why: &str) {
    let _ = fallback(why);
    // The picture was unfiltered: no second try with reflections nothing else cleans.
    crate::rrraw::state::stand_down("Ray Reconstruction refused a frame");
    if FAILED_IN_A_ROW.fetch_add(1, Relaxed) + 1 >= GIVE_UP_AFTER && !GIVEN_UP.swap(true, Relaxed) {
        tracing::warn!("Ray Reconstruction: {GIVE_UP_AFTER} consecutive backend refusals; falling back to standard upscaler for this run");
    }
}

pub(crate) struct Guides {
    pub albedo: ID3D12Resource,
    pub specular: ID3D12Resource,
    pub normals: ID3D12Resource,
    pub roughness: Option<ID3D12Resource>,
    pub hit: Option<ID3D12Resource>,
    #[allow(dead_code)]
    pub reactive: Option<ID3D12Resource>,
    pub specular_mv: Option<ID3D12Resource>,
    pub water: Option<water::Taken>,
    pub packed: bool,
    #[allow(dead_code)]
    pub converted: bool,
    pub view: Option<View>,
    _held: Vec<crate::resource::Held>,
}

fn fallback(why: &str) -> Option<Guides> {
    FELL_BACK.fetch_add(1, Relaxed);
    static LAST: Mutex<String> = Mutex::new(String::new());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != why {
        tracing::warn!(
            used = USED.load(Relaxed),
            fell_back = FELL_BACK.load(Relaxed),
            "Ray Reconstruction: {why}; standard upscaler handles this frame"
        );
        why.clone_into(&mut last);
    }
    None
}

/// True when the host copy's tracked layout is `LAYOUT_UNDEFINED` (must never
/// be sampled as an RR guide).
fn is_layout_undefined(layout: Option<u32>) -> bool {
    layout == Some(crate::barriers::LAYOUT_UNDEFINED)
}

/// Formats accepted for specular motion vectors (`DXGI_FORMAT_R32G32_FLOAT` = 16,
/// `DXGI_FORMAT_R16G16_FLOAT` = 34).
fn specular_mv_allowed(format: i32) -> bool {
    matches!(format, 16 | 34)
}

/// Float DXGI formats accepted as Ray Reconstruction specular hit-distance
/// inputs (`WL-B05`, `[CLEAN-ROOM]`): `R32G32B32A32_FLOAT` (`2`),
/// `R16G16B16A16_FLOAT` (`10`), `R32G32_FLOAT` (`16`), `R11G11B10_FLOAT` (`26`),
/// `R16G16_FLOAT` (`34`), `R32_FLOAT` (`41`), and `R16_FLOAT` (`54`).
pub(crate) fn hit_distance_format_allowed(format: u32) -> bool {
    matches!(format, 2 | 10 | 16 | 26 | 34 | 41 | 54)
}

/// Maps concrete float and matching `*_TYPELESS` hit-distance DXGI formats to
/// their concrete float SRV format (`WL-B05`, `[CLEAN-ROOM]`).
#[allow(dead_code)]
pub(crate) fn hit_distance_float_view_format(format: u32) -> Option<u32> {
    match format {
        1 | 2 => Some(2),
        9 | 10 => Some(10),
        15 | 16 => Some(16),
        26 => Some(26),
        33 | 34 => Some(34),
        39 | 41 => Some(41),
        53 | 54 => Some(54),
        _ => None,
    }
}

fn stand_in_guides(now: u64, render: [u32; 2], limit: u64, view: Option<View>, why: &str) -> Option<Guides> {
    if !gbuffer::allow_stand_in(now, false, render, limit) {
        return fallback(why);
    }
    let Some(outputs) = convert::last_outputs(render) else {
        return fallback(why);
    };
    let (reused, refused) = gbuffer::stand_in_counts();
    if reused <= 16 || reused.is_multiple_of(128) {
        tracing::info!(
            rr_stand_in_reused = reused,
            rr_stand_in_refused = refused,
            reason = why,
            "Ray Reconstruction: reused nearby frame converted guides"
        );
    }
    said_once(format!("{why}; reusing nearby frame's converted guides"));
    Some(Guides {
        albedo: outputs.albedo,
        specular: outputs.specular,
        normals: outputs.normals,
        roughness: None,
        hit: None,
        reactive: None,
        specular_mv: None,
        water: None,
        packed: true,
        converted: true,
        view,
        _held: Vec::new(),
    })
}

fn prepared_texture(
    list: &HostList,
    resource: usize,
    name: &str,
    held: &mut Vec<crate::resource::Held>,
    least: [u32; 2],
) -> Result<ID3D12Resource, String> {
    let alias_note = || if gbuffer::is_in_title_alias_pool(resource) { " (alias pool)" } else { "" };
    let Some(pinned) = crate::resource::held_texture(resource) else {
        return Err(format!("{name}: texture released{}", alias_note()));
    };
    let this = pinned.get();
    if is_layout_undefined(crate::resource::host_copy_made(this).and_then(|ht| ht.layout_of(0))) {
        return Err(format!("{name}: layout is undefined{}", alias_note()));
    }
    held.push(pinned);
    let Some(tex) = crate::dlss::input_resource(list, this) else {
        return Err(format!("{name}: no host copy{}", alias_note()));
    };
    // SAFETY: live D3D12 resource.
    let desc = unsafe { tex.GetDesc() };
    if desc.Width < u64::from(least[0]) || desc.Height < least[1] {
        return Err(format!("{name} is {}x{}, smaller than render {}x{}", desc.Width, desc.Height, least[0], least[1]));
    }
    list.keep(tex);
    Ok(tex.clone())
}

pub(crate) fn gather(
    list: &HostList,
    render: [u32; 2],
    flags: u32,
    color: Option<&ID3D12Resource>,
) -> Option<Guides> {
    gather_with_depth(list, render, flags, color, None)
}

/// Gathers converted or raw RR guides, optionally overlaying turn-stamped water guides
/// ([`water::take`]) when the caller provides `(scene_depth, depth_srv_format)`.
pub(crate) fn gather_with_depth(
    list: &HostList,
    render: [u32; 2],
    flags: u32,
    color: Option<&ID3D12Resource>,
    scene_depth: Option<(&ID3D12Resource, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT)>,
) -> Option<Guides> {
    if !ready() {
        return None;
    }
    // Always consume this frame's water turn once before any fallible check so stale water never carries over.
    let taken_water = water::take(render);
    // Shed cached guide targets on menu/loading frames under VRAM pressure before
    // returning the frame's own fallback reason (`02-larpcity aeee6dc0`).
    let pressured = shed_guides_if_pressured(vram_headroom());
    let map = match map() {
        None => return fallback("LARP_RR_GBUFFER=none disables G-buffer detection"),
        Some(Err(why)) => return fallback(&format!("LARP_RR_GBUFFER invalid: {why}")),
        Some(Ok(map)) => map,
    };
    if flags & FFX_HDR == 0 {
        return fallback("colour input is not HDR");
    }
    let now = crate::queue::presented() + 1;
    let bound = if let Some(bound) = gbuffer::latest_for(render) {
        bound
    } else if let Some(other) = gbuffer::latest() {
        return fallback(&format!(
            "G-buffer size {}x{} != render {}x{}",
            other.size[0], other.size[1], render[0], render[1]
        ));
    } else {
        return fallback(&format!("G-buffer {} not yet seen", gbuffer::pass_key(&map.pass)));
    };
    let limit = fresh_frames();
    let fresh = now.saturating_sub(limit)..=now;
    if !fresh.contains(&bound.frame) {
        let why = format!("G-buffer {} not bound in the last {limit} frames", gbuffer::pass_key(&map.pass));
        return stand_in_guides(now, render, limit, view(&fresh), &why);
    }
    if pressured {
        return fallback("VRAM headroom below 256 MiB keep threshold");
    }
    let mut held = Vec::new();
    sources::evaluation();
    let mut hit_tex = None;
    if !hit_off() {
        let hit_res = sources::best_hit(&fresh).or_else(|| {
            let noted = *HIT.lock().unwrap_or_else(|e| e.into_inner());
            noted.and_then(|(res, frame)| fresh.contains(&frame).then_some(res))
        });
        if let Some(res) = hit_res
            && let Ok(tex) = prepared_texture(list, res, "specular hit distance", &mut held, [1, 1])
            && hit_distance_format_allowed(unsafe { tex.GetDesc() }.Format.0 as u32)
        {
            hit_tex = Some(tex);
        }
    }
    let mut slot_tex = |slot: usize, name: &str| -> Result<ID3D12Resource, String> {
        let &addr = bound.slots.get(slot).ok_or_else(|| format!("{name}: slot {slot} missing"))?;
        prepared_texture(list, addr, name, &mut held, render)
    };
    let view = view(&fresh);
    if map.converts() {
        let mut cache: Vec<(usize, ID3D12Resource)> = Vec::new();
        let mut get_slot = |slot: usize, name: &str| -> Result<ID3D12Resource, String> {
            if let Some((_, t)) = cache.iter().find(|(s, _)| *s == slot) {
                return Ok(t.clone());
            }
            let t = slot_tex(slot, name)?;
            cache.push((slot, t.clone()));
            Ok(t)
        };
        let albedo_in = match get_slot(map.albedo, "albedo") {
            Ok(t) => t,
            Err(why) => return stand_in_guides(now, render, limit, view, &why),
        };
        let normals_in = match get_slot(map.normals, "normals") {
            Ok(t) => t,
            Err(why) => return stand_in_guides(now, render, limit, view, &why),
        };
        let rough_in = match get_slot(map.roughness_slot(), "roughness") {
            Ok(t) => t,
            Err(why) => return stand_in_guides(now, render, limit, view, &why),
        };
        let specular_in = match get_slot(map.specular, "specular") {
            Ok(t) => t,
            Err(why) => return stand_in_guides(now, render, limit, view, &why),
        };
        let inputs = [
            convert::Input { texture: &albedo_in, view_format: map.pass[map.albedo] },
            convert::Input { texture: &normals_in, view_format: map.pass[map.normals] },
            convert::Input { texture: &rough_in, view_format: map.pass[map.roughness_slot()] },
            convert::Input { texture: &specular_in, view_format: map.pass[map.specular] },
        ];
        if let Some(why) = map.plain_normals_refused(convert::view_format(&inputs[1]).0 as u32) {
            return fallback(&format!("normals: {why}"));
        }
        let specular_mv = map
            .specular_motion
            .and_then(|slot| slot_tex(slot, "specular motion vectors").ok())
            .filter(|t| specular_mv_allowed(unsafe { t.GetDesc() }.Format.0));
        let water_ctx = taken_water.as_ref().zip(scene_depth).map(|(w, (d, fmt))| convert::Water {
            surface: w.surface.clone(),
            depth: w.depth.clone(),
            turn: w.turn,
            scene_depth: (d.clone(), fmt),
        });
        let made = match convert::record(
            list,
            render,
            convert::Kinds::of(map),
            &inputs,
            hit_tex.as_ref(),
            color,
            view,
            water_ctx.as_ref(),
        ) {
            Ok(m) => m,
            Err(why) => return fallback(&why),
        };
        gbuffer::note_converted(now, render);
        let convert::Outputs { albedo, specular, normals, hit, reactive } = made;
        return Some(Guides {
            albedo,
            specular,
            normals,
            roughness: None,
            hit,
            reactive,
            specular_mv,
            water: taken_water.filter(|_| water_ctx.is_some()),
            packed: true,
            converted: true,
            view,
            _held: held,
        });
    }
    let albedo = match slot_tex(map.albedo, "albedo") {
        Ok(t) => t,
        Err(why) => return fallback(&why),
    };
    let specular = match slot_tex(map.specular, "specular") {
        Ok(t) => t,
        Err(why) => return fallback(&why),
    };
    let normals = match slot_tex(map.normals, "normals") {
        Ok(t) => t,
        Err(why) => return fallback(&why),
    };
    let roughness = match map.roughness {
        Roughness::Packed => None,
        Roughness::Slot(s) | Roughness::Gloss(s) => match slot_tex(s, "roughness") {
            Ok(t) => Some(t),
            Err(why) => return fallback(&why),
        },
    };
    let specular_mv = map
        .specular_motion
        .and_then(|s| slot_tex(s, "specular motion vectors").ok())
        .filter(|t| specular_mv_allowed(unsafe { t.GetDesc() }.Format.0));
    let hit = hit_tex.filter(|t| {
        let desc = unsafe { t.GetDesc() };
        hit_distance_format_allowed(desc.Format.0 as u32)
            && desc.Width >= u64::from(render[0])
            && desc.Height >= render[1]
    });
    Some(Guides {
        albedo,
        specular,
        normals,
        roughness,
        hit,
        reactive: None,
        specular_mv,
        water: None,
        packed: map.roughness == Roughness::Packed,
        converted: false,
        view,
        _held: held,
    })
}

/// Parameters passed by the upscaler dispatch to either RR backend.
pub(crate) struct DispatchParams<'a> {
    pub colour: &'a ID3D12Resource,
    pub depth: &'a ID3D12Resource,
    pub motion: &'a ID3D12Resource,
    pub output: &'a ID3D12Resource,
    pub colour_state: u32,
    pub depth_state: u32,
    pub motion_state: u32,
    pub output_state: u32,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub jitter: [f32; 2],
    pub vectors_scale: [f32; 2],
    pub planes: [f32; 2],
    pub fov: f32,
    pub ctx_flags: u32,
    pub reset: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_parsing_accepts_all_aliases() {
        assert_eq!(Backend::parse("off"), Some(Backend::Off));
        assert_eq!(Backend::parse("0"), Some(Backend::Off));
        assert_eq!(Backend::parse("auto"), Some(Backend::Auto));
        assert_eq!(Backend::parse("1"), Some(Backend::Auto));
        assert_eq!(Backend::parse("fsr"), Some(Backend::FsrRr));
        assert_eq!(Backend::parse("fsr_rr"), Some(Backend::FsrRr));
        assert_eq!(Backend::parse("wronggpu"), Some(Backend::WrongGpu));
        assert_eq!(Backend::parse("wg"), Some(Backend::WrongGpu));
        assert_eq!(Backend::parse("bogus"), None);
    }

    #[test]
    fn hit_distance_accepts_float_formats_and_maps_typeless_views() {
        for fmt in [2u32, 10, 16, 26, 34, 41, 54] {
            assert!(hit_distance_format_allowed(fmt), "expected float format {fmt} allowed");
            assert_eq!(hit_distance_float_view_format(fmt), Some(fmt));
        }
        for (typeless_fmt, concrete) in [(1u32, 2u32), (9, 10), (15, 16), (33, 34), (39, 41), (53, 54)] {
            assert!(!hit_distance_format_allowed(typeless_fmt), "typeless {typeless_fmt} requires view cast");
            assert_eq!(hit_distance_float_view_format(typeless_fmt), Some(concrete));
        }
        for bad in [0u32, 28, 29, 42, 45, 61, 87, 98] {
            assert!(!hit_distance_format_allowed(bad), "non-float format {bad} must be rejected");
            assert_eq!(hit_distance_float_view_format(bad), None);
        }
    }

    #[test]
    fn fade_override_can_only_shorten_the_guide_lifetime() {
        for value in ["", "invalid", "-1", "4", "30", "600"] {
            assert_eq!(guide_age_limit(value), 4);
        }
        assert_eq!(guide_age_limit(" 2 "), 2);
        assert_eq!(guide_age_limit("0"), 1);
    }

    #[test]
    fn built_in_map_matches_default_gbuffer() {
        let map = Map::parse(BUILT_IN).unwrap();
        assert_eq!(map.pass, vec![29, 28, 28, 28, 34, 28]);
        assert_eq!((map.albedo, map.specular, map.normals), (0, 2, 1));
        assert_eq!((map.normals_kind, map.specular_kind, map.roughness), (Normals::Oct24, Specular::F0Squared, Roughness::Gloss(1)));
        assert!(map.converts());
        assert_eq!(map.roughness_slot(), 1);
    }

    #[test]
    fn projection_matrix_maps_near_and_far_planes_correctly() {
        // Reverse-Z, right-handed: view_z = -near -> ndc_z = 1.0, view_z = -far -> ndc_z = 0.0
        let p = View::projection_row_major(1.0, 16.0 / 9.0, 0.1, 1000.0, true, true);
        let ndc_near = (-0.1 * p[10] + p[14]) / (-0.1 * p[11]);
        let ndc_far = (-1000.0 * p[10] + p[14]) / (-1000.0 * p[11]);
        assert!((ndc_near - 1.0).abs() < 1e-4, "ndc_near={ndc_near}");
        assert!(ndc_far.abs() < 1e-4, "ndc_far={ndc_far}");

        // Standard-Z, left-handed: view_z = +near -> ndc_z = 0.0, view_z = +far -> ndc_z = 1.0
        let p_lh = View::projection_row_major(1.0, 16.0 / 9.0, 0.1, 1000.0, false, false);
        let lh_near = (0.1 * p_lh[10] + p_lh[14]) / (0.1 * p_lh[11]);
        let lh_far = (1000.0 * p_lh[10] + p_lh[14]) / (1000.0 * p_lh[11]);
        assert!(lh_near.abs() < 1e-4, "lh_near={lh_near}");
        assert!((lh_far - 1.0).abs() < 1e-4, "lh_far={lh_far}");
    }

    #[test]
    fn view_world_to_view_maps_camera_position_to_origin() {
        let r = [
            [0.0f32, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let inv = [
            [0.0f32, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let pos = [12.5f32, -34.25, 7.75];
        let mut words = vec![0u32; 51];
        for row in 0..4 {
            for col in 0..4 {
                words[row * 4 + col] = r[row][col].to_bits();
                words[32 + row * 4 + col] = inv[row][col].to_bits();
            }
        }
        words[16] = 1.0f32.to_bits();
        words[21] = 1.0f32.to_bits();
        words[48] = pos[0].to_bits();
        words[49] = pos[1].to_bits();
        words[50] = pos[2].to_bits();

        let view = View::of_constants(&words).expect("valid camera constants");
        let p = [pos[0], pos[1], pos[2], 1.0f32];
        let mut transformed = [0.0f32; 4];
        for j in 0..4 {
            transformed[j] = (0..4).map(|i| p[i] * view.world_to_view[i][j]).sum();
        }
        for (actual, expected) in transformed.iter().zip([0.0f32, 0.0, 0.0, 1.0]) {
            assert!((actual - expected).abs() < 1e-5, "got {transformed:?}");
        }
        // W22A-11 audit: verify `view_to_world_flat` is the exact inverse of
        // `world_to_view_flat` for origin `[0, 0, 0, 1]` -> `[pos, 1]`.
        let v2w = view.view_to_world_flat();
        let origin_world = [v2w[12], v2w[13], v2w[14], v2w[15]];
        for (actual, expected) in origin_world.iter().zip(p) {
            assert!((actual - expected).abs() < 1e-5, "v2w origin mismatch: {origin_world:?}");
        }
    }

    #[test]
    fn rr_mode_parses_and_updates_independent_dlss_scale() {
        assert_eq!(RrMode::parse("default"), Some(RrMode::Auto));
        assert_eq!(RrMode::parse("Quality"), Some(RrMode::Quality));
        assert_eq!(RrMode::parse("balanced"), Some(RrMode::Balanced));
        assert_eq!(RrMode::parse("ultra performance"), Some(RrMode::UltraPerformance));
        assert_eq!(RrMode::parse("bogus"), None);

        let prev = crate::dlss::asked_rr_scale().map(f64::from);
        RrMode::Balanced.apply();
        assert_eq!(crate::dlss::asked_rr_scale(), Some(0.58));
        RrMode::Auto.apply();
        assert_eq!(crate::dlss::asked_rr_scale(), None);
        crate::dlss::ask_rr_scale(prev);
    }

    #[test]
    fn layout_undefined_and_specular_mv_format_guards() {
        assert!(is_layout_undefined(Some(crate::barriers::LAYOUT_UNDEFINED)));
        assert!(!is_layout_undefined(Some(0)));
        assert!(!is_layout_undefined(None));
        assert!(specular_mv_allowed(16));
        assert!(specular_mv_allowed(34));
        assert!(!specular_mv_allowed(28));
    }

    #[test]
    fn pressure_grace_waits_120_frames_and_resets_on_recovery() {
        let mut g = PressureGrace::default();
        for _ in 0..(PRESSURE_GRACE_FRAMES - 1) {
            assert!(!g.should_shed(Some(ROOM_TO_KEEP - 1)));
        }
        assert!(g.should_shed(Some(ROOM_TO_KEEP - 1)));
        assert!(!g.should_shed(Some(ROOM_TO_KEEP)));
        for _ in 0..(PRESSURE_GRACE_FRAMES - 1) {
            assert!(!g.should_shed(Some(0)));
        }
        assert!(g.should_shed(Some(0)));
    }

    #[test]
    fn resolve_preset_matches_driver_guard_and_aliases() {
        assert_eq!(resolve_preset("", Some(57_999)), 5);
        assert_eq!(resolve_preset("", Some(58_000)), 6);
        assert_eq!(resolve_preset("", None), 6);
        assert_eq!(resolve_preset("default", Some(57_000)), 0);
        assert_eq!(resolve_preset("f", Some(59_000)), 6);
        assert_eq!(resolve_preset("f", Some(57_200)), 5);
        assert_eq!(resolve_preset("e", Some(59_000)), 5);
    }
}

/// Experimental DLSS Ray Reconstruction reflection-denoiser bypass (`LARP_RR_REFLECTION_BYPASS=auto|on|off`)
/// and aliased reflection-tile double-free guard (`50-larp-nerr c2a97eb`, `2d931a1`).
///
/// The retail guest binary hook itself lives in `apps/larp` (see Cross-Lane Coordinator Integration Notes);
/// this module exposes the shared mode parser, state-transition logic, and aliased-tile cleaner.
pub mod reflection_bypass {
    use std::sync::OnceLock;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Mode {
        Auto,
        On,
        Off,
    }

    impl Mode {
        pub fn parse(value: Option<&str>) -> Self {
            match value.unwrap_or("auto").trim().to_ascii_lowercase().as_str() {
                "auto" => Self::Auto,
                "on" | "1" | "true" | "yes" => Self::On,
                "off" | "0" | "false" | "no" => Self::Off,
                other => {
                    tracing::warn!(other, "LARP_RR_REFLECTION_BYPASS: unrecognized mode, leaving native filtering on");
                    Self::Off
                }
            }
        }

        pub fn current() -> Self {
            static MODE: OnceLock<Mode> = OnceLock::new();
            *MODE.get_or_init(|| Self::parse(std::env::var("LARP_RR_REFLECTION_BYPASS").ok().as_deref()))
        }

        pub fn active(self) -> bool {
            match self {
                Self::Auto => crate::dlss::ray_reconstruction_has_history(),
                Self::On => crate::dlss::ray_reconstruction_active(),
                Self::Off => false,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Settings {
        pub denoise: u8,
        pub counts: [i32; 3],
    }

    pub const RAW: Settings = Settings { denoise: 0, counts: [1, 1, 0] };

    /// Updates saved native reflection settings across bypass enter/exit while preserving
    /// any live quality changes written by the title while bypass was active (`50-larp-nerr c2a97eb`).
    pub fn update(saved: &mut Option<Settings>, live: Settings, active: bool) -> Settings {
        if let Some(previous) = saved {
            if live.denoise != RAW.denoise {
                previous.denoise = live.denoise;
            }
            for (i, value) in live.counts.into_iter().enumerate() {
                if value != RAW.counts[i] {
                    previous.counts[i] = value;
                }
            }
        }
        if active {
            saved.get_or_insert(live);
            RAW
        } else {
            saved.take().unwrap_or(live)
        }
    }

    /// Retail reflection-tile handle pair offsets (`50-larp-nerr 2d931a1`):
    /// both slot pairs are released unconditionally on teardown, so identical non-zero
    /// aliased handles in pair A must be zeroed before teardown even if `Auto` never armed.
    pub const TILE_PAIRS: [(usize, usize); 2] = [(0x0876_E640, 0x0876_E680), (0x0876_E660, 0x0876_E6A0)];

    /// Zeroes the first slot of each matching non-zero aliased handle pair (`50-larp-nerr 2d931a1`).
    ///
    /// # Safety
    /// `base + offset` for each pair in [`TILE_PAIRS`] must point to three aligned writable `u64` slots.
    pub unsafe fn clear_tile_aliases(base: usize) {
        for (a, b) in TILE_PAIRS {
            for i in 0..3 {
                let slot = |offset: usize| (base + offset + i * size_of::<u64>()) as *mut u64;
                // SAFETY: caller guarantees mapped retail arrays at teardown entry.
                unsafe {
                    let handle = slot(a).read_volatile();
                    if handle != 0 && handle == slot(b).read_volatile() {
                        slot(a).write_volatile(0);
                    }
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const STOCK: Settings = Settings { denoise: 1, counts: [8, 16, 2] };

        #[test]
        fn mode_parsing_and_fallback_settings_update() {
            assert_eq!(Mode::parse(None), Mode::Auto);
            assert_eq!(Mode::parse(Some(" Auto ")), Mode::Auto);
            assert_eq!(Mode::parse(Some("on")), Mode::On);
            assert_eq!(Mode::parse(Some("1")), Mode::On);
            assert_eq!(Mode::parse(Some("off")), Mode::Off);
            assert_eq!(Mode::parse(Some("bogus")), Mode::Off);

            let mut saved = None;
            assert_eq!(update(&mut saved, STOCK, false), STOCK);
            assert_eq!(update(&mut saved, STOCK, true), RAW);
            // Title changes quality tier while bypass active.
            let changed = Settings { counts: [4, 1, 0], ..RAW };
            assert_eq!(update(&mut saved, changed, true), RAW);
            let live = Settings { counts: [1, 1, 3], ..RAW };
            assert_eq!(update(&mut saved, live, false), Settings { counts: [4, 16, 3], ..STOCK });
            assert_eq!(saved, None);
        }

        #[test]
        fn clear_tile_aliases_only_zeroes_duplicate_handles() {
            let mut memory = [0u64; 16];
            let base = memory.as_mut_ptr() as usize - TILE_PAIRS[0].0;
            memory.copy_from_slice(&[1, 2, 3, 9, 4, 5, 6, 9, 1, 0, 2, 9, 0, 5, 6, 9]);
            // SAFETY: `memory` covers all 4 three-slot arrays relative to `base`.
            unsafe {
                clear_tile_aliases(base);
                clear_tile_aliases(base);
            }
            assert_eq!(memory, [0, 2, 3, 9, 4, 0, 0, 9, 1, 0, 2, 9, 0, 5, 6, 9]);
        }

        #[test]
        fn detach_guides_immediately_on_dlss_exit_or_idle_pressure() {
            assert!(crate::rr::should_detach_guides(false, true, false));
            assert!(crate::rr::should_detach_guides(false, false, false));
            assert!(crate::rr::should_detach_guides(true, false, true));
            assert!(!crate::rr::should_detach_guides(true, true, true));
            assert!(!crate::rr::should_detach_guides(true, false, false));
        }
    }
}
