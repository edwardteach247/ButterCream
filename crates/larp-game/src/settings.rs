//! The title's graphics settings the layer offers the player (the
//! settings file and the menu over the game, `larp_hle::settings`):
//! where each lies in the title's settings block, its type, the values
//! offered, and when a change reaches the picture.
//!
//! The block (0x6F8 bytes) is the one `frame_settings_mgr_apply` takes
//! and makes current: a profile part at +0x10 and the system part at
//! +0x450, whose graphics part is at +0x460, its advanced graphics part
//! at +0x4E0 and its video part at +0x628. Offsets here are of the
//! block, as read in the title's code.

/// The size of a settings block.
pub const BLOCK_SIZE: usize = 0x6F8;

/// How a field is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// One byte, 0 or 1.
    Bool,
    U32,
    I32,
    F32,
}

/// What an option sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// A field of the title's settings block, at this offset.
    Field { at: usize, kind: Kind },
    /// The render size while an upscaler of ours answers the title's, as
    /// a part of the output size (`apps/larp` `fsr_render_size`).
    UpscalerScale,
    /// The driver's low latency mode (`larp_gpu::reflex`): 0 off, 1 on,
    /// 2 on with boost.
    Reflex,
    /// AMD Radeon Anti-Lag 2 (`larp_gpu::antilag`): 0 off, 1 on.
    AntiLag2,
    /// What answers the title's upscaler (`larp_gpu::dlss`): 0 the
    /// title's own, 1 DLSS, 2 FSR.
    Upscaler,
    /// Which AMD FSR upscaler version (`larp_gpu::fsr`): 3 FSR 3.1, 4 AMD FSR 4,
    /// 5 Cyboman Exact, 6 Cyboman Lite Exact.
    FsrVersion,
    /// The upscaled picture's sharpening (`larp_gpu::sharpen`): 0 off
    /// to 1.
    Sharpening,
    /// Live exposure brightness offset in EV (`larp_gpu::planes`): -2.0 to +2.0.
    Exposure,
    /// HDR10 PQ / scRGB output enable (`larp_gpu::hdr`): 0 off, 1 on.
    Hdr,
    /// Live SDR UI paper-white luminance in nits under HDR (`larp_gpu::hdr`): 80 to 2000 (auto = Windows SDR white).
    HdrPaperWhite,
    /// Minimum black-floor HDR luminance override in nits (`larp_gpu::hdr`): auto (EDID), else 0.0..=0.1.
    HdrMinNits,
    /// Peak HDR luminance override in nits (`larp_gpu::hdr`): 0 auto (EDID), else 200..=10000.
    HdrMaxNits,
    /// Max full-frame HDR luminance override in nits (`larp_gpu::hdr`): 0 auto (EDID), else 100..=10000.
    HdrFullFrameNits,
    /// Native RenoDX pre-HUD HDR tone mapping setting (`larp_gpu::tonemap::Field`),
    /// field 0 tone mapper (-1 off, 0 game, 1 renodrt, 2 aces, 3 dice, 4 reinhard).
    HdrTonemap { field: u8 },
    HudPlacement,
    HudScale,
    /// The pictures frame generation makes to each of the title's frames
    /// (`larp_gpu::dlssfg`): 0 none, 1 to 3.
    FrameGeneration,
    /// What generates them (`larp_gpu::dlssfg`): 1 DLSS, 2 FSR.
    FrameGenerator,
    /// The levels below the title's choice every streamed texture is asked
    /// for (`larp_gpu::cardmem` `ask_texture_drop`): 0 to 3.
    TextureDetail,
    /// Cap on kept mip-stream textures (`larp_gpu::mips::set_kept_mips_cap`):
    /// `None` = auto (`target/24` clamped 128..1024 MiB), `-1.0` = no cap, else MiB.
    TextureCache,
    /// Ray tracing preset (`LARP_RAY_TRACING`): 0 off, 1 reduced (RT shadows off), 2 full.
    RayTracing,
    /// Independent distant RT shadows toggle (`LARP_DISTANT_RT_SHADOWS`): 0 off, 1 on (default on).
    DistantRtShadows,
    /// Full-resolution ray-traced reflections (`LARP_REFLECTION_RESOLUTION`): 0 half (stock), 1 full.
    ReflectionResolution,
    /// Opt-in full-size car paint (layer 0) reflections at GI High (build 1.0.2.1 only):
    /// 0 off (stock half-res), 1 on (`0,1,1` shifts, glass/water stay half-res).
    FullSizeReflections,
    /// Opt-in player-supplied FSR 4 INT8 upscaler staging (`LARP_FSR4_INT8`): 0 off, 1 on.
    Fsr4Int8,
    /// AMD Ray Regeneration / WrongGPU DLSS-RR backend (`larp_gpu::rr`, `LARP_RR`): 0 off, 1 auto, 2 fsr, 3 wronggpu.
    RayReconstruction,
    /// WrongGPU clean-room DLSS Model M Super Resolution (`larp_gpu::rr::wronggpu_sr`, `LARP_WRONGGPU_SR`): 0 off, 1 on.
    WrongGpuSr,
    /// Graphics preset (`LARP_GRAPHICS`): 0 default, 1 ultra.
    Graphics,
    /// Keyboard button prompt icons (`LARP_KEY_ICONS`): 0 off, 1 on.
    KeyIcons,
    /// Opt-in RTX 40 multi-frame-generation unlock (`larp_gpu::mfg_unlock`): 0 off, 1 on.
    MfgUnlock,
    /// Opt-in external `MFGUnlocker.dll` loader (`larp_gpu::mfg_unlocker`): 0 off, 1 on.
    MfgUnlocker,
    /// Opt-in NVAPI CPU-Visible VRAM (CVV) for NVIDIA GPUs with Resizable BAR /
    /// expanded BAR1 (> 256 MiB) when D3D12 `GPU_UPLOAD` is unavailable: 0 off, 1 on.
    NvapiCvv,
    /// The title's first-person view (`larp_hle::firstperson`): 0 off,
    /// 1 on.
    FirstPerson,
    /// Pause menu Exit Game clean shutdown (`larp_hle::exitgame`): 0 off, 1 on.
    ExitGame,
    /// DualSense adaptive trigger strength percentage (`25..=100`, default `100`).
    DsTriggerStrength,
    /// VRR auto / explicit frame cap (`larp_gpu::framecap`): 0 off, -1 auto, else FPS.
    FrameCap,
    /// Smooth p90 frame pacing (`larp_gpu::framecap`): 0 cap-only, 1 smooth.
    FramePacing,
    /// Target monitor index (`larp_gpu::monitor`): 0 primary, 1..=4 monitor number.
    Monitor,
    /// The gameplay camera's horizontal field of view at 16:9 in one view,
    /// degrees (`larp_hle::fov`).
    Fov(FovView),
    /// Live draw-distance scale (`LARP_DRAW_SCALE`): scales `lod_scale`, `grass_lod`,
    /// and inverse `small_cull_threshold` live.
    DrawScale,
    /// Live ambient pedestrian & scenario spawn density (`larp_hle::population`, `LARP_CROWD_DENSITY`).
    CrowdDensity,
    /// Live road & parked vehicle spawn density (`larp_hle::population`, `LARP_TRAFFIC_DENSITY`).
    TrafficDensity,
    /// Display language for the layer's menu, overlay and advisor
    /// (`larp_core::i18n`): index into `LANGUAGE_TAGS`, or `None` for auto.
    Language,
    /// A size, two u32 fields of the title's settings block: the width at
    /// `width_at`, the height at `height_at`. Its choices' values are
    /// [`size`]'s.
    OutputSize { width_at: usize, height_at: usize },
}

impl Target {
    /// The text of what the layer does with one of its own options left
    /// at default; `None` for a field of the title's, whose default is the
    /// title's value.
    pub const fn layer_default(self) -> Option<&'static str> {
        match self {
            Target::Field { .. } | Target::OutputSize { .. } => None,
            Target::Upscaler => Some("DLSS where the card has it, else FSR"),
            Target::FsrVersion => Some("auto"),
            Target::UpscalerScale => Some("performance"),
            Target::Sharpening => Some("off"),
            Target::Exposure => Some("0.0 EV"),
            Target::Hdr => Some("off"),
            Target::HdrPaperWhite => Some("Windows SDR white"),
            Target::HdrMinNits => Some("auto"),
            Target::HdrMaxNits => Some("auto"),
            Target::HdrFullFrameNits => Some("auto"),
            Target::HdrTonemap { field: 0 } => Some("off"),
            Target::HdrTonemap { field: 1 } => Some("the display's peak"),
            Target::HdrTonemap { .. } => Some("neutral (RenoDRT Reference preset)"),
            Target::HudPlacement => Some("centered"),
            Target::HudScale => Some("100%"),
            Target::Reflex => Some("on (NVIDIA)"),
            Target::AntiLag2 => Some("off"),
            Target::FrameGeneration => Some("off"),
            Target::FrameGenerator => Some("DLSS where the card has it, else FSR"),
            Target::TextureDetail => Some("full"),
            Target::TextureCache => Some("auto"),
            Target::RayTracing => Some("full"),
            Target::DistantRtShadows => Some("on"),
            Target::ReflectionResolution => Some("half"),
            Target::FullSizeReflections => Some("off"),
            Target::Fsr4Int8 => Some("off"),
            Target::RayReconstruction => Some("off"),
            Target::WrongGpuSr => Some("off"),
            Target::Graphics => Some("default"),
            Target::KeyIcons => Some("on"),
            Target::NvapiCvv => Some("off"),
            Target::MfgUnlock => Some("off"),
            Target::MfgUnlocker => Some("off"),
            Target::Language => Some("auto"),
            Target::FirstPerson => Some("off"),
            Target::Fov(_) => Some("title"),
            Target::DrawScale => Some("100%"),
            Target::CrowdDensity => Some("100%"),
            Target::TrafficDensity => Some("100%"),
            Target::ExitGame => Some("off"),
            Target::DsTriggerStrength => Some("100%"),
            Target::FrameCap => Some("off"),
            Target::FramePacing => Some("cap"),
            Target::Monitor => Some("primary"),
        }
    }

    /// Whether it sets fields of the title's settings block (else it is one
    /// of the layer's own options).
    pub const fn in_block(self) -> bool {
        match self {
            Target::Field { .. } | Target::OutputSize { .. } => true,
            Target::UpscalerScale
            | Target::Reflex
            | Target::AntiLag2
            | Target::Upscaler
            | Target::FsrVersion
            | Target::Sharpening
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::Hdr
            | Target::HdrPaperWhite
            | Target::HdrMinNits
            | Target::HdrMaxNits
            | Target::HdrFullFrameNits
            | Target::HdrTonemap { .. }
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::TextureCache
            | Target::RayTracing
            | Target::DistantRtShadows
            | Target::ReflectionResolution
            | Target::FullSizeReflections
            | Target::Fsr4Int8
            | Target::RayReconstruction
            | Target::WrongGpuSr
            | Target::Graphics
            | Target::KeyIcons
            | Target::NvapiCvv
            | Target::MfgUnlock
            | Target::MfgUnlocker
            | Target::FirstPerson
            | Target::Fov(_)
            | Target::DrawScale
            | Target::CrowdDensity
            | Target::TrafficDensity
            | Target::ExitGame
            | Target::DsTriggerStrength
            | Target::FrameCap
            | Target::FramePacing
            | Target::Monitor
            | Target::Language => false,
        }
    }
}

/// The gameplay views that each have a field of view of their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FovView {
    ThirdOnFoot,
    ThirdVehicle,
    FirstOnFoot,
    FirstVehicle,
}

/// A size as one number, a [`Choice`]'s value for [`Target::OutputSize`]:
/// width x 65536 + height. Both sides are below 65536, so the number is
/// below 2^32 and an f64 holds it exactly; [`size_of`] gives the two back.
pub const fn size(width: u32, height: u32) -> f64 {
    (width as u64 * 65536 + height as u64) as f64
}

/// The width and the height of a number made by [`size`].
pub fn size_of(v: f64) -> (u32, u32) {
    let n = v as u64;
    ((n >> 16) as u32, (n & 0xFFFF) as u32)
}

/// The five 16:9 output sizes in the title's own fixed mode list. Any other
/// listed resolution (ultrawide `3440x1440` or 16:10 sizes) goes through
/// `hooks::ultrawide_output` native mode + UI pool patching.
pub const TITLE_SIZES: [(u32, u32); 5] = [
    (3840, 2160),
    (2560, 1440),
    (1920, 1080),
    (1664, 936),
    (1280, 720),
];

/// Whether `(width, height)` is one of the title's own fixed 16:9 sizes.
pub fn title_lists(width: u32, height: u32) -> bool {
    TITLE_SIZES.contains(&(width, height))
}

/// The largest size the title's UI plane (its second set of back buffers) gets
/// for a `width` x `height` output, for the back-buffer budget (from `01-vodka`
/// `larp-game/src/settings.rs`, GPL-3.0-or-later): `3840x2160` for the sizes
/// it lists; for any other, the size laid out at default HUD scale.
pub fn ui_plane(width: u32, height: u32) -> (u32, u32) {
    if width == 0 || height == 0 || title_lists(width, height) {
        return (3840, 2160);
    }
    let (w, h) = (f64::from(width), f64::from(height));
    let mut k = (2160.0 / h)
        .max(3840.0 / w)
        .max(1.0)
        .min(16384.0 / w.max(h));
    if (k - 1.0).abs() <= 1e-3 {
        if u64::from(width) * 9 == u64::from(height) * 16 {
            return (width, height);
        }
        k = 1.01;
    }
    ((w * k).round() as u32, (h * k).round() as u32)
}

/// When a changed value reaches the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    /// While it runs: the title does not list the field among those
    /// whose change needs a restart (`frame_settings_needs_restart_cmp`),
    /// and the change goes the way the title's own changes go (its
    /// settings manager's set, then its commit at the manager's update).
    Now,
    /// While it runs, by the title's frame reset: the title lists the
    /// field among those whose change it keeps apart
    /// (`frame_settings_needs_restart_cmp`). Its settings manager's set
    /// puts such a change into its restart-pending block and asks for a
    /// frame reset; at the next frame boundary the render thread commits
    /// the block, gives the alias pool back, runs the 48 callbacks that
    /// make the targets, pools and passes again from the current
    /// settings, and builds the pool anew (the frame reset).
    /// The change goes to the same set as one that takes
    /// effect at once.
    Reset,
    /// At the next start, for the reason given: the field's only reader
    /// runs once.
    Start(&'static str),
}

/// The page of the menu and the section of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    /// Fields whose effect was read in the title's code, and the layer's
    /// own option.
    Picture,
    /// Fields the title reads whose effect on this host is not known.
    Untested,
}

/// One value offered: its text in the file and the menu, and the number
/// stored (as the field's kind; for one of the layer's own options, as its
/// [`Target`] says).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub text: &'static str,
    pub value: f64,
}

/// One option of the file and the menu.
#[derive(Debug, Clone, Copy)]
pub struct Setting {
    /// The file's key (ours, not the title's).
    pub key: &'static str,
    pub page: Page,
    pub label: &'static str,
    /// What it does, in one line.
    pub about: &'static str,
    pub target: Target,
    pub choices: &'static [Choice],
    pub when: When,
    /// An environment variable that sets the same thing and wins over
    /// the file.
    pub env: Option<&'static str>,
}

const fn c(text: &'static str, value: f64) -> Choice {
    Choice { text, value }
}

const SWITCH: &[Choice] = &[c("off", 0.0), c("on", 1.0)];
const DRAW_SCALE: &[Choice] = &[
    c("20%", 0.20),
    c("30%", 0.30),
    c("40%", 0.40),
    c("50%", 0.50),
    c("60%", 0.60),
    c("70%", 0.70),
    c("80%", 0.80),
    c("90%", 0.90),
    c("100%", 1.0),
    c("125%", 1.25),
    c("150%", 1.50),
];
const DENSITY_SCALE: &[Choice] = &[
    c("0%", 0.0),
    c("10%", 0.10),
    c("25%", 0.25),
    c("40%", 0.40),
    c("50%", 0.50),
    c("65%", 0.65),
    c("75%", 0.75),
    c("85%", 0.85),
    c("100%", 1.0),
    c("125%", 1.25),
    c("150%", 1.50),
];
/// Horizontal degrees at 16:9; `default` (the title's own, about 79) stays selectable,
/// with `70` and `75` added for tighter cinematic/ultrawide preferences (`Q-2.3`).
const FOV: &[Choice] = &[
    c("70", 70.0),
    c("75", 75.0),
    c("80", 80.0),
    c("85", 85.0),
    c("90", 90.0),
    c("95", 95.0),
    c("100", 100.0),
    c("105", 105.0),
    c("110", 110.0),
    c("115", 115.0),
    c("120", 120.0),
];

const fn fov(key: &'static str, label: &'static str, about: &'static str, view: FovView) -> Setting {
    Setting {
        key,
        page: Page::Picture,
        label,
        about,
        target: Target::Fov(view),
        choices: FOV,
        when: When::Now,
        env: None,
    }
}

/// The title's quality levels (its enum table at RVA `0x6D70D18` also has
/// Custom 4 and Special 5, which are not offered).
const QUALITY: &[Choice] = &[c("low", 0.0), c("medium", 1.0), c("high", 2.0), c("ultra", 3.0)];
/// Three-tier quality table (`0..=2`: low, medium, high).
const QUALITY_TO_HIGH: &[Choice] = &[c("low", 0.0), c("medium", 1.0), c("high", 2.0)];
/// Sun shadow map tiers (`+0x4A0`): raw `1` (1280) is smaller than raw `0` (1536),
/// so order choices monotonically by resolution (1280 -> 1536 -> 2048 -> 4096).
const DIRECTIONAL_SHADOW_QUALITY: &[Choice] = &[c("low", 1.0), c("medium", 0.0), c("high", 2.0), c("ultra", 3.0)];
/// Normalized `[0.0..=1.0]` float quality scale (values above `1.0` are clamped by the title).
const UNIT_FLOAT: &[Choice] = &[c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0)];
/// Ray-tracing structure quality also offers level 4 (`ultra+`, `13-larp-rt` / `sov87/larp-rt-ultra`).
const BVH_QUALITY: &[Choice] = &[c("low", 0.0), c("medium", 1.0), c("high", 2.0), c("ultra", 3.0), c("ultra+", 4.0)];

/// Clamps values for `CSettingsManager` fields whose title readers misbehave on
/// out-of-range inputs (`+0x59C`, `+0x5BC`, `+0x4B0`, `+0x50C`, `+0x614`).
pub fn clamp_field_value(at: usize, kind: Kind, v: f64) -> f64 {
    if !v.is_finite() {
        return if matches!(
            (at, kind),
            (0x59c, Kind::I32)
                | (0x5bc, Kind::I32)
                | (0x4b0, Kind::I32)
                | (0x50c, Kind::F32)
                | (0x614, Kind::F32)
        ) {
            0.0
        } else {
            v
        };
    }
    match (at, kind) {
        (0x59c, Kind::I32) | (0x5bc, Kind::I32) => v.round().clamp(0.0, 2.0),
        (0x4b0, Kind::I32) => v.round().clamp(0.0, 3.0),
        (0x50c, Kind::F32) | (0x614, Kind::F32) => v.clamp(0.0, 1.0),
        _ => v,
    }
}

/// Raster backup shadow settings replaced when full RT shadows are active:
/// `+0x4A0 = 1` (1280, smallest directional map) and `+0x4B8 = 0` (lowest local).
pub fn rt_shadow_raster_backup(key: &str) -> Option<(&'static str, f64)> {
    match key {
        "directional_shadow_quality" => Some(("low", 1.0)),
        "local_shadow_quality" => Some(("low", 0.0)),
        _ => None,
    }
}
/// Nits for the title's native HDR peak brightness (`+0x484`).
const HDR_PEAKS: &[Choice] = &[
    c("400", 400.0),
    c("500", 500.0),
    c("600", 600.0),
    c("700", 700.0),
    c("800", 800.0),
    c("900", 900.0),
    c("1000", 1000.0),
    c("1100", 1100.0),
    c("1200", 1200.0),
    c("1300", 1300.0),
    c("1400", 1400.0),
    c("1500", 1500.0),
    c("1600", 1600.0),
    c("1700", 1700.0),
    c("1800", 1800.0),
    c("1900", 1900.0),
    c("2000", 2000.0),
    c("2500", 2500.0),
    c("3000", 3000.0),
    c("4000", 4000.0),
];
/// The title's 0..=100 native HDR black-level / brightness sliders (`+0x488`, `+0x474`), steps of 5.
const HDR_LEVELS: &[Choice] = &[
    c("0", 0.0),
    c("5", 5.0),
    c("10", 10.0),
    c("15", 15.0),
    c("20", 20.0),
    c("25", 25.0),
    c("30", 30.0),
    c("35", 35.0),
    c("40", 40.0),
    c("45", 45.0),
    c("50", 50.0),
    c("55", 55.0),
    c("60", 60.0),
    c("65", 65.0),
    c("70", 70.0),
    c("75", 75.0),
    c("80", 80.0),
    c("85", 85.0),
    c("90", 90.0),
    c("95", 95.0),
    c("100", 100.0),
];

const fn field(at: usize, kind: Kind) -> Target {
    Target::Field { at, kind }
}

/// Why `shadow_alpha_tinted_shadows` waits for the next start (`62-linkoarts aaa1a95`):
/// the title builds the tinted-shadow texture only at startup or frame reset (switching live crashed at `+0x7b5799`).
const TINTED_SHADOW_AT_START: &str = "the title makes its texture only at the start or a frame reset";

/// Why untested switches of a dedicated pass or target size wait for the next start (`62-linkoarts aaa1a95`/`3aac215`).
const PASS_AT_START: &str = "a pass or a buffer the title may make only at the start";

const fn untested(
    key: &'static str,
    label: &'static str,
    about: &'static str,
    at: usize,
    kind: Kind,
    choices: &'static [Choice],
    when: When,
) -> Setting {
    Setting { key, page: Page::Untested, label, about, target: field(at, kind), choices, when, env: None }
}

/// Every option, in the order of the file and the menu. Left out of the
/// title's graphics, advanced graphics and video parts: what the layer's
/// presentation decides on this host (adapter and output, the other
/// resolutions, refresh rate, the window, triple buffering). HDR output,
/// UI paper white and peak luminance are configured via the layer's own
/// HDR controls (`Target::{Hdr, HdrPaperWhite, HdrMaxNits}`).
pub const SETTINGS: &[Setting] = &[
    Setting {
        key: "language",
        page: Page::Picture,
        label: "Language",
        about: "Display language for the menu, performance overlay and advisor. Takes effect immediately.",
        target: Target::Language,
        choices: &[
            c("en", 0.0),
            c("de", 1.0),
            c("fr", 2.0),
            c("pl", 3.0),
            c("tr", 4.0),
            c("zh-CN", 5.0),
            c("zh-TW", 6.0),
            c("es", 7.0),
            c("pt-BR", 8.0),
            c("it", 9.0),
            c("ja", 10.0),
            c("ko", 11.0),
            c("ru", 12.0),
            c("vi", 13.0),
        ],
        when: When::Now,
        env: Some("LARP_LANGUAGE"),
    },
    Setting {
        key: "resolution",
        page: Page::Picture,
        label: "Resolution",
        about: "Output size the title renders at: its window, its back buffers and the targets sized from the output (the render size is a part of it).",
        // video.resolutionFullscreen: frame_settings_fill_device_cfg copies
        // it into the device config and takes the mode of that size from
        // the title's own fixed list (these five sizes; one not in it
        // becomes a listed one there, while the frame resets take the
        // setting as it is). rdev_init makes the window and the back
        // buffers at the config's size, once; nothing makes the back
        // buffers again for a changed size.
        target: Target::OutputSize { width_at: 0x654, height_at: 0x658 },
        choices: &[
            c("7680x1440", size(7680, 1440)),
            c("5760x1080", size(5760, 1080)),
            c("5120x2880", size(5120, 2880)),
            c("5120x2160", size(5120, 2160)),
            c("3840x2400", size(3840, 2400)),
            c("3840x2160", size(3840, 2160)),
            c("3840x1200", size(3840, 1200)),
            c("3440x1440", size(3440, 1440)),
            c("3200x2000", size(3200, 2000)),
            c("3200x1800", size(3200, 1800)),
            c("2880x1800", size(2880, 1800)),
            c("2560x1600", size(2560, 1600)),
            c("2560x1440", size(2560, 1440)),
            c("1920x1200", size(1920, 1200)),
            c("1920x1080", size(1920, 1080)),
            c("1680x1050", size(1680, 1050)),
            c("1664x936", size(1664, 936)),
            c("1280x800", size(1280, 800)),
            c("1280x720", size(1280, 720)),
            c("1024x576", size(1024, 576)),
            c("960x540", size(960, 540)),
        ],
        when: When::Reset,
        env: Some("LARP_RESOLUTION"),
    },
    Setting {
        key: "frame_rate",
        page: Page::Picture,
        label: "Frame-rate cap",
        about: "Frames a second the title aims for: the frame interval it asks for and the least step of its game clock.",
        // video.frameRateLimit: frame_settings_apply_display_q makes the
        // target interval and the game timer's least step from it at
        // every apply.
        target: field(0x660, Kind::U32),
        choices: &[
            c("30", 30.0),
            c("40", 40.0),
            c("60", 60.0),
            c("72", 72.0),
            c("90", 90.0),
            c("92", 92.0),
            c("116", 116.0),
            c("120", 120.0),
            c("138", 138.0),
            c("144", 144.0),
            c("158", 158.0),
            c("165", 165.0),
            c("224", 224.0),
            c("240", 240.0),
            c("uncapped", 1000.0),
        ],
        when: When::Now,
        env: Some("LARP_FRAME_RATE"),
    },
    Setting {
        key: "upscaler",
        page: Page::Picture,
        label: "Upscaler",
        about: "What upscales the picture: NVIDIA DLSS, AMD FSR (FSR 4 on the AMD cards that have it, else FSR 3.1), DittoSR (dittosr\\ beside larp.exe, or LARP_DITTOSR_PATH), NVIDIA DLSS Ray Reconstruction (dlss-rr), or Intel XeSS (xess\\ beside larp.exe, or LARP_XESS_PATH), in place of the title's own TAAU (off).",
        target: Target::Upscaler,
        choices: &[c("off", 0.0), c("dlss", 1.0), c("fsr", 2.0), c("dittosr", 3.0), c("dlss-rr", 4.0), c("xess", 5.0)],
        when: When::Reset,
        env: Some("LARP_UPSCALER"),
    },
    Setting {
        key: "fsr_version",
        page: Page::Picture,
        label: "FSR version",
        about: "Selects FSR 3.1, AMD FSR 4, Cyboman Exact, or Cyboman Lite Exact. Default uses Cyboman Lite Exact when available, otherwise the newest AMD FSR version supported.",
        target: Target::FsrVersion,
        choices: &[
            c("fsr3", 3.0),
            c("fsr4", 4.0),
            c("cyboman_exact", 5.0),
            c("cyboman_lite_exact", 6.0),
        ],
        when: When::Reset,
        env: Some("LARP_FSR_VERSION"),
    },
    Setting {
        key: "upscaler_mode",
        page: Page::Picture,
        label: "Upscaler mode",
        about: "Render size while DLSS, FSR or DittoSR upscales, each side as a part of the output's: native 1 (anti-aliasing alone, Series X only), ultra quality 0.77, quality 0.667, balanced 0.58, performance 0.5, ultra performance 0.333, to the nearest multiple of 16 pixels.",
        target: Target::UpscalerScale,
        choices: &[
            c("native", 1.0),
            c("ultra quality", 0.77),
            c("quality", 2.0 / 3.0),
            c("balanced", 0.58),
            c("performance", 0.5),
            c("ultra performance", 1.0 / 3.0),
        ],
        when: When::Reset,
        env: Some("LARP_UPSCALER_SCALE"),
    },
    Setting {
        key: "upscaler_sharpening",
        page: Page::Picture,
        label: "Upscaler sharpening",
        about: "Sharpening of the picture: FSR's own under FSR, AMD FidelityFX RCAS (default; also accepts LARP_SHARPEN_MODE=cas) under DLSS, DLSS-RR and the title's own TAAU (upscaler = off, before HUD compositing). DittoSR sharpens by its own dittosr.ini (sharpness).",
        target: Target::Sharpening,
        choices: &[
            c("off", 0.0),
            c("0.1", 0.1),
            c("0.2", 0.2),
            c("0.3", 0.3),
            c("0.4", 0.4),
            c("0.5", 0.5),
            c("0.6", 0.6),
            c("0.7", 0.7),
            c("0.8", 0.8),
            c("0.9", 0.9),
            c("1", 1.0),
        ],
        when: When::Now,
        env: Some("LARP_SHARPENING"),
    },
    Setting {
        key: "hud_placement",
        page: Page::Picture,
        label: "HUD placement",
        about: "Experimental radar placement on native ultrawide output.",
        target: Target::HudPlacement,
        choices: &[c("centered", 0.0), c("screen edges", 1.0)],
        when: When::Now,
        env: Some("LARP_HUD_PLACEMENT"),
    },
    Setting {
        key: "hud_scale",
        page: Page::Picture,
        label: "HUD scale",
        about: "Experimental radar size, anchored at the bottom left.",
        target: Target::HudScale,
        choices: &[c("50%", 0.5), c("75%", 0.75), c("100%", 1.0), c("125%", 1.25), c("150%", 1.5)],
        when: When::Now,
        env: Some("LARP_HUD_SCALE"),
    },
    Setting {
        key: "exposure",
        page: Page::Picture,
        label: "Exposure (EV)",
        about: "Live brightness offset in EV for the finished picture (-2.0 to +2.0 EV). Works immediately without restarting.",
        target: Target::Exposure,
        choices: &[
            c("-2.0", -2.0),
            c("-1.5", -1.5),
            c("-1.0", -1.0),
            c("-0.75", -0.75),
            c("-0.5", -0.5),
            c("-0.25", -0.25),
            c("0.0", 0.0),
            c("+0.25", 0.25),
            c("+0.5", 0.5),
            c("+0.75", 0.75),
            c("+1.0", 1.0),
            c("+1.5", 1.5),
            c("+2.0", 2.0),
        ],
        when: When::Now,
        env: Some("LARP_EXPOSURE"),
    },
    Setting {
        key: "hdr",
        page: Page::Picture,
        label: "HDR output",
        about: "HDR10 PQ / scRGB presentation when Windows HDR is enabled on the display. Takes effect at the next start.",
        target: Target::Hdr,
        choices: SWITCH,
        when: When::Start("HDR swap-chain and display luminance negotiation happen at start"),
        env: Some("LARP_HDR"),
    },
    Setting {
        key: "hdr_peak_brightness",
        page: Page::Picture,
        label: "HDR game peak brightness",
        about: "Brightest highlights rendered by the title in HDR, in nits. Set to your display's peak brightness (game default: 1000). Works immediately.",
        // graphics.hdrPeakBrightness (+0x484, u32): live HDR peak luminance in nits (`01-vodka 1c0235c`).
        target: field(0x484, Kind::U32),
        choices: HDR_PEAKS,
        when: When::Now,
        env: None,
    },
    Setting {
        key: "hdr_black_level",
        page: Page::Picture,
        label: "HDR game black level",
        about: "How dark shadows get in HDR. Lower gives deeper blacks (game default: 50). Works immediately.",
        // graphics.hdrBlackLevels (+0x488, u32): live HDR black level (`01-vodka 1c0235c`).
        target: field(0x488, Kind::U32),
        choices: HDR_LEVELS,
        when: When::Now,
        env: None,
    },
    Setting {
        key: "hdr_brightness",
        page: Page::Picture,
        label: "HDR game brightness",
        about: "Overall picture brightness in HDR while highlights stay under peak brightness (game default: 50). Works immediately.",
        // graphics.hdrIntensity (+0x474, u32): live HDR brightness (`01-vodka 1c0235c`).
        target: field(0x474, Kind::U32),
        choices: HDR_LEVELS,
        when: When::Now,
        env: None,
    },
    Setting {
        key: "hdr_paper_white",
        page: Page::Picture,
        label: "HDR UI paper white",
        about: "Brightness of SDR HUD, menus and overlay text in nits on an HDR display (80 to 2000 nits; default follows Windows SDR Content Brightness). Works immediately.",
        target: Target::HdrPaperWhite,
        choices: &[
            c("80", 80.0),
            c("100", 100.0),
            c("120", 120.0),
            c("150", 150.0),
            c("180", 180.0),
            c("200", 200.0),
            c("220", 220.0),
            c("240", 240.0),
            c("260", 260.0),
            c("300", 300.0),
            c("350", 350.0),
            c("400", 400.0),
            c("500", 500.0),
            c("600", 600.0),
            c("800", 800.0),
            c("1000", 1000.0),
            c("1500", 1500.0),
            c("2000", 2000.0),
        ],
        when: When::Now,
        env: Some("LARP_HDR_PAPER_WHITE"),
    },
    Setting {
        key: "hdr_max_nits",
        page: Page::Picture,
        label: "HDR peak brightness",
        about: "Peak HDR luminance in nits reported to the game and display metadata (auto uses Windows display EDID). Takes effect at the next start.",
        target: Target::HdrMaxNits,
        choices: &[
            c("auto", 0.0),
            c("200", 200.0),
            c("300", 300.0),
            c("400", 400.0),
            c("600", 600.0),
            c("800", 800.0),
            c("1000", 1000.0),
            c("1500", 1500.0),
            c("2000", 2000.0),
            c("4000", 4000.0),
            c("10000", 10000.0),
        ],
        when: When::Start("HDR display luminance is reported to the title once, at start"),
        env: Some("LARP_HDR_MAX_NITS"),
    },
    Setting {
        key: "hdr_tonemap",
        page: Page::Picture,
        label: "HDR tone mapper",
        about: "Native pre-HUD HDR tone mapping and grading (RenoDX). Off leaves the game's picture untouched. Requires HDR on and a tone mapper chosen at startup (takes effect at the next start if started off or in SDR); grading sliders update live once active.",
        target: Target::HdrTonemap { field: 0 },
        choices: &[
            c("off", -1.0),
            c("game", 0.0),
            c("renodrt", 1.0),
            c("aces", 2.0),
            c("dice", 3.0),
            c("reinhard", 4.0),
        ],
        when: When::Now,
        env: Some("LARP_HDR_TONEMAP"),
    },
    Setting {
        key: "hdr_peak_nits",
        page: Page::Picture,
        label: "HDR tone mapper peak",
        about: "Peak highlight luminance for the HDR tone mapper in nits (display uses Windows EDID or LARP_HDR_MAX_NITS).",
        target: Target::HdrTonemap { field: 1 },
        choices: &[
            c("display", 0.0),
            c("400", 400.0),
            c("600", 600.0),
            c("800", 800.0),
            c("1000", 1000.0),
            c("1500", 1500.0),
            c("2000", 2000.0),
            c("4000", 4000.0),
        ],
        when: When::Now,
        env: Some("LARP_HDR_PEAK_NITS"),
    },
    Setting {
        key: "hdr_game_nits",
        page: Page::Picture,
        label: "HDR scene paper white",
        about: "Scene paper white brightness in nits (203 reference; HUD uses LARP_HDR_PAPER_WHITE).",
        target: Target::HdrTonemap { field: 2 },
        choices: &[c("150", 150.0), c("175", 175.0), c("203", 203.0), c("250", 250.0), c("300", 300.0)],
        when: When::Now,
        env: Some("LARP_HDR_GAME_NITS"),
    },
    Setting {
        key: "hdr_black_floor",
        page: Page::Picture,
        label: "HDR black floor",
        about: "Lowers raised blacks toward true black without crushing shadows (OLEDs: 0.05 to 0.2).",
        target: Target::HdrTonemap { field: 11 },
        choices: &[c("0", 0.0), c("0.05", 0.05), c("0.1", 0.1), c("0.15", 0.15), c("0.2", 0.2), c("0.3", 0.3)],
        when: When::Now,
        env: Some("LARP_HDR_FLARE"),
    },
    Setting {
        key: "hdr_highlights",
        page: Page::Picture,
        label: "HDR highlights",
        about: "Highlight gain (1 neutral).",
        target: Target::HdrTonemap { field: 5 },
        choices: &[c("0.5", 0.5), c("0.75", 0.75), c("0.9", 0.9), c("1", 1.0), c("1.1", 1.1), c("1.25", 1.25), c("1.5", 1.5)],
        when: When::Now,
        env: Some("LARP_HDR_HIGHLIGHTS"),
    },
    Setting {
        key: "hdr_shadows",
        page: Page::Picture,
        label: "HDR shadows",
        about: "Shadow lift or depth (1 neutral).",
        target: Target::HdrTonemap { field: 6 },
        choices: &[c("0.5", 0.5), c("0.75", 0.75), c("0.9", 0.9), c("1", 1.0), c("1.1", 1.1), c("1.25", 1.25), c("1.5", 1.5)],
        when: When::Now,
        env: Some("LARP_HDR_SHADOWS"),
    },
    Setting {
        key: "hdr_contrast",
        page: Page::Picture,
        label: "HDR contrast",
        about: "Contrast around mid grey (1 neutral).",
        target: Target::HdrTonemap { field: 7 },
        choices: &[c("0.75", 0.75), c("0.9", 0.9), c("1", 1.0), c("1.1", 1.1), c("1.25", 1.25)],
        when: When::Now,
        env: Some("LARP_HDR_CONTRAST"),
    },
    Setting {
        key: "hdr_saturation",
        page: Page::Picture,
        label: "HDR saturation",
        about: "Global saturation (1 neutral).",
        target: Target::HdrTonemap { field: 8 },
        choices: &[c("0.75", 0.75), c("0.9", 0.9), c("1", 1.0), c("1.1", 1.1), c("1.25", 1.25)],
        when: When::Now,
        env: Some("LARP_HDR_SATURATION"),
    },
    Setting {
        key: "hdr_vignette",
        page: Page::Picture,
        label: "HDR vignette",
        about: "Game vignette strength in the tone-mapped picture (0 removed, 1 game default).",
        target: Target::HdrTonemap { field: 14 },
        choices: &[c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0)],
        when: When::Now,
        env: Some("LARP_HDR_VIGNETTE"),
    },
    Setting {
        key: "hdr_full_frame_nits",
        page: Page::Picture,
        label: "HDR full-frame brightness",
        about: "Maximum full-screen sustained HDR luminance in nits (auto uses Windows display EDID). Takes effect at the next start.",
        target: Target::HdrFullFrameNits,
        choices: &[
            c("auto", 0.0),
            c("150", 150.0),
            c("200", 200.0),
            c("250", 250.0),
            c("300", 300.0),
            c("400", 400.0),
            c("600", 600.0),
            c("800", 800.0),
            c("1000", 1000.0),
            c("1500", 1500.0),
            c("2000", 2000.0),
            c("4000", 4000.0),
        ],
        when: When::Start("HDR display luminance is reported to the title once, at start"),
        env: Some("LARP_HDR_FULL_FRAME_NITS"),
    },
    Setting {
        key: "hdr_min_nits",
        page: Page::Picture,
        label: "HDR minimum black level",
        about: "Minimum HDR black-floor luminance in nits (set 0.0000 for OLEDs; auto uses Windows display EDID). Takes effect at the next start.",
        target: Target::HdrMinNits,
        choices: &[
            c("auto", -1.0),
            c("0.0000", 0.0),
            c("0.0001", 0.0001),
            c("0.0005", 0.0005),
            c("0.001", 0.001),
            c("0.005", 0.005),
            c("0.01", 0.01),
            c("0.02", 0.02),
            c("0.05", 0.05),
            c("0.1", 0.1),
        ],
        when: When::Start("HDR display luminance is reported to the title once, at start"),
        env: Some("LARP_HDR_MIN_NITS"),
    },
    Setting {
        key: "frame_generation",
        page: Page::Picture,
        label: "Frame generation",
        about: "Pictures generated between the title's frames: 2x to 6x (FSR and DittoSR make 2x; 5x-6x need RTX 50 or opt-in MFG unlock). Needs DLSS, FSR or DittoSR upscaling.",
        target: Target::FrameGeneration,
        choices: &[c("off", 0.0), c("2x", 1.0), c("3x", 2.0), c("4x", 3.0), c("5x", 4.0), c("6x", 5.0)],
        when: When::Now,
        env: Some("LARP_FRAME_GENERATION"),
    },
    Setting {
        key: "frame_generator",
        page: Page::Picture,
        label: "Frame generator",
        about: "What generates the pictures between the title's frames: NVIDIA DLSS frame generation, AMD FSR's, MVFG (any card, up to 4x), DittoSR's, Skodar (NVIDIA Streamline FG, restart required), or Intel XeSS FG (any DX12 card, up to 4x, restart required). Each works with each upscaler.",
        target: Target::FrameGenerator,
        choices: &[c("dlss", 1.0), c("fsr", 2.0), c("mvfg", 3.0), c("ditto", 4.0), c("skodar", 5.0), c("xess", 6.0)],
        when: When::Now,
        env: Some("LARP_FRAME_GENERATOR"),
    },
    Setting {
        key: "dlss_mfg_unlock",
        page: Page::Picture,
        label: "DLSS multi frame generation",
        about: "Opt-in RTX 40 unlock: lets Streamline DLSS frame generation make 3x to 6x in memory (single-match verified; takes effect at the next start).",
        target: Target::MfgUnlock,
        choices: &[c("off", 0.0), c("on", 1.0)],
        when: When::Start("DLSS multi frame generation unlock is applied once at startup"),
        env: Some("LARP_DLSSG_UNLOCK"),
    },
    Setting {
        key: "mfg_unlocker",
        page: Page::Picture,
        label: "MFG Unlocker",
        about: "Strictly opt-in loader for third-party MFGUnlocker.dll (or winmm.dll proxy) placed in bin/mfg. Loaded at start only when enabled here or via LARP_MFG_UNLOCKER=1; its menu key defaults to F7.",
        target: Target::MfgUnlocker,
        choices: &[c("off", 0.0), c("on", 1.0)],
        when: When::Start("MFGUnlocker.dll is loaded once at startup"),
        env: Some("LARP_MFG_UNLOCKER"),
    },
    Setting {
        key: "reflex",
        page: Page::Picture,
        label: "NVIDIA Reflex",
        about: "The driver starts each frame's game tick as late as the card can take the frame, so what the pad does shows sooner. Boost also holds the card at its highest clock. NVIDIA cards.",
        target: Target::Reflex,
        choices: &[c("off", 0.0), c("on", 1.0), c("boost", 2.0)],
        when: When::Now,
        env: Some("LARP_REFLEX"),
    },
    Setting {
        key: "anti_lag2",
        page: Page::Picture,
        label: "AMD Anti-Lag 2",
        about: "AMD driver tick pacing (amdxc64.dll) so input stays fresh on GPU-bound AMD Radeon cards; integrates with FSR 3/4 frame generation.",
        target: Target::AntiLag2,
        choices: SWITCH,
        when: When::Now,
        env: Some("LARP_ANTILAG2"),
    },
    Setting {
        key: "texture_detail",
        page: Page::Picture,
        label: "Texture detail",
        about: "Streamed textures one to three levels coarser than the title asks for, at every distance: each level down takes about three quarters off the nearest textures' memory on the card. Level 3 is for 3-4 GB VRAM survival presets. For a card whose memory fills (the VRAM row of the panel, F9).",
        target: Target::TextureDetail,
        choices: &[c("full", 0.0), c("1 level down", 1.0), c("2 levels down", 2.0), c("3 levels down", 3.0)],
        when: When::Now,
        env: Some("LARP_TEXTURE_DETAIL"),
    },
    Setting {
        key: "texture_cache",
        page: Page::Picture,
        label: "Texture cache cap",
        about: "Maximum VRAM kept for cached mip-stream textures (default auto scales with VRAM target up to 1024 MiB to prevent long-session leaks; choose no cap only if you have ample VRAM headroom).",
        target: Target::TextureCache,
        choices: &[
            c("64mb", 64.0),
            c("256mb", 256.0),
            c("512mb", 512.0),
            c("1gb", 1024.0),
            c("2gb", 2048.0),
            c("4gb", 4096.0),
            c("no cap", -1.0),
        ],
        when: When::Now,
        env: Some("LARP_KEPT_MIPS_MB"),
    },
    Setting {
        key: "ray_tracing",
        page: Page::Picture,
        label: "Ray tracing",
        about: "The title's ray-traced shadows and lighting: full as the console preset has it; reduced turns its ray-traced shadows off; off turns every ray-traced switch off (faster, flatter lighting). Takes effect at the next start.",
        target: Target::RayTracing,
        choices: &[c("off", 0.0), c("reduced", 1.0), c("full", 2.0)],
        when: When::Start("local, distant, and dynamic RT shadow switches are sized once at startup"),
        env: Some("LARP_RAY_TRACING"),
    },
    Setting {
        key: "distant_rt_shadows",
        page: Page::Picture,
        label: "Distant RT shadows",
        about: "Independent toggle for the four distant ray-traced shadow compute passes (default on; off skips them without disabling close RT shadows). Takes effect at the next start.",
        target: Target::DistantRtShadows,
        choices: SWITCH,
        when: When::Start("pipeline leave-out filtering runs when pipelines load"),
        env: Some("LARP_DISTANT_RT_SHADOWS"),
    },
    Setting {
        key: "reflection_resolution",
        page: Page::Picture,
        label: "Reflection resolution (all)",
        about: "Always use full render resolution (full) instead of console half for all ray-traced reflections: eliminates glossy-floor/glass boiling while keeping native spatial filters on unless DLSS Ray Reconstruction bypasses them. Supersedes car-paint-only full-size reflections. Takes effect at the next start.",
        target: Target::ReflectionResolution,
        choices: &[c("half", 0.0), c("full", 1.0)],
        when: When::Start("the title reads its reflection profiles before the game starts"),
        env: Some("LARP_REFLECTION_RESOLUTION"),
    },
    Setting {
        key: "full_size_reflections",
        page: Page::Picture,
        label: "Car-paint full-res reflections",
        about: "At global illumination quality High: car paint reflections traced at full render size instead of half, without the title's upscale; glass and water stay half size. Superseded when Reflection resolution (all) is set to full. Game build 1.0.2.1 only.",
        target: Target::FullSizeReflections,
        choices: SWITCH,
        when: When::Start("the reflection preset and its hooks are set once, before the title starts"),
        env: None,
    },
    Setting {
        key: "fsr4_int8",
        page: Page::Picture,
        label: "FSR 4 INT8 model",
        about: "Opt-in loader for a player-supplied amd_fidelityfx_upscaler_dx12.dll placed in fsr4-int8\\ next to larp.exe (or LARP_FSR4_INT8_PATH). Never downloaded or shipped; falls back to stock FSR if missing. Takes effect at the next start.",
        target: Target::Fsr4Int8,
        choices: SWITCH,
        when: When::Start("FidelityFX DLLs are loaded once at startup"),
        env: Some("LARP_FSR4_INT8"),
    },
    Setting {
        key: "graphics",
        page: Page::Picture,
        label: "Graphics",
        about: "Ultra holds every quality setting of the title that has an ultra level (plus terrain virtual textures and alpha shadows at high) at its top tier and its ray-traced switches on, whatever the Untested page says. Keeps upscaling and densities flexible (use LARP_MAX_SETTINGS=1 for full PCMR Max). Takes effect at the next start.",
        target: Target::Graphics,
        choices: &[c("default", 0.0), c("ultra", 1.0)],
        when: When::Start("switching all quality tiers to Ultra live crashes the title (+0x4eab97e) and spikes VRAM past 12 GiB"),
        env: Some("LARP_GRAPHICS"),
    },
    Setting {
        key: "key_icons",
        page: Page::Picture,
        label: "Keyboard icons",
        about: "Key caps in place of the gamepad button pictures when prompt redrawing is installed. Takes effect when the game next loads its icons.",
        target: Target::KeyIcons,
        choices: SWITCH,
        when: When::Now,
        env: Some("LARP_KEY_ICONS"),
    },
    Setting {
        key: "nvapi_cvv",
        page: Page::Picture,
        label: "NVAPI CPU-Visible VRAM (CVV)",
        about: "Opt-in NVIDIA NVAPI CPU-visible VRAM for NVIDIA GPUs with Resizable BAR / expanded BAR1 (> 256 MiB) when D3D12 GPU_UPLOAD is unavailable (e.g. RTX 20 Turing or Windows 10 / pre-24H2 RTX 30/40/50). Off by default; takes effect on next start.",
        target: Target::NvapiCvv,
        choices: &[c("off", 0.0), c("on", 1.0)],
        when: When::Start("host GPU upload buffers are chosen once at device startup"),
        env: Some("LARP_CVV"),
    },
    Setting {
        key: "ray_reconstruction",
        page: Page::Picture,
        label: "Ray Regeneration (AMD / WrongGPU)",
        about: "ML ray-traced denoising backend for AMD GPUs: Auto (WrongGPU -> AMD FSR Ray Regen), AMD FSR Ray Regeneration (bin\\fsr\\amd_fidelityfx_denoiser_dx12.dll), or WrongGPU DLSS-RR Preset F (bin\\wronggpu\\wronggpu_runtime.dll + model.wgcm). Falls back cleanly to standard FSR if unavailable.",
        target: Target::RayReconstruction,
        choices: &[
            c("off", 0.0),
            c("auto", 1.0),
            c("fsr", 2.0),
            c("wronggpu", 3.0),
        ],
        when: When::Now,
        env: Some("LARP_RR"),
    },
    Setting {
        key: "wronggpu_sr",
        page: Page::Picture,
        label: "Model M Upscaling (WrongGPU)",
        about: "Run WrongGPU clean-room DLSS Super Resolution (Model M) on AMD RX 9000 GPUs using your locally converted nvngx_dlss.dll. Can run solo or paired with AMD FSR Ray Regeneration.",
        target: Target::WrongGpuSr,
        choices: SWITCH,
        when: When::Now,
        env: Some("LARP_WRONGGPU_SR"),
    },
    Setting {
        key: "first_person",
        page: Page::Picture,
        label: "First-person view",
        about: "The view from the character's eyes, on foot and driving (native view_state transition + 1P blink fix). F7 switches it too. Game build 1.0.2.1 only.",
        target: Target::FirstPerson,
        choices: SWITCH,
        when: When::Now,
        env: Some("LARP_FIRST_PERSON"),
    },
    fov(
        "fov_third_on_foot",
        "FOV: third person, on foot",
        "Width of the view behind the character on foot, in horizontal degrees at 16:9. Default is the title's own. Supported build only. Eased between views; scopes stay untouched.",
        FovView::ThirdOnFoot,
    ),
    fov(
        "fov_third_vehicle",
        "FOV: third person, vehicle",
        "Width of the view behind a vehicle you are in, in horizontal degrees at 16:9. Default is the title's own. Supported build only.",
        FovView::ThirdVehicle,
    ),
    fov(
        "fov_first_on_foot",
        "FOV: first person, on foot",
        "Width of the first-person view on foot, in horizontal degrees at 16:9. Default is the title's own. Supported build only.",
        FovView::FirstOnFoot,
    ),
    fov(
        "fov_first_vehicle",
        "FOV: first person, vehicle",
        "Width of the first-person view in a vehicle, in horizontal degrees at 16:9. Default is the title's own. Supported build only.",
        FovView::FirstVehicle,
    ),
    Setting {
        key: "exit_game",
        page: Page::Picture,
        label: "Pause menu Exit Game",
        about: "Shows the Exit Game item in the pause menu and cleanly shuts down the game (saving pipeline cache). Takes effect at the next start.",
        target: Target::ExitGame,
        choices: SWITCH,
        when: When::Start("the pause menu hook is installed once at start"),
        env: Some("LARP_EXIT_GAME"),
    },
    Setting {
        key: "ds_trigger_strength",
        page: Page::Picture,
        label: "DualSense trigger strength",
        about: "Scales DualSense adaptive trigger resistance and vibration intensity (25% to 100%). Takes effect live.",
        target: Target::DsTriggerStrength,
        choices: &[c("25%", 25.0), c("50%", 50.0), c("75%", 75.0), c("100%", 100.0)],
        when: When::Now,
        env: Some("LARP_DS_TRIGGER_STRENGTH"),
    },
    Setting {
        key: "frame_cap",
        page: Page::Picture,
        label: "Present frame cap",
        about: "Paces host presents: off, auto (VRR cap refresh - refresh^2/3600), or explicit FPS (30-360, FG-aware). Takes effect at the next start.",
        target: Target::FrameCap,
        choices: &[
            c("off", 0.0),
            c("auto", -1.0),
            c("20", 20.0),
            c("60", 60.0),
            c("90", 90.0),
            c("116", 116.0),
            c("120", 120.0),
            c("138", 138.0),
            c("144", 144.0),
            c("158", 158.0),
            c("165", 165.0),
            c("224", 224.0),
            c("240", 240.0),
        ],
        when: When::Start("the frame cap is initialised once before the first present"),
        env: Some("LARP_FRAME_CAP"),
    },
    Setting {
        key: "frame_pacing",
        page: Page::Picture,
        label: "Frame pacing",
        about: "cap: obey frame cap only; smooth: hold game frames to p90 of recent frames +3% to prevent FG judder. Takes effect at the next start.",
        target: Target::FramePacing,
        choices: &[c("cap", 0.0), c("smooth", 1.0)],
        when: When::Start("frame pacing mode is read before the first present"),
        env: Some("LARP_FRAME_PACING"),
    },
    Setting {
        key: "draw_scale",
        page: Page::Picture,
        label: "Draw distance scale",
        about: "Scales object and grass detail distances and raises small-object culling below 100% to cut CPU draw calls live.",
        target: Target::DrawScale,
        choices: DRAW_SCALE,
        when: When::Now,
        env: Some("LARP_DRAW_SCALE"),
    },
    Setting {
        key: "crowd_density",
        page: Page::Picture,
        label: "Crowd density",
        about: "Scales ambient pedestrian and scenario spawn density live (0% to 150%) to cut CPU AI and draw load.",
        target: Target::CrowdDensity,
        choices: DENSITY_SCALE,
        when: When::Now,
        env: Some("LARP_CROWD_DENSITY"),
    },
    Setting {
        key: "traffic_density",
        page: Page::Picture,
        label: "Traffic density",
        about: "Scales road and parked vehicle spawn density live (0% to 150%) to cut CPU simulation and draw load.",
        target: Target::TrafficDensity,
        choices: DENSITY_SCALE,
        when: When::Now,
        env: Some("LARP_TRAFFIC_DENSITY"),
    },
    Setting {
        key: "monitor",
        page: Page::Picture,
        label: "Monitor",
        about: "Display on which the game window opens (primary, or 1-4 in Windows monitor order; LARP_MONITOR also accepts \\\\.\\DISPLAYn). Takes effect at the next start.",
        target: Target::Monitor,
        choices: &[c("primary", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)],
        when: When::Start("the window is placed on its monitor once at startup"),
        env: Some("LARP_MONITOR"),
    },
    Setting {
        key: "scaling_mode",
        page: Page::Picture,
        label: "Render scale (title's)",
        about: "The title's own render size as a part of the output size; while DLSS or FSR upscales its size is used instead.",
        // advancedGraphics.scalingMode: frame_render_ratio_by_mode_q.
        target: field(0x594, Kind::I32),
        choices: &[
            c("1/1", 0.0),
            c("1/2", 1.0),
            c("2/3", 2.0),
            c("3/4", 3.0),
            c("4/5", 4.0),
            c("5/6", 5.0),
            c("7/8", 6.0),
            c("9/10", 7.0),
            c("11/12", 8.0),
            c("14/15", 9.0),
            c("29/30", 10.0),
        ],
        when: When::Reset,
        env: None,
    },
    Setting {
        key: "taa",
        page: Page::Picture,
        label: "Temporal anti-aliasing",
        about: "The title's temporal anti-aliasing: 0 turns it off, above 0 on (stays enabled by default with DLSS, FSR, or DittoSR to preserve camera jitter; set LARP_KEEP_GAME_TAA=0 to bypass automatically).",
        // graphics.taa: frame_settings_apply_sharpen_taa_fsr (> 0, == 1).
        target: field(0x4CC, Kind::I32),
        choices: &[c("0", 0.0), c("1", 1.0), c("2", 2.0)],
        when: When::Reset,
        env: None,
    },
    Setting {
        key: "motion_blur",
        page: Page::Picture,
        label: "Motion blur",
        about: "The title's motion blur. Off keeps a safe minimal blur floor to avoid a retail black-screen/blur bug unless LARP_MOTION_BLUR_ZERO=1 is set.",
        // advancedGraphics.motionBlur: frame_settings_apply_motion_blur.
        target: field(0x56C, Kind::Bool),
        choices: SWITCH,
        when: When::Reset,
        env: None,
    },
    Setting {
        key: "motion_blur_limit",
        page: Page::Picture,
        label: "Motion blur limit",
        about: "Longest blur, the limit of the motion blur's length (the title's default is 16).",
        // advancedGraphics.motionBlurLimit: read every frame by
        // frame_settings_apply_motion_blur.
        target: field(0x570, Kind::F32),
        choices: &[c("4", 4.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("24", 24.0), c("32", 32.0)],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "motion_blur_scale",
        page: Page::Picture,
        label: "Motion blur scale",
        about: "Strength of the motion blur, a factor on its length (the title's default is 1).",
        target: field(0x574, Kind::F32),
        choices: &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0)],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "gamma",
        page: Page::Picture,
        label: "Gamma",
        about: "The picture's gamma, 2.4 at the title's default of 15 (gamma x 0.0533 + 1.6).",
        // graphics.gamma: frame_render_settings_init_q at the renderer's
        // start, and frame_settings_listener_gamma_q, a listener of the
        // settings manager's, at every apply that changes it.
        target: field(0x490, Kind::U32),
        choices: &[
            c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("5", 5.0), c("6", 6.0), c("7", 7.0),
            c("8", 8.0), c("9", 9.0), c("10", 10.0), c("11", 11.0), c("12", 12.0), c("13", 13.0), c("14", 14.0),
            c("15", 15.0), c("16", 16.0), c("17", 17.0), c("18", 18.0), c("19", 19.0), c("20", 20.0), c("21", 21.0),
            c("22", 22.0), c("23", 23.0), c("24", 24.0), c("25", 25.0), c("26", 26.0), c("27", 27.0), c("28", 28.0),
            c("29", 29.0), c("30", 30.0),
        ],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "sync_interval",
        page: Page::Picture,
        label: "Sync interval",
        about: "Display refreshes a frame; it sets the frame rate only while the frame-rate cap is 0.",
        // video.vSync: frame_settings_target_fps.
        target: field(0x664, Kind::U32),
        choices: &[c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)],
        when: When::Reset,
        env: None,
    },
    // graphics.ambientLightingQuality (+0x494, default medium): controls ambient lighting texture sizes
    // (16, 32, 64, 64), rebuilt on frame reset (`13-larp-rt f42667c1`, W8E-1).
    untested("ambient_lighting_quality", "Ambient lighting quality", "Quality of the ambient lighting.", 0x494, Kind::I32, QUALITY, When::Reset),
    untested("desired_fps", "Desired frame rate", "A frame rate the title keeps beside the cap; no reader of it was found.", 0x49c, Kind::U32, &[c("30", 30.0), c("40", 40.0), c("60", 60.0), c("92", 92.0), c("120", 120.0), c("144", 144.0)], When::Now),
    untested("directional_shadow_quality", "Sun shadow quality", "Quality of the sun's shadows (1280=1, 1536=0, 2048=2, 4096=3).", 0x4a0, Kind::I32, DIRECTIONAL_SHADOW_QUALITY, When::Reset),
    // Not When::Reset: the title's minimum GI probe spacing (`DAT_146b4dc88`)
    // latches one-way (`min(dc88, spacing)` in `FUN_141ee7bc0`) and never rises
    // back after Ultra (8 px -> 32 px), so a live tier change can leave stale
    // probe state until a fresh process start (`37-legend 8562474`).
    untested(
        "global_illumination_quality",
        "Global illumination quality",
        "Quality of the global illumination.",
        0x4a8,
        Kind::I32,
        QUALITY,
        When::Start("the title latches its minimum GI probe spacing for the whole session"),
    ),
    untested("graphics_quality_preset", "Graphics quality preset", "The title's graphics preset number; no reader of it was found.", 0x4ac, Kind::F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Now),
    untested("hair_display_quality", "Hair display quality", "Quality of rendered hair strands and shading (0..=3).", 0x4b0, Kind::I32, QUALITY, When::Now),
    untested("lighting_quality", "Lighting quality", "Quality of the lighting.", 0x4b4, Kind::I32, QUALITY, When::Now),
    untested("local_shadow_quality", "Local shadow quality", "Quality of the shadows of local lights.", 0x4b8, Kind::I32, QUALITY, When::Reset),
    untested("mirror_quality", "Mirror quality", "Quality of mirror reflections.", 0x4bc, Kind::I32, QUALITY, When::Reset),
    untested("particle_quality", "Particle quality", "Quality of particles.", 0x4c0, Kind::I32, QUALITY, When::Now),
    untested("reflection_quality", "Reflection quality", "Quality of reflections.", 0x4c4, Kind::I32, QUALITY, When::Reset),
    untested("subsurface_scatter_quality", "Subsurface scattering", "Quality of subsurface scattering (skin and the like).", 0x4c8, Kind::I32, QUALITY, When::Reset),
    untested("tessellation", "Tessellation", "Tessellation level.", 0x4d0, Kind::I32, QUALITY, When::Now),
    untested("texture_quality", "Texture quality", "Texture quality; no reader of it was found.", 0x4d4, Kind::I32, QUALITY, When::Now),
    untested("volumetrics_quality", "Volumetrics quality", "Quality of volumetric effects (fog, light shafts).", 0x4d8, Kind::I32, QUALITY, When::Now),
    untested("water_quality", "Water quality", "Quality of water.", 0x4dc, Kind::I32, QUALITY, When::Now),
    untested("async_compute_enabled", "Asynchronous compute", "Lets the title run work on its asynchronous compute queue.", 0x4f0, Kind::Bool, SWITCH, When::Start(PASS_AT_START)),
    untested("alpha_transmission", "Light through thin surfaces", "Quality of light through thin surfaces (leaves, cloth).", 0x4f4, Kind::I32, QUALITY, When::Now),
    // Not When::Now: the title stores the value immediately, but the ray-tracing
    // structures keep the level they were built with until a restart (this field
    // does not trigger a frame reset, `02-larpcity acba8b808`).
    untested(
        "bvh_quality",
        "Ray-tracing structure quality",
        "Quality of the ray-tracing structures.",
        0x4f8,
        Kind::I32,
        BVH_QUALITY,
        When::Start("the ray-tracing structures keep their boot quality until the next start"),
    ),
    untested("damage_models_enabled", "Damage models", "Damage models of vehicles and objects.", 0x4fc, Kind::Bool, SWITCH, When::Now),
    untested("decal_quality", "Decal quality", "Quality of decals.", 0x500, Kind::I32, QUALITY, When::Now),
    untested("decoration_resolution_shift", "Decoration texture shift", "Resolution of decoration textures, as a power-of-two shift down.", 0x504, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Reset),
    untested("deepsurface_quality", "Deep surface quality", "Quality of deep surfaces (snow, mud, sand that deforms).", 0x508, Kind::I32, QUALITY, When::Reset),
    untested("directional_screen_space_shadow_quality", "Sun screen-space shadows", "Quality of the sun's screen-space shadows (clamped 0.0..=1.0).", 0x50c, Kind::F32, UNIT_FLOAT, When::Now),
    untested("fur_display_quality", "Fur display quality", "Quality of fur.", 0x514, Kind::I32, QUALITY, When::Now),
    untested("grass_lod", "Grass detail distance", "Distance scale of grass detail.", 0x518, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("hair_gpu_memory_budget", "Hair memory budget", "Memory budget of hair on the card.", 0x51c, Kind::I32, QUALITY, When::Now),
    untested("hair_simulation_quality", "Hair simulation quality", "Quality of the hair simulation.", 0x520, Kind::I32, QUALITY, When::Now),
    untested("lod_scale", "Object detail distance", "Distance scale of object detail.", 0x524, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("tex_lod_scale_global", "Texture distance, all", "Texture detail distance scale, all textures.", 0x528, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("tex_lod_scale_mat_high", "Texture distance, high mat.", "Texture detail distance scale, high-detail materials.", 0x52c, Kind::F32, &[c("0.0625", 0.0625), c("0.125", 0.125), c("0.1875", 0.1875), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("1", 1.0)], When::Now),
    untested("tex_lod_scale_mat_med", "Texture distance, medium mat.", "Texture detail distance scale, medium-detail materials.", 0x530, Kind::F32, &[c("0.125", 0.125), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("2", 2.0)], When::Now),
    untested("tex_lod_scale_mat_low", "Texture distance, low mat.", "Texture detail distance scale, low-detail materials.", 0x534, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("tex_lod_scale_buildings", "Texture distance, buildings", "Texture detail distance scale, buildings.", 0x538, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("tex_lod_scale_objects", "Texture distance, objects", "Texture detail distance scale, objects.", 0x53c, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("tex_lod_scale_hd", "Texture distance, HD models", "Texture detail distance scale, high-detail models.", 0x540, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("tex_lod_scale_orphan_hd", "Texture distance, lone HD", "Texture detail distance scale, high-detail models without a parent.", 0x544, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("tex_lod_scale_lod", "Texture distance, distant", "Texture detail distance scale, distant models.", 0x548, Kind::F32, &[c("0.5", 0.5), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("8", 8.0)], When::Now),
    untested("tex_lod_scale_slod1", "Texture distance, far 1", "Texture detail distance scale, far models, level 1.", 0x54c, Kind::F32, &[c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("16", 16.0)], When::Now),
    untested("tex_lod_scale_slod2", "Texture distance, far 2", "Texture detail distance scale, far models, level 2.", 0x550, Kind::F32, &[c("2", 2.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("32", 32.0)], When::Now),
    untested("tex_lod_scale_slod3", "Texture distance, far 3", "Texture detail distance scale, far models, level 3.", 0x554, Kind::F32, &[c("4", 4.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("64", 64.0)], When::Now),
    untested("tex_lod_scale_slod4", "Texture distance, far 4", "Texture detail distance scale, far models, level 4.", 0x558, Kind::F32, &[c("8", 8.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("48", 48.0), c("64", 64.0), c("128", 128.0)], When::Now),
    untested("small_cull_threshold", "Small object cull size", "Size under which small objects are not drawn.", 0x55c, Kind::F32, &[c("0", 0.0), c("0.5", 0.5), c("1", 1.0), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("max_tex_upgrades_per_frame", "Texture upgrades a frame", "Texture detail upgrades the streamer makes a frame at most.", 0x560, Kind::I32, &[c("1", 1.0), c("2", 2.0), c("5", 5.0), c("10", 10.0), c("20", 20.0), c("40", 40.0)], When::Now),
    untested("texture_streaming_quality", "Texture streaming quality", "Quality of texture streaming.", 0x564, Kind::I32, QUALITY, When::Now),
    untested("lens_flares_screen_res_div_exponent", "Lens flare resolution shift", "Resolution of lens flares, as a power-of-two division of the screen.", 0x568, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)], When::Now),
    // advancedGraphics.particleLightingQuality (+0x578, default low): particle lighting quality (`13-larp-rt f42667c1`, W8E-1).
    untested("particle_lighting_quality", "Particle lighting quality", "Quality of the lighting of particles.", 0x578, Kind::I32, QUALITY, When::Reset),
    untested("ped_max_texture_quality", "People texture limit", "Highest texture quality of people.", 0x57c, Kind::I32, QUALITY, When::Now),
    untested("ped_prop_max_texture_quality", "People props texture limit", "Highest texture quality of people's props.", 0x580, Kind::I32, QUALITY, When::Now),
    untested("pom_quality", "Parallax occlusion quality", "Quality of parallax occlusion mapping.", 0x584, Kind::I32, QUALITY, When::Now),
    untested("rt_directional_shadows", "Ray-traced sun shadows", "Ray-traced shadows of the sun (Low matches stock Series X for max FPS; Medium+ sharpens shadow edges).", 0x588, Kind::I32, QUALITY, When::Now),
    // Boot-time local RT shadow pool is 1 slot at Low vs 33 at Medium+ (`12-funk-larp f4785db`, W11A-21).
    untested("rt_local_shadows", "Ray-traced local shadows", "Ray-traced shadows of local lights.", 0x58c, Kind::I32, QUALITY, When::Start("the title sizes the local RT shadow pool once at boot (1 slot at Low, 33 at Medium+)")),
    untested("rt_lod_light_shadows", "Ray-traced distant lights", "Ray-traced shadows of distant lights.", 0x590, Kind::Bool, SWITCH, When::Start(PASS_AT_START)),
    untested("rt_dynamic_shadows", "Ray-traced moving shadows", "Ray-traced shadows of moving objects.", 0x591, Kind::Bool, SWITCH, When::Start(PASS_AT_START)),
    untested("shadow_alpha_shadow_quality", "See-through shadow quality", "Quality of shadows of see-through surfaces (0=1/4, 1=1/2, 2=full; raw 3 degrades to 1/2).", 0x59c, Kind::I32, QUALITY_TO_HIGH, When::Now),
    untested("shadow_alpha_tinted_shadows", "Tinted see-through shadows", "Tinted shadows of see-through surfaces.", 0x5a0, Kind::Bool, SWITCH, When::Start(TINTED_SHADOW_AT_START)),
    untested("shadow_grass_shadows", "Grass shadows", "Quality of grass shadows.", 0x5a4, Kind::I32, QUALITY, When::Now),
    untested("shadow_long_shadows", "Long shadows", "Long shadows.", 0x5a8, Kind::Bool, SWITCH, When::Start(PASS_AT_START)),
    untested("shadow_particle_shadows", "Particle shadows", "Shadows of particles.", 0x5a9, Kind::Bool, SWITCH, When::Start(PASS_AT_START)),
    untested("shadow_soft_shadows", "Soft shadows", "Soft shadows.", 0x5ac, Kind::I32, QUALITY, When::Reset),
    // Real sharpening controls: `+0x5B0` (`bool`) replaces inert `+0x5B4`, paired with `+0x2C8` (`f32`).
    untested("internal_sharpen", "Internal sharpening", "Enables the title's internal sharpening pass (+0x5B0, paired with sharpen_intensity at +0x2C8).", 0x5b0, Kind::Bool, SWITCH, When::Now),
    untested("sharpen_intensity", "Sharpening strength", "The title's sharpening strength (+0x2C8, paired with internal_sharpen at +0x5B0).", 0x2c8, Kind::F32, &[c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.25", 1.25), c("1.5", 1.5), c("2", 2.0)], When::Now),
    untested("ssro_sample_count", "Screen-space samples", "Samples of the screen-space reflection and occlusion.", 0x5b8, Kind::I32, &[c("1", 1.0), c("2", 2.0), c("4", 4.0), c("8", 8.0)], When::Now),
    untested("terrain_virtual_texture_quality", "Terrain virtual texture quality", "Quality of streamed terrain virtual textures (0..=2).", 0x5bc, Kind::I32, QUALITY_TO_HIGH, When::Now),
    untested("transfer_queues_enabled", "Transfer queues", "Lets the title use its transfer queues.", 0x5c4, Kind::Bool, SWITCH, When::Start(PASS_AT_START)),
    untested("tree_quality", "Tree quality", "Quality of trees.", 0x5c8, Kind::I32, QUALITY, When::Now),
    // Changing tree tessellation mid-run causes geometry corruption (`57-larp-more-better af6892c`, W11A+-6a).
    untested("tree_tessellation_enabled", "Tree tessellation", "Tessellation of trees.", 0x5cc, Kind::Bool, SWITCH, When::Start("tessellation changes require a restart to avoid geometry corruption")),
    untested("imposter_quality", "Imposter quality", "Quality of imposters (flat stand-ins for distant objects).", 0x5d0, Kind::I32, QUALITY, When::Now),
    untested("vehicle_lod_bias", "Vehicle detail bias", "Detail bias of vehicles.", 0x5d4, Kind::F32, &[c("-1", -1.0), c("-0.5", -0.5), c("0", 0.0), c("0.5", 0.5), c("1", 1.0)], When::Now),
    untested("vehicle_max_texture_quality", "Vehicle texture limit", "Highest texture quality of vehicles.", 0x5d8, Kind::I32, QUALITY, When::Now),
    untested("vehicle_hd_count", "High-detail vehicles", "Vehicles in high detail at once.", 0x5dc, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0)], When::Now),
    untested("volumetrics_lighting_quality", "Volumetric lighting quality", "Quality of the lighting of volumetric effects.", 0x5e0, Kind::I32, QUALITY, When::Reset),
    // advancedGraphics.volumetricsRaymarchQuality (+0x5E4, default medium): distinct ray-march table per level (`13-larp-rt f42667c1`, W8E-1).
    untested("volumetrics_raymarch_quality", "Volumetric ray-march quality", "Quality of the ray marching of volumetric effects.", 0x5e4, Kind::I32, QUALITY, When::Reset),
    // A live switch was followed by DXGI_ERROR_INVALID_CALL and device loss (`67-moist-larp b98bff3`).
    // Keep the saved value, but let startup size the volumetric targets before rendering.
    untested("volumetrics_raymarch_resolution_unclamped", "Volumetric full resolution", "Ray marching of volumetric effects at an unclamped resolution.", 0x5e8, Kind::Bool, SWITCH, When::Start("changing the volumetric target size during play can interrupt rendering")),
    untested("water_lighting_quality", "Water lighting quality", "Quality of the lighting of water.", 0x5ec, Kind::I32, QUALITY, When::Reset),
    untested("water_reflection_res_x", "Water reflection width", "Width of the water reflection.", 0x5f0, Kind::I32, &[c("256", 256.0), c("512", 512.0), c("1024", 1024.0), c("2048", 2048.0)], When::Start(PASS_AT_START)),
    untested("water_reflection_res_y", "Water reflection height", "Height of the water reflection.", 0x5f4, Kind::I32, &[c("128", 128.0), c("256", 256.0), c("512", 512.0), c("1024", 1024.0)], When::Start(PASS_AT_START)),
    untested("water_reflection_ssr", "Water screen-space reflection", "Screen-space reflections on water.", 0x5f8, Kind::Bool, SWITCH, When::Start(PASS_AT_START)),
    untested("water_simulation_quality", "Water simulation quality", "Quality of the water simulation.", 0x604, Kind::I32, QUALITY, When::Reset),
    untested("water_surface_wave_sim_quality", "Water wave simulation", "Quality of the water surface wave simulation.", 0x608, Kind::I32, QUALITY, When::Now),
    untested("water_tessellation_quality", "Water tessellation", "Tessellation of water.", 0x60c, Kind::I32, QUALITY, When::Now),
    untested("weapon_max_texture_quality", "Weapon texture limit", "Highest texture quality of weapons.", 0x610, Kind::I32, QUALITY, When::Now),
    untested("world_height_shadow_quality", "Height-map shadow quality", "Quality of the world height-map shadows (clamped 0.0..=1.0).", 0x614, Kind::F32, UNIT_FLOAT, When::Now),
    untested("map_msaa", "Map multisampling", "Multisampling of the map.", 0x618, Kind::Bool, SWITCH, When::Start(PASS_AT_START)),
    untested("vrs_enabled", "Variable-rate shading", "Variable-rate shading.", 0x619, Kind::Bool, SWITCH, When::Start(PASS_AT_START)),
    untested("timecycle_quality", "Time-of-day quality", "Quality of the time-of-day effects.", 0x61c, Kind::I32, QUALITY, When::Now),
    untested("manual_mip_bias", "Texture level bias", "Texture level bias added by hand (below 0 sharper, above 0 blurrier).", 0x620, Kind::F32, &[c("-2", -2.0), c("-1", -1.0), c("-0.5", -0.5), c("0", 0.0), c("0.5", 0.5), c("1", 1.0)], When::Now),
    // system.ai (+0x678, fields +0x10..+0x1c -> +0x688..+0x694) and system.physics (+0x6d8, +0x10 -> +0x6e8)
    // quality offsets inside the 0x6F8 fw_settings block (`Panzanella/linux-native` `39ad84b` offset ref, W10D-2).
    untested("ai_behavior_quality", "AI behavior quality", "Quality of pedestrian and driver AI behavior.", 0x688, Kind::I32, QUALITY, When::Now),
    untested("ai_components_quality", "AI components quality", "Quality of AI subsystems and components.", 0x68c, Kind::I32, QUALITY, When::Now),
    untested("ai_motion_quality", "AI motion quality", "Quality of AI locomotion and movement updates.", 0x690, Kind::I32, QUALITY, When::Now),
    untested("ai_timeslicing_quality", "AI time-slicing quality", "Update budget and time-slicing quality of distant AI.", 0x694, Kind::I32, QUALITY, When::Now),
    untested("physics_quality", "Physics quality", "Quality of rigid-body and world physics simulation.", 0x6e8, Kind::I32, QUALITY, When::Now),
];

/// Persisted file that owns a setting (`FN2-INP.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingStore {
    /// `settings.ini` beside the saves (`[picture]` / `[untested]`).
    SettingsIni,
    /// `menu_style.ini` beside `settings.ini` (forwarded at startup by `apps/larp/src/run.rs`).
    MenuStyle,
    /// `controls.ini` (mouse and camera options read by `larp_hle::modules::gameinput`).
    ControlsIni,
}

impl SettingStore {
    pub const fn as_str(self) -> &'static str {
        match self {
            SettingStore::SettingsIni => "settings.ini",
            SettingStore::MenuStyle => "menu_style.ini",
            SettingStore::ControlsIni => "controls.ini",
        }
    }
}

/// When a changed value takes effect (`FN2-INP.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingApplyWhen {
    Live,
    FrameReset,
    Restart,
}

impl SettingApplyWhen {
    pub const fn as_str(self) -> &'static str {
        match self {
            SettingApplyWhen::Live => "live",
            SettingApplyWhen::FrameReset => "frame_reset",
            SettingApplyWhen::Restart => "restart",
        }
    }
}

/// Compile-time single-source definition for every player-facing setting across
/// `SETTINGS`, `larp-hle::settings::extra::STARTS`, `run.rs` restart forwarding,
/// and `larp-gpu::pipeline::manifest::RUNTIME_ONLY` cache-key exclusion (`FN2-INP.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingDef {
    pub key: &'static str,
    pub env: &'static str,
    pub store: SettingStore,
    pub default: &'static str,
    pub domain: &'static str,
    pub when: SettingApplyWhen,
    pub affects_shader_cache: bool,
    pub f10_page: &'static str,
    pub consumer_id: &'static str,
}

/// Startup environment forwarding descriptor derived from [`SETTINGS_SCHEMA`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestartForwardVar {
    pub key: &'static str,
    pub env: &'static str,
    pub store: SettingStore,
}

/// Schema format version emitted by [`dump_settings_schema_json`].
pub const SETTINGS_SCHEMA_VERSION: u32 = 1;

/// Single-source declarative table of every player-facing setting (`SETTINGS` + `STARTS`).
pub const SETTINGS_SCHEMA: &[SettingDef] = &[
    SettingDef { key: "language", env: "LARP_LANGUAGE", store: SettingStore::SettingsIni, default: "auto", domain: "en|de|fr|pl|tr|zh-CN|zh-TW|es|pt-BR|it|ja|ko|ru|vi", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_core::i18n" },
    SettingDef { key: "resolution", env: "LARP_RESOLUTION", store: SettingStore::SettingsIni, default: "title", domain: "7680x1440|5760x1080|5120x2880|5120x2160|3840x2400|3840x2160|3840x1200|3440x1440|3200x2000|3200x1800|2880x1800|2560x1600|2560x1440|1920x1200|1920x1080|1680x1050|1664x936|1280x800|1280x720|1024x576|960x540", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Display", consumer_id: "title::settings_block+0x654/0x658" },
    SettingDef { key: "frame_rate", env: "LARP_FRAME_RATE", store: SettingStore::SettingsIni, default: "title", domain: "30|40|60|72|90|92|116|120|138|144|158|165|224|240|uncapped", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "title::settings_block+0x660" },
    SettingDef { key: "upscaler", env: "LARP_UPSCALER", store: SettingStore::SettingsIni, default: "DLSS where the card has it, else FSR", domain: "off|dlss|fsr|dittosr|dlss-rr|xess", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::dlss" },
    SettingDef { key: "fsr_version", env: "LARP_FSR_VERSION", store: SettingStore::SettingsIni, default: "auto", domain: "fsr3|fsr4|cyboman_exact|cyboman_lite_exact", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::fsr" },
    SettingDef { key: "upscaler_mode", env: "LARP_UPSCALER_SCALE", store: SettingStore::SettingsIni, default: "performance", domain: "native|ultra quality|quality|balanced|performance|ultra performance", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp::run::fsr_render_size" },
    SettingDef { key: "upscaler_sharpening", env: "LARP_SHARPENING", store: SettingStore::SettingsIni, default: "off", domain: "off|0.1|0.2|0.3|0.4|0.5|0.6|0.7|0.8|0.9|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::sharpen" },
    SettingDef { key: "hud_placement", env: "LARP_HUD_PLACEMENT", store: SettingStore::SettingsIni, default: "centered", domain: "centered|screen edges", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::hud_layout" },
    SettingDef { key: "hud_scale", env: "LARP_HUD_SCALE", store: SettingStore::SettingsIni, default: "100%", domain: "50%|75%|100%|125%|150%", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::hud_layout" },
    SettingDef { key: "exposure", env: "LARP_EXPOSURE", store: SettingStore::SettingsIni, default: "0.0 EV", domain: "-2.0|-1.5|-1.0|-0.75|-0.5|-0.25|0.0|+0.25|+0.5|+0.75|+1.0|+1.5|+2.0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::planes" },
    SettingDef { key: "hdr", env: "LARP_HDR", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::hdr" },
    SettingDef { key: "hdr_peak_brightness", env: "", store: SettingStore::SettingsIni, default: "title", domain: "400|500|600|700|800|900|1000|1100|1200|1300|1400|1500|1600|1700|1800|1900|2000|2500|3000|4000", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "title::settings_block+0x484" },
    SettingDef { key: "hdr_black_level", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0..100 (step 5)", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "title::settings_block+0x488" },
    SettingDef { key: "hdr_brightness", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0..100 (step 5)", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "title::settings_block+0x474" },
    SettingDef { key: "hdr_paper_white", env: "LARP_HDR_PAPER_WHITE", store: SettingStore::SettingsIni, default: "Windows SDR white", domain: "80|100|120|150|180|200|220|240|260|300|350|400|500|600|800|1000|1500|2000", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::hdr" },
    SettingDef { key: "hdr_max_nits", env: "LARP_HDR_MAX_NITS", store: SettingStore::SettingsIni, default: "auto", domain: "auto|200|300|400|600|800|1000|1500|2000|4000|10000", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::hdr" },
    SettingDef { key: "hdr_tonemap", env: "LARP_HDR_TONEMAP", store: SettingStore::SettingsIni, default: "off", domain: "off|game|renodrt|aces|dice|reinhard", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::tonemap::field_0" },
    SettingDef { key: "hdr_peak_nits", env: "LARP_HDR_PEAK_NITS", store: SettingStore::SettingsIni, default: "display", domain: "display|400|600|800|1000|1500|2000|4000", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::tonemap::field_1" },
    SettingDef { key: "hdr_game_nits", env: "LARP_HDR_GAME_NITS", store: SettingStore::SettingsIni, default: "203", domain: "150|175|203|250|300", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::tonemap::field_2" },
    SettingDef { key: "hdr_black_floor", env: "LARP_HDR_FLARE", store: SettingStore::SettingsIni, default: "0", domain: "0|0.05|0.1|0.15|0.2|0.3", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::tonemap::field_11" },
    SettingDef { key: "hdr_highlights", env: "LARP_HDR_HIGHLIGHTS", store: SettingStore::SettingsIni, default: "1", domain: "0.5|0.75|0.9|1|1.1|1.25|1.5", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::tonemap::field_5" },
    SettingDef { key: "hdr_shadows", env: "LARP_HDR_SHADOWS", store: SettingStore::SettingsIni, default: "1", domain: "0.5|0.75|0.9|1|1.1|1.25|1.5", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::tonemap::field_6" },
    SettingDef { key: "hdr_contrast", env: "LARP_HDR_CONTRAST", store: SettingStore::SettingsIni, default: "1", domain: "0.75|0.9|1|1.1|1.25", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::tonemap::field_7" },
    SettingDef { key: "hdr_saturation", env: "LARP_HDR_SATURATION", store: SettingStore::SettingsIni, default: "1", domain: "0.75|0.9|1|1.1|1.25", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::tonemap::field_8" },
    SettingDef { key: "hdr_vignette", env: "LARP_HDR_VIGNETTE", store: SettingStore::SettingsIni, default: "1", domain: "0|0.25|0.5|0.75|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::tonemap::field_14" },
    SettingDef { key: "hdr_full_frame_nits", env: "LARP_HDR_FULL_FRAME_NITS", store: SettingStore::SettingsIni, default: "auto", domain: "auto|150|200|250|300|400|600|800|1000|1500|2000|4000", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::hdr" },
    SettingDef { key: "hdr_min_nits", env: "LARP_HDR_MIN_NITS", store: SettingStore::SettingsIni, default: "auto", domain: "auto|0.0000|0.0001|0.0005|0.001|0.005|0.01|0.02|0.05|0.1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::hdr" },
    SettingDef { key: "frame_generation", env: "LARP_FRAME_GENERATION", store: SettingStore::SettingsIni, default: "off", domain: "off|2x|3x|4x|5x|6x", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::dlssfg" },
    SettingDef { key: "frame_generator", env: "LARP_FRAME_GENERATOR", store: SettingStore::SettingsIni, default: "DLSS where the card has it, else FSR", domain: "dlss|fsr|mvfg|ditto|skodar|xess", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::dlssfg" },
    SettingDef { key: "dlss_mfg_unlock", env: "LARP_DLSSG_UNLOCK", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::mfg_unlock" },
    SettingDef { key: "mfg_unlocker", env: "LARP_MFG_UNLOCKER", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::mfg_unlocker" },
    SettingDef { key: "reflex", env: "LARP_REFLEX", store: SettingStore::SettingsIni, default: "on (NVIDIA)", domain: "off|on|boost", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::reflex" },
    SettingDef { key: "anti_lag2", env: "LARP_ANTILAG2", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::antilag" },
    SettingDef { key: "texture_detail", env: "LARP_TEXTURE_DETAIL", store: SettingStore::SettingsIni, default: "full", domain: "full|1 level down|2 levels down|3 levels down", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::cardmem::ask_texture_drop" },
    SettingDef { key: "texture_cache", env: "LARP_KEPT_MIPS_MB", store: SettingStore::SettingsIni, default: "auto", domain: "64mb|256mb|512mb|1gb|2gb|4gb|no cap", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::mips::set_kept_mips_cap" },
    SettingDef { key: "ray_tracing", env: "LARP_RAY_TRACING", store: SettingStore::SettingsIni, default: "full", domain: "off|reduced|full", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_hle::settings::apply_ray_tracing" },
    SettingDef { key: "distant_rt_shadows", env: "LARP_DISTANT_RT_SHADOWS", store: SettingStore::SettingsIni, default: "on", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: true, f10_page: "Performance", consumer_id: "larp_gpu::pipeline::distant_rt_shadows" },
    SettingDef { key: "reflection_resolution", env: "LARP_REFLECTION_RESOLUTION", store: SettingStore::SettingsIni, default: "half", domain: "half|full", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_hle::settings::apply_reflection_resolution" },
    SettingDef { key: "full_size_reflections", env: "", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp::rr_reflections" },
    SettingDef { key: "fsr4_int8", env: "LARP_FSR4_INT8", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::fsr" },
    SettingDef { key: "graphics", env: "LARP_GRAPHICS", store: SettingStore::SettingsIni, default: "default", domain: "default|ultra", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_hle::settings::apply_graphics" },
    SettingDef { key: "key_icons", env: "LARP_KEY_ICONS", store: SettingStore::SettingsIni, default: "on", domain: "off|on", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_game::prompts::hook" },
    SettingDef { key: "nvapi_cvv", env: "LARP_CVV", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::nvapi_cvv" },
    SettingDef { key: "ray_reconstruction", env: "LARP_RR", store: SettingStore::SettingsIni, default: "off", domain: "off|auto|fsr|wronggpu", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::rr" },
    SettingDef { key: "wronggpu_sr", env: "LARP_WRONGGPU_SR", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::rr::wronggpu_sr" },
    SettingDef { key: "first_person", env: "LARP_FIRST_PERSON", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::firstperson" },
    SettingDef { key: "fov_third_on_foot", env: "", store: SettingStore::SettingsIni, default: "title", domain: "70|75|80|85|90|95|100|105|110|115|120", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::fov" },
    SettingDef { key: "fov_third_vehicle", env: "", store: SettingStore::SettingsIni, default: "title", domain: "70|75|80|85|90|95|100|105|110|115|120", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::fov" },
    SettingDef { key: "fov_first_on_foot", env: "", store: SettingStore::SettingsIni, default: "title", domain: "70|75|80|85|90|95|100|105|110|115|120", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::fov" },
    SettingDef { key: "fov_first_vehicle", env: "", store: SettingStore::SettingsIni, default: "title", domain: "70|75|80|85|90|95|100|105|110|115|120", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::fov" },
    SettingDef { key: "exit_game", env: "LARP_EXIT_GAME", store: SettingStore::SettingsIni, default: "off", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_hle::exitgame" },
    SettingDef { key: "ds_trigger_strength", env: "LARP_DS_TRIGGER_STRENGTH", store: SettingStore::SettingsIni, default: "100%", domain: "25%|50%|75%|100%", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::playstation" },
    SettingDef { key: "frame_cap", env: "LARP_FRAME_CAP", store: SettingStore::SettingsIni, default: "off", domain: "off|auto|20|60|90|116|120|138|144|158|165|224|240", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::framecap" },
    SettingDef { key: "frame_pacing", env: "LARP_FRAME_PACING", store: SettingStore::SettingsIni, default: "cap", domain: "cap|smooth", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::framecap" },
    SettingDef { key: "draw_scale", env: "LARP_DRAW_SCALE", store: SettingStore::SettingsIni, default: "100%", domain: "20%|30%|40%|50%|60%|70%|80%|90%|100%|125%|150%", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_hle::settings::apply_draw_scale" },
    SettingDef { key: "crowd_density", env: "LARP_CROWD_DENSITY", store: SettingStore::SettingsIni, default: "100%", domain: "0%|10%|25%|40%|50%|65%|75%|85%|100%|125%|150%", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_hle::population" },
    SettingDef { key: "traffic_density", env: "LARP_TRAFFIC_DENSITY", store: SettingStore::SettingsIni, default: "100%", domain: "0%|10%|25%|40%|50%|65%|75%|85%|100%|125%|150%", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_hle::population" },
    SettingDef { key: "monitor", env: "LARP_MONITOR", store: SettingStore::SettingsIni, default: "primary", domain: "primary|1|2|3|4", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::monitor" },
    SettingDef { key: "scaling_mode", env: "", store: SettingStore::SettingsIni, default: "title", domain: "1/1|1/2|2/3|3/4|4/5|5/6|7/8|9/10|11/12|14/15|29/30", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Performance", consumer_id: "title::settings_block+0x594" },
    SettingDef { key: "taa", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0|1|2", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Performance", consumer_id: "title::settings_block+0x4CC" },
    SettingDef { key: "motion_blur", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Display", consumer_id: "title::settings_block+0x56C" },
    SettingDef { key: "motion_blur_limit", env: "", store: SettingStore::SettingsIni, default: "title", domain: "4|8|12|16|24|32", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "title::settings_block+0x570" },
    SettingDef { key: "motion_blur_scale", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.25|0.5|0.75|1|1.5|2", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "title::settings_block+0x574" },
    SettingDef { key: "gamma", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0..30 (31 values)", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "title::settings_block+0x490" },
    SettingDef { key: "sync_interval", env: "", store: SettingStore::SettingsIni, default: "title", domain: "1|2|3|4", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Performance", consumer_id: "title::settings_block+0x664" },
    SettingDef { key: "ambient_lighting_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x494" },
    SettingDef { key: "desired_fps", env: "", store: SettingStore::SettingsIni, default: "title", domain: "30|40|60|92|120|144", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x49c" },
    SettingDef { key: "directional_shadow_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4a0" },
    SettingDef { key: "global_illumination_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4a8" },
    SettingDef { key: "graphics_quality_preset", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0|1|2|3", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4ac" },
    SettingDef { key: "hair_display_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4b0" },
    SettingDef { key: "lighting_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4b4" },
    SettingDef { key: "local_shadow_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4b8" },
    SettingDef { key: "mirror_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4bc" },
    SettingDef { key: "particle_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4c0" },
    SettingDef { key: "reflection_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4c4" },
    SettingDef { key: "subsurface_scatter_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4c8" },
    SettingDef { key: "tessellation", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4d0" },
    SettingDef { key: "texture_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4d4" },
    SettingDef { key: "volumetrics_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4d8" },
    SettingDef { key: "water_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4dc" },
    SettingDef { key: "async_compute_enabled", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4f0" },
    SettingDef { key: "alpha_transmission", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4f4" },
    SettingDef { key: "bvh_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra|ultra+", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4f8" },
    SettingDef { key: "damage_models_enabled", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x4fc" },
    SettingDef { key: "decal_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x500" },
    SettingDef { key: "decoration_resolution_shift", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0|1|2|3", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x504" },
    SettingDef { key: "deepsurface_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x508" },
    SettingDef { key: "directional_screen_space_shadow_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0|0.25|0.5|0.75|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x50c" },
    SettingDef { key: "fur_display_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x514" },
    SettingDef { key: "grass_lod", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.25|0.5|0.75|1|1.5|2|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x518" },
    SettingDef { key: "hair_gpu_memory_budget", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x51c" },
    SettingDef { key: "hair_simulation_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x520" },
    SettingDef { key: "lod_scale", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.25|0.5|0.75|1|1.5|2|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x524" },
    SettingDef { key: "tex_lod_scale_global", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.25|0.5|0.75|1|1.5|2|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x528" },
    SettingDef { key: "tex_lod_scale_mat_high", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.0625|0.125|0.1875|0.25|0.375|0.5|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x52c" },
    SettingDef { key: "tex_lod_scale_mat_med", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.125|0.25|0.375|0.5|0.75|1|2", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x530" },
    SettingDef { key: "tex_lod_scale_mat_low", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.25|0.5|0.75|1|1.5|2|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x534" },
    SettingDef { key: "tex_lod_scale_buildings", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.25|0.5|0.75|1|1.5|2|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x538" },
    SettingDef { key: "tex_lod_scale_objects", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.25|0.5|0.75|1|1.5|2|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x53c" },
    SettingDef { key: "tex_lod_scale_hd", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.25|0.5|0.75|1|1.5|2|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x540" },
    SettingDef { key: "tex_lod_scale_orphan_hd", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.25|0.5|0.75|1|1.5|2|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x544" },
    SettingDef { key: "tex_lod_scale_lod", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0.5|1|1.5|2|3|4|8", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x548" },
    SettingDef { key: "tex_lod_scale_slod1", env: "", store: SettingStore::SettingsIni, default: "title", domain: "1|2|3|4|6|8|16", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x54c" },
    SettingDef { key: "tex_lod_scale_slod2", env: "", store: SettingStore::SettingsIni, default: "title", domain: "2|4|6|8|12|16|32", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x550" },
    SettingDef { key: "tex_lod_scale_slod3", env: "", store: SettingStore::SettingsIni, default: "title", domain: "4|8|12|16|24|32|64", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x554" },
    SettingDef { key: "tex_lod_scale_slod4", env: "", store: SettingStore::SettingsIni, default: "title", domain: "8|16|24|32|48|64|128", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x558" },
    SettingDef { key: "small_cull_threshold", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0|0.5|1|2|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x55c" },
    SettingDef { key: "max_tex_upgrades_per_frame", env: "", store: SettingStore::SettingsIni, default: "title", domain: "1|2|5|10|20|40", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x560" },
    SettingDef { key: "texture_streaming_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x564" },
    SettingDef { key: "lens_flares_screen_res_div_exponent", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0|1|2|3|4", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x568" },
    SettingDef { key: "particle_lighting_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x578" },
    SettingDef { key: "ped_max_texture_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x57c" },
    SettingDef { key: "ped_prop_max_texture_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x580" },
    SettingDef { key: "pom_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x584" },
    SettingDef { key: "rt_directional_shadows", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x588" },
    SettingDef { key: "rt_local_shadows", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x58c" },
    SettingDef { key: "rt_lod_light_shadows", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x590" },
    SettingDef { key: "rt_dynamic_shadows", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x591" },
    SettingDef { key: "shadow_alpha_shadow_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x59c" },
    SettingDef { key: "shadow_alpha_tinted_shadows", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5a0" },
    SettingDef { key: "shadow_grass_shadows", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5a4" },
    SettingDef { key: "shadow_long_shadows", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5a8" },
    SettingDef { key: "shadow_particle_shadows", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5a9" },
    SettingDef { key: "shadow_soft_shadows", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5ac" },
    SettingDef { key: "internal_sharpen", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5b0" },
    SettingDef { key: "sharpen_intensity", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0|0.25|0.5|0.75|1|1.25|1.5|2", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x2c8" },
    SettingDef { key: "ssro_sample_count", env: "", store: SettingStore::SettingsIni, default: "title", domain: "1|2|4|8", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5b8" },
    SettingDef { key: "terrain_virtual_texture_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5bc" },
    SettingDef { key: "transfer_queues_enabled", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5c4" },
    SettingDef { key: "tree_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5c8" },
    SettingDef { key: "tree_tessellation_enabled", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5cc" },
    SettingDef { key: "imposter_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5d0" },
    SettingDef { key: "vehicle_lod_bias", env: "", store: SettingStore::SettingsIni, default: "title", domain: "-1|-0.5|0|0.5|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5d4" },
    SettingDef { key: "vehicle_max_texture_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5d8" },
    SettingDef { key: "vehicle_hd_count", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0|1|2|3|4|6|8", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5dc" },
    SettingDef { key: "volumetrics_lighting_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5e0" },
    SettingDef { key: "volumetrics_raymarch_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5e4" },
    SettingDef { key: "volumetrics_raymarch_resolution_unclamped", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5e8" },
    SettingDef { key: "water_lighting_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5ec" },
    SettingDef { key: "water_reflection_res_x", env: "", store: SettingStore::SettingsIni, default: "title", domain: "256|512|1024|2048", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5f0" },
    SettingDef { key: "water_reflection_res_y", env: "", store: SettingStore::SettingsIni, default: "title", domain: "128|256|512|1024", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5f4" },
    SettingDef { key: "water_reflection_ssr", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x5f8" },
    SettingDef { key: "water_simulation_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::FrameReset, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x604" },
    SettingDef { key: "water_surface_wave_sim_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x608" },
    SettingDef { key: "water_tessellation_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x60c" },
    SettingDef { key: "weapon_max_texture_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x610" },
    SettingDef { key: "world_height_shadow_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "0|0.25|0.5|0.75|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x614" },
    SettingDef { key: "map_msaa", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x618" },
    SettingDef { key: "vrs_enabled", env: "", store: SettingStore::SettingsIni, default: "title", domain: "off|on", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x619" },
    SettingDef { key: "timecycle_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x61c" },
    SettingDef { key: "manual_mip_bias", env: "", store: SettingStore::SettingsIni, default: "title", domain: "-2|-1|-0.5|0|0.5|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x620" },
    SettingDef { key: "ai_behavior_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x688" },
    SettingDef { key: "ai_components_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x68c" },
    SettingDef { key: "ai_motion_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x690" },
    SettingDef { key: "ai_timeslicing_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x694" },
    SettingDef { key: "physics_quality", env: "", store: SettingStore::SettingsIni, default: "title", domain: "low|medium|high|ultra", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Graphics", consumer_id: "title::settings_block+0x6e8" },
    SettingDef { key: "vehicle_auto_center", env: "LARP_VEHICLE_AUTO_CENTER", store: SettingStore::ControlsIni, default: "1", domain: "1|auto|0", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::mouse" },
    SettingDef { key: "sensitivity", env: "LARP_MOUSE_SENS", store: SettingStore::ControlsIni, default: "1", domain: "1|0.25|0.5|0.75|1.25|1.5|2|3", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::mouse" },
    SettingDef { key: "invert_y", env: "LARP_MOUSE_INVERT_Y", store: SettingStore::ControlsIni, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::mouse" },
    SettingDef { key: "wheel_invert", env: "LARP_WHEEL_SCROLL_INVERT", store: SettingStore::ControlsIni, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::mouse" },
    SettingDef { key: "mouse_linear_look", env: "LARP_MOUSE_LINEAR_LOOK", store: SettingStore::ControlsIni, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::mousehook::linearlook" },
    SettingDef { key: "prompts", env: "LARP_PROMPTS", store: SettingStore::MenuStyle, default: "auto", domain: "auto|xbox|playstation|nintendo|keys", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_game::prompts::hook::set_mode" },
    SettingDef { key: "ds_triggers", env: "LARP_DS_TRIGGERS", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::playstation" },
    SettingDef { key: "perf_overlay", env: "LARP_PERF_OVERLAY", store: SettingStore::MenuStyle, default: "0", domain: "0|1|2", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::perf::set_mode" },
    SettingDef { key: "panel_style", env: "LARP_PANEL_STYLE", store: SettingStore::MenuStyle, default: "sleek", domain: "sleek|classic", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::perf::set_panel_style" },
    SettingDef { key: "panel_corner", env: "LARP_PANEL_CORNER", store: SettingStore::MenuStyle, default: "top-left", domain: "top-left|top-right|bottom-left|bottom-right", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::panels::set" },
    SettingDef { key: "panel_scale", env: "LARP_PANEL_SCALE", store: SettingStore::MenuStyle, default: "100", domain: "100|75|125|150", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::panels::set" },
    SettingDef { key: "panel_opacity", env: "LARP_PANEL_OPACITY", store: SettingStore::MenuStyle, default: "50", domain: "50|0|25|75|90", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::panels::set" },
    SettingDef { key: "panel_color", env: "LARP_PANEL_COLOR", store: SettingStore::MenuStyle, default: "buttercream", domain: "buttercream|black|plum|graphite|navy|petrol|forest|wine|violet|brown|midnight", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::panels::set" },
    SettingDef { key: "panel_small_detail", env: "LARP_PANEL_SMALL_DETAIL", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::panels::set" },
    SettingDef { key: "panel_advanced_info", env: "LARP_PANEL_ADVANCED_INFO", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::panels::set" },
    SettingDef { key: "overlay_theme", env: "LARP_OVERLAY_THEME", store: SettingStore::MenuStyle, default: "buttercream", domain: "buttercream|buttercream_bright|buttercream_dark|tokyo_hc|vice_city|matrix|velvet|midnight|obsidian|frosting", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::set_theme" },
    SettingDef { key: "advisor", env: "LARP_NO_ADVISOR", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "System", consumer_id: "larp::advisor::check" },
    SettingDef { key: "display_mode", env: "LARP_DISPLAY_MODE", store: SettingStore::MenuStyle, default: "windowed", domain: "windowed|borderless", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::set_borderless" },
    SettingDef { key: "stretch", env: "LARP_STRETCH", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::planes" },
    SettingDef { key: "stream_budget", env: "", store: SettingStore::MenuStyle, default: "default", domain: "default|2000|3000|4000|5000|6000", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp::run::stream_budget" },
    SettingDef { key: "card_budget", env: "", store: SettingStore::MenuStyle, default: "default", domain: "default|4096|6144|8192|10240|12288", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp::run::card_budget" },
    SettingDef { key: "dlss_nr", env: "LARP_DLSS_NR", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::dlssnr::set_live_enabled" },
    SettingDef { key: "dlss_nr_scale", env: "LARP_DLSS_NR_SCALE", store: SettingStore::MenuStyle, default: "67", domain: "50|67|75|100", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::dlssnr::ask_scale_quarters" },
    SettingDef { key: "dlss_nr_style", env: "LARP_DLSS_NR_STYLE", store: SettingStore::MenuStyle, default: "natural", domain: "standard|natural|cinematic", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::dlssnr::ask_style" },
    SettingDef { key: "dlss_nr_intensity", env: "LARP_DLSS_NR_INTENSITY", store: SettingStore::MenuStyle, default: "1.00", domain: "0.20|0.40|0.60|0.80|1.00", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::dlssnr::ask_intensity" },
    SettingDef { key: "heat_haze", env: "LARP_HEAT_HAZE", store: SettingStore::SettingsIni, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::ask_heat_haze" },
    SettingDef { key: "legacy_bary_mode", env: "LARP_LEGACY_BARY", store: SettingStore::MenuStyle, default: "fast", domain: "fast|exact", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::legacy" },
    SettingDef { key: "legacy_skip_shadow_mesh", env: "LARP_SKIP_SHADOW_MESH", store: SettingStore::MenuStyle, default: "off", domain: "off|far|mid", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::legacy" },
    SettingDef { key: "legacy_skip_grass", env: "LARP_LEGACY_SKIP_GRASS", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::legacy" },
    SettingDef { key: "legacy_nan_scrub", env: "LARP_NAN_SCRUB", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::legacy" },
    SettingDef { key: "native_input", env: "LARP_NATIVE_INPUT", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::native" },
    SettingDef { key: "upscaler_sharpener", env: "LARP_SHARPEN_MODE", store: SettingStore::MenuStyle, default: "rcas", domain: "rcas|cas|nis", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::sharpen" },
    SettingDef { key: "raw_reflections", env: "LARP_RR_RAW", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::rrraw" },
    SettingDef { key: "texture_sharpness", env: "LARP_TEXTURE_SHARPNESS", store: SettingStore::MenuStyle, default: "sharp", domain: "sharp|soft|off", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::sampler::ask_texture_sharpness" },
    SettingDef { key: "color_filter", env: "LARP_COLOR_FILTER", store: SettingStore::MenuStyle, default: "0", domain: "0|10|20|30|40|50|60|70|80|90|100", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::color_filter" },
    SettingDef { key: "phone_touch", env: "LARP_PHONE_TOUCH", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::native::phone_touch" },
    // Wave 8.1-A Track Q (`Q-0.1..Q-0.8`, `Q-1.1..Q-1.3`, `Q-2.3`): zero-placebo single-source schema parity.
    // Zero-cache live post-FX (NEVER exposes cache-busting legacy LARP_NO_VIGNETTE).
    SettingDef { key: "dark_edges", env: "LARP_DARK_EDGES", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp::effects::on_live_fx_toggle" },
    SettingDef { key: "depth_of_field", env: "LARP_DEPTH_OF_FIELD", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp::effects::on_live_fx_toggle" },
    SettingDef { key: "no_aim_vignette", env: "LARP_NO_AIM_VIGNETTE", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp::effects::aim_vignette" },
    SettingDef { key: "screenfx_vignette", env: "LARP_SCREENFX_VIGNETTE", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::screenfx::vignette" },
    SettingDef { key: "screenfx_grain", env: "LARP_SCREENFX_GRAIN", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::screenfx::grain" },
    SettingDef { key: "screenfx_flares", env: "LARP_SCREENFX_FLARES", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::screenfx::flares" },
    SettingDef { key: "screenfx_ca", env: "LARP_SCREENFX_CA", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::screenfx::ca" },
    SettingDef { key: "luma_sharpen", env: "LARP_LUMASHARPEN", store: SettingStore::MenuStyle, default: "0", domain: "0|0.25|0.5|0.75|1|1.5|2", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::postfx::sharpen" },
    SettingDef { key: "vibrance", env: "LARP_VIBRANCE", store: SettingStore::MenuStyle, default: "0", domain: "-0.5|-0.25|0|0.15|0.25|0.5|0.75|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_gpu::postfx::vibrance" },
    // Display sync (`Q-0.2`).
    SettingDef { key: "vsync", env: "LARP_VSYNC", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::host::vsync" },
    SettingDef { key: "present_vsync", env: "LARP_PRESENT_VSYNC", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::host::present_vsync" },
    SettingDef { key: "no_tearing", env: "LARP_NO_TEARING", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::host::no_tearing" },
    // DualSense & controller mode (`Q-0.3`, `W22E-4` speaker Default OFF).
    SettingDef { key: "ds_speaker", env: "LARP_DS_SPEAKER", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::dualsense::speaker" },
    SettingDef { key: "ds_speaker_route", env: "LARP_DS_SPEAKER_ROUTE", store: SettingStore::MenuStyle, default: "both", domain: "both|pad_only|main_only", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::dualsense::speaker::route" },
    SettingDef { key: "ds_haptics", env: "LARP_DS_HAPTICS", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::dualsense::haptics" },
    SettingDef { key: "ds_bt_haptics", env: "LARP_DS_BT_HAPTICS", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::bt_haptics::set_enabled" },
    SettingDef { key: "controls_mode", env: "LARP_CONTROLS", store: SettingStore::MenuStyle, default: "auto", domain: "auto|pad|mnk", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::mouse::controls_mode" },
    // Unified DLSS-RR (`Q-0.4`, deprecated SR A-E excluded).
    SettingDef { key: "dlss_rr_preset", env: "LARP_DLSS_RR_PRESET", store: SettingStore::MenuStyle, default: "default", domain: "default|d|e|f", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::dlss::rr_preset" },
    SettingDef { key: "dlss_rr_scale", env: "LARP_DLSS_RR_SCALE", store: SettingStore::MenuStyle, default: "auto", domain: "auto|0.5|0.67|0.75|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::dlss::rr_scale" },
    // 16x Anisotropic Filtering (`Q-0.5`, runtime sampler descriptor — matches `flags.rs` RUNTIME_ONLY).
    SettingDef { key: "aniso_16", env: "LARP_ANISO_16", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::mip_bias::aniso_16" },
    // Default-OFF Weather / Rain Fixes (`Q-0.6`, Hurricane/story-weather tooltip).
    SettingDef { key: "rain_fix", env: "LARP_RAIN_FIX", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp::weather::rain_fix" },
    SettingDef { key: "weather_fix", env: "LARP_WEATHER_FIX", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp::weather::weather_fix" },
    // Player-facing display/input toggles (`Q-0.8`).
    SettingDef { key: "frame_warp", env: "LARP_FRAME_WARP", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::framewarp" },
    SettingDef { key: "frame_warp_max_deg", env: "LARP_FRAME_WARP_MAX_DEG", store: SettingStore::MenuStyle, default: "6", domain: "2|4|6|8|12", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Performance", consumer_id: "larp_gpu::framewarp::max_deg" },
    SettingDef { key: "no_letterbox", env: "LARP_NO_LETTERBOX", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp::letterbox" },
    SettingDef { key: "uw_cutscenes", env: "LARP_UW_CUTSCENES", store: SettingStore::MenuStyle, default: "original", domain: "original|fill", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp::letterbox::install_cutscene_zoom" },
    SettingDef { key: "uw_map", env: "LARP_UW_MAP", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::mapmouse::uw_map" },
    SettingDef { key: "ds_hid", env: "LARP_DS_HID", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::playstation::mode" },
    SettingDef { key: "gamepad_hide_cursor", env: "LARP_GAMEPAD_HIDE_CURSOR", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::mouse::gamepad_hide_cursor" },
    // Player input & hotkeys (`Q-1.1`, `Q-1.2`; F11 strictly forbidden!).
    SettingDef { key: "kb_throttle_ramp", env: "LARP_KB_THROTTLE_RAMP", store: SettingStore::MenuStyle, default: "0", domain: "0|smooth|80|160|250|400", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::vehicle::kb_throttle_ramp" },
    SettingDef { key: "mnk_enabled", env: "LARP_MNK", store: SettingStore::MenuStyle, default: "1", domain: "1|0", when: SettingApplyWhen::Restart, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::mouse::mnk_enabled" },
    SettingDef { key: "ds_wanted_lightbar", env: "LARP_DS_WANTED_LIGHTBAR", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::set_wanted_lightbar" },
    SettingDef { key: "xbox_view_tap_hold", env: "LARP_XBOX_VIEW_TAP_HOLD", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::set_xbox_view_tap_hold" },
    SettingDef { key: "auto_sprint", env: "LARP_AUTO_SPRINT", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::padcfg::set_auto_sprint" },
    SettingDef { key: "menu_key", env: "LARP_MENU_KEY", store: SettingStore::MenuStyle, default: "f10", domain: "f10|f12|home|insert|end|pageup|pagedown", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_hle::modules::gameinput::set_menu_key" },
    SettingDef { key: "panel_key", env: "LARP_PANEL_KEY", store: SettingStore::MenuStyle, default: "f9", domain: "f9|f12|home|insert|end|pageup|pagedown", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_hle::modules::gameinput::set_panel_key" },
    SettingDef { key: "first_person_key", env: "LARP_FIRST_PERSON_KEY", store: SettingStore::MenuStyle, default: "f7", domain: "f7|f8|f12|home|insert|end|pageup|pagedown", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Display", consumer_id: "larp_hle::modules::gameinput::set_first_person_key" },
    SettingDef { key: "edge_fnl", env: "LARP_EDGE_FNL", store: SettingStore::MenuStyle, default: "none", domain: "none|a|b|x|y|lb|rb|ls|rs|view|menu|up|down|left|right", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::padcfg::set_edge_fnl" },
    SettingDef { key: "edge_fnr", env: "LARP_EDGE_FNR", store: SettingStore::MenuStyle, default: "none", domain: "none|a|b|x|y|lb|rb|ls|rs|view|menu|up|down|left|right", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "Controls", consumer_id: "larp_hle::modules::gameinput::padcfg::set_edge_fnr" },
    // F10 scale & compile banner toggle (`Q-1.3`, `Q-2.3`).
    SettingDef { key: "menu_scale", env: "LARP_MENU_SCALE", store: SettingStore::MenuStyle, default: "100", domain: "75|85|100|115|125|150", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_hle::settings::look::set_menu_scale" },
    SettingDef { key: "hide_pipeline_banner", env: "LARP_HIDE_PIPELINE_BANNER", store: SettingStore::MenuStyle, default: "0", domain: "0|1", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::overlay::set_hide_pipeline_banner" },
    SettingDef { key: "shot_debug_info", env: "LARP_SHOT_DEBUG_INFO", store: SettingStore::MenuStyle, default: "compact", domain: "compact|f9|off", when: SettingApplyWhen::Live, affects_shader_cache: false, f10_page: "System", consumer_id: "larp_gpu::screenshot::set_debug_info_mode" },
];

/// Looks up a single-source [`SettingDef`] by its canonical key.
pub fn setting_def(key: &str) -> Option<&'static SettingDef> {
    SETTINGS_SCHEMA.iter().find(|def| def.key == key)
}

/// Whether `apps/larp/src/run.rs::menu_choices` forwards this setting from
/// `menu_style.ini` into its process environment variable before startup.
/// Includes every env-backed `SettingStore::MenuStyle` key plus legacy
/// `menu_style.ini` compatibility for `mfg_unlocker`.
pub const fn should_forward_menu_ini(def: &SettingDef) -> bool {
    !def.env.is_empty()
        && (matches!(def.store, SettingStore::MenuStyle)
            || matches!(def.key.as_bytes(), b"mfg_unlocker"))
}

/// All restart-forwarded `(key, env, store)` tuples derived directly from [`SETTINGS_SCHEMA`].
pub fn restart_forwarded_env_vars() -> Vec<RestartForwardVar> {
    SETTINGS_SCHEMA
        .iter()
        .filter(|def| should_forward_menu_ini(def))
        .map(|def| RestartForwardVar {
            key: def.key,
            env: def.env,
            store: def.store,
        })
        .collect()
}

/// Maps a persisted `menu_style.ini` value for `key` to the environment variable
/// value forwarded by `apps/larp/src/run.rs::menu_choices`.
/// Returning `None` preserves defaults and auto-gating (e.g., `raw_reflections = "1"`
/// leaves `LARP_RR_RAW` unset so `rrraw::Mode::Auto` stays gated to DLSS + RR).
pub fn map_menu_ini_value(key: &str, value: &str) -> Option<&'static str> {
    match key {
        "prompts" => match value {
            "xbox" => Some("xbox"),
            "playstation" => Some("playstation"),
            "nintendo" => Some("nintendo"),
            "keys" => Some("keys"),
            _ => None,
        },
        "ds_triggers" | "mfg_unlocker" | "panel_advanced_info" | "stretch"
        | "legacy_skip_grass" | "legacy_nan_scrub" | "phone_touch" | "dlss_nr"
        | "no_aim_vignette" | "vsync" | "present_vsync" | "no_tearing"
        | "ds_speaker" | "aniso_16" | "rain_fix" | "weather_fix"
        | "frame_warp" | "no_letterbox" | "uw_map" | "ds_wanted_lightbar"
        | "xbox_view_tap_hold" | "auto_sprint" | "hide_pipeline_banner" => {
            (value == "1").then_some("1")
        }
        "perf_overlay" => match value {
            "1" => Some("1"),
            "2" => Some("2"),
            _ => None,
        },
        "shot_debug_info" => match value {
            "compact" => Some("compact"),
            "f9" => Some("f9"),
            "off" => Some("off"),
            _ => None,
        },
        "dark_edges" | "depth_of_field" | "screenfx_vignette" | "screenfx_grain"
        | "screenfx_flares" | "screenfx_ca" | "ds_haptics" | "ds_bt_haptics"
        | "ds_hid" | "gamepad_hide_cursor" | "mnk_enabled" => (value == "0").then_some("0"),
        "uw_cutscenes" => match value {
            "original" => Some("original"),
            "fill" => Some("fill"),
            _ => None,
        },
        "luma_sharpen" => match value {
            "0.25" => Some("0.25"),
            "0.5" => Some("0.5"),
            "0.75" => Some("0.75"),
            "1" => Some("1"),
            "1.5" => Some("1.5"),
            "2" => Some("2"),
            _ => None,
        },
        "vibrance" => match value {
            "-0.5" => Some("-0.5"),
            "-0.25" => Some("-0.25"),
            "0.15" => Some("0.15"),
            "0.25" => Some("0.25"),
            "0.5" => Some("0.5"),
            "0.75" => Some("0.75"),
            "1" => Some("1"),
            _ => None,
        },
        "ds_speaker_route" => match value {
            "pad_only" => Some("pad_only"),
            "main_only" => Some("main_only"),
            _ => None,
        },
        "controls_mode" => match value {
            "pad" => Some("pad"),
            "mnk" => Some("mnk"),
            _ => None,
        },
        "dlss_rr_preset" => match value {
            "d" => Some("d"),
            "e" => Some("e"),
            "f" => Some("f"),
            _ => None,
        },
        "dlss_rr_scale" => match value {
            "0.5" => Some("0.5"),
            "0.67" => Some("0.67"),
            "0.75" => Some("0.75"),
            "1" => Some("1"),
            _ => None,
        },
        "frame_warp_max_deg" => match value {
            "2" => Some("2"),
            "4" => Some("4"),
            "8" => Some("8"),
            "12" => Some("12"),
            _ => None,
        },
        "kb_throttle_ramp" => match value {
            "smooth" => Some("smooth"),
            "80" => Some("80"),
            "160" => Some("160"),
            "250" => Some("250"),
            "400" => Some("400"),
            _ => None,
        },
        "menu_key" => match value {
            "f12" => Some("f12"),
            "home" => Some("home"),
            "insert" => Some("insert"),
            "end" => Some("end"),
            "pageup" => Some("pageup"),
            "pagedown" => Some("pagedown"),
            _ => None,
        },
        "panel_key" => match value {
            "f12" => Some("f12"),
            "home" => Some("home"),
            "insert" => Some("insert"),
            "end" => Some("end"),
            "pageup" => Some("pageup"),
            "pagedown" => Some("pagedown"),
            _ => None,
        },
        "first_person_key" => match value {
            "f8" => Some("f8"),
            "f12" => Some("f12"),
            "home" => Some("home"),
            "insert" => Some("insert"),
            "end" => Some("end"),
            "pageup" => Some("pageup"),
            "pagedown" => Some("pagedown"),
            _ => None,
        },
        "edge_fnl" | "edge_fnr" => match value {
            "a" => Some("a"),
            "b" => Some("b"),
            "x" => Some("x"),
            "y" => Some("y"),
            "lb" => Some("lb"),
            "rb" => Some("rb"),
            "ls" => Some("ls"),
            "rs" => Some("rs"),
            "view" => Some("view"),
            "menu" => Some("menu"),
            "up" => Some("up"),
            "down" => Some("down"),
            "left" => Some("left"),
            "right" => Some("right"),
            _ => None,
        },
        "menu_scale" => match value {
            "75" => Some("75"),
            "85" => Some("85"),
            "115" => Some("115"),
            "125" => Some("125"),
            "150" => Some("150"),
            _ => None,
        },
        "dlss_nr_scale" => match value {
            "50" | "2" => Some("50"),
            "75" | "3" => Some("75"),
            "100" | "4" => Some("100"),
            _ => None,
        },
        "dlss_nr_style" => match value {
            "standard" => Some("standard"),
            "cinematic" => Some("cinematic"),
            _ => None,
        },
        "dlss_nr_intensity" => match value {
            "0.20" => Some("0.20"),
            "0.40" => Some("0.40"),
            "0.60" => Some("0.60"),
            "0.80" => Some("0.80"),
            _ => None,
        },
        "panel_style" => match value {
            "sleek" => Some("sleek"),
            "classic" => Some("classic"),
            _ => None,
        },
        "panel_corner" => match value {
            "top-left" => Some("top-left"),
            "top-right" => Some("top-right"),
            "bottom-left" => Some("bottom-left"),
            "bottom-right" => Some("bottom-right"),
            _ => None,
        },
        "panel_scale" => match value {
            "75" => Some("75"),
            "100" => Some("100"),
            "125" => Some("125"),
            "150" => Some("150"),
            _ => None,
        },
        "panel_opacity" => match value {
            "0" => Some("0"),
            "25" => Some("25"),
            "50" => Some("50"),
            "75" => Some("75"),
            "90" => Some("90"),
            _ => None,
        },
        "panel_color" => match value {
            "buttercream" => Some("buttercream"),
            "black" => Some("black"),
            "plum" => Some("plum"),
            "graphite" => Some("graphite"),
            "navy" => Some("navy"),
            "petrol" => Some("petrol"),
            "forest" => Some("forest"),
            "wine" => Some("wine"),
            "violet" => Some("violet"),
            "brown" => Some("brown"),
            "midnight" => Some("midnight"),
            _ => None,
        },
        "overlay_theme" => match value {
            "buttercream" => Some("buttercream"),
            "buttercream_bright" => Some("buttercream_bright"),
            "buttercream_dark" => Some("buttercream_dark"),
            "tokyo_hc" => Some("tokyo_hc"),
            "vice_city" => Some("vice_city"),
            "matrix" => Some("matrix"),
            "velvet" => Some("velvet"),
            "midnight" => Some("midnight"),
            "obsidian" => Some("obsidian"),
            "frosting" => Some("frosting"),
            _ => None,
        },
        "panel_small_detail" => (value == "0").then_some("0"),
        "raw_reflections" => (value == "1").then_some("1"),
        "advisor" => (value == "0").then_some("1"),
        "display_mode" => match value {
            "windowed" => Some("windowed"),
            "borderless" => Some("borderless"),
            _ => None,
        },
        "legacy_bary_mode" => (value == "exact").then_some("exact"),
        "legacy_skip_shadow_mesh" => match value {
            "far" => Some("far"),
            "mid" => Some("mid"),
            _ => None,
        },
        "native_input" => match value {
            "0" => Some("0"),
            "1" => Some("1"),
            _ => None,
        },
        "upscaler_sharpener" => match value {
            "rcas" => Some("rcas"),
            "cas" => Some("cas"),
            "nis" => Some("nis"),
            _ => None,
        },
        "texture_sharpness" => match value {
            "sharp" => Some("sharp"),
            "soft" => Some("soft"),
            "off" => Some("off"),
            _ => None,
        },
        "color_filter" => match value {
            "0" => Some("0"),
            "10" => Some("10"),
            "20" => Some("20"),
            "30" => Some("30"),
            "40" => Some("40"),
            "50" => Some("50"),
            "60" => Some("60"),
            "70" => Some("70"),
            "80" => Some("80"),
            "90" => Some("90"),
            "100" => Some("100"),
            _ => None,
        },
        _ => None,
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Serializes [`SETTINGS_SCHEMA`] into deterministic JSON with zero external dependencies.
pub fn dump_settings_schema_json() -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(SETTINGS_SCHEMA.len() * 220 + 128);
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"schema_version\": {SETTINGS_SCHEMA_VERSION},");
    let _ = writeln!(out, "  \"count\": {},", SETTINGS_SCHEMA.len());
    out.push_str("  \"settings\": [\n");
    for (idx, def) in SETTINGS_SCHEMA.iter().enumerate() {
        out.push_str("    {\n");
        out.push_str("      \"key\": ");
        push_json_str(&mut out, def.key);
        out.push_str(",\n      \"env\": ");
        push_json_str(&mut out, def.env);
        out.push_str(",\n      \"store\": ");
        push_json_str(&mut out, def.store.as_str());
        out.push_str(",\n      \"default\": ");
        push_json_str(&mut out, def.default);
        out.push_str(",\n      \"domain\": ");
        push_json_str(&mut out, def.domain);
        out.push_str(",\n      \"when\": ");
        push_json_str(&mut out, def.when.as_str());
        let _ = writeln!(out, ",\n      \"affects_shader_cache\": {},", def.affects_shader_cache);
        out.push_str("      \"f10_page\": ");
        push_json_str(&mut out, def.f10_page);
        out.push_str(",\n      \"consumer_id\": ");
        push_json_str(&mut out, def.consumer_id);
        out.push_str("\n    }");
        if idx + 1 < SETTINGS_SCHEMA.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}");
    out
}

#[cfg(test)]
mod level_tests {
    use super::{BVH_QUALITY, Kind, QUALITY, SETTINGS, field};

    #[test]
    fn level_4_is_offered_for_bvh_quality_alone() {
        assert_eq!(&BVH_QUALITY[..QUALITY.len()], QUALITY);
        assert_eq!(BVH_QUALITY.len(), QUALITY.len() + 1);
        let top = BVH_QUALITY[QUALITY.len()];
        assert_eq!((top.text, top.value), ("ultra+", 4.0));
        for s in SETTINGS.iter() {
            let offered = s.choices.iter().any(|c| c.text == "ultra+");
            assert_eq!(offered, s.key == "bvh_quality", "{}", s.key);
        }
        let bvh = SETTINGS.iter().find(|s| s.key == "bvh_quality").expect("bvh_quality");
        assert_eq!(bvh.choices, BVH_QUALITY);
        assert_eq!(bvh.target, field(0x4f8, Kind::I32));
    }

    #[test]
    fn bvh_quality_waits_for_restart_and_sharpen_stays_live_at_2c8() {
        let bvh = SETTINGS.iter().find(|s| s.key == "bvh_quality").expect("bvh_quality");
        assert!(matches!(bvh.when, super::When::Start(_)), "{:?}", bvh.when);
        assert_eq!(
            super::setting_def("bvh_quality").expect("bvh_quality schema").when,
            super::SettingApplyWhen::Restart
        );
        let async_c = SETTINGS.iter().find(|s| s.key == "async_compute_enabled").expect("async_compute_enabled");
        assert!(matches!(async_c.when, super::When::Start(_)), "{:?}", async_c.when);
        assert_eq!(
            super::setting_def("async_compute_enabled").expect("async_compute_enabled schema").when,
            super::SettingApplyWhen::Restart
        );
        let sharpen = SETTINGS.iter().find(|s| s.key == "sharpen_intensity").expect("sharpen_intensity");
        assert_eq!(sharpen.target, field(0x2c8, Kind::F32));
        assert_eq!(sharpen.when, super::When::Now);
        assert_eq!(
            super::setting_def("sharpen_intensity").expect("sharpen_intensity schema").when,
            super::SettingApplyWhen::Live
        );
    }

    #[test]
    fn w8e1_three_engine_quality_fields_are_exposed() {
        for (key, at) in [
            ("ambient_lighting_quality", 0x494),
            ("particle_lighting_quality", 0x578),
            ("volumetrics_raymarch_quality", 0x5e4),
        ] {
            let s = SETTINGS.iter().find(|s| s.key == key).expect(key);
            assert_eq!(s.target, field(at, Kind::I32), "{key}");
            assert_eq!(s.choices, QUALITY, "{key}");
            assert_eq!(s.when, super::When::Reset, "{key}");
        }
    }

    #[test]
    fn w9e2_three_native_hdr_fields_are_live_on_picture_page() {
        for (key, at, first, last) in [
            ("hdr_peak_brightness", 0x484, 400.0, 4000.0),
            ("hdr_black_level", 0x488, 0.0, 100.0),
            ("hdr_brightness", 0x474, 0.0, 100.0),
        ] {
            let s = SETTINGS.iter().find(|s| s.key == key).expect(key);
            assert_eq!(s.page, super::Page::Picture, "{key}");
            assert_eq!(s.target, field(at, Kind::U32), "{key}");
            assert_eq!(s.when, super::When::Now, "{key}");
            assert_eq!(s.choices.first().unwrap().value, first, "{key}");
            assert_eq!(s.choices.last().unwrap().value, last, "{key}");
        }
    }

    #[test]
    fn w10d1_fsr_version_and_full_size_reflections_are_registered() {
        let fsr = SETTINGS.iter().find(|s| s.key == "fsr_version").expect("fsr_version");
        assert_eq!(fsr.page, super::Page::Picture);
        assert_eq!(fsr.target, super::Target::FsrVersion);
        assert_eq!(fsr.env, Some("LARP_FSR_VERSION"));
        assert_eq!(fsr.when, super::When::Reset);
        assert_eq!(fsr.target.layer_default(), Some("auto"));

        let refl = SETTINGS.iter().find(|s| s.key == "full_size_reflections").expect("full_size_reflections");
        assert_eq!(refl.page, super::Page::Picture);
        assert_eq!(refl.target, super::Target::FullSizeReflections);
        assert_eq!(refl.env, None);
        assert!(matches!(refl.when, super::When::Start(_)));
        assert_eq!(refl.target.layer_default(), Some("off"));
    }

    #[test]
    fn w10d2_ai_and_physics_fw_settings_have_zero_collisions() {
        let expected = [
            ("ai_behavior_quality", 0x688),
            ("ai_components_quality", 0x68c),
            ("ai_motion_quality", 0x690),
            ("ai_timeslicing_quality", 0x694),
            ("physics_quality", 0x6e8),
        ];
        for (key, at) in expected {
            let s = SETTINGS.iter().find(|s| s.key == key).expect(key);
            assert_eq!(s.target, field(at, Kind::I32), "{key}");
            assert_eq!(s.choices, QUALITY, "{key}");
            assert!(at + 4 <= super::BLOCK_SIZE, "{key} out of BLOCK_SIZE");
        }
        let mut spans: Vec<(usize, usize, &str)> = Vec::new();
        for s in SETTINGS.iter() {
            match s.target {
                super::Target::Field { at, kind } => {
                    let len = if kind == Kind::Bool { 1 } else { 4 };
                    assert!(at + len <= super::BLOCK_SIZE, "{} out of BLOCK_SIZE", s.key);
                    spans.push((at, at + len, s.key));
                }
                super::Target::OutputSize { width_at, height_at } => {
                    spans.push((width_at, width_at + 4, s.key));
                    spans.push((height_at, height_at + 4, s.key));
                }
                _ => {}
            }
        }
        spans.sort();
        for pair in spans.windows(2) {
            if expected.iter().any(|&(k, _)| k == pair[0].2 || k == pair[1].2) {
                assert!(pair[0].1 <= pair[1].0, "fw_settings offset collision: {pair:?}");
            }
        }
    }

    #[test]
    fn w11_boot_only_guards_and_5k2k_preset() {
        let rt_local = SETTINGS.iter().find(|s| s.key == "rt_local_shadows").expect("rt_local_shadows");
        assert_eq!(rt_local.target, field(0x58c, Kind::I32));
        assert_eq!(rt_local.choices, QUALITY);
        assert!(matches!(rt_local.when, super::When::Start(_)));

        let tree_tess = SETTINGS.iter().find(|s| s.key == "tree_tessellation_enabled").expect("tree_tessellation_enabled");
        assert_eq!(tree_tess.target, field(0x5cc, Kind::Bool));
        assert_eq!(tree_tess.choices, super::SWITCH);
        assert!(matches!(tree_tess.when, super::When::Start(_)));

        let res = SETTINGS.iter().find(|s| s.key == "resolution").expect("resolution");
        let idx = res.choices.iter().position(|c| c.text == "5120x2160").expect("5120x2160 preset");
        assert_eq!(super::size_of(res.choices[idx].value), (5120, 2160));
        assert_eq!(res.choices[idx - 1].text, "5120x2880");
        assert_eq!(res.choices[idx + 1].text, "3840x2400");
        let mut names: Vec<&str> = res.choices.iter().map(|c| c.text).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), res.choices.len(), "duplicate resolution preset");
    }

    #[test]
    fn sub_720p_16x9_presets_parse_and_route_through_native_mode_patch() {
        let res = SETTINGS.iter().find(|s| s.key == "resolution").expect("resolution");
        for (text, w, h) in [
            ("1024x576", 1024, 576),
            ("960x540", 960, 540),
        ] {
            let c = res.choices.iter().find(|c| c.text == text).unwrap_or_else(|| panic!("missing {text}"));
            assert_eq!(super::size_of(c.value), (w, h));
            assert!(!super::title_lists(w, h), "{text} must route through ultrawide_output");
            assert_eq!(w * 9, h * 16, "{text} must be exact 16:9");
        }
        assert!(
            !res.choices.iter().any(|c| c.text == "800x450"),
            "800x450 trips a title breakpoint and must remain removed"
        );
    }

    #[test]
    fn w12a_21a_and_w11a_pp_13_crash_prone_toggles_apply_only_at_startup() {
        let start_only = [
            "volumetrics_raymarch_resolution_unclamped",
            "async_compute_enabled",
            "rt_lod_light_shadows",
            "rt_dynamic_shadows",
            "shadow_alpha_tinted_shadows",
            "shadow_long_shadows",
            "shadow_particle_shadows",
            "transfer_queues_enabled",
            "tree_tessellation_enabled",
            "water_reflection_res_x",
            "water_reflection_res_y",
            "water_reflection_ssr",
            "map_msaa",
            "vrs_enabled",
        ];
        for key in start_only {
            let s = SETTINGS.iter().find(|s| s.key == key).unwrap_or_else(|| panic!("missing {key}"));
            assert!(matches!(s.when, super::When::Start(_)), "{key}: expected When::Start, got {:?}", s.when);
        }
        for key in ["resolution", "upscaler", "upscaler_mode", "volumetrics_lighting_quality"] {
            let s = SETTINGS.iter().find(|s| s.key == key).unwrap_or_else(|| panic!("missing {key}"));
            assert_eq!(s.when, super::When::Reset, "{key}: expected When::Reset, got {:?}", s.when);
        }
    }

    #[test]
    fn peg3_offsets_clamps_monotonic_shadows_and_rt_backups() {
        let find = |key: &str| SETTINGS.iter().find(|s| s.key == key).unwrap_or_else(|| panic!("missing {key}"));

        // Real sharpening offsets (`+0x2C8` f32 + `+0x5B0` bool); inert `+0x5B4` removed.
        let sharpen = find("sharpen_intensity");
        assert_eq!(sharpen.target, field(0x2c8, Kind::F32));
        let internal_sharpen = find("internal_sharpen");
        assert_eq!(internal_sharpen.target, field(0x5b0, Kind::Bool));
        assert_eq!(internal_sharpen.choices, super::SWITCH);
        assert!(SETTINGS.iter().all(|s| !matches!(s.target, super::Target::Field { at: 0x5b4, .. })));

        // Inverted `+0x4A0` reordered monotonically: 1280 (1) < 1536 (0) < 2048 (2) < 4096 (3).
        let dir = find("directional_shadow_quality");
        assert_eq!(dir.target, field(0x4a0, Kind::I32));
        assert_eq!(
            dir.choices.iter().map(|c| (c.text, c.value)).collect::<Vec<_>>(),
            vec![("low", 1.0), ("medium", 0.0), ("high", 2.0), ("ultra", 3.0)]
        );
        let map_size = |raw: f64| match raw as i32 {
            1 => 1280,
            0 => 1536,
            2 => 2048,
            3 => 4096,
            other => panic!("unexpected directional_shadow_quality raw {other}"),
        };
        let sizes: Vec<u32> = dir.choices.iter().map(|c| map_size(c.value)).collect();
        assert_eq!(sizes, vec![1280, 1536, 2048, 4096]);
        assert!(sizes.windows(2).all(|w| w[0] < w[1]));

        // `+0x59C` capped at 0..=2 (raw 3 degrades back to 1/2).
        let alpha = find("shadow_alpha_shadow_quality");
        assert_eq!(alpha.target, field(0x59c, Kind::I32));
        assert_eq!(alpha.choices, super::QUALITY_TO_HIGH);
        assert_eq!(super::clamp_field_value(0x59c, Kind::I32, -1.0), 0.0);
        assert_eq!(super::clamp_field_value(0x59c, Kind::I32, 0.0), 0.0);
        assert_eq!(super::clamp_field_value(0x59c, Kind::I32, 2.0), 2.0);
        assert_eq!(super::clamp_field_value(0x59c, Kind::I32, 3.0), 2.0);
        assert_eq!(super::clamp_field_value(0x59c, Kind::I32, f64::NAN), 0.0);

        // `+0x50C` and `+0x614` are clamped [0.0..=1.0] floats.
        for (key, at) in [
            ("directional_screen_space_shadow_quality", 0x50c),
            ("world_height_shadow_quality", 0x614),
        ] {
            let s = find(key);
            assert_eq!(s.target, field(at, Kind::F32), "{key}");
            assert_eq!(s.choices, super::UNIT_FLOAT, "{key}");
            assert_eq!(super::clamp_field_value(at, Kind::F32, -0.5), 0.0, "{key}");
            assert_eq!(super::clamp_field_value(at, Kind::F32, 0.25), 0.25, "{key}");
            assert_eq!(super::clamp_field_value(at, Kind::F32, 1.0), 1.0, "{key}");
            assert_eq!(super::clamp_field_value(at, Kind::F32, 3.0), 1.0, "{key}");
            assert_eq!(super::clamp_field_value(at, Kind::F32, f64::NAN), 0.0, "{key}");
        }

        // Newly exposed `+0x4B0` (0..=3) and `+0x5BC` (0..=2).
        let hair = find("hair_display_quality");
        assert_eq!(hair.target, field(0x4b0, Kind::I32));
        assert_eq!(hair.choices, QUALITY);
        assert_eq!(super::clamp_field_value(0x4b0, Kind::I32, -2.0), 0.0);
        assert_eq!(super::clamp_field_value(0x4b0, Kind::I32, 5.0), 3.0);

        let tvt = find("terrain_virtual_texture_quality");
        assert_eq!(tvt.target, field(0x5bc, Kind::I32));
        assert_eq!(tvt.choices, super::QUALITY_TO_HIGH);
        assert_eq!(super::clamp_field_value(0x5bc, Kind::I32, -1.0), 0.0);
        assert_eq!(super::clamp_field_value(0x5bc, Kind::I32, 3.0), 2.0);

        // RT-shadow raster backups: `+0x4A0 = 1` (1280) and `+0x4B8 = 0`.
        assert_eq!(find("local_shadow_quality").target, field(0x4b8, Kind::I32));
        assert_eq!(super::rt_shadow_raster_backup("directional_shadow_quality"), Some(("low", 1.0)));
        assert_eq!(super::rt_shadow_raster_backup("local_shadow_quality"), Some(("low", 0.0)));
        assert_eq!(super::rt_shadow_raster_backup("shadow_soft_shadows"), None);

        // Zero byte-span collisions for all PEG-3 touched/added fields.
        let touched = [
            "sharpen_intensity",
            "internal_sharpen",
            "directional_shadow_quality",
            "hair_display_quality",
            "local_shadow_quality",
            "directional_screen_space_shadow_quality",
            "shadow_alpha_shadow_quality",
            "terrain_virtual_texture_quality",
            "world_height_shadow_quality",
        ];
        let mut spans: Vec<(usize, usize, &str)> = Vec::new();
        for s in SETTINGS.iter() {
            match s.target {
                super::Target::Field { at, kind } => {
                    let len = if kind == Kind::Bool { 1 } else { 4 };
                    assert!(at + len <= super::BLOCK_SIZE, "{} out of BLOCK_SIZE", s.key);
                    spans.push((at, at + len, s.key));
                }
                super::Target::OutputSize { width_at, height_at } => {
                    spans.push((width_at, width_at + 4, s.key));
                    spans.push((height_at, height_at + 4, s.key));
                }
                _ => {}
            }
        }
        spans.sort();
        for pair in spans.windows(2) {
            if touched.iter().any(|&k| k == pair[0].2 || k == pair[1].2) {
                assert!(pair[0].1 <= pair[1].0, "offset collision: {pair:?}");
            }
        }
    }

    #[test]
    fn rt_directional_shadows_exposes_low_through_ultra() {
        let rt_sun = SETTINGS
            .iter()
            .find(|s| s.key == "rt_directional_shadows")
            .expect("rt_directional_shadows");
        assert_eq!(rt_sun.target, field(0x588, Kind::I32));
        assert_eq!(rt_sun.choices, QUALITY);
        assert_eq!(
            rt_sun.choices.iter().map(|c| (c.text, c.value)).collect::<Vec<_>>(),
            vec![("low", 0.0), ("medium", 1.0), ("high", 2.0), ("ultra", 3.0)]
        );
        assert_eq!(rt_sun.when, super::When::Now);
    }

    #[test]
    fn ui_plane_matches_vodka_backbuffer_budget_sizes() {
        assert_eq!(super::ui_plane(3840, 2160), (3840, 2160));
        assert_eq!(super::ui_plane(1920, 1080), (3840, 2160));
        assert_eq!(super::ui_plane(0, 1440), (3840, 2160));
        assert_eq!(super::ui_plane(2560, 1080), (5120, 2160));
        assert_eq!(super::ui_plane(3440, 1440), (5160, 2160));
    }

    #[test]
    fn settings_schema_covers_all_settings_with_zero_drift() {
        use std::collections::HashSet;

        let mut seen = HashSet::with_capacity(super::SETTINGS_SCHEMA.len());
        for def in super::SETTINGS_SCHEMA {
            assert!(
                seen.insert(def.key),
                "duplicate SETTINGS_SCHEMA key: {}",
                def.key
            );
            assert!(!def.key.is_empty(), "empty key in SETTINGS_SCHEMA");
            assert!(!def.domain.is_empty(), "empty domain for {}", def.key);
            assert!(!def.default.is_empty(), "empty default for {}", def.key);
            assert!(!def.f10_page.is_empty(), "empty f10_page for {}", def.key);
            assert!(
                !def.consumer_id.is_empty(),
                "empty consumer_id for {}",
                def.key
            );
        }

        for s in SETTINGS {
            let def = super::setting_def(s.key)
                .unwrap_or_else(|| panic!("SETTINGS key `{}` missing from SETTINGS_SCHEMA", s.key));
            assert_eq!(def.store, super::SettingStore::SettingsIni, "{}", s.key);
            assert_eq!(def.env, s.env.unwrap_or(""), "env mismatch for {}", s.key);
            let expected_when = match s.when {
                super::When::Now => super::SettingApplyWhen::Live,
                super::When::Reset => super::SettingApplyWhen::FrameReset,
                super::When::Start(_) => super::SettingApplyWhen::Restart,
            };
            assert_eq!(def.when, expected_when, "when mismatch for {}", s.key);
        }

        // The 6 previously drifted Store::Menu keys must exist with real consumer IDs.
        for (key, env) in [
            ("panel_advanced_info", "LARP_PANEL_ADVANCED_INFO"),
            ("upscaler_sharpener", "LARP_SHARPEN_MODE"),
            ("raw_reflections", "LARP_RR_RAW"),
            ("texture_sharpness", "LARP_TEXTURE_SHARPNESS"),
            ("color_filter", "LARP_COLOR_FILTER"),
            ("phone_touch", "LARP_PHONE_TOUCH"),
        ] {
            let def = super::setting_def(key).unwrap_or_else(|| panic!("missing {key}"));
            assert_eq!(def.store, super::SettingStore::MenuStyle, "{key}");
            assert_eq!(def.env, env, "{key}");
            assert!(!def.consumer_id.is_empty(), "{key}");
        }

        // Official DLSS 5 Neural Rendering live MenuStyle entries (`Cache: NONE`).
        for (key, env, def_val, domain, consumer) in [
            ("dlss_nr", "LARP_DLSS_NR", "0", "0|1", "larp_gpu::dlssnr::set_live_enabled"),
            ("dlss_nr_scale", "LARP_DLSS_NR_SCALE", "67", "50|67|75|100", "larp_gpu::dlssnr::ask_scale_quarters"),
            ("dlss_nr_style", "LARP_DLSS_NR_STYLE", "natural", "standard|natural|cinematic", "larp_gpu::dlssnr::ask_style"),
            ("dlss_nr_intensity", "LARP_DLSS_NR_INTENSITY", "1.00", "0.20|0.40|0.60|0.80|1.00", "larp_gpu::dlssnr::ask_intensity"),
        ] {
            let def = super::setting_def(key).unwrap_or_else(|| panic!("missing {key}"));
            assert_eq!(def.store, super::SettingStore::MenuStyle, "{key}");
            assert_eq!(def.env, env, "{key}");
            assert_eq!(def.default, def_val, "{key}");
            assert_eq!(def.domain, domain, "{key}");
            assert_eq!(def.when, super::SettingApplyWhen::Live, "{key}");
            assert!(!def.affects_shader_cache, "{key}");
            assert_eq!(def.f10_page, "Performance", "{key}");
            assert_eq!(def.consumer_id, consumer, "{key}");
        }
        assert_eq!(super::map_menu_ini_value("dlss_nr", "1"), Some("1"));
        assert_eq!(super::map_menu_ini_value("dlss_nr", "0"), None);
        assert_eq!(super::map_menu_ini_value("dlss_nr_scale", "50"), Some("50"));
        assert_eq!(super::map_menu_ini_value("dlss_nr_scale", "2"), Some("50"));
        assert_eq!(super::map_menu_ini_value("dlss_nr_scale", "75"), Some("75"));
        assert_eq!(super::map_menu_ini_value("dlss_nr_scale", "3"), Some("75"));
        assert_eq!(super::map_menu_ini_value("dlss_nr_scale", "100"), Some("100"));
        assert_eq!(super::map_menu_ini_value("dlss_nr_scale", "4"), Some("100"));
        assert_eq!(super::map_menu_ini_value("dlss_nr_scale", "67"), None);
        assert_eq!(super::map_menu_ini_value("dlss_nr_style", "standard"), Some("standard"));
        assert_eq!(super::map_menu_ini_value("dlss_nr_style", "cinematic"), Some("cinematic"));
        assert_eq!(super::map_menu_ini_value("dlss_nr_style", "natural"), None);
        for v in ["0.20", "0.40", "0.60", "0.80"] {
            assert_eq!(super::map_menu_ini_value("dlss_nr_intensity", v), Some(v));
        }
        assert_eq!(super::map_menu_ini_value("dlss_nr_intensity", "1.00"), None);

        // Restart forwarding must cover all env-backed MenuStyle entries + legacy mfg_unlocker.
        let forwarded = super::restart_forwarded_env_vars();
        let expected_forwarded = super::SETTINGS_SCHEMA
            .iter()
            .filter(|def| def.store == super::SettingStore::MenuStyle && !def.env.is_empty())
            .count()
            + 1;
        assert_eq!(forwarded.len(), expected_forwarded, "forwarded count must match MenuStyle env keys + mfg_unlocker");
        let fwd_keys: HashSet<&str> = forwarded.iter().map(|e| e.key).collect();
        assert_eq!(fwd_keys.len(), forwarded.len(), "duplicate forwarded key");
        for def in super::SETTINGS_SCHEMA {
            if def.store == super::SettingStore::MenuStyle && !def.env.is_empty() {
                assert!(
                    fwd_keys.contains(def.key),
                    "MenuStyle key `{}` not forwarded",
                    def.key
                );
            }
        }
        assert!(fwd_keys.contains("mfg_unlocker"));
        for key in ["dlss_nr", "dlss_nr_scale", "dlss_nr_style", "dlss_nr_intensity"] {
            assert!(fwd_keys.contains(key), "missing {key} in restart_forwarded_env_vars()");
        }
    }

    #[test]
    fn dump_settings_schema_json_is_deterministic_and_well_formed() {
        let a = super::dump_settings_schema_json();
        let b = super::dump_settings_schema_json();
        assert_eq!(a, b);
        assert!(a.starts_with("{\n  \"schema_version\": 1,\n"));
        assert!(a.contains(&format!("  \"count\": {},\n", super::SETTINGS_SCHEMA.len())));
        assert!(a.ends_with("  ]\n}"));
        assert_eq!(a.matches("    {\n      \"key\": ").count(), super::SETTINGS_SCHEMA.len());
        let mut escaped = String::new();
        super::push_json_str(&mut escaped, "a\"b\\c\n\t\x01");
        assert_eq!(escaped, "\"a\\\"b\\\\c\\n\\t\\u0001\"");
    }

    #[test]
    fn vrr_sub_refresh_fps_caps_present_in_settings_and_schema() {
        // Formula from FN2-P0.9 / 09-darner: r - r*r/3600 for 120/144/165/240 Hz
        // (116.0, 138.24, 157.44 -> 158, 224.0).
        let caps = [116u32, 138, 158, 224];
        let rates = [120.0f64, 144.0, 165.0, 240.0];
        for (rate, cap) in rates.into_iter().zip(caps) {
            let exact = rate - (rate * rate) / 3600.0;
            assert!((exact - f64::from(cap)).abs() < 1.0, "{rate} Hz -> {exact} vs {cap}");
        }
        for key in ["frame_rate", "frame_cap"] {
            let setting = SETTINGS
                .iter()
                .find(|s| s.key == key)
                .unwrap_or_else(|| panic!("missing setting `{key}`"));
            let schema = super::setting_def(key).unwrap();
            for cap in caps {
                let text = cap.to_string();
                assert!(
                    setting.choices.iter().any(|c| c.text == text && c.value == f64::from(cap)),
                    "{key} missing VRR cap {text}"
                );
                assert!(
                    schema.domain.split('|').any(|d| d == text),
                    "{key} schema domain missing VRR cap {text}: {}",
                    schema.domain
                );
            }
        }
    }

    #[test]
    fn wave_81_track_q_schema_invariants_and_no_f11_or_no_vignette() {
        use std::collections::HashSet;
        let mut keys = HashSet::new();
        for def in super::SETTINGS_SCHEMA {
            assert!(keys.insert(def.key), "duplicate SETTINGS_SCHEMA key `{}`", def.key);
            assert_ne!(def.env, "LARP_NO_VIGNETTE", "cache-busting LARP_NO_VIGNETTE must never be in SETTINGS_SCHEMA");
            if matches!(def.key, "menu_key" | "panel_key" | "first_person_key") {
                assert!(!def.domain.split('|').any(|v| v.eq_ignore_ascii_case("f11")), "{} must never offer F11", def.key);
            }
        }
        assert_eq!(super::setting_def("ds_speaker").unwrap().default, "0", "DualSense speaker must default OFF");
        assert_eq!(super::setting_def("rain_fix").unwrap().default, "0", "rain_fix must default OFF");
        assert_eq!(super::setting_def("weather_fix").unwrap().default, "0", "weather_fix must default OFF");
        assert!(!super::setting_def("aniso_16").unwrap().affects_shader_cache, "aniso_16 mutates runtime samplers only (flags.rs RUNTIME_ONLY)");
        assert_eq!(super::setting_def("perf_overlay").unwrap().domain, "0|1|2");
        assert_eq!(super::map_menu_ini_value("perf_overlay", "0"), None);
        assert_eq!(super::map_menu_ini_value("perf_overlay", "1"), Some("1"));
        assert_eq!(super::map_menu_ini_value("perf_overlay", "2"), Some("2"));
        assert_eq!(super::map_menu_ini_value("rain_fix", "0"), None);
        assert_eq!(super::map_menu_ini_value("rain_fix", "1"), Some("1"));
        assert_eq!(super::map_menu_ini_value("menu_key", "f11"), None);
        assert_eq!(super::map_menu_ini_value("panel_key", "f11"), None);
        assert_eq!(super::map_menu_ini_value("first_person_key", "f11"), None);
        assert_eq!(super::map_menu_ini_value("first_person_key", "f8"), Some("f8"));
        assert_eq!(super::map_menu_ini_value("edge_fnl", "none"), None);
        assert_eq!(super::map_menu_ini_value("edge_fnl", "ls"), Some("ls"));
        assert_eq!(super::map_menu_ini_value("edge_fnr", "rs"), Some("rs"));
        assert_eq!(super::map_menu_ini_value("edge_fnr", "invalid"), None);
        assert!(super::setting_def("language").unwrap().domain.split('|').any(|d| d == "vi"));
        assert!(super::setting_def("fov_third_on_foot").unwrap().domain.starts_with("70|75|80|"));
        assert!(super::setting_def("frame_cap").unwrap().domain.contains("|20|"));
    }
}
