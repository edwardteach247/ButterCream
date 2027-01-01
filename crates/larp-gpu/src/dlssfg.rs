//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, or AMD's FSR frame
//! generation ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one, two or three: 2x to 4x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to three, FSR one); off until
//! asked. Unless one is named, DLSS generates where NGX offers frame
//! generation, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! DittoSR's generator ([`Generator::Ditto`]) is the FSR path
//! ([`crate::fsrfg`]) on DittoSR's runtime ([`crate::ffx::Library::Ditto`]),
//! one frame to each of the title's. It is named, never the default.
//!
//! DLSS's feature is NGX's frame generation, made and evaluated through the
//! same core the upscaler uses ([`crate::dlss`]); nothing of NVIDIA's is
//! linked. FSR's context is made and driven through AMD's runtime
//! ([`crate::ffx`]). Both write into the same pictures of ours, and need
//! the same three things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! At a present the frames between the last picture and this one are
//! generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! The title's present call never waits for any of it.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - on: the presenting side ([`Presenting`]) is made there and the pacer
//!   started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the feature is
//!   made at the first frame with inputs;
//! - off: what waits of the last frame is caught up with, our lists are
//!   waited for, and the presenting side, the feature, our pictures and
//!   input copies are released; the title's presents go the plain way, as
//!   in a run that never had frame generation;
//! - from one count to another: the feature stays, since the count is
//!   given to it with each evaluation (`DLSSG.MultiFrameCount`), not at its
//!   making; our pictures are made again for the new count and its next
//!   evaluation starts anew;
//! - from one generator to the other: the other's feature is made at the
//!   next frame with inputs, and the one before goes once the lists that
//!   named it have run; the generation starts anew.
//!
//! A generator given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why; unless one is named, the other generates if it
//! can. A feature a generator refuses to make is not asked of it again
//! for the same picture, render size and flags; it steps aside meanwhile,
//! and the other does not take over.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMMAND_QUEUE_FLAG_NONE, D3D12_COMMAND_QUEUE_PRIORITY_HIGH, D3D12_FENCE_FLAG_NONE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING, IDXGISwapChain3};
use windows::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
use windows::core::{Interface, PCWSTR};

use crate::dlss::{Map, Params, succeeded};
use crate::host::{Host, HostList};
use crate::object::This;
use crate::reflex::Presentation;

/// `NVSDK_NGX_Feature_FrameGeneration`.
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;

/// `NVSDK_NGX_Result_FAIL_FeatureNotSupported` (`09-darner 5f10fae1`):
/// holds for every picture/size, so Auto FG falls back to FSR-FG immediately without parking.
const NGX_FEATURE_NOT_SUPPORTED: u32 = 0xBAD0_0001;

/// `NVSDK_NGX_Result_FAIL_InvalidParameter` (`02-larpcity #3782`).
const NGX_INVALID_PARAMETER: u32 = 0xBAD0_0005;

#[inline]
fn ngx_feature_not_supported(result: u32) -> bool {
    result == NGX_FEATURE_NOT_SUPPORTED
}

/// The most frames generated to one of the title's (a 6x rate).
pub(crate) const MOST_GENERATED: u32 = 5;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the kept frame and the generated ones) are in
/// between the lists that use them: the two they are shown from, a copy
/// where a picture has the window's size and nothing lies over it, a draw
/// where not.
const PICTURE_REST: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through NGX.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
    /// The layer's own, from the title's motion vectors ([`crate::mvfg`]).
    Mvfg,
    /// DittoSR's, through its runtime, on the same path as AMD's.
    Ditto,
    /// Skodar: NVIDIA's, through Streamline ([`crate::skodar`]), whose swap chain
    /// shows and paces the frames itself. Opt-in only; never the default.
    Skodar,
}

const GENERATORS: usize = 5;

impl Generator {
    const ALL: [Generator; GENERATORS] =
        [Generator::Dlss, Generator::Fsr, Generator::Mvfg, Generator::Ditto, Generator::Skodar];

    // MVFG scatters one key per motion texel; the vendor contexts take the depth grid (`#6863`).
    fn input_size(self, render: [u32; 2], vectors_size: [u32; 2]) -> [u32; 2] {
        match self {
            Generator::Mvfg => vectors_size,
            Generator::Dlss | Generator::Fsr | Generator::Ditto | Generator::Skodar => render,
        }
    }

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
            Generator::Mvfg => "MVFG",
            Generator::Ditto => "DittoSR",
            Generator::Skodar => "Skodar",
        }
    }

    /// The FidelityFX runtime of a generator on the FSR path.
    fn library(self) -> crate::ffx::Library {
        match self {
            Generator::Ditto => crate::ffx::Library::Ditto,
            _ => crate::ffx::Library::Amd,
        }
    }
}

/// The count last given to [`ask`].
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 3 MVFG,
/// 4 DittoSR, 5 Skodar, 6 XeSS, 0 the default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// [`prepare`]'s findings by generator: the most frames it generates to one
/// of the title's, or why it is not there.
static OFFERED: [OnceLock<Result<u32, String>>; GENERATORS] = [const { OnceLock::new() }; GENERATORS];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; GENERATORS] = [const { OnceLock::new() }; GENERATORS];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// Dedicated VRAM threshold below which generated frames default to at most
/// 2x (`1` generated) to prevent driver resets under memory pressure; lift
/// with `LARP_FG_SMALL_CARD_ANY=1`.
pub(crate) const SMALL_CARD_MB: u32 = 10 * 1024;

fn small_card_any() -> bool {
    static ANY: OnceLock<bool> = OnceLock::new();
    *ANY.get_or_init(|| {
        std::env::var("LARP_FG_SMALL_CARD_ANY").ok().is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "on" | "true" | "yes"
            )
        })
    })
}

fn small_card(most: u32, own_mb: u32) -> u32 {
    if !small_card_any() && own_mb != 0 && own_mb < SMALL_CARD_MB {
        most.min(1)
    } else {
        most
    }
}

fn rtx_20_30(generator: Generator, most: u32, turing_or_ampere: bool) -> u32 {
    if matches!(generator, Generator::Dlss | Generator::Skodar) && turing_or_ampere {
        most.min(1)
    } else {
        most
    }
}

/// Applies the card-VRAM (<10 GiB) and RTX 20/30 2x safety caps uniformly
/// across `found()`, `wanted()`, `slfg::switch()`, and `skodar::present()`.
pub(crate) fn cap_generated(generator: Generator, most: u32) -> u32 {
    let most = small_card(most, crate::vendor::own_mb());
    rtx_20_30(
        generator,
        most,
        crate::vendor::turing_or_ampere(crate::vendor::vendor(), crate::vendor::device()),
    )
}

fn found(generator: Generator) -> Option<Result<u32, String>> {
    let found = OFFERED[generator.index()].get().cloned();
    let found = match found {
        Some(Ok(_)) if generator == Generator::Skodar => Some(available_skodar()),
        found => found,
    };
    let found = match found {
        // Past what the card reports with the RTX 40 unlock (`crate::mfg_unlock`) or MFG Unlocker loaded.
        Some(Ok(most))
            if matches!(generator, Generator::Dlss | Generator::Skodar)
                && (crate::mfg_unlock::unlocked_now() || crate::mfg_unlocker::loaded()) =>
        {
            Some(Ok(most.max(MOST_GENERATED)))
        }
        other => other,
    };
    found.map(|res| res.map(|most| cap_generated(generator, most)))
}

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none()
        && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
        && (generator != Generator::Skodar || available_skodar().is_ok())
}

// V7-A7e Bucket 4 tombstone: dead placebo LARP_FG_ANY_RATE / fg_any_rate / display_most_for deleted (literal `let _ = fg_any_rate()`).

/// `W15C-6` (`09-darner`): optional `DLSSG.BidirectionalDistortionField` tag/ID (`50`).
#[allow(dead_code)]
pub(crate) const BIDIRECTIONAL_DISTORTION_FIELD_ID: u32 = 50;

/// `W16A-11 #7` (`01-vodka fabbe24`, #4814): only temporary pauses keep DLSS-G resources.
pub(crate) fn retain_when_off(next: Option<Generator>) -> bool {
    next == Some(Generator::Skodar)
}

/// Releases off-state FG caches unless `next` is a temporary pause eligible
/// under [`retain_when_off`] AND the adapter has `>= 10 GiB` dedicated VRAM
/// (`SMALL_CARD_MB`), preserving `< 10 GiB` (and unknown-VRAM) reclaim.
#[inline]
pub(crate) fn should_release_off_resources(next: Option<Generator>, own_mb: u32) -> bool {
    !(retain_when_off(next) && own_mb >= SMALL_CARD_MB)
}

/// Decides whether an upscaler mode switch during frame reset should reclaim
/// precreated / stopped FG side resources before alias-pool allocations (`W37-B19`).
#[inline]
pub(crate) fn should_release_on_switch(to_native: bool, own_mb: u32, over_target: bool) -> bool {
    over_target || (to_native && should_release_off_resources(None, own_mb))
}

/// Releases cached precreated / stopped FG side resources before reset alias
/// pools allocate when switching to native or while over VRAM target (`W37-B19`).
pub(crate) fn on_upscaler_switching(to_native: bool) {
    if should_release_on_switch(to_native, crate::vendor::own_mb(), crate::cardmem::over_target()) {
        clear_precreated();
        release_stopped_skodar_side();
    }
}

/// Whether Streamline/DLSS frame generation is requested (`W16A-11 #12`, #4897).
#[allow(dead_code)]
pub(crate) fn dlss_wanted() -> bool {
    let (selected, count) = wanted();
    count != 0 && matches!(selected, Generator::Dlss | Generator::Skodar)
}

/// Whether XeSS frame generation currently owns presents (`W16E-4`, `01-vodka 54f97e2`).
#[allow(dead_code)]
pub fn xess_presents() -> bool {
    crate::xefg::presents()
}

/// Pre-swapchain warning if `RTSSHooks64.dll` is loaded alongside DLSS-G (`01-vodka e0a1e09`, #4897).
/// Call from `host.rs` before swap-chain creation.
#[allow(dead_code)]
pub(crate) fn warn_if_rtss_with_dlssg() {
    if !dlss_wanted() {
        return;
    }
    static CHECK_RTSS: std::sync::Once = std::sync::Once::new();
    CHECK_RTSS.call_once(|| {
        // SAFETY: read-only module presence query.
        if unsafe { windows::Win32::System::LibraryLoader::GetModuleHandleW(windows::core::w!("RTSSHooks64.dll")) }.is_ok() {
            tracing::warn!(
                "RTSSHooks64.dll is loaded with DLSS Frame Generation. If the game crashes, close RTSS or set Application detection level to None for larp.exe and restart."
            );
        }
    });
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    found(generator).unwrap_or_else(|| Err(NO_UPSCALER.to_owned()))
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Generator::Dlss,
        2 => Generator::Fsr,
        3 => Generator::Mvfg,
        4 => Generator::Ditto,
        5 => Generator::Skodar,
        _ if !can(Generator::Dlss) && can(Generator::Fsr) => Generator::Fsr,
        _ => Generator::Dlss,
    }
}

/// True when DLSS is the selected/auto-resolved generator (never `6` XeSS or `2..=5`).
#[inline]
pub(crate) fn dlss_chosen() -> bool {
    ASKED_GENERATOR.load(Relaxed) != 6 && chosen() == Generator::Dlss
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, an old driver, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
pub fn ask(count: u32) -> u32 {
    ASKED.store(count.min(MOST_GENERATED), Relaxed);
    wanted().1
}

/// Returns `true` when switching to `which` (or away from the active backend)
/// requires restarting the game because the Streamline (Skodar) or Intel XeSS-FG
/// proxy swap chain is frozen at host startup.
pub fn generator_restart_required(which: Option<u32>) -> bool {
    let requested = which.filter(|n| (1..=6).contains(n)).unwrap_or(0);
    if SKODAR_AT_START.get().is_some_and(|&active| active != (requested == 5)) {
        return true;
    }
    crate::host::host_if_initialized().is_some() && (crate::xefg::presents() != (requested == 6))
}

/// Asks for a generator (1 DLSS, 2 FSR, 3 MVFG, 4 DittoSR, 5 Skodar, 6 XeSS;
/// `None`: the default, DLSS where it can generate, else FSR), from any thread
/// at any time; taken at the title's next present. Skodar and XeSS only
/// generate where asked for when the host device/swap chain is made.
pub fn ask_generator(which: Option<u32>) {
    let requested = which.filter(|n| (1..=6).contains(n)).unwrap_or(0);
    if SKODAR_AT_START.get().is_some_and(|&active| active != (requested == 5)) {
        tracing::info!("frame generation: switching to or from Skodar takes effect at the next start");
        return;
    }
    if crate::host::host_if_initialized().is_some() && (crate::xefg::presents() != (requested == 6)) {
        tracing::info!("frame generation: switching to or from XeSS takes effect at the next start");
        return;
    }
    ASKED_GENERATOR.store(requested, Relaxed);
}

/// Desired XeSS frame-generation multiplier (`2..=4`, or `0` when off) when
/// `frame_generator = xess` (ID `6`). Clamps ButterCream's `5x`/`6x` asks down
/// to XeFG's 4x ceiling instead of silently disabling it.
pub(crate) fn asked_xess_multiplier() -> u32 {
    if ASKED_GENERATOR.load(Relaxed) != 6 {
        return 0;
    }
    let generated = ASKED.load(Relaxed);
    if generated >= 1 {
        (generated + 1).min(4)
    } else {
        0
    }
}

static SKODAR_AT_START: OnceLock<bool> = OnceLock::new();

/// Freeze the Streamline integration before the device and swap chain are made.
pub(crate) fn select_skodar_at_start() -> bool {
    *SKODAR_AT_START.get_or_init(skodar_asked)
}

/// Skodar is the generator asked for. Its selection is frozen when the
/// host starts, when the other Streamline backend stays off.
#[inline(always)]
pub(crate) fn skodar_asked() -> bool {
    ASKED_GENERATOR.load(Relaxed) == 5
}

/// The swap chain's back buffers: three with Skodar where Streamline is in; else `plain`.
pub(crate) fn swap_chain_buffers(plain: u32) -> u32 {
    if skodar_asked() && crate::skodar::reflex_ready() { plain + 1 } else { plain }
}

/// Monotonic non-Streamline FG swap-chain back-buffer sizing (`WL-A18`, `65-sixmoon 24f7f1d`,
/// `GPL-3.0-or-later`): scales `(generated + 3).clamp(3, 8)` so DWM-composed 4x/6x FG and
/// XeSS-FG never stall the title behind a 2-buffer swap chain.
pub(crate) fn non_sl_fg_swapchain_buffers(generated: u32) -> u32 {
    generated.saturating_add(3).clamp(3, 8)
}

/// Generated frames wanted per title frame from the next present on (`WL-A18`).
pub(crate) fn wanted_each() -> u32 {
    wanted().1
}

/// Whether a transient pacer-guard pause should keep the live `Presenting`
/// presenter (and its FFX/MVFG contexts) warm instead of tearing down and
/// recreating on resume (`WL-A17`, `[CLEAN-ROOM]`).
pub(crate) fn keep_presenter_alive_on_pacer_pause(generator: Generator) -> bool {
    matches!(generator, Generator::Fsr | Generator::Ditto | Generator::Mvfg)
}

static PACER_GUARD_PAUSED: AtomicBool = AtomicBool::new(false);
static FG_PACER_PAUSE_KEPT: AtomicU64 = AtomicU64::new(0);

/// Sets or clears an external transient pacer-guard pause (`WL-A17`, `[CLEAN-ROOM]`).
#[allow(dead_code)]
pub(crate) fn set_pacer_guard_paused(paused: bool) {
    PACER_GUARD_PAUSED.store(paused, Release);
}

fn pacer_guard_pauses_frame(generator: Generator, each: u32, cap_fps: f64, external_pause: bool) -> bool {
    if !keep_presenter_alive_on_pacer_pause(generator) {
        return false;
    }
    external_pause || (each > 0 && crate::slfg::vrr_safe_generated(each, cap_fps, 25.0) == 0)
}

/// Win11 24H2 `PowerRegisterForEffectivePowerModeNotifications` mains energy-saver
/// throttle detector (`WL-A17`, `[CLEAN-ROOM]`), using Whipped ButterCream Caramel
/// Warn (`#F5B942`) brand tokens.
pub mod power_mode {
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicI32, Ordering};

    /// Whipped ButterCream Caramel Warn (`#F5B942`).
    pub const WARN_AMBER_ARGB: u32 = 0xFFF5_B942;
    pub const WARN_AMBER_HEX: &str = "#F5B942";

    const EFFECTIVE_POWER_MODE_V1: u32 = 1;
    const EFFECTIVE_POWER_MODE_V2: u32 = 2;
    const UNSET_MODE: i32 = -1;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum EffectivePowerMode {
        BatterySaver = 0,
        BetterBattery = 1,
        Balanced = 2,
        HighPerformance = 3,
        MaxPerformance = 4,
        GameMode = 5,
        MixedReality = 6,
    }

    impl EffectivePowerMode {
        pub fn from_raw(raw: i32) -> Option<Self> {
            match raw {
                0 => Some(Self::BatterySaver),
                1 => Some(Self::BetterBattery),
                2 => Some(Self::Balanced),
                3 => Some(Self::HighPerformance),
                4 => Some(Self::MaxPerformance),
                5 => Some(Self::GameMode),
                6 => Some(Self::MixedReality),
                _ => None,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PowerThrottleNotice {
        pub mode: EffectivePowerMode,
        pub on_ac_mains: bool,
        pub color_argb: u32,
        pub color_hex: &'static str,
        pub message: &'static str,
    }

    /// Evaluates whether the current Windows effective power mode throttles
    /// clocks/pacing (especially Win11 24H2 Energy Saver while plugged into AC mains).
    pub fn evaluate_power_throttle(
        mode: EffectivePowerMode,
        on_ac_mains: bool,
    ) -> Option<PowerThrottleNotice> {
        let message = match (mode, on_ac_mains) {
            (EffectivePowerMode::BatterySaver, true) => {
                "Windows Energy Saver is active on AC mains — CPU/GPU clocks may be throttled (Settings > System > Power)"
            }
            (EffectivePowerMode::BatterySaver, false) => {
                "Windows Energy Saver is active on battery — CPU/GPU clocks and frame pacing may be throttled"
            }
            (EffectivePowerMode::BetterBattery, true) => {
                "Windows Best Power Efficiency mode is active on AC mains — consider Balanced or Best Performance"
            }
            _ => return None,
        };
        Some(PowerThrottleNotice {
            mode,
            on_ac_mains,
            color_argb: WARN_AMBER_ARGB,
            color_hex: WARN_AMBER_HEX,
            message,
        })
    }

    static CURRENT_MODE: AtomicI32 = AtomicI32::new(UNSET_MODE);
    struct RegHandle(#[allow(dead_code)] usize);
    static REGISTRATION: OnceLock<Option<RegHandle>> = OnceLock::new();

    fn ac_mains_online() -> bool {
        use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        let mut status = SYSTEM_POWER_STATUS::default();
        // SAFETY: valid out pointer to POD `SYSTEM_POWER_STATUS`.
        unsafe { GetSystemPowerStatus(&mut status) }.is_ok() && status.ACLineStatus == 1
    }

    unsafe extern "system" fn on_power_mode_changed(mode: i32, _context: *const c_void) {
        let prev = CURRENT_MODE.swap(mode, Ordering::Release);
        if prev != mode
            && let Some(parsed) = EffectivePowerMode::from_raw(mode)
            && let Some(notice) = evaluate_power_throttle(parsed, ac_mains_online())
        {
            tracing::warn!(
                power_mode = ?notice.mode,
                on_ac_mains = notice.on_ac_mains,
                badge_color = notice.color_hex,
                "{}",
                notice.message
            );
        }
    }

    /// Registers once with `powrprof.dll!PowerRegisterForEffectivePowerModeNotifications`
    /// (Win10 1809+ / Win11 24H2). Safe no-op on Wine or older Windows lacking the export.
    pub fn init() {
        let _ = REGISTRATION.get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{
                GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
            };
            if crate::host::on_wine() {
                return None;
            }
            type RegisterFn = unsafe extern "system" fn(
                u32,
                unsafe extern "system" fn(i32, *const c_void),
                *const c_void,
                *mut *mut c_void,
            ) -> i32;
            let dll: Vec<u16> = "powrprof.dll".encode_utf16().chain([0]).collect();
            // SAFETY: pinned system DLL load from System32 for process lifetime.
            let module = unsafe {
                LoadLibraryExW(dll.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
            };
            if module.is_null() {
                return None;
            }
            // SAFETY: loaded module and NUL-terminated ASCII export name.
            let proc = unsafe {
                GetProcAddress(
                    module,
                    c"PowerRegisterForEffectivePowerModeNotifications"
                        .as_ptr()
                        .cast(),
                )
            }?;
            // SAFETY: exact `powersetting.h` C ABI signature.
            let register: RegisterFn = unsafe { std::mem::transmute(proc) };
            let mut handle: *mut c_void = std::ptr::null_mut();
            for version in [EFFECTIVE_POWER_MODE_V2, EFFECTIVE_POWER_MODE_V1] {
                // SAFETY: static callback and valid out-handle; registration lives for process lifetime.
                let hr = unsafe {
                    register(version, on_power_mode_changed, std::ptr::null(), &mut handle)
                };
                if hr >= 0 && !handle.is_null() {
                    return Some(RegHandle(handle as usize));
                }
            }
            None
        });
    }

    /// Returns the active `#F5B942` amber throttle warning if Windows is currently
    /// running in Energy Saver / mains power-efficiency throttling mode.
    pub fn current_warning() -> Option<PowerThrottleNotice> {
        let mode = EffectivePowerMode::from_raw(CURRENT_MODE.load(Ordering::Acquire))?;
        evaluate_power_throttle(mode, ac_mains_online())
    }
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    if crate::xefg::presents() {
        // WL-A12 (`61-aura 5299d68`/`cbdfc09`, GPL-3.0-or-later): clear status
        // when FG is toggled off and surface restart notice when switched away.
        if asked() == 0 {
            return String::new();
        }
        if !crate::xefg::wanted_now() {
            return "Intel XeSS frame generation is off; another generator takes over at the game's next start (restart the game).".to_owned();
        }
        let cap_note = match crate::xefg::capped() {
            Some((req, cap)) => format!(" ({req}x requested; capped at {cap}x on non-Intel GPUs — 3x/4x require Intel Arc)"),
            None => String::new(),
        };
        return match crate::xefg::status() {
            Some((ver, each)) if !ver.is_empty() => format!("Intel XeSS FG {ver}: {each}x{cap_note}"),
            Some((_, each)) => format!("Intel XeSS FG: {each}x{cap_note}"),
            None => format!("Intel XeSS FG: waiting for world frames{cap_note}"),
        };
    }
    let asked = asked();
    if asked == 0 {
        return String::new();
    }
    if ASKED_GENERATOR.load(Relaxed) == 6 {
        if crate::queues::bars_xess_fg() {
            return "Intel XeSS FG: restart to switch off the automatic hardware compute queue on Intel Arc".to_owned();
        }
        return "Intel XeSS FG: restart to create the XeSS swap chain".to_owned();
    }
    if (dlss_chosen() || crate::slfg::generating() != 0)
        && let Some(said) = crate::slfg::status()
    {
        return said;
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return larp_core::i18n::format("status.not_there", &[&why]),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return larp_core::i18n::text("status.fg_needs_upscaler").to_owned();
    }
    let count = asked.min(most);
    let mut said = if (running(), generated_each()) != (Some(generator), count) {
        larp_core::i18n::format("status.fg_next_present", &[&generator.name()])
    } else {
        match generator {
            Generator::Dlss => larp_core::i18n::format("status.fg_dlss_active", &[&count, &(count + 1)]),
            Generator::Fsr => larp_core::i18n::format("status.fg_fsr_active", &[&count, &(count + 1), &fsr_version()]),
            Generator::Mvfg => larp_core::i18n::format("status.fg_mvfg_active", &[&count, &(count + 1)]),
            Generator::Ditto => larp_core::i18n::format("status.fg_ditto_active", &[&count, &(count + 1)]),
            Generator::Skodar => {
                let each = count.min(crate::skodar::generating().max(1));
                format!(
                    "Skodar (DLSS through Streamline) generates {each} to each frame ({}x); the driver showed {} for the last.",
                    each + 1,
                    crate::skodar::shown_each()
                )
            }
        }
    };
    if asked > most {
        said.push(' ');
        said.push_str(&larp_core::i18n::format("status.fg_most", &[&(most + 1)]));
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// What was asked for.
#[inline(always)]
fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
fn wanted() -> (Generator, u32) {
    let generator = chosen();
    if ASKED_GENERATOR.load(Relaxed) == 6 {
        return (generator, 0);
    }
    match found(generator) {
        Some(Ok(most)) if can(generator) => (generator, asked().min(most)),
        _ => (generator, 0),
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off or paused while no upscaler inputs arrive), and the generator (its
/// index and one; 0: off); changed only under [`PRESENTING`].
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);
/// While generation is paused by [`idle`] (`LARP_FG_PAUSE_IDLE`): the count in
/// use before pausing, restored on the next frame with inputs.
static PAUSED_EACH: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off or paused).
#[inline(always)]
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// True while a generator is actively generating OR paused during a no-input
/// screen (`WL-A4`, `26-mandy acb02f096`, GPL-3.0-or-later).
#[inline(always)]
pub(crate) fn armed() -> bool {
    generated_each() != 0 || PAUSED_EACH.load(Relaxed) != 0
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::ALL.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// Reads the title's camera on the calling thread (`crate::gametaa`).
pub(crate) fn camera_now() -> Option<Camera> {
    let cam = CAMERA_SOURCE.get().and_then(|source| source())?;
    if crate::overlay::perf::full_visible() {
        crate::overlay::perf::record_camera_pose(cam.matrix, cam.fov_degrees);
    }
    Some(cam)
}

/// Alias used by `crate::oldshadows` (and future consumers).
pub(crate) fn current_camera() -> Option<Camera> {
    camera_now()
}

/// Tracks frame-to-frame camera discontinuities (position jump > 5 m or sharp
/// orientation cut) so temporal shadow history resets on teleport/cut.
#[derive(Default)]
pub(crate) struct CameraCutTracker {
    prev: Option<Camera>,
}

impl CameraCutTracker {
    pub(crate) fn check(&mut self, current: Option<Camera>) -> bool {
        let Some(cam) = current else {
            return self.prev.take().is_some();
        };
        let Some(prev) = self.prev.replace(cam) else {
            return false;
        };
        let dx = cam.matrix[3][0] - prev.matrix[3][0];
        let dy = cam.matrix[3][1] - prev.matrix[3][1];
        let dz = cam.matrix[3][2] - prev.matrix[3][2];
        let dist2 = dx * dx + dy * dy + dz * dz;
        let dot = cam.matrix[2][0] * prev.matrix[2][0]
            + cam.matrix[2][1] * prev.matrix[2][1]
            + cam.matrix[2][2] * prev.matrix[2][2];
        !dist2.is_finite() || !dot.is_finite() || dist2 > 25.0 || dot < 0.7
    }
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: NGX, once [`crate::dlss::prepare`] made it ready, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    power_mode::init();
    let mut lines = Vec::new();
    for generator in Generator::ALL {
        let found = OFFERED[generator.index()]
            .get_or_init(|| match generator {
                Generator::Dlss => available_dlss(),
                Generator::Fsr => available_fsr(),
                Generator::Mvfg => available_mvfg(),
                Generator::Ditto => available_ditto(),
                Generator::Skodar => available_skodar(),
            })
            .clone();
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss | Generator::Mvfg | Generator::Ditto | Generator::Skodar => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(why) => format!("frame generation by {name} not there: {why}"),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames NGX's feature generates to one of the title's, or why
/// it is not there.
fn available_dlss() -> Result<u32, String> {
    let ngx = crate::dlss::fg_ngx().ok_or_else(|| {
        crate::dlss::fg_host_error()
            .unwrap_or_else(|| "NGX is not ready (DLSS's line says why)".to_owned())
    })?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let _held = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    let result = unsafe { (ngx.capability)(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!("NGX gave no capability parameters ({result:#x})"));
    }
    let map = Map { params: caps, layout: ngx.layout };
    let available = map.get_i32(c"FrameGeneration.Available");
    let old_driver = map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let driver = (map.get_u32(c"FrameGeneration.MinDriverVersionMajor"), map.get_u32(c"FrameGeneration.MinDriverVersionMinor"));
    let most = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: a map from the capability call, which the caller destroys.
    unsafe { (ngx.destroy)(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err(format!("frame generation needs a newer driver (at least {:?}.{:?})", driver.0, driver.1));
    }
    if available != Some(1) {
        return Err(format!(
            "frame generation is not available (FrameGeneration.Available {available:?}, FeatureInitResult \
             {init_result:?}; the model nvngx_dlssg.dll is looked for in the model folder LARP_DLSS_PATH)"
        ));
    }
    Ok(most.unwrap_or(1).clamp(1, MOST_GENERATED))
}

/// The file version of a program file (a DLL), as its version resource
/// holds it: major, minor, build and revision. Read from the resource's
/// `VS_FIXEDFILEINFO`, found by its signature with the structure version
/// 1.0 behind it (`verrsrc.h`; `02-larpcity #3782`).
pub(crate) fn file_version(file: &[u8]) -> Option<[u16; 4]> {
    let start = [0xFEEF_04BD_u32.to_le_bytes(), 0x0001_0000_u32.to_le_bytes()].concat();
    let at = file.windows(start.len()).position(|w| w == start)?;
    let u32_at = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (most, least) = (u32_at(at + 8)?, u32_at(at + 12)?);
    Some([
        (most >> 16) as u16,
        most as u16,
        (least >> 16) as u16,
        least as u16,
    ])
}

/// Formats a 4-part DLL file version (`VS_FIXEDFILEINFO`) as
/// `major.minor.build.revision`.
fn format_version(version: [u16; 4]) -> String {
    format!("{}.{}.{}.{}", version[0], version[1], version[2], version[3])
}

/// A DLL loaded in this process: its full path and its `VS_FIXEDFILEINFO` file
/// version.
#[cfg_attr(test, derive(Clone))]
struct LoadedDll {
    path: String,
    version: [u16; 4],
}

/// Queries the loaded module `name` for its on-disk path and `VS_FIXEDFILEINFO`
/// version, pinning the module handle with `GetModuleHandleExW` while reading
/// its path.
fn loaded_dll_path_and_version(name: &str) -> Option<(std::ffi::OsString, [u16; 4])> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleExW};
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    let mut module = std::ptr::null_mut();
    // SAFETY: null-terminated module name and valid out-pointer; increments refcount on success.
    if unsafe { GetModuleHandleExW(0, wide.as_ptr(), &mut module) } == 0 || module.is_null() {
        return None;
    }
    let mut path = [0u16; 1024];
    // SAFETY: pinned module handle and buffer of the length given.
    let length =
        unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    // SAFETY: releases the reference acquired by GetModuleHandleExW above.
    unsafe { FreeLibrary(module) };
    let path = path
        .get(..length)
        .filter(|p| !p.is_empty() && p.len() < 1024)?;
    let os_path = std::ffi::OsString::from_wide(path);
    let version = file_version(&std::fs::read(&os_path).ok()?)?;
    Some((os_path, version))
}

/// Queries the loaded module `name` for its display path and version (used only
/// on `0xbad00005` failure diagnostics).
fn loaded_dll_info(name: &str) -> Option<LoadedDll> {
    let (os_path, version) = loaded_dll_path_and_version(name)?;
    Some(LoadedDll {
        path: os_path.to_string_lossy().into_owned(),
        version,
    })
}

/// Whether the loaded `nvngx_dlss.dll` and `nvngx_dlssg.dll` 4-part file
/// versions differ.
fn version_mismatch(sr_ver: [u16; 4], fg_ver: [u16; 4]) -> bool {
    sr_ver != fg_ver
}

/// Warning text when loaded `nvngx_dlss.dll` and `nvngx_dlssg.dll` versions
/// disagree after `0xbad00005` (`InvalidParameter`); `None` when all four
/// version components match.
fn version_mismatch_warning(
    sr: &LoadedDll,
    fg: &LoadedDll,
    model_folder: Option<&str>,
    on_wine: bool,
) -> Option<String> {
    if !version_mismatch(sr.version, fg.version) {
        return None;
    }
    let place = match model_folder {
        Some(folder) => format!("the DLSS model folder ({folder}) or larp.exe's folder"),
        None => "larp.exe's folder (or a folder named by LARP_DLSS_PATH)".to_owned(),
    };
    let wine_note = if on_wine {
        "; under Wine/Proton, the host NVIDIA driver's Wine copy of nvngx_dlssg.dll can shadow or mismatch a bundled nvngx_dlss.dll"
    } else {
        ""
    };
    Some(format!(
        "DLSS frame generation: nvngx_dlss.dll ({sr_ver} at {sr_path}) and nvngx_dlssg.dll \
         ({fg_ver} at {fg_path}) have mismatched versions; mismatched DLSS / DLSS-G DLLs can \
         fail evaluation with 0xbad00005 (InvalidParameter); place a matching pair in {place} \
         (NGX searches larp.exe's folder before the model folder; if 0xbad00005 recurs after \
         restarting, re-check the loaded paths reported here{wine_note})",
        sr_ver = format_version(sr.version),
        sr_path = sr.path,
        fg_ver = format_version(fg.version),
        fg_path = fg.path,
    ))
}

/// State for the one-shot `0xbad00005` DLL version mismatch check (`02-larpcity #3782`).
struct VersionMismatchCheck {
    done: bool,
    sr: Option<LoadedDll>,
    fg: Option<LoadedDll>,
}

impl VersionMismatchCheck {
    const fn new() -> Self {
        Self {
            done: false,
            sr: None,
            fg: None,
        }
    }

    fn evaluate<F, M>(
        &mut self,
        mut lookup: F,
        model_folder: M,
        on_wine: bool,
    ) -> Option<([u16; 4], [u16; 4], String)>
    where
        F: FnMut(&str) -> Option<LoadedDll>,
        M: FnOnce() -> Option<String>,
    {
        if self.done {
            return None;
        }
        if self.sr.is_none() {
            self.sr = lookup("nvngx_dlss.dll");
        }
        if self.fg.is_none() {
            self.fg = lookup("nvngx_dlssg.dll");
        }
        let (Some(sr), Some(fg)) = (&self.sr, &self.fg) else {
            return None;
        };
        self.done = true;
        let sr_ver = sr.version;
        let fg_ver = fg.version;
        let folder = model_folder();
        let message = version_mismatch_warning(sr, fg, folder.as_deref(), on_wine);
        self.sr = None;
        self.fg = None;
        message.map(|msg| (sr_ver, fg_ver, msg))
    }
}

/// Checks once (only after an `InvalidParameter` / `0xbad00005` evaluation
/// failure) whether loaded `nvngx_dlss.dll` and `nvngx_dlssg.dll` have
/// mismatched versions, emitting at most one warning per run.
fn warn_if_dlss_version_mismatch() {
    static CHECKED: AtomicBool = AtomicBool::new(false);
    static STATE: Mutex<VersionMismatchCheck> = Mutex::new(VersionMismatchCheck::new());
    if CHECKED.load(Acquire) {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let warning = state.evaluate(loaded_dll_info, crate::dlss::model_folder, crate::host::on_wine());
    if state.done {
        CHECKED.store(true, Release);
    }
    drop(state);
    if let Some((sr_ver, fg_ver, message)) = warning {
        tracing::warn!(
            sr_version = %format_version(sr_ver),
            fg_version = %format_version(fg_ver),
            "{message}"
        );
    }
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
/// The layer's own generator needs only the frame's inputs, which come with the title's upscaler dispatch.
fn available_mvfg() -> Result<u32, String> {
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(crate::mvfg::MOST)
}

fn available_fsr() -> Result<u32, String> {
    let amd = crate::ffx::Library::Amd;
    crate::ffx::prepare(amd).map_err(|why| format!("AMD's FidelityFX runtime is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let versions: Vec<String> =
        crate::ffx::versions(amd, crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err("AMD's FidelityFX runtime offers no frame generation on this card".to_owned());
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// The most frames DittoSR generates to one of the title's, or why it is
/// not there: its runtime. It lists no frame generation versions; whether
/// it makes a context (its ini's `frame_gen=1`) is found when one is made.
fn available_ditto() -> Result<u32, String> {
    crate::ffx::prepare(crate::ffx::Library::Ditto).map_err(|why| format!("DittoSR is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(FSR_MOST)
}

fn available_skodar() -> Result<u32, String> {
    crate::skodar::offered().map(|most| most.clamp(1, MOST_GENERATED))
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    made_for: [(u64, u32, i32); 2],
}

fn input_sizes_fit(render: [u32; 2], vectors: [u32; 2], made_for: [(u64, u32, i32); 2]) -> bool {
    [render, vectors].into_iter().zip(made_for).all(|(size, (width, height, _))| {
        !size.contains(&0) && u64::from(size[0]) <= width && size[1] <= height
    })
}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    /// Monotonic input-copy generation (`50-larp-nerr 0e8c2d3`): rejects stale FG
    /// history across same-size upscaler context replacements.
    generation: u64,
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
}

/// Ownership lease keeping depth/motion-vector input copies alive on a host
/// command list (and across XeFG `RV_UNTIL_NEXT_PRESENT`) until execution retires (`48-amer b6fe0ca`, `S-17`).
#[derive(Clone)]
pub(crate) struct CopyLease {
    _copies: Arc<InputCopies>,
}

impl CopyLease {
    /// Returns the leased `[depth, motion_vectors]` resource pair (`S-17`).
    #[allow(dead_code)]
    pub(crate) fn resources(&self) -> [ID3D12Resource; 2] {
        [self._copies.depth.clone(), self._copies.vectors.clone()]
    }
}

/// 3-slot round-robin depth+MV input ring for Intel XeSS-FG `RV_UNTIL_NEXT_PRESENT`
/// (`S-17`, `[CLEAN-ROOM]`): Frame N+1 writes slot k while Frame N is tagged for
/// upcoming `Present()` and Frame N-1 finishes GPU readback.
pub(crate) const XEFG_RING_SLOTS: usize = 3;

const COPY_SETS: usize = 4;
/// Upper bound for frame-generation input copy pairs when every pair is still
/// held by in-flight submissions/presents (`LARP_FG_COPIES_FREE_ONLY`, `05-larp-dilih`).
const COPY_SETS_MOST: usize = 6;

fn desired_input_copy_slots(skodar: bool, sl_active: bool, beside: bool, xefg_active: bool) -> usize {
    if skodar || sl_active || beside {
        COPY_SETS
    } else if xefg_active {
        XEFG_RING_SLOTS
    } else {
        1
    }
}

/// Drops cached depth+MV input ring slots cleanly before swap-chain `ResizeBuffers`
/// (`S-17`, `[CLEAN-ROOM]`). Any in-flight GPU command list retains its own `Arc`
/// lease until completion, so freeing pool references here is race-free.
pub(crate) fn drop_input_copies_for_resize() {
    let old = {
        let mut copies = held(&COPIES);
        copies.next = 0;
        copies.generation = copies.generation.wrapping_add(1).max(1);
        std::mem::take(&mut copies.sets)
    };
    drop(old);
}

struct CopySets {
    sets: Vec<Arc<InputCopies>>,
    next: usize,
    generation: u64,
}

static COPIES: Mutex<CopySets> = Mutex::new(CopySets { sets: Vec::new(), next: 0, generation: 1 });

struct TaggedInputs {
    _copies: Arc<InputCopies>,
    _hudless: Option<ID3D12Resource>,
    completion: Option<crate::skodar::InputCompletion>,
    present: u64,
}

struct SkodarInputs {
    pending: Option<(Arc<InputCopies>, Option<ID3D12Resource>)>,
    tagged: Vec<TaggedInputs>,
    present: u64,
}

static SKODAR_INPUTS: Mutex<SkodarInputs> = Mutex::new(SkodarInputs {
    pending: None,
    tagged: Vec::new(),
    present: 0,
});

/// As for Streamline camera tracking, distinguish a skipped frame (`None`)
/// from an active frame with the fallback camera (`Some(None)`) so staying on
/// the fallback keeps its history (`70-fidelity 7816e71`, GPL-3.0-or-later).
static SKODAR_EARLIER: Mutex<Option<Option<View>>> = Mutex::new(None);
/// Side command-list runner for drawing Skodar's pre-HUD colour plane.
static SKODAR_SIDE: Mutex<Option<Presenting>> = Mutex::new(None);
/// 6-slot rotating RT ring for Skodar's pre-HUD colour (6x MFG never laps an in-flight slot).
static SKODAR_HUDLESS: Mutex<Option<(Vec<ID3D12Resource>, usize, [u32; 2], i32)>> = Mutex::new(None);
/// Rotating RT ring for Streamline single-plane exposure/letterbox HUD-less colour match.
static SL_HUDLESS_SCRATCH: Mutex<Option<(Vec<ID3D12Resource>, usize, [u32; 2], i32)>> = Mutex::new(None);

/// Returns the next cached RT in `PIXEL_SHADER_RESOURCE` rest state for
/// matching single-plane Streamline HUD-less colour under exposure or scaling.
pub(crate) fn streamline_hudless_scratch(window: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    let mut slot = held(&SL_HUDLESS_SCRATCH);
    let recreate = match slot.as_ref() {
        Some((_, _, size, fmt)) => *size != window || *fmt != format.0,
        None => true,
    };
    if recreate {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(window[0]),
            Height: window[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let made = (0..COPY_SETS)
            .map(|_| texture(&desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE))
            .collect::<Option<Vec<_>>>()?;
        *slot = Some((made, 0, window, format.0));
    }
    let (textures, next, _, _) = slot.as_mut()?;
    let at = *next % textures.len();
    *next = at + 1;
    Some(textures[at].clone())
}

/// Inputs by the title list their dispatch was recorded into, until that
/// list is submitted; and whether there are any.
static PENDING: Mutex<Vec<(usize, Inputs)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

/// The inputs of the dispatch last submitted, until a present takes them.
static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; GENERATORS] = [const { AtomicU64::new(0) }; GENERATORS];
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; GENERATORS] = [const { AtomicU64::new(0) }; GENERATORS];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
static FEATURES: [AtomicU64; GENERATORS] = [const { AtomicU64::new(0) }; GENERATORS];
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);
/// Features made anew after a single NGX `PlatformError` (`0xBAD00002`, `WL-A4`).
static PLATFORM_REMADE: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| {
            crate::residency::set_resource(&host.device, t, crate::residency::Priority::Critical);
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t);
        }),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title: the
/// ones there are if they fit, else new ones, tagged with their generation.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<(u64, Arc<InputCopies>)> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let key = [depth_key, vectors_key];
    let mut old_sets = Vec::new();
    let mut slot = held(&COPIES);
    if slot.sets.first().is_some_and(|c| c.made_for != key) {
        old_sets = std::mem::take(&mut slot.sets);
        slot.next = 0;
        slot.generation = slot.generation.wrapping_add(1).max(1);
    }
    let generation = slot.generation;
    // W8C-3 / S-17: rotate free-only input copies (`COPY_SETS` for SL/Skodar/beside;
    // 3-slot `XEFG_RING_SLOTS` ring whenever XeFG is active with `RV_UNTIL_NEXT_PRESENT`)
    // so Frame N+1's graphics `CopyResource` never overwrites Frame N/N-1 mid-flight!
    let sl_active = crate::slfg::live() && (dlss_chosen() || crate::slfg::generating() != 0);
    let want = desired_input_copy_slots(
        skodar_asked(),
        sl_active,
        beside_on(),
        crate::xefg::on() || crate::xefg::presents(),
    );
    let free_only_override = {
        static OVER: OnceLock<Option<bool>> = OnceLock::new();
        *OVER.get_or_init(|| parse_free_only_override(std::env::var("LARP_FG_COPIES_FREE_ONLY").ok().as_deref()))
    };
    let own_mb = crate::vendor::own_mb();
    let budget_free = if free_only_override.is_none() && (own_mb == 0 || own_mb >= SMALL_CARD_MB) {
        crate::cardmem::figures().map(|f| (f.budget, f.used))
    } else {
        None
    };
    let cap = copy_sets_cap(want, free_only_override, own_mb, budget_free);
    if want > 1 && cap < COPY_SETS_MOST {
        static SAID_COPY_CAP: AtomicBool = AtomicBool::new(false);
        if !SAID_COPY_CAP.swap(true, Relaxed) {
            let fig = crate::cardmem::figures();
            tracing::info!(
                cap,
                default_most = COPY_SETS_MOST,
                own_mb,
                budget_mb = fig.map_or(0, |f| f.budget >> 20),
                used_mb = fig.map_or(0, |f| f.used >> 20),
                "frame generation: capped input copy sets below 6 under low VRAM (<10 GiB or <1 GiB free; LARP_FG_COPIES_FREE_ONLY=1 overrides)"
            );
        }
    }
    let count = slot.sets.len();
    for step in 0..count {
        let i = (slot.next + step) % count;
        if Arc::strong_count(&slot.sets[i]) == 1 || want == 1 {
            slot.next = (i + 1) % count;
            let chosen = slot.sets[i].clone();
            drop(slot);
            drop(old_sets);
            return Some((generation, chosen));
        }
    }
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = match (texture(&like(depth_desc), INPUT_REST), texture(&like(vectors_desc), INPUT_REST)) {
        (Some(depth), Some(vectors)) => Arc::new(InputCopies {
            depth,
            vectors,
            made_for: key,
        }),
        _ => {
            drop(slot);
            drop(old_sets);
            return None;
        }
    };
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    if slot.sets.len() < cap {
        slot.sets.push(made.clone());
    }
    slot.next = slot.sets.len().max(1) % cap.max(1);
    drop(slot);
    drop(old_sets);
    Some((generation, made))
}

/// The title's upscaler dispatch was answered on `list`, the host side of
static SANITIZED_MOTION_COPIES: AtomicU64 = AtomicU64::new(0);

#[inline]
fn sanitized_motion_matches(clean: &ID3D12Resource, target: &ID3D12Resource) -> bool {
    // SAFETY: plain COM GetDesc on live D3D12 resources.
    let (cd, td) = unsafe { (clean.GetDesc(), target.GetDesc()) };
    cd.Width == td.Width && cd.Height == td.Height && cd.Format == td.Format
}

#[inline]
fn motion_copy_barrier_states() -> (D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES) {
    (
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    )
}

/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read. When `sanitized_vectors` is `Some`
/// (produced by `dlss::sanitize` in `NON_PIXEL_SHADER_RESOURCE` state with
/// matching size/format), copy that sanitized motion buffer for FG / XeFG.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    dispatched_with_sanitized_vectors(list, title_list, d, None);
}

pub(crate) fn dispatched_with_sanitized_vectors(
    list: &HostList,
    title_list: This,
    d: &Dispatched,
    sanitized_vectors: Option<&ID3D12Resource>,
) {
    // Streamline's frame generation (`crate::slfg` or `crate::skodar`) or Intel XeFG tags the same copies.
    let sl_active = crate::slfg::live() && (dlss_chosen() || crate::slfg::generating() != 0);
    let streamline = sl_active || (skodar_asked() && crate::skodar::ready());
    if !armed() && !(streamline && asked() != 0) && !crate::xefg::on() && !crate::dlssnr::wants_guides() {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth_copy), Some(vectors_copy)) =
        (crate::resource::host_copy(d.depth), crate::resource::host_copy(d.vectors))
    else {
        return;
    };
    let (depth, vectors) = (&depth_copy.texture, &vectors_copy.texture);
    let Some((generation, copies)) = input_copies(depth, vectors) else { return };
    let clean_mv = sanitized_vectors.filter(|clean| sanitized_motion_matches(clean, &copies.vectors));
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    if clean_mv.is_none() {
        crate::list::uses(list, d.vectors, COPY_SOURCE);
    }
    // Bracket title depth/vectors to COPY_SOURCE when resting in exact
    // `LAYOUT_SHADER_RESOURCE` (`V3-4.4` `LARP_EXACT_SRV_LAYOUT=1`), and keep
    // our private FG copies in `INPUT_REST`.
    crate::barriers::loom_work(list);
    let (there, back) = crate::barriers::bracket_layer_copy(list, &depth_copy, None);
    // SAFETY: live open command list; query queue type once for Enhanced Barrier sync masks.
    let list_type = unsafe { list.list7.GetType() };
    let (v_there, v_back) = if let Some(clean) = clean_mv {
        let (rest, copy_src) = motion_copy_barrier_states();
        (
            vec![crate::barriers::state_transition_texture(clean, rest, copy_src, list_type)],
            vec![crate::barriers::state_transition_texture(clean, copy_src, rest, list_type)],
        )
    } else {
        let (vt, vb) = crate::barriers::bracket_layer_copy(list, &vectors_copy, None);
        (vt.to_vec(), vb.to_vec())
    };
    let src_vectors = clean_mv.unwrap_or(vectors);
    if let Some(clean) = clean_mv {
        list.keep(clean);
        let n = SANITIZED_MOTION_COPIES.fetch_add(1, Relaxed) + 1;
        if n == 1 || n.is_multiple_of(1000) {
            tracing::info!(
                fg_sanitized_motion_copies = n,
                "frame generation: copying sanitized DLSS motion vectors (fg_sanitized_motion_copies)"
            );
        }
    }
    let copies_in = [
        crate::barriers::state_transition_texture(
            &copies.depth,
            INPUT_REST,
            D3D12_RESOURCE_STATE_COPY_DEST,
            list_type,
        ),
        crate::barriers::state_transition_texture(
            &copies.vectors,
            INPUT_REST,
            D3D12_RESOURCE_STATE_COPY_DEST,
            list_type,
        ),
    ];
    let copies_out = [
        crate::barriers::state_transition_texture(
            &copies.depth,
            D3D12_RESOURCE_STATE_COPY_DEST,
            INPUT_REST,
            list_type,
        ),
        crate::barriers::state_transition_texture(
            &copies.vectors,
            D3D12_RESOURCE_STATE_COPY_DEST,
            INPUT_REST,
            list_type,
        ),
    ];
    list.mark_gpu_work();
    // Fuse title + private FG copy transitions into 2 Enhanced Barrier calls (was 4), stack-buffered.
    let pre_total = there.len() + v_there.len() + copies_in.len();
    if pre_total <= 8 {
        let mut pre = [copies_in[0]; 8];
        let mut n = 0;
        for t in there.iter().chain(v_there.iter()).chain(copies_in.iter()) {
            pre[n] = *t;
            n += 1;
        }
        crate::barriers::record_textures7(&list.list7, &pre[..n]);
    } else {
        let mut pre = Vec::with_capacity(pre_total);
        pre.extend_from_slice(&there);
        pre.extend_from_slice(&v_there);
        pre.extend_from_slice(&copies_in);
        crate::barriers::record_textures7(&list.list7, &pre);
    }
    // SAFETY: live resources transitioned to COPY_DEST / COPY_SOURCE above.
    unsafe {
        list.list.CopyResource(&copies.depth, depth);
        list.list.CopyResource(&copies.vectors, src_vectors);
    }
    let post_total = copies_out.len() + back.len() + v_back.len();
    if post_total <= 8 {
        let mut post = [copies_out[0]; 8];
        let mut n = 0;
        for t in copies_out.iter().chain(back.iter()).chain(v_back.iter()) {
            post[n] = *t;
            n += 1;
        }
        crate::barriers::record_textures7(&list.list7, &post[..n]);
    } else {
        let mut post = Vec::with_capacity(post_total);
        post.extend_from_slice(&copies_out);
        post.extend_from_slice(&back);
        post.extend_from_slice(&v_back);
        crate::barriers::record_textures7(&list.list7, &post);
    }
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    if !crate::slfg::live()
        && dlss_chosen()
        && asked() != 0
        && let Some(format) = last_picture_format()
    {
        request_precreate(Made {
            generator: Generator::Dlss,
            picture: (d.upscale[0], d.upscale[1], format),
            render: d.render,
            flags: 0,
        });
    }
    let inputs = Inputs {
        generation,
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
    };
    let key = title_list as usize;
    let mut pending = held(&PENDING);
    // A list recorded again without having been submitted, and lists the
    // title threw away.
    pending.retain(|(k, _)| *k != key);
    if pending.len() >= 8 {
        pending.remove(0);
        UNSUBMITTED.fetch_add(1, Relaxed);
    }
    pending.push((key, inputs));
    PENDING_ANY.store(true, Relaxed);
}

/// Remove only the dispatch recorded on this list.
pub(super) fn take_pending<T>(pending: &mut Vec<(usize, T)>, list: usize) -> Option<T> {
    let index = pending.iter().position(|(key, _)| *key == list)?;
    Some(pending.remove(index).1)
}

/// The title discards this recording on list reset or destruction. Inputs
/// already moved to `SUBMITTED` still belong to the upcoming present.
pub(crate) fn discard_recording(list: This) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    let _ = take_pending(&mut pending, list as usize);
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

/// Drops any pending FG inputs for a failed/skipped upscaler dispatch so stale
/// depth/motion vectors are not fed into the next present (`01-vodka 0e53bc9`).
pub(crate) fn missed_upscale(list: Option<This>) {
    match list {
        Some(l) if !l.is_null() => discard_recording(l),
        _ => {
            *held(&SUBMITTED) = None;
            *held(&SL_EARLIER) = None;
        }
    }
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue and run by the next
/// present at the latest (`crate::queue::release_held`).
pub(crate) fn submitted(lists: &[This]) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    for &list in lists {
        if let Some(mut inputs) = take_pending(&mut pending, list as usize) {
            let mut submitted = held(&SUBMITTED);
            // A dispatch no present took: its reset still counts.
            inputs.reset |= submitted.as_ref().is_some_and(|earlier| earlier.reset);
            *submitted = Some(inputs);
        }
    }
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

/// What Intel XeSS frame generation (`crate::xefg`) takes of the frame about to present.
pub(crate) struct XefgInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) vectors: ID3D12Resource,
    pub(crate) lease: CopyLease,
    pub(crate) render: [u32; 2],
    pub(crate) vectors_size: [u32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) reset: bool,
    pub(crate) depth_inverted: bool,
    pub(crate) vectors_jittered: bool,
    pub(crate) vectors_at_output: bool,
    pub(crate) camera: Option<([[f32; 4]; 4], [[f32; 4]; 4])>,
    pub(crate) camera_fallback: bool,
}

static XEFG_LAST_CAMERA: Mutex<Option<([[f32; 4]; 4], [[f32; 4]; 4])>> = Mutex::new(None);

/// Clears cached XeFG camera matrices on resize/swapchain reset so stale poses never carry over.
pub(crate) fn clear_xefg_camera_cache() {
    *held(&XEFG_LAST_CAMERA) = None;
}

const XEFG_IDENTITY_4X4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn build_projection_from_dispatch(
    planes: [f32; 2],
    fov: f32,
    aspect: f32,
    depth_inverted: bool,
) -> Option<[[f32; 4]; 4]> {
    let near = f64::from(planes[0].min(planes[1]));
    let far = f64::from(planes[0].max(planes[1]));
    let fov_rad = f64::from(fov);
    let aspect = f64::from(aspect);
    if !(near > 0.0 && far > near && far.is_finite() && fov_rad > 0.01 && fov_rad < 3.1 && aspect > 0.1 && aspect < 10.0) {
        return None;
    }
    let (sx, sy) = (1.0 / ((fov_rad / 2.0).tan() * aspect), 1.0 / (fov_rad / 2.0).tan());
    let (a, b) = if depth_inverted {
        (near / (far - near), near * far / (far - near))
    } else {
        (far / (near - far), near * far / (near - far))
    };
    Some(single(&[
        [sx, 0.0, 0.0, 0.0],
        [0.0, sy, 0.0, 0.0],
        [0.0, 0.0, a, -1.0],
        [0.0, 0.0, b, 0.0],
    ]))
}

/// Resolves XeFG camera/projection matrices cleanly across stale viewport records
/// (`NS3-0.9` / `FN2-DSP.2`):
/// 1. Exact `View::of_parts` match (live pose + matching lens).
/// 2. Stale viewport lens (`near/far/fov/aspect`) with valid orthonormal pose:
///    pairs the live camera matrix with the dispatch's valid lens parameters.
/// 3. Missing/non-orthonormal viewport record: reuses `prev` valid matrices (or
///    builds a valid perspective projection from the dispatch instead of sending `IDENTITY`).
fn resolve_xefg_camera(
    camera: Option<&Camera>,
    planes: [f32; 2],
    fov: f32,
    render: [u32; 2],
    depth_inverted: bool,
    prev: Option<([[f32; 4]; 4], [[f32; 4]; 4])>,
) -> (Option<([[f32; 4]; 4], [[f32; 4]; 4])>, bool) {
    if let Some(c) = camera
        && let Some(v) = View::of_parts(c, planes, fov, depth_inverted)
    {
        return (Some((single(&v.from_world), single(&v.to_clip))), false);
    }
    let fallback_aspect = if render[0] > 0 && render[1] > 0 {
        render[0] as f32 / render[1] as f32
    } else {
        16.0 / 9.0
    };
    if let Some(c) = camera {
        let sane_aspect = if c.aspect.is_finite() && (0.1..10.0).contains(&c.aspect) {
            c.aspect
        } else {
            fallback_aspect
        };
        let patched = Camera {
            matrix: c.matrix,
            near: planes[0],
            far: planes[1],
            fov_degrees: fov.to_degrees(),
            aspect: sane_aspect,
        };
        if let Some(v) = View::of_parts(&patched, planes, fov, depth_inverted) {
            return (Some((single(&v.from_world), single(&v.to_clip))), true);
        }
    }
    if let Some(p) = prev {
        return (Some(p), true);
    }
    let proj = build_projection_from_dispatch(planes, fov, fallback_aspect, depth_inverted);
    (proj.map(|p| (XEFG_IDENTITY_4X4, p)), true)
}

/// Takes the submitted inputs for Intel XeFG (`INPUT_REST` state between lists).
pub(crate) fn take_for_xefg() -> Option<XefgInputs> {
    let i = held(&SUBMITTED).take()?;
    let mut last = held(&XEFG_LAST_CAMERA);
    if i.reset {
        *last = None;
    }
    let (camera, camera_fallback) = resolve_xefg_camera(
        i.camera.as_ref(),
        i.planes,
        i.fov,
        i.render,
        i.depth_inverted,
        *last,
    );
    if let Some(c) = camera {
        *last = Some(c);
    }
    drop(last);
    let lease = CopyLease { _copies: i.copies.clone() };
    Some(XefgInputs {
        depth: i.copies.depth.clone(),
        vectors: i.copies.vectors.clone(),
        lease,
        render: i.render,
        vectors_size: i.vectors_size,
        vectors_scale: i.vectors_scale,
        jitter: i.jitter,
        reset: i.reset,
        depth_inverted: i.depth_inverted,
        vectors_jittered: i.vectors_jittered,
        vectors_at_output: i.vectors_at_output,
        camera,
        camera_fallback,
    })
}

pub(crate) const XEFG_INPUT_STATE: D3D12_RESOURCE_STATES = INPUT_REST;

#[cfg(test)]
#[test]
fn camera_cut_tracker_detects_teleports_rotations_and_missing_frames() {
    let make_cam = |pos: [f32; 3], back: [f32; 3]| Camera {
        matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [back[0], back[1], back[2], 0.0],
            [pos[0], pos[1], pos[2], 1.0],
        ],
        near: 0.1,
        far: 1000.0,
        fov_degrees: 60.0,
        aspect: 16.0 / 9.0,
    };
    let mut tracker = CameraCutTracker::default();
    assert!(!tracker.check(Some(make_cam([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]))));
    // Small 1m step is continuous.
    assert!(!tracker.check(Some(make_cam([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]))));
    // >5m jump triggers reset.
    assert!(tracker.check(Some(make_cam([10.0, 0.0, 0.0], [0.0, 0.0, 1.0]))));
    // 90-degree orientation cut (dot = 0.0 < 0.7) triggers reset.
    assert!(tracker.check(Some(make_cam([10.0, 0.0, 0.0], [1.0, 0.0, 0.0]))));
    // Missing camera after active camera triggers reset.
    assert!(tracker.check(None));
    assert!(!tracker.check(None));
}

#[cfg(test)]
#[test]
fn a_discarded_recording_has_no_inputs_when_its_list_is_reused() {
    let mut pending = vec![(1, "discarded recording"), (2, "another list")];
    assert_eq!(take_pending(&mut pending, 1), Some("discarded recording"));
    assert_eq!(take_pending(&mut pending, 1), None);
    assert_eq!(take_pending(&mut pending, 2), Some("another list"));
}

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
struct View {
    /// Camera space to the world, and back.
    to_world: M4,
    from_world: M4,
    /// Camera space to clip space without jitter, and back.
    to_clip: M4,
    from_clip: M4,
    near: f32,
    far: f32,
    /// Radians.
    fov: f32,
    aspect: f32,
}

/// Validates whether `camera` matches the upscaler dispatch's `(planes, fov, depth_inverted)`
/// and has orthonormal finite axes (`crate::dlss` history reset guard).
pub(crate) fn camera_fits(camera: &Camera, planes: [f32; 2], fov: f32, depth_inverted: bool) -> bool {
    View::of_parts(camera, planes, fov, depth_inverted).is_some()
}

/// The title's camera as DLSS Ray Reconstruction takes it (`crate::dlss`):
/// world-to-view and view-to-clip (unjittered), row-major, row vectors.
pub(crate) fn camera_matrices(planes: [f32; 2], fov: f32, depth_inverted: bool) -> Option<[[[f32; 4]; 4]; 2]> {
    let camera = CAMERA_SOURCE.get().and_then(|read| read())?;
    let view = View::of_parts(&camera, planes, fov, depth_inverted)?;
    Some([single(&view.from_world), single(&view.to_clip)])
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        Self::of_parts(camera, inputs.planes, inputs.fov, inputs.depth_inverted)
    }

    fn of_parts(camera: &Camera, planes: [f32; 2], fov_given: f32, depth_inverted: bool) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (f64::from(planes[0].min(planes[1])), f64::from(planes[0].max(planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(fov_given))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// A list of ours and its allocator, and our fence's value behind its
/// last run.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
}

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT, crate::planes::UiFlags)>,
    made_for: (u32, u32, i32),
    /// Copy layout, view format, and UI flags of each of the title's planes over it.
    over_for: Vec<(D3D12_RESOURCE_DESC, DXGI_FORMAT, crate::planes::UiFlags)>,
}

/// What a generator's feature is made for: one is made again when any of
/// it changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    generator: Generator,
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]); 0 for DLSS.
    flags: u32,
}

/// A generator's feature: NGX's, or AMD's context.
struct Feature {
    of: Of,
    made_for: Made,
}

enum Of {
    Ngx(NgxFeature),
    Fsr(crate::fsrfg::Context),
    Mvfg(crate::mvfg::Context),
}

/// NGX's feature and the map it is evaluated with.
struct NgxFeature {
    handle: usize,
    params: usize,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::fg_ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run ([`Presenting::retire`], or waited
        // for when frame generation goes off: [`switch`]).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = format_args!("{result:#x}"), "DLSS frame generation: the feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Generated(usize),
    Kept,
}

/// A late pacer cannot display pictures at deadlines already passed.
/// Keep the newest one due, but never skip the title's own picture.
fn take_due(waiting: &mut VecDeque<(Instant, Shown)>, now: Instant) -> Option<(Shown, u64)> {
    let mut skipped = 0;
    while let Some(&(at, shown)) = waiting.front() {
        if at > now { break; }
        waiting.pop_front();
        if shown == Shown::Kept || waiting.front().is_none_or(|&(next, _)| next > now) {
            return Some((shown, skipped));
        }
        skipped += 1;
    }
    None
}

/// Schedule within the next title interval. If catch-up just showed the
/// previous real frame, reserve a slot before the first generated one and
/// shorten the steps so this real frame still has time to be presented.
fn schedule_pictures(waiting: &mut VecDeque<(Instant, Shown)>, now: Instant, interval: Duration, each: u32, recovering: bool) {
    let extra_slot = u32::from(recovering);
    let step = interval / (each + 1 + extra_slot);
    for index in (1 - extra_slot)..each {
        waiting.push_back((now + step * (index + extra_slot), Shown::Generated(index as usize)));
    }
    waiting.push_back((now + step * (each + extra_slot), Shown::Kept));
}

/// Keep the real frame's deadline while recovering or pacing three
/// generated pictures. Fit the pending pictures into the remaining time
/// rather than extending the batch into the next title interval.
fn anchor_deadlines(waiting: &mut VecDeque<(Instant, Shown)>, start: Instant, shift: Duration) {
    let recovering = matches!(waiting.front(), Some((_, Shown::Generated(0))));
    if recovering || waiting.len() == 3 {
        let last = waiting.back().expect("pending pictures").0;
        let first = (start + shift).min(last);
        let span = last - first;
        let count = waiting.len() as u32;
        for (i, (at, _)) in waiting.iter_mut().enumerate() {
            *at = first + span * (i as u32 + 1) / count;
        }
    } else {
        for (at, _) in waiting {
            *at += shift;
        }
    }
}

#[cfg(test)]
#[test]
fn four_x_anchor_preserves_the_title_deadline() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let mut pending = VecDeque::from([
        (at(8), Shown::Generated(1)),
        (at(16), Shown::Generated(2)),
        (at(24), Shown::Kept),
    ]);
    anchor_deadlines(&mut pending, start, Duration::from_millis(6));
    assert_eq!(pending.iter().map(|(at, _)| *at).collect::<Vec<_>>(), [at(12), at(18), at(24)]);

    let mut two_x = VecDeque::from([(at(16), Shown::Kept)]);
    anchor_deadlines(&mut two_x, start, Duration::from_millis(6));
    assert_eq!(two_x.front().unwrap().0, at(22));
}

#[cfg(test)]
#[test]
fn late_pacer_skips_only_superseded_generated_pictures() {
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let batch = || VecDeque::from([(at(8), Shown::Generated(1)), (at(16), Shown::Generated(2)), (at(24), Shown::Kept)]);
    let mut q = batch();
    assert!(take_due(&mut q, at(7)).is_none());
    for (ms, want) in [(8, Shown::Generated(1)), (16, Shown::Generated(2)), (24, Shown::Kept)] {
        assert!(take_due(&mut q, at(ms)) == Some((want, 0)));
    }
    let mut q = batch();
    assert!(take_due(&mut q, at(17)) == Some((Shown::Generated(2), 1)));
    assert!(take_due(&mut q, at(24)) == Some((Shown::Kept, 0)));
    let mut q = batch();
    assert!(take_due(&mut q, at(40)) == Some((Shown::Kept, 2)));
    assert!(q.is_empty());
}

/// Dedicated high-priority compute queue for FSR 3.1 FG + `mvfg::border`
/// (`30-port-gellhorn` `3fc50bf`, GPL-3.0; settled default-ON, retired `GELLHORN_FG_BESIDE`).
struct Beside {
    queue: ID3D12CommandQueue,
    lists: Vec<OwnList>,
    sent: u64,
}

static NO_BESIDE: AtomicBool = AtomicBool::new(false);

#[inline]
fn beside_on() -> bool {
    !NO_BESIDE.load(Relaxed)
}

struct StackTransitions<'a> {
    stack: [(&'a ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES); 8],
    count: usize,
    heap: Option<Vec<(&'a ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>>,
}

impl<'a> StackTransitions<'a> {
    #[inline]
    fn new(seed: &'a ID3D12Resource) -> Self {
        Self {
            stack: std::array::from_fn(|_| (seed, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_PRESENT)),
            count: 0,
            heap: None,
        }
    }

    #[inline]
    fn push(&mut self, entry: (&'a ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)) {
        if let Some(v) = &mut self.heap {
            v.push(entry);
        } else if self.count < self.stack.len() {
            self.stack[self.count] = entry;
            self.count += 1;
        } else {
            let mut v = Vec::with_capacity(self.stack.len() + 4);
            v.extend_from_slice(&self.stack[..self.count]);
            v.push(entry);
            self.heap = Some(v);
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(&'a ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)] {
        match &self.heap {
            Some(v) => v.as_slice(),
            None => &self.stack[..self.count],
        }
    }
}

fn settle_pictures(list: &ID3D12GraphicsCommandList, pictures: &Pictures, hudless: Option<&ID3D12Resource>) {
    let mut transitions = StackTransitions::new(&pictures.kept);
    for g in &pictures.generated {
        transitions.push((g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST));
    }
    if let Some(hudless) = hudless {
        transitions.push((
            hudless,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            crate::hudless::REST_STATE,
        ));
    }
    transitions.push((
        &pictures.kept,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        PICTURE_REST,
    ));
    crate::barriers::record_state_transitions(list, transitions.as_slice());
}

/// Records the car's marks into `list` (`crate::fgcar`, W8C-3) and returns the
/// distortion field. A mask of another render size moves to `old`, to be kept
/// until the list has run.
fn car_field<'a>(
    car: &'a mut Option<crate::fgcar::mask::Mask>,
    old: &mut Option<crate::fgcar::mask::Mask>,
    list: &ID3D12GraphicsCommandList,
    inputs: &Inputs,
    reset: bool,
    shadow: bool,
) -> Option<(&'a ID3D12Resource, crate::fgcar::mask::Table<'static>)> {
    static SAID: AtomicBool = AtomicBool::new(false);
    let said = |why: &String| {
        if !SAID.swap(true, Relaxed) {
            tracing::warn!("FSR frame generation car fix: no car mask ({why})");
        }
    };
    if car.as_ref().is_some_and(|c| c.size() != inputs.render) {
        *old = car.take();
    }
    if car.is_none() {
        *car = crate::fgcar::mask::Mask::new(inputs.render).inspect_err(said).ok();
    }
    let from = crate::fgcar::mask::Inputs {
        depth: &inputs.copies.depth,
        vectors: &inputs.copies.vectors,
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        vectors_scale: inputs.vectors_scale,
        depth_inverted: inputs.depth_inverted,
        reset,
        shadow,
        fov: inputs.fov,
    };
    car.as_mut()?.record(list, &from).inspect_err(said).ok()
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
struct Presenting {
    swap_chain: IDXGISwapChain3,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours.
    sent: u64,
    /// Once a drain fails, poll that submission on later presents without
    /// spending another two seconds waiting on it (`02-larpcity 7a13e445`).
    deferred: Option<(u64, Drained)>,
    lists: Vec<OwnList>,
    /// Dedicated high-priority compute queue for async-compute FSR FG (`GELLHORN_FG_BESIDE`).
    beside: Option<Beside>,
    /// Generated pictures (+ optional `hudless`) left in compute UAV/SRV states by
    /// `run_beside`, settled lazily at the start of the first `show()` list.
    unsettled: Vec<(u64, Arc<Pictures>, Option<ID3D12Resource>)>,
    /// Car/shadow distortion mask for AMD FSR 3.1 FG (`crate::fgcar`).
    car: Option<crate::fgcar::mask::Mask>,
    pictures: Option<Arc<Pictures>>,
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    /// Things lists of ours name, each until our fence passes its value.
    retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// MVFG descriptor-table ledger preventing ring overwrites on stalled fences (`#152`).
    mvfg_tables: crate::mvfg::Ledger,
    /// The pictures still to show of the title's last frame, with their times.
    waiting: VecDeque<(Instant, Shown)>,
    /// Strictly opt-in fixed-refresh 2x FSR FG queue (`LARP_FG_VBLANK_PACE=1`): `(shown, blanks)`.
    vblank_waiting: VecDeque<(Shown, u32)>,
    /// Display vblank duration for the swap chain's containing output.
    blank: Duration,
    /// The title's last present, and the time between its presents.
    last: Option<Instant>,
    interval: Duration,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// Input-copy generation of `earlier`, so same-size context replacements force reset (`50-larp-nerr 0e8c2d3`).
    earlier_gen: Option<u64>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    /// Native DLSS cadence/reset tracker capped at 500 ms (`02-larpcity #375`).
    dlss_history: DlssHistory,
    /// The time between the title's last two presents.
    step: Duration,
    failures: u32,
    /// Consecutive title frames without upscaler inputs (`WL-A4`).
    idle_frames: u32,
    /// Last sampled cumulative draw count from `crate::draw::drawn()`.
    last_drawn: u64,
    /// `30f` / `>= 200`-draw hysteresis preventing open-map/menu flapping (`09-darner b1ab1f74`).
    world_draws: WorldDrawHysteresis,
    /// Feature was already remade once after `PlatformError` since last success (`WL-A4`).
    platform_remade: bool,
    /// The first generated picture of the title's last frame, until the card
    /// has made it: our fence's value behind it, and the title's present.
    /// The pictures that wait are shown at their steps from when it is made
    /// ([`pacer`]), not from the present: it is shown the moment it is made,
    /// a generation's time after the present, and the title's own picture,
    /// ready long before its time, would otherwise follow it by that much
    /// less than a step (short and long steps in turn).
    anchor: Option<Anchor>,
    /// Closed-loop GPU-work-midpoint pacer for single-queue 2x FG (`LARP_FG_MIDFRAME`, `Androtim/MiniXS`).
    mid: Midframe,
    /// Title texture keys read by the next [`Presenting::run`], drained inside
    /// `run_inner` and ordered behind in-flight compute under `Host::submitted` (`W37-C01`).
    reads: Vec<usize>,
}

/// Packed manual 2x midframe tracking state: `(epoch: 32b, state: 16b, lists: 16b)`
/// (`02-larpcity 9d7774d36`, `#256`, `ExzoTikStyle` / `vanya890`, GPL-3.0-or-later).
/// Sharing one `AtomicU64` skips `fetch_add` completely while manual 2x splitting is
/// disabled and binds every submission's state snapshot and list-count increment to
/// the same frame generation.
static MIDFRAME: AtomicU64 = AtomicU64::new(0);

const MIDFRAME_COUNT_BITS: u32 = 16;
const MIDFRAME_COUNT_MASK: u64 = (1u64 << MIDFRAME_COUNT_BITS) - 1;
const MIDFRAME_MAX_COUNT: u32 = MIDFRAME_COUNT_MASK as u32;
const MIDFRAME_STATE_SHIFT: u32 = MIDFRAME_COUNT_BITS;
const MIDFRAME_GEN_SHIFT: u32 = MIDFRAME_COUNT_BITS * 2;
const MIDFRAME_GEN_MASK: u32 = u32::MAX;

/// Encoded state sentinel when manual 2x midframe tracking is disabled
/// (FG off, Streamline FG, FSR proxy, 3x/4x FG, stepped-aside frames, resize).
const MIDFRAME_DISABLED: u32 = 0;

/// Encoded state sentinel when manual 2x FG is active and counting command
/// lists, while midframe injection is disarmed for the current frame.
const MIDFRAME_COUNTING: u32 = MIDFRAME_MAX_COUNT;

const fn next_midframe_gen(epoch: u32) -> u32 {
    epoch.wrapping_add(1) & MIDFRAME_GEN_MASK
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MidframeState {
    Disabled,
    Counting,
    Armed(u32),
}

impl MidframeState {
    const fn decode_raw(raw: u32) -> Self {
        let masked = raw & MIDFRAME_MAX_COUNT;
        match masked {
            MIDFRAME_DISABLED => Self::Disabled,
            MIDFRAME_COUNTING => Self::Counting,
            target => Self::Armed(target),
        }
    }

    const fn encode_raw(self) -> u32 {
        match self {
            Self::Disabled => MIDFRAME_DISABLED,
            Self::Counting => MIDFRAME_COUNTING,
            Self::Armed(target) => {
                if target == MIDFRAME_DISABLED {
                    1
                } else if target >= MIDFRAME_COUNTING {
                    MIDFRAME_COUNTING - 1
                } else {
                    target
                }
            }
        }
    }

    const fn for_present(target: usize) -> Self {
        if target == 0 {
            Self::Counting
        } else if target >= MIDFRAME_COUNTING as usize {
            Self::Armed(MIDFRAME_COUNTING - 1)
        } else {
            Self::Armed(target as u32)
        }
    }

    const fn is_armed(self) -> bool {
        matches!(self, Self::Armed(_))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MidframePacked {
    epoch: u32,
    state: MidframeState,
    lists: u32,
}

impl MidframePacked {
    const fn new(epoch: u32, state: MidframeState, lists: u32) -> Self {
        Self {
            epoch: epoch & MIDFRAME_GEN_MASK,
            state,
            lists: if lists > MIDFRAME_MAX_COUNT { MIDFRAME_MAX_COUNT } else { lists },
        }
    }

    const fn decode(raw: u64) -> Self {
        Self {
            epoch: ((raw >> MIDFRAME_GEN_SHIFT) as u32) & MIDFRAME_GEN_MASK,
            state: MidframeState::decode_raw(((raw >> MIDFRAME_STATE_SHIFT) & MIDFRAME_COUNT_MASK) as u32),
            lists: (raw & MIDFRAME_COUNT_MASK) as u32,
        }
    }

    const fn encode(self) -> u64 {
        ((self.epoch & MIDFRAME_GEN_MASK) as u64) << MIDFRAME_GEN_SHIFT
            | (self.state.encode_raw() as u64) << MIDFRAME_STATE_SHIFT
            | (if self.lists > MIDFRAME_MAX_COUNT { MIDFRAME_MAX_COUNT } else { self.lists }) as u64
    }
}

fn midframe_packed() -> MidframePacked {
    MidframePacked::decode(MIDFRAME.load(Acquire))
}

fn midframe_state() -> MidframeState {
    midframe_packed().state
}

fn disable_midframe_word(word: &AtomicU64) {
    let _ = word.fetch_update(AcqRel, Acquire, |raw| {
        let cur = MidframePacked::decode(raw);
        Some(MidframePacked::new(next_midframe_gen(cur.epoch), MidframeState::Disabled, 0).encode())
    });
}

fn disable_midframe() {
    disable_midframe_word(&MIDFRAME);
}

fn disarm_midframe_injection_word(word: &AtomicU64, expected_epoch: Option<u32>) -> bool {
    word.fetch_update(AcqRel, Acquire, |raw| {
        let cur = MidframePacked::decode(raw);
        if expected_epoch.is_some_and(|e| cur.epoch != (e & MIDFRAME_GEN_MASK)) {
            return None;
        }
        match cur.state {
            MidframeState::Armed(_) => {
                Some(MidframePacked::new(cur.epoch, MidframeState::Counting, cur.lists).encode())
            }
            MidframeState::Disabled | MidframeState::Counting => None,
        }
    })
    .is_ok()
}

fn disarm_midframe_injection() {
    let _ = disarm_midframe_injection_word(&MIDFRAME, None);
}

fn midframe_record_lists_after_load(
    word: &AtomicU64,
    initial: MidframePacked,
    n_lists: usize,
) -> Option<(usize, u32)> {
    if n_lists == 0 || initial.state == MidframeState::Disabled {
        return None;
    }
    let add = u32::try_from(n_lists).unwrap_or(MIDFRAME_MAX_COUNT);
    let prev_raw = word
        .fetch_update(AcqRel, Acquire, |raw| {
            let cur = MidframePacked::decode(raw);
            if cur.epoch != initial.epoch || cur.state == MidframeState::Disabled {
                return None;
            }
            Some(MidframePacked::new(cur.epoch, cur.state, cur.lists.saturating_add(add)).encode())
        })
        .ok()?;
    let prev = MidframePacked::decode(prev_raw);
    let total = prev.lists.saturating_add(add).min(MIDFRAME_MAX_COUNT);
    match prev.state {
        MidframeState::Armed(target) if total >= target => Some((total as usize, prev.epoch)),
        MidframeState::Disabled | MidframeState::Counting | MidframeState::Armed(_) => None,
    }
}

fn midframe_record_lists(word: &AtomicU64, n_lists: usize) -> Option<(usize, u32)> {
    if n_lists == 0 {
        return None;
    }
    // Single Acquire load skips atomic RMW (`fetch_add`/`fetch_update`) completely
    // whenever manual 2x splitting is disabled.
    let initial = MidframePacked::decode(word.load(Acquire));
    midframe_record_lists_after_load(word, initial, n_lists)
}

fn midframe_finish_frame(
    word: &AtomicU64,
    mid: &mut Midframe,
    each: u32,
    arm: bool,
) -> MidframeState {
    let prev_raw = word
        .fetch_update(AcqRel, Acquire, |raw| {
            let cur = MidframePacked::decode(raw);
            Some(MidframePacked::new(next_midframe_gen(cur.epoch), MidframeState::Disabled, 0).encode())
        })
        .expect("unconditional harvest update cannot return None");
    let prev_word = MidframePacked::decode(prev_raw);
    let closed_word = MidframePacked::new(next_midframe_gen(prev_word.epoch), MidframeState::Disabled, 0);
    let prev = if prev_word.state == MidframeState::Disabled { 0 } else { prev_word.lists as usize };
    let target = mid.arm_for_next_frame(prev, each);
    let next = if each != 1 {
        MidframeState::Disabled
    } else if arm {
        MidframeState::for_present(mid.target_for_present(target))
    } else {
        MidframeState::Counting
    };
    if next == MidframeState::Disabled {
        return MidframeState::Disabled;
    }
    let published = MidframePacked::new(next_midframe_gen(closed_word.epoch), next, 0);
    if word
        .compare_exchange(closed_word.encode(), published.encode(), AcqRel, Acquire)
        .is_ok()
    {
        next
    } else {
        MidframeState::Disabled
    }
}

/// Whether single-queue GPU-work-midpoint pacing is enabled for 2x FG
/// (`LARP_FG_MIDFRAME`: `1` enables anywhere, `0` disables anywhere;
/// unset defaults to on under Wine/Proton and on AMD GPUs where back-to-back
/// graphics submissions cause sawtooth 2x FG pacing, and off elsewhere; `27-cnf-kittygasm` `8a81c83`).
fn midframe_on() -> bool {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    if let Some(forced) = *ENV.get_or_init(|| {
        match std::env::var("LARP_FG_MIDFRAME").ok().as_deref().map(str::trim) {
            Some("1") => Some(true),
            Some("0") => Some(false),
            _ => None,
        }
    }) {
        return forced;
    }
    if crate::host::on_wine() {
        return true;
    }
    static ON_AMD: OnceLock<bool> = OnceLock::new();
    match crate::host::host_if_initialized() {
        Some(host) => *ON_AMD.get_or_init(|| host.is_amd()),
        None => false,
    }
}

/// [`Presenting::anchor`]: the first generated picture the pacer waits for (`02-larpcity 02e6b652`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Anchor {
    /// Our fence's value behind the picture.
    value: u64,
    /// The title's present: the times of the pictures that wait count from here.
    since: Instant,
    /// When the picture went onto the card's queue (excludes CPU preparation time).
    sent: Instant,
}

/// How long the card took to make the anchor's picture after it was sent.
fn queue_time(took: Duration, anchor: &Anchor) -> Duration {
    took.saturating_sub(anchor.sent.saturating_duration_since(anchor.since))
}

/// An observation still uncompleted after this duration is dropped unrecorded.
const OBSERVE_STALE: Duration = Duration::from_secs(1);

struct Midframe {
    prev_lists: f64,
    split_frac: f64,
    /// True while recent 2x frames completed in `< step / 2` (shallow GPU queue:
    /// FPS-capped, CPU-bound, or menu). Keeps `MIDFRAME_TARGET` disarmed at `present()`.
    shallow_queue: bool,
    /// Pending GPU fence observations: `(fence_value, sent_at, is_generated, was_injected)`.
    observe: VecDeque<(u64, Instant, bool, bool)>,
    last_gpu_gen: Option<Instant>,
    last_gpu_kept: Option<Instant>,
    last_dt_gen_to_kept: Option<(f64, bool)>,
}

impl Midframe {
    fn new() -> Self {
        Self {
            prev_lists: 0.0,
            split_frac: 0.50,
            shallow_queue: false,
            observe: VecDeque::new(),
            last_gpu_gen: None,
            last_gpu_kept: None,
            last_dt_gen_to_kept: None,
        }
    }

    fn arm_for_next_frame(&mut self, prev: usize, each: u32) -> usize {
        if prev > 0 {
            self.prev_lists = if self.prev_lists == 0.0 {
                prev as f64
            } else {
                self.prev_lists * 0.85 + prev as f64 * 0.15
            };
        }
        if each == 1 && self.prev_lists >= 4.0 {
            (self.prev_lists * self.split_frac).round().clamp(1.0, self.prev_lists) as usize
        } else {
            0
        }
    }

    /// Returns `target` only when the GPU queue is not shallow.
    fn target_for_present(&self, target: usize) -> usize {
        if self.shallow_queue { 0 } else { target }
    }

    fn note_queue_depth(&mut self, took: Duration, step: Duration) {
        self.shallow_queue = took < step / 2;
    }

    fn push_observe(&mut self, fence: u64, sent_at: Instant, is_gen: bool, injected: bool) {
        if self.observe.len() >= 12 {
            self.observe.pop_front();
        }
        self.observe.push_back((fence, sent_at, is_gen, injected));
    }

    fn record_gpu_completion(&mut self, now: Instant, is_gen: bool, injected: bool) {
        if is_gen {
            if let Some(t_kept) = self.last_gpu_kept {
                let dt2 = now.saturating_duration_since(t_kept).as_secs_f64() * 1e3;
                if (0.1..=150.0).contains(&dt2)
                    && let Some((dt1, was_injected)) = self.last_dt_gen_to_kept.take()
                    && was_injected
                {
                    let total = dt1 + dt2;
                    if (4.0..=150.0).contains(&total) {
                        let ratio = dt1 / total;
                        let err = (ratio - 0.50).clamp(-0.20, 0.20);
                        self.split_frac = (self.split_frac - 0.10 * err).clamp(0.10, 0.90);
                    }
                }
            }
            self.last_gpu_gen = Some(now);
        } else {
            if let Some(t_gen) = self.last_gpu_gen {
                let dt1 = now.saturating_duration_since(t_gen).as_secs_f64() * 1e3;
                if (0.1..=150.0).contains(&dt1) {
                    self.last_dt_gen_to_kept = Some((dt1, injected));
                }
            }
            self.last_gpu_kept = Some(now);
        }
    }

    fn drain_completed(&mut self, fence: &ID3D12Fence, step: Duration) {
        // SAFETY: our fence; `u64::MAX` (device removed) is never treated as reached.
        let done = unsafe { fence.GetCompletedValue() };
        self.drain_completed_at(done, Instant::now(), step);
    }

    fn drain_completed_at(&mut self, done: u64, now: Instant, step: Duration) {
        while let Some(&(val, sent_at, is_gen, injected)) = self.observe.front() {
            if !fence_done_reached(done, val) {
                if now.saturating_duration_since(sent_at) >= OBSERVE_STALE {
                    self.observe.pop_front();
                    continue;
                }
                break;
            }
            self.observe.pop_front();
            if is_gen {
                self.note_queue_depth(now.saturating_duration_since(sent_at), step);
            }
            self.record_gpu_completion(now, is_gen, injected);
        }
    }

    fn reset_for_mode_switch(&mut self) {
        self.observe.clear();
        self.shallow_queue = false;
        self.last_gpu_gen = None;
        self.last_gpu_kept = None;
        self.last_dt_gen_to_kept = None;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Crossing {
    Inject,
    Shallow,
    Wait,
}

fn crossing(judged: Option<(bool, Duration)>, step: Duration) -> Crossing {
    match judged {
        None => Crossing::Inject,
        Some((_, took)) if took >= step / 2 => Crossing::Inject,
        Some((true, _)) => Crossing::Shallow,
        Some((false, _)) => Crossing::Wait,
    }
}

impl Drop for Presenting {
    fn drop(&mut self) {
        disable_midframe();
    }
}

pub(crate) fn graphics_submitted(host: &Host, n_lists: usize) {
    if !midframe_on() || n_lists == 0 {
        return;
    }
    let Some((total, trigger_gen)) = midframe_record_lists(&MIDFRAME, n_lists) else {
        return;
    };
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else {
        disable_midframe();
        return;
    };
    let packed = midframe_packed();
    if packed.epoch != trigger_gen {
        return;
    }
    let MidframeState::Armed(target) = packed.state else {
        return;
    };
    if total < target as usize {
        return;
    }
    let judged = p.anchor.map(|anchor| {
        // SAFETY: our fence; `u64::MAX` (device removed) is never treated as reached.
        let made = fence_done_reached(unsafe { p.fence.GetCompletedValue() }, anchor.value);
        (made, anchor.sent.elapsed())
    });
    let each = (p.waiting.len() as u32).max(generated_each()).max(1);
    let step = p.interval / (each + 1);
    match crossing(judged, step) {
        Crossing::Inject => {}
        Crossing::Shallow => {
            let _ = disarm_midframe_injection_word(&MIDFRAME, Some(trigger_gen));
            if let Some((_, took)) = judged {
                p.mid.note_queue_depth(took, step);
            }
            drop(presenting);
            WAITING.notify_one();
            return;
        }
        Crossing::Wait => return,
    }
    let _ = disarm_midframe_injection_word(&MIDFRAME, Some(trigger_gen));
    if let Some((_, shown)) = p.waiting.pop_front() {
        p.anchor = None;
        let before = p.sent;
        p.show(host, shown, None);
        if p.sent > before {
            p.mid.push_observe(p.sent, Instant::now(), false, true);
        }
        drop(presenting);
        WAITING.notify_one();
    }
}

// SAFETY: host objects that are free-threaded (a swap chain, a fence, lists
// used by whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}
// SAFETY: two integers that name NGX objects, used under `crate::dlss::lock`.
unsafe impl Send for NgxFeature {}
// SAFETY: as above.
unsafe impl Sync for NgxFeature {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);
/// Guards swap-chain back-buffer copy-to-present and resize against concurrent
/// pacer presents (`42-yotikz 2ab6805`). Lock order: strictly AFTER [`PRESENTING`].
static SCREEN: Mutex<()> = Mutex::new(());

/// Acquires [`SCREEN`] to guard copy-to-present or `ResizeBuffers` against the FG pacer.
/// Controls whether late queued generated frames are dropped when the next
/// title frame arrives (`LARP_FRAME_CATCH_UP`, default ON; `0`/`off` flushes
/// queued pictures instead of dropping generated ones for A/B pacing tests).
fn parse_frame_catch_up(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

#[allow(dead_code)]
pub fn frame_catch_up_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_frame_catch_up(std::env::var("LARP_FRAME_CATCH_UP").ok().as_deref());
        if !on {
            tracing::info!("frame generation: LARP_FRAME_CATCH_UP=0 (flushing queued generated frames instead of dropping)");
        }
        on
    })
}

/// Safe `ResizeBuffers` burst-cap guard (`CR-9`): returns `true` while `count`
/// stays within `limit` for the active window, preventing swap-chain thrash loops.
#[allow(dead_code)]
pub const fn resize_buffers_allowed(count: u32, limit: u32) -> bool {
    count < limit
}
pub(crate) fn screen() -> MutexGuard<'static, ()> {
    held(&SCREEN)
}
/// True while an undrained `Presenting` owner remains parked in `PRESENTING`
/// or `SKODAR_SIDE` waiting for its fence to catch up (`02-larpcity 7a13e445`).
static DRAIN_PENDING: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drained {
    Reached,
    DeviceRemoved,
    TimedOut,
}

#[inline]
fn fence_device_removed(done: u64) -> bool {
    done == u64::MAX
}

#[inline]
fn fence_done_reached(done: u64, target: u64) -> bool {
    !fence_device_removed(done) && done >= target
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Finished(u64);

fn completion(value: u64) -> Option<Finished> {
    (!fence_device_removed(value)).then_some(Finished(value))
}

// An inactive presenter can still have tag lists in flight. Take the whole
// pool after the last submission so the caller can drop it unlocked
// (`01-vodka cb6da9f2`, `#5407`).
fn take_stopped_lists<T>(finished: Finished, sent: u64, lists: &mut Vec<T>) -> Option<Vec<T>> {
    (finished.0 >= sent).then(|| std::mem::take(lists))
}

impl Presenting {
    fn reap(&mut self) -> Option<Finished> {
        // SAFETY: our fence; `u64::MAX` (device removed) returns `None`.
        let value = unsafe { self.fence.GetCompletedValue() };
        let done = completion(value)?;
        self.retiring.retain(|(target, _)| *target > done.0);
        Some(done)
    }

    fn release_images(&mut self) {
        self.retiring.clear();
        self.pictures = None;
        self.unsettled.clear();
        self.car = None;
    }
}

fn release_stopped_skodar_side() {
    let mut dlss = held(&SKODAR_SIDE);
    if let Some(side) = dlss.as_mut()
        && (!side.lists.is_empty()
            || !side.retiring.is_empty()
            || side.pictures.is_some()
            || !side.unsettled.is_empty()
            || side.car.is_some())
        && let Some(done) = side.reap()
        && let Some(lists) = take_stopped_lists(done, side.sent, &mut side.lists)
    {
        side.release_images();
        drop(dlss);
        drop(lists);
    }
}

/// Takes `slot` out so the pacer sees `None` while waiting outside the lock;
/// restores `owner` on incomplete drain so no caller can drop in-flight work.
fn take_drained<T>(slot: &Mutex<Option<T>>, wait: impl FnOnce(&mut T) -> Drained) -> Result<Option<T>, ()> {
    let Some(mut owner) = held(slot).take() else { return Ok(None) };
    if wait(&mut owner) != Drained::Reached {
        *held(slot) = Some(owner);
        return Err(());
    }
    Ok(Some(owner))
}

fn wait_for_lists(
    sent: u64,
    deferred: &mut Option<(u64, Drained)>,
    mut completed: impl FnMut() -> u64,
    mut wait: impl FnMut(),
    limit: Duration,
) -> Drained {
    let mut check = || {
        let done = completed();
        if fence_device_removed(done) {
            Some(Drained::DeviceRemoved)
        } else {
            fence_done_reached(done, sent).then_some(Drained::Reached)
        }
    };
    if let Some(outcome) = check() {
        *deferred = None;
        return outcome;
    }
    if let Some((target, outcome)) = *deferred
        && target == sent
    {
        return outcome;
    }
    let until = Instant::now() + limit;
    let outcome = loop {
        wait();
        if let Some(outcome) = check() {
            *deferred = None;
            return outcome;
        }
        if Instant::now() >= until {
            break Drained::TimedOut;
        }
    };
    *deferred = Some((sent, outcome));
    outcome
}

/// Told when [`Presenting::waiting`] gains a picture.
static WAITING: Condvar = Condvar::new();

impl Presenting {
    fn new(host: &Host, swap_chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) -> Option<Presenting> {
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        Some(Presenting {
            swap_chain: swap_chain.clone(),
            window,
            fence,
            sent: 0,
            deferred: None,
            lists: Vec::new(),
            beside: None,
            unsettled: Vec::new(),
            car: None,
            pictures: None,
            feature: None,
            refused: None,
            retiring: Vec::new(),
            mvfg_tables: crate::mvfg::Ledger::default(),
            waiting: VecDeque::new(),
            vblank_waiting: VecDeque::new(),
            blank: blank_of(swap_chain),
            last: None,
            interval: Duration::from_micros(33_333),
            earlier: None,
            earlier_gen: None,
            anew: true,
            dlss_history: DlssHistory::default(),
            step: Duration::from_micros(33_333),
            failures: 0,
            idle_frames: 0,
            last_drawn: crate::draw::drawn(),
            world_draws: WorldDrawHysteresis::new(true),
            platform_remade: false,
            anchor: None,
            mid: Midframe::new(),
            reads: Vec::new(),
        })
    }

    /// Returns the number of title draws recorded since the previous present.
    fn take_frame_draws(&mut self) -> u64 {
        let total = crate::draw::drawn();
        let delta = total.saturating_sub(self.last_drawn);
        self.last_drawn = total;
        delta
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue and
    /// signals our fence behind it. False if there was no list or it did
    /// not run.
    fn run(&mut self, host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        self.run_inner(host, false, None, record)
    }

    fn run_on_present_queue(
        &mut self,
        host: &Host,
        reflex: Option<&mut Presentation<'_>>,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> bool {
        self.run_inner(host, crate::host::presentq::present_live(), reflex, record)
    }

    fn run_beside(&mut self, host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        if self.beside.is_none() {
            let desc = D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                NodeMask: 0,
            };
            // SAFETY: plain D3D12 compute queue creation.
            match unsafe { host.device.CreateCommandQueue::<ID3D12CommandQueue>(&desc) } {
                Ok(queue) => {
                    self.beside = Some(Beside { queue, lists: Vec::new(), sent: 0 });
                }
                Err(e) => {
                    NO_BESIDE.store(true, Relaxed);
                    tracing::warn!(error = %e, "frame generation: compute queue unavailable, falling back to graphics queue");
                    return false;
                }
            }
        }
        // SAFETY: our fence; `u64::MAX` means device removed — never reuse allocators.
        let finished = unsafe { self.fence.GetCompletedValue() };
        if fence_device_removed(finished) {
            return false;
        }
        self.retiring.retain(|(value, _)| *value > finished);
        let after = self.sent;
        let next_val = after + 1;
        let beside = self.beside.as_mut().unwrap();
        let index = match beside.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain D3D12 compute allocator/list creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator =
                            host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList { allocator, list, sent: 0 })
                    })()
                };
                match made {
                    Ok(list) => {
                        beside.lists.push(list);
                        beside.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no compute list for GELLHORN_FG_BESIDE");
                        return false;
                    }
                }
            }
        };
        let own = &mut beside.lists[index];
        // SAFETY: list finished, compute queue waits on `&self.fence` at `after` and signals `next_val`.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()?;
                if after != 0 {
                    crate::host::queue_wait(&beside.queue, &self.fence, after)?;
                }
                crate::host::queue_execute(&beside.queue, &[Some(own.list.clone().into())]);
                crate::host::queue_signal(&beside.queue, &self.fence, next_val)?;
                Ok(())
            })()
        };
        match ran {
            Ok(()) => {
                self.sent = next_val;
                beside.sent = next_val;
                own.sent = next_val;
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: compute queue list failed");
                false
            }
        }
    }

    fn run_inner(
        &mut self,
        host: &Host,
        on_present_queue: bool,
        reflex: Option<&mut Presentation<'_>>,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> bool {
        let reads = std::mem::take(&mut self.reads);
        // SAFETY: our fence; `u64::MAX` means device removed — never reuse allocators.
        let finished = unsafe { self.fence.GetCompletedValue() };
        if fence_device_removed(finished) {
            return false;
        }
        self.retiring.retain(|(value, _)| *value > finished);
        let beside_wait = self.beside.as_ref().map_or(0, |b| b.sent);
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList { allocator, list, sent: 0 })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()?;
                if on_present_queue {
                    if beside_wait > finished {
                        crate::host::presentq::wait_present_fence(host, &self.fence, beside_wait)?;
                    }
                    crate::host::presentq::execute_present_list(host, &own.list, Some((&self.fence, self.sent + 1)), false)?;
                    if let Some(frame) = reflex {
                        frame.submitted();
                    }
                    Ok(())
                } else {
                    if beside_wait > finished {
                        host.wait_graphics_fence(&self.fence, beside_wait)?;
                    }
                    host.run_own(&own.list, &self.fence, self.sent + 1, &reads, reflex)
                }
            })()
        };
        match ran {
            Ok(()) => {
                self.sent += 1;
                own.sent = self.sent;
                if let Some(b) = self.beside.as_mut()
                    && b.sent <= self.sent
                {
                    b.sent = 0;
                }
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: a list of ours did not run");
                false
            }
        }
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    /// Keeps `thing` until `self.sent + delay_frames` completes on our fence.
    fn retire_after(&mut self, delay_frames: u64, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent.saturating_add(delay_frames), thing));
    }

    /// Shows one of our pictures: put into the swap chain's buffer on a
    /// list of ours, with the planes over it, then presented under [`SCREEN`].
    fn show(&mut self, host: &Host, shown: Shown, mut reflex: Option<&mut Presentation<'_>>) {
        let _screen = screen();
        let pending = self.draw_to_back(host, shown, reflex.as_deref_mut());
        if let Some(pending) = pending {
            Self::present_pending(host, pending, 0, reflex);
        }
    }

    fn draw_to_back(
        &mut self,
        host: &Host,
        shown: Shown,
        mut reflex: Option<&mut Presentation<'_>>,
    ) -> Option<(IDXGISwapChain3, bool)> {
        let pictures = self.pictures.clone()?;
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => &pictures.generated[i],
        };
        crate::host::presentq::behind(host);
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return None };
        crate::host::presentq::back_buffer_written(host);
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        // Under HDR with a single UI overlay, always composite in one linear pass.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        let hdr_composite = pictures.over.len() == 1 && crate::hdr::hdr_active();
        let copy_first = whole && !hdr_composite;
        // Drain deferred `GELLHORN_FG_BESIDE` settle transitions directly into this
        // show list (never as a standalone settle submission on title Present!).
        let mut to_settle: Vec<(Arc<Pictures>, Option<ID3D12Resource>)> = Vec::new();
        if !self.unsettled.is_empty() {
            let made = self.sent;
            let mut keep = Vec::new();
            for (at, pic, hud) in self.unsettled.drain(..) {
                if at <= made {
                    to_settle.push((pic, hud));
                } else {
                    keep.push((at, pic, hud));
                }
            }
            self.unsettled = keep;
        }
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        let ran = self.run_on_present_queue(host, reflex.as_deref_mut(), |list| {
            for (pic, hud) in &to_settle {
                settle_pictures(list, pic, hud.as_ref());
            }
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    crate::barriers::record_state_transitions(list, &[(&back, *state, next)]);
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest.
            unsafe {
                if copy_first {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !copy_first || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    let viewed = DXGI_FORMAT(pictures.made_for.2);
                    let composed = !copy_first
                        && match &pictures.over[..] {
                            [(ui, ui_format, ui_flags)] => crate::planes::record_composite(
                                host,
                                list,
                                &back,
                                size,
                                format,
                                (source, viewed),
                                (ui, *ui_format),
                                *ui_flags,
                            ),
                            _ => false,
                        };
                    if !composed {
                        if !copy_first {
                            crate::planes::record(
                                host,
                                list,
                                &back,
                                size,
                                format,
                                source,
                                viewed,
                                false,
                                crate::planes::UiFlags::default(),
                            );
                        }
                        for (plane, viewed, ui_flags) in &pictures.over {
                            crate::planes::record(host, list, &back, size, format, plane, *viewed, true, *ui_flags);
                        }
                    }
                }
                if crate::overlay::shown() {
                    panel = crate::overlay::record(host, list, &back, &mut state, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        });
        crate::host::presentq::back_buffer_sent(host);
        if !to_settle.is_empty() {
            self.retire(Box::new(to_settle));
        }
        if let Some(panel) = panel {
            // Until that list has run (or at once, if it did not).
            self.retire(Box::new(panel));
        }
        if ran {
            crate::host::presentq::handed(D3D12_RESOURCE_STATE_PRESENT);
            let is_fsr = matches!(self.feature.as_deref().map(|f| &f.of), Some(Of::Fsr(_)));
            Some((self.swap_chain.clone(), is_fsr))
        } else {
            None
        }
    }

    fn present_pending(
        host: &Host,
        (swap_chain, is_fsr): (IDXGISwapChain3, bool),
        blanks: u32,
        reflex: Option<&mut Presentation<'_>>,
    ) {
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        if is_fsr {
            crate::antilag::before_fg_present(&swap_chain);
        }
        crate::host::presentq::before_present(host);
        if blanks == 0 {
            crate::framecap::pace(false, false);
        }
        let (interval, flags) = if blanks > 0 {
            (blanks, DXGI_PRESENT(0))
        } else {
            crate::host::present_args()
        };
        let took = crate::host::presented(host.present_swap_chain_args(&swap_chain, interval, flags, reflex));
        crate::host::presentq::after_present(host);
        if took {
            PRESENTED.fetch_add(1, Relaxed);
        }
    }

    /// The title's next frame is here: of what still waits, the generated
    /// pictures are let go and the title's own picture is shown now (or shown
    /// in order when `LARP_FRAME_CATCH_UP=0`).
    fn catch_up(&mut self, host: &Host) -> bool {
        disarm_midframe_injection();
        let drop_generated = frame_catch_up_enabled();
        let mut showed_late = false;
        self.anchor = None;
        let vblank = std::mem::take(&mut self.vblank_waiting);
        for (shown, _) in vblank {
            match shown {
                Shown::Generated(idx) if !drop_generated => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Generated(idx), None);
                    showed_late = true;
                }
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Kept, None);
                    showed_late = true;
                }
            }
        }
        let waiting = std::mem::take(&mut self.waiting);
        for (_, shown) in waiting {
            match shown {
                Shown::Generated(idx) if !drop_generated => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Generated(idx), None);
                    showed_late = true;
                }
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Kept, None);
                    showed_late = true;
                }
            }
        }
        showed_late
    }

    /// Waits until every list of ours has run (bounded once per `sent`; a
    /// removed device returning `u64::MAX` is never treated as reached).
    fn wait(&mut self) -> Drained {
        let outcome = wait_for_lists(
            self.sent,
            &mut self.deferred,
            // SAFETY: our fence.
            || unsafe { self.fence.GetCompletedValue() },
            || std::thread::sleep(Duration::from_micros(200)),
            Duration::from_secs(2),
        );
        if outcome != Drained::Reached {
            static ONCE: Once = Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    ?outcome,
                    target = self.sent,
                    "frame generation: could not drain the GPU within 2 s, keeping its resources for retry (said once)"
                );
            });
        }
        outcome
    }

    /// Our pictures for a frame of this size and format, with `count`
    /// generated ones, and our copies for the planes `over` it.
    fn pictures_for(
        &mut self,
        size: [u32; 2],
        format: DXGI_FORMAT,
        count: usize,
        over: &[OverWithDesc],
    ) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        // Compare in place: zero extra `GetDesc()` or temporary `Vec`s on a cache hit.
        let layouts = over.iter().map(|plane| (plane_copy_desc(plane.3), plane.1, plane.2));
        if let Some(p) = &self.pictures
            && p.made_for == key
            && p.generated.len() == count
            && p.over_for.iter().copied().eq(layouts.clone())
        {
            return Some(p.clone());
        }
        let over_for: Vec<_> = layouts.collect();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let kept = texture(&desc, PICTURE_REST)?;
        let generated = (0..count).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the draw.
        let over = over_for
            .iter()
            .map(|(desc, viewed, ui_flags)| Some((texture(desc, OVER_REST)?, *viewed, *ui_flags)))
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        if let Some(old) = self.pictures.replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }
}

/// Retires a replaced frame-generation feature. FFX contexts (`Fsr`/`Ditto`)
/// are always retained for `DESTROY_DELAY_FRAMES` (+2 frames) and destroyed
/// via `fsrfg::Context::drop` -> `host::retire`, never synchronously dropped
/// while GPU work may still reference them (`134-doomsday 544be6a7b`, `#33`).
fn retire_feature(p: &mut Presenting, old: Arc<Feature>, drop_if_unique: bool) {
    match &old.of {
        Of::Fsr(_) => p.retire_after(crate::fsrfg::DESTROY_DELAY_FRAMES, Box::new(old)),
        Of::Ngx(_) | Of::Mvfg(_) => {
            if drop_if_unique && Arc::strong_count(&old) == 1 {
                drop(old);
            } else {
                p.retire(Box::new(old));
            }
        }
    }
}

/// Creates an FSR or DittoSR context without holding [`PRESENTING`] so
/// `pacer()` keeps pacing frames across `preflight_device` + `api.create`.
fn make_fsr_feature(made: Made) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the FSR feature");
    let (picture, render) = (made.picture, made.render);
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let context = match crate::fsrfg::Context::make(
        made.generator.library(),
        [picture.0, picture.1],
        DXGI_FORMAT(picture.2),
        render,
        made.flags,
    ) {
        Ok(context) => context,
        Err(why) => {
            tracing::error!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                "{} frame generation: {why}; the title's frames are presented as they are",
                made.generator.name()
            );
            memory("right after the frame generation feature is made");
            return None;
        }
    };
    memory("right after the frame generation feature is made");
    FEATURES[made.generator.index()].fetch_add(1, Relaxed);
    if made.generator == Generator::Fsr {
        *held(&FSR_RUNS) = Some(context.provider.clone());
    }
    tracing::info!(
        picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
        render = format_args!("{}x{}", render[0], render[1]),
        flags = format_args!("{:#x}", made.flags),
        version = %context.provider,
        card_memory_mb = context.memory / (1 << 20),
        "{} frame generation: context made",
        made.generator.name()
    );
    Some(Feature { of: Of::Fsr(context), made_for: made })
}

/// Makes the feature `made` names (NGX's on `list`).
fn make_feature(list: &ID3D12GraphicsCommandList, made: Made) -> Option<Feature> {
    if matches!(made.generator, Generator::Fsr | Generator::Ditto) {
        return make_fsr_feature(made);
    }
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let of = match made.generator {
        Generator::Dlss => make_ngx(list, picture, render).map(Of::Ngx),
        Generator::Fsr | Generator::Ditto => return None,
        Generator::Mvfg => match crate::mvfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render) {
            Ok(context) => Some(Of::Mvfg(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    "MVFG frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        },
        Generator::Skodar => None,
    };
    memory("right after the frame generation feature is made");
    let of = of?;
    FEATURES[made.generator.index()].fetch_add(1, Relaxed);
    match &of {
        Of::Ngx(_) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            generated_each = generated_each(),
            "DLSS frame generation: feature made"
        ),
        Of::Fsr(_) => {}
        // MVFG can allocate scaled depth on its first generation; report memory after recording (`#6863`).
        Of::Mvfg(_) => {}
    }
    Some(Feature { of, made_for: made })
}

/// Makes NGX's feature on `list` for pictures of `picture` and inputs of
/// `render`.
fn make_ngx(list: &ID3D12GraphicsCommandList, picture: (u32, u32, i32), render: [u32; 2]) -> Option<NgxFeature> {
    let ngx = crate::dlss::fg_ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!(result = format_args!("{result:#x}"), "DLSS frame generation: no parameter map");
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", picture.0);
    map.set_u32(c"Height", picture.1);
    map.set_u32(c"DLSSG.Width", picture.0);
    map.set_u32(c"DLSSG.Height", picture.1);
    map.set_u32(c"DLSSG.BackbufferFormat", picture.2 as u32);
    map.set_u32(c"DLSSG.InternalWidth", render[0]);
    map.set_u32(c"DLSSG.InternalHeight", render[1]);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    map.set_u32(c"DLSSG.UserInterfaceRecompositionEnabled", 0);
    map.set_u32(c"DLSSG.LiteCandidateBlendingEnabled", 0);
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        if ngx_feature_not_supported(result) {
            give_up(
                Generator::Dlss,
                format_args!("this card or its driver does not support DLSS frame generation ({result:#x})"),
            );
            return None;
        }
        tracing::error!(
            result = format_args!("{result:#x}"),
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            "DLSS frame generation: the feature could not be made; the title's frames are presented as they are"
        );
        return None;
    }
    Some(NgxFeature { handle: handle as usize, params: params as usize })
}

/// NGX `PlatformError` (`0xBAD00002`): eligible for one-shot feature remake (`WL-A4`).
const PLATFORM_ERROR: u32 = 0xBAD0_0002;
/// Title frames without inputs before pausing generation (`WL-A4`).
const IDLE_FRAMES: u32 = 3;
/// Idle copy pairs of the current shape kept under VRAM pressure (`20-tequila f18e93e`).
const KEEP_IDLE_COPIES: usize = 3;

struct PrecreateState {
    last_picture_format: Option<i32>,
    active_for: Option<Made>,
    inflight: Option<Made>,
    ready: Option<Arc<Feature>>,
    failed_for: Option<Made>,
}

fn parse_free_only_override(raw: Option<&str>) -> Option<bool> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(false),
        "1" | "on" | "true" | "yes" => Some(true),
        _ => None,
    }
}

const COPY_SETS_MIN_FREE_BYTES: u64 = 1 << 30;
const PRECREATE_MIN_FREE_SMALL_BYTES: u64 = 768 << 20;
const PRECREATE_MIN_FREE_LARGE_BYTES: u64 = 512 << 20;

fn copy_sets_cap(
    want: usize,
    override_on: Option<bool>,
    own_mb: u32,
    budget_free: Option<(u64, u64)>,
) -> usize {
    if want <= 1 {
        return want;
    }
    match override_on {
        Some(false) => want,
        Some(true) => COPY_SETS_MOST,
        None => {
            if own_mb != 0 && own_mb < SMALL_CARD_MB {
                return want;
            }
            if budget_free.is_some_and(|(b, u)| b.saturating_sub(u) < COPY_SETS_MIN_FREE_BYTES) {
                return want;
            }
            COPY_SETS_MOST
        }
    }
}

fn precreate_headroom_ok(own_mb: u32, budget_free: Option<(u64, u64)>) -> bool {
    let Some((budget, used)) = budget_free else {
        return true;
    };
    let min_free = if own_mb != 0 && own_mb < SMALL_CARD_MB {
        PRECREATE_MIN_FREE_SMALL_BYTES
    } else {
        PRECREATE_MIN_FREE_LARGE_BYTES
    };
    budget.saturating_sub(used) >= min_free
}

impl PrecreateState {
    const fn new() -> Self {
        Self { last_picture_format: None, active_for: None, inflight: None, ready: None, failed_for: None }
    }

    fn take_ready(&mut self, wanted: Made) -> Option<Arc<Feature>> {
        if self.ready.as_ref().is_some_and(|f| f.made_for == wanted) {
            self.ready.take()
        } else {
            None
        }
    }

    fn begin(&mut self, wanted: Made) -> bool {
        if wanted.generator != Generator::Dlss
            || wanted.picture.0 == 0
            || wanted.picture.1 == 0
            || wanted.render[0] == 0
            || wanted.render[1] == 0
        {
            return false;
        }
        if self.active_for == Some(wanted)
            || self.ready.as_ref().is_some_and(|f| f.made_for == wanted)
            || self.inflight == Some(wanted)
            || self.failed_for == Some(wanted)
        {
            return false;
        }
        // Only one pre-creation runs at a time; drop any stale feature for an older shape.
        if self.inflight.is_some() {
            return false;
        }
        if self.ready.as_ref().is_some_and(|f| f.made_for != wanted) {
            self.ready = None;
        }
        self.inflight = Some(wanted);
        true
    }

    fn finish(&mut self, wanted: Made, feature: Option<Arc<Feature>>) {
        let _ = self.finish_checked(wanted, feature, true);
    }

    fn finish_checked(&mut self, wanted: Made, feature: Option<Arc<Feature>>, still_wanted: bool) -> bool {
        if self.inflight == Some(wanted) {
            self.inflight = None;
        }
        match feature {
            Some(f) if still_wanted && self.active_for != Some(wanted) => {
                self.failed_for = None;
                self.ready = Some(f);
                false
            }
            Some(f) => {
                self.failed_for = None;
                drop(f);
                true
            }
            None => {
                if still_wanted {
                    self.failed_for = Some(wanted);
                }
                false
            }
        }
    }

    fn clear(&mut self) {
        self.active_for = None;
        self.ready = None;
        self.failed_for = None;
    }
}

static PRECREATE: Mutex<PrecreateState> = Mutex::new(PrecreateState::new());
static PRECREATE_WAITS: AtomicU64 = AtomicU64::new(0);
static PRECREATE_SKIPPED_LOW_VRAM: AtomicU64 = AtomicU64::new(0);
static PRECREATE_DROPPED_STALE: AtomicU64 = AtomicU64::new(0);

fn note_picture_format(format: i32) {
    if format == 0 {
        return;
    }
    let mut state = held(&PRECREATE);
    state.last_picture_format = Some(format);
}

fn last_picture_format() -> Option<i32> {
    held(&PRECREATE).last_picture_format
}

fn set_precreate_active(active: Option<Made>) {
    held(&PRECREATE).active_for = active.filter(|m| m.generator == Generator::Dlss);
}

fn take_precreated(wanted: Made) -> Option<Arc<Feature>> {
    held(&PRECREATE).take_ready(wanted)
}

fn clear_precreated() {
    held(&PRECREATE).clear();
}

enum PrecreateStatus {
    Ready(Arc<Feature>),
    InFlight,
    Unavailable,
}

fn poll_or_start_precreate(wanted: Made) -> PrecreateStatus {
    if let Some(f) = take_precreated(wanted) {
        return PrecreateStatus::Ready(f);
    }
    if request_precreate(wanted) {
        return PrecreateStatus::InFlight;
    }
    let state = held(&PRECREATE);
    if state.inflight == Some(wanted) {
        PrecreateStatus::InFlight
    } else if state.ready.as_ref().is_some_and(|f| f.made_for == wanted) {
        drop(state);
        take_precreated(wanted).map_or(PrecreateStatus::Unavailable, PrecreateStatus::Ready)
    } else {
        PrecreateStatus::Unavailable
    }
}

fn precreate_should_log_skip(skipped: u64) -> bool {
    skipped == 1 || skipped.is_multiple_of(256)
}

fn request_precreate(wanted: Made) -> bool {
    if wanted.generator != Generator::Dlss {
        return false;
    }
    // Check cached state before querying DXGI video-memory info every frame.
    {
        let state = held(&PRECREATE);
        if state.active_for == Some(wanted)
            || state.inflight.is_some()
            || state.ready.as_ref().is_some_and(|f| f.made_for == wanted)
            || state.failed_for == Some(wanted)
        {
            return false;
        }
    }
    let own_mb = crate::vendor::own_mb();
    let fig = crate::cardmem::figures();
    if !precreate_headroom_ok(own_mb, fig.map(|f| (f.budget, f.used))) {
        let skipped = PRECREATE_SKIPPED_LOW_VRAM.fetch_add(1, Relaxed) + 1;
        if precreate_should_log_skip(skipped) {
            tracing::info!(
                own_mb,
                budget_mb = fig.map_or(0, |f| f.budget >> 20),
                used_mb = fig.map_or(0, |f| f.used >> 20),
                dlssfg_precreate_skipped_low_vram = skipped,
                "DLSS frame generation: skipped async pre-create due to low DXGI VRAM headroom (rate-limited)"
            );
        }
        return false;
    }
    if !held(&PRECREATE).begin(wanted) {
        return false;
    }
    let spawned = std::thread::Builder::new()
        .name("larp-dlssfg-precreate".into())
        .spawn(move || precreate_worker(wanted));
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "DLSS frame generation: could not spawn async pre-create worker");
        held(&PRECREATE).finish(wanted, None);
        return false;
    }
    true
}

fn precreate_worker(wanted: Made) {
    let started = Instant::now();
    let built = (|| -> Option<Arc<Feature>> {
        let host = crate::host::host()?;
        let _ = crate::dlss::fg_ngx()?;
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Priority: 0,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: plain D3D12 object creation on the live host device; command list
        // is executed and waited on before publishing the initialized NGX feature.
        unsafe {
            let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&qdesc).ok()?;
            let allocator: ID3D12CommandAllocator =
                host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .ok()?;
            let feature = make_ngx(&list, wanted.picture, wanted.render);
            let close_ok = list.Close().is_ok();
            let Some(ngx) = feature.filter(|_| close_ok) else {
                return None;
            };
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let cmd_list: windows::Win32::Graphics::Direct3D12::ID3D12CommandList = list.cast().ok()?;
            queue.ExecuteCommandLists(&[Some(cmd_list)]);
            if queue.Signal(&fence, 1).is_err() {
                return None;
            }
            let event = windows::Win32::System::Threading::CreateEventW(None, false, false, PCWSTR::null()).ok()?;
            let wait_res = if fence.GetCompletedValue() < 1 {
                if fence.SetEventOnCompletion(1, event).is_ok() {
                    let _ = windows::Win32::System::Threading::WaitForSingleObject(event, 15_000);
                }
                fence.GetCompletedValue()
            } else {
                fence.GetCompletedValue()
            };
            let _ = windows::Win32::Foundation::CloseHandle(event);
            if fence_device_removed(wait_res) || wait_res < 1 {
                tracing::warn!(
                    completed = format_args!("{wait_res:#x}"),
                    "DLSS frame generation: async pre-create init fence did not complete cleanly"
                );
                return None;
            }
            FEATURES[Generator::Dlss.index()].fetch_add(1, Relaxed);
            tracing::info!(
                picture = format_args!("{}x{} format {}", wanted.picture.0, wanted.picture.1, wanted.picture.2),
                render = format_args!("{}x{}", wanted.render[0], wanted.render[1]),
                ms = started.elapsed().as_millis() as u64,
                "DLSS frame generation: pre-created asynchronously"
            );
            Some(Arc::new(Feature { of: Of::Ngx(ngx), made_for: wanted }))
        }
    })();
    let still_wanted = asked() != 0 && dlss_chosen();
    if held(&PRECREATE).finish_checked(wanted, built, still_wanted) {
        let dropped = PRECREATE_DROPPED_STALE.fetch_add(1, Relaxed) + 1;
        tracing::info!(
            dlssfg_precreate_dropped_stale = dropped,
            "DLSS frame generation: dropped finished async pre-create because FG was turned off mid-flight"
        );
    }
}

#[derive(Clone, Copy)]
struct FrameReset(bool);

impl FrameReset {
    fn ngx_value(self, index: u32) -> u32 {
        u32::from(self.0 && index == 1)
    }
}

fn frame_reset(generator: Generator, history: &mut DlssHistory, now: Instant, anew: bool) -> FrameReset {
    FrameReset(if generator == Generator::Dlss {
        history.needs_reset(now, anew)
    } else {
        *history = DlssHistory::default();
        anew
    })
}

/// Tracks native DLSS frame intervals separately from pacing, capping the
/// learned reset threshold at 500 ms so a slow cadence never masks long pauses
/// (`02-larpcity #375`, GPL-3.0-or-later).
#[derive(Clone, Copy, Default)]
struct DlssHistory {
    previous: Option<Instant>,
    usual: Duration,
    slow: Option<Duration>,
    slow_streak: u8,
}

impl DlssHistory {
    fn needs_reset(&mut self, now: Instant, anew: bool) -> bool {
        const FLOOR: Duration = Duration::from_millis(100);
        const MAX_CADENCE: Duration = Duration::from_millis(500);
        const GAP_INTERVALS: u32 = 3;
        const EMA_WEIGHT: u32 = 8;
        const SLOW_REBASE_STREAK: u8 = 3;

        let previous = self.previous.replace(now);
        let Some(last) = previous.filter(|_| !anew) else {
            self.usual = Duration::ZERO;
            self.slow = None;
            self.slow_streak = 0;
            return true;
        };
        let elapsed = now.saturating_duration_since(last);
        let limit = FLOOR.max(self.usual.saturating_mul(GAP_INTERVALS)).min(MAX_CADENCE);
        if elapsed > limit {
            if elapsed <= MAX_CADENCE {
                let consistent = self.slow.is_some_and(|anchor| {
                    elapsed <= anchor.saturating_mul(2) && anchor <= elapsed.saturating_mul(2)
                });
                if consistent {
                    self.slow_streak = self.slow_streak.saturating_add(1);
                    if self.slow_streak >= SLOW_REBASE_STREAK {
                        self.usual = elapsed;
                        self.slow = None;
                        self.slow_streak = 0;
                        return false;
                    }
                } else {
                    self.slow = Some(elapsed);
                    self.slow_streak = 1;
                }
            } else {
                self.slow = None;
                self.slow_streak = 0;
            }
            return true;
        }
        self.slow = None;
        self.slow_streak = 0;
        if !elapsed.is_zero() {
            self.usual = if self.usual.is_zero() {
                elapsed
            } else {
                self.usual.saturating_mul(EMA_WEIGHT - 1).saturating_add(elapsed) / EMA_WEIGHT
            };
        }
        false
    }
}

fn pause_idle() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_FG_PAUSE_IDLE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Draw-count hysteresis preventing transient low-draw spikes or open-map
/// frames (~150-210 draws) from flapping FG on and off (`09-darner b1ab1f74`).
#[derive(Clone, Copy, Debug)]
struct WorldDrawHysteresis {
    is_world: bool,
    other: u32,
}

impl WorldDrawHysteresis {
    /// Menus and loading screens typically stay below 200 draws per frame.
    const MIN_DRAWS: u64 = 200;
    /// Require 30 consecutive opposing frames before flipping state.
    const FRAMES: u32 = 30;

    const fn new(is_world: bool) -> Self {
        Self { is_world, other: 0 }
    }

    fn observe(&mut self, draws: u64) -> bool {
        if (draws >= Self::MIN_DRAWS) == self.is_world {
            self.other = 0;
        } else {
            self.other = self.other.saturating_add(1);
            if self.other >= Self::FRAMES {
                self.is_world = !self.is_world;
                self.other = 0;
            }
        }
        self.is_world
    }
}

fn idle_step(paused: bool, frames: u32, has_inputs: bool, most: u32) -> (u32, bool) {
    if has_inputs {
        return (0, false);
    }
    let frames = frames.saturating_add(1);
    (frames, paused || frames >= most)
}

fn idle_pause_step(
    idle_frames: u32,
    world: &mut WorldDrawHysteresis,
    has_inputs: bool,
    draws: u64,
    most_idle: u32,
) -> (u32, bool) {
    let is_world = world.observe(draws);
    // Feed only the no-input streak back into `idle_step` so a draw-triggered
    // pause never makes a single missing-input frame latch prematurely.
    let (frames, no_input_paused) =
        idle_step(idle_frames >= most_idle, idle_frames, has_inputs, most_idle);
    (frames, no_input_paused || !is_world)
}

fn idle(p: &mut Presenting, each: u32, has_inputs: bool, draws: u64) -> bool {
    if !pause_idle() {
        return false;
    }
    let was = PAUSED_EACH.load(Relaxed) != 0;
    let (frames, paused) = idle_pause_step(
        p.idle_frames,
        &mut p.world_draws,
        has_inputs,
        draws,
        IDLE_FRAMES,
    );
    p.idle_frames = frames;
    if paused == was {
        return paused;
    }
    if paused {
        PAUSED_EACH.store(each, Relaxed);
        GENERATED_EACH.store(0, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                "frame generation: paused while frames arrive without inputs or low draws (map/pause screen); resumes after steady world frames (LARP_FG_PAUSE_IDLE=0 disables)"
            );
        }
    } else {
        PAUSED_EACH.store(0, Relaxed);
        GENERATED_EACH.store(each, Relaxed);
        p.anew = true;
        p.earlier = None;
        p.earlier_gen = None;
    }
    paused
}

fn platform_retry() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_FG_PLATFORM_RETRY")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

fn remakes_after(platform_error: bool, remade: bool, on: bool) -> bool {
    on && platform_error && !remade
}

fn surplus_copies<K: PartialEq>(slots: &[(bool, K)], pressure: bool) -> Vec<usize> {
    let current = slots.iter().find(|(idle, _)| !idle).map(|(_, shape)| shape);
    let mut kept = 0;
    let mut surplus = Vec::new();
    for (index, (idle, shape)) in slots.iter().enumerate() {
        if !idle {
            continue;
        }
        if current.is_some_and(|c| c != shape) || (pressure && kept >= KEEP_IDLE_COPIES) {
            surplus.push(index);
        } else {
            kept += 1;
        }
    }
    surplus
}

/// `W22C-8` (`02-larpcity #1336` + `#1357`): restricts early off-lock retirement
/// drain under VRAM pressure to a pure-MVFG presenter (never SDK/proxy/Streamline).
#[inline]
fn mvfg_retirement_only(previous: bool, generator: Generator, proxy: bool, streamline: bool) -> bool {
    previous && generator == Generator::Mvfg && !proxy && !streamline
}

#[inline]
fn aside_retirement_pressure(figures: Option<crate::cardmem::Figures>) -> bool {
    figures.is_some_and(|f| f.budget != 0 && f.used > f.target())
}

/// Drains the completed prefix of monotonically-ordered `(fence_value, T)`
/// retirement entries when VRAM is over target and the device is alive.
fn take_aside_retired<T>(
    retiring: &mut Vec<(u64, T)>,
    eligible: bool,
    pressure: impl FnOnce() -> bool,
    completed: impl FnOnce() -> u64,
) -> Vec<(u64, T)> {
    if !eligible || retiring.is_empty() || !pressure() {
        return Vec::new();
    }
    let finished = completed();
    if fence_device_removed(finished) {
        return Vec::new();
    }
    let n = retiring.partition_point(|(value, _)| *value <= finished);
    if n == retiring.len() {
        std::mem::take(retiring)
    } else {
        retiring.drain(..n).collect()
    }
}

/// Releases completed MVFG retirements and parked MVFG card copies while under
/// VRAM pressure (`W22C-8`, `02-larpcity #1336` / `#1357`), dropping handles
/// strictly outside `PRESENTING`.
fn trim_parked_mvfg_under_pressure() {
    if !aside_retirement_pressure(crate::cardmem::cached_figures()) {
        return;
    }
    let retired: Vec<Box<dyn std::any::Any + Send>> = {
        let mut guard = match PRESENTING.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::WouldBlock) => return,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        };
        let Some(p) = guard.as_mut() else {
            return;
        };
        let is_mvfg = matches!(p.feature.as_deref().map(|f| &f.of), Some(Of::Mvfg(_)));
        let eligible = mvfg_retirement_only(
            is_mvfg,
            Generator::Mvfg,
            crate::xefg::presents(),
            skodar_asked(),
        );
        if !eligible {
            return;
        }
        let fence = p.fence.clone();
        take_aside_retired(
            &mut p.retiring,
            true,
            || true,
            // SAFETY: our fence; `u64::MAX` handled by `take_aside_retired`.
            || unsafe { fence.GetCompletedValue() },
        )
        .into_iter()
        .map(|(_, item)| item)
        .collect()
    };
    if !retired.is_empty() {
        tracing::debug!(
            released = retired.len(),
            "frame generation: retired completed parked MVFG resources under VRAM pressure"
        );
        drop(retired);
    }
}

fn trim_running_copies() {
    trim_parked_mvfg_under_pressure();
    let pressure = crate::cardmem::over_target();
    let detached = {
        let mut pool = match COPIES.try_lock() {
            Ok(pool) => pool,
            Err(std::sync::TryLockError::WouldBlock) => return,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        };
        if pool.sets.is_empty() {
            return;
        }
        let detached_now: Vec<Arc<InputCopies>> = if pool.sets.len() <= 8 {
            let mut slots = [(false, pool.sets[0].made_for); 8];
            let count = pool.sets.len();
            for (i, pair) in pool.sets.iter().enumerate() {
                slots[i] = (Arc::strong_count(pair) == 1, pair.made_for);
            }
            let current = slots[..count].iter().find(|(idle, _)| !idle).map(|(_, shape)| *shape);
            let mut kept = 0usize;
            let mut drop_idx = [0usize; 8];
            let mut drop_len = 0usize;
            for (index, (idle, shape)) in slots[..count].iter().enumerate() {
                if !idle {
                    continue;
                }
                if current.is_some_and(|c| c != *shape) || (pressure && kept >= KEEP_IDLE_COPIES) {
                    drop_idx[drop_len] = index;
                    drop_len += 1;
                } else {
                    kept += 1;
                }
            }
            if drop_len == 0 {
                return;
            }
            let mut v = Vec::with_capacity(drop_len);
            for &index in drop_idx[..drop_len].iter().rev() {
                v.push(pool.sets.swap_remove(index));
            }
            v
        } else {
            let slots: Vec<_> = pool.sets.iter().map(|pair| (Arc::strong_count(pair) == 1, pair.made_for)).collect();
            let surplus = surplus_copies(&slots, pressure);
            if surplus.is_empty() {
                return;
            }
            surplus.into_iter().rev().map(|index| pool.sets.swap_remove(index)).collect()
        };
        detached_now
    };
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(
            released = detached.len(),
            pressure,
            "frame generation: stale/surplus idle input copies released while running (said once)"
        );
    }
    drop(detached);
}

/// What one of NGX's evaluations is told, besides its index.
struct Evaluation<'a> {
    feature: &'a NgxFeature,
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    clip_to_earlier: [[f32; 4]; 4],
    earlier_to_clip: [[f32; 4]; 4],
    reset: FrameReset,
    count: u32,
    frame_id: u64,
    /// The colour without the interface (`crate::hudless`), read as
    /// `DLSSG.HUDLess`; none: the input stays empty.
    hudless: Option<&'a ID3D12Resource>,
    /// Optional bidirectional distortion field (`W15C-6`, `09-darner`).
    distortion_field: Option<&'a ID3D12Resource>,
}

/// Checks whether a captured hudless texture matches the kept picture's size
/// and format so NGX / FSR / MVFG do not reject mismatched inputs.
fn hudless_fit<'a>(hudless: Option<&'a ID3D12Resource>, kept: &ID3D12Resource) -> Option<&'a ID3D12Resource> {
    hudless.filter(|h| {
        // SAFETY: both are live D3D12 resources for this call.
        let (a, b) = unsafe { (h.GetDesc(), kept.GetDesc()) };
        (a.Width, a.Height, a.Format) == (b.Width, b.Height, b.Format)
    })
}

fn pixel_mv_scale(pixels: [f32; 2]) -> [f32; 2] {
    pixels.map(|scale| if scale == 0.0 || !scale.is_finite() { 1.0 } else { scale })
}

/// FFX multiplies stored motion vectors into pixels. Both DLSS-G APIs
/// (`nvsdk_ngx_params_dlssg.h` and `sl_consts.h`) expect displacement normalized
/// by the active motion-vector subrect (`50-larp-nerr c0b6d5c`).
fn normalized_mv_scale(pixels: [f32; 2], extent: [u32; 2]) -> [f32; 2] {
    let px = pixel_mv_scale(pixels);
    std::array::from_fn(|i| px[i] / extent[i].max(1) as f32)
}

fn parse_dlssg_pixel_units(value: Option<&str>) -> bool {
    value
        .map(str::trim)
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Opt-in RTX 40/50 A/B switch (`NS3-8.1`, `126-suspect 40c028a`): when
/// `LARP_DLSSG_PIXEL_UNITS=1`, direct NGX DLSS-G receives render-pixel jitter
/// and unnormalized pixel motion-vector scale; Streamline (`slfg.rs`) stays
/// normalized regardless.
fn dlssg_pixel_units() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_dlssg_pixel_units(std::env::var("LARP_DLSSG_PIXEL_UNITS").ok().as_deref());
        tracing::info!(
            on,
            "DLSS frame generation (direct NGX): motion/jitter units {} (LARP_DLSSG_PIXEL_UNITS=1 A/B pixel units; Streamline stays normalized)",
            if on { "pixel-space" } else { "normalized MvecScale + clip-space jitter" }
        );
        on
    })
}

/// Direct-NGX motion/jitter parameters. Default (`pixel_units = false`) keeps
/// `50-larp-nerr c0b6d5c` (clip-space jitter + subrect-normalized `MvecScale`);
/// `pixel_units = true` selects the `126-suspect 40c028a` pixel-space candidate
/// for RTX 40/50 `visual-guard` A/B without touching Streamline (`slfg.rs`).
fn ngx_motion_params(
    vectors_scale: [f32; 2],
    vectors_size: [u32; 2],
    render: [u32; 2],
    jitter: [f32; 2],
    pixel_units: bool,
) -> [(&'static std::ffi::CStr, f32); 4] {
    let (jx, jy, mvec) = if pixel_units {
        (jitter[0], jitter[1], pixel_mv_scale(vectors_scale))
    } else {
        let width = render[0].max(1) as f32;
        let height = render[1].max(1) as f32;
        (
            2.0 * jitter[0] / width,
            -2.0 * jitter[1] / height,
            normalized_mv_scale(vectors_scale, vectors_size),
        )
    };
    [
        (c"DLSSG.JitterOffsetX", jx),
        (c"DLSSG.JitterOffsetY", jy),
        (c"DLSSG.MvecScaleX", mvec[0]),
        (c"DLSSG.MvecScaleY", mvec[1]),
    ]
}

/// Evaluates NGX's generated frame `index` (from 1) on `list`; the result
/// code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation, index: u32) -> u32 {
    let Some(ngx) = crate::dlss::fg_ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params, layout: ngx.layout };
    let (inputs, view) = (e.inputs, e.view);
    let to_clip = single(&view.to_clip);
    let from_clip = single(&view.from_clip);
    let identity = single(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let [right, up, forward, at] = view.axes();
    let picture = [e.pictures.made_for.0, e.pictures.made_for.1];
    let hudless_size = if e.hudless.is_some() { picture } else { [0, 0] };
    let _held = crate::dlss::lock();
    map.set_resource(c"DLSSG.Backbuffer", e.pictures.kept.as_raw());
    map.set_resource(c"DLSSG.MVecs", inputs.copies.vectors.as_raw());
    map.set_resource(c"DLSSG.Depth", inputs.copies.depth.as_raw());
    map.set_resource(
        c"DLSSG.HUDLess",
        e.hudless.map_or(std::ptr::null_mut(), |t| t.as_raw() as *mut c_void),
    );
    map.set_resource(c"DLSSG.UI", std::ptr::null_mut());
    map.set_resource(c"DLSSG.UIAlpha", std::ptr::null_mut());
    map.set_resource(
        c"DLSSG.BidirectionalDistortionField",
        e.distortion_field.map_or(std::ptr::null_mut(), |t| t.as_raw() as *mut c_void),
    );
    map.set_resource(c"DLSSG.OutputInterpolated", e.pictures.generated[index as usize - 1].as_raw());
    map.set_resource(c"DLSSG.OutputReal", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputDisableInterpolation", std::ptr::null_mut());
    map.set_u32(c"DLSSG.MultiFrameCount", e.count);
    map.set_u32(c"DLSSG.MultiFrameIndex", index);
    map.set_u64(c"DLSSG.BackbufferFrameID", e.frame_id);
    map.set_pointer(c"DLSSG.CameraViewToClip", to_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToCameraView", from_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToLensClip", identity.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToPrevClip", e.clip_to_earlier.as_ptr().cast());
    map.set_pointer(c"DLSSG.PrevClipToClip", e.earlier_to_clip.as_ptr().cast());
    for (name, value) in ngx_motion_params(
        inputs.vectors_scale,
        inputs.vectors_size,
        inputs.render,
        inputs.jitter,
        dlssg_pixel_units(),
    ) {
        map.set_f32(name, value);
    }
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, v) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], at),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], forward),
    ] {
        for (name, value) in names.into_iter().zip(v) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", view.near);
    map.set_f32(c"DLSSG.CameraFar", view.far);
    map.set_f32(c"DLSSG.CameraFOV", view.fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", view.aspect);
    let color_hdr = e.pictures.made_for.2 == DXGI_FORMAT_R16G16B16A16_FLOAT.0
        || (e.pictures.made_for.2 == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R10G10B10A2_UNORM.0
            && crate::hdr::hdr_pq_active());
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(color_hdr));
    map.set_u32(c"DLSSG.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    map.set_u32(c"DLSSG.Reset", e.reset.ngx_value(index));
    map.set_u32(c"DLSSG.AutomodeOverrideReset", 0);
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_f32(c"DLSSG.MvecInvalidValue", f32::MAX);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(inputs.vectors_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
    map.set_u32(c"DLSSG.BidirectionalDistortionFieldLowPrecision.IsLowPrecision", 0);
    map.set_f32(c"DLSSG.BidirectionalDistortionFieldLowPrecision.Bias", 0.0);
    map.set_f32(c"DLSSG.BidirectionalDistortionFieldLowPrecision.Scale", 0.0);
    map.set_f32(c"DLSSG.MinRelativeLinearDepthObjectSeparation", 40.0);
    for (base, size, used) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY"], [c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], inputs.vectors_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY"], [c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], inputs.render),
        ([c"DLSSG.HUDLessSubrectBaseX", c"DLSSG.HUDLessSubrectBaseY"], [c"DLSSG.HUDLessSubrectWidth", c"DLSSG.HUDLessSubrectHeight"], hudless_size),
        ([c"DLSSG.UISubrectBaseX", c"DLSSG.UISubrectBaseY"], [c"DLSSG.UISubrectWidth", c"DLSSG.UISubrectHeight"], [0, 0]),
        ([c"DLSSG.UIAlphaSubrectBaseX", c"DLSSG.UIAlphaSubrectBaseY"], [c"DLSSG.UIAlphaSubrectWidth", c"DLSSG.UIAlphaSubrectHeight"], [0, 0]),
        ([c"DLSSG.BidirectionalDistortionFieldSubrectBaseX", c"DLSSG.BidirectionalDistortionFieldSubrectBaseY"], [c"DLSSG.BidirectionalDistortionFieldSubrectWidth", c"DLSSG.BidirectionalDistortionFieldSubrectHeight"], [0, 0]),
        ([c"DLSSG.InputBackbufferSubrectBaseX", c"DLSSG.InputBackbufferSubrectBaseY"], [c"DLSSG.InputBackbufferSubrectWidth", c"DLSSG.InputBackbufferSubrectHeight"], picture),
        ([c"DLSSG.OutputInterpolatedSubrectBaseX", c"DLSSG.OutputInterpolatedSubrectBaseY"], [c"DLSSG.OutputInterpolatedSubrectWidth", c"DLSSG.OutputInterpolatedSubrectHeight"], picture),
        ([c"DLSSG.OutputRealSubrectBaseX", c"DLSSG.OutputRealSubrectBaseY"], [c"DLSSG.OutputRealSubrectWidth", c"DLSSG.OutputRealSubrectHeight"], [0, 0]),
    ] {
        map.set_u32(base[0], 0);
        map.set_u32(base[1], 0);
        map.set_u32(size[0], used[0]);
        map.set_u32(size[1], used[1]);
    }
    // SAFETY: an open list of ours, a live feature and its map; the
    // matrices the map points to live until the call returns.
    let result = unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) };
    if !succeeded(result) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            let depth_key = inputs.copies.made_for[0];
            let vectors_key = inputs.copies.made_for[1];
            tracing::warn!(
                result = format_args!("{result:#x}"),
                picture = format_args!("{}x{} fmt {}", picture[0], picture[1], e.pictures.made_for.2),
                depth = format_args!("{}x{} fmt {} sub {}x{}", depth_key.0, depth_key.1, depth_key.2, inputs.render[0], inputs.render[1]),
                vectors = format_args!("{}x{} fmt {} sub {}x{}", vectors_key.0, vectors_key.1, vectors_key.2, inputs.vectors_size[0], inputs.vectors_size[1]),
                hudless = e.hudless.is_some(),
                frame_id = e.frame_id,
                count = e.count,
                index,
                reset = e.reset.0,
                "DLSS frame generation: NGX evaluate parameters on first failure"
            );
        }
    }
    result
}

/// A plane the title lays over its picture (a title texture's host copy),
/// the format it is read in, its UI flags, and the caller's already-queried
/// `D3D12_RESOURCE_DESC` so [`present_with_descs`] avoids repeating `GetDesc()`
/// on every present (`50-larp-nerr 4cc382fd`).
pub(crate) type OverWithDesc<'a> =
    (&'a crate::resource::HostTexture, DXGI_FORMAT, crate::planes::UiFlags, D3D12_RESOURCE_DESC);

fn plane_copy_desc(mut desc: D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC {
    desc.Alignment = 0;
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    desc
}

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
fn give_up(generator: Generator, why: std::fmt::Arguments) {
    if GAVE_UP[generator.index()].set(why.to_string()).is_ok() {
        let after = if ASKED_GENERATOR.load(Relaxed) == 0 {
            "the other generator takes over where it can"
        } else {
            "the title's frames are presented as they are"
        };
        tracing::error!("{} frame generation is off for the rest of the run: {why}; {after}", generator.name());
    }
}

/// Inputs gathered so far are let go: no present takes them, and the input-copy
/// generation advances so even same-size replacement upscaler contexts reset FG
/// history (`50-larp-nerr 0e8c2d3`).
pub(crate) fn forget_inputs() {
    crate::fsrfg::bump_lifecycle_gen();
    held(&PENDING).clear();
    PENDING_ANY.store(false, Relaxed);
    *held(&SUBMITTED) = None;
    *held(&SL_EARLIER) = None;
    {
        let mut copies = held(&COPIES);
        copies.sets.clear();
        copies.next = 0;
        copies.generation = copies.generation.wrapping_add(1).max(1);
    }
}

/// Whether larp's own NGX/FSR frame-generation path can take over if Streamline
/// stalls/gives up (`26-mandy 8c0474df7` / `2d66bb665`).
pub(crate) fn takes_over() -> bool {
    can(Generator::Dlss) || can(Generator::Fsr)
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's. Drains outside [`PRESENTING`] on disable/re-enable and
/// preserves undrained resources until their fence actually completes.
fn switch(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> Option<MutexGuard<'static, Option<Presenting>>> {
    let paused_before = PAUSED_EACH.load(Relaxed) != 0;
    let current = match PAUSED_EACH.load(Relaxed) {
        0 => generated_each(),
        held => held,
    };
    if wanted == 0 || current == 0 {
        if current != 0 {
            disable_midframe();
        }
        let drained = take_drained(&PRESENTING, |p| {
            if current != 0 {
                p.catch_up(host);
            }
            p.wait()
        });
        if current != 0 {
            forget_inputs();
            disable_midframe();
            PAUSED_EACH.store(0, Relaxed);
            GENERATED_EACH.store(0, Relaxed);
            RUNNING.store(0, Relaxed);
            tracing::info!("frame generation: off; the title's frames are presented as they are");
        }
        match drained {
            Ok(_) => DRAIN_PENDING.store(false, Release),
            Err(()) => {
                DRAIN_PENDING.store(true, Release);
                return None;
            }
        }
        if wanted == 0 {
            let next = (asked() != 0 && paused_before).then_some(generator);
            if should_release_off_resources(next, crate::vendor::own_mb()) {
                clear_precreated();
                *held(&SKODAR_HUDLESS) = None;
                if !crate::slfg::live() {
                    *held(&SL_HUDLESS_SCRATCH) = None;
                }
            }
            return None;
        }
    }
    let mut presenting = held(&PRESENTING);
    if wanted == current && running() == Some(generator) {
        return Some(presenting);
    }
    match presenting.as_mut() {
        Some(p) => {
            p.anew = true;
            p.earlier = None;
            p.earlier_gen = None;
            p.failures = 0;
            disable_midframe();
            p.mid.reset_for_mode_switch();
        }
        None => {
            // Of frames before it was on, and maybe of one long before.
            forget_inputs();
            disable_midframe();
            let Some(made) = Presenting::new(host, swap_chain, window) else {
                give_up(generator, format_args!("no fence"));
                return None;
            };
            *presenting = Some(made);
            static PACER: Once = Once::new();
            PACER.call_once(|| {
                let _ = std::thread::Builder::new().name("larp-frame-pacer".into()).spawn(pacer);
            });
        }
    }
    GENERATED_EACH.store(wanted, Relaxed);
    RUNNING.store(generator.index() as u32 + 1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    Some(presenting)
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it (carrying pre-queried [`OverWithDesc`] plane
/// descriptors so `Host::present` avoids a redundant `GetDesc()` per overlay
/// plane), in a window of `window`; `format` is the swap chain's, which fits
/// `shown`. True: its picture is shown by us, after the frames generated before
/// it. False: the caller presents it as it always did (`plain`: it has to, the
/// frame is read back at once), and nothing of ours waits to be shown.
#[allow(clippy::too_many_arguments)]
pub(crate) fn present_with_descs(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[OverWithDesc],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
    reflex: &mut Presentation<'_>,
    pre_hudless: Option<Option<&ID3D12Resource>>,
) -> bool {
    let hudless = match pre_hudless {
        Some(h) => h.cloned(),
        None => crate::hudless::presented_plane0(&shown.texture, !over.is_empty()),
    };
    if crate::xefg::presents() {
        return false;
    }
    note_picture_format(format.0);
    let target = wanted();
    // Skodar: Streamline's swap chain makes, shows and paces the frames at the caller's present.
    if target.0 == Generator::Skodar {
        return present_skodar(
            host,
            swap_chain,
            shown,
            over,
            hudless.as_ref(),
            window,
            format,
            plain,
            target.1,
            reflex,
        );
    }
    release_stopped_skodar_side();
    if target.1 == 0 && !armed() && !DRAIN_PENDING.load(Acquire) {
        // Off, and nothing of ours is left.
        return false;
    }
    trim_running_copies();
    let _zone = larp_tracy::zone!("frame generation: present");
    let Some(mut presenting) = switch(host, swap_chain, (window, format), target) else {
        return false;
    };
    let (generator, each) = target;
    let Some(p) = presenting.as_mut() else {
        disable_midframe();
        return false;
    };
    if p.swap_chain != *swap_chain {
        p.swap_chain = swap_chain.clone();
        p.blank = blank_of(swap_chain);
    }
    // What still waits is shown in the window as it was when it was made.
    let late = p.catch_up(host);
    let resize_action = crate::fsrfg::apply_resize(p.window.0, p.window.1, window, format);
    if resize_action == crate::fsrfg::ResizeAction::RecreateDeferred {
        p.anew = true;
        p.earlier = None;
        p.earlier_gen = None;
    }
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let now = Instant::now();
    if let Some(last) = p.last.replace(now) {
        p.step = now.duration_since(last);
        p.interval = smooth_step(p.interval, p.step);
    }
    let draws = p.take_frame_draws();
    let inputs = held(&SUBMITTED).take();
    // Why this frame is presented as it is, if it is.
    let aside = |p: &mut Presenting, counter: &AtomicU64| {
        disable_midframe();
        counter.fetch_add(1, Relaxed);
        crate::mvfg::skipped(&mut p.anew, &mut p.earlier);
        p.earlier_gen = None;
        false
    };
    // V7-A6 (#30) + W14A-12: do NOT gate DLSS-FG on `overlay::shown()` because `shown()`
    // includes F9 perf overlay (`Place::Corner`) and top status toasts (`Place::Top`).
    // Pause strictly when the F10 settings menu (`Place::Middle`) is open.
    if plain || crate::overlay::menu_shown() {
        return aside(p, &STEPPED_ASIDE);
    }
    // `WL-A17` (`[CLEAN-ROOM]`): keep FSR/Ditto/MVFG presenters (`PRESENTING`, FFX/MVFG
    // contexts, pictures, and pacer thread) alive across transient pacer-guard pauses.
    if pacer_guard_pauses_frame(
        generator,
        each,
        crate::framecap::effective_cap_fps(),
        PACER_GUARD_PAUSED.load(Acquire),
    ) {
        let kept = FG_PACER_PAUSE_KEPT.fetch_add(1, Relaxed) + 1;
        if kept == 1 || kept.is_multiple_of(300) {
            tracing::info!(
                fg_pacer_pause_kept = kept,
                generator = generator.name(),
                "frame generation: kept presenter alive across transient pacer-guard pause (WL-A17)"
            );
        }
        return aside(p, &STEPPED_ASIDE);
    }
    let Some(inputs) = inputs else {
        let _ = idle(p, each, false, draws);
        return aside(p, &NO_INPUTS);
    };
    if idle(p, each, true, draws) {
        return aside(p, &STEPPED_ASIDE);
    }
    // Measured on every frame with inputs, also one that steps aside below.
    let gap = inputs_gap();
    if generator == Generator::Mvfg && !input_sizes_fit(inputs.render, inputs.vectors_size, inputs.copies.made_for) {
        return aside(p, &NO_INPUTS);
    }
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        return aside(p, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        generator,
        picture,
        render: generator.input_size(inputs.render, inputs.vectors_size),
        flags: match generator {
            Generator::Dlss | Generator::Mvfg | Generator::Skodar => 0,
            Generator::Fsr | Generator::Ditto => {
                crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format)
            }
        },
    };
    if p.refused == Some(wanted) {
        return aside(p, failed);
    }
    let Some(pictures) = p.pictures_for(size, format, each as usize, over) else {
        give_up(generator, format_args!("no textures for the generated frames"));
        return aside(p, failed);
    };
    let anew = crate::mvfg::starts_anew(p.anew, inputs.reset, p.earlier.is_some())
        || p.earlier_gen != Some(inputs.generation)
        || (generator != Generator::Dlss && gap);
    let mut dlss_history = p.dlss_history;
    let decision = frame_reset(generator, &mut dlss_history, now, anew);
    let reset = decision.0;
    let earlier = p.earlier.unwrap_or(view);
    // FSR, DittoSR, and MVFG treat `render` as `max_render`, so dynamic-res
    // steps below the created ceiling reuse the existing context without
    // destroying and recreating it.
    let feature_fits = |f: &Feature| match wanted.generator {
        Generator::Dlss | Generator::Skodar => f.made_for == wanted,
        Generator::Fsr | Generator::Ditto | Generator::Mvfg => {
            f.made_for.generator == wanted.generator
                && f.made_for.picture == wanted.picture
                && f.made_for.flags == wanted.flags
                && wanted.render[0] <= f.made_for.render[0]
                && wanted.render[1] <= f.made_for.render[1]
        }
    };
    let mut feature = p.feature.clone().filter(|f| feature_fits(f));
    if feature.is_none()
        && wanted.generator == Generator::Dlss
        && p.feature.is_none()
    {
        match poll_or_start_precreate(wanted) {
            PrecreateStatus::Ready(pre) => {
                set_precreate_active(Some(pre.made_for));
                p.feature = Some(pre.clone());
                feature = Some(pre);
            }
            PrecreateStatus::InFlight => {
                PRECREATE_WAITS.fetch_add(1, Relaxed);
                return aside(p, &STEPPED_ASIDE);
            }
            PrecreateStatus::Unavailable => {}
        }
    }
    if feature.is_none() && p.feature.is_some() {
        // Reclaim completed retiring work and drop the replaced FG context
        // before allocating its replacement so old and new contexts do not
        // overlap in VRAM. FFX contexts defer destruction +2 frames so no
        // in-flight GPU work references a freed handle (`#33`).
        // SAFETY: our fence; never reclaim retiring objects or drop the
        // replaced FG context on `u64::MAX` device loss.
        let finished = unsafe { p.fence.GetCompletedValue() };
        if !fence_device_removed(finished) {
            p.retiring.retain(|(value, _)| *value > finished);
            if let Some(old) = p.feature.take() {
                set_precreate_active(None);
                retire_feature(p, old, true);
            }
        }
    }
    // Create FSR/DittoSR contexts off-lock so `pacer()` keeps pacing frames
    // across `preflight_device` + `api.create`, gated by `lifecycle_gen`.
    let offlock_fsr_made = if feature.is_none()
        && p.feature.is_none()
        && matches!(generator, Generator::Fsr | Generator::Ditto)
    {
        let create_gen = crate::fsrfg::lifecycle_gen();
        drop(presenting);
        let created = make_fsr_feature(wanted).map(Arc::new);
        presenting = held(&PRESENTING);
        let Some(p_after) = presenting.as_mut() else {
            return false;
        };
        let slot_matches = p_after.feature.is_none()
            && p_after.refused != Some(wanted)
            && p_after.window == (window, format)
            && p_after
                .pictures
                .as_ref()
                .is_some_and(|pic| pic.made_for == picture && pic.generated.len() == each as usize);
        if !crate::fsrfg::can_commit_created(
            create_gen,
            crate::fsrfg::lifecycle_gen(),
            self::wanted() == (generator, each),
            slot_matches,
        ) {
            let ret = aside(p_after, &STEPPED_ASIDE);
            // Drop any stale FFX context strictly outside `PRESENTING` so
            // `Context::drop`'s drain never blocks `pacer()`.
            drop(presenting);
            drop(created);
            return ret;
        }
        Some(created)
    } else {
        None
    };
    let Some(p) = presenting.as_mut() else {
        return false;
    };
    let pictures = if offlock_fsr_made.is_some() {
        match p
            .pictures
            .clone()
            .filter(|pic| pic.made_for == picture && pic.generated.len() == each as usize)
        {
            Some(pic) => pic,
            None => return aside(p, &STEPPED_ASIDE),
        }
    } else {
        pictures
    };
    let mut made: Option<Option<Arc<Feature>>> = None;
    if let Some(created) = offlock_fsr_made {
        feature = created.clone();
        made = Some(created);
    }
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    let mut eval_invalid_param = false;
    let mut eval_platform_error = false;
    let swap_chain = p.swap_chain.as_raw();
    let frame_ms = clamp_step(p.step).as_secs_f32() * 1000.0;
    // The colour without the interface is only wanted where the interface is no
    // plane of the present ([`crate::hudless`]).
    let hudless = if over.is_empty() { hudless } else { None };
    let mut deferred_fsr = false;
    let mut replaced_history = None;
    let mut car = p.car.take();
    let mut old_car = None;
    let mut car_table = None;
    // SAFETY: our fence; only MVFG tracks table reuse slots.
    let tables_in_use = if generator == Generator::Mvfg {
        p.mvfg_tables.in_use(unsafe { p.fence.GetCompletedValue() })
    } else {
        0
    };
    p.reads.clear();
    p.reads.push(std::ptr::from_ref(shown) as usize);
    for plane in over {
        p.reads.push(std::ptr::from_ref(plane.0) as usize);
    }
    let mut tables_taken = 0u32;
    let mut tables_full = false;
    let ran = p.run(host, |list| {
        if feature.is_none() && made.is_none() {
            made = Some(make_feature(list, wanted).map(Arc::new));
            feature = made.clone().flatten();
        }
        let use_beside_fsr = beside_on()
            && hudless.is_none()
            && matches!(feature.as_deref().map(|f| &f.of), Some(Of::Fsr(_)));
        // SAFETY: an open list of ours; the title's textures, read where
        // the layouts they have hold a copy's read or bracketed to where
        // one does (`crate::barriers::bracket`); our pictures and copies in
        // their states of rest, which they are left in.
        unsafe {
            let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
            for plane in over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            // Batch `kept` + all `over` pre-copy transitions into one Enhanced Barrier call.
            let mut copy_in = StackTransitions::new(&pictures.kept);
            copy_in.push((&pictures.kept, PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST));
            for ((ours, _, _), _) in pictures.over.iter().zip(over) {
                copy_in.push((ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST));
            }
            crate::barriers::record_state_transitions(list, copy_in.as_slice());
            list.CopyResource(&pictures.kept, &shown.texture);
            for ((ours, _, _), plane) in pictures.over.iter().zip(over) {
                list.CopyResource(ours, &plane.0.texture);
            }
            crate::barriers::record_textures(list, &unread);
            if let Some(feature) = &feature {
                // Batch `over` post-copy, `kept`, generated outputs, and optional `hudless`
                // transitions into one `ID3D12GraphicsCommandList7::Barrier` call (stack-buffered).
                let mut pre_transitions = StackTransitions::new(&pictures.kept);
                for ((ours, _, _), _) in pictures.over.iter().zip(over) {
                    pre_transitions.push((ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST));
                }
                pre_transitions.push((
                    &pictures.kept,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ));
                for g in &pictures.generated {
                    pre_transitions.push((g, PICTURE_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
                }
                // The colour without the interface, read by the evaluation
                // (ours, in `hudless::REST_STATE` = `COMMON`).
                if let Some(hudless) = &hudless {
                    pre_transitions.push((
                        hudless,
                        crate::hudless::REST_STATE,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ));
                }
                crate::barriers::record_state_transitions(list, pre_transitions.as_slice());
                if use_beside_fsr {
                    // Defer FSR 3.1 FG + `fgcar` + `mvfg::border` onto the dedicated high-priority
                    // compute queue immediately after this graphics copy list runs.
                    deferred_fsr = true;
                    return;
                }
                match &feature.of {
                    Of::Ngx(ngx) => {
                        static NGX_FRAME_ID: AtomicU64 = AtomicU64::new(1);
                        let frame_id = NGX_FRAME_ID.fetch_add(1, Relaxed);
                        let evaluation = Evaluation {
                            feature: ngx,
                            pictures: &pictures,
                            inputs: &inputs,
                            view: &view,
                            clip_to_earlier: single(&view.clip_to_clip_of(&earlier)),
                            earlier_to_clip: single(&earlier.clip_to_clip_of(&view)),
                            reset: decision,
                            count: each,
                            frame_id,
                            hudless: hudless_fit(hudless.as_ref(), &pictures.kept),
                            distortion_field: None,
                        };
                        for index in 1..=each {
                            let result = evaluate(list, &evaluation, index);
                            if !succeeded(result) {
                                eval_invalid_param = result == NGX_INVALID_PARAMETER;
                                eval_platform_error = result == PLATFORM_ERROR;
                                failure = Some(format!("an evaluation returned {result:#x}"));
                                break;
                            }
                        }
                    }
                    Of::Fsr(context) => {
                        // DittoSR's generation ignores the picture without the
                        // interface its configuration names, and moves all it is
                        // given: it is given that picture, and the interface is
                        // put back over its frame, unmoved ([`crate::mvfg::interface`]).
                        let bare = crate::mvfg::interface_ready()
                            .then(|| hudless_fit(hudless.as_ref(), &pictures.kept))
                            .flatten()
                            .filter(|_| context.library() == crate::ffx::Library::Ditto);
                        let [right, up, forward, position] = view.axes();
                        let distortion = if context.library() == crate::ffx::Library::Amd
                            && context.patched.disocclusion
                        {
                            car_field(
                                &mut car,
                                &mut old_car,
                                list,
                                &inputs,
                                reset,
                                context.patched.interpolation && crate::fgcar::shadow_on(),
                            )
                            .map(|(field, table)| {
                                car_table = Some(table);
                                field
                            })
                        } else {
                            None
                        };
                        let frame = crate::fsrfg::Frame {
                            swap_chain,
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: bare.unwrap_or(&pictures.kept),
                            output: &pictures.generated[0],
                            size,
                            format,
                            render: inputs.render,
                            jitter: inputs.jitter,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            fov: inputs.fov,
                            frame_ms,
                            reset,
                            position,
                            up,
                            right,
                            forward,
                            hudless: hudless_fit(hudless.as_ref(), &pictures.kept),
                            distortion,
                        };
                        failure = context.generate(list, &frame).err();
                        if let Err(why) = crate::mvfg::border(
                            list,
                            frame.picture,
                            &inputs.copies.vectors,
                            &pictures.generated[0],
                            size,
                            format,
                            inputs.render,
                            inputs.vectors_scale,
                            1.0 / (each as f32 + 1.0),
                            reset || failure.is_some(),
                        ) {
                            static SAID: AtomicBool = AtomicBool::new(false);
                            if !SAID.swap(true, Relaxed) {
                                tracing::warn!("FSR frame generation: border mending skipped ({why})");
                            }
                        }
                        if let (None, Some(bare)) = (&failure, bare) {
                            let generated = &pictures.generated[..1];
                            if let Err(why) = crate::mvfg::interface(list, &pictures.kept, bare, generated, size, format) {
                                static SAID: AtomicBool = AtomicBool::new(false);
                                if !SAID.swap(true, Relaxed) {
                                    tracing::warn!("DittoSR frame generation: the interface not put back ({why})");
                                }
                            }
                        }
                    }
                    Of::Mvfg(context) => {
                        let candidate = crate::mvfg::interface_ready()
                            .then(|| hudless_fit(hudless.as_ref(), &pictures.kept))
                            .flatten();
                        let pick = crate::mvfg::pick(tables_in_use, pictures.generated.len(), candidate.is_some());
                        let bare = candidate.filter(|_| pick.bare());
                        if pick == crate::mvfg::Pick::Full {
                            tables_full = true;
                        } else {
                            tables_taken = pick.tables();
                            let frame = crate::mvfg::Frame {
                                depth: &inputs.copies.depth,
                                vectors: &inputs.copies.vectors,
                                picture: bare.unwrap_or(&pictures.kept),
                                outputs: &pictures.generated,
                                size,
                                format,
                                render: feature.made_for.render,
                                depth_size: inputs.render,
                                vectors_scale: inputs.vectors_scale,
                                planes: inputs.planes,
                                depth_inverted: inputs.depth_inverted,
                                reset,
                                bare: bare.is_some(),
                            };
                            match context.generate(list, &frame) {
                                Ok(old) => replaced_history = old,
                                Err(why) => failure = Some(why),
                            }
                            if let (None, Some(bare)) = (&failure, bare) {
                                if let Err(why) =
                                    crate::mvfg::interface(list, &pictures.kept, bare, &pictures.generated, size, format)
                                {
                                    static SAID: AtomicBool = AtomicBool::new(false);
                                    if !SAID.swap(true, Relaxed) {
                                        tracing::warn!("MVFG frame generation: the interface not put back ({why})");
                                    }
                                }
                            }
                        }
                    }
                }
                let mut post_transitions = StackTransitions::new(&pictures.kept);
                for g in &pictures.generated {
                    post_transitions.push((g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST));
                }
                if let Some(hudless) = &hudless {
                    post_transitions.push((
                        hudless,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        crate::hudless::REST_STATE,
                    ));
                }
                post_transitions.push((
                    &pictures.kept,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    PICTURE_REST,
                ));
                crate::barriers::record_state_transitions(list, post_transitions.as_slice());
            } else {
                let mut post_none = StackTransitions::new(&pictures.kept);
                for ((ours, _, _), _) in pictures.over.iter().zip(over) {
                    post_none.push((ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST));
                }
                post_none.push((&pictures.kept, D3D12_RESOURCE_STATE_COPY_DEST, PICTURE_REST));
                crate::barriers::record_state_transitions(list, post_none.as_slice());
            }
        }
    });
    // If FSR FG was deferred onto the dedicated high-priority compute queue (`GELLHORN_FG_BESIDE`),
    // run `fgcar` + FSR + `mvfg::border` beside the title's next frame and defer `settle_pictures` into `show()`.
    if ran && deferred_fsr
        && let Some(feature_ref) = feature.as_ref()
        && let Of::Fsr(context) = &feature_ref.of
    {
        let [right, up, forward, position] = view.axes();
        let beside_ran = p.run_beside(host, |list| {
            let distortion = if context.library() == crate::ffx::Library::Amd
                && context.patched.disocclusion
            {
                car_field(
                    &mut car,
                    &mut old_car,
                    list,
                    &inputs,
                    reset,
                    context.patched.interpolation && crate::fgcar::shadow_on(),
                )
                .map(|(field, table)| {
                    car_table = Some(table);
                    field
                })
            } else {
                None
            };
            let frame = crate::fsrfg::Frame {
                swap_chain,
                depth: &inputs.copies.depth,
                vectors: &inputs.copies.vectors,
                picture: &pictures.kept,
                output: &pictures.generated[0],
                size,
                format,
                render: inputs.render,
                jitter: inputs.jitter,
                vectors_scale: inputs.vectors_scale,
                planes: inputs.planes,
                fov: inputs.fov,
                frame_ms,
                reset,
                position,
                up,
                right,
                forward,
                hudless: None,
                distortion,
            };
            failure = context.generate(list, &frame).err();
            if let Err(why) = crate::mvfg::border(
                list,
                frame.picture,
                &inputs.copies.vectors,
                &pictures.generated[0],
                size,
                format,
                inputs.render,
                inputs.vectors_scale,
                1.0 / (each as f32 + 1.0),
                reset || failure.is_some(),
            ) {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::warn!("FSR frame generation: border mending skipped ({why})");
                }
            }
        });
        if beside_ran {
            p.unsettled.push((p.sent, pictures.clone(), None));
        } else {
            // Compute queue submission failed: settle resources back to `PICTURE_REST` on graphics queue.
            let _ = p.run(host, |list| settle_pictures(list, &pictures, None));
            failure = Some("compute queue FSR FG submission failed".to_owned());
        }
    }
    if ran {
        p.mvfg_tables.hold(p.sent, tables_taken);
    }
    if let Some(mask) = &mut car {
        mask.finish_frame(car_table.as_ref().filter(|_| ran));
    }
    p.car = car;
    // What the list names, until it has run.
    p.retire(Box::new((
        pictures.clone(),
        inputs.copies.clone(),
        feature.clone(),
        hudless.clone(),
        car_table,
    )));
    if let Some(old) = replaced_history {
        p.retire(Box::new(old));
    }
    if let Some(old) = old_car {
        p.retire(Box::new(old));
    }
    if tables_full && failure.is_none() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!("MVFG frame generation: descriptor ring full; showing kept frame and resetting history (#152)");
        }
        disable_midframe();
        crate::mvfg::skipped(&mut p.anew, &mut p.earlier);
        p.earlier_gen = None;
        p.show(host, Shown::Kept, Some(reflex));
        return true;
    }
    match made {
        Some(Some(new)) => {
            if let Of::Mvfg(context) = &new.of {
                let [w, h] = new.made_for.render;
                tracing::info!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{w}x{h}"),
                    card_memory_mb = context.memory() / (1 << 20),
                    generated_each = generated_each(),
                    "MVFG frame generation: context made"
                );
            }
            let made_for = new.made_for;
            if let Some(old) = p.feature.replace(new) {
                retire_feature(p, old, false);
            }
            set_precreate_active(Some(made_for));
        }
        Some(None) => p.refused = Some(wanted),
        None => {}
    }
    if !ran {
        // Nothing of ours ran: the caller's copy shows the frame.
        give_up(generator, format_args!("a list of ours did not run"));
        return aside(p, failed);
    }
    if feature.is_none() || failure.is_some() {
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            if eval_invalid_param {
                warn_if_dlss_version_mismatch();
            }
            if remakes_after(eval_platform_error, p.platform_remade, platform_retry()) {
                p.platform_remade = true;
                if let Some(old) = p.feature.take() {
                    set_precreate_active(None);
                    retire_feature(p, old, false);
                }
                p.refused = None;
                PLATFORM_REMADE.fetch_add(1, Relaxed);
                tracing::warn!(
                    "{} frame generation: {why}; remaking the feature at the next frame (LARP_FG_PLATFORM_RETRY=0 counts it as a failure)",
                    generator.name()
                );
            } else {
                static SAID: [AtomicBool; GENERATORS] = [const { AtomicBool::new(false) }; GENERATORS];
                if !SAID[generator.index()].swap(true, Relaxed) {
                    tracing::error!(
                        "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                        generator.name()
                    );
                }
                p.failures += 1;
                if p.failures >= FAILURES_TO_GIVE_UP {
                    give_up(generator, format_args!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}"));
                }
            }
        }
        // The title's picture is in ours: shown from there, once.
        p.anew = true;
        p.earlier = None;
        p.earlier_gen = None;
        p.show(host, Shown::Kept, Some(reflex));
        return true;
    }
    p.failures = 0;
    p.platform_remade = false;
    p.anew = false;
    p.earlier = Some(view);
    p.earlier_gen = Some(inputs.generation);
    p.dlss_history = dlss_history;
    RESETS.fetch_add(u64::from(reset), Relaxed);
    // A reset (camera cut, skipped frame, title reset, or upscaler replacement):
    // the generator was told to start over and may leave generated buffers holding
    // an older picture (`09-darner 3ff5305d`). Show the title's own picture.
    if reset && reset_shows_kept() {
        p.show(host, Shown::Kept, Some(reflex));
        return true;
    }
    GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
    if !late && vblank_pace_active(generator, each) {
        let parts = vblank_steps(p.interval, p.blank);
        vblank_said(parts, p.interval, p.blank);
        if parts.0 > 0 {
            disable_midframe();
            p.anchor = None;
            p.vblank_waiting.push_back((Shown::Generated(0), parts.0));
            p.vblank_waiting.push_back((Shown::Kept, parts.1));
            drop(presenting);
            WAITING.notify_one();
            return true;
        }
    }
    // Show the first generated frame immediately unless catch-up just
    // presented the previous real frame. Queue the rest in either case.
    let before = p.sent;
    if !late {
        p.show(host, Shown::Generated(0), Some(reflex));
    }
    let sent = Instant::now();
    if midframe_on() {
        let arm = !late && p.sent > before && each == 1;
        if arm {
            p.mid.push_observe(p.sent, sent, true, false);
        }
        midframe_finish_frame(&MIDFRAME, &mut p.mid, each, arm);
    }
    p.anchor = (pace_from_made() && (late || p.sent > before)).then_some(Anchor {
        value: p.sent,
        since: now,
        sent,
    });
    let interval = p.interval;
    schedule_pictures(&mut p.waiting, now, interval, each, late);
    drop(presenting);
    wake_pacer();
    true
}

fn skodar_hudless_ring_len(own_mb: u32, generated_count: u32) -> usize {
    let most = (MOST_GENERATED as usize + 1).max(COPY_SETS);
    if own_mb != 0 && own_mb < SMALL_CARD_MB {
        (generated_count.max(1) as usize + 1).clamp(COPY_SETS, most)
    } else {
        most
    }
}

/// Clean-room FG camera-cut detector (`W23A-12(b)`): triggers reset when
/// camera displacement or rotation exceeds frame-interpolation continuity bounds
/// or any matrix element becomes non-finite.
#[inline]
pub(crate) fn is_camera_cut(prev_pos: [f32; 3], cur_pos: [f32; 3], prev_fwd: [f32; 3], cur_fwd: [f32; 3]) -> bool {
    let mut dist2 = 0.0f32;
    let mut dot = 0.0f32;
    for i in 0..3 {
        let d = cur_pos[i] - prev_pos[i];
        dist2 += d * d;
        dot += prev_fwd[i] * cur_fwd[i];
    }
    !dist2.is_finite() || !dot.is_finite() || dist2 > 25.0 || dot < 0.7
}

/// Carries a pending reset forward across skipped frames until an evaluation consumes it.
#[inline]
pub(crate) const fn kept_reset(pending: bool, title_reset: bool) -> bool {
    pending || title_reset
}

/// Replaces non-finite or runaway sub-pixel jitter with `0.0` so FG keeps
/// running cleanly instead of dropping frames on transient camera spikes.
#[inline]
pub(crate) fn sanitize_fg_jitter(jitter: [f32; 2]) -> [f32; 2] {
    jitter.map(|v| if v.is_finite() && v.abs() <= 2.0 { v } else { 0.0 })
}

/// Tracks per-slot quarantine when two hudless textures are claimed inside one
/// present (`W23A-12(a)`, ref `02-larpcity 3ba44182c #1534`, `GPL-3.0-or-later`).
struct SkodarSlotQuarantine {
    busy_until: Vec<u64>,
    pending_slot: Option<usize>,
}

impl SkodarSlotQuarantine {
    const QUARANTINED: u64 = u64::MAX;

    fn reset(&mut self, len: usize) {
        self.busy_until.clear();
        self.busy_until.resize(len, 0);
        self.pending_slot = None;
    }

    fn hold_pending_slot(&mut self) {
        if let Some(prev) = self.pending_slot.take()
            && let Some(slot) = self.busy_until.get_mut(prev)
        {
            *slot = Self::QUARANTINED;
        }
    }

    fn claim(&mut self, idx: usize) {
        self.hold_pending_slot();
        self.pending_slot = Some(idx);
    }

    fn finish_signal(&mut self, fence: u64) {
        if let Some(idx) = self.pending_slot.take()
            && let Some(slot) = self.busy_until.get_mut(idx)
        {
            *slot = fence;
        }
        for slot in &mut self.busy_until {
            if *slot == Self::QUARANTINED {
                *slot = fence;
            }
        }
    }
}

static SKODAR_QUARANTINE: Mutex<SkodarSlotQuarantine> = Mutex::new(SkodarSlotQuarantine {
    busy_until: Vec::new(),
    pending_slot: None,
});

fn skodar_hudless_texture(window: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    let want_len = skodar_hudless_ring_len(crate::vendor::own_mb(), asked());
    let mut slot = held(&SKODAR_HUDLESS);
    let recreate = match slot.as_ref() {
        Some((made, _, size, fmt)) => *size != window || *fmt != format.0 || made.len() < want_len,
        None => true,
    };
    if recreate {
        let mut q = held(&SKODAR_QUARANTINE);
        q.hold_pending_slot();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(window[0]),
            Height: window[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let made = (0..want_len).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
        q.reset(made.len());
        *slot = Some((made, 0, window, format.0));
    }
    let (textures, next, _, _) = slot.as_mut()?;
    let at = *next % textures.len();
    *next = at + 1;
    held(&SKODAR_QUARANTINE).claim(at);
    Some(textures[at].clone())
}

#[allow(clippy::too_many_arguments)]
fn skodar_hudless(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[OverWithDesc],
    copy: Option<&ID3D12Resource>,
    window: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<ID3D12Resource> {
    if over.is_empty() && copy.is_none() {
        return None;
    }
    let target = skodar_hudless_texture(window, format)?;
    let mut side = held(&SKODAR_SIDE);
    if side.is_none() {
        *side = Presenting::new(host, swap_chain, (window, format));
    }
    let p = side.as_mut()?;
    let mut drawn = false;
    p.reads.clear();
    p.reads.push(std::ptr::from_ref(shown) as usize);
    for plane in over {
        p.reads.push(std::ptr::from_ref(plane.0) as usize);
    }
    let ran = p.run(host, |list| {
        // SAFETY: open list; live resources bracketed cleanly back to rest states.
        unsafe {
            if !over.is_empty() {
                crate::barriers::record_state_transitions(
                    list,
                    &[(&target, PICTURE_REST, D3D12_RESOURCE_STATE_RENDER_TARGET)],
                );
                let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
                crate::barriers::record_textures(list, &read);
                drawn = crate::planes::record(
                    host,
                    list,
                    &target,
                    window,
                    format,
                    &shown.texture,
                    format,
                    false,
                    crate::planes::UiFlags::default(),
                );
                crate::barriers::record_textures(list, &unread);
                crate::barriers::record_state_transitions(
                    list,
                    &[(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, PICTURE_REST)],
                );
            } else if let Some(copy) = copy {
                let viewed = copy.GetDesc().Format;
                crate::barriers::record_state_transitions(
                    list,
                    &[
                        (&target, PICTURE_REST, D3D12_RESOURCE_STATE_RENDER_TARGET),
                        (
                            copy,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        ),
                    ],
                );
                drawn = crate::planes::record(
                    host,
                    list,
                    &target,
                    window,
                    format,
                    copy,
                    viewed,
                    false,
                    crate::planes::UiFlags::default(),
                );
                crate::barriers::record_state_transitions(
                    list,
                    &[
                        (
                            copy,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        ),
                        (&target, D3D12_RESOURCE_STATE_RENDER_TARGET, PICTURE_REST),
                    ],
                );
            }
        }
    });
    p.retire(Box::new((target.clone(), copy.cloned())));
    held(&SKODAR_QUARANTINE).finish_signal(p.sent);
    (ran && drawn).then_some(target)
}

/// Match Streamline camera history transitions: distinguish a skipped frame
/// (`None`) from an active fallback frame (`Some(None)`), and reset once on
/// cuts, hitches, or camera presence changes (`70-fidelity 7816e71`).
fn streamline_camera_step(previous: Option<Option<View>>, now: Option<View>) -> (Option<(View, Option<View>)>, bool) {
    match (previous, now) {
        (Some(Some(before)), Some(cur)) => (Some((cur, Some(before))), false),
        (Some(None), Some(cur)) | (None, Some(cur)) => (Some((cur, None)), true),
        (Some(None), None) => (None, false),
        (None, None) | (Some(Some(_)), None) => (None, true),
    }
}

fn skodar_camera_step(
    previous: Option<Option<View>>,
    now: Option<View>,
    reset: bool,
    gap: bool,
) -> (Option<crate::skodar::Camera>, bool) {
    const ID: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let (resolved, anew) = streamline_camera_step(if reset || gap { None } else { previous }, now);
    let Some((view, before)) = resolved else { return (None, anew) };
    let [right, up, forward, position] = view.axes();
    let (clip_to_prev_clip, prev_clip_to_clip) = match before.as_ref() {
        Some(prev) => (single(&view.clip_to_clip_of(prev)), single(&prev.clip_to_clip_of(&view))),
        None => (ID, ID),
    };
    let cam = crate::skodar::Camera {
        view_to_clip: single(&view.to_clip),
        clip_to_view: single(&view.from_clip),
        clip_to_prev_clip,
        prev_clip_to_clip,
        position,
        up,
        right,
        forward,
        near: view.near,
        far: view.far,
        fov: view.fov,
        aspect: view.aspect,
    };
    (cam.finite().then_some(cam), anew)
}

/// [`present`] with Skodar: depth, motion vectors, real camera matrices and
/// pre-HUD colour are tagged and Streamline's swap chain makes and paces the
/// generated frames at the host's own present.
#[allow(clippy::too_many_arguments)]
fn present_skodar(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[OverWithDesc],
    hudless_copy: Option<&ID3D12Resource>,
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
    wanted: u32,
    reflex: &mut Presentation<'_>,
) -> bool {
    let _zone = larp_tracy::zone!("frame generation: Skodar present");
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let inputs = held(&SUBMITTED).take();
    let count = if plain { 0 } else { wanted };
    if count > 0 && inputs.is_none() {
        NO_INPUTS.fetch_add(1, Relaxed);
    }
    if plain && wanted > 0 {
        STEPPED_ASIDE.fetch_add(1, Relaxed);
    }
    let active = count > 0 && inputs.is_some();
    let gap = active && inputs_gap();
    let reset = inputs.as_ref().is_some_and(|i| i.reset);
    let view = if count > 0 {
        inputs.as_ref().and_then(|i| i.camera.as_ref().and_then(|c| View::of(c, i)))
    } else {
        None
    };
    let mut earlier = held(&SKODAR_EARLIER);
    let (camera, anew) = skodar_camera_step(*earlier, view, reset, gap);
    let hudless = if active {
        skodar_hudless(host, swap_chain, shown, over, hudless_copy, window, format)
    } else {
        None
    };
    let frame = inputs.as_ref().map(|i| crate::skodar::Frame {
        depth: &i.copies.depth,
        vectors: &i.copies.vectors,
        camera,
        hudless: hudless.as_ref().map(|t| (t, PICTURE_REST.0 as u32)),
        render: i.render,
        vectors_size: i.vectors_size,
        vectors_scale: i.vectors_scale,
        jitter: i.jitter,
        reset: anew,
        planes: i.planes,
        fov: i.fov,
        depth_inverted: i.depth_inverted,
        vectors_jittered: i.vectors_jittered,
    });
    let on = crate::skodar::present(
        reflex.pin(),
        frame.as_ref(),
        window,
        crate::host::swap_chain_buffer_count(),
        count,
    );
    let resumed = earlier.is_none();
    *earlier = (on && active).then_some(camera.and(view));
    drop(earlier);
    if count == 0 {
        let next = (wanted > 0 && plain).then_some(Generator::Skodar);
        if should_release_off_resources(next, crate::vendor::own_mb()) {
            *held(&SKODAR_HUDLESS) = None;
            release_stopped_skodar_side();
        }
    }
    if on && active && anew {
        RESETS.fetch_add(1, Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 8 {
            tracing::info!(
                input_reset = reset,
                gap,
                resumed,
                camera = camera.is_some(),
                "Skodar: camera history restarted (first 8)"
            );
        }
    }
    if on && let Some(inputs) = inputs.as_ref() {
        held(&SKODAR_INPUTS).pending = Some((inputs.copies.clone(), hudless));
    }
    let each = if on { count.min(crate::skodar::generating()) } else { 0 };
    let index = Generator::Skodar.index();
    if !on && count > 0 && inputs.is_some() {
        FAILED[index].fetch_add(1, Relaxed);
    }
    let before = GENERATED_EACH.swap(each, Relaxed);
    RUNNING.store(if each > 0 { index as u32 + 1 } else { 0 }, Relaxed);
    if before != each {
        tracing::info!(
            generated_each = each,
            streamline_on = on,
            "Skodar frame generation: {each} generated to each frame of the title"
        );
    }
    false
}

/// Record Streamline's input-completion token for the textures tagged for this present.
pub(crate) fn skodar_presented(swap_chain: &IDXGISwapChain3, success: bool) {
    if !skodar_asked() {
        return;
    }
    let completion = success.then(|| crate::skodar::presented(swap_chain)).flatten().and_then(|(generated, completion)| {
        GENERATED[Generator::Skodar.index()].fetch_add(u64::from(generated), Relaxed);
        completion
    });
    let mut inputs = held(&SKODAR_INPUTS);
    inputs.present += 1;
    let present = inputs.present;
    if let Some((copies, hudless)) = inputs.pending.take() {
        inputs.tagged.push(TaggedInputs { _copies: copies, _hudless: hudless, completion, present });
    }
    inputs.tagged.retain(|i| match &i.completion {
        Some(completion) => !completion.finished(),
        None => present - i.present < (MOST_GENERATED as u64 + 1).max(COPY_SETS as u64 - 1),
    });
}

/// Foreground-aware Streamline watchdog: restarts DLSS-G if Streamline stops
/// adding frames for 90 consecutive foreground presents with status 0, while
/// ignoring intentional background throttling.
#[derive(Default)]
pub(crate) struct StreamlineRecovery {
    single: u32,
    tries: u32,
    next_try: Option<Instant>,
}

impl StreamlineRecovery {
    pub(crate) const fn new() -> Self {
        Self { single: 0, tries: 0, next_try: None }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    pub(crate) fn retry(&mut self, swap_chain: &IDXGISwapChain3, presented: u32, status: u32) -> bool {
        use windows::Win32::UI::WindowsAndMessaging::{GA_ROOT, GetAncestor, GetForegroundWindow};
        if presented > 1 {
            *self = Self::default();
            return false;
        }
        // SAFETY: live swap chain and plain Win32 window queries.
        let foreground = unsafe {
            swap_chain.GetHwnd().is_ok_and(|window| {
                let root = GetAncestor(window, GA_ROOT);
                !root.0.is_null() && root == GetForegroundWindow()
            })
        };
        self.single = if foreground && status == 0 { self.single.saturating_add(1) } else { 0 };
        let now = Instant::now();
        if self.single < 90 || self.next_try.is_some_and(|at| now < at) {
            return false;
        }
        self.single = 0;
        self.tries = self.tries.saturating_add(1);
        self.next_try = (self.tries >= 3).then(|| now + Duration::from_secs(30));
        true
    }
}

fn take_for_resize() -> Result<Option<Presenting>, ()> {
    disable_midframe();
    crate::xefg::before_resize();
    crate::skodar::resizing();
    match take_drained(&SKODAR_SIDE, Presenting::wait) {
        Ok(side) => *held(&SKODAR_SIDE) = side,
        Err(()) => {
            DRAIN_PENDING.store(true, Release);
            return Err(());
        }
    }
    *held(&SKODAR_EARLIER) = None;
    *held(&SKODAR_HUDLESS) = None;
    *held(&SL_HUDLESS_SCRATCH) = None;
    let drained = take_drained(&PRESENTING, |p| {
        p.mid.observe.clear();
        DROPPED.fetch_add((p.waiting.len() + p.vblank_waiting.len()) as u64, Relaxed);
        p.waiting.clear();
        wake_pacer();
        p.vblank_waiting.clear();
        p.anchor = None;
        p.anew = true;
        p.earlier = None;
        p.earlier_gen = None;
        // Same-size resizes preserve live FFX contexts and reset history only;
        // dimension/format changes bump `lifecycle_gen` in `present_with_descs`.
        if let Some(feature) = p.feature.as_ref()
            && let Of::Fsr(ctx) = &feature.of
        {
            ctx.request_history_reset();
        }
        if !p.unsettled.is_empty()
            && let Some(host) = crate::host::host()
        {
            let pending: Vec<(Arc<Pictures>, Option<ID3D12Resource>)> =
                p.unsettled.drain(..).map(|(_, pic, hud)| (pic, hud)).collect();
            let _ = p.run(host, |list| {
                for (pic, hud) in &pending {
                    settle_pictures(list, pic, hud.as_ref());
                }
            });
            p.retire(Box::new(pending));
        }
        p.wait()
    });
    match drained {
        Ok(p) => {
            DRAIN_PENDING.store(false, Release);
            drop_input_copies_for_resize();
            Ok(p)
        }
        Err(()) => {
            DRAIN_PENDING.store(true, Release);
            static ONCE: Once = Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    "frame generation: GPU fence timed out or device removed before swap-chain resize/recreate; keeping presenter alive"
                );
            });
            Err(())
        }
    }
}

/// Drains frame generation before the swap chain's buffers are recreated,
/// returning `true` only when every in-flight FG fence actually reached its
/// target (never `u64::MAX` device loss or timeout).
pub(crate) fn before_resize_checked() -> bool {
    match take_for_resize() {
        Ok(drained) => {
            *held(&PRESENTING) = drained;
            true
        }
        Err(()) => {
            let _ = for_streamline_inner(false, false);
            false
        }
    }
}

/// Like [`before_resize_checked`], returning the [`SCREEN`] guard so the caller
/// can hold it across `ResizeBuffers` (`42-yotikz 2ab6805`). Lock order: drains
/// `PRESENTING`, then acquires `PRESENTING -> SCREEN` and drops `PRESENTING`.
#[allow(dead_code)]
pub(crate) fn before_resize_guarded() -> Option<MutexGuard<'static, ()>> {
    if !before_resize_checked() {
        return None;
    }
    let _presenting = held(&PRESENTING);
    let guard = screen();
    drop(_presenting);
    Some(guard)
}

/// Drains frame generation, drops its swap-chain reference outside the pacer lock
/// after letting `disable_proxy` tear down any proxy cleanly (`02-larpcity 1d24bd6c` `#103`).
/// Returns `None` if the GPU fence timed out (preserving the presenter for retry).
#[allow(dead_code)]
pub(crate) fn before_swap_chain_recreate(disable_proxy: impl FnOnce()) -> Option<()> {
    let Ok(old) = take_for_resize() else {
        let _ = for_streamline_inner(false, false);
        return None;
    };
    GENERATED_EACH.store(0, Relaxed);
    RUNNING.store(0, Relaxed);
    disable_proxy();
    if old.is_some() {
        forget_inputs();
    }
    drop(old);
    Some(())
}

/// Discards the queued frame-generation submission and resets camera history when
/// `Host::present` skips a present, preserving unsubmitted recordings (`02-larpcity #103`).
#[allow(dead_code)]
pub(crate) fn discard_skipped_present() {
    discard_skipped_present_with(
        &PRESENTING,
        |p| {
            p.anew = true;
            p.earlier = None;
            p.earlier_gen = None;
        },
        |enabled| for_streamline_inner(enabled, false),
    );
}

fn discard_skipped_present_with<P, F>(
    presenting: &Mutex<Option<P>>,
    reset_presenting: impl FnOnce(&mut P),
    take_streamline: impl FnOnce(bool) -> Option<F>,
) {
    if let Some(p) = held(presenting).as_mut() {
        reset_presenting(p);
    }
    let _ = take_streamline(false);
}

/// `LARP_FG_RESET_KEPT` (on by default; `0` disables): on a reset frame show
/// the title's own picture instead of generated buffers that may still hold an
/// older picture (`09-darner 3ff5305d`).
fn reset_shows_kept() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_FG_RESET_KEPT").map_or(true, |v| v.trim() != "0"))
}

/// Whether the steps between shown pictures start when the card has made
/// the first generated one (`LARP_FG_PACE_MADE`, on unless `0`) or at the
/// title's present, as before.
fn pace_from_made() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_FG_PACE_MADE").map_or(true, |v| v.trim() != "0"))
}

/// Clamps a measured title frame step before smoothing into `Presenting::interval`.
fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), Duration::from_millis(160))
}

/// A frame with inputs that comes more than this after the one before it,
/// and more than three usual intervals, starts frame generation's history
/// anew (`70-fidelity 8b7e6c5`).
const GAP_FLOOR_US: u64 = 100_000;

/// The last frame with inputs, and the usual time between them (in microseconds).
static LAST_INPUTS_US: AtomicU64 = AtomicU64::new(0);
static USUAL_US: AtomicU64 = AtomicU64::new(0);
/// Frames whose history was started anew for a gap, since the start.
static GAP_RESETS: AtomicU64 = AtomicU64::new(0);

/// How long the frame with inputs at `now_us` came after the one before it
/// (`last`, which then holds `now_us`), if that is a gap: over
/// [`GAP_FLOOR_US`] and over three `usual` intervals. A gap is not learnt
/// as usual; never one on the first.
fn history_gap(last: &AtomicU64, usual: &AtomicU64, now_us: u64) -> Option<u64> {
    let now_us = now_us.max(1);
    let before = last.swap(now_us, Relaxed);
    if before == 0 {
        return None;
    }
    let interval = now_us.saturating_sub(before);
    let typical = usual.load(Relaxed);
    if interval > GAP_FLOOR_US.max(typical.saturating_mul(3)) {
        return Some(interval);
    }
    usual.store(if typical == 0 { interval } else { (typical * 7 + interval) / 8 }, Relaxed);
    None
}

/// Whether the frame with inputs presented now comes after a gap
/// ([`history_gap`]); counted, and said for the first few.
fn inputs_gap() -> bool {
    let Some(gap_us) = history_gap(&LAST_INPUTS_US, &USUAL_US, crate::host::now_us()) else {
        return false;
    };
    if GAP_RESETS.fetch_add(1, Relaxed) < 8 {
        tracing::info!(
            gap_ms = gap_us / 1000,
            usual_ms = USUAL_US.load(Relaxed) / 1000,
            "frame generation: history starts anew, the frame with inputs before this one came long before (a hitch, \
             a menu or a load; said 8 times at most)"
        );
    }
    true
}

fn smooth_step(previous: Duration, measured: Duration) -> Duration {
    (clamp_step(previous) * 3 + clamp_step(measured)) / 4
}

/// Maximum fence-wait / schedule-shift budget for `pacer()`'s anchor.
///
/// Bound the wait using the actual deadline of the queued real frame;
/// recovery uses shorter steps than a normal batch.
fn anchor_wait_cap(interval: Duration, last: Duration) -> Duration {
    let slack = interval.saturating_sub(last);
    let margin = Duration::from_millis(1).min(slack / 4);
    slack.saturating_sub(margin)
}

fn midframe_safety_deadline(since: Instant, took: Duration, step: Duration) -> Instant {
    since + took + step
}

/// With midframe armed, repositions waiting pictures once the anchor lands.
/// Returns `true` when the queue is shallow and the caller should disarm `MIDFRAME_TARGET`.
fn armed_deadlines(
    waiting: &mut VecDeque<(Instant, Shown)>,
    since: Instant,
    took: Duration,
    queued: Duration,
    step: Duration,
) -> bool {
    if queued < step / 2 {
        for (at, _) in waiting.iter_mut() {
            *at += took;
        }
        true
    } else {
        let safety = midframe_safety_deadline(since, took, step);
        for (at, _) in waiting.iter_mut() {
            *at = safety;
        }
        false
    }
}

fn anchor_wait_limit(interval: Duration, most: Duration, mid_armed: bool) -> Duration {
    if mid_armed {
        interval.saturating_mul(4).max(most).max(Duration::from_millis(250))
    } else {
        most
    }
}

/// Strictly opt-in (`LARP_FG_VBLANK_PACE=1`, default OFF): fixed-refresh 2x FSR FG
/// sync-interval pacing via `Present(blanks, DXGI_PRESENT(0))` (`42-yotikz 3db14be`).
/// Automatically disabled when tearing/VRR is active, generator != FSR, or `each > 1`.
fn vblank_pace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_FG_VBLANK_PACE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    })
}

fn vblank_pace_allowed(opt_in: bool, generator: Generator, each: u32, tearing: bool) -> bool {
    opt_in && generator == Generator::Fsr && each == 1 && !tearing
}

fn vblank_pace_active(generator: Generator, each: u32) -> bool {
    let tearing = (crate::host::present_flags().0 & DXGI_PRESENT_ALLOW_TEARING.0) != 0;
    vblank_pace_allowed(vblank_pace_on(), generator, each, tearing)
}

fn blank_of(swap_chain: &IDXGISwapChain3) -> Duration {
    // SAFETY: live swap chain and plain Win32 display query.
    unsafe {
        (|| -> Option<Duration> {
            let output = swap_chain.GetContainingOutput().ok()?;
            let device_name = output.GetDesc().ok()?.DeviceName;
            let mut mode = DEVMODEW { dmSize: std::mem::size_of::<DEVMODEW>() as u16, ..Default::default() };
            if !EnumDisplaySettingsW(PCWSTR(device_name.as_ptr()), ENUM_CURRENT_SETTINGS, &mut mode).as_bool() {
                return None;
            }
            (mode.dmDisplayFrequency != 0).then(|| Duration::from_secs(1) / mode.dmDisplayFrequency)
        })()
    }
    .unwrap_or(Duration::from_micros(16_667))
}

fn vblank_steps(frame: Duration, blank: Duration) -> (u32, u32) {
    let blanks = frame.as_secs_f64() / blank.as_secs_f64().max(1e-6);
    if blanks < 2.0 {
        return (0, 0);
    }
    let first = ((blanks / 2.0).round() as u32).clamp(1, 4);
    (first, (blanks as u32).saturating_sub(first).clamp(1, 4))
}

fn vblank_said(steps: (u32, u32), frame: Duration, blank: Duration) {
    static LAST: Mutex<Option<(Instant, (u32, u32))>> = Mutex::new(None);
    let mut last = held(&LAST);
    if !last.is_none_or(|(at, said)| said != steps && at.elapsed() >= Duration::from_secs(1)) {
        return;
    }
    *last = Some((Instant::now(), steps));
    tracing::info!(
        "frame generation (vblank pace): generated {} blanks, kept {} blanks (blank {:.2} ms, frame {:.1} ms)",
        steps.0,
        steps.1,
        blank.as_secs_f64() * 1000.0,
        frame.as_secs_f64() * 1000.0
    );
}

const DEFAULT_FG_SPIN_US: u64 = 750;
const MAX_FG_SPIN_US: u64 = 3000;

fn parse_fg_spin_us(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(DEFAULT_FG_SPIN_US, |us| us.min(MAX_FG_SPIN_US))
}

fn fg_spin_margin() -> Duration {
    static MARGIN: OnceLock<Duration> = OnceLock::new();
    *MARGIN.get_or_init(|| {
        let raw = std::env::var("LARP_FG_SPIN_US").ok();
        let us = parse_fg_spin_us(raw.as_deref());
        if raw.is_some() {
            tracing::info!(spin_us = us, "frame generation pacer: spin tail configured (LARP_FG_SPIN_US)");
        }
        Duration::from_micros(us)
    })
}

static PACER_TIMER: OnceLock<Option<PacerTimer>> = OnceLock::new();

fn wake_pacer() {
    if let Some(Some(timer)) = PACER_TIMER.get() {
        timer.wake();
    }
    WAITING.notify_one();
}

/// Interruptible high-resolution timer for frame-generation kept-frame pacing
/// (`01-vodka eb7f416`, `W16A-5`), reconciled with Wave 9 `midframe_on()` polling.
struct PacerTimer {
    timer: std::os::windows::io::OwnedHandle,
    wake: std::os::windows::io::OwnedHandle,
}

impl PacerTimer {
    fn new() -> Option<Self> {
        use std::os::windows::io::{FromRawHandle, OwnedHandle};
        use windows_sys::Win32::System::Threading::*;
        // SAFETY: unnamed auto-reset objects owned once.
        unsafe {
            let raw = CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_MODIFY_STATE | SYNCHRONIZATION_SYNCHRONIZE,
            );
            if raw.is_null() {
                return None;
            }
            let timer = OwnedHandle::from_raw_handle(raw);
            let raw = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            if raw.is_null() {
                return None;
            }
            Some(Self { timer, wake: OwnedHandle::from_raw_handle(raw) })
        }
    }

    fn wake(&self) {
        use std::os::windows::io::AsRawHandle;
        // SAFETY: live owned auto-reset event.
        unsafe { windows_sys::Win32::System::Threading::SetEvent(self.wake.as_raw_handle()) };
    }

    fn wait_until(&self, at: Instant) -> bool {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        use windows_sys::Win32::System::Threading::{SetWaitableTimer, WaitForMultipleObjects};
        let handles = [self.timer.as_raw_handle(), self.wake.as_raw_handle()];
        let left = at.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return true;
        }
        let ticks = -(left.as_nanos().div_ceil(100) as i64);
        let timeout = left.as_millis() as u32 + 50;
        // SAFETY: synchronous wait on live owned handles.
        unsafe {
            if SetWaitableTimer(handles[0], &ticks, 0, None, std::ptr::null(), 0) == 0 {
                return false;
            }
            let result = WaitForMultipleObjects(2, handles.as_ptr(), 0, timeout);
            result == WAIT_OBJECT_0 || result == WAIT_OBJECT_0 + 1
        }
    }
}

/// The thread that shows the pictures that wait, each at its time.
fn pacer() {
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else { return };
    // SAFETY: adjust only this dedicated pacer thread's priority.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    let mut timer = PACER_TIMER.get_or_init(PacerTimer::new).as_ref();
    let spin = fg_spin_margin();
    let mut presenting = held(&PRESENTING);
    loop {
        if let Some((shown, blanks)) = presenting.as_mut().and_then(|p| p.vblank_waiting.pop_front()) {
            // Lock order: `PRESENTING` is already held while taking `SCREEN`; drop
            // `PRESENTING` before blocking on `Present(blanks, 0)`, then drop `SCREEN`
            // before re-acquiring `PRESENTING`.
            let screen_guard = screen();
            let pending = presenting.as_mut().and_then(|p| p.draw_to_back(host, shown, None));
            drop(presenting);
            if let Some(pending) = pending {
                Presenting::present_pending(host, pending, blanks, None);
            }
            drop(screen_guard);
            presenting = held(&PRESENTING);
            continue;
        }
        if let Some(p) = presenting.as_mut()
            && midframe_on()
        {
            let step = p.interval / (generated_each().max(1) + 1);
            p.mid.drain_completed(&p.fence, step);
        }
        if let Some(p) = presenting.as_mut()
            && let Some(anchor) = p.anchor
        {
            let Anchor { value, since, .. } = anchor;
            // SAFETY: our fence; `u64::MAX` (device removed) is never treated as reached.
            let made = fence_done_reached(unsafe { p.fence.GetCompletedValue() }, value);
            let took = since.elapsed();
            let queued = queue_time(took, &anchor);
            let each = (p.waiting.len() as u32).max(generated_each()).max(1);
            let last = p.waiting.back().map_or(p.interval, |(at, _)| at.saturating_duration_since(since));
            let most = anchor_wait_cap(p.interval, last);
            let mid_armed = midframe_on() && midframe_state().is_armed();
            let wait_limit = anchor_wait_limit(p.interval, most, mid_armed);
            if made || took >= wait_limit {
                p.anchor = None;
                let step = p.interval / (each + 1);
                if midframe_on() && each == 1 {
                    p.mid.note_queue_depth(queued, step);
                }
                if mid_armed {
                    if !made {
                        tracing::warn!(
                            fence = value,
                            waited = ?took,
                            "frame generation: timed out waiting for the first generated picture"
                        );
                    }
                    if armed_deadlines(&mut p.waiting, since, took, queued, step) {
                        disarm_midframe_injection();
                    }
                } else {
                    anchor_deadlines(&mut p.waiting, since, took.min(most));
                }
            } else {
                presenting = WAITING
                    .wait_timeout(presenting, Duration::from_micros(500))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
                continue;
            }
        }
        let due = presenting.as_ref().and_then(|p| p.waiting.front().map(|(at, _)| *at));
        let observing = midframe_on() && presenting.as_ref().is_some_and(|p| !p.mid.observe.is_empty());
        presenting = match due {
            None if observing => WAITING
                .wait_timeout(presenting, Duration::from_micros(500))
                .unwrap_or_else(|e| e.into_inner())
                .0,
            None => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
            Some(at) => {
                let now = Instant::now();
                if at > now {
                    let wait = if observing {
                        (at - now).min(Duration::from_micros(500))
                    } else {
                        (at - now).saturating_sub(spin)
                    };
                    if wait.is_zero() && !observing {
                        drop(presenting);
                        while Instant::now() < at {
                            std::hint::spin_loop();
                        }
                        held(&PRESENTING)
                    } else if let Some(clock) = timer {
                        drop(presenting);
                        if !clock.wait_until(now + wait) {
                            timer = None;
                        }
                        held(&PRESENTING)
                    } else {
                        WAITING.wait_timeout(presenting, wait).unwrap_or_else(|e| e.into_inner()).0
                    }
                } else {
                    if let Some(p) = presenting.as_mut()
                        && let Some((shown, skipped)) = take_due(&mut p.waiting, now)
                    {
                        if skipped != 0 { DROPPED.fetch_add(skipped, Relaxed); }
                        let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                        let before = p.sent;
                        p.show(host, shown, None);
                        if midframe_on() {
                            disarm_midframe_injection();
                            if p.sent > before && generated_each() == 1 && matches!(shown, Shown::Kept) {
                                p.mid.push_observe(p.sent, Instant::now(), false, false);
                            }
                        }
                    }
                    presenting
                }
            }
        };
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr, mvfg, ditto, skodar] = Generator::ALL.map(|g| g.index());
    for (name, index) in [("MVFG", mvfg), ("DittoSR", ditto), ("Skodar", skodar)] {
        tracing::debug!(
            "  frame generation by {name}: per second {:.1} frames generated; per frame of the title {:.2} failed; \
             since the start {} contexts made",
            per_second(take(&GENERATED[index])),
            take(&FAILED[index]) / frames,
            FEATURES[index].load(Relaxed),
        );
    }
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted; since the \
         start {} DLSS features and {} FSR contexts made, {} input copy pairs, {} DLSS features remade after PlatformError",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES[dlss].load(Relaxed),
        FEATURES[fsr].load(Relaxed),
        COPIES_MADE.load(Relaxed),
        PLATFORM_REMADE.load(Relaxed),
    );
}


/// The frames asked to be generated to each of the title's (0 off, up to
/// three), for Streamline's frame generation (`crate::slfg`), which says
/// itself what the card gives.
#[inline(always)]
pub fn asked_count() -> u32 {
    asked()
}

/// Display name of the currently selected/auto-resolved frame generator (even when paused/off).
pub fn requested_name() -> &'static str {
    chosen().name()
}

/// True when any frame generation path (`DLSS-FG`, `Streamline`, `XeSS-FG`,
/// `FSR-FG`, `MVFG`, `Ditto`, `Skodar`) is active or requested.
#[inline]
pub(crate) fn any_fg_active() -> bool {
    running().is_some()
        || generated_each() != 0
        || asked_count() != 0
        || crate::slfg::live()
        || crate::xefg::presents()
}

/// A frame's inputs for Streamline's frame generation: the copies of its
/// depth and motion vectors and what its constants are made of.
pub(crate) struct ForStreamline {
    pub depth: ID3D12Resource,
    pub vectors: ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    /// Monotonic input-copy/upscaler-reset generation (`WL-A06`).
    pub generation: u64,
    /// `[depth_dxgi_format, motion_vectors_dxgi_format]` (`WL-A06`).
    pub formats: [u32; 2],
    /// Whether the camera came from the title's viewport record (else a
    /// projection of the dispatch's planes and field of view, the camera's
    /// motion left to the motion vectors, as Darner does).
    pub camera: bool,
    view: View,
    earlier: View,
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    reset: bool,
    depth_inverted: bool,
    vectors_jittered: bool,
    /// Held until a later present (the copies the tags name).
    pub keep: Box<dyn std::any::Any + Send>,
}

/// The view of the last frame given to Streamline, whether it was the title's
/// camera, and its input-copy generation.
static SL_EARLIER: Mutex<Option<(View, bool, u64)>> = Mutex::new(None);

impl View {
    /// No camera record: the camera at the origin looking down its negative
    /// third axis, with the dispatch's planes, field of view and the render
    /// size's aspect.
    fn projection_only(inputs: &Inputs) -> Option<View> {
        let (near, far) = (f64::from(inputs.planes[0].min(inputs.planes[1])), f64::from(inputs.planes[0].max(inputs.planes[1])));
        let fov = f64::from(inputs.fov);
        let aspect = f64::from(inputs.render[0].max(1)) / f64::from(inputs.render[1].max(1));
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1) {
            return None;
        }
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if inputs.depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View {
            to_world: identity,
            from_world: identity,
            to_clip,
            from_clip,
            near: near as f32,
            far: far as f32,
            fov: fov as f32,
            aspect: aspect as f32,
        })
    }
}

/// Why [`for_streamline`] last had no frame, for Streamline's periodic tally (`03-gimzzy 6a1c900`).
static MISSING_INPUT: AtomicU32 = AtomicU32::new(0);

pub(crate) fn missing_input() -> &'static str {
    const REASONS: [&str; 5] = [
        "none",
        "no upscaler frame",
        "sizes do not fit",
        "jitter or vector scale not a number",
        "no camera",
    ];
    REASONS[MISSING_INPUT.load(Relaxed).min(4) as usize]
}

/// Tracks whether the previous Streamline frame produced valid FG inputs so
/// the active->paused transition drains pending host flights before Streamline
/// pauses or tears down DLSS-G (`124-vodka 3a99271`).
static SL_WAS_ON: AtomicBool = AtomicBool::new(false);

fn should_settle_sl_pause(was_on: &AtomicBool, now_on: bool, settle_allowed: bool) -> bool {
    if now_on {
        was_on.store(true, Relaxed);
        false
    } else {
        was_on.swap(false, Relaxed) && settle_allowed
    }
}

/// The inputs of the frame last submitted, taken (each frame's once), for
/// Streamline's frame generation. Consume the frame even with generation off (`#6869`).
pub(crate) fn for_streamline(enabled: bool) -> Option<ForStreamline> {
    for_streamline_inner(enabled, true)
}

fn for_streamline_inner(enabled: bool, settle_allowed: bool) -> Option<ForStreamline> {
    let inputs = held(&SUBMITTED).take();
    let frame = match inputs {
        Some(inputs) if enabled => streamline_frame(inputs),
        Some(_) => None,
        None => {
            if enabled {
                MISSING_INPUT.store(1, Relaxed);
            }
            None
        }
    };
    if frame.is_none() {
        *held(&SL_EARLIER) = None;
        if should_settle_sl_pause(&SL_WAS_ON, false, settle_allowed) {
            let reason = if enabled { missing_input() } else { "disabled" };
            tracing::info!(reason, "DLSS frame generation: paused for frame");
            // Strictly outside `SUBMITTED`, `SL_EARLIER`, and `PRESENTING`.
            crate::host::settle_now(crate::host::WHY_SYNC);
        }
    } else {
        let _ = should_settle_sl_pause(&SL_WAS_ON, true, false);
    }
    frame
}

/// Take this present's submission once, even if it cannot be tagged.
#[allow(dead_code)]
pub(super) fn take_streamline_frame<I, C, F>(
    enabled: bool,
    submitted: &Mutex<Option<I>>,
    earlier: &Mutex<Option<C>>,
    make_frame: impl FnOnce(I) -> Option<F>,
) -> Option<F> {
    let inputs = held(submitted).take();
    let frame = inputs.filter(|_| enabled).and_then(make_frame);
    if frame.is_none() {
        *held(earlier) = None;
    }
    frame
}

fn streamline_frame(inputs: Inputs) -> Option<ForStreamline> {
    // Measured on every frame with inputs, also one not tagged below.
    let gap = inputs_gap();
    if !input_sizes_fit(inputs.render, inputs.vectors_size, inputs.copies.made_for) {
        MISSING_INPUT.store(2, Relaxed);
        return None;
    }
    if !inputs.vectors_scale.iter().all(|v| v.is_finite()) {
        MISSING_INPUT.store(3, Relaxed);
        return None;
    }
    let jitter = sanitize_fg_jitter(inputs.jitter);
    let recorded = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs));
    let camera = recorded.is_some();
    let Some(view) = recorded.or_else(|| View::projection_only(&inputs)) else {
        NO_CAMERA.fetch_add(1, Relaxed);
        MISSING_INPUT.store(4, Relaxed);
        return None;
    };
    let mut earlier_slot = held(&SL_EARLIER);
    // A change between the title's camera and none, or a replacement upscaler
    // context (generation bump), starts anew (`50-larp-nerr 0e8c2d3`).
    let earlier = earlier_slot
        .filter(|(_, was, prev_gen)| *was == camera && *prev_gen == inputs.generation)
        .map(|(v, _, _)| v);
    let pos = |v: &View| [v.to_world[3][0] as f32, v.to_world[3][1] as f32, v.to_world[3][2] as f32];
    let fwd = |v: &View| [v.to_world[2][0] as f32, v.to_world[2][1] as f32, v.to_world[2][2] as f32];
    let cut = earlier.is_some_and(|prev| is_camera_cut(pos(&prev), pos(&view), fwd(&prev), fwd(&view)));
    *earlier_slot = Some((view, camera, inputs.generation));
    drop(earlier_slot);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    Some(ForStreamline {
        depth: inputs.copies.depth.clone(),
        vectors: inputs.copies.vectors.clone(),
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        generation: inputs.generation,
        formats: [inputs.copies.made_for[0].2 as u32, inputs.copies.made_for[1].2 as u32],
        camera,
        view,
        earlier: earlier.unwrap_or(view),
        jitter,
        vectors_scale: inputs.vectors_scale,
        reset: kept_reset(earlier.is_none() || gap || cut, inputs.reset),
        depth_inverted: inputs.depth_inverted,
        vectors_jittered: inputs.vectors_jittered,
        keep: Box::new(inputs.copies.clone()),
    })
}

#[cfg(test)]
#[test]
fn mvfg_context_matches_the_motion_grid_for_both_vector_resolutions() {
    let render = [1280, 720];
    let display = [1920, 1080];
    assert_eq!(Generator::Mvfg.input_size(render, render), render);
    assert_eq!(Generator::Mvfg.input_size(render, display), display);
    for generator in [Generator::Dlss, Generator::Fsr, Generator::Ditto] {
        assert_eq!(generator.input_size(render, display), render);
    }
    let copies = [(1280, 720, 0), (1920, 1080, 0)];
    assert!(input_sizes_fit(render, display, copies));
    assert!(!input_sizes_fit(display, display, copies));
    assert!(!input_sizes_fit(render, [1920, 1081], copies));
    assert!(!input_sizes_fit(render, [0, 1080], copies));
}

impl ForStreamline {
    /// Opt-in debug overrides for Streamline FG motion-vector flags
    /// (`LARP_SLFG_CAMERA`, `LARP_SLFG_DILATED`, `LARP_SLFG_JITTERED` = `0` or `1`),
    /// cached once so unset defaults cost nothing per frame.
    pub(crate) fn slfg_flag_overrides() -> [Option<bool>; 3] {
        static FLAGS: OnceLock<[Option<bool>; 3]> = OnceLock::new();
        *FLAGS.get_or_init(|| {
            let parse = |name: &str| {
                std::env::var(name)
                    .ok()
                    .and_then(|v| v.trim().parse::<u8>().ok())
                    .map(|v| v != 0)
            };
            [
                parse("LARP_SLFG_CAMERA"),
                parse("LARP_SLFG_DILATED"),
                parse("LARP_SLFG_JITTERED"),
            ]
        })
    }

    /// Streamline's common constants of the frame. As Darner gives them
    /// (which shows generated frames under Proton): the jitter in render
    /// pixels as the title's upscaler takes it, and the motion vector scale
    /// to normalised screen space (FidelityFX's scale over the vectors'
    /// size).
    pub(crate) fn constants(&self) -> crate::slfg::abi::Constants {
        use crate::slfg::abi;
        let [right, up, forward, at] = self.view.axes();
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let [cam_ov, dil_ov, jit_ov] = Self::slfg_flag_overrides();
        let mut c = abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: single(&self.view.to_clip),
            clip_to_camera_view: single(&self.view.from_clip),
            clip_to_lens_clip: identity,
            clip_to_prev_clip: single(&self.view.clip_to_clip_of(&self.earlier)),
            prev_clip_to_clip: single(&self.earlier.clip_to_clip_of(&self.view)),
            jitter_offset: self.jitter,
            mvec_scale: normalized_mv_scale(self.vectors_scale, self.vectors_size),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: at,
            camera_up: up,
            camera_right: right,
            camera_fwd: forward,
            camera_near: self.view.near,
            camera_far: self.view.far,
            camera_fov: self.view.fov,
            camera_aspect_ratio: self.view.aspect,
            motion_vectors_invalid_value: abi::INVALID_FLOAT,
            depth_inverted: abi::boolean(self.depth_inverted),
            camera_motion_included: abi::boolean(cam_ov.unwrap_or(true)),
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::boolean(dil_ov.unwrap_or(false)),
            motion_vectors_jittered: abi::boolean(jit_ov.unwrap_or(self.vectors_jittered)),
            min_relative_linear_depth_object_separation: 40.0,
        };
        let m_ok = |m: &[[f32; 4]; 4]| m.iter().flatten().all(|v| v.is_finite());
        let v_ok = |v: &[f32; 3]| v.iter().all(|x| x.is_finite());
        let cam_finite = m_ok(&c.camera_view_to_clip)
            && m_ok(&c.clip_to_camera_view)
            && m_ok(&c.clip_to_prev_clip)
            && m_ok(&c.prev_clip_to_clip)
            && v_ok(&c.camera_pos)
            && v_ok(&c.camera_up)
            && v_ok(&c.camera_right)
            && v_ok(&c.camera_fwd)
            && c.camera_near.is_finite()
            && c.camera_far.is_finite()
            && c.camera_fov.is_finite()
            && c.camera_aspect_ratio.is_finite()
            && c.camera_near > 0.0
            && c.camera_aspect_ratio > 0.0;
        if !cam_finite {
            let aspect = self.render[0].max(1) as f32 / self.render[1].max(1) as f32;
            let to_clip = crate::skodar::projection(self.view.near, self.view.far, self.view.fov, aspect, self.depth_inverted);
            c.camera_view_to_clip = to_clip;
            c.clip_to_camera_view = crate::skodar::unprojection(&to_clip);
            c.clip_to_prev_clip = identity;
            c.prev_clip_to_clip = identity;
            c.camera_pos = [0.0, 0.0, 0.0];
            c.camera_up = [0.0, 1.0, 0.0];
            c.camera_right = [1.0, 0.0, 0.0];
            c.camera_fwd = [0.0, 0.0, 1.0];
            c.camera_aspect_ratio = aspect;
        }
        c
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::{
        AtomicU64, Duration, Instant, Relaxed, Shown, VecDeque, anchor_deadlines, anchor_wait_cap, clamp_step,
        history_gap, schedule_pictures, smooth_step, take_due,
    };

    #[test]
    fn clamp_step_bounds_low_fps_and_spikes() {
        assert_eq!(clamp_step(Duration::from_millis(1)), Duration::from_millis(4));
        assert_eq!(clamp_step(Duration::from_micros(33_333)), Duration::from_micros(33_333));
        assert_eq!(clamp_step(Duration::from_micros(66_667)), Duration::from_micros(66_667));
        assert_eq!(clamp_step(Duration::from_millis(120)), Duration::from_millis(120));
        assert_eq!(clamp_step(Duration::from_millis(250)), Duration::from_millis(160));
        assert_eq!(smooth_step(Duration::from_millis(24), Duration::from_millis(40)), Duration::from_millis(28));
    }

    #[test]
    fn history_gap_detects_pauses_without_poisoning_usual() {
        let last = AtomicU64::new(0);
        let usual = AtomicU64::new(0);
        assert_eq!(history_gap(&last, &usual, 10_000), None);
        assert_eq!(history_gap(&last, &usual, 26_667), None);
        assert_eq!(usual.load(Relaxed), 16_667);
        assert_eq!(history_gap(&last, &usual, 200_000), Some(173_333));
        assert_eq!(usual.load(Relaxed), 16_667);
        assert_eq!(history_gap(&last, &usual, 216_667), None);
    }

    #[test]
    fn anchor_wait_cap_keeps_kept_before_next_present() {
        for interval in [
            Duration::from_micros(16_667),
            Duration::from_micros(33_333),
            Duration::from_micros(66_667),
            Duration::from_millis(160),
        ] {
            for each in 1..=super::MOST_GENERATED {
                let step = interval / (each + 1);
                let last = step * each;
                let cap = anchor_wait_cap(interval, last);
                let kept_at = last + cap;
                assert!(
                    kept_at < interval,
                    "each={each} interval={interval:?}: kept_at={kept_at:?} must stay < interval"
                );
                assert!(cap > Duration::ZERO, "each={each} interval={interval:?}: cap must be positive");
            }
        }
        assert_eq!(anchor_wait_cap(Duration::from_millis(66), Duration::from_millis(33)), Duration::from_millis(32));
        assert_eq!(anchor_wait_cap(Duration::from_millis(34), Duration::from_millis(17)), Duration::from_millis(16));
        assert_eq!(anchor_wait_cap(Duration::from_millis(64), Duration::from_millis(48)), Duration::from_millis(15));
    }

    #[test]
    fn frame_catch_up_switch_and_resize_cap() {
        assert!(super::parse_frame_catch_up(None));
        assert!(super::parse_frame_catch_up(Some("1")));
        assert!(!super::parse_frame_catch_up(Some("0")));
        assert!(!super::parse_frame_catch_up(Some(" OFF ")));
        assert!(super::resize_buffers_allowed(0, 8));
        assert!(super::resize_buffers_allowed(7, 8));
        assert!(!super::resize_buffers_allowed(8, 8));
    }

    #[test]
    fn catch_up_reserves_time_before_the_next_title_frame() {
        let now = Instant::now();
        let interval = Duration::from_micros(33_333);
        for each in 1..=super::MOST_GENERATED {
            let mut waiting = VecDeque::new();
            schedule_pictures(&mut waiting, now, interval, each, true);
            assert_eq!(waiting.len(), each as usize + 1);
            assert!(waiting.front().unwrap().0 > now);
            let last = waiting.back().unwrap().0;
            let shift = anchor_wait_cap(interval, last - now);
            anchor_deadlines(&mut waiting, now, shift);
            assert_eq!(waiting.back().unwrap().0, last);
            assert!(last < now + interval);
            for index in 0..each {
                let due = waiting.front().unwrap().0;
                assert!(take_due(&mut waiting, due) == Some((Shown::Generated(index as usize), 0)));
            }
            assert!(take_due(&mut waiting, last) == Some((Shown::Kept, 0)));
            assert!(waiting.is_empty());
        }
    }
}

#[cfg(test)]
mod dlssg_version_tests {
    use super::{
        LoadedDll, VersionMismatchCheck, file_version, format_version, version_mismatch,
        version_mismatch_warning,
    };

    #[test]
    fn file_version_reads_fixed_file_info() {
        let mut blob = vec![0u8; 4];
        blob.extend_from_slice(&0xFEEF_04BD_u32.to_le_bytes());
        blob.extend_from_slice(&0x0001_0000_u32.to_le_bytes());
        blob.extend_from_slice(&((310u32 << 16) | 9).to_le_bytes());
        blob.extend_from_slice(&((16u32 << 16) | 2).to_le_bytes());
        assert_eq!(file_version(&blob), Some([310, 9, 16, 2]));
    }

    #[test]
    fn format_version_joins_all_four_parts() {
        assert_eq!(format_version([310, 9, 16, 0]), "310.9.16.0");
        assert_eq!(format_version([310, 2, 1, 0]), "310.2.1.0");
        assert_eq!(format_version([3, 7, 20, 4]), "3.7.20.4");
    }

    #[test]
    fn matching_dlss_versions_are_not_mismatched() {
        assert!(!version_mismatch([310, 9, 16, 0], [310, 9, 16, 0]));
        assert!(!version_mismatch([3, 7, 20, 4], [3, 7, 20, 4]));
    }

    #[test]
    fn differing_dlss_and_dlssg_versions_are_mismatched() {
        assert!(version_mismatch([310, 9, 16, 0], [310, 2, 1, 0]));
        assert!(version_mismatch([310, 9, 16, 0], [310, 9, 15, 0]));
        assert!(version_mismatch([310, 9, 16, 0], [310, 9, 16, 1]));
        assert!(version_mismatch([3, 7, 20, 0], [310, 2, 1, 0]));
    }

    #[test]
    fn version_mismatch_warning_names_both_paths_versions_and_remediation() {
        let sr = LoadedDll {
            path: r"Z:\larp\dlss\nvngx_dlss.dll".to_owned(),
            version: [310, 9, 16, 0],
        };
        let fg_old = LoadedDll {
            path: r"C:\windows\system32\nvngx_dlssg.dll".to_owned(),
            version: [310, 2, 1, 0],
        };
        let fg_same = LoadedDll {
            path: r"Z:\larp\dlss\nvngx_dlssg.dll".to_owned(),
            version: [310, 9, 16, 0],
        };

        assert_eq!(
            version_mismatch_warning(&sr, &fg_same, Some(r"Z:\larp\dlss"), true),
            None
        );

        let warned_wine = version_mismatch_warning(&sr, &fg_old, Some(r"Z:\larp\dlss"), true)
            .expect("mismatch warning on Wine");
        assert!(warned_wine.contains("310.9.16.0"), "{warned_wine}");
        assert!(warned_wine.contains("310.2.1.0"), "{warned_wine}");
        assert!(warned_wine.contains(&sr.path), "{warned_wine}");
        assert!(warned_wine.contains(&fg_old.path), "{warned_wine}");
        assert!(warned_wine.contains("0xbad00005"), "{warned_wine}");
        assert!(warned_wine.contains(r"Z:\larp\dlss"), "{warned_wine}");
        assert!(warned_wine.contains("Wine/Proton"), "{warned_wine}");

        let warned_win = version_mismatch_warning(&sr, &fg_old, None, false)
            .expect("mismatch warning on native Windows");
        assert!(warned_win.contains("larp.exe's folder"), "{warned_win}");
        assert!(warned_win.contains("LARP_DLSS_PATH"), "{warned_win}");
        assert!(!warned_win.contains("Wine/Proton"), "{warned_win}");
    }

    #[test]
    fn mismatch_check_caches_present_dll_across_retries_until_companion_loads() {
        use std::cell::Cell;

        let sr = LoadedDll {
            path: r"Z:\larp\dlss\nvngx_dlss.dll".to_owned(),
            version: [310, 9, 16, 0],
        };
        let fg = LoadedDll {
            path: r"C:\windows\system32\nvngx_dlssg.dll".to_owned(),
            version: [310, 2, 1, 0],
        };

        let mut check = VersionMismatchCheck::new();
        let sr_lookups = Cell::new(0usize);
        let fg_lookups = Cell::new(0usize);
        let fg_loaded = Cell::new(false);

        let lookup = |name: &str| match name {
            "nvngx_dlss.dll" => {
                sr_lookups.set(sr_lookups.get() + 1);
                Some(sr.clone())
            }
            "nvngx_dlssg.dll" => {
                fg_lookups.set(fg_lookups.get() + 1);
                fg_loaded.get().then(|| fg.clone())
            }
            other => panic!("unexpected module query: {other}"),
        };

        assert!(check.evaluate(lookup, || panic!("folder queried early"), true).is_none());
        assert!(check.evaluate(lookup, || panic!("folder queried early"), true).is_none());
        assert!(!check.done);
        assert_eq!(sr_lookups.get(), 1);
        assert_eq!(fg_lookups.get(), 2);

        fg_loaded.set(true);
        let (sr_ver, fg_ver, msg) = check
            .evaluate(lookup, || Some(r"Z:\larp\dlss".to_owned()), true)
            .expect("mismatch warning once both DLLs are loaded");
        assert_eq!(sr_ver, [310, 9, 16, 0]);
        assert_eq!(fg_ver, [310, 2, 1, 0]);
        assert!(msg.contains("310.9.16.0") && msg.contains("310.2.1.0"), "{msg}");
        assert!(check.done);
        assert_eq!(sr_lookups.get(), 1);
        assert_eq!(fg_lookups.get(), 3);

        assert!(check.evaluate(lookup, || panic!("folder queried after done"), true).is_none());
        assert_eq!(sr_lookups.get(), 1);
        assert_eq!(fg_lookups.get(), 3);
    }

    #[test]
    fn mismatch_check_does_not_reread_fg_dll_when_sr_is_never_loaded() {
        let fg = LoadedDll {
            path: r"C:\windows\system32\nvngx_dlssg.dll".to_owned(),
            version: [310, 2, 1, 0],
        };

        let mut check = VersionMismatchCheck::new();
        let mut sr_lookups = 0usize;
        let mut fg_lookups = 0usize;

        for _ in 0..8 {
            let res = check.evaluate(
                |name| match name {
                    "nvngx_dlss.dll" => {
                        sr_lookups += 1;
                        None
                    }
                    "nvngx_dlssg.dll" => {
                        fg_lookups += 1;
                        Some(fg.clone())
                    }
                    other => panic!("unexpected module query: {other}"),
                },
                || panic!("folder queried while SR absent"),
                false,
            );
            assert!(res.is_none());
        }

        assert_eq!(sr_lookups, 8);
        assert_eq!(fg_lookups, 1);
        assert!(!check.done);
    }

    #[test]
    fn choice_status_marks_mvfg_builtin_and_skodar_nvidia_lock() {
        let mvfg = super::choice_status_with_vendor(Some(3.0), crate::vendor::AMD, false);
        assert!(mvfg.usable);
        assert_eq!(mvfg.badge, "Built-in");

        let skodar_amd = super::choice_status_with_vendor(Some(5.0), crate::vendor::AMD, false);
        assert!(!skodar_amd.usable);
        assert!(skodar_amd.vendor_locked);
        assert_eq!(skodar_amd.badge, "NVIDIA only");

        let dlss_intel = super::choice_status_with_vendor(Some(1.0), crate::vendor::INTEL, false);
        assert!(!dlss_intel.usable);
        assert!(dlss_intel.vendor_locked);
        assert_eq!(dlss_intel.badge, "NVIDIA only");
    }
}

/// Evaluates whether a `frame_generator` choice (`None` = default, `1` = DLSS,
/// `2` = FSR, `3` = MVFG, `4` = DittoSR, `5` = Skodar, `6` = XeSS) is installed
/// and supported on the active GPU before the user confirms it.
pub fn choice_status(value: Option<f64>) -> crate::vendor::BackendStatus {
    choice_status_with_vendor(value, crate::vendor::vendor(), crate::host::on_wine())
}

fn choice_status_with_vendor(
    value: Option<f64>,
    vendor_id: u32,
    on_wine: bool,
) -> crate::vendor::BackendStatus {
    use crate::vendor::BackendStatus;
    let pick = value.map(|v| v.round() as u32);
    let gpu_name = crate::vendor::name(vendor_id);
    let is_nvidia = on_wine || vendor_id == 0 || vendor_id == crate::vendor::NVIDIA;

    match pick {
        None => {
            let best = if can(Generator::Dlss) {
                Some("DLSS")
            } else if can(Generator::Fsr) {
                Some("FSR")
            } else {
                None
            };
            BackendStatus {
                usable: true,
                installed: true,
                vendor_locked: false,
                badge: "Auto",
                reason: match best {
                    Some(b) => format!("Auto-selects the default frame generator (currently {b})."),
                    None => "Auto-selects DLSS (NVIDIA) or FSR if installed.".to_owned(),
                },
            }
        }
        Some(1) => {
            if !is_nvidia {
                return BackendStatus {
                    usable: false,
                    installed: crate::dlss::model_folder()
                        .is_some_and(|d| std::path::Path::new(&d).join("nvngx_dlssg.dll").is_file()),
                    vendor_locked: true,
                    badge: "NVIDIA only",
                    reason: format!("NVIDIA DLSS Frame Generation is GPU manufacturer locked to NVIDIA RTX 40/50 GPUs (detected: {gpu_name})."),
                };
            }
            match OFFERED[Generator::Dlss.index()].get() {
                Some(Ok(most)) => BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready (NVIDIA)",
                    reason: format!("NVIDIA DLSS Frame Generation ready (up to {}x; NVIDIA RTX GPU only).", most + 1),
                },
                Some(Err(why)) => {
                    let has_dll = crate::dlss::model_folder()
                        .is_some_and(|d| std::path::Path::new(&d).join("nvngx_dlssg.dll").is_file());
                    let badge = if has_dll { "Unavailable (NVIDIA)" } else { "Not installed" };
                    BackendStatus {
                        usable: false,
                        installed: has_dll,
                        vendor_locked: false,
                        badge,
                        reason: format!("DLSS Frame Generation is not available: {why}. Install nvngx_dlssg.dll via Launcher -> Runtime DLLs Manager."),
                    }
                }
                None => {
                    let has_dll = crate::dlss::model_folder()
                        .is_some_and(|d| std::path::Path::new(&d).join("nvngx_dlssg.dll").is_file());
                    BackendStatus {
                        usable: has_dll,
                        installed: has_dll,
                        vendor_locked: false,
                        badge: if has_dll { "Ready (NVIDIA)" } else { "Not installed" },
                        reason: if has_dll {
                            "NVIDIA DLSS Frame Generation DLL found (NVIDIA RTX 40/50 GPU only).".to_owned()
                        } else {
                            "DLSS Frame Generation not there: missing nvngx_dlssg.dll in LARP_DLSS_PATH / dlss\\. Download via Launcher -> Runtime DLLs Manager.".to_owned()
                        },
                    }
                }
            }
        }
        Some(2) => match OFFERED[Generator::Fsr.index()].get() {
            Some(Ok(most)) => BackendStatus {
                usable: true,
                installed: true,
                vendor_locked: false,
                badge: "Ready",
                reason: format!("AMD FidelityFX FSR Frame Generation ready ({}x; works on any DX12 GPU).", most + 1),
            },
            Some(Err(why)) => BackendStatus {
                usable: false,
                installed: false,
                vendor_locked: false,
                badge: "Not installed",
                reason: format!("FSR Frame Generation not there: {why}. Download AMD FidelityFX FSR DLLs via Launcher -> Runtime DLLs Manager."),
            },
            None => {
                let has_dll = crate::ffx::fsr_fg_files_present();
                BackendStatus {
                    usable: has_dll,
                    installed: has_dll,
                    vendor_locked: false,
                    badge: if has_dll { "Ready" } else { "Not installed" },
                    reason: if has_dll {
                        "AMD FidelityFX FSR Frame Generation DLLs found (Any DX12 GPU).".to_owned()
                    } else {
                        "FSR Frame Generation not there: missing fsr\\amd_fidelityfx_framegeneration_dx12.dll (or LARP_FSR_PATH). Download via Launcher -> Runtime DLLs Manager.".to_owned()
                    },
                }
            }
        },
        Some(3) => match OFFERED[Generator::Mvfg.index()].get() {
            Some(Err(why)) => BackendStatus {
                usable: false,
                installed: true,
                vendor_locked: false,
                badge: "Unavailable",
                reason: format!("MVFG unavailable: {why}"),
            },
            _ => BackendStatus {
                usable: true,
                installed: true,
                vendor_locked: false,
                badge: "Built-in",
                reason: "Built-in Motion-Vector Frame Generation (no external DLLs needed; works on any DX12 GPU, up to 4x).".to_owned(),
            },
        },
        Some(4) => match OFFERED[Generator::Ditto.index()].get() {
            Some(Ok(_)) => BackendStatus {
                usable: true,
                installed: true,
                vendor_locked: false,
                badge: "Ready",
                reason: "DittoSR Frame Generation ready (Any DX12 GPU).".to_owned(),
            },
            Some(Err(why)) => BackendStatus {
                usable: false,
                installed: false,
                vendor_locked: false,
                badge: "Not installed",
                reason: format!("DittoSR Frame Generation not there: {why}. Download DittoSR via Launcher -> Runtime DLLs Manager."),
            },
            None => {
                let has_dll = crate::ffx::ditto_files_present();
                BackendStatus {
                    usable: has_dll,
                    installed: has_dll,
                    vendor_locked: false,
                    badge: if has_dll { "Ready" } else { "Not installed" },
                    reason: if has_dll {
                        "DittoSR DLL found (Any DX12 GPU).".to_owned()
                    } else {
                        "DittoSR Frame Generation not there: missing dittosr\\amd_fidelityfx_dx12.dll (or LARP_DITTOSR_PATH). Download via Launcher -> Runtime DLLs Manager.".to_owned()
                    },
                }
            }
        },
        Some(5) => {
            if !is_nvidia {
                return BackendStatus {
                    usable: false,
                    installed: crate::skodar::files_present().is_ok(),
                    vendor_locked: true,
                    badge: "NVIDIA only",
                    reason: format!("Skodar (Streamline DLSS Frame Generation) is GPU manufacturer locked to NVIDIA RTX GPUs (detected: {gpu_name})."),
                };
            }
            if crate::skodar::ready() {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready (NVIDIA)",
                    reason: "Skodar (Streamline DLSS Frame Generation) is active (NVIDIA RTX GPU only).".to_owned(),
                }
            } else {
                match crate::skodar::files_present() {
                    Ok(()) => BackendStatus {
                        usable: true,
                        installed: true,
                        vendor_locked: false,
                        badge: "Restart req. (NV)",
                        reason: "Skodar Streamline DLLs installed (NVIDIA RTX GPU only). Selecting requires a game restart to initialize Streamline.".to_owned(),
                    },
                    Err(why) => BackendStatus {
                        usable: false,
                        installed: false,
                        vendor_locked: false,
                        badge: "Not installed",
                        reason: format!("Skodar (Streamline FG) not installed: {why}. Download NVIDIA Streamline SDK + DLSS DLLs in Launcher -> Runtime DLLs Manager."),
                    },
                }
            }
        }
        Some(6) => match crate::xefg::available() {
            Ok(()) => BackendStatus {
                usable: true,
                installed: true,
                vendor_locked: false,
                badge: if crate::xefg::presents() { "Ready" } else { "Restart req." },
                reason: "Intel XeSS Frame Generation DLLs installed (Any DX12 GPU; 3x-4x native on Intel Arc). Selecting takes effect on restart.".to_owned(),
            },
            Err(why) => BackendStatus {
                usable: false,
                installed: false,
                vendor_locked: false,
                badge: "Not installed",
                reason: format!("Intel XeSS Frame Generation not installed: {why}. Download Intel XeSS SDK via Launcher -> Runtime DLLs Manager."),
            },
        },
        Some(_) => BackendStatus {
            usable: true,
            installed: true,
            vendor_locked: false,
            badge: "Ready",
            reason: String::new(),
        },
    }
}

/// Camera and input layout sample carrying the input-copy generation across
/// frames (`50-larp-nerr 0e8c2d3`) so even same-size upscaler replacements
/// trigger `CameraReset::InputLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CameraReset {
    Title,
    FirstFrame,
    InputLayout,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraSample {
    pub(crate) generation: u64,
    pub(crate) extents: [[u32; 2]; 3],
    pub(crate) depth_inverted: bool,
    pub(crate) vectors_jittered: bool,
}

impl CameraSample {
    #[allow(dead_code)]
    pub(crate) fn reset(self, previous: Option<Self>, title_reset: bool) -> Option<CameraReset> {
        if title_reset {
            return Some(CameraReset::Title);
        }
        let Some(old) = previous else {
            return Some(CameraReset::FirstFrame);
        };
        if self.generation != old.generation
            || self.extents != old.extents
            || self.depth_inverted != old.depth_inverted
            || self.vectors_jittered != old.vectors_jittered
        {
            return Some(CameraReset::InputLayout);
        }
        None
    }
}

#[cfg(test)]
mod fg_mv_and_generation_tests {
    use super::{CameraReset, CameraSample, ngx_motion_params, normalized_mv_scale, parse_dlssg_pixel_units};

    #[test]
    fn fg_normalizes_signed_pixel_motion_in_the_vector_grid() {
        let render = [2560, 1440];
        let display = [3840, 2160];
        let scale = normalized_mv_scale([1.0, -1.0], render);
        assert_eq!([scale[0] * 640.0, scale[1] * 360.0], [0.25, -0.25]);
        assert_eq!(normalized_mv_scale([3840.0, -2160.0], display), [1.0, -1.0]);
        assert_eq!(normalized_mv_scale([0.0; 2], display), [1.0 / 3840.0, 1.0 / 2160.0]);
        assert_eq!(normalized_mv_scale([f32::NAN, f32::INFINITY], display), [1.0 / 3840.0, 1.0 / 2160.0]);
    }

    #[test]
    fn ngx_motion_params_supports_default_normalized_and_pixel_ab_units() {
        assert!(!parse_dlssg_pixel_units(None));
        for off in ["", "0", "off", " FALSE ", "no"] {
            assert!(!parse_dlssg_pixel_units(Some(off)), "{off:?}");
        }
        for on in ["1", "on", " TRUE ", "yes"] {
            assert!(parse_dlssg_pixel_units(Some(on)), "{on:?}");
        }

        let render = [1600, 900];
        let mv_size = [1280, 720];
        let jitter = [0.25, -0.375];
        assert_eq!(
            ngx_motion_params([-640.0, 360.0], mv_size, render, jitter, false),
            [
                (c"DLSSG.JitterOffsetX", 2.0 * 0.25 / 1600.0),
                (c"DLSSG.JitterOffsetY", -2.0 * -0.375 / 900.0),
                (c"DLSSG.MvecScaleX", -0.5),
                (c"DLSSG.MvecScaleY", 0.5),
            ]
        );
        assert_eq!(
            ngx_motion_params([0.0, f32::NAN], mv_size, [0, 0], jitter, false),
            [
                (c"DLSSG.JitterOffsetX", 0.5),
                (c"DLSSG.JitterOffsetY", 0.75),
                (c"DLSSG.MvecScaleX", 1.0 / 1280.0),
                (c"DLSSG.MvecScaleY", 1.0 / 720.0),
            ]
        );
        assert_eq!(
            ngx_motion_params([-640.0, 360.0], mv_size, render, jitter, true),
            [
                (c"DLSSG.JitterOffsetX", 0.25),
                (c"DLSSG.JitterOffsetY", -0.375),
                (c"DLSSG.MvecScaleX", -640.0),
                (c"DLSSG.MvecScaleY", 360.0),
            ]
        );
        assert_eq!(
            ngx_motion_params([0.0, f32::INFINITY], [0, 0], [0, 0], jitter, true),
            [
                (c"DLSSG.JitterOffsetX", 0.25),
                (c"DLSSG.JitterOffsetY", -0.375),
                (c"DLSSG.MvecScaleX", 1.0),
                (c"DLSSG.MvecScaleY", 1.0),
            ]
        );
    }

    #[test]
    fn camera_sample_generation_resets_same_size_replacement() {
        let extents = [[1920, 1080], [1920, 1080], [2560, 1440]];
        let a = CameraSample { generation: 7, extents, depth_inverted: true, vectors_jittered: false };
        assert_eq!(a.reset(None, false), Some(CameraReset::FirstFrame));
        assert_eq!(a.reset(Some(a), false), None);
        assert_eq!(a.reset(Some(a), true), Some(CameraReset::Title));
        let recreated = CameraSample { generation: 8, ..a };
        assert_eq!(recreated.reset(Some(a), false), Some(CameraReset::InputLayout));
        assert_eq!(recreated.reset(Some(recreated), false), None);
    }

    #[test]
    fn drain_treats_device_removed_as_unreached_and_caches_timeout() {
        use super::{Drained, Mutex, fence_device_removed, fence_done_reached, take_drained, wait_for_lists};
        use std::sync::Arc;
        use std::time::Duration;

        assert!(fence_device_removed(u64::MAX));
        assert!(!fence_done_reached(u64::MAX, 0));
        assert!(fence_done_reached(0, 0));
        assert!(fence_done_reached(6, 5));

        let res = Arc::new(());
        let weak = Arc::downgrade(&res);
        let slot = Mutex::new(Some((res, None::<(u64, Drained)>)));
        let mut sleeps = 0u32;
        assert!(take_drained(&slot, |(_, def)| {
            assert!(slot.try_lock().is_ok());
            let out = wait_for_lists(7, def, || 5, || sleeps += 1, Duration::from_millis(2));
            assert_eq!(out, Drained::TimedOut);
            out
        }).is_err());
        assert!(sleeps >= 1);
        // Second attempt at the same target returns cached timeout without sleeping again.
        assert!(take_drained(&slot, |(_, def)| {
            wait_for_lists(7, def, || 6, || panic!("must not re-sleep"), Duration::from_secs(10))
        }).is_err());
        assert!(weak.upgrade().is_some());
        // Device removal (`u64::MAX`) never drains.
        assert_eq!(
            wait_for_lists(0, &mut None, || u64::MAX, || panic!("no sleep"), Duration::from_secs(1)),
            Drained::DeviceRemoved
        );
        drop(take_drained(&slot, |(_, def)| {
            wait_for_lists(7, def, || 7, || panic!("already reached"), Duration::from_secs(1))
        }).unwrap().unwrap());
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn skodar_hudless_ring_sizes_to_mfg_factor_on_low_vram() {
        assert_eq!(super::skodar_hudless_ring_len(8151, 1), 4);
        assert_eq!(super::skodar_hudless_ring_len(8151, 2), 4);
        assert_eq!(super::skodar_hudless_ring_len(8151, 3), 4);
        assert_eq!(super::skodar_hudless_ring_len(8151, 4), 5);
        assert_eq!(super::skodar_hudless_ring_len(8151, 5), 6);
        assert_eq!(super::skodar_hudless_ring_len(12288, 1), 6);
        assert_eq!(super::skodar_hudless_ring_len(0, 1), 6);
    }

    #[test]
    fn skodar_dual_slot_quarantine_and_camera_cut_jitter_helpers() {
        let mut q = super::SkodarSlotQuarantine { busy_until: Vec::new(), pending_slot: None };
        q.reset(4);
        q.claim(0);
        q.claim(1);
        assert_eq!(q.busy_until[0], super::SkodarSlotQuarantine::QUARANTINED);
        q.finish_signal(42);
        assert_eq!(q.busy_until[0], 42);
        assert_eq!(q.busy_until[1], 42);
        assert!(!super::is_camera_cut([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]));
        assert!(super::is_camera_cut([0.0; 3], [10.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]));
        assert!(super::is_camera_cut([0.0; 3], [0.0; 3], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]));
        assert!(super::kept_reset(true, false));
        assert!(!super::kept_reset(false, false));
        assert_eq!(super::sanitize_fg_jitter([0.25, f32::NAN]), [0.25, 0.0]);
        assert_eq!(super::sanitize_fg_jitter([9.0, -0.5]), [0.0, -0.5]);
    }

    #[test]
    fn precreate_state_blocks_duplicate_for_active_feature() {
        let mut st = super::PrecreateState::new();
        let wanted = super::Made {
            generator: super::Generator::Dlss,
            picture: (2560, 1440, 28),
            render: [1712, 960],
            flags: 0,
        };
        assert!(st.begin(wanted));
        st.inflight = None;
        st.active_for = Some(wanted);
        assert!(!st.begin(wanted));
        st.clear();
        assert_eq!(st.active_for, None);
        assert!(st.begin(wanted));
    }

    #[test]
    fn plane_copy_layout_ignores_placement_but_not_subresources() {
        use super::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, plane_copy_desc};
        let mut d = D3D12_RESOURCE_DESC { MipLevels: 1, ..Default::default() };
        let copy = plane_copy_desc(d);
        d.Alignment = 65536;
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        assert_eq!(copy, plane_copy_desc(d));
        d.MipLevels = 2;
        assert_ne!(copy, plane_copy_desc(d));
    }

    #[test]
    fn midframe_shallow_queue_sent_anchor_and_stale_drop() {
        use super::{
            Anchor, Crossing, Midframe, OBSERVE_STALE, Shown, VecDeque, anchor_wait_cap, anchor_wait_limit,
            armed_deadlines, crossing, queue_time,
        };
        use std::time::{Duration, Instant};

        let us = Duration::from_micros;
        let ms = Duration::from_millis;
        let step = us(16_000);
        let present = Instant::now();
        let anchor = Anchor { value: 7, since: present, sent: present + us(6_500) };
        assert_eq!(queue_time(us(7_500), &anchor), us(1_000));
        assert_eq!(crossing(Some((true, us(2_000))), step), Crossing::Shallow);
        assert_eq!(crossing(Some((false, us(2_000))), step), Crossing::Wait);
        assert_eq!(crossing(Some((false, us(8_000))), step), Crossing::Inject);
        assert_eq!(crossing(None, step), Crossing::Inject);

        let mut waiting = VecDeque::from([(present + step, Shown::Kept)]);
        assert!(armed_deadlines(&mut waiting, present, us(7_500), us(1_000), step));
        assert_eq!(waiting.back().unwrap().0.duration_since(present), us(23_500));

        let mut waiting = VecDeque::from([(present + step, Shown::Kept)]);
        assert!(!armed_deadlines(&mut waiting, present, us(16_500), us(10_000), step));
        assert_eq!(waiting.back().unwrap().0.duration_since(present), us(32_500));

        let most = anchor_wait_cap(ms(33), ms(16));
        assert_eq!(anchor_wait_limit(ms(33), most, false), most);
        assert_eq!(anchor_wait_limit(ms(33), most, true), ms(250));
        assert_eq!(anchor_wait_limit(ms(100), ms(45), true), ms(400));

        let mut mid = Midframe::new();
        let target = mid.arm_for_next_frame(200, 1);
        assert!(target > 0);
        mid.push_observe(10, present, true, false);
        // `u64::MAX` must not record completion; after 1 s it expires unrecorded.
        mid.drain_completed_at(u64::MAX, present + ms(5), step);
        assert_eq!(mid.observe.len(), 1);
        mid.drain_completed_at(u64::MAX, present + OBSERVE_STALE, step);
        assert!(mid.observe.is_empty());
        assert!(!mid.shallow_queue);
        assert_eq!(mid.target_for_present(target), target);

        mid.push_observe(11, present, true, false);
        mid.drain_completed_at(11, present + ms(2), step);
        assert_eq!(mid.target_for_present(target), 0);
        mid.push_observe(12, present + ms(20), true, false);
        mid.drain_completed_at(12, present + ms(32), step);
        assert_eq!(mid.target_for_present(target), target);
        mid.note_queue_depth(ms(1), step);
        mid.reset_for_mode_switch();
        assert_eq!(mid.target_for_present(target), target);
    }

    #[test]
    fn vblank_pace_is_opt_in_fsr_2x_fixed_refresh_only() {
        use super::{Generator, vblank_pace_allowed, vblank_steps};
        use std::time::Duration;
        assert!(vblank_pace_allowed(true, Generator::Fsr, 1, false));
        assert!(!vblank_pace_allowed(false, Generator::Fsr, 1, false));
        assert!(!vblank_pace_allowed(true, Generator::Fsr, 1, true));
        assert!(!vblank_pace_allowed(true, Generator::Fsr, 2, false));
        assert!(!vblank_pace_allowed(true, Generator::Dlss, 1, false));
        let blank_120 = Duration::from_secs(1) / 120;
        assert_eq!(vblank_steps(Duration::from_millis(33), blank_120), (2, 1));
        assert_eq!(vblank_steps(Duration::from_millis(12), blank_120), (0, 0));
    }

    #[test]
    fn pacer_timer_and_spin_bounds() {
        use super::{
            Duration, Generator, Instant, PacerTimer, SMALL_CARD_MB, parse_fg_spin_us,
            retain_when_off, should_release_off_resources,
        };
        assert_eq!(parse_fg_spin_us(None), 750);
        assert_eq!(parse_fg_spin_us(Some("bad")), 750);
        assert_eq!(parse_fg_spin_us(Some("0")), 0);
        assert_eq!(parse_fg_spin_us(Some(" 1200 ")), 1200);
        assert_eq!(parse_fg_spin_us(Some("9999")), 3000);
        assert!(retain_when_off(Some(Generator::Skodar)));
        assert!(!retain_when_off(Some(Generator::Fsr)));
        assert!(!retain_when_off(None));
        assert!(!should_release_off_resources(Some(Generator::Skodar), SMALL_CARD_MB));
        assert!(!should_release_off_resources(Some(Generator::Skodar), 16 * 1024));
        assert!(should_release_off_resources(Some(Generator::Skodar), SMALL_CARD_MB - 1));
        assert!(should_release_off_resources(Some(Generator::Skodar), 0));
        assert!(should_release_off_resources(Some(Generator::Fsr), 16 * 1024));
        assert!(should_release_off_resources(None, 16 * 1024));
        assert!(super::should_release_on_switch(true, 16 * 1024, false));
        assert!(super::should_release_on_switch(false, 16 * 1024, true));
        assert!(!super::should_release_on_switch(false, 16 * 1024, false));
        assert!(super::should_release_on_switch(true, SMALL_CARD_MB - 1, false));
        if let Some(timer) = PacerTimer::new() {
            timer.wake();
            let far = Instant::now() + Duration::from_secs(5);
            assert!(timer.wait_until(far));
            assert!(Instant::now() < far);
        }
    }

    #[test]
    fn midframe_packed_skips_disabled_and_isolates_epochs() {
        use super::{
            Acquire, AtomicU64, Midframe, MidframePacked, MidframeState, disable_midframe_word,
            disarm_midframe_injection_word, midframe_finish_frame, midframe_record_lists,
            midframe_record_lists_after_load,
        };

        let word = AtomicU64::new(0);
        assert_eq!(MidframePacked::decode(word.load(Acquire)).state, MidframeState::Disabled);
        // While disabled, recording lists does nothing and leaves list count at 0.
        assert_eq!(midframe_record_lists(&word, 25), None);
        assert_eq!(MidframePacked::decode(word.load(Acquire)).lists, 0);

        // Seed 200 lists in EMA, arm next frame -> Armed(100), lists reset to 0.
        let mut mid = Midframe::new();
        assert_eq!(mid.arm_for_next_frame(200, 1), 100);
        let state = midframe_finish_frame(&word, &mut mid, 1, true);
        assert_eq!(state, MidframeState::Armed(100));
        let initial = MidframePacked::decode(word.load(Acquire));
        assert_eq!(initial.lists, 0);

        // Accumulate below threshold, then cross threshold -> returns (total, epoch).
        assert_eq!(midframe_record_lists(&word, 60), None);
        let hit = midframe_record_lists(&word, 45).expect("crossed target 100");
        assert_eq!(hit, (105, initial.epoch));

        // Disarming same epoch transitions Armed -> Counting while keeping list count.
        assert!(disarm_midframe_injection_word(&word, Some(initial.epoch)));
        let disarmed = MidframePacked::decode(word.load(Acquire));
        assert_eq!(disarmed.state, MidframeState::Counting);
        assert_eq!(disarmed.lists, 105);
        assert!(!disarm_midframe_injection_word(&word, Some(initial.epoch)));

        // Paused submitter with stale epoch snapshot cannot contaminate after disable + rollover.
        disable_midframe_word(&word);
        let next_state = midframe_finish_frame(&word, &mut mid, 1, false);
        assert_eq!(next_state, MidframeState::Counting);
        assert_eq!(midframe_record_lists_after_load(&word, initial, 50), None);
        assert_eq!(MidframePacked::decode(word.load(Acquire)).lists, 0);
    }

    #[test]
    fn dlss_history_caps_cadence_at_500ms_and_resets_only_picture_one() {
        use super::{DlssHistory, Duration, Generator, Instant, frame_reset};
        let ms = Duration::from_millis;
        let mut history = DlssHistory::default();
        let mut now = Instant::now();
        assert!(frame_reset(Generator::Dlss, &mut history, now, true).0);
        for expected in [1, 1, 0, 0] {
            now += ms(300);
            assert_eq!(frame_reset(Generator::Dlss, &mut history, now, false).ngx_value(1), expected);
        }
        assert_eq!(history.usual, ms(300));
        now += ms(500);
        assert_eq!(frame_reset(Generator::Dlss, &mut history, now, false).ngx_value(1), 0);
        let usual = history.usual;
        now += ms(600);
        let reset = frame_reset(Generator::Dlss, &mut history, now, false);
        assert_eq!(reset.ngx_value(1), 1);
        assert_eq!(reset.ngx_value(2), 0);
        assert_eq!(history.usual, usual);
    }

    #[test]
    fn idle_pause_platform_remake_and_surplus_copy_trim() {
        use super::{KEEP_IDLE_COPIES, idle_step, remakes_after, surplus_copies};
        let (mut paused, mut frames) = (false, 0);
        let mut seen = Vec::new();
        for has in [false, false, false, false, true, false, true] {
            (frames, paused) = idle_step(paused, frames, has, 3);
            seen.push(paused);
        }
        assert_eq!(seen, [false, false, true, true, false, false, false]);
        assert!(remakes_after(true, false, true));
        assert!(!remakes_after(true, true, true));
        assert!(!remakes_after(false, false, true));
        assert!(!remakes_after(true, false, false));

        let pool = [(false, 1), (true, 0), (true, 1), (true, 1), (false, 1), (true, 1), (true, 1), (true, 0)];
        assert_eq!(surplus_copies(&pool, false), vec![1, 7]);
        let under = surplus_copies(&pool, true);
        assert_eq!(under, vec![1, 6, 7]);
        let kept_idle = pool.iter().enumerate().filter(|(i, (idle, _))| *idle && !under.contains(i)).count();
        assert_eq!(kept_idle, KEEP_IDLE_COPIES);
    }

    #[test]
    fn world_draw_hysteresis_and_combined_idle_pause_avoid_map_flap() {
        use super::{IDLE_FRAMES, WorldDrawHysteresis, idle_pause_step};
        let mut w = WorldDrawHysteresis::new(false);
        let go = |w: &mut WorldDrawHysteresis, n: u32, draws: &[u64]| -> Vec<bool> {
            (0..n).map(|i| w.observe(draws[i as usize % draws.len()])).collect()
        };
        assert!(go(&mut w, 29, &[4000]).iter().all(|is| !is));
        assert!(go(&mut w, 1, &[4000])[0]);
        // Open map hovers around 150-210 draws: stays active with zero flapping.
        assert!(go(&mut w, 998, &[190, 210, 150, 180, 199, 200]).iter().all(|is| *is));
        // Sustained menu/map (<200 draws) pauses on frame 30.
        assert!(go(&mut w, 29, &[60]).iter().all(|is| *is));
        assert!(go(&mut w, 100, &[60]).iter().all(|is| !is));
        // Ends on 190 (< 200) so `other` resets to 0 before the 29+1 exit-to-world check.
        assert!(go(&mut w, 999, &[190, 210]).iter().all(|is| !is));
        // Exiting back to world requires 30 steady frames >= 200 draws.
        assert!(go(&mut w, 29, &[4000]).iter().all(|is| !is));
        assert!(go(&mut w, 1, &[4000])[0]);

        // Starting active in gameplay keeps frame 1 active, ignores 1-frame low-draw spike,
        // and does not prematurely latch `no_input_paused` across a draw-triggered pause.
        let mut world = WorldDrawHysteresis::new(true);
        let mut idle_frames = 0;
        let mut paused;
        (idle_frames, paused) = idle_pause_step(idle_frames, &mut world, true, 60, IDLE_FRAMES);
        assert!(!paused);
        for _ in 0..28 {
            (idle_frames, paused) = idle_pause_step(idle_frames, &mut world, true, 120, IDLE_FRAMES);
            assert!(!paused);
        }
        (idle_frames, paused) = idle_pause_step(idle_frames, &mut world, true, 120, IDLE_FRAMES);
        assert!(paused);
        assert_eq!(idle_frames, 0);
        // Single missing-input frame while draw-paused must not latch no-input streak.
        (idle_frames, paused) = idle_pause_step(idle_frames, &mut world, false, 120, IDLE_FRAMES);
        assert!(paused);
        assert_eq!(idle_frames, 1);
        for _ in 0..29 {
            (idle_frames, paused) = idle_pause_step(idle_frames, &mut world, true, 4000, IDLE_FRAMES);
            assert!(paused);
        }
        (idle_frames, paused) = idle_pause_step(idle_frames, &mut world, true, 4000, IDLE_FRAMES);
        assert!(!paused);
        assert_eq!(idle_frames, 0);
    }

    #[test]
    fn sl_pause_settle_fires_once_on_active_to_paused_edge() {
        use super::{AtomicBool, should_settle_sl_pause};
        let was_on = AtomicBool::new(false);
        assert!(!should_settle_sl_pause(&was_on, false, true));
        assert!(!should_settle_sl_pause(&was_on, true, false));
        assert!(should_settle_sl_pause(&was_on, false, true));
        // Repeated paused frames must not settle again.
        assert!(!should_settle_sl_pause(&was_on, false, true));
        // Failed drain/device loss clears SL_WAS_ON without settling.
        assert!(!should_settle_sl_pause(&was_on, true, false));
        assert!(!should_settle_sl_pause(&was_on, false, false));
        assert!(!should_settle_sl_pause(&was_on, false, true));
    }

    #[test]
    fn skodar_resets_once_on_fallback_cut_or_gap() {
        use super::{View, skodar_camera_step};
        let v = |tx: f64| View {
            to_clip: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            from_clip: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            to_world: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [tx, 0.0, 0.0, 1.0]],
            from_world: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [-tx, 0.0, 0.0, 1.0]],
            near: 0.1,
            far: 1000.0,
            fov: 1.0,
            aspect: 16.0 / 9.0,
        };
        let a = v(0.0);
        let b = v(1.0);
        assert!(skodar_camera_step(None, None, false, false).1);
        assert!(skodar_camera_step(None, Some(a), false, false).1);
        assert!(skodar_camera_step(Some(Some(a)), None, false, false).1);
        assert!(!skodar_camera_step(Some(None), None, false, false).1);
        assert!(skodar_camera_step(Some(None), None, false, true).1);
        assert!(skodar_camera_step(Some(Some(a)), Some(b), true, false).1);
        assert!(skodar_camera_step(Some(Some(a)), Some(b), false, true).1);
        assert!(!skodar_camera_step(Some(Some(a)), Some(b), false, false).1);
    }

    #[test]
    fn xefg_stale_viewport_camera_keeps_valid_pose_lens_or_previous_camera() {
        use super::{Camera, XEFG_IDENTITY_4X4, resolve_xefg_camera};
        let valid_matrix = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [10.0, 20.0, 30.0, 1.0],
        ];
        let planes = [0.1f32, 1000.0];
        let fov = 60.0f32.to_radians();
        let exact = Camera { matrix: valid_matrix, near: 0.1, far: 1000.0, fov_degrees: 60.0, aspect: 16.0 / 9.0 };
        let (mat_exact, fb_exact) = resolve_xefg_camera(Some(&exact), planes, fov, [2560, 1440], true, None);
        assert!(!fb_exact);
        let (view_exact, proj_exact) = mat_exact.expect("exact camera");
        assert!((view_exact[3][0] + 10.0).abs() < 1e-4);

        let assert_mat4_close = |a: [[f32; 4]; 4], b: [[f32; 4]; 4]| {
            for r in 0..4 {
                for c in 0..4 {
                    assert!(
                        (a[r][c] - b[r][c]).abs() < 1e-5,
                        "mat[{r}][{c}] mismatch: {} vs {}",
                        a[r][c],
                        b[r][c]
                    );
                }
            }
        };

        // Stale viewport lens (wrong near/far/fov) keeps the live pose and uses dispatch lens.
        let stale_lens = Camera { matrix: valid_matrix, near: 1.0, far: 500.0, fov_degrees: 45.0, aspect: 0.0 };
        let (mat_stale, fb_stale) = resolve_xefg_camera(Some(&stale_lens), planes, fov, [2560, 1440], true, None);
        assert!(fb_stale);
        let (view_stale, proj_stale) = mat_stale.expect("stale lens camera");
        assert_mat4_close(view_stale, view_exact);
        assert_mat4_close(proj_stale, proj_exact);

        // Missing viewport record reuses previous valid camera instead of IDENTITY.
        let (mat_prev, fb_prev) = resolve_xefg_camera(None, planes, fov, [2560, 1440], true, mat_exact);
        assert!(fb_prev);
        assert_eq!(mat_prev, mat_exact);

        // Missing viewport record with no history builds a valid dispatch projection instead of IDENTITY.
        let (mat_synth, fb_synth) = resolve_xefg_camera(None, planes, fov, [2560, 1440], true, None);
        assert!(fb_synth);
        let (view_synth, proj_synth) = mat_synth.expect("synthesized projection");
        assert_eq!(view_synth, XEFG_IDENTITY_4X4);
        assert_ne!(proj_synth, XEFG_IDENTITY_4X4);
        assert_mat4_close(proj_synth, proj_exact);
    }

    #[test]
    fn dlss_fg_copy_sets_and_precreate_respect_low_vram_and_stale_cancel() {
        use super::{
            COPY_SETS, COPY_SETS_MOST, Generator, Made, PrecreateState, copy_sets_cap,
            parse_free_only_override, precreate_headroom_ok,
        };
        let gb = 1u64 << 30;
        let mb = 1u64 << 20;
        assert_eq!(parse_free_only_override(None), None);
        assert_eq!(parse_free_only_override(Some("0")), Some(false));
        assert_eq!(parse_free_only_override(Some("1")), Some(true));
        // Auto caps to COPY_SETS (4) on <10 GiB or <1 GiB free headroom.
        assert_eq!(copy_sets_cap(1, None, 12288, Some((11 * gb, 2 * gb))), 1);
        assert_eq!(copy_sets_cap(COPY_SETS, None, 8151, Some((7 * gb, 4 * gb))), COPY_SETS);
        assert_eq!(copy_sets_cap(COPY_SETS, None, 12288, Some((11 * gb, 10 * gb + mb))), COPY_SETS);
        assert_eq!(copy_sets_cap(COPY_SETS, None, 12288, Some((11 * gb, 8 * gb))), COPY_SETS_MOST);
        assert_eq!(copy_sets_cap(COPY_SETS, Some(true), 8151, Some((7 * gb, 7 * gb))), COPY_SETS_MOST);
        assert_eq!(copy_sets_cap(COPY_SETS, Some(false), 16384, Some((15 * gb, 2 * gb))), COPY_SETS);
        // Precreate headroom gate: 768 MiB on <10 GiB, 512 MiB on >=10 GiB.
        assert!(!precreate_headroom_ok(8151, Some((7 * gb, 7 * gb - 700 * mb))));
        assert!(precreate_headroom_ok(8151, Some((7 * gb, 7 * gb - 800 * mb))));
        assert!(!precreate_headroom_ok(12288, Some((11 * gb, 11 * gb - 400 * mb))));
        assert!(precreate_headroom_ok(12288, Some((11 * gb, 11 * gb - 600 * mb))));
        assert!(precreate_headroom_ok(8151, None));
        // Turning FG off while pre-create fails/finishes must not latch failed_for permanently.
        let dlss = Made { generator: Generator::Dlss, picture: (1920, 1080, 24), render: [1280, 720], flags: 0 };
        let mut st = PrecreateState::new();
        assert!(st.begin(dlss));
        assert!(!st.finish_checked(dlss, None, false));
        assert_eq!(st.failed_for, None);
        assert!(st.begin(dlss));
        // Skip log is rate-limited (1st + every 256th).
        assert!(super::precreate_should_log_skip(1));
        assert!(!super::precreate_should_log_skip(2));
        assert!(!super::precreate_should_log_skip(255));
        assert!(super::precreate_should_log_skip(256));
    }

    #[test]
    fn dlss_fg_precreate_state_machine() {
        use super::{Generator, Made, PrecreateState};

        let dlss = Made { generator: Generator::Dlss, picture: (1920, 1080, 24), render: [1280, 720], flags: 0 };
        let fsr = Made { generator: Generator::Fsr, picture: (1920, 1080, 24), render: [1280, 720], flags: 0 };
        let zero = Made { generator: Generator::Dlss, picture: (0, 1080, 24), render: [1280, 720], flags: 0 };

        let mut st = PrecreateState::new();
        assert!(!st.begin(fsr));
        assert!(!st.begin(zero));
        assert!(st.begin(dlss));
        assert!(!st.begin(dlss));
        st.finish(dlss, None);
        assert!(!st.begin(dlss));
        st.clear();
        assert!(st.begin(dlss));
        st.finish(dlss, None);
        assert_eq!(st.inflight, None);
        assert!(st.take_ready(dlss).is_none());
    }

    #[test]
    fn stopped_dlss_lists_wait_for_the_last_signal() {
        use super::{completion, take_stopped_lists};
        use std::sync::Arc;
        let mut lists = vec![Arc::new(1), Arc::new(2)];
        let refs = [Arc::downgrade(&lists[0]), Arc::downgrade(&lists[1])];
        for value in [0, 1, u64::MAX] {
            assert!(completion(value).and_then(|done| take_stopped_lists(done, 2, &mut lists)).is_none());
            assert_eq!(lists.len(), 2);
        }
        let detached = take_stopped_lists(completion(2).unwrap(), 2, &mut lists).unwrap();
        assert!(lists.is_empty());
        assert!(refs.iter().all(|r| r.upgrade().is_some()));
        drop(detached);
        assert!(refs.iter().all(|r| r.upgrade().is_none()));
    }

    #[test]
    fn ngx_feature_not_supported_triggers_immediate_give_up() {
        use super::{NGX_FEATURE_NOT_SUPPORTED, NGX_INVALID_PARAMETER, PLATFORM_ERROR, ngx_feature_not_supported};
        assert!(ngx_feature_not_supported(NGX_FEATURE_NOT_SUPPORTED));
        assert!(ngx_feature_not_supported(0xBAD0_0001));
        assert!(!ngx_feature_not_supported(NGX_INVALID_PARAMETER));
        assert!(!ngx_feature_not_supported(PLATFORM_ERROR));
        assert!(!ngx_feature_not_supported(0));
    }
}

/// Rest state of private depth/motion-vector guide copies between command lists.
pub(crate) const GUIDE_REST_STATE: D3D12_RESOURCE_STATES = INPUT_REST;

/// Depth and motion-vector guide copies leased for DLSS 5 Neural Rendering.
pub(crate) struct DlssNrGuides {
    pub(crate) depth: ID3D12Resource,
    pub(crate) vectors: ID3D12Resource,
    pub(crate) lease: CopyLease,
}

/// Borrows (`consume == false`, keeping `SUBMITTED` intact for Streamline FG / XeFG)
/// or takes (`consume == true`, preventing stale guides when FG is off) the latest
/// copied depth and motion-vector textures in [`GUIDE_REST_STATE`].
pub(crate) fn peek_for_dlssnr(consume: bool) -> Option<DlssNrGuides> {
    let mut slot = held(&SUBMITTED);
    if consume {
        let taken = slot.take()?;
        return Some(DlssNrGuides {
            depth: taken.copies.depth.clone(),
            vectors: taken.copies.vectors.clone(),
            lease: CopyLease { _copies: taken.copies },
        });
    }
    let borrowed = slot.as_ref()?;
    Some(DlssNrGuides {
        depth: borrowed.copies.depth.clone(),
        vectors: borrowed.copies.vectors.clone(),
        lease: CopyLease { _copies: borrowed.copies.clone() },
    })
}

/// Safely retires DLSS guide-copy textures when FG and XeFG are both off so
/// disabling DLSS 5 Neural Rendering returns guide VRAM to `0 B`.
pub(crate) fn trim_idle_copies_if_fg_off() {
    if armed() || asked() != 0 || crate::xefg::on() {
        return;
    }
    let dropped_pending = {
        let mut pending = held(&PENDING);
        PENDING_ANY.store(false, Relaxed);
        std::mem::take(&mut *pending)
    };
    let dropped_submitted = held(&SUBMITTED).take();
    let retired_sets = {
        let mut copies = held(&COPIES);
        copies.next = 0;
        copies.generation = copies.generation.wrapping_add(1).max(1);
        std::mem::take(&mut copies.sets)
    };
    if !dropped_pending.is_empty() || dropped_submitted.is_some() || !retired_sets.is_empty() {
        crate::host::retire((dropped_pending, dropped_submitted, retired_sets));
    }
}

#[cfg(test)]
mod mvfg_pressure_tests {
    use super::{Generator, aside_retirement_pressure, mvfg_retirement_only, take_aside_retired};

    #[test]
    fn only_pure_mvfg_presenter_retires_under_vram_pressure() {
        assert!(mvfg_retirement_only(true, Generator::Mvfg, false, false));
        assert!(!mvfg_retirement_only(true, Generator::Dlss, false, false));
        assert!(!mvfg_retirement_only(true, Generator::Fsr, false, false));
        assert!(!mvfg_retirement_only(true, Generator::Mvfg, true, false));
        assert!(!mvfg_retirement_only(true, Generator::Mvfg, false, true));
        assert!(!mvfg_retirement_only(false, Generator::Mvfg, false, false));

        let mut old = vec![(3, "a"), (4, "b"), (7, "inflight")];
        assert_eq!(take_aside_retired(&mut old, true, || true, || 4), vec![(3, "a"), (4, "b")]);
        assert_eq!(old, vec![(7, "inflight")]);
        assert!(take_aside_retired(&mut old, true, || false, || 9).is_empty());
        assert!(take_aside_retired(&mut old, true, || true, || u64::MAX).is_empty());
        assert_eq!(old.len(), 1);

        let f = crate::cardmem::Figures { budget: 8 << 30, system: 8 << 30, used: 0 };
        assert!(!aside_retirement_pressure(None));
        assert!(!aside_retirement_pressure(Some(crate::cardmem::Figures { used: f.target(), ..f })));
        assert!(aside_retirement_pressure(Some(crate::cardmem::Figures { used: f.target() + 1, ..f })));
    }

    #[test]
    fn sanitized_motion_copy_brackets_srv_to_copy_source() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        };
        assert_eq!(
            super::motion_copy_barrier_states(),
            (
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )
        );
    }

    #[test]
    fn s17_wla17_wla18_ring_buffers_power_throttle_and_pacer_pause() {
        use super::{
            COPY_SETS, XEFG_RING_SLOTS, desired_input_copy_slots,
            keep_presenter_alive_on_pacer_pause, non_sl_fg_swapchain_buffers,
            pacer_guard_pauses_frame, power_mode,
        };

        // `S-17`: 3-slot XeFG input ring when XeFG is active.
        assert_eq!(XEFG_RING_SLOTS, 3);
        assert_eq!(desired_input_copy_slots(false, false, false, false), 1);
        assert_eq!(desired_input_copy_slots(false, false, false, true), 3);
        assert_eq!(desired_input_copy_slots(false, true, false, false), COPY_SETS);
        assert_eq!(desired_input_copy_slots(true, false, false, false), COPY_SETS);

        // `WL-A18`: monotonic non-SL FG swap-chain buffers `(generated + 3).clamp(3, 8)`.
        assert_eq!(non_sl_fg_swapchain_buffers(0), 3);
        assert_eq!(non_sl_fg_swapchain_buffers(1), 4);
        assert_eq!(non_sl_fg_swapchain_buffers(2), 5);
        assert_eq!(non_sl_fg_swapchain_buffers(3), 6);
        assert_eq!(non_sl_fg_swapchain_buffers(5), 8);
        assert_eq!(non_sl_fg_swapchain_buffers(99), 8);
        assert_eq!(non_sl_fg_swapchain_buffers(u32::MAX), 8);

        // `WL-A17`: Win11 24H2 mains energy-saver throttle detector uses `#F5B942` amber token.
        let mains_saver =
            power_mode::evaluate_power_throttle(power_mode::EffectivePowerMode::BatterySaver, true)
                .expect("mains BatterySaver must warn");
        assert_eq!(mains_saver.color_argb, 0xFFF5_B942);
        assert_eq!(mains_saver.color_hex, "#F5B942");
        assert!(mains_saver.on_ac_mains);
        assert!(
            power_mode::evaluate_power_throttle(power_mode::EffectivePowerMode::BetterBattery, true)
                .is_some()
        );
        assert!(
            power_mode::evaluate_power_throttle(power_mode::EffectivePowerMode::BetterBattery, false)
                .is_none()
        );
        assert!(
            power_mode::evaluate_power_throttle(power_mode::EffectivePowerMode::Balanced, true)
                .is_none()
        );
        assert!(
            power_mode::evaluate_power_throttle(power_mode::EffectivePowerMode::GameMode, true)
                .is_none()
        );

        // `WL-A17`: keep FSR/Ditto/MVFG presenters alive across transient pacer-guard pauses.
        assert!(keep_presenter_alive_on_pacer_pause(Generator::Fsr));
        assert!(keep_presenter_alive_on_pacer_pause(Generator::Ditto));
        assert!(keep_presenter_alive_on_pacer_pause(Generator::Mvfg));
        assert!(!keep_presenter_alive_on_pacer_pause(Generator::Dlss));
        assert!(!keep_presenter_alive_on_pacer_pause(Generator::Skodar));
        assert!(pacer_guard_pauses_frame(Generator::Fsr, 1, 144.0, true));
        assert!(pacer_guard_pauses_frame(Generator::Mvfg, 1, 40.0, false));
        assert!(!pacer_guard_pauses_frame(Generator::Fsr, 1, 60.0, false));
        assert!(!pacer_guard_pauses_frame(Generator::Dlss, 1, 40.0, true));
    }
}
