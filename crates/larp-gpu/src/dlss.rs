//! NVIDIA DLSS or AMD FSR in place of the title's FidelityFX upscaler
//! (on by default; `LARP_UPSCALER=off` leaves the title as it is).
//!
//! The title calls FidelityFX through four imports of
//! `amd_fidelityfx_loader_xbox.dll`; `apps/larp` puts [`create_context`],
//! [`destroy_context`], [`query`] and [`dispatch`] in their slots, so the
//! console's FidelityFX code never runs. The descriptions are FidelityFX's
//! public API (`ffx_api.h`, `ffx_upscale.h`): a context is an object of
//! ours, made for DLSS or for FSR ([`crate::fsr`]) as the upscaler taken
//! when the title makes it. On a DLSS context the jitter queries are
//! answered as FSR answers them, and a dispatch is a DLSS evaluation
//! recorded into the title's host list where the dispatch stands; on an
//! FSR context both are AMD's runtime's. The title picks the FidelityFX path
//! only on a Series S; `apps/larp` detours its pick, after [`prepare`]
//! or [`crate::fsr::prepare`] said one of the two is ready.
//!
//! DittoSR ([`DITTO`]) is a third answer, on the FSR path with its own
//! FidelityFX runtime ([`crate::ffx::Library::Ditto`]).
//!
//! Which upscaler answers (the title's own, DLSS or FSR), and at what part
//! of the output size the title renders for DLSS or FSR, is asked for at any
//! time ([`ask_upscaler`], [`ask_scale`]: the layer's settings) and taken up
//! where the title takes up its own
//! settings: at its start and at its frame reset, which makes the
//! render-size targets, the upscaler and its context again from sizes it
//! asks for anew: every reset
//! destroys the title's FidelityFX context and makes it again (its callback
//! 18, "FidelityFX upscaler (FSR)"), so a change between DLSS and FSR is
//! a context of the other kind. The reset's
//! callback that sets those sizes is detoured ([`resetting`]) and what is
//! asked is taken there, so every size the reset reads is the new one and
//! none read before it is; outside a reset the title is answered as it was
//! at the last. A change asks the title for the reset by the request its
//! own settings raise, on the title's render thread as it begins a frame
//! ([`render_frame_begins`]). The thread matters: the render thread tests
//! the request twice at a frame's end, before and after it lets the update
//! thread go on. A reset found at the first test runs while the update
//! thread waits; one found only at the second runs while the update thread
//! builds the next frame, which is then recorded with pointers the reset
//! freed (the cascade shadows' shader instance, for one). Raised on the
//! render thread at its frame's begin, the request is there at the first test.
//!
//! NGX is called by function pointer from the driver's core library
//! (`_nvngx.dll`), not linked: nothing of NVIDIA's is part of this program.
//! Its parameter maps are a C++ interface, called through its table of
//! virtual functions, whose layout is checked at start ([`Layout`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::object::This;

#[path = "dlss/sanitize.rs"]
mod sanitize;

/// The title's upscaler can be answered by DLSS, FSR or DittoSR where the host
/// has one (checked when the title loads; with none, the title keeps its own).
/// `LARP_UPSCALER_UNHOOK=1` leaves the title's own completely unhooked
/// (`LARP_UPSCALER=off` starts with TAAU via `ask_upscaler(OWN)` while keeping
/// hooks live for F10 toggling).
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_UPSCALER_UNHOOK").as_deref() != Ok("1")
            && crate::draw::infinite_gpu_sim() == crate::draw::InfiniteGpuSim::Off
    })
}

/// The upscalers: the title's own (TAA2), DLSS, FSR, DittoSR, DLSS Ray Reconstruction, Intel XeSS.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
pub const FSR: u32 = 2;
pub const DITTO: u32 = 3;
pub const DLSS_RR: u32 = 4;
pub const XESS: u32 = 5;
/// Asked for: the default ([`ask_upscaler`]).
const DEFAULT: u32 = u32::MAX;

/// What is asked for: the upscaler, and the render size as a part of the
/// output size (an `f32`'s bits).
static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(DEFAULT);
static ASKED_SCALE: AtomicU32 = AtomicU32::new(0x3F00_0000);

/// What the title is answered with: the scale's bits, the upscaler above
/// them ([`UPSCALER_SHIFT`]); nothing until the title first asks.
static TAKEN: AtomicU64 = AtomicU64::new(NOT_TAKEN);
const NOT_TAKEN: u64 = u64::MAX;
const UPSCALER_SHIFT: u32 = 32;
const FSR_VERSION_SHIFT: u32 = 48;

/// Why DLSS, FSR, DittoSR, DLSS-RR and XeSS, by their number less one, cannot answer in this run.
static MISSING: [OnceLock<String>; 5] = [const { OnceLock::new() }; 5];

/// The title's request for its frame reset (`g_frame_reset_request`, a
/// byte), as an address; 0 where the reset is not hooked, and what is asked
/// later than the start is then for the next start.
static RESET_REQUEST: AtomicUsize = AtomicUsize::new(0);

/// The title's render thread tells its frames' begins
/// ([`render_frame_begins`]); without them the request is not raised.
static RENDER_THREAD: AtomicBool = AtomicBool::new(false);

/// Why neither DLSS nor FSR answers in this run, where neither can.
static NOT_USED: OnceLock<String> = OnceLock::new();

/// Both sides of the title's render size are multiples of this: it makes
/// targets of a half, a quarter and a sixteenth of the size rounding down
/// and counts the 16-pixel tiles they hold rounding up.
/// The title's render grid: 16-pixel tiles.
const GRID: i32 = 16;

/// Maximum 16-pixel tiles per axis the title's tiled lighting can address
/// (`y << 8 | x` without masking `x`: >4096 px wraps to left edge, `02-larpcity #6127`).
const MAX_TILES: i32 = 256;

/// Minimum dedicated VRAM required for DLSS Ray Reconstruction without
/// explicit `LARP_DLSS_RR_ALLOW_LOW_VRAM=1` (`BNT-189`). Reuses
/// [`crate::LOW_VRAM_GUARD_BYTES`] (`7 GiB`).
pub const DLSS_RR_MIN_VRAM_BYTES: u64 = crate::LOW_VRAM_GUARD_BYTES;

/// Returns whether DLSS Ray Reconstruction fits the adapter's dedicated VRAM
/// unless explicitly forced on via `LARP_DLSS_RR_ALLOW_LOW_VRAM=1|on|true|yes`.
pub fn dlss_rr_vram_ok(vram_bytes: Option<u64>, env_override: Option<&str>) -> bool {
    crate::low_vram_guard_ok(vram_bytes, env_override)
}

fn dlss_rr_allow_low_vram_env() -> Option<&'static str> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var("LARP_DLSS_RR_ALLOW_LOW_VRAM").ok())
        .as_deref()
}

fn adapter_vram_bytes() -> Option<u64> {
    let mb = crate::vendor::own_mb();
    if mb > 0 {
        Some((mb as u64) << 20)
    } else {
        crate::probe_max_vram_bytes()
    }
}

fn dlss_rr_vram_allowed_now() -> bool {
    let mb = crate::vendor::own_mb();
    let vram = (mb > 0).then(|| (mb as u64) << 20);
    dlss_rr_vram_ok(vram, dlss_rr_allow_low_vram_env())
}

/// Whether `upscaler` can answer in this run.
fn ready(upscaler: u32) -> bool {
    match upscaler {
        DLSS => NGX.get().is_some(),
        FSR => crate::fsr::ready(crate::ffx::Library::Amd),
        DITTO => crate::fsr::ready(crate::ffx::Library::Ditto),
        DLSS_RR => NGX.get().is_some_and(|ngx| ngx.rr) && dlss_rr_vram_allowed_now(),
        XESS => crate::xess::ready(),
        _ => true,
    }
}

fn name(upscaler: u32) -> &'static str {
    match upscaler {
        DLSS => "DLSS",
        FSR => "FSR",
        DITTO => "DittoSR",
        DLSS_RR => "DLSS Ray Reconstruction",
        XESS => "XeSS",
        _ => "the title's own",
    }
}

/// The upscaler of what is asked or taken.
fn upscaler_of(taken: u64) -> u32 {
    ((taken >> UPSCALER_SHIFT) & 0xFFFF) as u32
}

/// Resolves the active upscaler from `asked` and backend readiness:
/// - `DEFAULT`: `DLSS -> FSR -> XESS -> OWN`
/// - `DLSS` when unavailable (e.g. AMD/Intel/GTX): cleanly falls back
///   `DLSS -> FSR -> XESS -> OWN` so DLSS presets still upscale cleanly.
/// - `DLSS_RR` when unavailable (e.g. `<=6 GiB` VRAM guard `BNT-189` or
///   missing `nvngx_dlssd.dll`): downgrades to `DLSS` SR when ready, else `OWN`.
/// - `XESS` when unavailable (e.g. upfront probe failed): cleanly falls back
///   `XESS -> FSR -> OWN` (`W11E++-2`, clean Rust implementation).
/// - Any other requested backend falls back to `OWN` when unavailable.
fn resolve_upscaler(asked: u32, is_ready: impl Fn(u32) -> bool) -> u32 {
    match asked {
        DEFAULT => [DLSS, FSR, XESS].into_iter().find(|&u| is_ready(u)).unwrap_or(OWN),
        DLSS if !is_ready(DLSS) => [FSR, XESS].into_iter().find(|&u| is_ready(u)).unwrap_or(OWN),
        DLSS_RR if !is_ready(DLSS_RR) => {
            if is_ready(DLSS) {
                DLSS
            } else {
                OWN
            }
        }
        XESS if !is_ready(XESS) => {
            if is_ready(FSR) {
                FSR
            } else {
                OWN
            }
        }
        u if is_ready(u) => u,
        _ => OWN,
    }
}

/// The upscaler asked for, as it can answer: the default is DLSS where it
/// is ready, else FSR where it is, else XeSS, else the title's own; when DLSS
/// or XeSS was asked for and is unavailable, falls back cleanly to FSR/XeSS/OWN
/// ([`status`] says why).
fn asked_upscaler() -> u32 {
    let asked = ASKED_UPSCALER.load(Relaxed);
    let resolved = resolve_upscaler(asked, ready);
    if asked == DLSS && resolved != DLSS {
        static SAID_DLSS: AtomicBool = AtomicBool::new(false);
        if !SAID_DLSS.swap(true, Relaxed) {
            let why = MISSING[DLSS as usize - 1]
                .get()
                .map(String::as_str)
                .unwrap_or("not ready");
            tracing::warn!(
                reason = why,
                fallback = name(resolved),
                "upscaler: NVIDIA DLSS unavailable; falling back cleanly (DLSS -> FSR -> XESS -> OWN)"
            );
        }
    }
    if asked == XESS && resolved != XESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            let why = MISSING[XESS as usize - 1]
                .get()
                .map(String::as_str)
                .or_else(crate::xess::unavailable_reason)
                .unwrap_or("not ready");
            tracing::warn!(
                reason = why,
                fallback = name(resolved),
                "upscaler: Intel XeSS unavailable; falling back cleanly (XESS -> FSR -> OWN)"
            );
        }
    }
    resolved
}

/// Settled output once the host has confirmed render-pool/UI budgets for this size
/// (`01-vodka bc10254`: enables experimental Series S DLAA through 2560x1440).
/// Updated dynamically on live output-resolution frame resets.
static BUDGETED_OUTPUT: AtomicU64 = AtomicU64::new(0);

fn budgeted_output() -> Option<(u32, u32)> {
    let packed = BUDGETED_OUTPUT.load(Relaxed);
    (packed != 0).then(|| (packed as u32, (packed >> 32) as u32))
}

/// Optional build-specific check ensuring the title's boot init DAG and frame-reset
/// listener singletons exist before raising `g_frame_reset_request` (prevents the
/// retail 1.0.2.1 `+0x577d480` / `+0x2a615de` early-reset NULL deref).
static RESET_LISTENERS_READY: OnceLock<fn() -> bool> = OnceLock::new();

/// Registers the build-specific listener-readiness gate checked by [`render_frame_begins`].
pub fn set_reset_listeners_ready(check: fn() -> bool) {
    let _ = RESET_LISTENERS_READY.set(check);
}

/// Called once after custom resolution / UI pool budget checks succeed.
/// Whether the next frame reset will use an external temporal upscaler
/// (`01-vodka 8c0a147c9`, `W16A-5`). Does not latch the initial choice or return
/// the previous reset's backend while a live switch is pending.
pub fn external_requested() -> bool {
    wanted() && NOT_USED.get().is_none() && asked_upscaler() != OWN
}

/// Whether the player's choice leaves upscaling to DLSS / DLSS-RR where available.
pub(crate) fn dlss_chosen() -> bool {
    wanted() && matches!(ASKED_UPSCALER.load(Relaxed), DEFAULT | DLSS | DLSS_RR)
}

/// Whether `LARP_UPSCALER=dlss-rr` (or the menu equivalent) directly selected
/// DLSS Ray Reconstruction at boot, even without `LARP_RR=auto` (`BNT-183`).
pub fn asked_dlss_rr() -> bool {
    wanted() && ASKED_UPSCALER.load(Relaxed) == DLSS_RR
}

/// The size the title renders at, as its last upscaler dispatch named it (packed; 0: none yet).
static RENDER: AtomicU64 = AtomicU64::new(0);

fn note_render(size: [u32; 2]) {
    if size.contains(&0) {
        return;
    }
    let packed = u64::from(size[0]) << 32 | u64::from(size[1]);
    let before = RENDER.swap(packed, Relaxed);
    if before != 0 && before != packed {
        crate::rrraw::clear();
    }
}

/// Live render resolution for raw reflections (`crate::rrraw`).
pub(crate) fn raw_render() -> Option<[u32; 2]> {
    let packed = RENDER.load(Relaxed);
    (packed != 0).then(|| [(packed >> 32) as u32, packed as u32])
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn raw_render_for_test([width, height]: [u32; 2]) {
    RENDER.store(u64::from(width) << 32 | u64::from(height), Relaxed);
}

/// NVIDIA driver version in hundredths (`580.00 = 58000`, `01-vodka 07f9db8`), reusing `Host::nvidia_driver_version`.
pub(crate) fn driver_version() -> Option<u32> {
    crate::host::host().and_then(|h| h.nvidia_driver_version())
}

/// Carries RR camera state and invalidates on render-size or aspect changes
/// (`09-darner`, `W15A-9`) so non-16:9 FG camera handoffs stay consistent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RrCameraCarry {
    pub render: [u32; 2],
    pub aspect: f32,
}

impl RrCameraCarry {
    #[allow(dead_code)]
    pub(crate) fn update(&mut self, render: [u32; 2], aspect: f32) -> bool {
        let same_size = self.render == render;
        let same_aspect = (self.aspect - aspect).abs() <= 1e-3;
        self.render = render;
        self.aspect = aspect;
        same_size && same_aspect
    }
}

pub fn render_pools_ready(width: u32, height: u32) {
    if width != 0 && height != 0 {
        BUDGETED_OUTPUT.store(u64::from(width) | (u64::from(height) << 32), Relaxed);
    }
}

const NATIVE: f32 = 0.98;
const QUALITY: f32 = 2.0 / 3.0;

fn native_allowed(console: crate::console::Console, upscaler: u32, output: Option<(u32, u32)>) -> bool {
    console == crate::console::Console::SeriesX
        // WL-E4 (`61-aura d1979c2`, GPL-3.0-or-later): offer Native AA up to
        // 1440p for FSR and XeSS alongside DLSS/DLSS-RR on Series S.
        || (matches!(upscaler, DLSS | DLSS_RR | FSR | XESS)
            && matches!(
                output,
                Some(
                    (960, 540)
                        | (1024, 576)
                        | (1280, 720 | 800)
                        | (1664, 936)
                        | (1680, 1050)
                        | (1920, 1080 | 1200)
                        | (2560, 1440)
                )
            ))
}

/// Whether Native / DLAA is allowed for the current console, upscaler, and settled output.
pub fn native_available() -> bool {
    let backend = if NOT_USED.get().is_some() { OWN } else { asked_upscaler() };
    native_allowed(crate::console::current(), backend, budgeted_output())
}

fn resolved_scale(scale: f32, console: crate::console::Console, upscaler: u32, output: Option<(u32, u32)>) -> f32 {
    if console == crate::console::Console::SeriesS
        && scale >= NATIVE
        && (scale != 1.0 || !native_allowed(console, upscaler, output))
    {
        return QUALITY;
    }
    scale
}

/// Independent DLSS Ray Reconstruction render scale (`u32::MAX` = unread env,
/// `0` = follow `ASKED_SCALE`, otherwise `f32` bits; `LARP_DLSS_RR_SCALE`).
const RR_SCALE_UNREAD: u32 = u32::MAX;
static ASKED_RR_SCALE: AtomicU32 = AtomicU32::new(RR_SCALE_UNREAD);

pub(crate) fn parse_rr_scale_value(raw: &str) -> Option<f32> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "default" => None,
        "native" | "dlaa" => Some(1.0),
        "quality" => Some(2.0 / 3.0),
        "balanced" => Some(0.58),
        "performance" | "perf" => Some(0.5),
        "ultra performance" | "ultra-performance" | "ultra_performance" | "ultraperf" => Some(1.0 / 3.0),
        other => other.parse::<f32>().ok().filter(|s| s.is_finite() && *s > 0.0),
    }
}

fn rr_scale_bits() -> u32 {
    let bits = ASKED_RR_SCALE.load(Relaxed);
    if bits != RR_SCALE_UNREAD {
        return bits;
    }
    let init = std::env::var("LARP_DLSS_RR_SCALE")
        .ok()
        .and_then(|v| parse_rr_scale_value(&v))
        .map_or(0, f32::to_bits);
    let _ = ASKED_RR_SCALE.compare_exchange(RR_SCALE_UNREAD, init, Relaxed, Relaxed);
    ASKED_RR_SCALE.load(Relaxed)
}

/// Independent render scale when DLSS Ray Reconstruction is active
/// (`None` follows `upscaler_mode`; `57-larp-more-better af6892c` `rr_mode`).
pub fn ask_rr_scale(scale: Option<f64>) {
    let bits = scale
        .map(|s| s as f32)
        .filter(|s| s.is_finite() && *s > 0.0)
        .map_or(0, f32::to_bits);
    ASKED_RR_SCALE.store(bits, Relaxed);
}

/// Current independent RR render scale override, or `None` when following `upscaler_mode`.
pub fn asked_rr_scale() -> Option<f32> {
    let bits = rr_scale_bits();
    (bits != 0).then(|| f32::from_bits(bits))
}

fn asked_scale_for(upscaler: u32) -> f32 {
    let raw = if upscaler == DLSS_RR {
        let rr = rr_scale_bits();
        if rr != 0 { f32::from_bits(rr) } else { f32::from_bits(ASKED_SCALE.load(Relaxed)) }
    } else {
        f32::from_bits(ASKED_SCALE.load(Relaxed))
    };
    let scale = resolved_scale(raw, crate::console::current(), upscaler, budgeted_output());
    if scale != raw {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                "upscaler: Native / DLAA is not supported for this Series S output/backend (triggers title+0x2219650 assert); Quality (0.667) is used instead"
            );
        }
    }
    scale
}

fn asked_for() -> u64 {
    let upscaler = asked_upscaler();
    let fsr_ver = if upscaler == FSR { u64::from(crate::fsr::asked_version().tag()) } else { 0 };
    u64::from(asked_scale_for(upscaler).to_bits())
        | (u64::from(upscaler) << UPSCALER_SHIFT)
        | (fsr_ver << FSR_VERSION_SHIFT)
}

/// Effective upscaler render scale in `(0.0, 1.0]` for indirect-dispatch budget
/// estimation (`crate::indirect::big_render`). Returns `1.0` when using native /
/// title-own resolution so 4K native renders are conservatively treated as `>4M px`.
pub(crate) fn effective_scale() -> f32 {
    if !wanted() {
        return 1.0;
    }
    let taken = TAKEN.load(Relaxed);
    let (upscaler, scale) = if taken != NOT_TAKEN {
        (upscaler_of(taken), f32::from_bits(taken as u32))
    } else {
        let u = asked_upscaler();
        (u, asked_scale_for(u))
    };
    if upscaler == OWN || !scale.is_finite() || scale <= 0.0 {
        1.0
    } else {
        scale.clamp(0.15, 2.0)
    }
}

/// Asks for an upscaler: [`OWN`], [`DLSS`] or [`FSR`]; `None` (or any other
/// number) for the default. From any thread, taken at the title's frame
/// reset (module comment).
pub fn ask_upscaler(which: Option<u32>) {
    // Raw reflections come unfiltered for this whole run: only DLSS Ray Reconstruction cleans them.
    if crate::rrraw::running() && which.is_some_and(|w| !matches!(w, DLSS | DLSS_RR)) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!("raw reflections are on: another upscaler can be chosen once they are not");
        });
        return;
    }
    let which = which.filter(|w| matches!(*w, OWN | DLSS | FSR | DITTO | DLSS_RR | XESS)).unwrap_or(DEFAULT);
    ASKED_UPSCALER.store(which, Relaxed);
}

/// `upscaler` ([`DLSS`] or [`FSR`]) cannot answer in this run: why, for
/// [`status`].
pub fn missing(upscaler: u32, why: &str) {
    if let Some(slot) = upscaler.checked_sub(1).and_then(|i| MISSING.get(i as usize)) {
        let _ = slot.set(why.to_owned());
    }
}

/// Asks for a render size of `scale` of the output size (to the title's
/// grid: [`render_size`]); from any thread, taken at the title's frame
/// reset.
pub fn ask_scale(scale: f64) {
    ASKED_SCALE.store((scale as f32).to_bits(), Relaxed);
}

/// The title's frame reset is hooked ([`resetting`] is called from it) and
/// its request is the byte at `request`.
pub fn reset_hooked(request: usize) {
    RESET_REQUEST.store(request, Relaxed);
}

/// The begin of the render thread's frames is hooked
/// ([`render_frame_begins`] is called from it).
pub fn render_thread_hooked() {
    RENDER_THREAD.store(true, Relaxed);
}

/// Neither DLSS nor FSR can answer in this run: why, for [`status`].
pub fn not_used(why: &str) {
    let _ = NOT_USED.set(why.to_owned());
}

/// What is asked for is taken while the title runs.
pub fn live() -> bool {
    NOT_USED.get().is_none() && RESET_REQUEST.load(Relaxed) != 0 && RENDER_THREAD.load(Relaxed)
}

/// For the settings menu: how the upscaler stands against what was asked
/// for: which answers (and FSR's version), why one asked is not there, or
/// when what is asked is taken; empty with nothing to say.
pub fn status() -> String {
    if let Some(why) = NOT_USED.get() {
        return larp_core::i18n::format("status.not_there", &[why]);
    }
    let mut said = Vec::new();
    let asked = ASKED_UPSCALER.load(Relaxed);
    if asked == DLSS_RR && !dlss_rr_vram_allowed_now() {
        let vram_mib = u64::from(crate::vendor::own_mb());
        let min_mib = DLSS_RR_MIN_VRAM_BYTES >> 20;
        said.push(format!(
            "DLSS Ray Reconstruction auto-disabled on <=6 GiB GPU ({vram_mib} MiB < {min_mib} MiB, BNT-189); set LARP_DLSS_RR_ALLOW_LOW_VRAM=1 to force."
        ));
    } else if matches!(asked, DLSS | FSR | DITTO | DLSS_RR | XESS) && !ready(asked) {
        let why = MISSING[asked as usize - 1]
            .get()
            .map(String::as_str)
            .or_else(|| (asked == XESS).then(crate::xess::unavailable_reason).flatten())
            .unwrap_or_else(|| larp_core::i18n::text("status.not_readied"));
        said.push(larp_core::i18n::format("status.upscaler_missing", &[&name(asked), &why]));
    }
    match TAKEN.load(Relaxed) {
        taken if taken != NOT_TAKEN && taken != asked_for() => {
            let key = if live() { "status.waits_frame_reset" } else { "status.taken_next_start" };
            said.push(larp_core::i18n::text(key).to_owned());
        }
        taken => match upscaler_of(if taken == NOT_TAKEN { asked_for() } else { taken }) {
            DLSS if crate::rrraw::running() => {
                said.push(format!(
                    "{} Raw reflections keep it on while they run.",
                    larp_core::i18n::text("status.dlss_answers")
                ));
            }
            DLSS => said.push(larp_core::i18n::text("status.dlss_answers").to_owned()),
            DLSS_RR => match *RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()) {
                None if crate::rrraw::running() => said.push(
                    "DLSS Ray Reconstruction answers. Raw reflections keep it on while they run.".to_owned(),
                ),
                None => said.push("DLSS Ray Reconstruction answers.".to_owned()),
                Some(why) => said.push(format!("DLSS Super Resolution answers in Ray Reconstruction's place: {why}.")),
            },
            DITTO => said.push(match crate::fsr::version(crate::ffx::Library::Ditto) {
                Some(v) => larp_core::i18n::format("status.ditto_version_answers", &[&v]),
                None => larp_core::i18n::text("status.ditto_answers").to_owned(),
            }),
            FSR => said.push(match crate::fsr::version(crate::ffx::Library::Amd) {
                Some(v) => larp_core::i18n::format("status.fsr_version_answers", &[&v]),
                None => larp_core::i18n::text("status.fsr_answers").to_owned(),
            }),
            XESS => said.push(match (crate::xess::version(), crate::xess::mode()) {
                (Some(v), Some(m)) => format!("Intel XeSS {v} ({m}) answers."),
                (Some(v), None) => format!("Intel XeSS {v} answers."),
                _ => "Intel XeSS answers.".to_owned(),
            }),
            _ => {}
        },
    }
    said.join(" ")
}

/// What the title is answered with: at its first question what is asked,
/// from then on what its last frame reset took ([`resetting`]).
fn taken() -> u64 {
    let asked = asked_for();
    match TAKEN.compare_exchange(NOT_TAKEN, asked, Relaxed, Relaxed) {
        Ok(_) => asked,
        Err(taken) => taken,
    }
}

fn should_raise_reset_request(request: usize, taken: u64, asked: u64, phases_ready: bool) -> bool {
    phases_ready && request != 0 && taken != NOT_TAKEN && taken != asked
}

/// The title's render thread begins a frame: while what is asked is not
/// what the title was answered with, its request for the frame reset is
/// raised, here and on this thread so that the frame's end finds it at its
/// first test (module comment), and at every frame until the reset has
/// taken it. Deferred until render phases are built (`09-darner 8741ec24`).
pub fn render_frame_begins() {
    let request = RESET_REQUEST.load(Relaxed);
    let taken = TAKEN.load(Relaxed);
    let listeners_ready = RESET_LISTENERS_READY.get().is_none_or(|f| f());
    let phases_ready = crate::pipeline::render_phases_ready() && listeners_ready;
    let can_ask = phases_ready && request != 0 && taken != NOT_TAKEN;
    let upscaler_on = wanted() && NOT_USED.get().is_none();
    let end_raw = crate::rrraw::state::frame_begins(can_ask);
    let own_placed = upscaler_on && own_sizes_grid_enabled();
    let scale_waits = own_scale_waits(own_placed, upscaler_of(taken), OWN_SCALE.load(Relaxed), OWN_TAKEN.load(Relaxed));
    if (upscaler_on && should_raise_reset_request(request, taken, asked_for(), phases_ready))
        || (can_ask && (end_raw || scale_waits))
    {
        // SAFETY: the title's global in its mapped image, a byte its own
        // code sets to 1 (`frame_reset_request`) and reads on its update
        // and render threads.
        unsafe { (request as *mut u8).write_volatile(1) };
    }
}

/// The upscaler that answers as the title was last told, or as asked
/// before it was told anything (for the settings menu): [`OWN`], [`DLSS`]
/// or [`FSR`].
pub(crate) fn upscaler() -> u32 {
    upscaler_of(match TAKEN.load(Relaxed) {
        NOT_TAKEN => asked_for(),
        taken => taken,
    })
}

/// Active upscaler label, last dispatched `[render_w, render_h, upscale_w, upscale_h]`,
/// and configured scale factor for the performance overlay (lock-free read).
pub(crate) fn perf_scaling() -> (&'static str, [u32; 4], f32) {
    let current = match TAKEN.load(Relaxed) {
        NOT_TAKEN => asked_for(),
        taken => taken,
    };
    let kind = match upscaler_of(current) {
        DLSS => "DLSS",
        DLSS_RR => "DLSS-RR",
        FSR => "FSR",
        DITTO => "DittoSR",
        XESS => "XeSS",
        _ => "Native",
    };
    let sizes = [
        SIZES[0].load(Relaxed),
        SIZES[1].load(Relaxed),
        SIZES[2].load(Relaxed),
        SIZES[3].load(Relaxed),
    ];
    let scale = f32::from_bits(current as u32);
    (kind, sizes, scale)
}

/// DLSS or FSR answers as the title was last told, or as asked before it
/// was told anything (for the settings menu).
pub(crate) fn on() -> bool {
    upscaler() != OWN
}

/// Last dispatched `(render, upscale)` sizes when both are non-zero (lock-free read).
pub(crate) fn live_sizes() -> Option<([u32; 2], [u32; 2])> {
    let render = [SIZES[0].load(Relaxed), SIZES[1].load(Relaxed)];
    let upscale = [SIZES[2].load(Relaxed), SIZES[3].load(Relaxed)];
    sizes_usable(render, upscale).then_some((render, upscale))
}

/// Whether DLSS Ray Reconstruction is the active or requested upscaler.
pub(crate) fn rr_active() -> bool {
    upscaler() == DLSS_RR
}

/// Whether an external PC upscaler (DLSS, FSR, or DittoSR) is enabled and
/// ready to answer instead of the title's built-in temporal upscaler.
pub fn external_active() -> bool {
    wanted() && NOT_USED.get().is_none() && upscaler_of(asked_for()) != OWN
}

/// Monotonic reset epoch bumped by [`resetting`] so every live [`Context`]'s
/// `rrhold::Hold` clears lazily on next lock acquisition without a cross-thread
/// lock-order cycle or global context pointers.
static RR_HOLD_RESET_GEN: AtomicU64 = AtomicU64::new(0);

fn bump_rr_hold_reset() -> u64 {
    RR_HOLD_RESET_GEN
        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
        .wrapping_add(1)
}

fn lock_hold_synced<'a>(
    hold: &'a Mutex<crate::rrhold::Hold>,
    seen: &AtomicU64,
    epoch: &AtomicU64,
) -> std::sync::MutexGuard<'a, crate::rrhold::Hold> {
    let mut guard = hold.lock().unwrap_or_else(|e| e.into_inner());
    let current = epoch.load(std::sync::atomic::Ordering::Acquire);
    if seen.load(std::sync::atomic::Ordering::Relaxed) != current {
        *guard = crate::rrhold::Hold::default();
        seen.store(current, std::sync::atomic::Ordering::Release);
    }
    guard
}

/// The title's frame reset is about to set its output and render size, the
/// first thing it makes again: what is asked is taken from here on.
pub fn resetting() {
    crate::mips::frame_reset();
    crate::slotfree::frame_reset();
    crate::rrraw::frame_reset();
    crate::rrdecode::reset();
    crate::rrspec::reset();
    bump_rr_hold_reset();
    let asked = asked_for();
    crate::dlssfg::on_upscaler_switching(upscaler_of(asked) == OWN);
    if matches!(upscaler_of(asked), DLSS | DLSS_RR) {
        crate::rr::reset_guides(None);
    } else {
        // Release cached RR guide targets when switching away from DLSS (`W16A-3`).
        crate::rr::release_guides();
    }
    OWN_TAKEN.store(OWN_SCALE.load(Relaxed), Relaxed);
    if crate::rrfixes::on(crate::rrfixes::Fix::Reset) {
        crate::gbuffer::clear();
        if RR_BROKEN.swap(false, Relaxed) {
            tracing::info!("DLSS Ray Reconstruction: retried after frame reset (LARP_RR_FIXES=reset)");
        }
    }
    crate::gametaa::frame_reset();
    let active = wanted() && NOT_USED.get().is_none() && upscaler_of(asked) != OWN;
    crate::mip_bias::set_scale(active.then(|| f32::from_bits(asked as u32)));
    let was = TAKEN.swap(asked, Relaxed);
    if was != asked {
        let new_scale = f32::from_bits(asked as u32);
        tracing::info!(
            upscaler = name(upscaler_of(asked)),
            scale = new_scale,
            "upscaler: the settings' choice taken at the title's frame reset"
        );
        if was != NOT_TAKEN {
            let prev_scale = if upscaler_of(was) == OWN { 1.0 } else { f32::from_bits(was as u32) };
            let eff_new_scale = if upscaler_of(asked) == OWN { 1.0 } else { new_scale };
            crate::cardmem::trim_for_upscaler_resize(prev_scale, eff_new_scale);
        }
    }
}

/// DLSS or FSR answers in place of the title's own upscaler (for the
/// detour of its pick): the layer answers the title's FidelityFX path.
pub fn answers() -> bool {
    wanted() && NOT_USED.get().is_none() && upscaler_of(taken()) != OWN
}

/// `LARP_DLSS_CROP_PADDING=1` (opt-in, off by default; larpcity/larp #2111):
/// tells DLSS the active render subrect without up to 16 grid-rounded padding
/// lines past the output's exact aspect ratio (e.g. 1920x1088 -> 1920x1080 for 4K).
fn crop_padding() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_DLSS_CROP_PADDING").is_some_and(|v| v == "1"))
}

fn crop_grid_padding(render: [u32; 2], output: [u32; 2]) -> [u32; 2] {
    let [rw, rh] = render.map(u64::from);
    let [ow, oh] = output.map(u64::from);
    if rw == 0 || rh == 0 || ow == 0 || oh == 0 {
        return render;
    }
    let padding = |side: u64, exact: u64, of: u64| {
        let fits =
            exact.is_multiple_of(of) && exact / of > 0 && side > exact / of && side - exact / of <= GRID as u64;
        fits.then(|| (exact / of) as u32)
    };
    if let Some(height) = padding(rh, rw * oh, ow) {
        return [render[0], height];
    }
    if let Some(width) = padding(rw, rh * ow, oh) {
        return [width, render[1]];
    }
    render
}

/// The render size on the path DLSS or FSR answers for an output of `width` x
/// `height`: each side scaled by `taken()`, clamped within [`MAX_TILES`]
/// (4096 px) so tiled lighting never wraps (`02-larpcity #6127`).
pub fn render_size(width: i32, height: i32) -> (i32, i32) {
    let cur = taken();
    let asked = f64::from(f32::from_bits(cur as u32));
    let scale = lit_scale(width, height, asked);
    let size = scaled_size_for(width, height, scale, upscaler_of(cur));
    if scale < asked {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                asked,
                scale,
                output = format_args!("{width}x{height}"),
                render = format_args!("{}x{}", size.0, size.1),
                "upscaler: the render size is held to 4096 pixels a side, the most the title's tiled lighting reaches (said once)"
            );
        }
    }
    size
}

fn lit_scale(width: i32, height: i32, scale: f64) -> f64 {
    let longest = f64::from(width.max(height).max(1));
    scale.min(f64::from(MAX_TILES * GRID) / longest)
}

#[cfg(test)]
fn scaled_size(width: i32, height: i32, scale: f64) -> (i32, i32) {
    scaled_size_for(width, height, scale, FSR)
}

fn scaled_size_for(width: i32, height: i32, scale: f64, _backend: u32) -> (i32, i32) {
    // At native scale (1.0), every upscaler (DLSS, DLSS-RR, FSR, XeSS, DittoSR)
    // renders the exact output rectangle (e.g. 1920x1080, never truncated to 1072);
    // scaled modes preserve whole 16-pixel tiles (`#6803` + `01-vodka b419376`).
    if scale >= 1.0 {
        return (width.max(1), height.max(1));
    }
    let side = |output: i32| {
        let lines = (f64::from(output) * scale / f64::from(GRID) + 0.5).floor() as i32;
        let min_units = 8.min((output / GRID).max(1));
        lines.min(output / GRID).max(min_units) * GRID
    };
    (side(width), side(height))
}

/// The title's render scale as the settings set it, for its own temporal
/// upscaler (TAA2, `02-larpcity #5288`): numerator in high 32 bits, denominator
/// in low 32 bits; 0 leaves the title's own two-thirds.
static OWN_SCALE: AtomicU64 = AtomicU64::new(0);
static OWN_TAKEN: AtomicU64 = AtomicU64::new(0);

/// Mirrors `apps/larp/src/run.rs` `should_round_own_sizes_on_grid`: when
/// `LARP_UPSCALER=off` (or `!dlss_wanted`), the title's own-size detours are
/// not placed so `own_scale_waits` must never raise a frame reset request
/// (`02-larpcity #766` / `W18A-1`; `LARP_OWN_SIZE_GRID` baked ON in `NS3-4.4`).
fn own_sizes_grid_enabled_for(
    dlss_wanted: bool,
    upscaler_env: Option<&str>,
) -> bool {
    if !dlss_wanted {
        return false;
    }
    !upscaler_env.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "none" | "false")
    })
}

fn own_sizes_grid_enabled() -> bool {
    static PLACED: OnceLock<bool> = OnceLock::new();
    *PLACED.get_or_init(|| {
        own_sizes_grid_enabled_for(
            wanted(),
            std::env::var("LARP_UPSCALER").ok().as_deref(),
        )
    })
}

fn own_scale_waits(placed: bool, upscaler: u32, scale: u64, taken: u64) -> bool {
    placed && upscaler == OWN && scale != taken && (scale != 0 || taken != 0)
}

/// Exponential NGX feature-creation refusal backoff (`600..=38400` frames).
const NGX_RETRY_MIN_FRAMES: u64 = 600;
const NGX_RETRY_MAX_FRAMES: u64 = 38_400;
/// Stage 0 counter: exponential NGX refusal backoff activations.
static NGX_REFUSAL_BACKOFFS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RefusalBackoff {
    asked: ([u32; 2], [u32; 2], bool, bool),
    retry_at_frame: u64,
    wait_frames: u64,
}

impl RefusalBackoff {
    fn blocked(&self, asked: ([u32; 2], [u32; 2], bool, bool), now_frame: u64) -> bool {
        self.asked == asked && now_frame < self.retry_at_frame
    }

    fn record(
        prev: Option<RefusalBackoff>,
        asked: ([u32; 2], [u32; 2], bool, bool),
        now_frame: u64,
    ) -> RefusalBackoff {
        let wait_frames = match prev {
            Some(p) if p.asked == asked => p.wait_frames.saturating_mul(2).clamp(NGX_RETRY_MIN_FRAMES, NGX_RETRY_MAX_FRAMES),
            _ => NGX_RETRY_MIN_FRAMES,
        };
        RefusalBackoff {
            asked,
            retry_at_frame: now_frame.saturating_add(wait_frames),
            wait_frames,
        }
    }
}

fn record_refusal_backoff(
    prev: Option<RefusalBackoff>,
    asked: ([u32; 2], [u32; 2], bool, bool),
    now_frame: u64,
) -> RefusalBackoff {
    let next = RefusalBackoff::record(prev, asked, now_frame);
    let backoffs = NGX_REFUSAL_BACKOFFS.fetch_add(1, Relaxed) + 1;
    if backoffs <= 16 || backoffs.is_multiple_of(64) {
        tracing::warn!(
            dlss_ngx_refusal_backoffs = backoffs,
            wait_frames = next.wait_frames,
            retry_at_frame = next.retry_at_frame,
            render = format_args!("{}x{}", asked.0[0], asked.0[1]),
            output = format_args!("{}x{}", asked.1[0], asked.1[1]),
            ray_reconstruction = asked.3,
            "DLSS: backing off NGX feature creation exponentially"
        );
    }
    next
}

/// Asks for a render size of `numerator / denominator` of the output on the
/// title's own upscaler (`None` restores the title's 2/3 default).
pub fn ask_own_scale(ratio: Option<(u32, u32)>) {
    let packed = match ratio {
        Some((n, d)) if n > 0 && d > 0 && n <= d => u64::from(n) << 32 | u64::from(d),
        _ => 0,
    };
    OWN_SCALE.store(packed, Relaxed);
}

/// Render and resolve sizes for the title's own upscaler (`02-larpcity #5288`).
pub fn own_sizes(width: i32, height: i32) -> Option<((i32, i32), (i32, i32))> {
    own_sizes_at(OWN_SCALE.load(Relaxed), width, height)
}

fn own_sizes_at(packed: u64, width: i32, height: i32) -> Option<((i32, i32), (i32, i32))> {
    if packed == 0 || width <= 0 || height <= 0 {
        return None;
    }
    let (n, d) = (i64::from((packed >> 32) as u32), i64::from(packed as u32));
    let side = |output: i32| ((n * i64::from(output)) / d).clamp(1, i64::from(output)) as i32;
    Some(((side(width), side(height)), (width, height)))
}

#[cfg(test)]
mod own_scale_and_series_s_tests {
    use super::*;

    #[test]
    fn own_sizes_respect_fraction_or_title_default() {
        assert_eq!(own_sizes_at(0, 2560, 1440), None);
        assert_eq!(own_sizes_at(1 << 32 | 1, 2560, 1440), Some(((2560, 1440), (2560, 1440))));
        assert_eq!(own_sizes_at(2 << 32 | 3, 2560, 1440), Some(((1706, 960), (2560, 1440))));
        assert_eq!(own_sizes_at(1 << 32 | 2, 2560, 1440), Some(((1280, 720), (2560, 1440))));
        assert_eq!(own_sizes_at(1 << 32 | 1, 0, 1440), None);
    }

    #[test]
    fn own_scale_waits_requires_placed_own_grid_and_blocks_upscaler_off() {
        assert!(!own_sizes_grid_enabled_for(false, None));
        assert!(!own_sizes_grid_enabled_for(true, Some("off")));
        assert!(own_sizes_grid_enabled_for(true, Some("dlss")));
        assert!(own_sizes_grid_enabled_for(true, None));

        let scale = (1u64 << 32) | 1;
        assert!(!own_scale_waits(false, OWN, scale, 0));
        assert!(!own_scale_waits(false, OWN, 0, scale));
        assert!(own_scale_waits(true, OWN, scale, 0));
        assert!(!own_scale_waits(true, OWN, scale, scale));
        assert!(!own_scale_waits(true, DLSS, scale, 0));
    }

    #[test]
    fn series_s_native_aa_allowed_up_to_1440p_for_dlss_fsr_and_xess() {
        use crate::console::Console;
        for backend in [DLSS, DLSS_RR, FSR, XESS] {
            assert!(native_allowed(Console::SeriesS, backend, Some((2560, 1440))));
            assert!(native_allowed(Console::SeriesS, backend, Some((1920, 1080))));
            assert!(native_allowed(Console::SeriesS, backend, Some((1280, 720))));
            assert!(native_allowed(Console::SeriesS, backend, Some((1024, 576))));
            assert!(native_allowed(Console::SeriesS, backend, Some((960, 540))));
            assert!(!native_allowed(Console::SeriesS, backend, Some((800, 450))));
            assert!(!native_allowed(Console::SeriesS, backend, Some((3840, 2160))));
            assert!(!native_allowed(Console::SeriesS, backend, None));
            assert_eq!(resolved_scale(1.0, Console::SeriesS, backend, Some((2560, 1440))), 1.0);
            assert_eq!(resolved_scale(1.0, Console::SeriesS, backend, Some((960, 540))), 1.0);
            assert_eq!(resolved_scale(1.0, Console::SeriesS, backend, Some((3840, 2160))), QUALITY);
        }
        assert!(!native_allowed(Console::SeriesS, OWN, Some((1920, 1080))));
        assert!(!native_allowed(Console::SeriesS, OWN, Some((960, 540))));
        assert_eq!(resolved_scale(1.0, Console::SeriesS, OWN, Some((1280, 720))), QUALITY);
        assert_eq!(scaled_size_for(1920, 1080, 1.0, DLSS), (1920, 1080));
        assert_eq!(scaled_size_for(3440, 1440, 0.58, DLSS), (2000, 832));
    }
}

// FidelityFX API constants (`ffx_api.h`, `ffx_upscale.h`).
const FFX_OK: u32 = 0;
const FFX_ERROR: u32 = 1;
const FFX_UNKNOWN_DESCTYPE: u32 = 2;
const FFX_PARAMETER: u32 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const QUERY_GPU_MEMORY: u64 = 0x0001_0008;
/// `FFX_UPSCALE_ENABLE_*` create flags.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

// NGX constants (`nvsdk_ngx_defs.h`).
const NGX_VERSION_API: u32 = 0x15;
const NGX_ENGINE_CUSTOM: i32 = 0;
const NGX_FEATURE_SUPER_SAMPLING: i32 = 1;
/// `NVSDK_NGX_Feature_RayReconstruction`.
const NGX_FEATURE_RAY_RECONSTRUCTION: i32 = 13;
const DLSS_IS_HDR: i32 = 1 << 0;
const DLSS_MV_LOW_RES: i32 = 1 << 1;
const DLSS_MV_JITTERED: i32 = 1 << 2;
const DLSS_DEPTH_INVERTED: i32 = 1 << 3;
const DLSS_AUTO_EXPOSURE: i32 = 1 << 6;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_K`: first transformer model, default on
/// RTX 20/30 (Turing/Ampere without FP8 tensor cores) and for DLAA/UltraQuality/
/// Quality/Balanced on Ada/Blackwell per NVIDIA `nvsdk_ngx_defs.h` (`09-darner bf9947db`).
const PRESET_K: u32 = 11;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_L`: transformer model for Ultra Performance
/// on Ada/Blackwell per NVIDIA `nvsdk_ngx_defs.h`.
const PRESET_L: u32 = 12;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_M`: second transformer model for Performance
/// on Ada/Blackwell per NVIDIA `nvsdk_ngx_defs.h`.
const PRESET_M: u32 = 13;

/// `NVSDK_NGX_Result_FAIL_OutOfGPUMemory` (`0xBAD0_000D`, `-1160773619i32`).
/// Distinct from Streamline `4` (`DriverOutOfDate`) and `39` (`eWarnOutOfVRAM` in `slfg.rs`).
pub(crate) const NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY: u32 = 0xBAD0_000D;

/// `NVSDK_NGX_SUCCEED`.
pub(crate) fn succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

/// Returns `true` only for raw NGX `NVSDK_NGX_Result_FAIL_OutOfGPUMemory` (`0xBAD0_000D`).
pub(crate) fn is_ngx_oom(result: u32) -> bool {
    result == NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NgxErrorAction {
    OomFallback,
    StandardFailure,
}

fn classify_ngx_result(result: u32) -> Option<NgxErrorAction> {
    if succeeded(result) {
        None
    } else if is_ngx_oom(result) {
        Some(NgxErrorAction::OomFallback)
    } else {
        Some(NgxErrorAction::StandardFailure)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MakeError {
    Failed,
    OutOfMemory,
}

static STANDBY_SR_OOM: AtomicBool = AtomicBool::new(false);

// The core's exports (`nvsdk_ngx.h`; `__cdecl`, the Win64 convention).
type InitProjectId = unsafe extern "C" fn(
    project: *const u8,
    engine: i32,
    engine_version: *const u8,
    data_path: *const u16,
    device: *mut c_void,
    version: u32,
    info: *const CommonInfo,
) -> u32;
pub(crate) type GetParams = unsafe extern "C" fn(out: *mut *mut Params) -> u32;
pub(crate) type DestroyParams = unsafe extern "C" fn(params: *mut Params) -> u32;
pub(crate) type CreateFeature =
    unsafe extern "C" fn(list: *mut c_void, feature: i32, params: *mut Params, handle: *mut *mut c_void) -> u32;
pub(crate) type EvaluateFeature =
    unsafe extern "C" fn(list: *mut c_void, handle: *const c_void, params: *const Params, progress: *const c_void) -> u32;
pub(crate) type ReleaseFeature = unsafe extern "C" fn(handle: *mut c_void) -> u32;
type LogCallback = unsafe extern "C" fn(message: *const u8, level: u32, feature: i32);

/// `NVSDK_NGX_FeatureCommonInfo`.
#[repr(C)]
struct CommonInfo {
    paths: *const *const u16,
    path_count: u32,
    internal: *mut c_void,
    log: Option<LogCallback>,
    log_level: u32,
    other_sinks_off: bool,
}

/// `NVSDK_NGX_Parameter`: a C++ object, its virtual function table first.
#[repr(C)]
pub(crate) struct Params {
    vtable: *const usize,
}

/// Where each `Set` and `Get` overload of `NVSDK_NGX_Parameter` is in its
/// table. Declared: `Set` for u64, f32, f64, u32, i32, D3D11, D3D12,
/// pointer, the same eight `Get`, then `Reset`. MSVC places the overloads
/// of one name in reverse order of declaration; which layout the core has
/// is found at start ([`probe`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    set_u64: usize,
    set_u32: usize,
    set_i32: usize,
    set_f32: usize,
    set_d3d12: usize,
    set_pointer: usize,
    get_u32: usize,
    get_i32: usize,
    get_f32: usize,
    name: &'static str,
}

const LAYOUTS: [Layout; 2] = [
    Layout {
        set_u64: 7,
        set_u32: 4,
        set_i32: 3,
        set_f32: 6,
        set_d3d12: 1,
        set_pointer: 0,
        get_u32: 12,
        get_i32: 11,
        get_f32: 14,
        name: "overloads in reverse order",
    },
    Layout {
        set_u64: 0,
        set_u32: 3,
        set_i32: 4,
        set_f32: 1,
        set_d3d12: 6,
        set_pointer: 7,
        get_u32: 11,
        get_i32: 12,
        get_f32: 9,
        name: "overloads in declared order",
    },
];

/// A parameter map of NGX's and the layout of its table.
#[derive(Clone, Copy)]
pub(crate) struct Map {
    pub(crate) params: *mut Params,
    pub(crate) layout: Layout,
}

impl Map {
    fn slot(&self, index: usize) -> usize {
        // SAFETY: a live map from the core; its table has 17 entries and
        // every index here is below that.
        unsafe { (*self.params).vtable.add(index).read() }
    }

    pub(crate) fn set_u64(&self, name: &std::ffi::CStr, value: u64) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, u64) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_u64)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_u32(&self, name: &std::ffi::CStr, value: u32) {
        // SAFETY: the table's entry for this overload ([`Layout`]).
        let f: unsafe extern "C" fn(*mut Params, *const u8, u32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_u32)) };
        // SAFETY: a live map and a terminated name.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_i32(&self, name: &std::ffi::CStr, value: i32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, i32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_i32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_f32(&self, name: &std::ffi::CStr, value: f32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, f32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_f32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_resource(&self, name: &std::ffi::CStr, value: *mut c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *mut c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_d3d12)) };
        // SAFETY: as `set_u32`; NGX holds no reference to the resource.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A pointer the feature reads at its evaluation (a matrix): it must stay
    /// valid until then.
    pub(crate) fn set_pointer(&self, name: &std::ffi::CStr, value: *const c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *const c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_pointer)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A `Get` overload into eight bytes (wider than any of the kinds read).
    fn get(&self, index: usize, name: &std::ffi::CStr) -> Option<u64> {
        let mut out = 0u64;
        // SAFETY: the table's entry; every overload takes a pointer to at
        // most eight bytes.
        let f: unsafe extern "C" fn(*const Params, *const u8, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.slot(index)) };
        // SAFETY: a live map, a terminated name and eight writable bytes.
        let result = unsafe { f(self.params, name.as_ptr().cast(), &mut out) };
        succeeded(result).then_some(out)
    }

    pub(crate) fn get_i32(&self, name: &std::ffi::CStr) -> Option<i32> {
        self.get(self.layout.get_i32, name).map(|v| v as u32 as i32)
    }

    pub(crate) fn get_u32(&self, name: &std::ffi::CStr) -> Option<u32> {
        self.get(self.layout.get_u32, name).map(|v| v as u32)
    }
}

/// The core's functions and what init gave.
pub(crate) struct Ngx {
    pub(crate) capability: GetParams,
    pub(crate) allocate: GetParams,
    pub(crate) destroy: DestroyParams,
    pub(crate) create: CreateFeature,
    pub(crate) evaluate: EvaluateFeature,
    pub(crate) release: ReleaseFeature,
    pub(crate) layout: Layout,
    preset: u32,
    /// Per-mode SR presets `[DLAA, Quality, Balanced, Performance, UltraPerformance, UltraQuality]`.
    mode_presets: [u32; 6],
    negate_jitter: bool,
    /// `SuperSamplingDenoising.Available == 1` (`nvngx_dlssd.dll`).
    rr: bool,
    rr_preset: u32,
}

// SAFETY: function pointers into the core, and plain values.
unsafe impl Send for Ngx {}
// SAFETY: as above; calls into NGX go under [`LOCK`].
unsafe impl Sync for Ngx {}

static NGX: OnceLock<Ngx> = OnceLock::new();
/// Alternate NGX core for DLSS Frame Generation on AMD RDNA 3/4 GPUs (`nvngx.dll_dlssg_host.dll` from d4r).
static FG_NGX: OnceLock<Result<(Ngx, String), String>> = OnceLock::new();

/// NGX, once [`prepare`] made it ready.
pub(crate) fn ngx() -> Option<&'static Ngx> {
    NGX.get()
}

/// NGX core for DLSS Frame Generation: native NVIDIA driver NGX when available, else
/// `nvngx.dll_dlssg_host.dll` (d4r's Windows DXIL host for `nvngx_dlssg.dll` on AMD RDNA 3/4).
pub(crate) fn fg_ngx() -> Option<&'static Ngx> {
    if let Some(native) = NGX.get() {
        return Some(native);
    }
    if !fg_host_wanted() || crate::host::host().is_none() {
        return None;
    }
    FG_NGX.get_or_init(load_fg_host).as_ref().ok().map(|(ngx, _)| ngx)
}

fn fg_host_wanted() -> bool {
    std::env::var("LARP_DLSSG").is_ok_and(|v| v.trim() == "1")
}

pub(crate) fn fg_host_error() -> Option<String> {
    if NGX.get().is_some() {
        return None;
    }
    if !fg_host_wanted() {
        return Some("NGX is not ready, and DLSS-G through d4r is off (set LARP_DLSSG=1)".to_owned());
    }
    FG_NGX.get().and_then(|r| r.as_ref().err().cloned())
}

fn fg_host_candidates() -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    if let Ok(env_path) = std::env::var("LARP_DLSSG_HOST_PATH") {
        let p = std::path::PathBuf::from(env_path.trim());
        if p.is_file() {
            out.push(p);
        } else if !p.as_os_str().is_empty() {
            out.push(p.join("nvngx.dll_dlssg_host.dll"));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join("d4r").join("fg").join("dlssg").join("nvngx.dll_dlssg_host.dll"));
        out.push(dir.join("dlssg").join("nvngx.dll_dlssg_host.dll"));
    }
    out
}

fn load_fg_host() -> Result<(Ngx, String), String> {
    use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let path = fg_host_candidates()
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| "no nvngx.dll_dlssg_host.dll in bin\\d4r\\fg\\dlssg\\ or LARP_DLSSG_HOST_PATH".to_owned())?;
    let w = wide(&path.display().to_string());
    // SAFETY: terminated UTF-16 path; altered search path lets dlssg_host find its own ini & nvngx_dlssg.dll.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("could not load {}", path.display()));
    }
    let module = module as usize;
    let init = export(module, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let get_capability = export(module, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let allocate = export(module, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let destroy = export(module, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let create = export(module, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let evaluate = export(module, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let release = export(module, c"NVSDK_NGX_D3D12_ReleaseFeature")?;
    // SAFETY: standard NGX D3D12 export signatures implemented by nvngx.dll_dlssg_host.dll.
    let (init, get_capability, allocate, destroy, create, evaluate, release): (
        InitProjectId,
        GetParams,
        GetParams,
        DestroyParams,
        CreateFeature,
        EvaluateFeature,
        ReleaseFeature,
    ) = unsafe {
        (
            std::mem::transmute::<usize, InitProjectId>(init),
            std::mem::transmute::<usize, GetParams>(get_capability),
            std::mem::transmute::<usize, GetParams>(allocate),
            std::mem::transmute::<usize, DestroyParams>(destroy),
            std::mem::transmute::<usize, CreateFeature>(create),
            std::mem::transmute::<usize, EvaluateFeature>(evaluate),
            std::mem::transmute::<usize, ReleaseFeature>(release),
        )
    };
    let folder = path.parent().map(|d| d.display().to_string());
    let paths: &'static [*const u16] = Box::leak(
        folder.as_deref().map(|p| Box::leak(wide(p).into_boxed_slice()).as_ptr()).into_iter().collect(),
    );
    let log = dlss_log_enabled();
    let info: &'static CommonInfo = Box::leak(Box::new(CommonInfo {
        paths: if paths.is_empty() { std::ptr::null() } else { paths.as_ptr() },
        path_count: paths.len() as u32,
        internal: std::ptr::null_mut(),
        log: log.then_some(ngx_log as LogCallback),
        log_level: u32::from(log),
        other_sinks_off: false,
    }));
    let data = wide(&std::env::temp_dir().to_string_lossy());
    const PROJECT: &std::ffi::CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    // SAFETY: terminated strings, live D3D12 host device, static CommonInfo.
    let result = unsafe {
        init(
            PROJECT.as_ptr().cast(),
            NGX_ENGINE_CUSTOM,
            c"1.0".as_ptr().cast(),
            data.as_ptr(),
            host.device.as_raw(),
            NGX_VERSION_API,
            info,
        )
    };
    if !succeeded(result) {
        return Err(format!("dlssg_host init refused ({result:#x})"));
    }
    let layout = probe(allocate, destroy).ok_or("dlssg_host parameter maps have unknown layout")?;
    let label = path.display().to_string();
    tracing::info!(core = %label, layout = layout.name, "DLSS Frame Generation: loaded d4r dlssg_host on host D3D12");
    Ok((
        Ngx {
            capability: get_capability,
            allocate,
            destroy,
            create,
            evaluate,
            release,
            layout,
            preset: PRESET_K,
            mode_presets: [PRESET_K, PRESET_K, PRESET_K, PRESET_M, PRESET_L, PRESET_K],
            negate_jitter: false,
            rr: false,
            rr_preset: 0,
        },
        label,
    ))
}

/// NGX's calls are not thread-safe: every one goes under this.
static LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A UTF-16 string, terminated.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// The folders the registry names for NGX's core, in the order NVIDIA's
/// own loader reads them (`nvsdk_ngx_loader.h`): the driver's keys (a
/// driver installed into the driver store), then the older location, which
/// is the one Wine and Proton set. The loader's first source, a query of
/// the adapter for the same path, is not made.
fn core_folders() -> Vec<String> {
    [
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"SOFTWARE\NVIDIA Corporation\Global\NGXCore", "FullPath"),
    ]
    .into_iter()
    .filter_map(|(key, value)| registry_text(key, value))
    .collect()
}

/// A text value under `HKEY_LOCAL_MACHINE`.
fn registry_text(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let key = wide(key);
    let value = wide(value);
    let mut buffer = vec![0u16; 1024];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: terminated strings and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// NVIDIA's updater opt-out env var; `_nvngx.dll` reads it once at load time.
const NO_UPDATER: &str = "__NGX_DISABLE_UPDATER";

fn keep_to_our_model_msg(already_loaded: bool) -> &'static str {
    if already_loaded {
        "__NGX_DISABLE_UPDATER=1 set, but _nvngx.dll was already loaded in this process: it may not see it"
    } else {
        "__NGX_DISABLE_UPDATER=1 set before loading _nvngx.dll: OTA updater and driver model store disabled"
    }
}

/// Checks whether `_nvngx.dll` is already mapped and sets `__NGX_DISABLE_UPDATER=1`
/// before loading the NGX core (`128-claudetheftauto-hustler` `ngx.rs`, GPL-3.0-or-later).
fn keep_to_our_model() {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    let w = wide("_nvngx.dll");
    // SAFETY: NUL-terminated UTF-16 DLL name; plain query.
    let early = !unsafe { GetModuleHandleW(w.as_ptr()) }.is_null();
    // SAFETY: Rust 2024 env mutation during one-time NGX init before loading `_nvngx.dll`.
    unsafe { std::env::set_var(NO_UPDATER, "1") };
    if early {
        tracing::warn!("NGX: {}", keep_to_our_model_msg(true));
    } else {
        tracing::info!("NGX: {}", keep_to_our_model_msg(false));
    }
}

/// Builds `(path, system32_only)` load candidates for the NGX core. Registry paths
/// are fully qualified; bare fallback names are restricted to `LOAD_LIBRARY_SEARCH_SYSTEM32`
/// so an unsigned DLL in the working directory cannot hijack `_nvngx.dll`.
fn core_load_candidates(registry_folders: &[String]) -> Vec<(String, bool)> {
    registry_folders
        .iter()
        .map(|folder| (format!(r"{}\_nvngx.dll", folder.trim_end_matches('\\')), false))
        .chain([("_nvngx.dll".to_owned(), true), ("nvngx.dll".to_owned(), true)])
        .collect()
}

/// Loads NGX's core: from the registry's folders, else from System32 by name.
fn load_core() -> Result<(usize, String), String> {
    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW, LoadLibraryW,
    };
    keep_to_our_model();
    let mut tried = Vec::new();
    for (path, system32_only) in core_load_candidates(&core_folders()) {
        let w = wide(&path);
        // SAFETY: NUL-terminated UTF-16 path; bare names are restricted to System32.
        let module = unsafe {
            if system32_only {
                LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
            } else {
                LoadLibraryW(w.as_ptr())
            }
        };
        if !module.is_null() {
            return Ok((module as usize, path));
        }
        tried.push(path);
    }
    Err(format!("no NGX core ({})", tried.join(", ")))
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("the NGX core has no {}", name.to_string_lossy())),
    }
}

/// Cached opt-in toggle for verbose NGX + per-evaluate input diagnostics (`LARP_DLSS_LOG=1`).
fn dlss_log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_DLSS_LOG").is_some_and(|v| v == "1"))
}

const DLSS_DIAG_DISPATCH_LIMIT: u64 = 8;

/// Pure gate for rate-limited `LARP_DLSS_LOG=1` evaluate input diagnostics:
/// emits whenever a feature is created and on the first
/// [`DLSS_DIAG_DISPATCH_LIMIT`] dispatches.
#[inline]
const fn should_log_dlss_diag(enabled: bool, made_here: bool, seen: u64) -> bool {
    enabled && (made_here || seen < DLSS_DIAG_DISPATCH_LIMIT)
}

/// Pure label for the `ExposureTexture` source bound on a DLSS/RR evaluate call.
#[inline]
const fn exposure_source_label(title_exposure_used: bool) -> &'static str {
    if title_exposure_used {
        "title_exposure"
    } else {
        "none"
    }
}

/// NGX's own log lines (`LARP_DLSS_LOG=1`).
unsafe extern "C" fn ngx_log(message: *const u8, _level: u32, _feature: i32) {
    if message.is_null() {
        return;
    }
    // SAFETY: NGX passes a terminated string, valid for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(message.cast()) };
    tracing::debug!("NGX: the library says: {}", text.to_string_lossy().trim_end());
}

/// Which layout the core's parameter maps have: an integer and a float set
/// and read back on a map of its own. None if neither layout reads them.
fn probe(allocate: GetParams, destroy: DestroyParams) -> Option<Layout> {
    for layout in LAYOUTS {
        let mut params = std::ptr::null_mut();
        // SAFETY: the core's export; it writes the map's pointer.
        if !succeeded(unsafe { allocate(&mut params) }) || params.is_null() {
            return None;
        }
        let map = Map { params, layout };
        map.set_u32(c"larp.probe.u32", 0x1234_5678);
        map.set_f32(c"larp.probe.f32", 2.5);
        let whole = map.get_u32(c"larp.probe.u32") == Some(0x1234_5678)
            && map.get(layout.get_f32, c"larp.probe.f32").map(|v| v as u32) == Some(2.5f32.to_bits());
        // SAFETY: a map from `allocate`.
        unsafe { destroy(params) };
        if whole {
            return Some(layout);
        }
    }
    None
}

/// Default DLSS SR preset when `LARP_DLSS_PRESET` is unset (`#6611`, `09-darner bf9947db`,
/// `BNT-156`): Preset K (11) across all 6 modes on Turing/Ampere/Ada/Blackwell (`PRESET_M`
/// amplified RTGI ScreenProbes boil catastrophically at `rw/dw <= 0.54x`, e.g. `1024x576`
/// `ftf=0.95/1.01 -> 0.56/0.61`, `960x540` `0.83 -> 0.56/0.59`, `1440p 0.5x` noon glimmer
/// `146 -> 119`; `PRESET_K` also outperformed `PRESET_L` `0.90 -> 0.80` and `PRESET_E` `0.98`
/// at `0.3333x`). Explicit `LARP_DLSS_PRESET` overrides all 6 modes.
fn default_preset_for_device(_vendor: u32, _device: u32) -> u32 {
    PRESET_K
}

/// Per-mode DLSS SR Transformer presets (`[DLAA, Quality, Balanced,
/// Performance, UltraPerformance, UltraQuality]`):
/// - Explicit `LARP_DLSS_PRESET` override applies uniformly across all 6 modes.
/// - Default: `PRESET_K` across all 6 modes on every RTX generation (`BNT-156`: avoids
///   `PRESET_M`/`PRESET_L` RTGI ScreenProbes temporal boil at `<= 0.54x`).
fn sr_mode_presets(_vendor: u32, _device: u32, explicit: Option<u32>) -> [u32; 6] {
    if let Some(p) = explicit {
        return [p; 6];
    }
    [PRESET_K; 6]
}

/// Maps NGX `PerfQualityValue` (`5=DLAA, 2=MaxQuality, 1=Balanced, 0=MaxPerf, 3=UltraPerformance, 4=UltraQuality`)
/// to its index inside `mode_presets`.
fn mode_preset_for_quality(mode_presets: [u32; 6], quality: i32) -> u32 {
    match quality {
        5 => mode_presets[0], // DLAA
        2 => mode_presets[1], // Quality
        1 => mode_presets[2], // Balanced
        0 => mode_presets[3], // Performance
        3 => mode_presets[4], // UltraPerformance
        4 => mode_presets[5], // UltraQuality
        _ => mode_presets[1],
    }
}

/// Auto-selected DLSS SR preset when `LARP_DLSS_PRESET=auto` (`35-shadder` `e138276`):
/// Turing/Ampere RTX 20/30 pick fast CNN Preset E (`5`), Ada/Blackwell pick per-mode K/M/L.
fn auto_preset_for_device(vendor: u32, device: u32) -> u32 {
    const PRESET_E: u32 = 5;
    if vendor == crate::vendor::NVIDIA && (0x1E00..=0x25FF).contains(&device) {
        PRESET_E
    } else {
        PRESET_K
    }
}

fn parse_preset_value(value: Option<&str>, default: u32) -> Result<u32, &str> {
    let v = value.unwrap_or("").trim();
    if v.is_empty() {
        return Ok(default);
    }
    match v.parse::<u32>() {
        Ok(n @ 0..=15) => Ok(n),
        _ => match v.to_ascii_uppercase().as_bytes() {
            [c @ b'A'..=b'O'] => Ok(u32::from(c - b'A') + 1),
            _ => Err(v),
        },
    }
}

/// The preset asked (`LARP_DLSS_PRESET`: `auto`, a letter, or `0..=15`), else
/// [`sr_mode_presets`] defaults, together with its per-mode table and log source label.
fn preset() -> (u32, [u32; 6], &'static str) {
    let vendor = crate::vendor::vendor();
    let device = crate::vendor::device();
    let default = default_preset_for_device(vendor, device);
    let default_modes = sr_mode_presets(vendor, device, None);
    let default_source = if crate::vendor::turing_or_ampere(vendor, device) {
        "default for RTX 20/30 (K)"
    } else {
        "default per-mode (K/M/L)"
    };
    let value = std::env::var("LARP_DLSS_PRESET").ok();
    let trimmed = value.as_deref().map(str::trim).unwrap_or("");
    if trimmed.eq_ignore_ascii_case("auto") {
        let auto = auto_preset_for_device(vendor, device);
        let modes = if auto != PRESET_K { [auto; 6] } else { default_modes };
        return (auto, modes, "LARP_DLSS_PRESET=auto");
    }
    match parse_preset_value(value.as_deref(), default) {
        Ok(preset) if !trimmed.is_empty() => (preset, sr_mode_presets(vendor, device, Some(preset)), "LARP_DLSS_PRESET"),
        Ok(preset) => (preset, default_modes, default_source),
        Err(v) => {
            tracing::warn!(
                "LARP_DLSS_PRESET=\"{v}\" is no preset NGX has (A to O, or 0 to 15): preset {} is asked",
                preset_name(default)
            );
            (default, default_modes, default_source)
        }
    }
}

/// Guards DLSS RR preset F on native NVIDIA drivers below `580.00` (`01-vodka 07f9db8`, `W16A-5`),
/// delegating to the unified resolver in [`crate::rr::resolve_rr_preset_for`].
fn rr_preset_for(raw: &str, wine: bool, driver: impl FnOnce() -> Option<u32>) -> (u32, Option<u32>, bool) {
    crate::rr::resolve_rr_preset_for(raw, wine, driver)
}

fn preset_name(preset: u32) -> String {
    match preset {
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

/// The DLSS model folder configured via `LARP_DLSS_PATH` (or auto-discovered
/// beside `larp.exe` / `LARP_STREAMLINE_DIR`), if any.
pub(crate) fn model_folder() -> Option<String> {
    std::env::var("LARP_DLSS_PATH")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .or_else(|| {
            let mut candidates = Vec::new();
            if let Some(dir) = std::env::var_os("LARP_STREAMLINE_DIR").filter(|d| !d.is_empty()) {
                candidates.push(std::path::PathBuf::from(dir));
            }
            if let Some(exe_dir) = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
            {
                candidates.push(exe_dir.join("dlss"));
                candidates.push(exe_dir.join("streamline"));
                candidates.push(exe_dir.join("streamline").join("bin").join("x64"));
            }
            candidates
                .into_iter()
                .find(|d| d.join("nvngx_dlss.dll").is_file())
                .map(|d| d.to_string_lossy().into_owned())
        })
}

/// Opt-in policy for forwarding the title's FidelityFX reactive mask (`0xD8`) to
/// NGX `DLSS.Input.Bias.Current.Color.Mask` (`LARP_DLSS_REACTIVE_MASK=off|on|cnn`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReactiveMaskMode {
    Off,
    On,
    Cnn,
}

fn parse_reactive_mask_mode(raw: Option<&str>) -> ReactiveMaskMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("on" | "1" | "true" | "yes") => ReactiveMaskMode::On,
        Some("cnn") => ReactiveMaskMode::Cnn,
        _ => ReactiveMaskMode::Off,
    }
}

fn reactive_mask_mode() -> ReactiveMaskMode {
    static MODE: OnceLock<ReactiveMaskMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_reactive_mask_mode(std::env::var("LARP_DLSS_REACTIVE_MASK").ok().as_deref()))
}

/// Presets J/K/L/M (10..=13) are Transformer models where `BiasCurrentColor` is
/// formally deprecated by NVIDIA's DLSS 310.4.0+ Programming Guide.
fn is_transformer_preset(preset: u32) -> bool {
    matches!(preset, 10..=15)
}

fn reactive_mask_enabled(ngx: &Ngx, rr: bool) -> bool {
    if rr {
        return false;
    }
    match reactive_mask_mode() {
        ReactiveMaskMode::Off => false,
        ReactiveMaskMode::On => true,
        ReactiveMaskMode::Cnn => !is_transformer_preset(ngx.preset),
    }
}

/// Makes NGX ready on the host device, before the title runs: loads the
/// core, initialises it with a project identifier, asks whether DLSS is
/// there and checks the parameter maps' layout. Ok: the line to print;
/// Err: why DLSS is not used.
pub fn prepare() -> Result<String, String> {
    let _zone = larp_tracy::zone!("upscaler: prepare");
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    crate::vendor::nvidia_only()?;
    if crate::hostcaps::pretend_pascal() {
        return Err("LARP_PRETEND_GPU=pascal: a GeForce GTX card has no DLSS".to_owned());
    }
    let (module, core) = load_core()?;
    let init = export(module, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let get_capability = export(module, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let allocate = export(module, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let destroy = export(module, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let create = export(module, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let evaluate = export(module, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let release = export(module, c"NVSDK_NGX_D3D12_ReleaseFeature")?;
    // SAFETY: the core's exports, of these signatures (`nvsdk_ngx.h`).
    let (init, get_capability, allocate, destroy, create, evaluate, release): (
        InitProjectId,
        GetParams,
        GetParams,
        DestroyParams,
        CreateFeature,
        EvaluateFeature,
        ReleaseFeature,
    ) = unsafe {
        (
            std::mem::transmute::<usize, InitProjectId>(init),
            std::mem::transmute::<usize, GetParams>(get_capability),
            std::mem::transmute::<usize, GetParams>(allocate),
            std::mem::transmute::<usize, DestroyParams>(destroy),
            std::mem::transmute::<usize, CreateFeature>(create),
            std::mem::transmute::<usize, EvaluateFeature>(evaluate),
            std::mem::transmute::<usize, ReleaseFeature>(release),
        )
    };
    // The model's folder, searched after the program's own (plus Streamline's
    // folder if present, where `nvngx_dlssg.dll` often lives).
    let model = model_folder();
    let streamline_dir = crate::slfg::dir()
        .map(|p| p.to_string_lossy().into_owned())
        .filter(|p| model.as_deref() != Some(p.as_str()));
    // Kept for the run: NGX may look in the folder after init returns.
    let paths: &'static [*const u16] = Box::leak(
        model
            .as_deref()
            .into_iter()
            .chain(streamline_dir.as_deref())
            .map(|p| Box::leak(wide(p).into_boxed_slice()).as_ptr())
            .collect(),
    );
    let log = dlss_log_enabled();
    let info: &'static CommonInfo = Box::leak(Box::new(CommonInfo {
        paths: if paths.is_empty() { std::ptr::null() } else { paths.as_ptr() },
        path_count: paths.len() as u32,
        internal: std::ptr::null_mut(),
        log: log.then_some(ngx_log as LogCallback),
        log_level: u32::from(log),
        other_sinks_off: false,
    }));
    // NGX writes its own files (logs) under this folder.
    let data = wide(&std::env::temp_dir().to_string_lossy());
    // A project identifier of ours (GUID form), engine "custom".
    const PROJECT: &std::ffi::CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    // SAFETY: the export, with terminated strings, the live host device and
    // an information block that outlives the call.
    let result = unsafe {
        init(
            PROJECT.as_ptr().cast(),
            NGX_ENGINE_CUSTOM,
            c"1.0".as_ptr().cast(),
            data.as_ptr(),
            host.device.as_raw(),
            NGX_VERSION_API,
            info,
        )
    };
    if !succeeded(result) {
        if is_ngx_oom(result) {
            tracing::warn!(
                result = format_args!("{result:#x}"),
                core = %core,
                "DLSS: NGX init ran out of GPU memory (0xBAD0000D); falling back cleanly"
            );
        }
        return Err(format!("NGX init refused ({result:#x}; core {core})"));
    }
    let layout = probe(allocate, destroy).ok_or("NGX's parameter maps have neither known layout")?;
    let mut caps = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { get_capability(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        if is_ngx_oom(result) {
            tracing::warn!(
                result = format_args!("{result:#x}"),
                "DLSS: NGX capability query ran out of GPU memory (0xBAD0000D); falling back cleanly"
            );
        }
        return Err(format!("NGX gave no capability parameters ({result:#x})"));
    }
    let map = Map { params: caps, layout };
    let available = map.get_i32(c"SuperSampling.Available");
    let old_driver = map.get_i32(c"SuperSampling.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"SuperSampling.FeatureInitResult");
    // `nvsdk_ngx_defs_dlssd.h`: ray reconstruction (`nvngx_dlssd.dll`).
    let rr_available = map.get_i32(c"SuperSamplingDenoising.Available");
    let rr_old_driver = map.get_i32(c"SuperSamplingDenoising.NeedsUpdatedDriver");
    let rr_init_result = map.get_i32(c"SuperSamplingDenoising.FeatureInitResult");
    let opt_render = (
        map.get_u32(c"DLSS.OptimalSettings.RenderSize.Width"),
        map.get_u32(c"DLSS.OptimalSettings.RenderSize.Height"),
    );
    // SAFETY: a map from `get_capability`, which the caller destroys.
    unsafe { destroy(caps) };
    if let (Some(w), Some(h)) = opt_render {
        tracing::info!(width = w, height = h, "NGX GetOptimalSettings capability render size");
    }
    if old_driver.is_some_and(|v| v != 0) {
        return Err("DLSS needs a newer driver".to_owned());
    }
    if available != Some(1) {
        return Err(format!(
            "DLSS is not available (SuperSampling.Available {available:?}, FeatureInitResult {init_result:?}; \
             model folder {})",
            model.as_deref().unwrap_or("none: LARP_DLSS_PATH unset")
        ));
    }
    let (preset, mode_presets, preset_source) = preset();
    let negate_jitter = std::env::var("LARP_DLSS_JITTER").as_deref() == Ok("negate");
    let rr_vram_bytes = adapter_vram_bytes();
    let rr_vram_ok = dlss_rr_vram_ok(rr_vram_bytes, dlss_rr_allow_low_vram_env());
    let rr_why = if rr_old_driver.is_some_and(|v| v != 0) {
        Some("DLSS Ray Reconstruction needs a newer driver".to_owned())
    } else if rr_available != Some(1) {
        Some(format!(
            "DLSS Ray Reconstruction is not available (SuperSamplingDenoising.Available {rr_available:?}, \
             FeatureInitResult {rr_init_result:?}; nvngx_dlssd.dll in the model folder?)"
        ))
    } else if !rr_vram_ok {
        let vram_mib = rr_vram_bytes.unwrap_or(0) >> 20;
        let min_mib = DLSS_RR_MIN_VRAM_BYTES >> 20;
        tracing::info!(
            vram_mib,
            min_mib,
            "DLSS Ray Reconstruction auto-disabled on <=6 GiB GPU (VRAM headroom guard, BNT-189); falling back to DLSS SR; set LARP_DLSS_RR_ALLOW_LOW_VRAM=1 to force"
        );
        Some(format!(
            "auto-disabled on <=6 GiB GPU ({vram_mib} MiB < {min_mib} MiB, BNT-189); using DLSS SR instead; set LARP_DLSS_RR_ALLOW_LOW_VRAM=1 to force"
        ))
    } else {
        None
    };
    if let Some(why) = &rr_why {
        missing(DLSS_RR, why);
    }
    let rr_preset = {
        let raw = std::env::var("LARP_DLSS_RR_PRESET")
            .or_else(|_| std::env::var("LARP_RR_PRESET"))
            .unwrap_or_default();
        let (preset, fallback, valid) = rr_preset_for(&raw, crate::host::on_wine(), driver_version);
        if !valid && !raw.is_empty() {
            tracing::warn!("LARP_DLSS_RR_PRESET={raw}: not one of default, d, e, f; the default taken");
        }
        if let Some(version) = fallback {
            tracing::warn!(
                "DLSS RR: NVIDIA driver {}.{:02} is below 580.00, using preset E instead of F",
                version / 100,
                version % 100
            );
        }
        preset
    };
    let _ = NGX.set(Ngx {
        capability: get_capability,
        allocate,
        destroy,
        create,
        evaluate,
        release,
        layout,
        preset,
        mode_presets,
        negate_jitter,
        rr: rr_why.is_none(),
        rr_preset,
    });
    Ok(format!(
        "NGX core {core}, model folder {}, preset {} ({preset_source}), parameter maps with {}{}; {}",
        model.as_deref().unwrap_or("none (the program's own)"),
        preset_name(preset),
        layout.name,
        if negate_jitter { ", jitter negated (LARP_DLSS_JITTER=negate)" } else { "" },
        match &rr_why {
            None => format!(
                "Ray Reconstruction available (dlss-rr; preset {})",
                if rr_preset == 0 { "default".to_owned() } else { preset_name(rr_preset) }
            ),
            Some(why) => why.clone(),
        }
    ))
}

/// The title's mode pick went through the detour: `picked` is what the
/// title's function gave, `answered` what the title is told.
pub fn mode_picked(picked: u32, answered: u32) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if picked != answered && !SAID.swap(true, Relaxed) {
        tracing::debug!(picked, answered, "upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS or FSR");
    }
    FORCED.fetch_add(u64::from(picked != answered), Relaxed);
}

/// A DLSS feature and the parameter map it is evaluated with. Released
/// when the last share goes: the context's, and each host list's that
/// evaluated it ([`crate::host::HostList::hold`]), let go once it has run.
struct Feature {
    handle: usize,
    params: usize,
    /// Render and output size it was made for.
    render: [u32; 2],
    output: [u32; 2],
    /// Made to find the exposure itself (the context's flag, or a dispatch
    /// without an exposure texture).
    auto_exposure: bool,
    /// Ray reconstruction's (else Super Resolution's), and the camera its
    /// map points at (world to view, view to clip), kept while it lives.
    rr: bool,
    camera: Mutex<[[[f32; 4]; 4]; 2]>,
    history: History,
    /// Context creation flags so stashed features (`SPARE`) only serve matching contexts.
    ctx_flags: u32,
}

/// `LARP_DLSS_REUSE` (auto by default; `=0` disables, `=1` forces on): stashes destroyed context
/// features (up to 2: SR + RR) so scene/cutscene/settings frame resets skip the
/// 1.5-2 s NGX feature recreation hitch (larp-frontier e3236731d).
/// In auto mode, cards below `SMALL_CARD_MB` (`<10 GiB`, matching `rrhold::keep_cap()`) or with
/// `<1 GiB` free DXGI budget do not stash destroyed NGX features across resets.
fn parse_reuse_override(raw: Option<&str>) -> Option<bool> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(false),
        "1" | "on" | "true" | "yes" => Some(true),
        _ => None,
    }
}

const SPARE_MIN_FREE_BYTES: u64 = 1 << 30;

fn spare_cap_for(override_on: Option<bool>, own_mb: u32, budget_free: Option<(u64, u64)>) -> usize {
    match override_on {
        Some(false) => 0,
        Some(true) => 2,
        None => {
            if own_mb != 0 && own_mb < crate::dlssfg::SMALL_CARD_MB {
                return 0;
            }
            if budget_free.is_some_and(|(b, u)| b.saturating_sub(u) < SPARE_MIN_FREE_BYTES) {
                return 0;
            }
            2
        }
    }
}

fn reuse_override() -> Option<bool> {
    static OVER: OnceLock<Option<bool>> = OnceLock::new();
    *OVER.get_or_init(|| parse_reuse_override(std::env::var("LARP_DLSS_REUSE").ok().as_deref()))
}

fn spare_cap() -> usize {
    let over = reuse_override();
    let own_mb = crate::vendor::own_mb();
    let budget_free = if over.is_none() && (own_mb == 0 || own_mb >= crate::dlssfg::SMALL_CARD_MB) {
        crate::cardmem::figures().map(|f| (f.budget, f.used))
    } else {
        None
    };
    spare_cap_for(over, own_mb, budget_free)
}

fn reuse_features() -> bool {
    spare_cap() > 0
}

static SPARE: Mutex<Vec<Arc<Feature>>> = Mutex::new(Vec::new());
static REUSED: AtomicU64 = AtomicU64::new(0);
static SPARE_SKIPPED_LOW_VRAM: AtomicU64 = AtomicU64::new(0);

impl Drop for Context {
    fn drop(&mut self) {
        let slots = self.feature.get_mut().unwrap_or_else(|e| e.into_inner());
        let taken: Vec<Arc<Feature>> = slots.iter_mut().filter_map(Option::take).collect();
        if taken.is_empty() {
            return;
        }
        let cap = spare_cap();
        if cap == 0 {
            if reuse_override().is_none() {
                let skipped = SPARE_SKIPPED_LOW_VRAM.fetch_add(taken.len() as u64, Relaxed) + taken.len() as u64;
                let fig = crate::cardmem::figures();
                tracing::info!(
                    own_mb = crate::vendor::own_mb(),
                    budget_mb = fig.map_or(0, |f| f.budget >> 20),
                    used_mb = fig.map_or(0, |f| f.used >> 20),
                    dropped = taken.len(),
                    dlss_spare_skipped_low_vram = skipped,
                    "DLSS: skipped stashing destroyed NGX feature(s) in SPARE under low VRAM (<10 GiB or <1 GiB free; LARP_DLSS_REUSE=1 overrides)"
                );
            }
            return;
        }
        let gone = {
            let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            spare.extend(taken);
            let over = spare.len().saturating_sub(cap);
            spare.drain(..over).collect::<Vec<_>>()
        };
        drop(gone);
    }
}

fn spare_fits(f: &Feature, ctx_flags: u32, render: [u32; 2], output: [u32; 2], auto_exposure: bool, rr: bool) -> bool {
    // Require exact match on an SR auto->explicit exposure transition even when
    // `LARP_RR_FIXES=exposure` is off so NGX recreates with `DLSS_AUTO_EXPOSURE=0`
    // if the title supplies an explicit `ExposureTexture` after frame 0.
    let exact_exposure =
        crate::rrfixes::on(crate::rrfixes::Fix::Exposure) || (!rr && f.auto_exposure && !auto_exposure);
    f.output == output
        && render[0] <= f.render[0]
        && render[1] <= f.render[1]
        && crate::rrfixes::exposure_fits(f.auto_exposure, auto_exposure, exact_exposure)
        && f.rr == rr
        && f.ctx_flags == ctx_flags
}

/// Reusing a stashed `SPARE` feature across upscaler mode changes requires an
/// exact render-size match so a larger feature's preset/history is never reused
/// for a lower-resolution mode (which breaks Ray Reconstruction).
fn taken_fits(
    f: &Feature,
    ctx_flags: u32,
    wanted_render: [u32; 2],
    output: [u32; 2],
    auto_exposure: bool,
    rr: bool,
) -> bool {
    f.render == wanted_render && spare_fits(f, ctx_flags, wanted_render, output, auto_exposure, rr)
}

/// Only the dispatch following a successful evaluation can reproject from
/// the feature's history: the title's motion vectors span one frame. One
/// that never reached NGX (no host list or inputs) leaves the next to
/// start the history again.
/// History older than this (e.g. after pause menu or loading screen) is reset even
/// when the dispatch counter stayed contiguous.
const HISTORY_KEPT: std::time::Duration = std::time::Duration::from_secs(1);

fn history_is_old(since: Option<std::time::Duration>) -> bool {
    since.is_some_and(|gap| gap > HISTORY_KEPT)
}

// ---- Spurious consecutive `title_reset` suppression for DLSS-SR (`46-ravana c4a593be`+`814cfbc2`, W12C-10c) ----

const RESET_WARM_UP: u64 = 3;
const RESET_MOST_MOVE: f32 = 3.0;
const RESET_MOST_TURN: f32 = 5.0;
/// Plastic-number reciprocal steps matching the game's jitter sequence.
const JITTER_STEPS: [f64; 2] = [0.754_877_666_246_692_7, 0.569_840_290_998_053_2];
const JITTER_SLACK: f64 = 1e-3;
const NATIVE_JITTER_PHASES: u64 = 8;
const MIN_JITTER_PHASES: u32 = 16;
const RR_MIN_PHASES: u32 = 32;
const MOST_JITTER_PHASES: u32 = 1024;

fn rr_jitter_floor_32() -> bool {
    static LOGGED_FLOOR: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let floor_32 = rr_active() || (crate::rr::asked() && crate::rr::ready());
    let floor = if floor_32 { RR_MIN_PHASES as u8 } else { MIN_JITTER_PHASES as u8 };
    if LOGGED_FLOOR.swap(floor, Relaxed) != floor {
        tracing::info!(
            dlss_jitter_floor = u32::from(floor),
            "DLSS: Halton jitter phase floor active"
        );
    }
    floor_32
}

fn jitter_phases(render_w: u32, output_w: u32) -> Option<u32> {
    let wide = u64::from(output_w) * u64::from(output_w);
    let drawn = u64::from(render_w) * u64::from(render_w);
    if drawn == 0 {
        return None;
    }
    let floor = if rr_jitter_floor_32() {
        RR_MIN_PHASES
    } else {
        MIN_JITTER_PHASES
    };
    let count = NATIVE_JITTER_PHASES
        .checked_mul(wide)?
        .div_ceil(drawn)
        .max(u64::from(floor));
    u32::try_from(count)
        .ok()
        .filter(|c| (1..=MOST_JITTER_PHASES).contains(c))
}

/// The jitter phases DLSS asks for a render width of `render` and an output
/// width of `display`: NVIDIA's count, `ceil(8 * (display / render)^2)` using
/// exact `u128::div_ceil` arithmetic, with a floor of 16 under SR and 32 while
/// Ray Reconstruction is active (`70-fidelity d03c0b3`, `09-darner ae6d50b3`,
/// `12-funk-larp 73be0b4`).
fn jitter_phase_count_with(render: u32, display: u32, floor_32: bool) -> i32 {
    // Exact integer arithmetic (`09-darner ae6d50b3`, `W15A-9`): avoid `f32::ceil()`
    // rounding jitter on exact ratios (e.g. 2.0x -> 32 instead of 33).
    let num = u128::from(NATIVE_JITTER_PHASES)
        * u128::from(display)
        * u128::from(display);
    let r = u128::from(render.max(1));
    let den = r * r;
    let floor = u128::from(if floor_32 { RR_MIN_PHASES } else { MIN_JITTER_PHASES });
    let phases = num.div_ceil(den).max(floor);
    i32::try_from(phases).unwrap_or(i32::MAX)
}

fn jitter_phase_count(render: u32, display: u32) -> i32 {
    jitter_phase_count_with(render, display, rr_jitter_floor_32())
}

fn jitter_at(phase: u32) -> [f64; 2] {
    JITTER_STEPS.map(|step| 0.5 - (0.5 + f64::from(phase) * step).fract())
}

fn jitter_phase_of(jitter: [f32; 2], phases: u32) -> Option<u32> {
    (0..phases).find(|&phase| {
        jitter_at(phase)
            .iter()
            .zip(jitter)
            .all(|(&sample, given)| (sample - f64::from(given)).abs() <= JITTER_SLACK)
    })
}

fn camera_motion(now: &crate::dlssfg::Camera, before: &crate::dlssfg::Camera) -> (f32, f32) {
    let apart = |row: usize| -> f32 {
        now.matrix[row][..3]
            .iter()
            .zip(&before.matrix[row][..3])
            .map(|(a, b)| (a - b) * (a - b))
            .sum()
    };
    (apart(3), (apart(0) + apart(1) + apart(2)) / 2.0)
}

fn most_turn_chord_sq() -> f32 {
    let chord = 2.0 * (RESET_MOST_TURN / 2.0).to_radians().sin();
    chord * chord
}

#[derive(Debug, Clone, Copy)]
struct ResetSample {
    dispatch: u64,
    textures: [usize; 4],
    render: [u32; 2],
    output: [u32; 2],
    lens: [f32; 3],
    phase: u32,
    phases: u32,
    camera: crate::dlssfg::Camera,
}

impl ResetSample {
    fn from_parts(
        dispatch: u64,
        textures: [usize; 4],
        render: [u32; 2],
        output: [u32; 2],
        planes: [f32; 2],
        fov: f32,
        depth_inverted: bool,
        raw_jitter: [f32; 2],
        camera: Option<crate::dlssfg::Camera>,
    ) -> Option<Self> {
        let camera = camera?;
        if !crate::dlssfg::camera_fits(&camera, planes, fov, depth_inverted) {
            return None;
        }
        let phases = jitter_phases(render[0], output[0])?;
        let phase = jitter_phase_of(raw_jitter, phases)?;
        Some(Self {
            dispatch,
            textures,
            render,
            output,
            lens: [planes[0], planes[1], fov],
            phase,
            phases,
            camera,
        })
    }

    fn follows(&self, before: &Self) -> bool {
        let cam_lens = |c: &crate::dlssfg::Camera| [c.near, c.far, c.fov_degrees, c.aspect].map(f32::to_bits);
        let same = before.dispatch.checked_add(1) == Some(self.dispatch)
            && self.textures == before.textures
            && self.render == before.render
            && self.output == before.output
            && self.lens.map(f32::to_bits) == before.lens.map(f32::to_bits)
            && self.phases == before.phases
            && self.phase == (before.phase + 1) % self.phases
            && cam_lens(&self.camera) == cam_lens(&before.camera);
        let (moved, turned) = camera_motion(&self.camera, &before.camera);
        same && (moved > 0.0 || turned > 0.0)
            && moved <= RESET_MOST_MOVE * RESET_MOST_MOVE
            && turned <= most_turn_chord_sq()
    }
}

#[derive(Debug, Default)]
struct ResetGuard {
    last: Option<(ResetSample, u64)>,
}

impl ResetGuard {
    fn started(&mut self, reset: bool, sample: Option<ResetSample>) -> bool {
        let Some(sample) = sample.filter(|_| reset) else {
            self.last = None;
            return reset;
        };
        let run = match &self.last {
            Some((before, run)) if sample.follows(before) => run.saturating_add(1),
            _ => 1,
        };
        self.last = Some((sample, run));
        run <= RESET_WARM_UP
    }

    fn forget(&mut self) {
        self.last = None;
    }
}

static RESET_GUARD: Mutex<ResetGuard> = Mutex::new(ResetGuard { last: None });
static RESETS_KEPT: AtomicU64 = AtomicU64::new(0);
static RESETS_UNSEEN: AtomicU64 = AtomicU64::new(0);
static RESET_KEPT_SAID: AtomicBool = AtomicBool::new(false);

fn reset_guard_started(
    title_reset: bool,
    dispatch: u64,
    textures: [usize; 4],
    render: [u32; 2],
    output: [u32; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    raw_jitter: [f32; 2],
) -> bool {
    let sample = if title_reset {
        ResetSample::from_parts(
            dispatch,
            textures,
            render,
            output,
            planes,
            fov,
            depth_inverted,
            raw_jitter,
            crate::dlssfg::camera_now(),
        )
    } else {
        None
    };
    if title_reset && sample.is_none() {
        RESETS_UNSEEN.fetch_add(1, Relaxed);
    }
    let started = RESET_GUARD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .started(title_reset, sample);
    if title_reset && !started {
        RESETS_KEPT.fetch_add(1, Relaxed);
        if !RESET_KEPT_SAID.swap(true, Relaxed) {
            tracing::info!(
                warm_up = RESET_WARM_UP,
                "DLSS-SR: keeping temporal history through repeated consecutive title resets"
            );
        }
    }
    started
}

fn reset_guard_forget() {
    RESET_GUARD.lock().unwrap_or_else(|e| e.into_inner()).forget();
}

pub(crate) fn sanitize_jitter(jitter: [f32; 2]) -> [f32; 2] {
    jitter.map(|v| if v.is_finite() { v } else { 0.0 })
}

pub(crate) fn sanitize_mv_scale(scale: [f32; 2]) -> [f32; 2] {
    scale.map(|v| if v.is_finite() && v != 0.0 { v } else { 1.0 })
}

fn sanitize_scalars(pre_exposure: f32, frame_ms: f32) -> (f32, f32) {
    let pre = if pre_exposure.is_finite() && pre_exposure > 0.0 { pre_exposure } else { 1.0 };
    let delta = if frame_ms.is_finite() && frame_ms >= 0.0 { frame_ms } else { 16.667 };
    (pre, delta)
}

#[derive(Default)]
struct History {
    /// The dispatch that follows the last good evaluation; 0, no history.
    next_dispatch: AtomicU64,
    /// Wall-clock time of the last successful evaluation (reset if >1s old).
    last_good: Mutex<Option<std::time::Instant>>,
}

impl History {
    /// Under the NGX lock, with the evaluation.
    fn needs_reset(&self, dispatch: u64, title_reset: bool, now: std::time::Instant) -> bool {
        let gap = self.last_good.lock().unwrap_or_else(|e| e.into_inner()).map(|at| now.saturating_duration_since(at));
        title_reset || self.next_dispatch.load(Relaxed) != dispatch || history_is_old(gap)
    }

    /// A history that `dispatch` does not follow: one or more dispatches
    /// since the last evaluation never reached NGX.
    fn skipped(&self, dispatch: u64) -> bool {
        let next = self.next_dispatch.load(Relaxed);
        next != 0 && next != dispatch
    }

    fn evaluated(&self, dispatch: u64, result: u32, now: std::time::Instant) {
        let ok = succeeded(result);
        self.next_dispatch.store(if ok { dispatch.wrapping_add(1) } else { 0 }, Relaxed);
        *self.last_good.lock().unwrap_or_else(|e| e.into_inner()) = ok.then_some(now);
    }
}

#[cfg(test)]
mod history_tests {
    use std::time::{Duration, Instant};

    use super::{History, LAYOUTS, sanitize_jitter, sanitize_mv_scale, sanitize_scalars};

    const NGX_SUCCESS: u32 = 1;
    const NGX_FAIL: u32 = 0xBAD0_0000;

    #[test]
    fn layout_u64_slots_match_overload_order() {
        let [reverse, declared] = LAYOUTS;
        assert_eq!((reverse.set_u64, reverse.set_pointer, reverse.set_d3d12, reverse.set_i32), (7, 0, 1, 3));
        assert_eq!((declared.set_u64, declared.set_pointer, declared.set_d3d12, declared.set_i32), (0, 7, 6, 4));
    }

    #[test]
    fn a_missed_dispatch_resets_history_once() {
        let h = History::default();
        let t0 = Instant::now();
        assert!(h.needs_reset(1, false, t0));
        h.evaluated(1, NGX_SUCCESS, t0);
        assert!(!h.needs_reset(2, false, t0 + Duration::from_millis(16)));
        assert!(h.needs_reset(3, false, t0 + Duration::from_millis(32)));
        h.evaluated(3, NGX_SUCCESS, t0 + Duration::from_millis(32));
        assert!(!h.needs_reset(4, false, t0 + Duration::from_millis(48)));
        // Pause > 1 s resets history even on contiguous dispatch counter.
        assert!(h.needs_reset(4, false, t0 + Duration::from_secs(2)));
    }

    #[test]
    fn a_failed_evaluation_resets_the_next() {
        let h = History::default();
        let t0 = Instant::now();
        h.evaluated(1, NGX_SUCCESS, t0);
        assert!(h.needs_reset(2, true, t0));
        h.evaluated(2, NGX_FAIL, t0);
        assert!(h.needs_reset(3, false, t0));
        h.evaluated(3, NGX_SUCCESS, t0);
        assert!(!h.needs_reset(4, false, t0));
        assert!(!h.skipped(4));
        assert!(h.skipped(5));
    }

    #[test]
    fn non_finite_dlss_inputs_are_sanitized() {
        assert_eq!(sanitize_jitter([f32::NAN, f32::INFINITY]), [0.0, 0.0]);
        assert_eq!(sanitize_jitter([0.25, -0.5]), [0.25, -0.5]);
        assert_eq!(sanitize_mv_scale([0.0, f32::NEG_INFINITY]), [1.0, 1.0]);
        assert_eq!(sanitize_mv_scale([1920.0, -1080.0]), [1920.0, -1080.0]);
        assert_eq!(sanitize_scalars(f32::NAN, f32::NAN), (1.0, 16.667));
        assert_eq!(sanitize_scalars(-1.0, -5.0), (1.0, 16.667));
        assert_eq!(sanitize_scalars(2.5, 11.1), (2.5, 11.1));
    }

    #[test]
    fn spare_cap_gates_low_vram_cards_and_respects_overrides() {
        use super::{parse_reuse_override, spare_cap_for};
        let gb = 1u64 << 30;
        let mb = 1u64 << 20;
        assert_eq!(parse_reuse_override(None), None);
        assert_eq!(parse_reuse_override(Some("auto")), None);
        assert_eq!(parse_reuse_override(Some("0")), Some(false));
        assert_eq!(parse_reuse_override(Some("off")), Some(false));
        assert_eq!(parse_reuse_override(Some("1")), Some(true));
        assert_eq!(parse_reuse_override(Some("true")), Some(true));
        // Auto: <10 GiB cards (8 GB RTX 5060 / 5060 Ti / GTX 1080) keep 0 spares.
        assert_eq!(spare_cap_for(None, 8151, Some((7 * gb, 4 * gb))), 0);
        assert_eq!(spare_cap_for(None, 8192, None), 0);
        // Auto: >=10 GiB cards keep 2 only while >=1 GiB DXGI headroom remains.
        assert_eq!(spare_cap_for(None, 12288, Some((11 * gb, 8 * gb))), 2);
        assert_eq!(spare_cap_for(None, 12288, Some((11 * gb, 10 * gb + mb))), 0);
        assert_eq!(spare_cap_for(None, 0, None), 2);
        // Explicit overrides always win.
        assert_eq!(spare_cap_for(Some(true), 8151, Some((7 * gb, 7 * gb))), 2);
        assert_eq!(spare_cap_for(Some(false), 16384, Some((15 * gb, 2 * gb))), 0);
    }

    #[test]
    fn sr_idle_reclaims_on_8gb_300_rr_on_big_gpu_and_backs_off_on_quick_recreate() {
        use super::{
            SR_STANDBY_RR_DISPATCHES, SrBackoff, SrIdle, keep_sr_room, resolve_keep_sr_override,
            sr_override,
        };
        use std::sync::Mutex;
        let gb = 1u64 << 30;
        assert!(!keep_sr_room(8 * gb, 4 * gb));
        assert!(keep_sr_room(10 * gb, 9 * gb));
        assert!(!keep_sr_room(12 * gb, 11 * gb + (1 << 20)));
        assert_eq!(sr_override("1"), Some(true));
        assert_eq!(sr_override("off"), Some(false));
        assert_eq!(sr_override("auto"), None);
        assert_eq!(resolve_keep_sr_override(None, None), None);
        assert_eq!(resolve_keep_sr_override(None, Some("1")), Some(true));
        assert_eq!(resolve_keep_sr_override(None, Some("0")), None);
        assert_eq!(resolve_keep_sr_override(Some("1"), None), Some(true));
        assert_eq!(resolve_keep_sr_override(Some("0"), Some("1")), Some(false));

        let backoff = Mutex::new(SrBackoff::Armed);
        let mut idle = SrIdle::default();
        let t0 = Instant::now();
        assert!(!idle.after_rr(1, None, t0, &backoff, || false));
        assert!(!idle.after_rr(2, None, t0 + Duration::from_secs(3), &backoff, || false));
        // Non-contiguous dispatch resets consecutive run.
        assert!(!idle.after_rr(4, None, t0 + Duration::from_secs(4), &backoff, || false));
        assert!(!idle.after_rr(5, None, t0 + Duration::from_secs(5), &backoff, || false));
        assert!(!idle.after_rr(6, None, t0 + Duration::from_secs(6), &backoff, || false));
        assert!(idle.after_rr(7, None, t0 + Duration::from_secs(7), &backoff, || false));

        // On >=10 GiB GPUs (`room() == true`), standby SR still releases at 300 consecutive RR dispatches.
        let backoff_big = Mutex::new(SrBackoff::Armed);
        let mut idle_big = SrIdle::default();
        for n in 1..u64::from(SR_STANDBY_RR_DISPATCHES) {
            assert!(
                !idle_big.after_rr(n, None, t0 + Duration::from_millis(n * 16), &backoff_big, || true),
                "standby SR released early at dispatch {n}"
            );
        }
        assert!(idle_big.after_rr(
            u64::from(SR_STANDBY_RR_DISPATCHES),
            None,
            t0 + Duration::from_millis(u64::from(SR_STANDBY_RR_DISPATCHES) * 16),
            &backoff_big,
            || true,
        ));

        // Non-contiguous dispatch resets the 300-dispatch counter as well.
        let backoff_gap = Mutex::new(SrBackoff::Armed);
        let mut idle_gap = SrIdle::default();
        assert!(!idle_gap.after_rr(1, None, t0, &backoff_gap, || true));
        assert!(!idle_gap.after_rr(2, None, t0 + Duration::from_millis(16), &backoff_gap, || true));
        assert!(!idle_gap.after_rr(4, None, t0 + Duration::from_millis(32), &backoff_gap, || true));
        for step in 1..u64::from(SR_STANDBY_RR_DISPATCHES - 1) {
            assert!(!idle_gap.after_rr(4 + step, None, t0 + Duration::from_millis(32 + step), &backoff_gap, || true));
        }
        assert!(idle_gap.after_rr(
            4 + u64::from(SR_STANDBY_RR_DISPATCHES - 1),
            None,
            t0 + Duration::from_secs(2),
            &backoff_gap,
            || true,
        ));

        // Quick SR recreate (<15s) latches session backoff disabled even at 300 RR dispatches.
        backoff.lock().unwrap().created(t0 + Duration::from_secs(10));
        let mut idle2 = SrIdle::default();
        assert!(
            !(1..=u64::from(SR_STANDBY_RR_DISPATCHES + 10))
                .any(|n| idle2.after_rr(n, None, t0 + Duration::from_secs(20) + Duration::from_millis(n), &backoff, || true))
        );
    }

    #[test]
    fn dlss_refusal_exponential_backoff_scales_600_to_38400() {
        let asked = ([1280, 720], [2560, 1440], true, false);
        let mut r = None;
        for (i, expected) in [600u64, 1200, 2400, 4800, 9600, 19200, 38400, 38400].into_iter().enumerate() {
            let now = i as u64 * 100_000;
            let next = super::RefusalBackoff::record(r, asked, now);
            assert_eq!(next.wait_frames, expected);
            assert!(next.blocked(asked, now + expected - 1));
            assert!(!next.blocked(asked, now + expected));
            assert!(!next.blocked(([1920, 1080], [2560, 1440], true, false), now));
            r = Some(next);
        }
    }
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = NGX.get() else { return };
        let _held = lock();
        // SAFETY: a handle and a map from the core, used by nothing that is
        // still to run (every list that evaluated it held a share).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = format_args!("{result:#x}"), "DLSS: a feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
        RELEASED.fetch_add(1, Relaxed);
    }
}

/// What a context waits for before making a replacement DLSS feature (`09-darner`
/// `323933de` + `9bf84ebe`): drops the old feature first and debounces rapid
/// menu mode changes so 8 GB cards never hold 3+ NGX features at once.
#[derive(Default)]
struct Remake {
    old: Option<Weak<Feature>>,
    survivor: Option<Weak<Feature>>,
    asked: Option<(([u32; 2], [u32; 2], bool, bool), Instant)>,
    gave_up: Option<Instant>,
    said: Option<Instant>,
}

fn remake_settle() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("LARP_DLSS_REMAKE_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1000)
    });
    Duration::from_millis(ms)
}

const REMAKE_MAX_WAIT: Duration = Duration::from_secs(3);

#[derive(Debug, PartialEq, Eq)]
enum RemakeStep {
    Make,
    Settling,
    Releasing,
}

fn remake_step(
    stable: Duration,
    settle: Duration,
    old_alive: bool,
    survivor_alive: bool,
    waited: Duration,
) -> RemakeStep {
    if stable < settle {
        RemakeStep::Settling
    } else if old_alive && (survivor_alive || waited < REMAKE_MAX_WAIT) {
        RemakeStep::Releasing
    } else {
        RemakeStep::Make
    }
}

/// A context the title made.
struct Context {
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    /// Separate NGX feature slots for Super Resolution (`[0]`) and Ray
    /// Reconstruction (`[1]`) (`50-larp-nerr d0d2777`): a temporary RR -> SR
    /// fallback leaves RR intact so returning is 0 ms without NGX stalls.
    feature: Mutex<[Option<Arc<Feature>>; 2]>,
    /// Lock-free shadow of `feature[0].is_some()` so RR frames skip `feature`/`sr_idle`
    /// locks and DXGI memory queries once standby SR is released on `<10 GiB` GPUs.
    sr_slot_live: AtomicBool,
    /// Set whenever `sr_idle` has tracked RR dispatches, so SR-only frames skip `sr_idle.lock()`.
    sr_idle_dirty: AtomicBool,
    /// Idle-SR VRAM reclamation state on `<10 GiB` GPUs (`01-vodka 90aeb8f`).
    sr_idle: Mutex<SrIdle>,
    /// What the last feature that could not be made was asked for (render
    /// and output size, auto exposure, ray reconstruction), backed off exponentially
    /// from 600 to 38,400 frames so transient driver/VRAM refusals recover cleanly.
    refused: Mutex<Option<RefusalBackoff>>,
    /// Free-before-create + menu debounce state (`09-darner 323933de`/`9bf84ebe`).
    remake: Mutex<Remake>,
    /// Made for FSR: the runtime's side ([`crate::fsr`]); none, for DLSS/XeSS.
    fsr: Option<crate::fsr::Context>,
    /// Made for XeSS (`crate::xess`); none for DLSS/FSR.
    xess: Option<crate::xess::Context>,
    /// Context was created for `DLSS_RR` (watch G-buffer and decode guides).
    rr: bool,
    /// Ray reconstruction's run of frames without guides/camera (`crate::rrhold`).
    hold: Mutex<crate::rrhold::Hold>,
    /// Last [`RR_HOLD_RESET_GEN`] epoch observed under `hold`.
    hold_reset_gen: AtomicU64,
    /// Replaced features retained per-context for fast SR<->RR return (`crate::rrhold`).
    kept: Mutex<Vec<Arc<Feature>>>,
    /// Dispatches so far, those the title's list or inputs were missing for
    /// included.
    dispatches: AtomicU64,
    /// When this context's last DLSS dispatch arrived (`crate::host::now_us`; 0 none yet).
    last_dispatch_us: AtomicU64,
}

/// A dispatch this long after its context's last one starts the history anew
/// (`70-fidelity 8b7e6c5`): consecutive dispatches can straddle a pause (menu,
/// load, background window) even when the title reports a normal frame time and
/// requests no reset.
const PAUSE_US: u64 = 1_000_000;

/// Dispatches whose history was started anew for a pause, since the start.
static PAUSES: AtomicU64 = AtomicU64::new(0);

/// How long the dispatch at `now_us` came after the one before it (`last`,
/// which then holds `now_us`), if that exceeds [`PAUSE_US`]; never on the first.
fn pause(last: &AtomicU64, now_us: u64) -> Option<u64> {
    let now_us = now_us.max(1);
    let before = last.swap(now_us, Relaxed);
    let gap = now_us.saturating_sub(before);
    (before != 0 && gap > PAUSE_US).then_some(gap)
}

/// Since the start: features made and released, the detour's answers that
/// were not the title's.
static CREATED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static SR_STANDBY_RELEASED: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: evaluations, failed evaluations or creations,
/// resets asked, dispatches with nothing recorded (no host list or
/// resource), dispatches without an exposure texture, queries by type
/// (phase count, jitter, memory, other), and descriptions not known.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static NO_EXPOSURE: AtomicU64 = AtomicU64::new(0);
static QUERIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The last dispatch's render and output size.
static SIZES: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
/// Diagnostics: the jitter passed since the last report: x and y, least and most.
#[cfg(feature = "diagnostics")]
static JITTER: Mutex<Option<[f32; 4]>> = Mutex::new(None);
/// Diagnostics: the pre-exposure passed since the last report, least and
/// most, and how many were not finite.
#[cfg(feature = "diagnostics")]
static PRE_EXPOSURE: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

/// Diagnostics: what a dispatch asks, as far as it stays the same from
/// frame to frame: the five resources (colour, depth, motion vectors,
/// exposure, output), the render and output sizes, a reset, and whether
/// the pre-exposure and the frame's time are finite and above 0.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Asked {
    resources: [usize; 5],
    sizes: [u32; 4],
    reset: bool,
    sound: [bool; 2],
}

/// Diagnostics: a line at each dispatch that asks something other than the
/// one before it ([`Asked`]), the first 200: the log then has the frame at
/// which the title changed a resource, asked a reset or passed a value no
/// evaluation can use (a picture that goes black and stays so after a
/// change of scene is one of these, or is not the upscaler's).
#[cfg(feature = "diagnostics")]
fn asked(now: Asked, pre_exposure: f32, frame_ms: f32) {
    static LAST: Mutex<Option<Asked>> = Mutex::new(None);
    static SAID: AtomicU64 = AtomicU64::new(0);
    {
        let mut p = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner());
        let p = p.get_or_insert(([f32::MAX, f32::MIN], 0));
        if pre_exposure.is_finite() {
            p.0 = [p.0[0].min(pre_exposure), p.0[1].max(pre_exposure)];
        } else {
            p.1 += 1;
        }
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(now) {
        return;
    }
    let first = last.is_none();
    *last = Some(now);
    drop(last);
    if first || SAID.fetch_add(1, Relaxed) >= 200 {
        return;
    }
    let [colour, depth, vectors, exposure, output] = now.resources;
    tracing::debug!(
        frame = crate::frame::current(),
        colour = format_args!("{colour:#x}"),
        depth = format_args!("{depth:#x}"),
        motion_vectors = format_args!("{vectors:#x}"),
        exposure = format_args!("{exposure:#x}"),
        output = format_args!("{output:#x}"),
        render = format_args!("{}x{}", now.sizes[0], now.sizes[1]),
        upscale = format_args!("{}x{}", now.sizes[2], now.sizes[3]),
        reset = now.reset,
        pre_exposure,
        frame_ms,
        "upscaler: a dispatch asks other than the one before it"
    );
}

fn header_type(desc: *const u8) -> u64 {
    // SAFETY: the title passes a description, its type first.
    unsafe { desc.cast::<u64>().read_unaligned() }
}

fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    // SAFETY: a field of the description the title passed, by the layout
    // of `ffx_upscale.h`.
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

/// `ffxCreateContext(context, description, allocator)`: a context for the
/// upscaler taken ([`upscaler_of`]), fixed for its life; with the title's
/// own taken (the title took the FidelityFX path itself), for the default.
/// A context is written whatever the runtime answered: the title does not
/// test the result (`gctx_ffx_fsr_create_context_q`).
pub extern "system" fn create_context(context: *mut *mut c_void, desc: *const u8, _alloc: *const c_void) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: create context");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != CREATE_UPSCALE {
        once_unknown("create", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    let upscaler = match upscaler_of(taken()) {
        OWN => [DLSS, FSR, XESS, DITTO].into_iter().find(|&u| ready(u)).unwrap_or(DLSS),
        u => u,
    };
    let flags: u32 = read(desc, 0x10);
    let max_render: [u32; 2] = [read(desc, 0x14), read(desc, 0x18)];
    let (fsr, xess, code) = match upscaler {
        FSR | DITTO => {
            let library = if upscaler == DITTO { crate::ffx::Library::Ditto } else { crate::ffx::Library::Amd };
            let (fsr, code) = crate::fsr::create(library, desc);
            (Some(fsr), None, code)
        }
        XESS => (None, Some(crate::xess::create(flags, max_render)), FFX_OK),
        _ => (None, None, FFX_OK),
    };
    let ctx = Context {
        flags,
        max_render,
        max_upscale: [read(desc, 0x1C), read(desc, 0x20)],
        feature: Mutex::new([None, None]),
        sr_slot_live: AtomicBool::new(false),
        sr_idle_dirty: AtomicBool::new(false),
        sr_idle: Mutex::new(SrIdle::default()),
        refused: Mutex::new(None),
        remake: Mutex::new(Remake::default()),
        fsr,
        xess,
        rr: upscaler == DLSS_RR,
        hold: Mutex::default(),
        hold_reset_gen: AtomicU64::new(RR_HOLD_RESET_GEN.load(std::sync::atomic::Ordering::Acquire)),
        kept: Mutex::new(Vec::new()),
        dispatches: AtomicU64::new(0),
        last_dispatch_us: AtomicU64::new(0),
    };
    // Retire stale FG inputs & RR decode bindings on replacement context creation
    // so same-size resets cannot carry stale motion/camera history (`50-larp-nerr 0e8c2d3`).
    static CONTEXTS_CREATED: AtomicU64 = AtomicU64::new(0);
    if CONTEXTS_CREATED.fetch_add(1, Relaxed) > 0 {
        crate::rrdecode::reset();
        crate::rrspec::reset();
        crate::dlssfg::forget_inputs();
        crate::host::drain_for_context_reset();
    }
    RR_LIVE_STATE.store(0, Relaxed);
    if crate::rrfixes::on(crate::rrfixes::Fix::Reset) {
        crate::gbuffer::clear();
        if RR_BROKEN.swap(false, Relaxed) {
            tracing::info!("DLSS Ray Reconstruction: retried with new upscaler context (LARP_RR_FIXES=reset)");
        }
    }
    // The G-buffer is watched, and the guide decode pass made, only for ray
    // reconstruction (zero overhead when off).
    crate::gbuffer::watch(ctx.rr);
    if ctx.rr {
        crate::rrdecode::prepare();
    }
    tracing::info!(
        upscaler = name(upscaler),
        flags = format_args!("{:#x}", ctx.flags),
        hdr = ctx.flags & FFX_HDR != 0,
        depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0,
        auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0,
        max_render = format_args!("{}x{}", ctx.max_render[0], ctx.max_render[1]),
        max_upscale = format_args!("{}x{}", ctx.max_upscale[0], ctx.max_upscale[1]),
        "upscaler: the title made its FidelityFX context"
    );
    // SAFETY: the title's slot for the context.
    unsafe { context.write(Box::into_raw(Box::new(ctx)).cast()) };
    code
}

static COLD_SR_MENU_SKIPS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn should_skip_cold_sr_in_menu(
    ctx_rr: bool,
    rr_active: bool,
    has_sr: bool,
    paused_or_menu: bool,
) -> bool {
    ctx_rr && !rr_active && !has_sr && paused_or_menu
}

/// `ffxDestroyContext(context, allocator)`.
pub extern "system" fn destroy_context(context: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    if context.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`; the title destroys it once.
    let owned_ctx = unsafe { Box::from_raw(ctx.cast::<Context>()) };
    if owned_ctx.fsr.is_none() && owned_ctx.xess.is_none() {
        crate::rrraw::clear();
        crate::rr::detach_guides_if_left_dlss(false);
    }
    drop(owned_ctx);
    reset_guard_forget();
    sanitize::clear();
    if crate::rrfixes::on(crate::rrfixes::Fix::Reset) {
        crate::gbuffer::watch(false);
        crate::gbuffer::clear();
        crate::rrspec::reset();
    }
    // SAFETY: the title's slot.
    unsafe { context.write(std::ptr::null_mut()) };
    crate::host::drain_for_context_reset();
    tracing::debug!("upscaler: the title destroyed its FidelityFX context");
    FFX_OK
}

/// FSR's Halton number (`ffx_fsr3upscaler.cpp` `halton`).
fn halton(index: i32, base: i32) -> f32 {
    let (mut f, mut result) = (1.0f32, 0.0f32);
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        result += f * (current % base) as f32;
        current = (current as f32 / base as f32).floor() as i32;
    }
    result
}

/// `ffxQuery(context, description)`: on an FSR context the runtime's
/// answer ([`crate::fsr::query`]), else answered here.
pub extern "system" fn query(context: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = if context.is_null() { std::ptr::null_mut() } else { unsafe { context.read() } };
    if !ctx.is_null() {
        // SAFETY: made by `create_context`, alive until the title destroys
        // it.
        let ctx = unsafe { &*ctx.cast::<Context>() };
        if let Some(fsr) = &ctx.fsr
            && let Some(code) = crate::fsr::query(fsr, desc)
        {
            let i = match header_type(desc) {
                QUERY_PHASE_COUNT => 0,
                QUERY_JITTER_OFFSET => 1,
                _ => 2,
            };
            QUERIES[i].fetch_add(1, Relaxed);
            return code;
        }
    }
    let desc = desc.cast_const();
    match header_type(desc) {
        QUERY_PHASE_COUNT => {
            QUERIES[0].fetch_add(1, Relaxed);
            let render: u32 = read(desc, 0x10);
            let display: u32 = read(desc, 0x14);
            let out: *mut i32 = read(desc, 0x18);
            if render == 0 || out.is_null() {
                return FFX_PARAMETER;
            }
            // Super Resolution/Ray Reconstruction jitter phase count (floor 16 SR, 32 RR).
            let count = jitter_phase_count(render, display);
            // SAFETY: the title's out pointer.
            unsafe { out.write(count) };
            FFX_OK
        }
        QUERY_JITTER_OFFSET => {
            QUERIES[1].fetch_add(1, Relaxed);
            let index: i32 = read(desc, 0x10);
            let count: i32 = read(desc, 0x14);
            let (x, y): (*mut f32, *mut f32) = (read(desc, 0x18), read(desc, 0x20));
            if count <= 0 || x.is_null() || y.is_null() {
                return FFX_PARAMETER;
            }
            let i = index.rem_euclid(count) + 1;
            // SAFETY: the title's out pointers.
            unsafe {
                x.write(halton(i, 2) - 0.5);
                y.write(halton(i, 3) - 0.5);
            }
            FFX_OK
        }
        QUERY_GPU_MEMORY => {
            QUERIES[2].fetch_add(1, Relaxed);
            let out: *mut u64 = read(desc, 0x10);
            if out.is_null() {
                return FFX_PARAMETER;
            }
            // SAFETY: `FfxApiEffectMemoryUsage`: total, aliasable.
            unsafe {
                out.write_unaligned(0);
                out.add(1).write_unaligned(0);
            }
            FFX_OK
        }
        other => {
            QUERIES[3].fetch_add(1, Relaxed);
            once_unknown("query", other);
            FFX_UNKNOWN_DESCTYPE
        }
    }
}

fn once_unknown(call: &str, kind: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(call, kind = format_args!("{kind:#x}"), "DLSS: a FidelityFX description of a kind not answered (said once)");
    }
}

fn once_failed(what: &str, result: u32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result = format_args!("{result:#x}"),
            "DLSS: a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

fn note_ngx_oom(what: &str, result: u32, rr: bool) {
    FAILED.fetch_add(1, Relaxed);
    static SAID_SR: AtomicBool = AtomicBool::new(false);
    static SAID_RR: AtomicBool = AtomicBool::new(false);
    let flag = if rr { &SAID_RR } else { &SAID_SR };
    if !flag.swap(true, Relaxed) {
        tracing::warn!(
            what,
            result = format_args!("{result:#x}"),
            ray_reconstruction = rr,
            fallback = if rr { "DLSS Super Resolution" } else { "native/bilinear" },
            "DLSS: NGX returned OutOfGPUMemory (0xBAD0000D); releasing feature and falling back cleanly (said once per feature)"
        );
    }
}

fn fallback_bilinear(
    list: &crate::host::HostList,
    color: *mut c_void,
    render: [u32; 2],
    out: *mut c_void,
    upscale: [u32; 2],
) -> bool {
    // SAFETY: `color` and `out` are live host D3D12 resources held for this dispatch.
    unsafe {
        match (
            ID3D12Resource::from_raw_borrowed(&color),
            ID3D12Resource::from_raw_borrowed(&out),
        ) {
            (Some(c), Some(o)) => crate::upscale_fallback::instead_of_dlss(&list.list, c, render, o, upscale),
            _ => false,
        }
    }
}

/// Bilinear fallback for paths reached before `sanitize::record_pair` has run (`A-21`,
/// `20-tequila @ 7d757965`): prefers the sanitized color copy (replacing isolated
/// NaN/Inf texels from finite neighbors instead of turning them dark), while the
/// fallback shader itself clamps non-finite taps bitwise when sanitization is off or skipped.
fn fallback_bilinear_clean(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    color: *mut c_void,
    render: [u32; 2],
    out: *mut c_void,
    upscale: [u32; 2],
) -> bool {
    if !crate::upscale_fallback::enabled() || render.contains(&0) || upscale.contains(&0) {
        return false;
    }
    let color = sanitize::record(list, state, color, sanitize::Kind::Color, render, None).unwrap_or(color);
    fallback_bilinear(list, color, render, out, upscale)
}

/// The perf-quality value for a render-to-output ratio. A size on the
/// title's grid ([`GRID`]) lies a little to either side of its mode's
/// ratio.
fn perf_quality(ratio: f32) -> i32 {
    match ratio {
        r if r >= NATIVE => 5, // DLAA
        r if r >= 0.65 => 2,  // MaxQuality (0.667)
        r if r >= 0.57 => 1,  // Balanced (0.58)
        r if r >= 0.49 => 0,  // MaxPerf (0.5)
        _ => 3,               // UltraPerformance (0.333)
    }
}

/// NGX DLSS-RR contract: never set `DLSS_AUTO_EXPOSURE` on Ray Reconstruction;
/// `ExposureTexture` is bound when present and NULL when absent (`12-funk-larp 73be0b4`).
fn effective_auto_exposure(auto_exposure: bool, rr: bool) -> bool {
    auto_exposure && !rr
}

/// Resolves `(bound_exposure, dlss_auto_exposure)` for DLSS-SR vs DLSS-RR.
///
/// On Ray Reconstruction, preserves the NGX RR contract (`DLSS_AUTO_EXPOSURE` always
/// `false`, `ExposureTexture` uses only the title's exposure). On Super Resolution,
/// binds only the title's exposure texture (when present) and uses auto-exposure
/// otherwise — never injecting the title's `00fae01469d3945d` 1x1 exposure texel
/// (`BNT-108`). Without matching `Pre.Exposure`, binding `00fae01469d3945d`
/// (observed swinging `10,456x`, `0.000117..1.2259`) forces a boot `0x4b -> 0x0b`
/// feature rebuild and amplifies DLSS-SR Preset `K` disocclusion ghosting into an
/// `8-10f` screen-door curtain; `auto_exposure=true` (`0x4b`, `ExposureTexture=NULL`)
/// eliminates `~85-90%` of the ghosting with `0.1-1.4` luma parity across noon,
/// highways, night, golden hour, and panorama at `0` FPS and `0` VRAM cost.
fn resolve_exposure_binding<T: Copy>(
    ctx_flags: u32,
    title_exposure: Option<T>,
    rr: bool,
) -> (Option<T>, bool) {
    if rr {
        return (title_exposure, effective_auto_exposure(true, true));
    }
    (
        title_exposure,
        effective_auto_exposure(ctx_flags & FFX_AUTO_EXPOSURE != 0 || title_exposure.is_none(), false),
    )
}

/// Deduplicates non-null resource pointers while preserving first-seen order
/// for NGX Enhanced `COMMON -> COMMON` handback barriers.
fn dedup_ngx_handback_targets(touched: &[*mut c_void]) -> Vec<*mut c_void> {
    let mut out = Vec::with_capacity(touched.len());
    for &ptr in touched {
        if !ptr.is_null() && !out.contains(&ptr) {
            out.push(ptr);
        }
    }
    out
}

/// Builds one Enhanced `D3D12_TEXTURE_BARRIER` (`COMMON -> COMMON`, `SYNC_ALL`,
/// `ACCESS_COMMON`) that ends D3D12 legacy `ResourceBarrier` state tracking on an
/// NGX-touched texture already in `COMMON` (`128-claudetheftauto-hustler` `plain.rs`, GPL-3.0-or-later).
fn build_ngx_handback_barrier(ptr: *mut c_void) -> windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_BARRIER {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_SUBRESOURCE_RANGE,
        D3D12_BARRIER_SYNC_ALL, D3D12_TEXTURE_BARRIER, D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const _: () = assert!(
        std::mem::size_of::<std::mem::ManuallyDrop<Option<ID3D12Resource>>>() == std::mem::size_of::<*mut c_void>()
    );
    D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
        LayoutBefore: D3D12_BARRIER_LAYOUT_COMMON,
        LayoutAfter: D3D12_BARRIER_LAYOUT_COMMON,
        // SAFETY: borrowed non-owning pointer wrapped in `ManuallyDrop` (never dropped).
        pResource: unsafe { std::mem::transmute_copy(&ptr) },
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: u32::MAX,
            ..Default::default()
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    }
}

/// Stage 0 counter for `NS3-1.4` Tier A #4 (Enhanced `COMMON -> COMMON` NGX handback barriers).
static NGX_HANDBACK_BARRIERS: AtomicU64 = AtomicU64::new(0);

/// Returns true if all tracked subresources of `tex` on `list` are currently in
/// `LAYOUT_COMMON` (safe for a zero-mismatch Enhanced `COMMON -> COMMON` handback
/// barrier without mixing legacy `ResourceBarrier` on Enhanced-layout textures).
fn texture_is_common_on_list(list: &crate::host::HostList, tex: &std::sync::Arc<crate::resource::HostTexture>) -> bool {
    let layouts = list.layouts_now_sourced(tex);
    !layouts.is_empty() && layouts.iter().all(|&(_, l, _)| l == crate::barriers::LAYOUT_COMMON)
}

/// Emits one Enhanced `COMMON -> COMMON` barrier per unique NGX-touched `COMMON`
/// texture to end D3D12 legacy state book-keeping without violating Enhanced-layout
/// textures (`128-claudetheftauto-hustler` `plain.rs`, GPL-3.0-or-later).
fn emit_ngx_handback_barriers(list: &crate::host::HostList, common_touched: &[*mut c_void]) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_TEXTURE, ID3D12GraphicsCommandList7,
    };
    let Ok(list7) = list.list.cast::<ID3D12GraphicsCommandList7>() else {
        return;
    };
    let unique = dedup_ngx_handback_targets(common_touched);
    if unique.is_empty() {
        return;
    }
    let common_handback: Vec<_> = unique.iter().map(|&ptr| build_ngx_handback_barrier(ptr)).collect();
    let common_group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: common_handback.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: common_handback.as_ptr() },
    };
    // SAFETY: valid open CommandList7 and unique live textures verified in `LAYOUT_COMMON`.
    unsafe { list7.Barrier(&[common_group]) };
    let raws: Vec<usize> = unique.iter().map(|&ptr| ptr as usize).collect();
    crate::barriers::graph::invalidate_cross_list_resources_entries(&raws);
    let total = NGX_HANDBACK_BARRIERS.fetch_add(unique.len() as u64, Relaxed) + unique.len() as u64;
    if total == unique.len() as u64 {
        tracing::info!(
            dlss_ngx_handback_barriers = total,
            "DLSS: Enhanced COMMON->COMMON NGX handback barriers active (NS3-1.4)"
        );
    }
}

/// Computes `DLSS.Feature.Create.Flags` from FidelityFX context flags and the
/// resolved `auto_exposure` state (shared by feature creation and `LARP_DLSS_LOG=1`).
#[inline]
const fn feature_create_flags(ctx_flags: u32, auto_exposure: bool) -> i32 {
    let mut flags = 0;
    if ctx_flags & FFX_HDR != 0 {
        flags |= DLSS_IS_HDR;
    }
    if ctx_flags & FFX_DISPLAY_RESOLUTION_MV == 0 {
        flags |= DLSS_MV_LOW_RES;
    }
    if ctx_flags & FFX_MV_JITTERED != 0 {
        flags |= DLSS_MV_JITTERED;
    }
    if ctx_flags & FFX_DEPTH_INVERTED != 0 {
        flags |= DLSS_DEPTH_INVERTED;
    }
    if auto_exposure {
        flags |= DLSS_AUTO_EXPOSURE;
    }
    flags
}

/// Makes a feature on `list` for a render size up to `render` and an output
/// of `output`.
fn make_feature(
    ngx: &Ngx,
    ctx: &Context,
    list: *mut c_void,
    render: [u32; 2],
    output: [u32; 2],
    auto_exposure: bool,
    rr: bool,
) -> Result<Feature, MakeError> {
    let _zone = larp_tracy::zone!("upscaler: make the feature");
    let auto_exposure = effective_auto_exposure(auto_exposure, rr);
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        if is_ngx_oom(result) {
            note_ngx_oom("allocating a parameter map", result, rr);
            return Err(MakeError::OutOfMemory);
        }
        once_failed("allocating a parameter map", result);
        return Err(MakeError::Failed);
    }
    let map = Map { params, layout: ngx.layout };
    let quality = perf_quality(render[0] as f32 / output[0].max(1) as f32);
    let flags = feature_create_flags(ctx.flags, auto_exposure);
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", render[0]);
    map.set_u32(c"Height", render[1]);
    map.set_u32(c"OutWidth", output[0]);
    map.set_u32(c"OutHeight", output[1]);
    map.set_i32(c"PerfQualityValue", quality);
    map.set_i32(c"DLSS.Feature.Create.Flags", flags);
    map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);
    let hints = if rr {
        // `NGX_D3D12_CREATE_DLSSD_EXT`: denoising on, roughness in normals' alpha, HW depth.
        map.set_i32(c"DLSS.Denoise.Mode", 1);
        map.set_u32(c"DLSS.Roughness.Mode", 1);
        map.set_u32(c"DLSS.Use.HW.Depth", 1);
        [
            c"RayReconstruction.Hint.Render.Preset.DLAA",
            c"RayReconstruction.Hint.Render.Preset.Quality",
            c"RayReconstruction.Hint.Render.Preset.Balanced",
            c"RayReconstruction.Hint.Render.Preset.Performance",
            c"RayReconstruction.Hint.Render.Preset.UltraPerformance",
            c"RayReconstruction.Hint.Render.Preset.UltraQuality",
        ]
    } else {
        [
            c"DLSS.Hint.Render.Preset.DLAA",
            c"DLSS.Hint.Render.Preset.Quality",
            c"DLSS.Hint.Render.Preset.Balanced",
            c"DLSS.Hint.Render.Preset.Performance",
            c"DLSS.Hint.Render.Preset.UltraPerformance",
            c"DLSS.Hint.Render.Preset.UltraQuality",
        ]
    };
    let preset = if rr {
        for hint in hints {
            map.set_u32(hint, ngx.rr_preset);
        }
        ngx.rr_preset
    } else {
        for (hint, mode_preset) in hints.into_iter().zip(ngx.mode_presets) {
            map.set_u32(hint, mode_preset);
        }
        mode_preset_for_quality(ngx.mode_presets, quality)
    };
    let mut handle = std::ptr::null_mut();
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the DLSS feature is made");
    let started = Instant::now();
    // SAFETY: an open host list, a map of the core's and its out pointer.
    let feature = if rr { NGX_FEATURE_RAY_RECONSTRUCTION } else { NGX_FEATURE_SUPER_SAMPLING };
    let result = unsafe { (ngx.create)(list, feature, params, &mut handle) };
    memory("right after the DLSS feature is made");
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        if is_ngx_oom(result) {
            note_ngx_oom("creating the feature", result, rr);
            return Err(MakeError::OutOfMemory);
        }
        once_failed("creating the feature", result);
        return Err(MakeError::Failed);
    }
    CREATED.fetch_add(1, Relaxed);
    if !rr {
        SR_BACKOFF.lock().unwrap_or_else(|e| e.into_inner()).created(started);
    }
    tracing::info!(
        render = format_args!("{}x{}", render[0], render[1]),
        output = format_args!("{}x{}", output[0], output[1]),
        perf_quality = quality,
        preset = preset_name(preset),
        flags = format_args!("{flags:#x}"),
        auto_exposure,
        ray_reconstruction = rr,
        "DLSS: feature made"
    );
    Ok(Feature {
        handle: handle as usize,
        params: params as usize,
        render,
        output,
        auto_exposure,
        rr,
        camera: Mutex::new([[[0.0; 4]; 4]; 2]),
        history: History::default(),
        ctx_flags: ctx.flags,
    })
}

/// A title resource's host copy, made readable as a draw's shader view is
/// (`draw.rs` `readable`): the title hands its upscaler inputs in a layout
/// shaders read them in.
fn input(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    input_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// Whether an upscaler can accept a dispatch with these dimensions (neither
/// render nor output side is zero; `47-clancy-larp 89edb50`).
pub(crate) fn sizes_usable(render: [u32; 2], upscale: [u32; 2]) -> bool {
    !render.contains(&0) && !upscale.contains(&0)
}

/// Logs once that a dispatch with unusable dimensions was skipped.
pub(crate) fn refuse_sizes(upscaler: &str, render: [u32; 2], upscale: [u32; 2]) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(
            upscaler,
            render = format_args!("{}x{}", render[0], render[1]),
            upscale = format_args!("{}x{}", upscale[0], upscale[1]),
            "upscaler: dispatch with unusable dimensions skipped; output kept as-is (said once; counted)"
        );
    }
}

/// Whether an input is a format-aliased view placed over another texture
/// (`crate::resource::alias_of`) and whether its copy succeeded
/// (`02-larpcity 3e602471`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placed {
    No,
    Current,
    Stale,
}

/// Copies a placed alias view into its own `COMMON` host texture before any
/// input transitions run.
pub(crate) fn place_alias(list: &crate::host::HostList, resource: This) -> Placed {
    if resource.is_null() {
        return Placed::No;
    }
    match crate::resource::alias_of(resource) {
        None => Placed::No,
        Some(source) => {
            if crate::texture::alias(list, resource, source) {
                Placed::Current
            } else {
                Placed::Stale
            }
        }
    }
}

/// Consumes an input whose alias state was already resolved by [`place_alias`].
pub(crate) fn input_prepared<'a>(
    list: &crate::host::HostList,
    resource: This,
    placed: Placed,
) -> Option<&'a ID3D12Resource> {
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    if resource.is_null() || placed == Placed::Stale {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    if placed != Placed::Current
        && let Some(t) = crate::resource::host_resource(resource)
        && crate::texture::title_written(t)
    {
        crate::texture::used(resource);
    }
    crate::list::uses(list, resource, NON_PIXEL_SHADER_RESOURCE);
    crate::resource::host_resource(resource)
}

/// As [`input`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn input_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    if resource.is_null() {
        return None;
    }
    let aliased = crate::resource::alias_of(resource).is_some_and(|source| crate::texture::alias(list, resource, source));
    #[cfg(feature = "diagnostics")]
    if !aliased
        && let Some(t) = crate::resource::host_resource(resource)
        && crate::texture::title_written(t)
    {
        crate::texture::used(resource);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = aliased;
    crate::list::uses(list, resource, 0x40);
    crate::resource::host_resource(resource)
}

/// The output's host copy: the title hands its upscaler an output in the
/// unordered access layout.
fn output(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    output_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`output`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn output_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    const UNORDERED_ACCESS: u32 = 0x8;
    if resource.is_null() {
        return None;
    }
    crate::list::uses(list, resource, UNORDERED_ACCESS);
    crate::resource::host_resource(resource)
}

fn sr_override(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn resolve_keep_sr_override(keep_sr_env: Option<&str>, rr_standby_env: Option<&str>) -> Option<bool> {
    if let Some(choice) = keep_sr_env.and_then(sr_override) {
        return Some(choice);
    }
    if rr_standby_env.and_then(sr_override) == Some(true) {
        return Some(true);
    }
    None
}

/// `LARP_DLSS_KEEP_SR`: `1`/`on` keeps SR resident, `0`/`off` releases it on
/// the first RR success; `LARP_RR_STANDBY=1` also opts in to keeping standby SR
/// resident. When unset/`auto`, idle SR is reclaimed after `>=4` consecutive RR
/// dispatches & `>=3 s` under `<10 GiB` or `<1 GiB` free VRAM, or after `300`
/// consecutive RR dispatches even on `>=10 GiB` GPUs (with a `15 s` thrash-backoff latch).
fn keep_sr_override() -> Option<bool> {
    static KEEP: OnceLock<Option<bool>> = OnceLock::new();
    *KEEP.get_or_init(|| {
        resolve_keep_sr_override(
            std::env::var("LARP_DLSS_KEEP_SR").ok().as_deref(),
            std::env::var("LARP_RR_STANDBY").ok().as_deref(),
        )
    })
}

enum SrBackoff {
    Armed,
    Released(Instant),
    Disabled,
}

static SR_BACKOFF: Mutex<SrBackoff> = Mutex::new(SrBackoff::Armed);

impl SrBackoff {
    fn created(&mut self, started: Instant) {
        if let Self::Released(released) = *self
            && let Some(elapsed) = started.checked_duration_since(released)
        {
            if elapsed < Duration::from_secs(15) {
                *self = Self::Disabled;
                tracing::info!("DLSS: SR needed again soon after release, keeping it resident for this session");
            } else {
                *self = Self::Armed;
            }
        }
    }
}

const SR_STANDBY_RR_DISPATCHES: u32 = 300;
const SR_PRESSURE_MIN_DISPATCHES: u32 = 4;
const SR_PRESSURE_WAIT: Duration = Duration::from_secs(3);
const SR_ROOM_CHECK_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Default)]
struct SrIdle {
    last_rr: u64,
    clean: u32,
    since: Option<Instant>,
    room_checked_at: Option<Instant>,
}

impl SrIdle {
    fn after_rr(
        &mut self,
        dispatch: u64,
        keep: Option<bool>,
        now: Instant,
        backoff: &Mutex<SrBackoff>,
        room: impl FnOnce() -> bool,
    ) -> bool {
        if let Some(keep) = keep {
            return !keep;
        }
        if self.last_rr.checked_add(1) != Some(dispatch) {
            *self = Self::default();
        }
        self.last_rr = dispatch;
        self.clean = self.clean.saturating_add(1);
        let since = *self.since.get_or_insert(now);
        let standby_due = self.clean >= SR_STANDBY_RR_DISPATCHES;
        let pressure_due = self.clean >= SR_PRESSURE_MIN_DISPATCHES
            && now.duration_since(since) >= SR_PRESSURE_WAIT
            && self
                .room_checked_at
                .is_none_or(|t| now.duration_since(t) >= SR_ROOM_CHECK_INTERVAL);
        if !standby_due && !pressure_due {
            return false;
        }
        let mut backoff = backoff.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*backoff, SrBackoff::Disabled) {
            *self = Self::default();
            return false;
        }
        if !standby_due {
            self.room_checked_at = Some(now);
            if room() {
                // Keep counting consecutive RR dispatches so >=10 GiB GPUs still reclaim at 300.
                return false;
            }
        }
        *self = Self::default();
        *backoff = SrBackoff::Released(now);
        true
    }
}

fn keep_sr_room(budget: u64, used: u64) -> bool {
    budget >= 10 << 30 && budget.saturating_sub(used) >= 1 << 30
}

/// Keep a standby SR/RR sibling feature across same-resolution RR <-> SR mode flips.
fn keep_sr_on() -> bool {
    keep_sr_override() != Some(false) && crate::rrhold::keep_cap() > 0
}

/// Pre-create a standby SR feature when the first RR feature is made on cards
/// with `>=10 GiB` budget and `>=2 GiB` VRAM headroom (`LARP_RR_PREWARM_SR=0` disables).
fn prewarm_sr_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RR_PREWARM_SR")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    }) && keep_sr_on()
}

fn vram_headroom_for_standby_sr() -> bool {
    if crate::vendor::own_mb() < crate::dlssfg::SMALL_CARD_MB {
        return false;
    }
    let Some(f) = crate::cardmem::figures() else {
        return true;
    };
    const MIN_BUDGET: u64 = 10 << 30;
    const MIN_HEADROOM: u64 = 2 << 30;
    f.budget >= MIN_BUDGET && f.budget.saturating_sub(f.used) >= MIN_HEADROOM
}

/// Live DLSS Ray Reconstruction state for reflection bypass (`LARP_RR_REFLECTION_BYPASS`):
/// `0` inactive, `1` active (fresh/reset), `2` active with valid temporal history.
static RR_LIVE_STATE: AtomicU32 = AtomicU32::new(0);

fn dlss_negates(fsr: bool, xess: bool, ngx: Option<bool>) -> bool {
    !fsr && !xess && ngx == Some(true)
}

pub(crate) fn signed_jitter(jitter: [f32; 2], negate: bool) -> [f32; 2] {
    if negate { [-jitter[0], -jitter[1]] } else { jitter }
}

/// True when DLSS Ray Reconstruction evaluated the most recent frame (`50-larp-nerr c2a97eb`).
pub fn ray_reconstruction_active() -> bool {
    RR_LIVE_STATE.load(Relaxed) >= 1
}

/// True when DLSS Ray Reconstruction has valid non-reset temporal history (`50-larp-nerr c2a97eb`).
pub fn ray_reconstruction_has_history() -> bool {
    RR_LIVE_STATE.load(Relaxed) >= 2
}

/// `ffxDispatch(context, description)`: on an FSR context the runtime's
/// dispatch ([`crate::fsr::dispatch`]), else DLSS evaluated where the
/// title's list stands.
pub extern "system" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: evaluate");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != DISPATCH_UPSCALE {
        once_unknown("dispatch", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`, alive until the title destroys it.
    let ctx = unsafe { &*ctx.cast::<Context>() };
    // Avoid recording NGX dispatches onto a removed/hung D3D12 device (`A-10`, matches `fsr.rs`).
    if crate::ffx::device_removed() {
        SKIPPED.fetch_add(1, Relaxed);
        return FFX_ERROR;
    }
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    let title_list = read::<usize>(desc, 0x10) as This;
    // `FfxApiResource`: the resource first, 0x30 bytes each.
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (color, depth, vectors, exposure, reactive, _transparency, out) = (
        resource(0x18),
        resource(0x48),
        resource(0x78),
        resource(0xA8),
        resource(0xD8),
        resource(0x108),
        resource(0x138),
    );
    let reactive_state: u32 = read(desc, 0x100);
    let raw_jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    let jitter = signed_jitter(
        raw_jitter,
        dlss_negates(ctx.fsr.is_some(), ctx.xess.is_some(), NGX.get().map(|ngx| ngx.negate_jitter)),
    );
    let scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let frame_ms: f32 = read(desc, 0x190);
    let pre_exposure: f32 = read(desc, 0x194);
    let reset = read::<u8>(desc, 0x198) != 0;
    let dispatch_flags: u32 = read(desc, 0x1AC);
    if dispatch_flags != 0 && ctx.fsr.is_none() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(flags = format_args!("{dispatch_flags:#x}"), "DLSS: a dispatch has FidelityFX flags DLSS has no input for (said once)");
        }
    }
    for (i, v) in render.iter().chain(&upscale).enumerate() {
        SIZES[i].store(*v, Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    {
        let mut j = JITTER.lock().unwrap_or_else(|e| e.into_inner());
        let j = j.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *j = [j[0].min(jitter[0]), j[1].max(jitter[0]), j[2].min(jitter[1]), j[3].max(jitter[1])];
    }
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                render = format_args!("{}x{}", render[0], render[1]),
                upscale = format_args!("{}x{}", upscale[0], upscale[1]),
                jitter = format_args!("{} {}", jitter[0], jitter[1]),
                motion_scale = format_args!("{} {}", scale[0], scale[1]),
                frame_ms,
                pre_exposure,
                reset,
                exposure_given = !exposure.is_null(),
                upscaler = if ctx.fsr.is_some() { "FSR" } else if ctx.xess.is_some() { "XeSS" } else { "DLSS" },
                "upscaler: the title's first upscaler dispatch"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    asked(
        Asked {
            resources: [color, depth, vectors, exposure, out].map(|r| r as usize),
            sizes: [render[0], render[1], upscale[0], upscale[1]],
            reset,
            sound: [pre_exposure.is_finite() && pre_exposure > 0.0, frame_ms.is_finite() && frame_ms > 0.0],
        },
        pre_exposure,
        frame_ms,
    );
    if upscale[0] > 0 && render[0] > 0 {
        crate::mip_bias::set_scale(Some(render[0] as f32 / upscale[0] as f32));
    }
    if let Some(fsr) = &ctx.fsr {
        return crate::fsr::dispatch(fsr, ctx.flags, desc, title_list);
    }
    if let Some(xess) = &ctx.xess {
        return crate::xess::dispatch(xess, desc, title_list);
    }
    let Some(ngx) = NGX.get() else { return FFX_ERROR };
    note_render(render);
    if !sizes_usable(render, upscale) {
        SKIPPED.fetch_add(1, Relaxed);
        refuse_sizes("DLSS", render, upscale);
        return FFX_PARAMETER;
    }
    let title_render = render;
    let render = if crop_padding() { crop_grid_padding(render, upscale) } else { render };
    if !sizes_usable(render, upscale) {
        SKIPPED.fetch_add(1, Relaxed);
        refuse_sizes("DLSS", render, upscale);
        return FFX_PARAMETER;
    }
    if render != title_render {
        static SAID_CROP: AtomicBool = AtomicBool::new(false);
        if !SAID_CROP.swap(true, Relaxed) {
            tracing::info!(
                from = format_args!("{}x{}", title_render[0], title_render[1]),
                to = format_args!("{}x{}", render[0], render[1]),
                output = format_args!("{}x{}", upscale[0], upscale[1]),
                "DLSS: cropping grid padding past output aspect (LARP_DLSS_CROP_PADDING=1)"
            );
        }
    }
    // After a pause the history is of another moment ([`PAUSE_US`]).
    let paused = pause(&ctx.last_dispatch_us, crate::host::now_us());
    if let Some(gap_us) = paused
        && PAUSES.fetch_add(1, Relaxed) < 8
    {
        tracing::info!(
            dispatch,
            gap_ms = gap_us / 1000,
            "DLSS: history restarted, the dispatch before this one came over a second ago (a pause; said 8 times at most)"
        );
    }
    let reset = reset || paused.is_some();
    let mut code = FFX_ERROR;
    let mut ran = false;
    let (title_color, title_depth, title_vectors, title_exposure, title_out) = (color, depth, vectors, exposure, out);
    let planes: [f32; 2] = [read(desc, 0x19C), read(desc, 0x1A0)];
    let fov: f32 = read(desc, 0x1A4);
    let depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        let found = (input(list, color), input(list, depth), input(list, vectors), output(list, out));
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            if ctx.rr && crate::rr::shed_guides_if_pressured(crate::rr::vram_headroom()) {
                crate::rrdecode::reset();
            }
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = found.0.is_some(),
                    depth = found.1.is_some(),
                    motion_vectors = found.2.is_some(),
                    output = found.3.is_some(),
                    "DLSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the \
                     output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let exposure = input(list, exposure);
        if exposure.is_none() {
            NO_EXPOSURE.fetch_add(1, Relaxed);
        }
        crate::barriers::loom_work(list);
        list.mark_gpu_work();
        let raw = list.list.as_raw();
        let wanted_render = feature_render(ctx.max_render, render, upscale);
        // With no title exposure texture, SR enables `DLSS_AUTO_EXPOSURE` (`0x4b`);
        // NGX RR always uses `false`.
        let (_, sr_auto_exposure) = resolve_exposure_binding(ctx.flags, exposure, false);
        // Ray reconstruction where its guides and camera are available; ride out short
        // missing-guide gaps (`crate::rrhold`) before switching to Super Resolution.
        let rr_inputs = ctx.rr.then(|| rr_inputs(render, planes, fov, depth_inverted));
        let held = match &rr_inputs {
            Some(Ok(_)) => {
                lock_hold_synced(&ctx.hold, &ctx.hold_reset_gen, &RR_HOLD_RESET_GEN).found();
                None
            }
            Some(Err(why)) => hold_frame(ctx, why, render, upscale, effective_auto_exposure(sr_auto_exposure, true)),
            None => None,
        };
        if let Some(inputs) = rr_inputs.as_ref().filter(|_| held.is_none()) {
            rr_fell_back(inputs.as_ref().err().copied());
        }
        let rr_inputs = rr_inputs.and_then(Result::ok);
        let rr = rr_inputs.is_some() || held.is_some();
        let (bound_exposure, auto_exposure) = resolve_exposure_binding(ctx.flags, exposure, rr);
        if ctx.rr && !rr && crate::rr::shed_guides_if_pressured(crate::rr::vram_headroom()) {
            // Release cached decoded DLSS-RR guide buffers after 120f sustained VRAM pressure;
            // in-flight command lists retain their own `Arc` / COM references (`02-larpcity aeee6dc0`).
            crate::rrdecode::reset();
        }
        // The feature for these sizes, made on this list if it is not yet.
        // NGX's creation records into the list (`make_feature`), failed or
        // not: the list's state is NGX's from then on.
        let mut made_here = false;
        let mut reused = false;
        let mut settling = false;
        let mut skipped_cold_sr_menu = false;
        let (feature, old, keep_old, create_oom) = {
            let mut slots = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
            let slot_idx = usize::from(rr);
            let slot = &mut slots[slot_idx];
            if !rr && ctx.sr_idle_dirty.swap(false, Relaxed) {
                *ctx.sr_idle.lock().unwrap_or_else(|e| e.into_inner()) = SrIdle::default();
            }
            let fits = slot
                .as_ref()
                .is_some_and(|f| spare_fits(f, ctx.flags, render, upscale, auto_exposure, rr));
            if !fits
                && should_skip_cold_sr_in_menu(
                    ctx.rr,
                    rr,
                    slot.is_some(),
                    crate::frame::pause_or_map_active(),
                )
            {
                skipped_cold_sr_menu = true;
                (None, None, false, false)
            } else {
            let asked = (wanted_render, upscale, auto_exposure, rr);
            let outcome = if fits {
                (slot.clone(), None, true, false)
            } else {
                // Lock ordering matches failure path: `ctx.feature` -> `ctx.refused` -> `ctx.kept`.
                let mut refused = ctx.refused.lock().unwrap_or_else(|e| e.into_inner());
                let kept = {
                    let mut kept = ctx.kept.lock().unwrap_or_else(|e| e.into_inner());
                    let at = kept
                        .iter()
                        .position(|f| taken_fits(f, ctx.flags, wanted_render, upscale, auto_exposure, rr));
                    at.map(|i| kept.remove(i))
                };
                let spare = if kept.is_some() || !reuse_features() {
                    None
                } else {
                    let mut spares = SPARE.lock().unwrap_or_else(|e| e.into_inner());
                    let at = spares
                        .iter()
                        .position(|f| taken_fits(f, ctx.flags, wanted_render, upscale, auto_exposure, rr));
                    at.map(|i| spares.remove(i))
                };
                if let Some(feature) = kept {
                    reused = true;
                    let mut remake = ctx.remake.lock().unwrap_or_else(|e| e.into_inner());
                    remake.old = None;
                    remake.asked = None;
                    remake.gave_up = None;
                    tracing::info!(
                        render = format_args!("{}x{}", feature.render[0], feature.render[1]),
                        output = format_args!("{}x{}", feature.output[0], feature.output[1]),
                        ray_reconstruction = rr,
                        "DLSS: reused context-kept feature (LARP_DLSS_KEEP)"
                    );
                    let old = slot.replace(feature.clone());
                    (Some(feature), old, true, false)
                } else if let Some(feature) = spare {
                    reused = true;
                    let mut remake = ctx.remake.lock().unwrap_or_else(|e| e.into_inner());
                    remake.old = None;
                    remake.asked = None;
                    remake.gave_up = None;
                    tracing::info!(
                        render = format_args!("{}x{}", feature.render[0], feature.render[1]),
                        output = format_args!("{}x{}", feature.output[0], feature.output[1]),
                        ray_reconstruction = rr,
                        reused = REUSED.fetch_add(1, Relaxed) + 1,
                        "DLSS: reused feature from previous context (LARP_DLSS_REUSE)"
                    );
                    let old = slot.replace(feature.clone());
                    (Some(feature), old, true, false)
                } else if refused.as_ref().is_some_and(|r| r.blocked(asked, crate::frame::current())) {
                    (None, slot.take(), false, false)
                } else {
                    let now = Instant::now();
                    let mut remake = ctx.remake.lock().unwrap_or_else(|e| e.into_inner());
                    // Drop stale cached spares/kept pools before measuring live refcounts.
                    let spares = std::mem::take(&mut *SPARE.lock().unwrap_or_else(|e| e.into_inner()));
                    drop(spares);
                    let kept_old = std::mem::take(&mut *ctx.kept.lock().unwrap_or_else(|e| e.into_inner()));
                    drop(kept_old);
                    // Free the current slot's feature BEFORE making a replacement (`09-darner 323933de`).
                    let dropped_old = slot.take();
                    if let Some(ref f) = dropped_old {
                        remake.old = Some(Arc::downgrade(f));
                        remake.gave_up = Some(now);
                    }
                    let replacing = remake.old.is_some();
                    let step = if replacing {
                        let since = match remake.asked {
                            Some((prev, t)) if prev == asked => t,
                            _ => {
                                remake.asked = Some((asked, now));
                                now
                            }
                        };
                        // `dropped_old` still holds 1 strong ref inside this scope; >1 means lists hold it too.
                        let alive = match &dropped_old {
                            Some(f) => Arc::strong_count(f) > 1,
                            None => remake.old.as_ref().is_some_and(|w| w.strong_count() > 0),
                        };
                        let waited = remake.gave_up.map_or(Duration::ZERO, |t| now - t);
                        let survivor_alive = remake.survivor.as_ref().is_some_and(|w| w.strong_count() > 0);
                        if !survivor_alive {
                            remake.survivor = None;
                        }
                        let step = remake_step(now - since, remake_settle(), alive, survivor_alive, waited);
                        if step == RemakeStep::Make && alive {
                            remake.survivor = remake.old.clone();
                            tracing::info!(
                                waited_ms = waited.as_millis() as u64,
                                "DLSS: old feature outlived settle wait; creating replacement and watching survivor (max 2 live)"
                            );
                        }
                        step
                    } else {
                        RemakeStep::Make
                    };
                    if step != RemakeStep::Make {
                        settling = true;
                        if remake.said.is_none_or(|t| now - t >= Duration::from_secs(5)) {
                            remake.said = Some(now);
                            tracing::info!(
                                held_back = (step == RemakeStep::Releasing && remake.survivor.is_some()),
                                render = format_args!("{}x{}", wanted_render[0], wanted_render[1]),
                                upscale = format_args!("{}x{}", upscale[0], upscale[1]),
                                waiting_for = if step == RemakeStep::Settling {
                                    "mode change to settle"
                                } else {
                                    "old feature release"
                                },
                                "DLSS: deferring feature replacement (LARP_DLSS_REMAKE_SETTLE_MS)"
                            );
                        }
                        (None, dropped_old, false, false)
                    } else {
                        drop(dropped_old);
                        remake.old = None;
                        remake.asked = None;
                        remake.gave_up = None;
                        drop(remake);
                        made_here = true;
                        let made = {
                            let _held = lock();
                            make_feature(ngx, ctx, raw, wanted_render, upscale, auto_exposure, rr)
                        };
                        let create_oom = matches!(made, Err(MakeError::OutOfMemory));
                        let made = made.ok();
                        let now_frame = crate::frame::current();
                        *refused = if made.is_none() {
                            Some(record_refusal_backoff(*refused, asked, now_frame))
                        } else {
                            None
                        };
                        let feature = made.map(Arc::new);
                        *slot = feature.clone();
                        (feature, None, false, create_oom)
                    }
                }
            };
            ctx.sr_slot_live.store(slots[0].is_some(), std::sync::atomic::Ordering::Release);
            outcome
            }
        };
        if skipped_cold_sr_menu {
            let skips = COLD_SR_MENU_SKIPS.fetch_add(1, Relaxed) + 1;
            if skips == 1 || skips.is_multiple_of(256) {
                tracing::info!(
                    dlss_cold_sr_menu_skips = skips,
                    "DLSS: skipped cold SR creation during menu/loading; using bilinear fallback (dlss_cold_sr_menu_skips)"
                );
            }
            if fallback_bilinear_clean(list, state, color, render, out, upscale) {
                state.after_foreign(list);
                code = FFX_OK;
            }
            return;
        }
        // Keep replaced feature in per-context pool (VRAM-gated) on reuse/flip, or drop outside the lock.
        if let Some(old) = old {
            let cap = if keep_old { crate::rrhold::keep_cap() } else { 0 };
            if cap > 0 {
                let gone = crate::rrhold::put(
                    &mut ctx.kept.lock().unwrap_or_else(|e| e.into_inner()),
                    old,
                    cap,
                );
                drop(gone);
            } else {
                drop(old);
            }
        }
        // Pre-create standby SR into slot `[0]` alongside a newly-created RR feature when VRAM
        // headroom allows (`LARP_RR_PREWARM_SR`), so even the first cutscene or
        // missing-guide fallback switches in 0 ms without a mid-frame NGX hitch.
        if made_here
            && rr
            && feature.is_some()
            && prewarm_sr_on()
            && !STANDBY_SR_OOM.load(Relaxed)
            && vram_headroom_for_standby_sr()
        {
            let has_sr = ctx
                .feature
                .lock()
                .unwrap_or_else(|e| e.into_inner())[0]
                .as_ref()
                .is_some_and(|f| taken_fits(f, ctx.flags, wanted_render, upscale, sr_auto_exposure, false));
            if !has_sr {
                let standby = {
                    let _held = lock();
                    make_feature(ngx, ctx, raw, wanted_render, upscale, sr_auto_exposure, false)
                };
                match standby {
                    Ok(standby) => {
                        tracing::info!(
                            render = format_args!("{}x{}", wanted_render[0], wanted_render[1]),
                            output = format_args!("{}x{}", upscale[0], upscale[1]),
                            "DLSS: pre-warmed standby SR feature in SR slot alongside RR (LARP_RR_PREWARM_SR)"
                        );
                        let old_sr = {
                            let mut slots = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
                            let old = slots[0].replace(Arc::new(standby));
                            ctx.sr_slot_live.store(true, std::sync::atomic::Ordering::Release);
                            old
                        };
                        drop(old_sr);
                    }
                    Err(MakeError::OutOfMemory) => {
                        STANDBY_SR_OOM.store(true, Relaxed);
                    }
                    Err(MakeError::Failed) => {}
                }
            }
        }
        let Some(feature) = feature else {
            if rr && !settling {
                crate::rr::creation_failed();
                rr_broke(if create_oom {
                    "out of GPU memory (0xBAD0000D)"
                } else {
                    "its feature could not be made"
                });
            }
            // Bilinear fallback (`darner`): keep the 3D scene moving instead of freezing
            // behind moving UI when NGX refuses a feature for the requested sizes.
            if fallback_bilinear_clean(list, state, color, render, out, upscale) {
                state.after_foreign(list);
                code = FFX_OK;
            } else if made_here {
                // A failed creation may have set heaps, a root signature or
                // a pipeline of NGX's: the title's next draw sets its own.
                state.after_foreign(list);
            }
            return;
        };
        // Decode G-buffer guides on this list right before RR evaluation.
        let guides = match &rr_inputs {
            Some((guides, _)) => match rr_guides(list, guides, render) {
                Ok(outputs) => Some(outputs),
                Err(why) => {
                    if crate::rrfixes::on(crate::rrfixes::Fix::Fallback) {
                        rr_fell_back(Some(why));
                    } else {
                        rr_broke(why);
                    }
                    state.after_foreign(list);
                    return;
                }
            },
            None => None,
        };
        // Reflections hit distance (`LARP_RR_SPECULAR`, default ON): eliminates specular smearing.
        // Skipped when `LARP_RR_RAW` Beer boot mode generates full-res `R16_FLOAT` hit distance directly.
        let rr_raw_active = rr && crate::rrraw::state::boot_mode();
        let hit = match &rr_inputs {
            Some((guides, _)) if crate::rrspec::on() && !rr_raw_active => {
                crate::rrspec::record(list, guides.size, render)
            }
            _ => None,
        };
        // Raw reflections (`LARP_RR_RAW`, default ON only when NVIDIA DLSS + RR is active):
        // complete no-op when non-RR or `rrraw` boot mode is inactive.
        let raw_eval = rr_raw_active.then(|| crate::rrraw::begin_eval(true));
        let raw_frame = rr_raw_active.then(crate::rrraw::state::boot_frame).flatten();
        let raw_evaluate_id = raw_frame.map_or(0, |_| crate::rrraw::state::evaluate_id());
        let mut raw_hit_failure = None;
        let raw_hit = if let (Some(frame), Some(outputs), Some((_, cam_mats))) = (raw_frame, &guides, &rr_inputs) {
            let live_render = raw_render().unwrap_or(render);
            let hit_res = crate::rr::hit_target(live_render);
            match raw_guides_for_dlss(
                list,
                frame,
                raw_evaluate_id,
                outputs,
                title_depth,
                hit_res.as_ref(),
                live_render,
                raw_jitter,
                cam_mats[1],
            ) {
                Ok(res) => Some(res),
                Err(why) => {
                    crate::rrraw::state::log_refused(why);
                    raw_hit_failure = Some(why);
                    None
                }
            }
        } else {
            None
        };
        // Legacy single-input reactive mask (`LARP_DLSS_REACTIVE_MASK`).
        let prepare_mask_input = |list: &crate::host::HostList, res_this: This, res_state: u32, label: &'static str| -> Option<(ID3D12Resource, Option<u32>)> {
            if res_this.is_null() || res_this == title_out {
                return None;
            }
            let same_as_input = [title_color, title_depth, title_vectors, title_exposure].contains(&res_this);
            let has_host_side = crate::resource::host_side(res_this).is_some();
            let valid_state = crate::ffx::texture_legacy_state(res_state);
            if valid_state.is_none() && !same_as_input {
                static SAID_STATE: AtomicBool = AtomicBool::new(false);
                if !SAID_STATE.swap(true, Relaxed) {
                    tracing::warn!(
                        label,
                        state = format_args!("{res_state:#x}"),
                        "DLSS: skipping title mask with unsupported texture state (said once)"
                    );
                }
            }
            let (placed, host_res) = if same_as_input {
                (Placed::No, has_host_side.then(|| crate::resource::host_resource(res_this)).flatten())
            } else if valid_state.is_some() && has_host_side {
                let p = place_alias(list, res_this);
                (p, input_prepared(list, res_this, p))
            } else {
                (Placed::Stale, None)
            };
            host_res.and_then(|res| {
                // SAFETY: live D3D12 resource.
                let d = unsafe { res.GetDesc() };
                let ok_fmt = matches!(
                    d.Format,
                    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM
                        | windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UNORM
                        | windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_FLOAT
                );
                let ok_size = d.Width >= u64::from(render[0]) && d.Height >= render[1];
                if ok_fmt && ok_size {
                    let is_alias = placed == Placed::Current || crate::resource::alias_of(res_this).is_some();
                    // D3D12_DEBUG id=1334: trust the command list's actual tracked layout instead of
                    // RAGE's stale FFX `res_state` (e.g. `0x8=UA` when the resource is already in
                    // `SHADER_RESOURCE`/`GENERIC_READ`), avoiding mismatched `[UA->SRV]`/`[SRV->UA]` pairs.
                    let already_srv_readable = crate::resource::host_side_ref(res_this).is_some_and(|(tex, _)| {
                        let layouts = list.layouts_now_sourced(tex);
                        !layouts.is_empty()
                            && layouts.iter().all(|&(_, l, _)| {
                                matches!(
                                    l,
                                    crate::barriers::LAYOUT_SHADER_RESOURCE
                                        | crate::barriers::LAYOUT_DIRECT_SHADER_RESOURCE
                                        | crate::barriers::LAYOUT_GENERIC_READ
                                        | crate::barriers::LAYOUT_DIRECT_GENERIC_READ
                                )
                            })
                    });
                    let restore = (!same_as_input && !is_alias && has_host_side && !already_srv_readable)
                        .then_some(valid_state)
                        .flatten()
                        .filter(|&before| (res_state & crate::ffx::STATE_COMPUTE_READ == 0) && before != 0x40);
                    Some((res.clone(), restore))
                } else {
                    None
                }
            })
        };
        let reactive_bound = if reactive_mask_enabled(ngx, rr) {
            prepare_mask_input(list, reactive, reactive_state, "reactive")
        } else {
            None
        };
        if let Some((_, Some(before))) = &reactive_bound {
            crate::barriers::title_transition(list, reactive as usize, u32::MAX, *before, 0x40);
        }
        // Clean non-finite colour and motion vectors (and negative colour) before NGX evaluates
        // so NaN/Inf texels cannot spread into black squares in temporal history (`LARP_DLSS_SANITIZE=0` opts out).
        let vector_area = if ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0 { upscale } else { render };
        let depth_ctx = sanitize::DepthContext {
            depth,
            roughness: guides.as_ref().map(|g| g.normal_roughness.as_raw()),
            planes,
            depth_inverted,
        };
        let (clean_color, clean_vectors) =
            sanitize::record_pair(list, state, color, render, vectors, vector_area, Some(depth_ctx));
        let clean_vectors_raw = clean_vectors;
        let color = clean_color.unwrap_or(color);
        let vectors = clean_vectors.unwrap_or(vectors);
        let hdr = ctx.flags & FFX_HDR != 0;
        let sharpen_src = crate::sharpen::prepare_dlss_target(out, hdr);
        let dlss_out = sharpen_src.as_ref().map_or(out, |(r, _, _)| {
            list.keep(r);
            r.as_raw()
        });
        let title_reset = reset;
        let sr_title_reset = if !rr {
            reset_guard_started(
                title_reset,
                dispatch,
                [title_color as usize, title_depth as usize, title_vectors as usize, title_out as usize],
                render,
                upscale,
                planes,
                fov,
                depth_inverted,
                raw_jitter,
            )
        } else {
            reset_guard_forget();
            title_reset
        };
        let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
        let (result, reset, safe_scale, safe_jitter, safe_pre, safe_delta) = {
            let _held = lock();
            if feature.history.skipped(dispatch) && !sr_title_reset {
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) < 3 {
                    tracing::info!(
                        dispatch,
                        "DLSS: history restarted, the dispatch before this one never reached it (said 3 times at most)"
                    );
                }
            }
            let now = std::time::Instant::now();
            let reset = feature.history.needs_reset(dispatch, sr_title_reset || reused, now);
            let safe_jitter = sanitize_jitter(jitter);
            let safe_scale = sanitize_mv_scale(scale);
            let (safe_pre, safe_delta) = sanitize_scalars(pre_exposure, frame_ms);
            if let Some(outputs) = &held {
                map.set_resource(c"DLSS.Input.DiffuseAlbedo", outputs.albedo.as_raw());
                map.set_resource(c"DLSS.Input.SpecularAlbedo", outputs.specular.as_raw());
                map.set_resource(c"GBuffer.Normals", outputs.normal_roughness.as_raw());
                if crate::rrspec::on() {
                    map.set_resource(c"DLSSD.SpecularHitDistance", std::ptr::null_mut());
                }
            }
            if let (Some(outputs), Some((_, camera))) = (&guides, &rr_inputs) {
                map.set_resource(c"DLSS.Input.DiffuseAlbedo", outputs.albedo.as_raw());
                map.set_resource(c"DLSS.Input.SpecularAlbedo", outputs.specular.as_raw());
                map.set_resource(c"GBuffer.Normals", outputs.normal_roughness.as_raw());
                if crate::rrspec::on() || raw_hit.is_some() {
                    let hit_ptr = raw_hit
                        .as_ref()
                        .or_else(|| hit.as_ref().map(|h| &h.texture))
                        .map_or(std::ptr::null_mut(), Interface::as_raw);
                    map.set_resource(c"DLSSD.SpecularHitDistance", hit_ptr);
                }
                let mut kept = feature.camera.lock().unwrap_or_else(|e| e.into_inner());
                *kept = *camera;
                let [to_view, to_clip] = &*kept;
                map.set_pointer(c"WorldToViewMatrix", to_view.as_ptr().cast());
                map.set_pointer(c"ViewToClipMatrix", to_clip.as_ptr().cast());
            }
            let bias_mask_ptr = reactive_bound.as_ref().map(|(r, _)| r.as_raw());
            if let Some(mask_ptr) = bias_mask_ptr {
                map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", mask_ptr);
                map.set_u32(c"DLSS.Input.Bias.Current.Color.SubrectBase.X", 0);
                map.set_u32(c"DLSS.Input.Bias.Current.Color.SubrectBase.Y", 0);
            } else {
                // Critical null reset: `eval_params` is reused across frames.
                map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", std::ptr::null_mut());
            }
            map.set_resource(c"Color", color);
            map.set_resource(c"Output", dlss_out);
            map.set_resource(c"Depth", depth);
            map.set_resource(c"MotionVectors", vectors);
            map.set_resource(c"ExposureTexture", bound_exposure.unwrap_or(std::ptr::null_mut()));
            map.set_f32(c"Jitter.Offset.X", safe_jitter[0]);
            map.set_f32(c"Jitter.Offset.Y", safe_jitter[1]);
            map.set_f32(c"MV.Scale.X", safe_scale[0]);
            map.set_f32(c"MV.Scale.Y", safe_scale[1]);
            map.set_i32(c"Reset", i32::from(reset));
            map.set_f32(c"Sharpness", 0.0);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
            map.set_f32(c"DLSS.Pre.Exposure", safe_pre);
            map.set_f32(c"DLSS.Exposure.Scale", 1.0);
            map.set_f32(c"FrameTimeDeltaInMsec", safe_delta);
            // Provide camera frustum metadata unconditionally for OptiScaler (`A-10`).
            if planes[0].is_finite() && planes[1].is_finite() && fov.is_finite() && fov > 0.0 {
                let (near, far) = if depth_inverted {
                    (planes[1], planes[0])
                } else {
                    (planes[0], planes[1])
                };
                map.set_f32(c"CameraNear", near);
                map.set_f32(c"CameraFar", far);
                map.set_f32(c"FOV", fov);
            }
            crate::cardzones::own(
                list,
                if rr { "layer: DLSS Ray Reconstruction" } else { "layer: DLSS Super Resolution" },
            );
            // SAFETY: an open host list, a live feature and its map.
            let result = unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) };
            if rr {
                list.mark_rr_eval();
            }
            feature.history.evaluated(dispatch, result, now);
            (result, reset, safe_scale, safe_jitter, safe_pre, safe_delta)
        };
        if dlss_log_enabled() {
            static DIAG_SEEN: AtomicU64 = AtomicU64::new(0);
            let seen = if !made_here {
                DIAG_SEEN.fetch_add(1, Relaxed)
            } else {
                DIAG_SEEN.load(Relaxed)
            };
            if should_log_dlss_diag(true, made_here, seen) {
                let quality = perf_quality(render[0] as f32 / upscale[0].max(1) as f32);
                let active_preset = if rr {
                    ngx.rr_preset
                } else {
                    mode_preset_for_quality(ngx.mode_presets, quality)
                };
                let create_flags = feature_create_flags(ctx.flags, feature.auto_exposure);
                tracing::info!(
                    dispatch,
                    rr,
                    made_here,
                    render = format_args!("{}x{}", render[0], render[1]),
                    output = format_args!("{}x{}", upscale[0], upscale[1]),
                    perf_quality = quality,
                    preset = preset_name(active_preset),
                    ctx_flags = format_args!("{:#x}", ctx.flags),
                    create_flags = format_args!("{create_flags:#x}"),
                    auto_exposure = feature.auto_exposure,
                    mv_scale = format_args!("[{}, {}]", safe_scale[0], safe_scale[1]),
                    jitter = format_args!("[{}, {}]", safe_jitter[0], safe_jitter[1]),
                    raw_jitter = format_args!("[{}, {}]", raw_jitter[0], raw_jitter[1]),
                    pre_exposure = safe_pre,
                    raw_pre_exposure = pre_exposure,
                    frame_ms = safe_delta,
                    reset,
                    sr_title_reset,
                    title_reset,
                    exposure_src = exposure_source_label(exposure.is_some()),
                    reactive_bound = reactive_bound.is_some(),
                    result = format_args!("{result:#x}"),
                    "DLSS: evaluate input diagnostic (LARP_DLSS_LOG=1)"
                );
            }
        }
        {
            let mut common_touched = Vec::with_capacity(5);
            for title_res in [title_color, title_depth, title_vectors, title_out, title_exposure] {
                if let Some((tex, _)) = crate::resource::host_side_ref(title_res)
                    && texture_is_common_on_list(list, tex)
                {
                    common_touched.push(tex.texture.as_raw());
                }
            }
            emit_ngx_handback_barriers(list, &common_touched);
        }
        if let Some((_, Some(before))) = &reactive_bound {
            crate::barriers::title_transition(list, reactive as usize, u32::MAX, 0x40, *before);
        }
        // NGX left the list in a state of its own.
        state.after_foreign(list);
        // The list's run needs the feature: released only after it.
        list.hold(Box::new(feature));
        let eval_ok = classify_ngx_result(result).is_none();
        if raw_eval.is_some() {
            let _ = crate::rrraw::evaluated(Some(rr && eval_ok));
        }
        match classify_ngx_result(result) {
            None => {
                if let Some(frame) = raw_frame {
                    let hit_ok = raw_hit.is_some();
                    list.after_signal(move |fence| {
                        if fence.queue != crate::queues::GRAPHICS || fence.value == u64::MAX {
                            return;
                        }
                        crate::rrraw::state::boot_evaluated(
                            frame,
                            upscale,
                            crate::rrraw::state::Picture::cleaned(
                                raw_evaluate_id,
                                hit_ok,
                                raw_hit_failure,
                            ),
                        );
                    });
                }
                if guides.is_some() {
                    lock_hold_synced(&ctx.hold, &ctx.hold_reset_gen, &RR_HOLD_RESET_GEN).evaluated();
                }
                if rr {
                    RR_LIVE_STATE.store(if reset { 1 } else { 2 }, Relaxed);
                    // Reclaim idle SR slot on `<10 GiB` GPUs or `<1 GiB` free VRAM after >=4 consecutive RR dispatches & >=3 s (`01-vodka 90aeb8f`).
                    let keep = keep_sr_override();
                    if keep != Some(true) && ctx.sr_slot_live.load(std::sync::atomic::Ordering::Acquire) {
                        let released = {
                            let mut slots = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
                            if slots[0].is_some()
                                && {
                                    ctx.sr_idle_dirty.store(true, Relaxed);
                                    ctx.sr_idle.lock().unwrap_or_else(|e| e.into_inner()).after_rr(
                                        dispatch,
                                        keep,
                                        Instant::now(),
                                        &SR_BACKOFF,
                                        || crate::cardmem::figures().is_some_and(|m| keep_sr_room(m.budget, m.used)),
                                    )
                                }
                            {
                                let out = slots[0].take();
                                ctx.sr_slot_live.store(false, std::sync::atomic::Ordering::Release);
                                out
                            } else {
                                None
                            }
                        };
                        if released.is_some() {
                            drop(released);
                            let total = SR_STANDBY_RELEASED.fetch_add(1, Relaxed) + 1;
                            tracing::info!(
                                dlss_sr_standby_released = total,
                                "DLSS: released idle SR slot while RR is active (dlss_sr_standby_released={total})"
                            );
                        }
                    }
                } else {
                    RR_LIVE_STATE.store(0, Relaxed);
                    if crate::rrraw::state::boot_mode() {
                        use crate::rrraw::state::{Outcome, boot_shown};
                        boot_shown(
                            list,
                            upscale,
                            if rr_inputs.is_none() { Outcome::Menu } else { Outcome::Unfiltered },
                        );
                    }
                }
                EVALUATED.fetch_add(1, Relaxed);
                RECONSTRUCTED.fetch_add(u64::from(rr), Relaxed);
                RESETS.fetch_add(u64::from(reset), Relaxed);
                code = FFX_OK;
                if rr {
                    crate::stabilise::skipped();
                } else {
                    let output_layout = if sharpen_src.is_some() {
                        crate::barriers::LAYOUT_UNORDERED_ACCESS
                    } else if crate::resource::host_side_ref(title_out)
                        .is_some_and(|(tex, _)| texture_is_common_on_list(list, tex))
                    {
                        crate::barriers::LAYOUT_COMMON
                    } else {
                        crate::barriers::LAYOUT_UNORDERED_ACCESS
                    };
                    crate::stabilise::record(
                        list,
                        state,
                        &crate::stabilise::Frame {
                            output: dlss_out,
                            output_key: out as usize,
                            output_layout,
                            vectors,
                            render,
                            upscale,
                            vectors_scale: safe_scale,
                            vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                            vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                            hdr,
                            reset: title_reset || reset,
                        },
                    );
                }
                if let Some((src, strength, mode)) = sharpen_src {
                    crate::sharpen::record_from(list, state, &src, out, hdr, strength, mode);
                }
                // The frame's depth, motion vectors and camera, for the frame
                // generated at its present (passing sanitized motion vectors when made).
                let sanitized_mv = clean_vectors_raw.as_ref().and_then(|ptr| {
                    // SAFETY: `sanitize::record_pair` already called `list.keep(&v.out)`.
                    unsafe { ID3D12Resource::from_raw_borrowed(ptr) }.cloned()
                });
                crate::dlssfg::dispatched_with_sanitized_vectors(
                    list,
                    title_list,
                    &crate::dlssfg::Dispatched {
                        depth: title_depth,
                        vectors: title_vectors,
                        render,
                        upscale,
                        vectors_scale: safe_scale,
                        jitter: safe_jitter,
                        // Always pass the title's own resets to Frame Generation even when
                        // DLSS-SR suppressed a consecutive spurious reset (`46-ravana c4a593be`).
                        reset: title_reset || reset,
                        planes,
                        fov,
                        depth_inverted,
                        vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                        vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                    },
                    sanitized_mv.as_ref(),
                );
            }
            Some(NgxErrorAction::OomFallback) => {
                reset_guard_forget();
                note_ngx_oom("evaluating", result, rr);
                // Lock ordering matches feature setup: `ctx.feature` -> `ctx.refused` -> `ctx.kept`.
                // `list.hold(Box::new(feature))` above keeps the GPU handle alive until this list finishes.
                let (released, kept_old) = {
                    let mut slots = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
                    let released = slots[usize::from(rr)].take();
                    ctx.sr_slot_live.store(slots[0].is_some(), std::sync::atomic::Ordering::Release);
                    if !rr {
                        let mut refused = ctx.refused.lock().unwrap_or_else(|e| e.into_inner());
                        let asked = (wanted_render, upscale, auto_exposure, false);
                        *refused = Some(record_refusal_backoff(*refused, asked, crate::frame::current()));
                    }
                    let kept_old = std::mem::take(&mut *ctx.kept.lock().unwrap_or_else(|e| e.into_inner()));
                    (released, kept_old)
                };
                drop(released);
                drop(kept_old);
                if rr {
                    crate::rr::eval_failed("out of GPU memory (0xBAD0000D)");
                    rr_broke("out of GPU memory (0xBAD0000D)");
                }
                if fallback_bilinear(list, color, render, out, upscale) {
                    state.after_foreign(list);
                    code = FFX_OK;
                }
            }
            Some(NgxErrorAction::StandardFailure) => {
                reset_guard_forget();
                if rr {
                    crate::rr::eval_failed("an evaluation failed");
                    rr_broke("an evaluation failed");
                } else {
                    once_failed("evaluating", result);
                }
            }
        }
    });
    if !ran {
        reset_guard_forget();
        SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", title_list as usize),
                "DLSS: a dispatch recorded nothing; the list the title named has no host list, and the output keeps \
                 what it had (said once; counted)"
            );
        }
    }
    code
}

static RR_FELL_BACK: Mutex<Option<&'static str>> = Mutex::new(None);
static RR_BROKEN: AtomicBool = AtomicBool::new(false);
static RECONSTRUCTED: AtomicU64 = AtomicU64::new(0);

fn hold_frame(
    ctx: &Context,
    why: &'static str,
    render: [u32; 2],
    output: [u32; 2],
    auto_exposure: bool,
) -> Option<Arc<crate::rrdecode::Outputs>> {
    let runs = ctx
        .feature
        .lock()
        .unwrap_or_else(|e| e.into_inner())[1]
        .as_ref()
        .is_some_and(|f| spare_fits(f, ctx.flags, render, output, auto_exposure, true));
    let last = (runs && !RR_BROKEN.load(Relaxed))
        .then(|| crate::rrdecode::last(render))
        .flatten();
    let missed = lock_hold_synced(&ctx.hold, &ctx.hold_reset_gen, &RR_HOLD_RESET_GEN)
        .missed(last.is_some(), crate::rrhold::hold_on());
    match missed {
        crate::rrhold::Missed::Absorbed(in_row) => {
            crate::rrhold::absorbed(why, render, output, in_row);
            last
        }
        crate::rrhold::Missed::Switched(held) => {
            if held > 0 {
                tracing::warn!(
                    frames = held,
                    render = format_args!("{}x{}", render[0], render[1]),
                    output = format_args!("{}x{}", output[0], output[1]),
                    "DLSS Ray Reconstruction: still without inputs ({why}) after {held} held frames; switching to SR (LARP_RR_HOLD)"
                );
            }
            None
        }
    }
}

fn rr_fell_back(why: Option<&'static str>) {
    let was = std::mem::replace(&mut *RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()), why);
    if was != why {
        match why {
            Some(why) => tracing::info!("DLSS Ray Reconstruction: Super Resolution in its place ({why})"),
            None => tracing::info!("DLSS Ray Reconstruction: it does the upscaling"),
        }
    }
}

fn rr_broke(why: &'static str) {
    if !RR_BROKEN.swap(true, Relaxed) {
        tracing::warn!("DLSS Ray Reconstruction failed ({why}); DLSS Super Resolution does the upscaling from now on");
    }
}

fn rr_inputs(
    render: [u32; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
) -> Result<(crate::gbuffer::Guides, [[[f32; 4]; 4]; 2]), &'static str> {
    if RR_BROKEN.load(Relaxed) {
        return Err("a ray reconstruction call failed earlier in the run");
    }
    if !crate::rrdecode::ready() {
        return Err("the guide decode pass is not made (yet)");
    }
    let guides = crate::gbuffer::guides(render)?;
    let camera = crate::dlssfg::camera_matrices(planes, fov, depth_inverted)
        .ok_or("no title camera that fits the dispatch (the camera hook)")?;
    Ok((guides, camera))
}

fn rr_guides(
    list: &crate::host::HostList,
    guides: &crate::gbuffer::Guides,
    render: [u32; 2],
) -> Result<Arc<crate::rrdecode::Outputs>, &'static str> {
    let [albedo, normals, specular] = guides.targets.map(|t| input_resource(list, t));
    let (Some(albedo), Some(normals), Some(specular)) = (albedo, normals, specular) else {
        return Err("a G-buffer target has no host copy");
    };
    crate::rrdecode::record(list, [albedo, normals, specular], guides.albedo_srgb, render)
}

#[allow(clippy::too_many_arguments)]
fn raw_guides_for_dlss(
    list: &crate::host::HostList,
    frame: crate::rrraw::state::BootFrame,
    evaluate: u64,
    outputs: &crate::rrdecode::Outputs,
    title_depth: This,
    hit_target: Option<&ID3D12Resource>,
    render: [u32; 2],
    jitter: [f32; 2],
    projection: [[f32; 4]; 4],
) -> Result<ID3D12Resource, &'static str> {
    use crate::rrraw;
    if !rrraw::state::reads() {
        return Err("the reflections' textures share memory");
    }
    let depth = crate::resource::host_resource(title_depth)
        .ok_or("the raw evaluate has no scene depth")?;
    let hit = hit_target.ok_or("no hit distance guide")?;
    let camera = rrraw::boot_trace_camera(frame, depth, render, jitter)
        .or_else(|| {
            crate::dlssfg::camera_now()
                .and_then(|c| rrraw::hit::Camera::from_world(c.matrix, projection))
        })
        .ok_or("no camera for the raw reflections")?;
    let trace = rrraw::boot_hit_trace(frame, depth, render, camera)?;
    let targets = rrraw::guides::Targets {
        specular: &outputs.specular,
        normals: &outputs.normal_roughness,
        hit,
    };
    let key = rrraw::guides::surfaces::capture_key().filter(|_| frame.token.knobs.guides);
    crate::barriers::flush_open_guest_splits(list);
    rrraw::record_surface_chain(list, &trace, depth, &outputs.albedo, targets, jitter, frame.token, evaluate, key)?;
    list.keep(hit);
    Ok(hit.clone())
}

// SAFETY: two integers that name NGX objects; they are used under `LOCK`.
unsafe impl Send for Feature {}
// SAFETY: as above.
unsafe impl Sync for Feature {}

/// The report's line (diagnostics builds): what was counted since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if NGX.get().is_none()
        && !crate::fsr::ready(crate::ffx::Library::Amd)
        && !crate::fsr::ready(crate::ffx::Library::Ditto)
        && !crate::xess::ready()
    {
        return;
    }
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    let jitter = JITTER.lock().unwrap_or_else(|e| e.into_inner()).take();
    let jitter = jitter.map_or("none".to_owned(), |j| format!("x {:.3}..{:.3}, y {:.3}..{:.3}", j[0], j[1], j[2], j[3]));
    let s: Vec<u32> = SIZES.iter().map(|v| v.load(Relaxed)).collect();
    let pre = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let pre = pre.map_or("none".to_owned(), |(p, bad)| format!("{}..{}, {bad} not finite", p[0], p[1]));
    let fsr = crate::fsr::report(frames);
    tracing::debug!(
        "  upscaler (LARP_UPSCALER) per frame: DLSS {:.2} evaluated ({:.2} by Ray Reconstruction), {:.2} failed, {:.2} resets, {:.2} dispatches \
         with nothing recorded (no host list or resource), {:.2} without an exposure texture; {fsr}; queries {:.2} \
         phase counts, {:.2} jitters, {:.2} memory, {:.2} other; jitter passed {jitter}; pre-exposure passed {pre}; \
         last render {}x{}, output {}x{}; since the start {} DLSS features made, {} released (dlss_sr_standby_released={}), {} mode picks answered \
         with FidelityFX",
        per(&EVALUATED),
        per(&RECONSTRUCTED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        per(&NO_EXPOSURE),
        per(&QUERIES[0]),
        per(&QUERIES[1]),
        per(&QUERIES[2]),
        per(&QUERIES[3]),
        s[0],
        s[1],
        s[2],
        s[3],
        CREATED.load(Relaxed),
        RELEASED.load(Relaxed),
        SR_STANDBY_RELEASED.load(Relaxed),
        FORCED.load(Relaxed),
    );
}

#[cfg(test)]
mod crop_tests {
    use super::crop_grid_padding;

    #[test]
    fn grid_padding_past_the_output_aspect_is_cropped() {
        assert_eq!(crop_grid_padding([1920, 1088], [3840, 2160]), [1920, 1080]);
        assert_eq!(crop_grid_padding([1536, 656], [2560, 1080]), [1536, 648]);
        assert_eq!(crop_grid_padding([1936, 1080], [3840, 2160]), [1920, 1080]);
        assert_eq!(crop_grid_padding([1920, 1080], [3840, 2160]), [1920, 1080]);
        assert_eq!(crop_grid_padding([1712, 960], [2560, 1440]), [1712, 960]);
        assert_eq!(crop_grid_padding([1000, 576], [2560, 1440]), [1000, 576]);
        assert_eq!(crop_grid_padding([1920, 1200], [3840, 2160]), [1920, 1200]);
        assert_eq!(crop_grid_padding([1920, 1072], [3840, 2160]), [1920, 1072]);
        assert_eq!(crop_grid_padding([0, 1088], [3840, 2160]), [0, 1088]);
        assert_eq!(crop_grid_padding([1920, 1088], [0, 0]), [1920, 1088]);
    }

    #[test]
    fn spare_dlss_feature_serves_only_matching_ask() {
        use super::{Feature, History, Mutex, spare_fits};
        let f = Feature {
            handle: 0,
            params: 0,
            render: [1712, 960],
            output: [2560, 1440],
            auto_exposure: false,
            rr: true,
            camera: Mutex::new([[[0.0; 4]; 4]; 2]),
            history: History::default(),
            ctx_flags: 0x10,
        };
        assert!(spare_fits(&f, 0x10, [1712, 960], [2560, 1440], false, true));
        assert!(spare_fits(&f, 0x10, [1280, 720], [2560, 1440], false, true));
        assert!(!spare_fits(&f, 0x10, [1920, 1080], [2560, 1440], false, true));
        assert!(!spare_fits(&f, 0x10, [1712, 960], [3840, 2160], false, true));
        assert!(!spare_fits(&f, 0x10, [1712, 960], [2560, 1440], true, true));
        assert!(!spare_fits(&f, 0x10, [1712, 960], [2560, 1440], false, false));
        assert!(!spare_fits(&f, 0x11, [1712, 960], [2560, 1440], false, true));
    }

    #[test]
    fn a_feature_taken_again_is_only_the_same_size() {
        use super::{Feature, History, Mutex, taken_fits};
        let f = Feature {
            handle: 0,
            params: 0,
            render: [1712, 960],
            output: [2560, 1440],
            auto_exposure: false,
            rr: true,
            camera: Mutex::new([[[0.0; 4]; 4]; 2]),
            history: History::default(),
            ctx_flags: 0x10,
        };
        assert!(taken_fits(&f, 0x10, [1712, 960], [2560, 1440], false, true));
        assert!(!taken_fits(&f, 0x10, [1280, 720], [2560, 1440], false, true));
        assert!(!taken_fits(&f, 0x10, [1920, 1080], [2560, 1440], false, true));
    }

    #[test]
    fn render_size_clamps_within_256_lighting_tiles() {
        use super::{GRID, MAX_TILES, lit_scale, scaled_size};
        let rendered = |w, h, s| scaled_size(w, h, lit_scale(w, h, s));
        assert_eq!(rendered(5120, 1440, 1.0), (4096, 1152));
        assert_eq!(rendered(5120, 2880, 1.0), (4096, 2304));
        assert_eq!(rendered(7680, 2160, 2.0 / 3.0), (4096, 1152));
        assert_eq!(rendered(3840, 2160, 1.0), (3840, 2160));
        assert_eq!(rendered(5120, 1440, f64::from(0.77f32)), (3936, 1104));
        for (w, h) in [(5120, 1440), (5120, 2160), (7680, 2160), (2160, 5120)] {
            for s in [1.0, 0.95, 0.77, 0.5] {
                let (rw, rh) = rendered(w, h, s);
                assert!((rw - 1) / GRID < MAX_TILES && (rh - 1) / GRID < MAX_TILES);
            }
        }
        // Native 1080p renders every line across all upscalers (`#6803`).
        assert_eq!(rendered(1920, 1080, 1.0), (1920, 1080));
        assert_eq!(rendered(1664, 936, 1.0), (1664, 936));
        assert_eq!(rendered(1920, 1080, 0.5), (960, 544));
        // Sub-720p 16:9 presets keep exact even native sizes and 16-px aligned scaled sizes >= 144 px.
        assert_eq!(rendered(1024, 576, 1.0), (1024, 576));
        assert_eq!(rendered(1024, 576, 2.0 / 3.0), (688, 384));
        assert_eq!(rendered(1024, 576, 0.58), (592, 336));
        assert_eq!(rendered(1024, 576, 0.5), (512, 288));
        assert_eq!(rendered(960, 540, 1.0), (960, 540));
        assert_eq!(rendered(960, 540, 2.0 / 3.0), (640, 368));
        assert_eq!(rendered(960, 540, 0.58), (560, 320));
        assert_eq!(rendered(960, 540, 0.5), (480, 272));
        for (w, h) in [(1024, 576), (960, 540)] {
            for s in [1.0, 0.77, 2.0 / 3.0, 0.58, 0.5, 1.0 / 3.0] {
                let (rw, rh) = rendered(w, h, s);
                assert!(rw >= 128 && rh >= 128 && rw <= w && rh <= h);
                assert_eq!(rw % 2, 0);
                assert_eq!(rh % 2, 0);
                if s < 1.0 {
                    assert_eq!(rw % GRID, 0);
                    assert_eq!(rh % GRID, 0);
                }
            }
        }
    }

    #[test]
    fn default_preset_is_k_on_turing_ampere_and_per_mode_kml_on_ada_blackwell() {
        use super::{
            PRESET_K, PRESET_L, PRESET_M, default_preset_for_device, mode_preset_for_quality,
            parse_preset_value, sr_mode_presets,
        };
        let nv = crate::vendor::NVIDIA;
        assert_eq!(default_preset_for_device(nv, 0x2208), PRESET_K); // RTX 3080 Ti
        assert_eq!(default_preset_for_device(nv, 0x1E04), PRESET_K); // RTX 2080 Ti
        assert_eq!(default_preset_for_device(nv, 0x2684), PRESET_K); // RTX 4090
        assert_eq!(default_preset_for_device(nv, 0x2B85), PRESET_K); // RTX 5090
        // Turing/Ampere/Ada/Blackwell: K across all modes (`BNT-156` avoids M/L boil <= 0.54x).
        assert_eq!(sr_mode_presets(nv, 0x2208, None), [PRESET_K; 6]);
        let ada = sr_mode_presets(nv, 0x2684, None);
        assert_eq!(ada, [PRESET_K; 6]);
        assert_eq!(mode_preset_for_quality(ada, 5), PRESET_K); // DLAA
        assert_eq!(mode_preset_for_quality(ada, 2), PRESET_K); // Quality
        assert_eq!(mode_preset_for_quality(ada, 1), PRESET_K); // Balanced
        assert_eq!(mode_preset_for_quality(ada, 0), PRESET_K); // Performance
        assert_eq!(mode_preset_for_quality(ada, 3), PRESET_K); // UltraPerformance
        assert_eq!(mode_preset_for_quality(ada, 4), PRESET_K); // UltraQuality
        // Explicit override applies uniformly.
        assert_eq!(sr_mode_presets(nv, 0x2B85, Some(PRESET_M)), [PRESET_M; 6]);
        assert_eq!(parse_preset_value(None, PRESET_K), Ok(PRESET_K));
        assert_eq!(parse_preset_value(Some("M"), PRESET_K), Ok(PRESET_M));
        assert_eq!(parse_preset_value(Some("K"), PRESET_M), Ok(PRESET_K));
        assert_eq!(parse_preset_value(Some("Z"), PRESET_K), Err("Z"));
    }

    #[test]
    fn a_feature_renders_at_most_the_output_and_at_least_the_dispatch() {
        use super::feature_render;
        assert_eq!(feature_render([1707, 960], [1280, 720], [2560, 1440]), [1707, 960]);
        assert_eq!(feature_render([3840, 2160], [1707, 960], [2560, 1440]), [2560, 1440]);
        assert_eq!(feature_render([1280, 720], [1707, 960], [2560, 1440]), [1707, 960]);
        assert_eq!(feature_render([2560, 1440], [2560, 1440], [2560, 1440]), [2560, 1440]);
    }

    #[test]
    fn choice_status_marks_nvidia_lock_and_builtin() {
        let amd_dlss = super::choice_status_with_vendor(
            Some(f64::from(super::DLSS)),
            crate::vendor::AMD,
            false,
            false,
        );
        assert!(!amd_dlss.usable);
        assert!(amd_dlss.vendor_locked);
        assert_eq!(amd_dlss.badge, "NVIDIA only");

        let off = super::choice_status_with_vendor(Some(f64::from(super::OWN)), crate::vendor::AMD, false, false);
        assert!(off.usable);
        assert_eq!(off.badge, "Built-in");
    }
}

/// The render size a DLSS feature is made for: the context's largest render
/// size, held to the output (NGX refuses a feature whose render size exceeds
/// its output), and never smaller than this dispatch's render size (`#6894`).
fn feature_render(max_render: [u32; 2], render: [u32; 2], output: [u32; 2]) -> [u32; 2] {
    std::array::from_fn(|i| max_render[i].min(output[i]).max(render[i]))
}

/// Evaluates whether an upscaler choice (`None` = default, `0` = off, `1` = DLSS,
/// `2` = FSR, `3` = DittoSR, `4` = DLSS-RR, `5` = XeSS) is installed and
/// supported on this GPU, using the same runtime state as [`prepare`] / [`status`].
pub fn choice_status(value: Option<f64>) -> crate::vendor::BackendStatus {
    choice_status_with_vendor(value, crate::vendor::vendor(), crate::host::on_wine(), crate::hostcaps::pretend_pascal())
}

fn choice_status_with_vendor(
    value: Option<f64>,
    vendor_id: u32,
    on_wine: bool,
    pretend_pascal: bool,
) -> crate::vendor::BackendStatus {
    use crate::vendor::BackendStatus;
    let pick = value.map(|v| v.round() as u32);
    let gpu_name = crate::vendor::name(vendor_id);
    let is_nvidia = on_wine || vendor_id == 0 || (vendor_id == crate::vendor::NVIDIA && !pretend_pascal);

    match pick {
        None => {
            let active = [DLSS, FSR, XESS].into_iter().find(|&u| ready(u)).map(name);
            let reason = match active {
                Some(n) => format!("Auto-selects the best installed upscaler (currently {n})."),
                None => "Auto-selects an installed upscaler, or falls back to the title's built-in TAAU.".to_owned(),
            };
            BackendStatus {
                usable: true,
                installed: true,
                vendor_locked: false,
                badge: "Auto",
                reason,
            }
        }
        Some(OWN) => BackendStatus {
            usable: true,
            installed: true,
            vendor_locked: false,
            badge: "Built-in",
            reason: "Title's built-in TAAU (works on any DX12 GPU, no external DLLs required).".to_owned(),
        },
        Some(DLSS) => {
            let has_dll = ready(DLSS)
                || model_folder().is_some_and(|d| std::path::Path::new(&d).join("nvngx_dlss.dll").is_file());
            if !is_nvidia {
                return BackendStatus {
                    usable: false,
                    installed: has_dll,
                    vendor_locked: true,
                    badge: "NVIDIA only",
                    reason: if pretend_pascal {
                        "NVIDIA DLSS is locked to NVIDIA RTX GPUs (LARP_PRETEND_GPU=pascal has no tensor cores).".to_owned()
                    } else {
                        format!("NVIDIA DLSS is GPU manufacturer locked to NVIDIA RTX GPUs (detected: {gpu_name}).")
                    },
                };
            }
            if ready(DLSS) {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready (NVIDIA)",
                    reason: "NVIDIA DLSS Super Resolution is installed and ready (NVIDIA RTX GPU only).".to_owned(),
                }
            } else if let Some(why) = MISSING[DLSS as usize - 1].get() {
                BackendStatus {
                    usable: false,
                    installed: has_dll,
                    vendor_locked: false,
                    badge: "Not installed",
                    reason: format!("DLSS is not available: {why}. Install nvngx_dlss.dll via Launcher -> Runtime DLLs Manager."),
                }
            } else if has_dll {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready (NVIDIA)",
                    reason: "NVIDIA DLSS DLL found (NVIDIA RTX GPU only).".to_owned(),
                }
            } else {
                BackendStatus {
                    usable: false,
                    installed: false,
                    vendor_locked: false,
                    badge: "Not installed",
                    reason: "DLSS not there: LARP_DLSS_PATH unset and no nvngx_dlss.dll found. Install via Launcher -> Runtime DLLs Manager (NVIDIA RTX GPU only).".to_owned(),
                }
            }
        }
        Some(DLSS_RR) => {
            let has_dll = ready(DLSS_RR)
                || model_folder().is_some_and(|d| std::path::Path::new(&d).join("nvngx_dlssd.dll").is_file());
            if !is_nvidia {
                return BackendStatus {
                    usable: false,
                    installed: has_dll,
                    vendor_locked: true,
                    badge: "NVIDIA only",
                    reason: format!("NVIDIA DLSS Ray Reconstruction is GPU manufacturer locked to NVIDIA RTX GPUs (detected: {gpu_name})."),
                };
            }
            let vram_bytes = adapter_vram_bytes();
            if !dlss_rr_vram_ok(vram_bytes, dlss_rr_allow_low_vram_env()) {
                let vram_mib = vram_bytes.unwrap_or(0) >> 20;
                let min_mib = DLSS_RR_MIN_VRAM_BYTES >> 20;
                return BackendStatus {
                    usable: false,
                    installed: has_dll,
                    vendor_locked: false,
                    badge: "VRAM guard",
                    reason: format!(
                        "DLSS Ray Reconstruction auto-disabled on <=6 GiB GPU ({vram_mib} MiB < {min_mib} MiB, BNT-189) to avoid OOM/TDR; falls back to DLSS SR. Set LARP_DLSS_RR_ALLOW_LOW_VRAM=1 to force."
                    ),
                };
            }
            if ready(DLSS_RR) {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready (NVIDIA)",
                    reason: "NVIDIA DLSS Ray Reconstruction is installed and ready (NVIDIA RTX GPU only).".to_owned(),
                }
            } else if let Some(why) = MISSING[DLSS_RR as usize - 1].get().or_else(|| MISSING[DLSS as usize - 1].get()) {
                BackendStatus {
                    usable: false,
                    installed: has_dll,
                    vendor_locked: false,
                    badge: "Not installed",
                    reason: format!("DLSS Ray Reconstruction is not available: {why}. Install nvngx_dlssd.dll via Launcher -> Runtime DLLs Manager."),
                }
            } else if has_dll {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready (NVIDIA)",
                    reason: "NVIDIA DLSS Ray Reconstruction DLL found (NVIDIA RTX GPU only).".to_owned(),
                }
            } else {
                BackendStatus {
                    usable: false,
                    installed: false,
                    vendor_locked: false,
                    badge: "Not installed",
                    reason: "DLSS Ray Reconstruction not there: missing nvngx_dlssd.dll. Install via Launcher -> Runtime DLLs Manager (NVIDIA RTX GPU only).".to_owned(),
                }
            }
        }
        Some(FSR) => {
            if ready(FSR) {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready",
                    reason: "AMD FidelityFX FSR is installed and ready (Any DX12 GPU; native FSR 4 on AMD RX 9000).".to_owned(),
                }
            } else if let Some(why) = MISSING[FSR as usize - 1].get() {
                BackendStatus {
                    usable: false,
                    installed: false,
                    vendor_locked: false,
                    badge: "Not installed",
                    reason: format!("FSR not there: {why}. Download AMD FidelityFX FSR DLLs in Launcher -> Runtime DLLs Manager."),
                }
            } else if crate::ffx::fsr_upscaler_files_present() {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready",
                    reason: "AMD FidelityFX FSR DLLs found (Any DX12 GPU; native FSR 4 on AMD RX 9000).".to_owned(),
                }
            } else {
                BackendStatus {
                    usable: false,
                    installed: false,
                    vendor_locked: false,
                    badge: "Not installed",
                    reason: "FSR not there: LARP_FSR_PATH unset and no fsr\\amd_fidelityfx_loader_dx12.dll beside larp.exe. Download in Launcher -> Runtime DLLs Manager.".to_owned(),
                }
            }
        }
        Some(DITTO) => {
            if ready(DITTO) {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready",
                    reason: "DittoSR is installed and ready (Any DX12 GPU).".to_owned(),
                }
            } else if let Some(why) = MISSING[DITTO as usize - 1].get() {
                BackendStatus {
                    usable: false,
                    installed: false,
                    vendor_locked: false,
                    badge: "Not installed",
                    reason: format!("DittoSR not there: {why}. Install DittoSR via Launcher -> Runtime DLLs Manager."),
                }
            } else if crate::ffx::ditto_files_present() {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready",
                    reason: "DittoSR DLLs found (Any DX12 GPU).".to_owned(),
                }
            } else {
                BackendStatus {
                    usable: false,
                    installed: false,
                    vendor_locked: false,
                    badge: "Not installed",
                    reason: "DittoSR not there: missing dittosr\\amd_fidelityfx_dx12.dll (or LARP_DITTOSR_PATH). Download in Launcher -> Runtime DLLs Manager.".to_owned(),
                }
            }
        }
        Some(XESS) => {
            if ready(XESS) {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready",
                    reason: "Intel XeSS is installed and ready (Any DX12 GPU; XMX hardware mode on Intel Arc).".to_owned(),
                }
            } else if let Some(why) = MISSING[XESS as usize - 1]
                .get()
                .map(String::as_str)
                .or_else(crate::xess::unavailable_reason)
            {
                BackendStatus {
                    usable: false,
                    installed: crate::xess::xess_dir().is_some(),
                    vendor_locked: false,
                    badge: if crate::xess::xess_dir().is_some() { "Unavailable" } else { "Not installed" },
                    reason: format!(
                        "Intel XeSS unavailable: {why}. Falling back to FSR or title's own upscaler."
                    ),
                }
            } else if crate::xess::xess_dir().is_some() {
                BackendStatus {
                    usable: true,
                    installed: true,
                    vendor_locked: false,
                    badge: "Ready",
                    reason: "Intel XeSS DLL found (Any DX12 GPU; XMX hardware mode on Intel Arc).".to_owned(),
                }
            } else {
                BackendStatus {
                    usable: false,
                    installed: false,
                    vendor_locked: false,
                    badge: "Not installed",
                    reason: "Intel XeSS not there: LARP_XESS_PATH unset and no xess\\libxess.dll beside larp.exe. Download in Launcher -> Runtime DLLs Manager.".to_owned(),
                }
            }
        }
        Some(_) => BackendStatus {
            usable: true,
            installed: true,
            vendor_locked: false,
            badge: "Ready",
            reason: String::new(),
        },
    }
}

#[cfg(test)]
mod jitter_sign_tests {
    use super::{dlss_negates, signed_jitter};

    #[test]
    fn jitter_negation_applies_only_to_ngx_dlss() {
        let j = [0.25, -0.5];
        assert_eq!(signed_jitter(j, dlss_negates(false, false, Some(true))), [-0.25, 0.5]);
        assert_eq!(signed_jitter(j, dlss_negates(true, false, Some(true))), j);
        assert_eq!(signed_jitter(j, dlss_negates(false, true, Some(true))), j);
        assert_eq!(signed_jitter(j, dlss_negates(false, false, Some(false))), j);
        assert_eq!(signed_jitter(j, dlss_negates(false, false, None)), j);
    }

    #[test]
    fn xess_probe_failure_falls_back_xess_to_fsr_to_own() {
        use super::{DEFAULT, DLSS, FSR, OWN, XESS, resolve_upscaler};
        // XeSS ready -> XeSS answers.
        assert_eq!(resolve_upscaler(XESS, |u| u == XESS || u == FSR), XESS);
        // XeSS probe failed, FSR ready -> falls back cleanly to FSR.
        assert_eq!(resolve_upscaler(XESS, |u| u == FSR), FSR);
        assert_eq!(resolve_upscaler(XESS, |u| u == DLSS || u == FSR), FSR);
        // XeSS probe failed, FSR unavailable -> falls back to OWN.
        assert_eq!(resolve_upscaler(XESS, |u| u == DLSS), OWN);
        assert_eq!(resolve_upscaler(XESS, |_| false), OWN);
        // Default keeps DLSS -> FSR -> XESS -> OWN priority.
        assert_eq!(resolve_upscaler(DEFAULT, |u| u == DLSS || u == FSR || u == XESS), DLSS);
        assert_eq!(resolve_upscaler(DEFAULT, |u| u == FSR || u == XESS), FSR);
        assert_eq!(resolve_upscaler(DEFAULT, |u| u == XESS), XESS);
        assert_eq!(resolve_upscaler(DEFAULT, |_| false), OWN);
        // Explicit DLSS on non-RTX (AMD/Intel/GTX) cascades cleanly DLSS -> FSR -> XESS -> OWN.
        assert_eq!(resolve_upscaler(DLSS, |u| u == DLSS || u == FSR), DLSS);
        assert_eq!(resolve_upscaler(DLSS, |u| u == FSR || u == XESS), FSR);
        assert_eq!(resolve_upscaler(DLSS, |u| u == XESS), XESS);
        assert_eq!(resolve_upscaler(DLSS, |_| false), OWN);
    }

    #[test]
    fn dlss_rr_low_vram_guard_and_fallback_to_dlss_sr() {
        use super::{DLSS, DLSS_RR, DLSS_RR_MIN_VRAM_BYTES, FSR, OWN, XESS, dlss_rr_vram_ok, resolve_upscaler};
        assert_eq!(DLSS_RR_MIN_VRAM_BYTES, crate::LOW_VRAM_GUARD_BYTES);
        assert_eq!(DLSS_RR_MIN_VRAM_BYTES, 7 << 30);
        // Unknown / zero VRAM stays allowed.
        assert!(dlss_rr_vram_ok(None, None));
        assert!(dlss_rr_vram_ok(Some(0), None));
        // 6 GiB cards downgrade without explicit override.
        assert!(!dlss_rr_vram_ok(Some(6 << 30), None));
        assert!(!dlss_rr_vram_ok(Some(5_900 << 20), Some("auto")));
        // Explicit override forces DLSS-RR on.
        assert!(dlss_rr_vram_ok(Some(6 << 30), Some("1")));
        assert!(dlss_rr_vram_ok(Some(6 << 30), Some("on")));
        assert!(dlss_rr_vram_ok(Some(6 << 30), Some("true")));
        assert!(dlss_rr_vram_ok(Some(6 << 30), Some("yes")));
        // 7.7 GiB+ cards (8 GiB laptops) stay allowed.
        assert!(dlss_rr_vram_ok(Some((7 << 30) + (700 << 20)), None));
        // Unavailable DLSS_RR downgrades to DLSS SR (not OWN or FSR), else OWN.
        assert_eq!(resolve_upscaler(DLSS_RR, |u| u == DLSS || u == DLSS_RR), DLSS_RR);
        assert_eq!(resolve_upscaler(DLSS_RR, |u| u == DLSS || u == FSR), DLSS);
        assert_eq!(resolve_upscaler(DLSS_RR, |u| u == FSR || u == XESS), OWN);
        assert_eq!(resolve_upscaler(DLSS_RR, |_| false), OWN);
    }

    #[test]
    fn dlss_spurious_reset_guard_warms_up_three_then_suppresses_until_cut() {
        use super::{ResetGuard, ResetSample, jitter_at, jitter_phase_of, jitter_phases};

        let phases = jitter_phases(960, 1920).expect("32 phases at 2x scale");
        assert_eq!(phases, 32);
        for p in 0..phases {
            let j = jitter_at(p);
            assert_eq!(jitter_phase_of([j[0] as f32, j[1] as f32], phases), Some(p));
        }
        assert_eq!(jitter_phase_of([0.499, 0.499], phases), None);

        let cam_at = |x: f32, yaw_deg: f32| {
            let r = yaw_deg.to_radians();
            let (s, c) = r.sin_cos();
            crate::dlssfg::Camera {
                matrix: [
                    [c, 0.0, s, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [-s, 0.0, c, 0.0],
                    [x, 0.0, 0.0, 1.0],
                ],
                near: 0.1,
                far: 1000.0,
                fov_degrees: 60.0,
                aspect: 16.0 / 9.0,
            }
        };
        let fov = 60.0f32.to_radians();
        let make_sample = |dispatch: u64, phase: u32, x: f32, yaw: f32| {
            let j = jitter_at(phase);
            ResetSample::from_parts(
                dispatch,
                [1, 2, 3, 4],
                [960, 540],
                [1920, 1080],
                [1000.0, 0.1],
                fov,
                true,
                [j[0] as f32, j[1] as f32],
                Some(cam_at(x, yaw)),
            )
            .expect("valid sample")
        };

        let mut g = ResetGuard::default();
        // First 3 consecutive resets pass through as warm-up.
        assert!(g.started(true, Some(make_sample(1, 0, 0.0, 0.0))));
        assert!(g.started(true, Some(make_sample(2, 1, 0.5, 1.0))));
        assert!(g.started(true, Some(make_sample(3, 2, 1.0, 2.0))));
        // 4th and 5th consecutive matching resets (<= 3 units, <= 5 deg) are suppressed!
        assert!(!g.started(true, Some(make_sample(4, 3, 2.0, 3.0))));
        assert!(!g.started(true, Some(make_sample(5, 4, 3.0, 4.0))));
        // Camera jump (40 units) triggers a true reset and restarts warm-up!
        assert!(g.started(true, Some(make_sample(6, 5, 43.0, 4.0))));
        assert!(g.started(true, Some(make_sample(7, 6, 43.5, 5.0))));
        assert!(g.started(true, Some(make_sample(8, 7, 44.0, 6.0))));
        assert!(!g.started(true, Some(make_sample(9, 8, 44.5, 7.0))));
        // Sharp turn (> 5 deg) triggers a true reset!
        assert!(g.started(true, Some(make_sample(10, 9, 44.5, 37.0))));
        // Non-reset frame clears the run.
        assert!(!g.started(false, None));
        assert!(g.started(true, Some(make_sample(12, 11, 45.0, 37.0))));
    }

    #[test]
    fn super_resolution_jitter_phases_round_up_and_never_drop_below_16() {
        use super::{jitter_phase_count, jitter_phases};
        assert_eq!(jitter_phase_count(2560, 2560), 16);
        assert_eq!(jitter_phase_count(1968, 2560), 16);
        assert_eq!(jitter_phase_count(2656, 3440), 16);
        assert_eq!(jitter_phase_count(1712, 2560), 18);
        assert_eq!(jitter_phase_count(1488, 2560), 24);
        assert_eq!(jitter_phase_count(1280, 2560), 32);
        assert_eq!(jitter_phase_count(848, 2560), 73);
        assert_eq!(jitter_phases(2560, 2560), Some(16));
        assert_eq!(jitter_phases(2656, 3440), Some(16));
        assert_eq!(jitter_phases(1712, 2560), Some(18));
        assert_eq!(jitter_phases(960, 1920), Some(32));
        assert_eq!(jitter_phases(0, 1920), None);
    }

    #[test]
    fn rr_jitter_phase_floor_is_32_with_exact_u128_math() {
        use super::jitter_phase_count_with;
        for (render, display, sr, rr) in [
            (2560, 2560, 16, 32),
            (1968, 2560, 16, 32),
            (2656, 3440, 16, 32),
            (1712, 2560, 18, 32),
            (1488, 2560, 24, 32),
            (1280, 2560, 32, 32),
            (848, 2560, 73, 73),
        ] {
            assert_eq!(jitter_phase_count_with(render, display, false), sr, "{render}->{display} sr");
            assert_eq!(jitter_phase_count_with(render, display, true), rr, "{render}->{display} rr");
        }
    }

    #[test]
    fn rr_never_requests_auto_exposure_and_still_fits_spare_check() {
        use super::{Feature, History, Mutex, effective_auto_exposure, spare_fits};
        assert!(!effective_auto_exposure(true, true));
        assert!(!effective_auto_exposure(false, true));
        assert!(effective_auto_exposure(true, false));
        assert!(!effective_auto_exposure(false, false));

        let rr_feature = Feature {
            handle: 0,
            params: 0,
            render: [1712, 960],
            output: [2560, 1440],
            auto_exposure: effective_auto_exposure(true, true),
            rr: true,
            camera: Mutex::new([[[0.0; 4]; 4]; 2]),
            history: History::default(),
            ctx_flags: 0x10,
        };
        assert!(!rr_feature.auto_exposure);
        assert!(spare_fits(
            &rr_feature,
            0x10,
            [1712, 960],
            [2560, 1440],
            effective_auto_exposure(true, true),
            true,
        ));
    }

    #[test]
    fn sr_auto_exposure_feature_recreates_when_explicit_exposure_arrives() {
        use super::{Feature, History, Mutex, spare_fits};
        let sr_auto = Feature {
            handle: 0,
            params: 0,
            render: [1712, 960],
            output: [2560, 1440],
            auto_exposure: true,
            rr: false,
            camera: Mutex::new([[[0.0; 4]; 4]; 2]),
            history: History::default(),
            ctx_flags: 0x10,
        };
        assert!(spare_fits(&sr_auto, 0x10, [1712, 960], [2560, 1440], true, false));
        assert!(
            !spare_fits(&sr_auto, 0x10, [1712, 960], [2560, 1440], false, false),
            "SR auto_exposure=true feature must not be reused once explicit title exposure arrives"
        );
        let sr_explicit = Feature {
            handle: 0,
            params: 0,
            render: [1712, 960],
            output: [2560, 1440],
            auto_exposure: false,
            rr: false,
            camera: Mutex::new([[[0.0; 4]; 4]; 2]),
            history: History::default(),
            ctx_flags: 0x10,
        };
        assert!(spare_fits(&sr_explicit, 0x10, [1712, 960], [2560, 1440], false, false));
        assert!(!spare_fits(&sr_explicit, 0x10, [1712, 960], [2560, 1440], true, false));
    }

    #[test]
    fn a_dispatch_over_a_second_after_the_last_starts_history_anew() {
        use std::sync::atomic::AtomicU64;
        use super::pause;
        let last = AtomicU64::new(0);
        // First dispatch has none to follow; a frame later is no pause.
        assert_eq!(pause(&last, 0), None);
        assert_eq!(pause(&last, 16_000), None);
        // Exactly a second is no pause; a microsecond more is.
        assert_eq!(pause(&last, 1_016_000), None);
        assert_eq!(pause(&last, 2_016_001), Some(1_000_001));
        // Only the dispatch after it starts anew.
        assert_eq!(pause(&last, 2_032_001), None);
        // Each context measures its own: a new one has none to follow.
        let other = AtomicU64::new(0);
        assert_eq!(pause(&other, 9_000_000), None);
        assert_eq!(pause(&other, 9_016_000), None);
        // A clock that does not move forward is no pause.
        assert_eq!(pause(&last, 2_000_000), None);
    }

    #[test]
    fn peg12a_ngx_oom_is_exact_and_never_confuses_streamline_codes() {
        use super::{
            History, NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY, NgxErrorAction, classify_ngx_result, is_ngx_oom,
            succeeded,
        };
        use std::time::Instant;

        assert_eq!(NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY, 0xBAD0_000D);
        assert_eq!(NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY, -1160773619i32 as u32);
        assert!(!succeeded(NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY));
        assert!(is_ngx_oom(NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY));
        assert_eq!(
            classify_ngx_result(NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY),
            Some(NgxErrorAction::OomFallback)
        );

        // Other raw NGX failures keep standard failure handling.
        for other in [0xBAD0_0000u32, 0xBAD0_0001, 0xBAD0_0005, 0xBAD0_000E] {
            assert!(!succeeded(other));
            assert!(!is_ngx_oom(other));
            assert_eq!(classify_ngx_result(other), Some(NgxErrorAction::StandardFailure));
        }

        // Streamline status `4` (DriverOutOfDate) and `39` (eWarnOutOfVRAM) are NOT raw NGX OOM.
        for sl_code in [0u32, 1, 4, 39] {
            assert!(!is_ngx_oom(sl_code), "code {sl_code} must not be classified as raw NGX OOM");
            assert_eq!(classify_ngx_result(sl_code), None);
        }

        // History treats `0xBAD0_000D` as unsuccessful so temporal history resets cleanly.
        let h = History::default();
        let t0 = Instant::now();
        h.evaluated(1, 1, t0);
        h.evaluated(2, NVSDK_NGX_RESULT_FAIL_OUT_OF_GPU_MEMORY, t0);
        assert!(h.needs_reset(3, false, t0));
    }

    #[test]
    fn rr_preset_f_falls_back_to_e_below_580_and_camera_carry_invalidates() {
        use super::{RrCameraCarry, rr_preset_for};
        use crate::rr::{RR_PRESET_E, RR_PRESET_F};
        assert_eq!(rr_preset_for("", false, || Some(57999)), (RR_PRESET_E, Some(57999), true));
        assert_eq!(rr_preset_for("f", false, || Some(57216)), (RR_PRESET_E, Some(57216), true));
        assert_eq!(rr_preset_for("f", false, || Some(58000)), (RR_PRESET_F, None, true));
        assert_eq!(rr_preset_for("", false, || None), (0, None, true));
        assert_eq!(rr_preset_for("f", true, || panic!("emulated NVAPI")), (RR_PRESET_F, None, true));
        assert_eq!(rr_preset_for("d", false, || panic!("no probe")), (4, None, true));
        assert_eq!(rr_preset_for("bogus", false, || None), (0, None, false));

        let mut carry = RrCameraCarry { render: [1280, 720], aspect: 16.0 / 9.0 };
        assert!(carry.update([1280, 720], 16.0 / 9.0));
        assert!(!carry.update([1920, 1080], 16.0 / 9.0));
        assert!(!carry.update([1920, 1080], 21.0 / 9.0));
        assert!(carry.update([1920, 1080], 21.0 / 9.0));
    }

    #[test]
    fn ns3_14_exposure_binding_ngx_isolation_and_handback_barrier_contracts() {
        use super::{
            FFX_AUTO_EXPOSURE, build_ngx_handback_barrier, core_load_candidates,
            dedup_ngx_handback_targets, keep_to_our_model_msg, resolve_exposure_binding,
        };
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_SYNC_ALL,
            D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };

        // BNT-108: SR binds only the title's exposure texture (or auto-exposure when absent);
        // never injects the 1x1 `00fae01469d3945d` texel without matching `Pre.Exposure`.
        assert_eq!(resolve_exposure_binding::<usize>(0, None, false), (None, true));
        assert_eq!(
            resolve_exposure_binding::<usize>(FFX_AUTO_EXPOSURE, Some(0x10), false),
            (Some(0x10), true)
        );
        assert_eq!(
            resolve_exposure_binding::<usize>(0, Some(0x10), false),
            (Some(0x10), false)
        );
        // NGX DLSS-RR contract: never set `DLSS_AUTO_EXPOSURE` on RR.
        assert_eq!(
            resolve_exposure_binding::<usize>(FFX_AUTO_EXPOSURE, None, true),
            (None, false)
        );
        assert_eq!(
            resolve_exposure_binding::<usize>(FFX_AUTO_EXPOSURE, Some(0x10), true),
            (Some(0x10), false)
        );

        // Tier A #3: `__NGX_DISABLE_UPDATER=1` message & System32-only fallback narrowing.
        assert!(keep_to_our_model_msg(false).contains("__NGX_DISABLE_UPDATER=1"));
        assert!(keep_to_our_model_msg(true).contains("already loaded"));
        let candidates = core_load_candidates(&[r"C:\Driver\NGX\".to_owned()]);
        assert_eq!(
            candidates,
            vec![
                (r"C:\Driver\NGX\_nvngx.dll".to_owned(), false),
                ("_nvngx.dll".to_owned(), true),
                ("nvngx.dll".to_owned(), true),
            ]
        );

        // Tier A #4: Enhanced `COMMON -> COMMON` handback barrier & deduplication.
        let p_a = 0x1000usize as *mut std::ffi::c_void;
        let p_b = 0x2000usize as *mut std::ffi::c_void;
        let deduped = dedup_ngx_handback_targets(&[std::ptr::null_mut(), p_a, p_a, p_b]);
        assert_eq!(deduped, vec![p_a, p_b]);

        let b = build_ngx_handback_barrier(p_a);
        assert_eq!(b.SyncBefore, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(b.SyncAfter, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(b.AccessBefore, D3D12_BARRIER_ACCESS_COMMON);
        assert_eq!(b.AccessAfter, D3D12_BARRIER_ACCESS_COMMON);
        assert_eq!(b.LayoutBefore, D3D12_BARRIER_LAYOUT_COMMON);
        assert_eq!(b.LayoutAfter, D3D12_BARRIER_LAYOUT_COMMON);
        assert_eq!(b.Subresources.IndexOrFirstMipLevel, u32::MAX);
        assert_eq!(b.Flags, D3D12_TEXTURE_BARRIER_FLAG_NONE);
        let stored_ptr: *mut std::ffi::c_void = unsafe { std::mem::transmute_copy(&b.pResource) };
        assert_eq!(stored_ptr, p_a);
    }

    #[test]
    fn ns3_w89c_rr_hold_reset_epoch_clears_stale_hold() {
        use super::{AtomicU64, Mutex, lock_hold_synced};

        let epoch = AtomicU64::new(0);
        let seen = AtomicU64::new(0);
        let hold = Mutex::new(crate::rrhold::Hold::default());
        {
            let mut h = lock_hold_synced(&hold, &seen, &epoch);
            h.found();
            h.evaluated();
            assert_eq!(h.missed(true, true), crate::rrhold::Missed::Absorbed(1));
        }
        epoch.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        {
            let mut h = lock_hold_synced(&hold, &seen, &epoch);
            assert_eq!(h.missed(true, true), crate::rrhold::Missed::Switched(0));
        }
        // Same epoch preserves active hold state.
        {
            let mut h = lock_hold_synced(&hold, &seen, &epoch);
            h.found();
            h.evaluated();
            assert_eq!(h.missed(true, true), crate::rrhold::Missed::Absorbed(1));
        }
        assert_eq!(seen.load(std::sync::atomic::Ordering::Acquire), 1);
    }

    #[test]
    fn cold_sr_creation_is_skipped_only_for_rr_context_in_menu_without_sr() {
        assert!(super::should_skip_cold_sr_in_menu(true, false, false, true));
        assert!(!super::should_skip_cold_sr_in_menu(true, false, true, true));
        assert!(!super::should_skip_cold_sr_in_menu(true, false, false, false));
        assert!(!super::should_skip_cold_sr_in_menu(true, true, false, true));
        assert!(!super::should_skip_cold_sr_in_menu(false, false, false, true));
    }

    #[test]
    fn bnt108_dlss_diag_helpers_and_create_flags_contract() {
        use super::{
            DLSS_DIAG_DISPATCH_LIMIT, FFX_AUTO_EXPOSURE, FFX_DEPTH_INVERTED,
            FFX_DISPLAY_RESOLUTION_MV, FFX_HDR, FFX_MV_JITTERED, exposure_source_label,
            feature_create_flags, should_log_dlss_diag,
        };

        let ctx_flags = FFX_HDR | FFX_DEPTH_INVERTED | FFX_AUTO_EXPOSURE;
        assert_eq!(ctx_flags, 0x29);
        assert_eq!(feature_create_flags(ctx_flags, true), 0x4b);
        assert_eq!(feature_create_flags(ctx_flags, false), 0x0b);
        assert_eq!(
            feature_create_flags(ctx_flags | FFX_DISPLAY_RESOLUTION_MV | FFX_MV_JITTERED, false),
            0x0d
        );

        assert_eq!(exposure_source_label(true), "title_exposure");
        assert_eq!(exposure_source_label(false), "none");

        assert!(!should_log_dlss_diag(false, true, 0));
        assert!(should_log_dlss_diag(true, false, 0));
        assert!(should_log_dlss_diag(true, false, DLSS_DIAG_DISPATCH_LIMIT - 1));
        assert!(!should_log_dlss_diag(true, false, DLSS_DIAG_DISPATCH_LIMIT));
        assert!(should_log_dlss_diag(true, true, DLSS_DIAG_DISPATCH_LIMIT + 50));
    }
}
