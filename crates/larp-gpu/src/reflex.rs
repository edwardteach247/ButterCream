// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! Reflex (NVIDIA's low latency mode): the driver holds the title's update
//! thread at the start of a game tick until the card can take the frame that
//! tick makes, so the frame's input is read as late as it can be and no
//! frame waits in the queue behind another.
//!
//! The driver needs two things from an application: a call in which it may
//! sleep, just before a frame's simulation reads its input, and markers that
//! say where a frame's simulation, its submission and its present begin and
//! end, each with the frame's number. The title has neither (a console has
//! no such driver), so the layer gives both from what it knows of the
//! title's frame:
//!
//! - The sleep and the simulation's markers stand around the title's
//!   in-game tick (`larp_game::hooks::Hooks::ingame_tick`), on its update
//!   thread: the tick runs the job graph that reads the pads, updates the
//!   game, then waits for the render thread and builds the frame's draws.
//! - The submission begins where the title's submit thread begins a frame
//!   (the origin event, [`crate::frame`]) and ends at its present; the
//!   present's markers stand around the layer's present of it. With frame
//!   generation that is where the frame is handed over: the driver puts the
//!   number on the swap chain's next present, whichever picture that shows.
//!
//! A frame's number is given at its tick and has to stand on its present,
//! which another thread makes a tick or two later. It goes there with the
//! frame, by the three places where the title hands a frame on:
//!
//! - The update thread flips the frame heaps once in the tick, when the
//!   render thread has finished the frame before and before it is let into
//!   this one ([`frame_built`]): the tick's number waits there for the
//!   render thread. A number still waiting from an earlier flip is of a
//!   frame the render thread never began.
//! - The render thread begins a frame by posting its token item to the
//!   submit thread ([`frame_posted`], `Hooks::post_frame_token`): the
//!   number joins a queue in the items' order, or with no number waiting
//!   (a frame no tick built: the loading screen) a new one does.
//! - The submit thread runs that item as the origin event and takes the
//!   queue's oldest number; the present that follows carries it.
//!
//! A tick that builds no frame (a change of the game's state) marks a
//! simulation whose number no present takes.
//!
//! The calls are NVAPI's (`nvapi64.dll`): the driver's own on Windows, and
//! under Proton dxvk-nvapi's, which hands them to vkd3d-proton's low latency
//! device (`VK_NV_low_latency2`). dxvk-nvapi numbers the frames anew in the
//! order it first sees each; vkd3d-proton takes the number 0 as none,
//! expects the presents' numbers to rise, and gives each submission the
//! lowest number of a simulation start above the last present's end. Numbers
//! from one counter, first marked at their ticks and presented in the ticks'
//! order, meet all of it; where frames of ticks and frames of none mix (into
//! and out of the loading screen) a present can come out of order, and
//! vkd3d-proton then leaves it without a number.
//!
//! The mode is asked for ([`set`]: off, on, or on with boost, which also
//! holds the card at its highest clock whatever the load) by the layer's
//! settings, at the start and from its menu while the title runs. What is
//! asked for is given to the driver by the title's thread that next comes
//! to a tick, an origin event or a present, so NVAPI is first called where
//! the host device is sure to be there, and is not loaded at all while the
//! mode stays off.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::offset_of;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Relaxed, Release},
};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

use windows::core::Interface;

pub(crate) mod gpu_timer;
pub(crate) mod pace;
pub(crate) mod pclstats;
pub(crate) mod present_pacer;

/// NVAPI's functions, by their numbers for `nvapi_QueryInterface`.
const INITIALIZE: u32 = 0x0150_E828;
const SET_SLEEP_MODE: u32 = 0xAC1C_A9E0;
const SLEEP: u32 = 0x852C_D1D2;
const SET_LATENCY_MARKER: u32 = 0xD998_4C05;
const GET_LATENCY: u32 = 0x1A58_7F9C;

/// `NV_SET_SLEEP_MODE_PARAMS_V1`.
#[repr(C)]
struct SleepMode {
    version: u32,
    low_latency: u8,
    boost: u8,
    /// The shortest frame the driver's sleep allows, 0 for no limit.
    minimum_interval_us: u32,
    use_markers: u8,
    use_min_queue_time: u8,
    reserved: [u8; 30],
}

/// `NV_LATENCY_MARKER_PARAMS_V1`.
#[repr(C)]
struct Marker {
    version: u32,
    frame: u64,
    kind: u32,
    reserved0: u64,
    reserved: [u8; 56],
}

const _: () = assert!(size_of::<SleepMode>() == 44 && size_of::<Marker>() == 88);

/// The timestamp prefix of NVAPI's `NV_LATENCY_RESULT_PARAMS_V1` FrameReport (`02-larpcity #6897`), in microseconds.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct FrameTiming {
    pub(crate) frame_id: u64,
    pub(crate) input: u64,
    pub(crate) sim: [u64; 2],
    pub(crate) submit: [u64; 2],
    pub(crate) present: [u64; 2],
    pub(crate) driver: [u64; 2],
    pub(crate) os_queue: [u64; 2],
    pub(crate) gpu: [u64; 2],
}

impl FrameTiming {
    pub(crate) fn from_sl_report(r: &crate::slfg::abi::ReflexReport) -> Self {
        Self {
            frame_id: r.frame_id,
            input: r.input_sample_time,
            sim: [r.sim_start_time, r.sim_end_time],
            submit: [r.render_submit_start_time, r.render_submit_end_time],
            present: [r.present_start_time, r.present_end_time],
            driver: [r.driver_start_time, r.driver_end_time],
            os_queue: [r.os_render_queue_start_time, r.os_render_queue_end_time],
            gpu: [r.gpu_render_start_time, r.gpu_render_end_time],
        }
    }
}

#[repr(C)]
struct NvFrameReport {
    timing: FrameTiming,
    gpu_active_render_time_us: u32,
    gpu_frame_time_us: u32,
    camera_constructed_time: u64,
    cross_adapter_copy_time_us: u32,
    ai_frame_time_us: u32,
    reserved: [u8; 104],
}

#[repr(C)]
struct NvLatencyResult {
    version: u32,
    frame_report: [NvFrameReport; crate::slfg::abi::REFLEX_FRAME_REPORT_COUNT],
    reserved: [u8; 32],
}

type GetLatency = unsafe extern "C" fn(*mut c_void, *mut NvLatencyResult) -> i32;

const _: () = {
    assert!(size_of::<FrameTiming>() == 112);
    assert!(offset_of!(FrameTiming, frame_id) == 0);
    assert!(offset_of!(FrameTiming, input) == 8);
    assert!(offset_of!(FrameTiming, sim) == 16);
    assert!(offset_of!(FrameTiming, submit) == 32);
    assert!(offset_of!(FrameTiming, present) == 48);
    assert!(offset_of!(FrameTiming, driver) == 64);
    assert!(offset_of!(FrameTiming, os_queue) == 80);
    assert!(offset_of!(FrameTiming, gpu) == 96);
    assert!(size_of::<NvFrameReport>() == 240);
    assert!(offset_of!(NvFrameReport, gpu_active_render_time_us) == 112);
    assert!(size_of::<NvLatencyResult>() == 15_400);
    assert!(offset_of!(NvLatencyResult, frame_report) == 8);
    assert!(offset_of!(NvLatencyResult, reserved) == 15_368);
};

impl NvLatencyResult {
    fn new() -> Box<Self> {
        // SAFETY: integer-only C struct where all-zero bytes are valid.
        unsafe { Box::<Self>::new_zeroed().assume_init() }
    }

    fn reports_with_gpu(&mut self, query: impl FnOnce(&mut Self) -> i32) -> Option<(Vec<FrameTiming>, Vec<GpuReport>)> {
        // SAFETY: exclusive access to an integer-only output buffer.
        unsafe { std::ptr::write_bytes(self, 0, 1) };
        self.version = version::<Self>();
        (query(self) == 0).then(|| {
            let timings = self.frame_report.iter().map(|r| r.timing).collect();
            let gpu = self
                .frame_report
                .iter()
                .map(|r| GpuReport {
                    frame: r.timing.frame_id,
                    began: r.timing.gpu[0],
                    done: r.timing.gpu[1],
                    worked_us: r.gpu_active_render_time_us,
                    took_us: r.gpu_frame_time_us,
                })
                .collect();
            (timings, gpu)
        })
    }
}

/// GPU busy fields extracted from `NV_LATENCY_RESULT_PARAMS_V1` without altering
/// `FrameTiming`'s 112-byte ABI prefix (`NS3-9.1` / `20-tequila cpubound.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct GpuReport {
    frame: u64,
    began: u64,
    done: u64,
    worked_us: u32,
    took_us: u32,
}

impl GpuReport {
    #[inline]
    fn timed(&self) -> bool {
        self.began != 0 && self.done > self.began && self.worked_us != 0
    }
}

/// A structure's version word: its size, and version 1 above it.
const fn version<T>() -> u32 {
    size_of::<T>() as u32 | 1 << 16
}

/// `NV_LATENCY_MARKER_TYPE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Kind {
    SimulationStart = 0,
    SimulationEnd = 1,
    SubmitStart = 2,
    SubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
    PcLatencyPing = 8,
}

struct Api {
    /// Through Streamline (`crate::slfg`, whose frame generation needs its
    /// Reflex): the NVAPI fields are not used.
    streamline: bool,
    /// The host device (it lives as long as the process), as NVAPI takes it.
    device: usize,
    set_sleep_mode: unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32,
    sleep: unsafe extern "C" fn(*mut c_void) -> i32,
    marker: unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32,
    get_latency: Option<GetLatency>,
}

/// What the driver's low latency mode is asked to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    On = 1,
    /// On, and the card held at its highest clock.
    Boost = 2,
}

/// NVAPI's calls, or why there are none; looked for when the mode is first
/// asked to be on.
static API: OnceLock<Result<Api, String>> = OnceLock::new();
/// The mode asked for, the one last given to the driver (`NONE` before the
/// first), and whether the driver has the mode on.
/// `AUTO` means no explicit runtime override via [`set`] has been chosen yet
/// (or the option was reset to `default` via [`set_optional(None)`]), so
/// [`wanted_now`] resolves the platform/env default (`Mode::On` on native
/// Windows NVIDIA outside `LARP_INFINITE_GPU_SIM`, honoring `LARP_REFLEX=off`).
const AUTO: u8 = u8::MAX - 1;
static WANTED: AtomicU8 = AtomicU8::new(AUTO);
static GIVEN: AtomicU8 = AtomicU8::new(NONE);
/// Last frame invalidated by a mode change. Serialize only mode changes
/// and marker calls, never sleep, frame recording or DXGI Present (`#6864`).
static GIVING: Mutex<u64> = Mutex::new(0);
static FRAME_CAP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static LIMIT_GIVEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Require consecutive recent `ingame_tick` calls before arming Reflex so a
/// one-shot boot/splash tick cannot enable `NvAPI_D3D_SetSleepMode` while the
/// title pauses on loading screens (which throttles `Present()` to 30 FPS).
const TICK_STREAK_TO_ARM: u32 = 8;
/// Disarm Reflex if no `ingame_tick` has arrived within 250 ms.
const TICK_STALE_US: u64 = 250_000;
/// True while the title has continuous recent in-game ticks (`tick_begin`).
/// NVIDIA's D3D12 driver throttles `IDXGISwapChain::Present()` to 30 FPS
/// when `NvAPI_D3D_SetSleepMode(low_latency=1)` is active without
/// `NvAPI_D3D_Sleep()` being called; keeping Reflex off until continuous
/// in-game ticks run (and disarming when ticks pause > 250 ms) eliminates
/// the 30-FPS splash/boot stall even when Reflex is explicitly enabled.
static TICKED: AtomicBool = AtomicBool::new(false);
static LAST_TICK_US: AtomicU64 = AtomicU64::new(0);
static TICK_STREAK: AtomicU32 = AtomicU32::new(0);
/// Lock-free mirror of `Submitting::active` so `frame::wait()` never locks `SUBMITTING`.
static ACTIVE_ATOMIC: AtomicBool = AtomicBool::new(false);
const NONE: u8 = u8::MAX;

/// Monotonic microsecond clock private to `reflex` (never 0, never depends on `host` init).
fn reflex_now_us() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
}

fn next_tick_streak(prev_streak: u32, prev_us: u64, now_us: u64) -> u32 {
    if prev_us != 0 && now_us.saturating_sub(prev_us) <= TICK_STALE_US {
        prev_streak.saturating_add(1)
    } else {
        1
    }
}

fn ticks_actively_running(streak: u32, last_us: u64, now_us: u64) -> bool {
    streak >= TICK_STREAK_TO_ARM && last_us != 0 && now_us.saturating_sub(last_us) <= TICK_STALE_US
}

fn ticks_live_at(ticked: &AtomicBool, streak: u32, last_us: u64, now_us: u64) -> bool {
    if !ticked.load(Relaxed) {
        return false;
    }
    let live = ticks_actively_running(streak, last_us, now_us);
    if !live {
        ticked.store(false, Relaxed);
    }
    live
}

fn ticks_live_now() -> bool {
    if !TICKED.load(Relaxed) {
        return false;
    }
    ticks_live_at(&TICKED, TICK_STREAK.load(Relaxed), LAST_TICK_US.load(Relaxed), reflex_now_us())
}

/// True while the title has continuous recent in-game ticks (`tick_begin`),
/// which is when `reflex::tick_begin()` begins calling `framecap::pace()`.
#[inline]
pub(crate) fn ticked() -> bool {
    ticks_live_now()
}

/// True when Reflex `NvAPI_D3D_Sleep` is actively pacing frame starts on the update thread.
#[inline]
pub(crate) fn is_sleep_pacing() -> bool {
    ticks_live_now()
        && !markers_only()
        && sleep_enabled()
        && ACTIVE_ATOMIC.load(Relaxed)
        && GIVEN.load(Relaxed) != Mode::Off as u8
}

/// True when Reflex `minimum_interval_us` is actively enforcing a frame cap.
#[inline]
pub(crate) fn has_limit() -> bool {
    LIMIT_GIVEN.load(Relaxed) > 0
}

/// True when NVAPI Reflex latency polling is actively supplying hardware GPU
/// timestamps to `present_pacer::note_hw_gpu_us()`. False on AMD, Intel, Wine
/// without Reflex, `LARP_REFLEX=off`, or `LARP_REFLEX_POLL=0`.
#[inline]
pub(crate) fn supplies_hw_gpu_timestamps() -> bool {
    latency_poll_enabled()
        && ACTIVE_ATOMIC.load(Relaxed)
        && GIVEN.load(Relaxed) != Mode::Off as u8
        && API.get().is_some_and(Result::is_ok)
}

/// Asks for `mode`, from any thread at any time.
pub fn set(mode: Mode) {
    WANTED.store(mode as u8, Relaxed);
}

/// Sets an explicit Reflex mode, or `None` to restore the platform default
/// (`Mode::On` on native Windows NVIDIA outside `LARP_INFINITE_GPU_SIM`,
/// honoring `LARP_REFLEX=off|on|boost`).
pub fn set_optional(mode: Option<Mode>) {
    WANTED.store(mode.map_or(AUTO, |m| m as u8), Relaxed);
}

/// Resolves the default Reflex [`Mode`] when no explicit runtime override has
/// been applied: honors explicit `LARP_REFLEX` (`off`/`0`, `on`/`1`, `boost`/`2`)
/// and defaults to [`Mode::On`] on native Windows NVIDIA outside `LARP_INFINITE_GPU_SIM`.
fn parse_default_mode(env: Option<&str>, host_nvidia: bool, on_wine: bool, infgpu: bool) -> Mode {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("1" | "on" | "true" | "yes") => Mode::On,
        Some("2" | "boost") => Mode::Boost,
        None | Some("" | "auto" | "default") => {
            if host_nvidia && !on_wine && !infgpu {
                Mode::On
            } else {
                Mode::Off
            }
        }
        Some(_) => Mode::Off,
    }
}

fn env_reflex() -> Option<&'static str> {
    static VAL: OnceLock<Option<String>> = OnceLock::new();
    VAL.get_or_init(|| std::env::var("LARP_REFLEX").ok()).as_deref()
}

fn resolved_wanted_raw(wanted: u8) -> u8 {
    if wanted != AUTO {
        return wanted;
    }
    let host_nvidia = crate::vendor::vendor() == crate::vendor::NVIDIA;
    let on_wine = crate::host::on_wine();
    let infgpu = crate::draw::infinite_gpu_sim() != crate::draw::InfiniteGpuSim::Off;
    parse_default_mode(env_reflex(), host_nvidia, on_wine, infgpu) as u8
}

/// Opt-in (`LARP_REFLEX_LIMIT=1`) Reflex frame-rate limiter. The title's own
/// cap remains intact.
pub fn set_frame_cap(fps: f64) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("LARP_REFLEX_LIMIT").is_some_and(|v| v == "1")) {
        FRAME_CAP.store(fps.max(0.0).round() as u32, Relaxed);
    }
}

fn wanted_limit(mode: u8) -> u32 {
    let cap = FRAME_CAP.load(Relaxed);
    if cap == 0 || mode == Mode::Off as u8 {
        return 0;
    }
    let generated = if crate::skodar::reflex_ready() {
        crate::skodar::generating()
    } else {
        crate::slfg::generating()
    };
    (1_000_000.0 / (f64::from(cap) * f64::from(generated + 1))).round() as u32
}

/// `LARP_REFLEX_WITH_XEFG=1` forces NVAPI Reflex to stay active alongside
/// Intel XeSS frame generation (which already drives latency pacing via XeLL).
fn reflex_with_xefg() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    *FORCE.get_or_init(|| {
        std::env::var("LARP_REFLEX_WITH_XEFG")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    })
}

/// For the settings menu: how the mode stands now.
pub fn status() -> String {
    if crate::xefg::reserves_latency() && !reflex_with_xefg() {
        return if resolved_wanted_raw(WANTED.load(Relaxed)) != Mode::Off as u8 {
            "Paused while XeSS frame generation uses Intel XeLL.".to_owned()
        } else {
            String::new()
        };
    }
    let wanted = wanted_now();
    if GIVEN.load(Relaxed) != wanted {
        return larp_core::i18n::text("status.reflex_next_frame").to_owned();
    }
    match API.get() {
        Some(Err(why)) if wanted != Mode::Off as u8 => larp_core::i18n::format("status.not_there", &[why]),
        _ if wanted != Mode::Off as u8 && !submitting().active => {
            larp_core::i18n::text("status.reflex_refused").to_owned()
        }
        _ => String::new(),
    }
}

/// Whether DLSS frame generation is running now: Streamline's, Skodar's, or
/// larp's own NGX DLSS path (`09-darner f7a3eed5`).
fn dlss_generating() -> bool {
    let sl_active = crate::slfg::live() && (crate::dlssfg::dlss_chosen() || crate::slfg::generating() != 0);
    let streamline = sl_active || (crate::dlssfg::skodar_asked() && crate::skodar::ready());
    (streamline && crate::dlssfg::asked_count() != 0)
        || (crate::dlssfg::generated_each() != 0
            && crate::dlssfg::running() == Some(crate::dlssfg::Generator::Dlss))
}

/// Promotes `Mode::Off` to `Mode::On` while DLSS frame generation runs (keeping `Boost`).
fn promoted(wanted: u8, dlss_fg: bool) -> u8 {
    if wanted == Mode::Off as u8 && dlss_fg {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!("Reflex: on while DLSS frame generation runs, though asked off (said once)");
        }
        Mode::On as u8
    } else {
        wanted
    }
}

/// The mode asked for; at least on while DLSS frame generation runs (Streamline,
/// Skodar, or NGX DLSS FG). Held off before the first in-game tick (so the
/// driver does not throttle `Present()` to 30 FPS during splash/boot when
/// `NvAPI_D3D_Sleep()` is not yet called) and when `LARP_REFLEX_SLEEP=0`
/// is set outside Streamline FG (for the same reason).
fn wanted_now() -> u8 {
    if crate::xefg::reserves_latency() && !reflex_with_xefg() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "Reflex: paused while XeSS frame generation uses Intel XeLL (set LARP_REFLEX_WITH_XEFG=1 to force both)"
            );
        });
        return Mode::Off as u8;
    }
    let sl_active = crate::slfg::live() && (crate::dlssfg::dlss_chosen() || crate::slfg::generating() != 0);
    let streamline = sl_active || (crate::dlssfg::skodar_asked() && crate::skodar::ready());
    let fg_needs = streamline && crate::dlssfg::asked_count() != 0;
    let dlss_fg = dlss_generating();
    let ticks_live = ticks_live_now();
    if !ticks_live && !fg_needs {
        return Mode::Off as u8;
    }
    let wanted = promoted(resolved_wanted_raw(WANTED.load(Relaxed)), dlss_fg);
    let wanted = if wanted == Mode::On as u8 && ticks_live && crate::karma_awake::boost_requested() {
        Mode::Boost as u8
    } else {
        wanted
    };
    if wanted != Mode::Off as u8 && !fg_needs && !markers_only() && !sleep_enabled() {
        return Mode::Off as u8;
    }
    wanted
}

/// Whether `slReflexSleep` runs through Streamline (`LARP_SL_REFLEX_SLEEP`, `01-vodka 2f8e90c`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SlSleep {
    /// Run on native RTX 40/50 DLSS-G; skip only when a non-native unlocker runs without a frame limit.
    Auto,
    /// Force `slReflexSleep` even while an unlocked DLSS-G stack is active.
    Always,
    /// Skip `slReflexSleep` while keeping Streamline PCL markers.
    Off,
}

fn parse_sl_sleep(raw: Option<&str>) -> SlSleep {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => SlSleep::Always,
        Some("0" | "off" | "false" | "no") => SlSleep::Off,
        _ => SlSleep::Auto,
    }
}

fn sl_sleep_policy() -> SlSleep {
    static POLICY: OnceLock<SlSleep> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let policy = parse_sl_sleep(std::env::var("LARP_SL_REFLEX_SLEEP").ok().as_deref());
        match policy {
            SlSleep::Auto => {}
            SlSleep::Always => {
                tracing::info!("LARP_SL_REFLEX_SLEEP=1 forces slReflexSleep even while an unlocked DLSS Frame Generation stack is active");
            }
            SlSleep::Off => {
                tracing::info!("LARP_SL_REFLEX_SLEEP=0 disables slReflexSleep through Streamline, keeping frame markers");
            }
        }
        policy
    })
}

/// Whether a non-native DLSS-G unlocker (external MFGUnlocker, built-in Ada MFG
/// unlocker, or `LARP_FG_UNLOCKER=1` shim) is active. Native RTX 40/50 DLSS-G
/// returns `false` so `slReflexSleep` always runs (`01-vodka 2f8e90c`).
fn dlss_fg_unlocker_active() -> bool {
    static FG_UNLOCKER_ENV: OnceLock<bool> = OnceLock::new();
    let fg_unlocker_env = *FG_UNLOCKER_ENV
        .get_or_init(|| std::env::var_os("LARP_FG_UNLOCKER").is_some_and(|v| v == "1"));
    crate::mfg_unlocker::loaded() || crate::mfg_unlock::unlocked_now() || fg_unlocker_env
}

fn should_sl_sleep(
    policy: SlSleep,
    dlss_fg_running: bool,
    dlss_fg_unlocker: bool,
    limit_active: bool,
) -> bool {
    match policy {
        SlSleep::Auto => !(dlss_fg_running && dlss_fg_unlocker) || limit_active,
        SlSleep::Always => true,
        SlSleep::Off => false,
    }
}

fn sl_sleep_now() -> bool {
    if markers_only() {
        return false;
    }
    should_sl_sleep(
        sl_sleep_policy(),
        matches!(crate::dlssfg::running(), Some(crate::dlssfg::Generator::Dlss)),
        dlss_fg_unlocker_active(),
        LIMIT_GIVEN.load(Relaxed) != 0,
    )
}

/// Distinct switch (`LARP_REFLEX_MARKERS_ONLY=1`, separate from
/// `LARP_REFLEX_SLEEP=margin:<ms>|adapt[:<max ms>]`) that keeps Reflex/PCL
/// latency markers active while skipping sleep pacing and native `low_latency`.
fn parse_markers_only(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn markers_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_markers_only(std::env::var("LARP_REFLEX_MARKERS_ONLY").ok().as_deref());
        if on {
            tracing::info!(
                "Reflex: markers-only mode active (LARP_REFLEX_MARKERS_ONLY=1); sleep skipped and native low_latency cleared to avoid 30 FPS Present throttle"
            );
        }
        on
    })
}

/// Resolves NVAPI `(low_latency, boost, use_markers)`. In markers-only mode,
/// `low_latency` stays `0` so NVIDIA's driver never throttles `Present()` to
/// 30 FPS when `NvAPI_D3D_Sleep()` is skipped.
fn effective_sleep_mode(on: bool, boost: bool, markers_only: bool) -> (u8, u8, u8) {
    if markers_only {
        (0, 0, 1)
    } else {
        (u8::from(on), u8::from(boost), 1)
    }
}

/// Distinct switch (`LARP_REFLEX_MIN_QUEUE_TIME=0|1`, default `0` for A/B)
/// wiring `NV_SET_SLEEP_MODE_PARAMS_V1::use_min_queue_time`.
fn parse_min_queue_time(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn min_queue_time_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_min_queue_time(std::env::var("LARP_REFLEX_MIN_QUEUE_TIME").ok().as_deref());
        if on {
            tracing::info!(
                "Reflex: NV_SET_SLEEP_MODE_PARAMS::use_min_queue_time enabled (LARP_REFLEX_MIN_QUEUE_TIME=1)"
            );
        }
        on
    })
}

/// Builds `NV_SET_SLEEP_MODE_PARAMS_V1`, clearing `use_min_queue_time` when
/// Reflex is off or running in markers-only mode.
fn build_sleep_mode(
    on: bool,
    boost: bool,
    markers_only: bool,
    sent_limit: u32,
    min_queue_time: bool,
) -> SleepMode {
    let (low_latency, boost_byte, use_markers) = effective_sleep_mode(on, boost, markers_only);
    SleepMode {
        version: version::<SleepMode>(),
        low_latency,
        boost: boost_byte,
        minimum_interval_us: sent_limit,
        use_markers,
        use_min_queue_time: u8::from(min_queue_time && on && !markers_only),
        reserved: [0; 30],
    }
}

fn streamline_set(mode: u32, limit: u32) -> i32 {
    if crate::skodar::reflex_ready() {
        crate::skodar::reflex_mode(mode, limit)
    } else {
        crate::slfg::reflex_set(mode, limit)
    }
}

fn streamline_marker(frame: u64, kind: u32) -> i32 {
    if crate::skodar::reflex_ready() {
        crate::skodar::reflex_marker(kind, frame)
    } else {
        crate::slfg::pcl_marker(frame, kind)
    }
}

fn streamline_sleep(frame: u64) -> i32 {
    if crate::skodar::reflex_ready() {
        crate::skodar::reflex_sleep(frame)
    } else {
        crate::slfg::reflex_sleep(frame)
    }
}

fn apply_mode() {
    let wanted = wanted_now();
    if GIVEN.load(Relaxed) != wanted || LIMIT_GIVEN.load(Relaxed) != wanted_limit(wanted) {
        give();
    }
}

/// Gives the mode asked for to the driver: one thread at a time.
#[cold]
fn give() {
    let mut invalid_through = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    let wanted = wanted_now();
    let limit = wanted_limit(wanted);
    if GIVEN.load(Relaxed) == wanted && LIMIT_GIVEN.load(Relaxed) == limit {
        return;
    }
    // Wait-time hang breaker (`37-legend 94d6d58b`, `W15A-6 #2`): reset on actual mode change.
    SLEEP_HANG_STREAK.store(0, Relaxed);
    SLEEP_HANG_TRIPPED.store(false, Relaxed);
    // Order: GIVING then SUBMITTING. Invalidate before changing the driver,
    // including On <-> Boost and refused changes. No frame lock across NVAPI.
    // If Sleep or Present is using the current mode, leave GIVEN unchanged
    // so the next apply_mode retries without waiting for the driver.
    let Some(last) = SUBMITTING.reset() else { return };
    *invalid_through = last;
    let on = wanted != Mode::Off as u8;
    // Off with NVAPI never loaded: nothing to tell the driver.
    let api = if on { Some(API.get_or_init(load)) } else { API.get() };
    let active = match api {
        None => false,
        Some(Err(why)) => {
            if on {
                tracing::info!("Reflex: not available: {why}");
            }
            false
        }
        Some(Ok(api)) => {
            let boost = wanted == Mode::Boost as u8;
            let markers = markers_only();
            let sent_limit = if markers { 0 } else { limit };
            let min_queue_time = min_queue_time_enabled();
            let mut mode = build_sleep_mode(on, boost, markers, sent_limit, min_queue_time);
            // SAFETY: the host device and a structure of the version it
            // names. The mode is the device's: a swap chain made later
            // takes it.
            let status = if api.streamline {
                let sl_mode = if markers && !dlss_generating() {
                    0
                } else {
                    u32::from(on) + u32::from(boost)
                };
                streamline_set(sl_mode, sent_limit)
            } else {
                unsafe { (api.set_sleep_mode)(api.device as *mut c_void, &mut mode) }
            };
            if status != 0 {
                tracing::warn!(status, "Reflex: NvAPI_D3D_SetSleepMode refused the low latency mode (status -3: the driver has none)");
                false
            } else if on && api.streamline {
                let unlocker = dlss_fg_unlocker_active();
                let sleep = sl_sleep_policy();
                tracing::info!(
                    boost,
                    ?sleep,
                    unlocker,
                    markers_only = markers,
                    use_min_queue_time = mode.use_min_queue_time != 0,
                    sleep_with_dlss_fg = !markers && should_sl_sleep(sleep, true, unlocker, sent_limit != 0),
                    "Reflex: through Streamline"
                );
                true
            } else if on {
                tracing::info!(
                    boost,
                    markers_only = markers,
                    use_min_queue_time = mode.use_min_queue_time != 0,
                    "Reflex: low latency mode on; the update thread sleeps before each game tick for as long as the driver says"
                );
                true
            } else {
                tracing::info!("Reflex: low latency mode off");
                false
            }
        }
    };
    submitting().active = active;
    ACTIVE_ATOMIC.store(active, Relaxed);
    LIMIT_GIVEN.store(limit, Relaxed);
    GIVEN.store(wanted, Relaxed);
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW, LoadLibraryW,
    };
    let host = crate::host::host().ok_or("no host device")?;
    if crate::skodar::reflex_ready() || crate::slfg::reflex_ready() {
        unsafe extern "C" fn unused_mode(_: *mut c_void, _: *mut SleepMode) -> i32 {
            -1
        }
        unsafe extern "C" fn unused_sleep(_: *mut c_void) -> i32 {
            -1
        }
        unsafe extern "C" fn unused_marker(_: *mut c_void, _: *mut Marker) -> i32 {
            -1
        }
        tracing::info!("Reflex: through Streamline (its frame generation needs Streamline's Reflex and PCL markers)");
        return Ok(Api {
            streamline: true,
            device: 0,
            set_sleep_mode: unused_mode,
            sleep: unused_sleep,
            marker: unused_marker,
            get_latency: None,
        });
    }
    // NVAPI is NVIDIA's: on a non-NVIDIA presenting card (e.g. AMD/Intel beside an
    // NVIDIA secondary driver), NVAPI sleep would block on the wrong adapter (`09-darner f7a3eed5`).
    let on_wine = crate::host::on_wine();
    if !host.is_nvidia() && !on_wine {
        return Err("Reflex needs an NVIDIA card; this one is not".into());
    }
    let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
    // W11A++-15: On native Windows load `nvapi64.dll` strictly from System32 so a
    // stray DLL in the game/working directory cannot hijack NVAPI; keep bare
    // `LoadLibraryW` under Wine so `dxvk-nvapi` still loads cleanly.
    // SAFETY: a terminated UTF-16 DLL name.
    let module = unsafe {
        if on_wine {
            LoadLibraryW(name.as_ptr())
        } else {
            LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
        }
    };
    if module.is_null() {
        return Err("no nvapi64.dll: the card's driver is not NVIDIA's".into());
    }
    // SAFETY: a loaded module and a terminated name.
    let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }
        .ok_or("nvapi64.dll has no nvapi_QueryInterface")?;
    // SAFETY: NVAPI's one export, which takes a function's number and
    // returns the function or null.
    let query: unsafe extern "C" fn(u32) -> *mut c_void = unsafe { std::mem::transmute(query) };
    let find = |id: u32, name: &str| {
        // SAFETY: as above.
        let f = unsafe { query(id) };
        if f.is_null() { Err(format!("NVAPI has no {name}")) } else { Ok(f) }
    };
    // SAFETY: each is NVAPI's function of that number, with its signature
    // from NVAPI's header.
    let (initialize, set_sleep_mode, sleep, marker) = unsafe {
        (
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(find(INITIALIZE, "NvAPI_Initialize")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32>(find(
                SET_SLEEP_MODE,
                "NvAPI_D3D_SetSleepMode",
            )?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> i32>(find(SLEEP, "NvAPI_D3D_Sleep")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32>(find(
                SET_LATENCY_MARKER,
                "NvAPI_D3D_SetLatencyMarker",
            )?),
        )
    };
    // SAFETY: NVAPI's initialisation, which takes nothing.
    let status = unsafe { initialize() };
    if status != 0 {
        return Err(format!("NvAPI_Initialize: status {status}"));
    }
    pclstats::init();
    let get_latency = find(GET_LATENCY, "NvAPI_D3D_GetLatency").ok().map(|f| {
        // SAFETY: `find` returned a non-null NVAPI entry matching `NvAPI_D3D_GetLatency`.
        unsafe { std::mem::transmute::<*mut c_void, GetLatency>(f) }
    });
    Ok(Api { streamline: false, device: host.device.as_raw() as usize, set_sleep_mode, sleep, marker, get_latency })
}

/// A frame's number, and whether a tick gave it.
type Frame = (u64, bool);

/// Frames whose token item the render thread has posted and the submit
/// thread has not run, oldest first, and the frame the submit thread is in.
#[derive(Default)]
struct Submitting {
    active: bool,
    last: u64,
    /// Highest frame number ever handed to a presentation; preserved across resets
    /// so Reflex and Streamline present IDs stay strictly monotonic (`50-larp-nerr 4cc382fd`).
    last_presented: u64,
    // Token users reserve the mode, not the mutex, across driver calls.
    users: usize,
    tick: u64,
    flipped: u64,
    built: u64,
    posted: VecDeque<Frame>,
    current: Option<Frame>,
    /// Begun frame whose `SubmitStart` has not yet been delivered; 0: none.
    unstarted: u64,
    /// Frame whose `SubmitStart` is currently being delivered outside the lock; 0: none.
    starting: u64,
    #[cfg(test)]
    waiters: usize,
    presenting: u64,
}

/// The render thread ends a frame only when the submit thread has made the
/// present before last (one present is in flight), so more posted frames
/// than this are of items that did not come to the origin event.
const POSTED: usize = 4;

struct State {
    frames: Mutex<Submitting>,
    start_done: Condvar,
}

impl State {
    const fn new(frames: Submitting) -> Self {
        Self { frames: Mutex::new(frames), start_done: Condvar::new() }
    }

    fn default() -> Self {
        Self::new(Submitting::default())
    }

    fn lock(&self) -> MutexGuard<'_, Submitting> {
        self.frames.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait_start<'a>(&self, guard: MutexGuard<'a, Submitting>) -> MutexGuard<'a, Submitting> {
        #[cfg(test)]
        {
            let mut guard = guard;
            guard.waiters += 1;
            let mut guard = self.start_done.wait(guard).unwrap_or_else(PoisonError::into_inner);
            guard.waiters -= 1;
            guard
        }
        #[cfg(not(test))]
        self.start_done.wait(guard).unwrap_or_else(PoisonError::into_inner)
    }

    fn finish_start(&self, frame: u64) -> bool {
        let mut frames = self.lock();
        if frames.starting == frame {
            frames.starting = 0;
            self.start_done.notify_all();
        }
        frames.presenting == frame
    }

    fn reset(&self) -> Option<u64> {
        let mut frames = self.lock();
        let had_starting = frames.starting != 0;
        let last = frames.reset()?;
        if had_starting {
            self.start_done.notify_all();
        }
        Some(last)
    }
}

/// Clears [`Submitting::starting`] and notifies waiters once a claimed
/// `SubmitStart` callback returns or unwinds (`02-larpcity ed482da1`).
struct FinishStart<'a> {
    state: &'a State,
    frame: u64,
}

impl FinishStart<'_> {
    fn finish_presenting(mut self) -> bool {
        let frame = std::mem::take(&mut self.frame);
        self.state.finish_start(frame)
    }
}

impl Drop for FinishStart<'_> {
    fn drop(&mut self) {
        if self.frame != 0 {
            let _ = self.state.finish_start(self.frame);
        }
    }
}

static SUBMITTING: LazyLock<State> = LazyLock::new(State::default);

fn submitting() -> MutexGuard<'static, Submitting> {
    SUBMITTING.lock()
}

/// Read a token and exclude a mode reset in the same critical section.
/// Sleep and Present can overlap, including on different frames.
struct Token<'a> {
    state: &'a State,
    frame: u64,
}

impl<'a> Token<'a> {
    fn acquire(state: &'a State, select: impl FnOnce(&mut Submitting) -> u64) -> Option<Self> {
        let mut frames = state.lock();
        let frame = select(&mut frames);
        if frame == 0 {
            return None;
        }
        frames.users += 1;
        Some(Self { state, frame })
    }

    fn tick(state: &'a State) -> Option<Self> {
        Self::acquire(state, |frames| {
            if !frames.active {
                return 0;
            }
            frames.tick = frames.number();
            frames.tick
        })
    }
}

impl Drop for Token<'_> {
    fn drop(&mut self) {
        self.state.lock().users -= 1;
    }
}

/// Since the last line: sleeps, their microseconds and the longest; presents
/// that carried a tick's number and those that carried their own; built
/// frames the render thread did not begin and posted ones the submit thread
/// did not; calls NVAPI refused.
static SLEEPS: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
static OF_A_TICK: AtomicU64 = AtomicU64::new(0);
static OF_THEIR_OWN: AtomicU64 = AtomicU64::new(0);
static NOT_BEGUN: AtomicU64 = AtomicU64::new(0);
static NOT_RUN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static PENDING_PING: AtomicBool = AtomicBool::new(false);
static PINGS: AtomicU64 = AtomicU64::new(0);

/// Records an incoming `PC_Latency_Stats_Ping` window message so the next
/// frame attaches [`Kind::PcLatencyPing`] to measure end-to-end PC latency (`W12E-1a`).
pub fn handle_window_message(message: u32) -> bool {
    let ping = pclstats::ping_message();
    if ping != 0 && message == ping {
        PENDING_PING.store(true, Release);
        true
    } else {
        false
    }
}

/// If the host D3D12 device is already removed, routes `what` through
/// [`crate::host::fail`] so crash logs and process exit codes record the true
/// `GetDeviceRemovedReason` HRESULT instead of an opaque `abort()` (`W12A-17d`).
pub fn fail_if_device_removed(what: &str) {
    if let Some(host) = crate::host::host_if_initialized()
        // SAFETY: read-only D3D12 device state query on the live static host device.
        && unsafe { host.device.GetDeviceRemovedReason() }.is_err()
    {
        crate::host::fail(format_args!("{what}"));
    }
}

static LAST_ISSUED_FRAME: AtomicU64 = AtomicU64::new(0);
static FOREIGN_REPORTS_FILTERED: AtomicU64 = AtomicU64::new(0);
static ADAPT_BACKOFF_DOUBLES: AtomicU64 = AtomicU64::new(0);

fn mark(frame: u64, kind: Kind) {
    // A caller may have obtained the number just before a mode switch.
    // Recheck under the mode lock so it cannot change until the marker returns.
    let invalid_through = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    if frame <= *invalid_through {
        return;
    }
    LAST_ISSUED_FRAME.fetch_max(frame, Relaxed);
    let Some(Ok(api)) = API.get() else { return };
    if api.streamline {
        if streamline_marker(frame, kind as u32) != 0 {
            REFUSED.fetch_add(1, Relaxed);
        }
        return;
    }
    let kind_raw = kind as u32;
    let mut marker = Marker { version: version::<Marker>(), frame, kind: kind_raw, reserved0: 0, reserved: [0; 56] };
    // SAFETY: the host device and a structure of the version it names.
    if unsafe { (api.marker)(api.device as *mut c_void, &mut marker) } != 0 {
        REFUSED.fetch_add(1, Relaxed);
    }
    pclstats::marker(kind_raw, frame);
}

/// Hang-breaker state (`37-legend 94d6d58b`, `W15A-6 #2`): if 5 consecutive Reflex
/// sleep calls stall `>= 250 ms`, skip sleeping until Reflex/FG mode is toggled.
static SLEEP_HANG_STREAK: AtomicU8 = AtomicU8::new(0);
static SLEEP_HANG_TRIPPED: AtomicBool = AtomicBool::new(false);
const SLEEP_HANG_MS: u128 = 250;
const SLEEP_HANG_MAX_STREAK: u8 = 5;

/// Executes the raw driver/Streamline Reflex sleep for `frame`; returns `true` on success.
fn driver_sleep(frame: u64) -> bool {
    if SLEEP_HANG_TRIPPED.load(Relaxed) {
        return true;
    }
    let Some(Ok(api)) = API.get() else { return false };
    let started = Instant::now();
    let ok = if api.streamline {
        if !sl_sleep_now() {
            return true;
        }
        streamline_sleep(frame) == 0
    } else {
        if markers_only() {
            return true;
        }
        // SAFETY: the host device.
        unsafe { (api.sleep)(api.device as *mut c_void) == 0 }
    };
    if started.elapsed().as_millis() >= SLEEP_HANG_MS {
        let streak = SLEEP_HANG_STREAK.fetch_add(1, Relaxed).saturating_add(1);
        if streak >= SLEEP_HANG_MAX_STREAK && !SLEEP_HANG_TRIPPED.swap(true, AcqRel) {
            tracing::warn!(
                streak,
                "Reflex: sleep hang breaker tripped (5 consecutive >=250 ms stalls); skipping sleep until Reflex/FG toggled"
            );
        }
    } else {
        SLEEP_HANG_STREAK.store(0, Relaxed);
    }
    ok
}

/// Parses `LARP_REFLEX_SLEEP` pacing mode (`margin:<ms>` or `adapt[:<max ms>]`; `55-larp-lite bf51c70f`).
fn sleep_pace() -> pace::Pace {
    static PACE: OnceLock<pace::Pace> = OnceLock::new();
    *PACE.get_or_init(|| {
        let Ok(raw) = std::env::var("LARP_REFLEX_SLEEP") else {
            return pace::Pace::Driver;
        };
        let word = raw.trim().to_ascii_lowercase();
        match pace::parse(&word) {
            Some(Ok(p)) => {
                tracing::info!(mode = ?p, "LARP_REFLEX_SLEEP: dedicated helper-thread pacing active");
                p
            }
            Some(Err(why)) => {
                tracing::warn!(why, "LARP_REFLEX_SLEEP: invalid pacing spec; using driver default");
                pace::Pace::Driver
            }
            None => pace::Pace::Driver,
        }
    })
}

fn parse_sleep_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// `W14C-8` (`84-victory-ma e556164`): opt-in `LARP_REFLEX_SLEEP=auto` or
/// `LARP_REFLEX_CPU_SLEEP_AUTO=1` (default OFF for A/B alongside `V7-E5`). When
/// enabled and not held by FG/Streamline, uses `NvAPI_D3D_GetLatency` timings to
/// (a) trim excess pre-tick sleep/queue depth from live `sim_start -> render_submit -> present_end`
/// slack (`pace::observe_latency_reports`), and (b) pause pre-tick sleep during
/// CPU-bound spans (`busy < 88%` enters pause, `busy >= 96%` resumes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CpuSleep {
    Auto,
    Always,
    Never,
}

fn parse_cpu_sleep_mode(sleep_env: Option<&str>, auto_override: bool) -> CpuSleep {
    if !parse_sleep_enabled(sleep_env) {
        CpuSleep::Never
    } else if auto_override
        || matches!(
            sleep_env.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("auto")
        )
    {
        CpuSleep::Auto
    } else {
        CpuSleep::Always
    }
}

fn cpu_sleep_auto_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let auto_override = matches!(
            std::env::var("LARP_REFLEX_CPU_SLEEP_AUTO")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "on" | "true" | "yes")
        );
        let sleep_env = std::env::var("LARP_REFLEX_SLEEP").ok();
        let on = parse_cpu_sleep_mode(sleep_env.as_deref(), auto_override) == CpuSleep::Auto;
        if on {
            tracing::info!(
                "Reflex: adaptive CpuSleep::Auto enabled (LARP_REFLEX_SLEEP=auto / LARP_REFLEX_CPU_SLEEP_AUTO=1)"
            );
        }
        on
    })
}

fn parse_cpu_sleep_policy(auto_env: bool, sleep_env_on: bool) -> CpuSleep {
    if !sleep_env_on {
        CpuSleep::Never
    } else if auto_env {
        CpuSleep::Auto
    } else {
        CpuSleep::Always
    }
}

const fn should_sleep_cpu(policy: CpuSleep, cpu_bound: bool, held: bool) -> bool {
    held || match policy {
        CpuSleep::Auto => !cpu_bound,
        CpuSleep::Always => true,
        CpuSleep::Never => false,
    }
}

const CPU_SLEEP_BUSY_ENTER_PCT: f64 = 88.0;
const CPU_SLEEP_BUSY_EXIT_PCT: f64 = 96.0;
const CPU_SLEEP_WAIT_US_LOW: u64 = 500;
const CPU_SLEEP_WAIT_US_HIGH: u64 = 2_000;
/// Adaptive `CpuSleep::Auto` hysteresis matching `20-tequila cpubound.rs:50-165`:
/// calm streak starts at `32`, doubles up to `128` on short (`<240` frame) GPU returns,
/// and halves back toward `32` after `128` calm surplus frames.
const CPU_SLEEP_EACH: usize = 4;
const CPU_SLEEP_SHARED: usize = 16;
const CPU_SLEEP_LATE: u64 = 32;
const CPU_SLEEP_CALM: u32 = 32;
const CPU_SLEEP_CALM_MOST: u32 = 128;
const CPU_SLEEP_SHORT: u32 = 240;
const CPU_SLEEP_BUSY: u32 = 3 * CPU_SLEEP_EACH as u32 + 1;
const CPU_SLEEP_EASES: u32 = 128;

/// Computes GPU busy % over recent reports while filtering foreign overlay
/// markers (`r.frame > issued`). Foreign work that completed strictly inside
/// `(first.done, last.done]` is still attributed to GPU busy time.
fn gpu_busy_with_foreign_filter(
    reports: &[GpuReport],
    since: u64,
    presented: u64,
    issued: u64,
) -> Option<(u64, u64, usize)> {
    let own: Vec<&GpuReport> = reports
        .iter()
        .filter(|r| r.frame > since && r.frame <= presented)
        .collect();
    let foreign_count = reports.iter().filter(|r| r.frame > issued).count();
    let mixed = foreign_count > 0;
    let mut from = own.len().checked_sub(CPU_SLEEP_EACH)?;
    let timed = |r: &GpuReport| r.timed() && (mixed || r.took_us != 0);
    let follows = |a: &GpuReport, b: &GpuReport| a.frame < b.frame && (!mixed || a.done < b.done);
    if !own[from..].iter().all(|r| timed(r))
        || !own[from..].windows(2).all(|two| follows(two[0], two[1]))
    {
        return None;
    }
    while from > 0
        && own.len() - from < CPU_SLEEP_SHARED + usize::from(mixed)
        && timed(own[from - 1])
        && follows(own[from - 1], own[from])
    {
        from -= 1;
    }
    let (first, last) = (own[from], own[own.len() - 1]);
    let counted = &own[from + usize::from(mixed)..];
    let time = if mixed {
        last.done.saturating_sub(first.done)
    } else {
        counted.iter().map(|r| u64::from(r.took_us)).sum()
    };
    let theirs = reports.iter().filter(|r| {
        r.frame > issued
            && r.timed()
            && r.done > first.done
            && r.done <= last.done
            && !counted.iter().any(|o| o.done == r.done)
    });
    let worked: u64 = counted
        .iter()
        .copied()
        .chain(theirs)
        .map(|r| u64::from(r.worked_us))
        .sum();
    (presented.saturating_sub(last.frame) <= CPU_SLEEP_LATE)
        .then(|| ((worked.saturating_mul(100) / time.max(1)).min(100), last.frame, foreign_count))
}

#[derive(Clone, Copy, Debug)]
struct CpuBoundState {
    paused: bool,
    calm: u32,
    need: u32,
    busy: u32,
    eased: u32,
    without: Option<u32>,
}

impl CpuBoundState {
    const fn new() -> Self {
        Self {
            paused: false,
            calm: 0,
            need: CPU_SLEEP_CALM,
            busy: 0,
            eased: 0,
            without: None,
        }
    }

    fn step_frames(&mut self, gpu_busy_pct: f64, gpu_wait_us: u64, held: bool, frames: u32) -> Option<bool> {
        let mut changed = None;
        for _ in 0..frames.max(1) {
            if let Some(c) = self.step(gpu_busy_pct, gpu_wait_us, held) {
                changed = Some(c);
            }
        }
        changed
    }

    fn step(&mut self, gpu_busy_pct: f64, gpu_wait_us: u64, held: bool) -> Option<bool> {
        if held {
            let changed = self.paused;
            *self = Self::new();
            return changed.then_some(false);
        }
        let gpu_high = gpu_busy_pct >= CPU_SLEEP_BUSY_EXIT_PCT;
        self.busy = if gpu_high { self.busy.saturating_add(1) } else { 0 };
        let Some(without_frames) = self.without else {
            let keeps_card = gpu_busy_pct >= CPU_SLEEP_BUSY_ENTER_PCT;
            let keeps_wait = gpu_wait_us >= CPU_SLEEP_WAIT_US_LOW;
            if !keeps_card && !keeps_wait {
                self.calm = self.calm.saturating_add(1);
                self.eased = self.eased.saturating_add(1);
            } else {
                self.calm = 0;
                if keeps_card {
                    self.eased = self.eased.saturating_sub(1);
                }
            }
            if self.eased >= CPU_SLEEP_EASES {
                self.eased = 0;
                self.need = (self.need / 2).max(CPU_SLEEP_CALM);
            }
            if self.calm >= self.need {
                self.calm = 0;
                self.without = Some(0);
                self.paused = true;
                return Some(true);
            }
            return None;
        };
        let wait_high = gpu_wait_us >= CPU_SLEEP_WAIT_US_HIGH;
        let card_ends = gpu_high && self.busy >= CPU_SLEEP_BUSY;
        if !wait_high && !card_ends {
            let frames = without_frames.saturating_add(1);
            self.without = Some(frames);
            if frames >= CPU_SLEEP_SHORT {
                self.need = CPU_SLEEP_CALM;
            }
            return None;
        }
        if without_frames < CPU_SLEEP_SHORT {
            self.need = (self.need.saturating_mul(2)).min(CPU_SLEEP_CALM_MOST);
            ADAPT_BACKOFF_DOUBLES.fetch_add(1, Relaxed);
        }
        self.eased = 0;
        self.without = None;
        self.paused = false;
        Some(false)
    }
}

static CPU_BOUND_WATCH: Mutex<CpuBoundState> = Mutex::new(CpuBoundState::new());
static CPU_BOUND_PAUSED: AtomicBool = AtomicBool::new(false);

fn cpu_sleep_held() -> bool {
    crate::slfg::live()
        || crate::dlssfg::running().is_some()
        || crate::xefg::reserves_latency()
}

fn observe_cpu_bound_from_latency(stats: &Latency, gpu_reports: &[GpuReport]) {
    if let Some((_, gpu_avg_ms, _)) = stats.gpu.millis()
        && gpu_avg_ms > 0.0
    {
        present_pacer::note_hw_gpu_us((gpu_avg_ms * 1000.0) as u64);
        crate::heapfeed::space::note_gpu_frame_ms(
            gpu_avg_ms,
            crate::hdr::world_drawn_for().is_some(),
        );
    }
    if !cpu_sleep_auto_enabled() {
        return;
    }
    let issued = LAST_ISSUED_FRAME.load(Relaxed);
    let presented = issued.max(stats.frames as u64);
    let filtered_busy = (!gpu_reports.is_empty()).then(|| {
        gpu_busy_with_foreign_filter(gpu_reports, 0, presented, issued)
    }).flatten();
    let gpu_busy_pct = if let Some((pct, _newest, foreign)) = filtered_busy {
        if foreign > 0 {
            let total = FOREIGN_REPORTS_FILTERED.fetch_add(foreign as u64, Relaxed) + foreign as u64;
            if total == foreign as u64 || total.is_multiple_of(256) {
                tracing::info!(
                    reflex_foreign_filtered = total,
                    foreign_in_batch = foreign,
                    gpu_busy_pct = pct,
                    "Reflex: filtered foreign overlay markers from GPU busy estimate (reflex_foreign_filtered)"
                );
            }
        }
        pct as f64
    } else {
        let Some((_, gpu_avg_ms, _)) = stats.gpu.millis() else { return };
        let Some((_, total_avg_ms, _)) = stats.total.millis() else { return };
        if total_avg_ms <= 0.1 {
            return;
        }
        (gpu_avg_ms / total_avg_ms * 100.0).clamp(0.0, 100.0)
    };
    let gpu_wait_us = stats
        .queue
        .millis()
        .map_or(0, |(_, avg_ms, _)| (avg_ms.max(0.0) * 1000.0) as u64);
    let mut watch = CPU_BOUND_WATCH.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(paused) = watch.step_frames(gpu_busy_pct, gpu_wait_us, cpu_sleep_held(), stats.frames as u32) {
        CPU_BOUND_PAUSED.store(paused, Relaxed);
        if paused {
            tracing::info!(
                gpu_busy_pct,
                gpu_wait_us,
                need = watch.need,
                "Reflex: CPU-bound; pre-tick sleep auto-paused (LARP_REFLEX_CPU_SLEEP_AUTO)"
            );
        } else {
            tracing::info!(
                gpu_busy_pct,
                gpu_wait_us,
                need = watch.need,
                adapt_backoff_doubles = ADAPT_BACKOFF_DOUBLES.load(Relaxed),
                "Reflex: GPU-bound; pre-tick sleep resumed with adaptive backoff (LARP_REFLEX_CPU_SLEEP_AUTO)"
            );
        }
    }
}

/// Whether Reflex invokes the driver's pre-tick sleep (`LARP_REFLEX_SLEEP`,
/// default `1` whenever Reflex itself is enabled). Setting `LARP_REFLEX_SLEEP=0`
/// disables native Reflex low-latency mode (outside Streamline FG) rather than
/// leaving `SetSleepMode(low_latency=1)` active without `NvAPI_D3D_Sleep()`,
/// which NVIDIA's driver turns into a 30 FPS `Present()` throttle.
fn sleep_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_sleep_enabled(std::env::var("LARP_REFLEX_SLEEP").ok().as_deref());
        if !on {
            tracing::info!(
                "Reflex: pre-tick CPU sleep disabled via LARP_REFLEX_SLEEP=0 (disabling native low-latency mode to avoid NVIDIA 30 FPS Present throttle)"
            );
        }
        on
    })
}

/// The title's update thread is about to run a game tick: Unified Start-of-Frame
/// 144 Hz Pacing Coordinator (Wave B.2 / Wall V2-12).
/// - When Reflex is active with sleep enabled, Reflex Sleep owns start-of-frame pacing.
/// - Otherwise, wait on the swapchain waitable frame-latency object (when active)
///   and apply `framecap::pace()` here at Frame Start BEFORE the title reads input,
///   never stalling `larp-submit` / `larp-present` at frame end.
pub fn tick_begin() {
    let now_us = reflex_now_us();
    let prev_us = LAST_TICK_US.load(Relaxed);
    let streak = next_tick_streak(TICK_STREAK.load(Relaxed), prev_us, now_us);
    TICK_STREAK.store(streak, Relaxed);
    LAST_TICK_US.store(now_us, Relaxed);
    let armed = ticks_actively_running(streak, now_us, now_us);
    TICKED.store(armed, Relaxed);
    apply_mode();
    let Some(token) = Token::tick(&SUBMITTING) else {
        crate::host::wait_waitable_frame_start();
        if !crate::slfg::live() && !crate::xefg::presents() {
            if crate::frame::cadence_engine::is_two_stage_active() {
                crate::frame::cadence_engine::note_double_sleep_prevented();
            } else {
                crate::framecap::pace(false, true);
            }
        }
        return;
    };
    let frame = token.frame;
    let policy = parse_cpu_sleep_policy(cpu_sleep_auto_enabled(), sleep_enabled());
    let do_sleep = !markers_only()
        && should_sleep_cpu(policy, CPU_BOUND_PAUSED.load(Relaxed), cpu_sleep_held())
        && API.get().is_some_and(Result::is_ok);
    if do_sleep {
        let _zone = larp_tracy::zone!("Reflex: the driver's sleep before the game tick");
        let before = Instant::now();
        let mode = sleep_pace();
        if mode != pace::Pace::Driver {
            pace::sleep(frame, mode);
        } else if policy == CpuSleep::Auto && !cpu_sleep_held() {
            let trim_us = pace::auto_trim_us();
            if trim_us > 0 {
                pace::sleep(frame, pace::Pace::Margin { us: trim_us });
            } else if !driver_sleep(frame) {
                REFUSED.fetch_add(1, Relaxed);
            }
        } else if !driver_sleep(frame) {
            REFUSED.fetch_add(1, Relaxed);
        }
        let slept = before.elapsed().as_micros() as u64;
        crate::hitch::record_extra(crate::hitch::Extra::ReflexSleep, slept, 0);
        SLEEPS.fetch_add(1, Relaxed);
        SLEPT_US.fetch_add(slept, Relaxed);
        LONGEST_US.fetch_max(slept, Relaxed);
    } else {
        crate::host::wait_waitable_frame_start();
        if !crate::slfg::live() && !crate::xefg::presents() {
            if crate::frame::cadence_engine::is_two_stage_active() {
                crate::frame::cadence_engine::note_double_sleep_prevented();
            } else {
                crate::framecap::pace(false, true);
            }
        }
    }
    mark(frame, Kind::SimulationStart);
    if PENDING_PING.swap(false, AcqRel) {
        mark(frame, Kind::PcLatencyPing);
        PINGS.fetch_add(1, Relaxed);
    }
}

/// The game tick [`tick_begin`] opened has returned.
pub fn tick_end() {
    apply_mode();
    let frame = std::mem::take(&mut submitting().tick);
    if frame != 0 {
        mark(frame, Kind::SimulationEnd);
    }
}

/// The update thread flips the frame heaps: the tick it is in has a frame
/// for the render thread. Outside a tick (the title's start and end) and at
/// a tick's second flip, nothing.
pub fn frame_built() {
    let mut frames = submitting();
    let frame = frames.tick;
    if frame == 0 || frames.flipped == frame {
        return;
    }
    frames.flipped = frame;
    if std::mem::replace(&mut frames.built, frame) != 0 {
        NOT_BEGUN.fetch_add(1, Relaxed);
    }
}

/// The render thread posts a frame's token item, with the token the frame's
/// record has: 0 for a new frame, whose item the submit thread runs as the
/// origin event. A record that has its token is shown again with no origin
/// event; its present takes a number of its own.
pub fn frame_posted(token: u64) {
    let mut submitting = submitting();
    let built = std::mem::take(&mut submitting.built);
    if token != 0 {
        NOT_BEGUN.fetch_add(u64::from(built != 0), Relaxed);
        return;
    }
    if !submitting.active {
        return;
    }
    let frame = if built != 0 { (built, true) } else { (submitting.number(), false) };
    submitting.posted.push_back(frame);
    while submitting.posted.len() > POSTED {
        submitting.posted.pop_front();
        NOT_RUN.fetch_add(1, Relaxed);
    }
}

/// The title's submit thread begins a frame at the origin event: the oldest
/// posted one, or with none posted one of its own.
pub(crate) fn submit_begin() {
    apply_mode();
    pace::frame_begins();
    let frame = submitting().begin_submission();
    if frame != 0 {
        if pace::submit_owed(frame) {
            let mut frames = submitting();
            if frames.unstarted == frame {
                frames.unstarted = 0;
            }
        } else {
            start_submission(&SUBMITTING, &mark);
        }
    }
}

/// Serialized `SubmitStart` delivery for the current unstarted frame; competing
/// submitters wait until the active `SubmitStart` callback returns (`02-larpcity ed482da1`).
#[allow(dead_code)]
pub(crate) fn submit_started() {
    start_submission(&SUBMITTING, &mark);
}

fn start_submission(state: &State, marker: &dyn Fn(u64, Kind)) {
    let frame = {
        let mut frames = state.lock();
        let wait_starting = frames.starting;
        let observed = frames.unstarted;
        loop {
            if frames.starting != 0
                && (frames.starting == wait_starting
                    || (observed != 0 && (frames.starting == observed || frames.unstarted == observed)))
            {
                frames = state.wait_start(frames);
                continue;
            }
            if observed != 0 && frames.unstarted == observed {
                frames.unstarted = 0;
                frames.starting = observed;
                break observed;
            }
            break 0;
        }
    };
    if frame != 0 {
        let _finish = FinishStart { state, frame };
        marker(frame, Kind::SubmitStart);
    }
}

impl Submitting {
    fn begin_submission(&mut self) -> u64 {
        if !self.active {
            return 0;
        }
        let mut chosen = None;
        while let Some(frame) = self.posted.pop_front() {
            if frame.0 != 0 && frame.0 <= self.last_presented {
                NOT_RUN.fetch_add(1, Relaxed);
                continue;
            }
            chosen = Some(frame);
            break;
        }
        let frame = chosen.unwrap_or_else(|| (self.number(), false));
        self.current = Some(frame);
        self.unstarted = frame.0;
        frame.0
    }

    fn number(&mut self) -> u64 {
        self.last = self.last.max(self.last_presented) + 1;
        self.last
    }

    fn reset(&mut self) -> Option<u64> {
        if self.users != 0 {
            return None;
        }
        // Never reuse a number, including after a refused mode change.
        ACTIVE_ATOMIC.store(false, Relaxed);
        let last = self.last.max(self.last_presented);
        *self = Self {
            last,
            last_presented: self.last_presented,
            #[cfg(test)]
            waiters: self.waiters,
            ..Self::default()
        };
        Some(self.last)
    }

    fn take_frame(&mut self) -> Frame {
        if !self.active {
            return (0, false);
        }
        let frame = match self.current.take() {
            Some(f) if f.0 > self.last_presented => f,
            _ => (self.number(), false),
        };
        self.presenting = frame.0;
        self.last_presented = frame.0;
        frame
    }
}

/// The title frame reserved for composition, Streamline tags and one DXGI call (`#6864`).
pub(crate) struct Presentation<'a> {
    frame: u64,
    token: Option<Token<'a>>,
    state: &'a State,
    marker: &'a (dyn Fn(u64, Kind) + Sync),
    submitted: bool,
}

impl<'a> Presentation<'a> {
    fn begin(state: &'a State, marker: &'a (dyn Fn(u64, Kind) + Sync)) -> Self {
        let (frame, ticked) = state.lock().take_frame();
        if frame != 0 {
            if ticked { &OF_A_TICK } else { &OF_THEIR_OWN }.fetch_add(1, Relaxed);
        }
        Self { frame, token: None, state, marker, submitted: false }
    }

    pub(crate) fn id(&self) -> u64 {
        if self.frame != 0 && self.state.lock().presenting == self.frame {
            self.frame
        } else {
            0
        }
    }

    /// Pins the mode from Streamline tagging through PresentEnd. A reset
    /// before tagging leaves both the tags and the markers without a token.
    pub(crate) fn pin(&mut self) -> u64 {
        if self.token.is_none() && self.frame != 0 {
            self.token = Token::acquire(self.state, |frames| {
                if frames.presenting == self.frame { self.frame } else { 0 }
            });
        }
        self.token.as_ref().map_or(0, |token| token.frame)
    }

    fn ensure_started(&self) -> bool {
        if self.frame == 0 {
            return false;
        }
        let claimed = {
            let mut state = self.state.lock();
            let wait_starting = state.starting;
            loop {
                if state.presenting != self.frame {
                    return false;
                }
                if state.starting != 0
                    && (state.starting == wait_starting
                        || state.starting == self.frame
                        || state.unstarted == self.frame)
                {
                    state = self.state.wait_start(state);
                    continue;
                }
                if state.unstarted == self.frame {
                    state.unstarted = 0;
                    state.starting = self.frame;
                    break true;
                }
                break false;
            }
        };
        if claimed {
            let finish = FinishStart { state: self.state, frame: self.frame };
            (self.marker)(self.frame, Kind::SubmitStart);
            return finish.finish_presenting();
        }
        true
    }

    /// Marks the frame's submission start before its own GPU work executes,
    /// waiting for any competing submitter's in-flight `SubmitStart` first.
    #[allow(dead_code)]
    pub(crate) fn start(&self) {
        let _ = self.ensure_started();
    }

    /// Ends submission after the last composition list has been sent.
    pub(crate) fn submitted(&mut self) {
        if !self.submitted && self.ensure_started() {
            pace::pay_submit(Some(self.frame));
            (self.marker)(self.frame, Kind::SubmitEnd);
        }
        self.submitted = true;
    }

    /// Brackets only the swap chain call, even on a failed HRESULT.
    pub(crate) fn present<R>(&mut self, call: impl FnOnce() -> R) -> R {
        if self.pin() == 0 {
            self.clear();
            return call();
        }
        if PENDING_PING.swap(false, AcqRel) {
            (self.marker)(self.frame, Kind::PcLatencyPing);
            PINGS.fetch_add(1, Relaxed);
        }
        (self.marker)(self.frame, Kind::PresentStart);
        let result = call();
        (self.marker)(self.frame, Kind::PresentEnd);
        self.clear();
        if API.get().is_some_and(Result::is_ok) {
            poll_latency_if_due(crate::host::now_us());
        }
        result
    }

    fn clear(&mut self) {
        if self.frame != 0 {
            let mut state = self.state.lock();
            if state.presenting == self.frame {
                state.presenting = 0;
            }
            if state.unstarted == self.frame {
                state.unstarted = 0;
            }
            self.frame = 0;
        }
        self.token = None;
    }
}

impl Drop for Presentation<'_> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Reserves the submit thread's frame without ending its submission.
pub(crate) fn presentation() -> Presentation<'static> {
    apply_mode();
    Presentation::begin(&SUBMITTING, &mark)
}

/// Mark a final list only after its signal succeeds, before registering the fence wait.
pub(crate) fn before_fence<T, E>(
    signal: Result<T, E>,
    reflex: Option<&mut Presentation<'_>>,
    register: impl FnOnce(T) -> Result<(), E>,
) -> Result<(), E> {
    let value = signal?;
    if let Some(frame) = reflex {
        frame.submitted();
    }
    register(value)
}

/// Catch-up and paced pictures have no frame of their own to mark.
pub(crate) fn present<R>(frame: Option<&mut Presentation<'_>>, call: impl FnOnce() -> R) -> R {
    match frame {
        Some(frame) => frame.present(call),
        None => call(),
    }
}

#[derive(Default)]
struct LatencyStage {
    count: usize,
    sum_us: u128,
    max_us: u64,
}

impl LatencyStage {
    fn add(&mut self, [start, end]: [u64; 2]) -> bool {
        // Reject zero and `u64::MAX` device-loss / sentinel timestamps (`V7-A2`).
        if !pace::ts_valid(start) || !pace::ts_valid(end) || end <= start {
            return false;
        }
        let us = end - start;
        self.count += 1;
        self.sum_us += u128::from(us);
        self.max_us = self.max_us.max(us);
        true
    }

    fn millis(&self) -> Option<(usize, f64, f64)> {
        (self.count != 0).then(|| (self.count, self.sum_us as f64 / self.count as f64 / 1e3, self.max_us as f64 / 1e3))
    }
}

#[derive(Default)]
struct Latency {
    frames: usize,
    sim: LatencyStage,
    submit: LatencyStage,
    driver_present: LatencyStage,
    queue: LatencyStage,
    gpu: LatencyStage,
    total: LatencyStage,
}

fn aggregate_latency(reports: &mut [FrameTiming], last_frame_id: &mut u64) -> Option<Latency> {
    reports.sort_unstable_by_key(|r| r.frame_id);
    let mut stats = Latency::default();
    for r in reports {
        if r.frame_id <= *last_frame_id {
            continue;
        }
        let mut valid = stats.sim.add(r.sim);
        valid |= stats.submit.add(r.submit);
        valid |= stats.driver_present.add(r.driver) || stats.driver_present.add(r.present);
        valid |= stats.queue.add(r.os_queue);
        valid |= stats.gpu.add(r.gpu);
        valid |= stats.total.add([r.input, r.gpu[1]]);
        if valid {
            stats.frames += 1;
            *last_frame_id = r.frame_id;
        }
    }
    (stats.frames != 0).then_some(stats)
}

impl std::fmt::Display for Latency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "frames={}", self.frames)?;
        for (name, stage) in [
            ("sim", &self.sim),
            ("submit", &self.submit),
            ("driver_present", &self.driver_present),
            ("queue", &self.queue),
            ("gpu", &self.gpu),
            ("total", &self.total),
        ] {
            if let Some((count, avg, max)) = stage.millis() {
                write!(f, ", {name} n={count} avg={avg:.2} ms max={max:.2} ms")?;
            }
        }
        Ok(())
    }
}

fn latency_reports(api: &Api) -> Option<(crate::overlay::perf::LatencySource, Vec<FrameTiming>, Vec<GpuReport>)> {
    if api.streamline {
        let reports = if crate::skodar::reflex_ready() {
            crate::skodar::reflex_latency_reports()
        } else {
            crate::slfg::reflex_latency_reports()
        }?;
        return Some((crate::overlay::perf::LatencySource::Streamline, reports, Vec::new()));
    }
    static BUFFER: LazyLock<Mutex<Box<NvLatencyResult>>> = LazyLock::new(|| Mutex::new(NvLatencyResult::new()));
    let get = api.get_latency?;
    let (reports, gpu) = BUFFER.try_lock().ok()?.reports_with_gpu(|result| {
        // SAFETY: host device and exclusive `NvLatencyResult` buffer live across the synchronous call.
        unsafe { get(api.device as *mut c_void, result) }
    })?;
    Some((crate::overlay::perf::LatencySource::Reflex, reports, gpu))
}

fn latency_since_line() -> Option<(crate::overlay::perf::LatencySource, Latency, Vec<GpuReport>)> {
    static LAST: Mutex<u64> = Mutex::new(0);
    let (source, mut reports, gpu) = latency_reports(API.get()?.as_ref().ok()?)?;
    if cpu_sleep_auto_enabled() {
        let device_lost = crate::host::lost()
            || crate::host::graphics_fence_look()
                .is_some_and(|(done, _)| !pace::fence_completed_valid(done));
        let _ = pace::observe_latency_reports(&reports, device_lost);
    }
    let stats = aggregate_latency(&mut reports, &mut LAST.lock().unwrap_or_else(PoisonError::into_inner))?;
    Some((source, stats, gpu))
}

const LATENCY_POLL_INTERVAL_US: u64 = 250_000;
static LAST_LATENCY_POLL_US: AtomicU64 = AtomicU64::new(0);

#[inline]
fn latency_poll_due(now_us: u64, last_us: u64, interval_us: u64) -> bool {
    last_us == 0 || now_us.saturating_sub(last_us) >= interval_us
}

fn poll_and_record_latency() -> Option<(crate::overlay::perf::LatencySource, Latency)> {
    let (source, stats, gpu) = latency_since_line()?;
    observe_cpu_bound_from_latency(&stats, &gpu);
    let total_ms = stats
        .total
        .millis()
        .or_else(|| stats.gpu.millis())
        .map_or(0.0, |(_, avg, _)| avg as f32);
    let os_queue_ms = stats.queue.millis().map_or(0.0, |(_, avg, _)| avg as f32);
    crate::overlay::perf::record_latency(source, total_ms, os_queue_ms);
    Some((source, stats))
}

fn parse_latency_poll_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn latency_poll_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_latency_poll_enabled(std::env::var("LARP_REFLEX_POLL").ok().as_deref()))
}

/// Polls `NvAPI_D3D_GetLatency` at 4 Hz even when `RUST_LOG` is `INFO` (Release),
/// keeping `CpuSleep::Auto`, `observe_cpu_bound_from_latency`, `present_pacer`,
/// and the F9 latency readout live outside `host.rs`'s `debug_on` log gate
/// (`LARP_REFLEX_POLL=0` disables).
fn poll_latency_if_due(now_us: u64) {
    if !latency_poll_enabled() {
        return;
    }
    let last = LAST_LATENCY_POLL_US.load(Relaxed);
    if !latency_poll_due(now_us, last, LATENCY_POLL_INTERVAL_US) {
        return;
    }
    if LAST_LATENCY_POLL_US
        .compare_exchange(last, now_us.max(1), AcqRel, Relaxed)
        .is_err()
    {
        return;
    }
    if !submitting().active {
        return;
    }
    if poll_and_record_latency().is_some() && cpu_sleep_auto_enabled() {
        let trim_us = pace::auto_trim_us();
        if trim_us > 0 {
            static SAID_TRIM: AtomicBool = AtomicBool::new(false);
            if !SAID_TRIM.swap(true, Relaxed) {
                tracing::info!(
                    auto_trim_us = trim_us,
                    "Reflex CpuSleep::Auto: live slack trim engaged (Release poll active)"
                );
            }
        }
    }
}

/// The log's line of what was counted since the last, while the mode is on.
pub(crate) fn line() {
    present_pacer::line();
    if !submitting().active {
        return;
    }
    if let Some((_, stats)) = poll_and_record_latency() {
        tracing::info!("  Reflex latency: {stats}");
    }
    let sleeps = SLEEPS.swap(0, Relaxed);
    let slept = SLEPT_US.swap(0, Relaxed);
    tracing::debug!(
        "Reflex since the last line: {} sleeps before a game tick, {:.1} ms on average, the longest {:.1} ms; presents with a tick's frame number {} and with one of their own {}; built frames the render thread did not begin {} and posted ones the submit thread did not {}; calls refused {}",
        sleeps,
        slept as f64 / 1e3 / sleeps.max(1) as f64,
        LONGEST_US.swap(0, Relaxed) as f64 / 1e3,
        OF_A_TICK.swap(0, Relaxed),
        OF_THEIR_OWN.swap(0, Relaxed),
        NOT_BEGUN.swap(0, Relaxed),
        NOT_RUN.swap(0, Relaxed),
        REFUSED.swap(0, Relaxed),
    );
    pace::line();
    crate::frame::cadence_engine::line();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    #[test]
    fn latency_poll_interval_fires_at_start_and_after_quarter_second() {
        assert!(latency_poll_due(0, 0, LATENCY_POLL_INTERVAL_US));
        assert!(latency_poll_due(10, 0, LATENCY_POLL_INTERVAL_US));
        assert!(!latency_poll_due(100_000, 1, LATENCY_POLL_INTERVAL_US));
        assert!(!latency_poll_due(250_000, 1, LATENCY_POLL_INTERVAL_US));
        assert!(latency_poll_due(250_001, 1, LATENCY_POLL_INTERVAL_US));
        assert!(!latency_poll_due(50, 100, LATENCY_POLL_INTERVAL_US));
        assert!(parse_latency_poll_enabled(None) && parse_latency_poll_enabled(Some("")) && parse_latency_poll_enabled(Some("1")));
        assert!(!parse_latency_poll_enabled(Some("0")) && !parse_latency_poll_enabled(Some("off")) && !parse_latency_poll_enabled(Some("FALSE")));
    }

    #[test]
    fn reflex_default_mode_on_native_nvidia_and_honors_env_and_guards() {
        // Unset / auto / default on native Windows NVIDIA outside infgpu -> Mode::On.
        assert_eq!(parse_default_mode(None, true, false, false), Mode::On);
        assert_eq!(parse_default_mode(Some(""), true, false, false), Mode::On);
        assert_eq!(parse_default_mode(Some("auto"), true, false, false), Mode::On);
        assert_eq!(parse_default_mode(Some(" DEFAULT "), true, false, false), Mode::On);
        // Non-NVIDIA, Wine, or infgpu -> Mode::Off by default.
        assert_eq!(parse_default_mode(None, false, false, false), Mode::Off);
        assert_eq!(parse_default_mode(None, true, true, false), Mode::Off);
        assert_eq!(parse_default_mode(None, true, false, true), Mode::Off);
        // Explicit env overrides win cleanly (incl. benchmark `LARP_REFLEX=off`).
        assert_eq!(parse_default_mode(Some("off"), true, false, false), Mode::Off);
        assert_eq!(parse_default_mode(Some("0"), true, false, false), Mode::Off);
        assert_eq!(parse_default_mode(Some("FALSE"), true, false, false), Mode::Off);
        assert_eq!(parse_default_mode(Some("on"), false, false, false), Mode::On);
        assert_eq!(parse_default_mode(Some("1"), true, true, false), Mode::On);
        assert_eq!(parse_default_mode(Some("boost"), true, false, false), Mode::Boost);
        assert_eq!(parse_default_mode(Some(" 2 "), false, false, false), Mode::Boost);
        assert_eq!(parse_default_mode(Some("unknown"), true, false, false), Mode::Off);

        // Boot-tick guard (`TICKED == false`) must keep `wanted_now()` Off even when
        // `WANTED` is `Mode::On` or `AUTO`, and live `set()` / `set_optional()` toggles cleanly.
        let prev_wanted = WANTED.load(Relaxed);
        let prev_ticked = TICKED.load(Relaxed);
        TICKED.store(false, Relaxed);
        set(Mode::On);
        assert_eq!(wanted_now(), Mode::Off as u8);
        set_optional(None);
        assert_eq!(WANTED.load(Relaxed), AUTO);
        assert_eq!(wanted_now(), Mode::Off as u8);
        set(Mode::Boost);
        assert_eq!(WANTED.load(Relaxed), Mode::Boost as u8);
        set(Mode::Off);
        assert_eq!(WANTED.load(Relaxed), Mode::Off as u8);
        TICKED.store(prev_ticked, Relaxed);
        WANTED.store(prev_wanted, Relaxed);
    }

    #[test]
    fn tick_streak_requires_eight_recent_ticks_and_disarms_when_stale() {
        // (a) One-shot boot tick stays Off (streak = 1 < 8).
        let t0 = 1_000_000;
        let s1 = next_tick_streak(0, 0, t0);
        assert_eq!(s1, 1);
        assert!(!ticks_actively_running(s1, t0, t0));
        assert!(!ticks_actively_running(TICK_STREAK_TO_ARM, 0, t0));

        // (b) 8 consecutive ticks within <= 250 ms arm Reflex.
        let mut streak = s1;
        let mut last = t0;
        for step in 2..=TICK_STREAK_TO_ARM {
            let now = last + 16_667;
            streak = next_tick_streak(streak, last, now);
            last = now;
            assert_eq!(streak, step);
            let expected = step >= TICK_STREAK_TO_ARM;
            assert_eq!(ticks_actively_running(streak, last, now), expected);
        }
        assert!(ticks_actively_running(streak, last, last + TICK_STALE_US));
        let ticked = AtomicBool::new(true);
        assert!(ticks_live_at(&ticked, streak, last, last + TICK_STALE_US));
        assert!(ticked.load(Relaxed));

        // (c) > 250 ms gap auto-disarms and resets the next streak to 1.
        let stale_now = last + TICK_STALE_US + 1;
        assert!(!ticks_actively_running(streak, last, stale_now));
        assert!(!ticks_live_at(&ticked, streak, last, stale_now));
        assert!(!ticked.load(Relaxed));
        assert_eq!(next_tick_streak(streak, last, stale_now), 1);
        assert_eq!(next_tick_streak(u32::MAX, last, last + 1000), u32::MAX);
    }

    #[test]
    fn reflex_is_promoted_on_while_dlss_frame_generation_runs() {
        assert_eq!(promoted(Mode::Off as u8, true), Mode::On as u8);
        assert_eq!(promoted(Mode::Off as u8, false), Mode::Off as u8);
        assert_eq!(promoted(Mode::Boost as u8, true), Mode::Boost as u8);
        assert_eq!(promoted(Mode::On as u8, false), Mode::On as u8);
    }

    #[test]
    fn reflex_sleep_defaults_on_and_honors_disable_values() {
        assert!(parse_sleep_enabled(None));
        assert!(parse_sleep_enabled(Some("")));
        assert!(parse_sleep_enabled(Some("1")));
        assert!(parse_sleep_enabled(Some("true")));
        assert!(parse_sleep_enabled(Some(" ON ")));
        assert!(parse_sleep_enabled(Some("yes")));
        assert!(!parse_sleep_enabled(Some("0")));
        assert!(!parse_sleep_enabled(Some("off")));
        assert!(!parse_sleep_enabled(Some("FALSE")));
        assert!(!parse_sleep_enabled(Some(" no ")));
    }

    #[test]
    fn min_queue_time_flag_encodes_into_sleep_mode_and_clears_when_off_or_markers_only() {
        assert!(!parse_min_queue_time(None));
        assert!(!parse_min_queue_time(Some("0")));
        assert!(!parse_min_queue_time(Some("off")));
        assert!(parse_min_queue_time(Some("1")));
        assert!(parse_min_queue_time(Some(" ON ")));
        assert!(parse_min_queue_time(Some("true")));
        assert!(parse_min_queue_time(Some("yes")));

        let on = build_sleep_mode(true, false, false, 0, true);
        assert_eq!(on.version, version::<SleepMode>());
        assert_eq!(on.low_latency, 1);
        assert_eq!(on.boost, 0);
        assert_eq!(on.use_markers, 1);
        assert_eq!(on.use_min_queue_time, 1);

        let boost = build_sleep_mode(true, true, false, 6944, true);
        assert_eq!(boost.boost, 1);
        assert_eq!(boost.minimum_interval_us, 6944);
        assert_eq!(boost.use_min_queue_time, 1);

        let default_off = build_sleep_mode(true, false, false, 0, false);
        assert_eq!(default_off.use_min_queue_time, 0);

        let markers = build_sleep_mode(true, true, true, 0, true);
        assert_eq!(markers.low_latency, 0);
        assert_eq!(markers.boost, 0);
        assert_eq!(markers.use_min_queue_time, 0);

        let off = build_sleep_mode(false, false, false, 0, true);
        assert_eq!(off.low_latency, 0);
        assert_eq!(off.use_min_queue_time, 0);
    }

    #[test]
    fn cpu_sleep_auto_hysteresis_and_fg_hold() {
        use super::{
            CpuBoundState, CpuSleep, parse_cpu_sleep_mode, parse_cpu_sleep_policy, should_sleep_cpu,
        };
        assert_eq!(parse_cpu_sleep_mode(None, false), CpuSleep::Always);
        assert_eq!(parse_cpu_sleep_mode(Some("auto"), false), CpuSleep::Auto);
        assert_eq!(parse_cpu_sleep_mode(Some(" AUTO "), false), CpuSleep::Auto);
        assert_eq!(parse_cpu_sleep_mode(Some("1"), true), CpuSleep::Auto);
        assert_eq!(parse_cpu_sleep_mode(Some("0"), true), CpuSleep::Never);
        assert_eq!(parse_cpu_sleep_mode(Some("off"), true), CpuSleep::Never);
        assert_eq!(parse_cpu_sleep_policy(false, true), CpuSleep::Always);
        assert_eq!(parse_cpu_sleep_policy(true, true), CpuSleep::Auto);
        assert_eq!(parse_cpu_sleep_policy(true, false), CpuSleep::Never);
        assert!(!should_sleep_cpu(CpuSleep::Auto, true, false));
        assert!(should_sleep_cpu(CpuSleep::Auto, true, true));
        assert!(should_sleep_cpu(CpuSleep::Auto, false, false));

        let mut st = CpuBoundState::new();
        for _ in 0..super::CPU_SLEEP_CALM - 1 {
            assert_eq!(st.step(70.0, 100, false), None);
        }
        assert_eq!(st.step(70.0, 100, false), Some(true));
        // Mid-band stays paused (hysteresis).
        assert_eq!(st.step(92.0, 800, false), None);
        // High GPU busy resumes only after CPU_SLEEP_BUSY consecutive readings (adaptive backoff).
        assert_eq!(st.step(97.0, 200, false), None);
        assert_eq!(st.step(97.0, 200, false), None);
        assert_eq!(st.step(92.0, 800, false), None); // resets streak
        for _ in 0..super::CPU_SLEEP_BUSY - 1 {
            assert_eq!(st.step(97.0, 200, false), None);
        }
        assert_eq!(st.step(97.0, 200, false), Some(false));
        // FG hold clears pause immediately.
        st.paused = true;
        assert_eq!(st.step(50.0, 50, true), Some(false));
    }

    #[test]
    fn reflex_markers_bracket_present_after_submission_with_one_fg_token() {
        let state = State::new(Submitting {
            active: true,
            last: 42,
            posted: VecDeque::from([(41, true), (42, false)]),
            ..Default::default()
        });
        assert_eq!(state.lock().begin_submission(), 41);
        let events = StdMutex::new(Vec::new());
        let mark = |frame, kind| events.lock().unwrap().push((frame, kind));
        let mut present = Presentation::begin(&state, &mark);
        assert!(events.lock().unwrap().is_empty());
        present.submitted();
        assert_eq!(*events.lock().unwrap(), [(41, Kind::SubmitStart), (41, Kind::SubmitEnd)]);
        assert_eq!(present.pin(), 41);
        let result = present.present(|| {
            assert_eq!(
                *events.lock().unwrap(),
                [(41, Kind::SubmitStart), (41, Kind::SubmitEnd), (41, Kind::PresentStart)]
            );
            assert_eq!(state.lock().presenting, 41);
            -1
        });
        assert_eq!(result, -1);
        assert_eq!(present.id(), 0);
        assert_eq!(
            *events.lock().unwrap(),
            [
                (41, Kind::SubmitStart),
                (41, Kind::SubmitEnd),
                (41, Kind::PresentStart),
                (41, Kind::PresentEnd),
            ]
        );
        assert_eq!(state.lock().begin_submission(), 42);
    }

    #[test]
    fn reflex_mode_reset_respects_pinned_tokens_and_invalidates_stale_frames() {
        let state = State::new(Submitting {
            active: true,
            last: 61,
            current: Some((61, true)),
            ..Default::default()
        });
        let events = StdMutex::new(Vec::new());
        let mark = |frame, kind| events.lock().unwrap().push((frame, kind));
        let mut present = Presentation::begin(&state, &mark);
        present.submitted();
        let sleep = Token::tick(&state).expect("active tick");
        assert_eq!(state.reset(), None);
        assert_eq!(sleep.frame, 62);
        let tag = present.pin();
        drop(sleep);
        assert_eq!(state.reset(), None);
        assert_eq!(tag, 61);
        present.present(|| assert_eq!(state.reset(), None));
        assert_eq!(
            *events.lock().unwrap(),
            [(61, Kind::SubmitEnd), (61, Kind::PresentStart), (61, Kind::PresentEnd)]
        );
        let mut stale = Presentation::begin(&state, &mark);
        assert_eq!(state.reset(), Some(63));
        assert_eq!(state.lock().last_presented, 63);
        assert_eq!(stale.pin(), 0);
        assert_eq!(stale.present(|| 17), 17);
        assert_eq!(events.lock().unwrap().len(), 3);
    }

    #[test]
    fn reflex_submit_end_precedes_fence_wait_only_on_success() {
        let state = State::new(Submitting { active: true, ..Default::default() });
        let events = StdMutex::new(Vec::new());
        let mark = |frame, kind| events.lock().unwrap().push((frame, kind));
        let mut present = Presentation::begin(&state, &mark);
        assert_eq!(before_fence(Err("signal"), Some(&mut present), |()| panic!("no wait")), Err("signal"));
        assert!(events.lock().unwrap().is_empty());
        before_fence(Ok::<_, ()>(19), Some(&mut present), |value| {
            assert_eq!(value, 19);
            assert_eq!(*events.lock().unwrap(), [(1, Kind::SubmitEnd)]);
            Ok(())
        })
        .unwrap();
        present.present(|| ());
        assert_eq!(
            *events.lock().unwrap(),
            [(1, Kind::SubmitEnd), (1, Kind::PresentStart), (1, Kind::PresentEnd)]
        );
    }

    #[test]
    fn reflex_present_ids_stay_monotonic_and_clear_abandoned_unstarted() {
        fn assert_send<T: Send>() {}
        assert_send::<Presentation<'static>>();

        let state = State::new(Submitting {
            active: true,
            last: 12,
            last_presented: 12,
            posted: VecDeque::from([(11, true), (12, true), (15, true)]),
            ..Default::default()
        });
        assert_eq!(state.lock().begin_submission(), 15);
        assert_eq!(state.lock().unstarted, 15);
        let events = StdMutex::new(Vec::new());
        let mark = |frame, kind| events.lock().unwrap().push((frame, kind));
        let mut p15 = Presentation::begin(&state, &mark);
        assert_eq!(p15.id(), 15);
        state.lock().unstarted = 15;
        p15.clear();
        assert_eq!(state.lock().unstarted, 0);

        state.lock().current = Some((14, true));
        let p_fresh = Presentation::begin(&state, &mark);
        assert_eq!(p_fresh.id(), 16);
        assert_eq!(state.lock().last_presented, 16);
        drop(p_fresh);

        state.lock().posted.push_back((17, true));
        assert_eq!(state.lock().begin_submission(), 17);
        start_submission(&state, &mark);
        start_submission(&state, &mark);
        assert_eq!(*events.lock().unwrap(), [(17, Kind::SubmitStart)]);
    }

    #[test]
    fn reflex_latency_aggregation_counts_valid_intervals_and_advances_cursor() {
        let mut r = FrameTiming {
            frame_id: 10,
            input: 1_000,
            sim: [1_000, 2_000],
            submit: [2_000, 4_000],
            present: [4_000, 5_000],
            driver: [4_000, 7_000],
            os_queue: [7_000, 9_500],
            gpu: [9_500, 14_000],
        };
        let mut last = 9;
        let stats = aggregate_latency(std::slice::from_mut(&mut r), &mut last).unwrap();
        assert_eq!(last, 10);
        assert_eq!(stats.frames, 1);
        assert_eq!(stats.sim.millis(), Some((1, 1.0, 1.0)));
        assert_eq!(stats.queue.millis(), Some((1, 2.5, 2.5)));
        assert_eq!(stats.total.millis(), Some((1, 13.0, 13.0)));
        // Repeated frame id does not double-count.
        assert!(aggregate_latency(std::slice::from_mut(&mut r), &mut last).is_none());
        // `u64::MAX` device-loss sentinel timestamps must be rejected (`V7-A2`).
        let mut bogus = FrameTiming {
            frame_id: 11,
            input: 1_000,
            sim: [1_000, u64::MAX],
            submit: [u64::MAX, 4_000],
            present: [4_000, u64::MAX],
            driver: [0, 5_000],
            os_queue: [5_000, u64::MAX],
            gpu: [10_000, u64::MAX],
        };
        assert!(aggregate_latency(std::slice::from_mut(&mut bogus), &mut last).is_none());
        assert_eq!(last, 10);
    }

    #[test]
    fn handle_window_message_latches_only_matching_ping() {
        pclstats::set_ping_message(0xC123);
        PENDING_PING.store(false, Relaxed);
        assert!(!handle_window_message(0));
        assert!(!handle_window_message(0xC124));
        assert!(!PENDING_PING.load(Relaxed));
        assert!(handle_window_message(0xC123));
        assert!(PENDING_PING.swap(false, Relaxed));
    }

    #[test]
    fn should_sl_sleep_skips_only_while_unlocked_dlss_fg_runs_in_auto_mode() {
        // Native RTX 40/50 DLSS-G (unlocker = false): sleep always runs in Auto mode.
        assert!(should_sl_sleep(SlSleep::Auto, false, false, false));
        assert!(should_sl_sleep(SlSleep::Auto, true, false, false));
        // Unlocker active + DLSS-G running: sleep skipped unless a frame limit is active.
        assert!(should_sl_sleep(SlSleep::Auto, false, true, false));
        assert!(!should_sl_sleep(SlSleep::Auto, true, true, false));
        assert!(should_sl_sleep(SlSleep::Auto, true, true, true));
        // Explicit overrides.
        assert!(should_sl_sleep(SlSleep::Always, false, false, false));
        assert!(should_sl_sleep(SlSleep::Always, true, true, false));
        assert!(!should_sl_sleep(SlSleep::Off, false, false, false));
        assert!(!should_sl_sleep(SlSleep::Off, true, false, true));
    }

    #[test]
    fn parse_sl_sleep_honors_overrides_and_defaults_to_auto() {
        assert_eq!(parse_sl_sleep(None), SlSleep::Auto);
        assert_eq!(parse_sl_sleep(Some("")), SlSleep::Auto);
        assert_eq!(parse_sl_sleep(Some("auto")), SlSleep::Auto);
        assert_eq!(parse_sl_sleep(Some("1")), SlSleep::Always);
        assert_eq!(parse_sl_sleep(Some(" ON ")), SlSleep::Always);
        assert_eq!(parse_sl_sleep(Some("0")), SlSleep::Off);
        assert_eq!(parse_sl_sleep(Some("false")), SlSleep::Off);
    }

    #[test]
    fn markers_only_is_distinct_from_sleep_pace_and_clears_native_low_latency() {
        assert!(!parse_markers_only(None));
        assert!(!parse_markers_only(Some("0")));
        assert!(!parse_markers_only(Some("margin:1")));
        assert!(!parse_markers_only(Some("adapt:4")));
        assert!(parse_markers_only(Some("1")));
        assert!(parse_markers_only(Some(" ON ")));
        assert!(parse_markers_only(Some("true")));
        assert!(parse_markers_only(Some("yes")));
        // Normal modes pass low_latency / boost with use_markers=1.
        assert_eq!(effective_sleep_mode(false, false, false), (0, 0, 1));
        assert_eq!(effective_sleep_mode(true, false, false), (1, 0, 1));
        assert_eq!(effective_sleep_mode(true, true, false), (1, 1, 1));
        // Markers-only clears low_latency and boost while preserving use_markers=1.
        assert_eq!(effective_sleep_mode(true, false, true), (0, 0, 1));
        assert_eq!(effective_sleep_mode(true, true, true), (0, 0, 1));
    }

    #[test]
    fn foreign_overlay_markers_are_filtered_and_adaptive_backoff_doubles_and_eases() {
        let mut reports = Vec::new();
        for f in 1u64..=8 {
            let done = 1_000_000 + f * 20_000;
            reports.push(GpuReport {
                frame: f,
                began: done - 19_000,
                done,
                worked_us: 10_000,
                took_us: 20_000,
            });
        }
        // Inject a foreign overlay marker (`frame > issued=8`) whose GPU work falls inside our window.
        reports.push(GpuReport {
            frame: 99,
            began: 1_000_000 + 4 * 20_000 - 4_000,
            done: 1_000_000 + 4 * 20_000 - 1_000,
            worked_us: 6_000,
            took_us: 0,
        });
        let (pct, newest, foreign) = gpu_busy_with_foreign_filter(&reports, 0, 8, 8).unwrap();
        assert_eq!(newest, 8);
        assert_eq!(foreign, 1);
        // Window is (frame 1..=8) = 140 ms; 7 own * 10 ms + 6 ms foreign = 76 ms -> ~54%.
        assert!((50..=58).contains(&pct), "unexpected pct={pct}");

        // Adaptive backoff: starts at CALM=32, doubles on short (<240) exit up to CALM_MOST=128.
        let mut st = CpuBoundState::new();
        for _ in 0..CPU_SLEEP_CALM - 1 {
            assert_eq!(st.step(50.0, 0, false), None);
        }
        assert_eq!(st.step(50.0, 0, false), Some(true));
        // Requires BUSY=13 consecutive high-GPU frames to exit.
        for _ in 0..CPU_SLEEP_BUSY - 1 {
            assert_eq!(st.step(98.0, 0, false), None);
        }
        assert_eq!(st.step(98.0, 0, false), Some(false));
        assert_eq!(st.need, CPU_SLEEP_CALM * 2);
        // Short exit doubles again to 128 and saturates at CALM_MOST=128.
        for _ in 0..st.need {
            let _ = st.step(50.0, 0, false);
        }
        assert!(st.paused);
        assert_eq!(st.step(98.0, 3_000, false), Some(false));
        assert_eq!(st.need, CPU_SLEEP_CALM_MOST);
    }
}
