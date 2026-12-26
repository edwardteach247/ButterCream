//! Host <-> Guest Benchmark IPC Page (`BenchShare`) and `tour-v1` phase stamper.
//!
//! Mapped at fixed virtual address `0x5A52_4F59_0000` **only** when `LARP_BENCH`
//! is active. When disabled, [`on_frame_end`] executes a single relaxed atomic
//! load (`ACTIVE`) and returns immediately with zero overhead.
//!
//! Attribution: Integrates with `viper_bench.dll` built on VIper Framework
//! (`v0.3.12`, GPL-3.0-or-later); retains KLVS and Z-ROX attributions.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Fixed 64 KiB-aligned address for the host<->guest benchmark IPC page.
pub const ADDRESS: usize = 0x5A52_4F59_0000;
/// `"BCBM"` little-endian magic.
pub const MAGIC: u32 = 0x4243_424D;
/// ABI version.
pub const VERSION: u32 = 1;

/// Benchmark execution phase reported by `viper_bench.dll`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchPhase {
    Idle = 0,
    WaitingForWorld = 1,
    SetupEnv = 2,
    Teleporting = 3,
    StreamingBurst = 4,
    Settle = 5,
    SteadyHold = 6,
    CameraPan = 7,
    TourComplete = 8,
    Error = 9,
}

impl BenchPhase {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Idle,
            1 => Self::WaitingForWorld,
            2 => Self::SetupEnv,
            3 => Self::Teleporting,
            4 => Self::StreamingBurst,
            5 => Self::Settle,
            6 => Self::SteadyHold,
            7 => Self::CameraPan,
            8 => Self::TourComplete,
            _ => Self::Error,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::WaitingForWorld => "waiting_for_world",
            Self::SetupEnv => "setup_env",
            Self::Teleporting => "teleporting",
            Self::StreamingBurst => "streaming_burst",
            Self::Settle => "settle",
            Self::SteadyHold => "steady_hold",
            Self::CameraPan => "camera_pan",
            Self::TourComplete => "tour_complete",
            Self::Error => "error",
        }
    }
}

/// Shared memory page layout between `larp.exe` and `viper_bench.dll`.
#[repr(C)]
pub struct BenchShare {
    pub magic: AtomicU32,
    pub version: AtomicU32,
    pub heartbeat: AtomicU32,
    pub phase_seq: AtomicU32,

    pub scene_index: AtomicU32,
    pub scene_count: AtomicU32,
    pub phase: AtomicU32,
    pub flags: AtomicU32,

    pub ped_count: AtomicU32,
    pub ped_cap: AtomicU32,
    pub veh_count: AtomicU32,
    pub veh_cap: AtomicU32,
    pub obj_count: AtomicU32,
    pub obj_cap: AtomicU32,
    pub clock_hm: AtomicU32,
    pub weather_hash: AtomicU32,
    pub pos_x_bits: AtomicU32,
    pub pos_y_bits: AtomicU32,
    pub pos_z_bits: AtomicU32,
    pub hook_mean_us: AtomicU32,
    pub hook_max_us: AtomicU32,

    pub host_cmd: AtomicU32,
    pub host_ready: AtomicU32,

    pub scene_id: [u8; 64],
    pub tour_path: [u8; 512],
    pub heading_bits: AtomicU32,
    pub pitch_bits: AtomicU32,
    pub _pad_glide: AtomicU32,
    pub cam_glide: BenchCamGlide,
}

/// Capability bit in `BenchCamGlide::host_active` advertising host support for
/// [`CamGlideMode::HighwayGlide`] and [`CamGlideMode::HighwayGlideFlat`] on
/// `camManager::PreUpdate`.
pub const HOST_CAP_HIGHWAY_GLIDE: u32 = 1 << 1;

/// Capability bit in `BenchCamGlide::host_active` advertising host support for
/// [`CamGlideMode::Pan`] on `camManager::PreUpdate`.
pub const HOST_CAP_PAN: u32 = 1 << 2;

/// Camera glide mode driven every frame by the host's pre-camera-update hook.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CamGlideMode {
    Off = 0,
    Glide = 1,
    StreetGlide = 2,
    Orbit = 3,
    Pan360 = 4,
    /// Zero-sway, ground-following high-speed highway glide.
    HighwayGlide = 5,
    /// Zero-sway, constant-altitude high-speed highway glide.
    HighwayGlideFlat = 6,
    /// Smooth sinusoidal yaw sweep around `heading_deg` (`delta[0]` = amplitude degrees).
    Pan = 7,
}

impl CamGlideMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Glide,
            2 => Self::StreetGlide,
            3 => Self::Orbit,
            4 => Self::Pan360,
            5 => Self::HighwayGlide,
            6 => Self::HighwayGlideFlat,
            7 => Self::Pan,
            _ => Self::Off,
        }
    }
}

/// Lock-free per-frame camera glide parameters written by `viper_bench.dll` and
/// evaluated once per game frame inside `apps/larp`'s `viper_load` camera hook.
#[repr(C)]
pub struct BenchCamGlide {
    /// Set to `1` by `larp.exe` when the per-frame camera hook verified and installed cleanly.
    pub host_active: AtomicU32,
    /// [`CamGlideMode`] discriminant (`0` = off).
    pub mode: AtomicU32,
    /// Seqlock counter: odd while writer updates, even when stable (`0` = unset).
    pub seq: AtomicU32,
    /// Active script camera handle (`i32` cast to `u32`).
    pub cam_handle: AtomicU32,
    /// QPC start timestamp in microseconds (same origin as `viper_rt::sys::now_us`).
    pub start_us: AtomicU64,
    /// Pan/glide duration in microseconds.
    pub dur_us: AtomicU64,
    pub start_x_bits: AtomicU32,
    pub start_y_bits: AtomicU32,
    pub start_z_bits: AtomicU32,
    pub delta_x_bits: AtomicU32,
    pub delta_y_bits: AtomicU32,
    pub delta_z_bits: AtomicU32,
    pub cam_dz_bits: AtomicU32,
    pub heading_deg_bits: AtomicU32,
    pub pitch_deg_bits: AtomicU32,
    pub orbit_radius_bits: AtomicU32,
    /// Updated independently by `StreetGlide` ground raycasts; smoothed per frame on host.
    pub ground_target_z_bits: AtomicU32,
    /// Total times the per-frame camera hook fired.
    pub hook_calls: AtomicU32,
    /// Updates applied during the current `CameraPan`.
    pub glide_updates: AtomicU32,
    /// Worst wall-clock gap (us) between consecutive updates during the current `CameraPan`.
    pub max_gap_us: AtomicU32,
}

const _: () = {
    assert!(size_of::<BenchCamGlide>() == 88);
    assert!(size_of::<BenchShare>() <= 4096);
};

#[derive(Clone, Debug)]
pub struct PhaseEvent {
    pub seq: u32,
    pub unix_ms: u64,
    pub scene_index: u32,
    pub scene_count: u32,
    pub scene_id: String,
    pub phase: BenchPhase,
    pub flags: u32,
    pub ped_count: u32,
    pub ped_cap: u32,
    pub veh_count: u32,
    pub veh_cap: u32,
    pub obj_count: u32,
    pub obj_cap: u32,
    pub clock_hm: u32,
    pub weather_hash: u32,
    pub pos: [f32; 3],
    pub hook_mean_us: u32,
    pub hook_max_us: u32,
    pub making_pso: u64,
    pub waiting_pso: u64,
}

/// Minimum per-frame 3D draw count before firing a checkpoint screenshot
/// (prevents solid-black mid-fade captures such as `scene-00` on fast boots).
const CHECKPOINT_MIN_DRAWS: u64 = 200;
/// Maximum wall-clock milliseconds to defer a pending checkpoint screenshot before
/// capturing anyway so a PNG is still emitted if a scene stays below `CHECKPOINT_MIN_DRAWS`
/// (handles both 2000 FPS black loading fades and 10 FPS slow frames).
const CHECKPOINT_MAX_DEFER_MS: u64 = 5_000;

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingCheckpoint {
    path: PathBuf,
    alias_path: Option<PathBuf>,
    started_ms: u64,
    deferred_frames: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CheckpointGate {
    pending: Option<PendingCheckpoint>,
}

impl CheckpointGate {
    /// Requests a checkpoint screenshot at `path` (with optional `alias_path`) for a frame
    /// with `draws` 3D draws at wall-clock time `now_ms`.
    /// Returns `Some((path, alias_path))` immediately when `draws >= CHECKPOINT_MIN_DRAWS`;
    /// otherwise stores it as pending and returns `None`.
    fn request(
        &mut self,
        path: PathBuf,
        alias_path: Option<PathBuf>,
        draws: u64,
        now_ms: u64,
    ) -> Option<(PathBuf, Option<PathBuf>)> {
        if draws >= CHECKPOINT_MIN_DRAWS {
            self.pending = None;
            Some((path, alias_path))
        } else {
            self.pending = Some(PendingCheckpoint {
                path,
                alias_path,
                started_ms: now_ms,
                deferred_frames: 0,
            });
            None
        }
    }

    fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Advances a pending checkpoint by one presented frame.
    /// Returns `Some((path, alias_path, deferred_frames, elapsed_ms, timed_out))` when ready.
    fn on_frame(
        &mut self,
        draws: u64,
        now_ms: u64,
    ) -> Option<(PathBuf, Option<PathBuf>, u32, u64, bool)> {
        let p = self.pending.as_mut()?;
        p.deferred_frames = p.deferred_frames.saturating_add(1);
        let elapsed_ms = now_ms.saturating_sub(p.started_ms);
        if draws >= CHECKPOINT_MIN_DRAWS {
            let done = self.pending.take()?;
            Some((done.path, done.alias_path, done.deferred_frames, elapsed_ms, false))
        } else if elapsed_ms >= CHECKPOINT_MAX_DEFER_MS {
            let done = self.pending.take()?;
            Some((done.path, done.alias_path, done.deferred_frames, elapsed_ms, true))
        } else {
            None
        }
    }

    /// Flushes any pending checkpoint immediately on a phase transition so the
    /// outgoing scene still emits a PNG.
    fn flush(&mut self) -> Option<(PathBuf, Option<PathBuf>)> {
        self.pending.take().map(|p| (p.path, p.alias_path))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BurstQueue {
    dir: PathBuf,
    stem: String,
    next_index: u32,
    total: u32,
}

impl BurstQueue {
    fn start(&mut self, dir: PathBuf, stem: String, total: u32) {
        self.dir = dir;
        self.stem = stem;
        self.next_index = 0;
        self.total = total;
    }

    fn next_shot(&mut self) -> Option<(PathBuf, Option<PathBuf>)> {
        if self.next_index >= self.total {
            return None;
        }
        let idx = self.next_index;
        self.next_index += 1;
        let path = self.dir.join(format!("{}-f{idx:02}.png", self.stem));
        let alias = (idx == 0).then(|| self.dir.join(format!("{}.png", self.stem)));
        Some((path, alias))
    }

    fn cancel(&mut self) {
        self.next_index = 0;
        self.total = 0;
    }
}

struct Recorder {
    tour_path: String,
    phases_out: PathBuf,
    auto_exit: bool,
    last_seq: u32,
    last_drawn: u64,
    pending_checkpoint: CheckpointGate,
    burst: BurstQueue,
    written: bool,
    profile_scene: Option<String>,
    profile_active: bool,
    events: Vec<PhaseEvent>,
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static RECORDER: OnceLock<Mutex<Recorder>> = OnceLock::new();
static PROFILE_TRIGGER: OnceLock<fn()> = OnceLock::new();
static BG_PSO_BARRIER_DONE: AtomicBool = AtomicBool::new(false);

const BG_PSO_WAIT_TIMEOUT: Duration = Duration::from_secs(45);
const BG_PSO_POLL_INTERVAL: Duration = Duration::from_millis(25);

fn parse_wait_bg_pso(raw: Option<&str>) -> bool {
    matches!(
        raw.unwrap_or_default().trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

fn wait_bg_pso_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_wait_bg_pso(std::env::var("LARP_BENCH_WAIT_BG_PSO").ok().as_deref()))
}

fn is_measurement_entry_phase(phase: BenchPhase) -> bool {
    matches!(
        phase,
        BenchPhase::SetupEnv
            | BenchPhase::Teleporting
            | BenchPhase::StreamingBurst
            | BenchPhase::Settle
            | BenchPhase::SteadyHold
            | BenchPhase::CameraPan
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BgPsoWaitOutcome {
    pending_at_end: usize,
    wait_ms: u64,
    timed_out: bool,
    polls: u32,
}

fn wait_for_bg_pso_drain(
    timeout: Duration,
    poll_interval: Duration,
    mut pending_fn: impl FnMut() -> usize,
    mut on_poll: impl FnMut(),
    mut sleep_fn: impl FnMut(Duration),
    mut elapsed_fn: impl FnMut() -> Duration,
) -> BgPsoWaitOutcome {
    let mut polls = 0u32;
    loop {
        let pending = pending_fn();
        let elapsed = elapsed_fn();
        if pending == 0 {
            return BgPsoWaitOutcome {
                pending_at_end: 0,
                wait_ms: elapsed.as_millis() as u64,
                timed_out: false,
                polls,
            };
        }
        if elapsed >= timeout {
            return BgPsoWaitOutcome {
                pending_at_end: pending,
                wait_ms: elapsed.as_millis() as u64,
                timed_out: true,
                polls,
            };
        }
        on_poll();
        polls = polls.saturating_add(1);
        let remaining = timeout.saturating_sub(elapsed);
        sleep_fn(poll_interval.min(remaining));
    }
}

fn run_bg_pso_barrier_once() {
    if BG_PSO_BARRIER_DONE.swap(true, Ordering::AcqRel) {
        return;
    }
    let outcome = if wait_bg_pso_enabled() {
        let started = Instant::now();
        wait_for_bg_pso_drain(
            BG_PSO_WAIT_TIMEOUT,
            BG_PSO_POLL_INTERVAL,
            crate::pipeline::bg_gfx_pending_count,
            || {
                crate::host::feed_title_watchdog();
                crate::watchdog::presented(crate::frame::current());
            },
            std::thread::sleep,
            || started.elapsed(),
        )
    } else {
        BgPsoWaitOutcome {
            pending_at_end: crate::pipeline::bg_gfx_pending_count(),
            wait_ms: 0,
            timed_out: false,
            polls: 0,
        }
    };
    tracing::info!(
        bg_gfx_pending_at_measure_start = outcome.pending_at_end,
        wait_ms = outcome.wait_ms,
        timed_out = outcome.timed_out,
        "bench_ipc: BG_GFX warmup barrier complete"
    );
}

/// Returns `true` when `LARP_BENCH` IPC (`BenchShare`) is mapped and active.
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Registers the host `F11` profiler toggle callback (`larp_hle::profile::key`)
/// so `LARP_BENCH_PROFILE_SCENE=<scene_id>` can trigger an automated capture on a target scene.
pub fn set_profile_trigger(cb: fn()) {
    let _ = PROFILE_TRIGGER.set(cb);
}

fn c_str_bytes(buf: &[u8]) -> String {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

fn copy_c_str(dst: &mut [u8], src: &str) {
    dst.fill(0);
    let bytes = src.as_bytes();
    let n = bytes.len().min(dst.len().saturating_sub(1));
    dst[..n].copy_from_slice(&bytes[..n]);
}

/// Maps `BenchShare` at [`ADDRESS`] and arms the zero-overhead phase recorder.
/// Must only be called when `LARP_BENCH` is active.
pub fn init(tour_path: &Path, phases_out: PathBuf, auto_exit: bool) -> Result<(), String> {
    if ACTIVE.load(Ordering::Acquire) {
        return Ok(());
    }
    #[cfg(windows)]
    let ptr = {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        // SAFETY: reserving a single 4 KiB page at the dedicated fixed address.
        let p = unsafe {
            VirtualAlloc(
                ADDRESS as *const std::ffi::c_void,
                4096,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if p as usize != ADDRESS {
            return Err(format!(
                "BenchShare: VirtualAlloc at {ADDRESS:#x} failed (got {:#x})",
                p as usize
            ));
        }
        p as *mut BenchShare
    };
    #[cfg(not(windows))]
    let ptr: *mut BenchShare = return Err("BenchShare requires Windows".into());

    let tour_str = tour_path.to_string_lossy().into_owned();
    // SAFETY: freshly committed zeroed 4 KiB RW page at ADDRESS.
    unsafe {
        let s = &mut *ptr;
        s.magic.store(MAGIC, Ordering::Relaxed);
        s.version.store(VERSION, Ordering::Relaxed);
        s.heartbeat.store(0, Ordering::Relaxed);
        s.phase_seq.store(0, Ordering::Relaxed);
        s.scene_index.store(0, Ordering::Relaxed);
        s.scene_count.store(0, Ordering::Relaxed);
        s.phase.store(BenchPhase::Idle as u32, Ordering::Relaxed);
        s.flags.store(0, Ordering::Relaxed);
        s.host_cmd.store(1, Ordering::Relaxed); // 1 = start_tour
        s.host_ready.store(0, Ordering::Relaxed);
        copy_c_str(&mut s.tour_path, &tour_str);
    }

    let profile_scene = std::env::var("LARP_BENCH_PROFILE_SCENE")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("0") && !s.eq_ignore_ascii_case("off"));
    let _ = RECORDER.set(Mutex::new(Recorder {
        tour_path: tour_str.clone(),
        phases_out: phases_out.clone(),
        auto_exit,
        last_seq: 0,
        last_drawn: crate::draw::drawn(),
        pending_checkpoint: CheckpointGate::default(),
        burst: BurstQueue::default(),
        written: false,
        profile_scene,
        profile_active: false,
        events: Vec::new(),
    }));
    ACTIVE.store(true, Ordering::Release);
    tracing::info!(
        address = format_args!("{ADDRESS:#x}"),
        tour = %tour_str,
        phases_out = %phases_out.display(),
        auto_exit,
        "bench_ipc: BenchShare mapped and armed (VIper SDK v0.3.12; credit: KLVS and Z-ROX)"
    );
    Ok(())
}

static HWY_CP_STATE: Mutex<(u32, u32)> = Mutex::new((0, 0));
static HWY_CP_STEP_M: OnceLock<f32> = OnceLock::new();

fn highway_checkpoint_step_m() -> f32 {
    *HWY_CP_STEP_M.get_or_init(|| {
        std::env::var("LARP_BENCH_CHECKPOINT_EVERY_M")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(500.0)
    })
}

fn highway_checkpoint_bucket(state: &mut (u32, u32), seq: u32, dist_m: f32, step_m: f32) -> Option<u32> {
    if !dist_m.is_finite() || !step_m.is_finite() || step_m <= 0.0 {
        return None;
    }
    if state.0 != seq {
        *state = (seq, 0);
    }
    let bucket = (dist_m.max(0.0) / step_m).floor() as u32;
    if bucket == 0 || bucket <= state.1 {
        return None;
    }
    state.1 = bucket;
    Some(bucket)
}

/// Zero-stall async distance-keyed checkpoint screenshot trigger for `HighwayGlide` tours.
/// Defaults to every `500 m` (override via `LARP_BENCH_CHECKPOINT_EVERY_M`; `0` disables).
/// Executes a single relaxed atomic check when `LARP_BENCH` or `-CaptureWorld` checkpoint mode is off.
pub fn maybe_highway_checkpoint(seq: u32, dist_m: f32) {
    if !ACTIVE.load(Ordering::Relaxed) || !crate::capture::checkpoint_mode() {
        return;
    }
    let step_m = highway_checkpoint_step_m();
    if step_m <= 0.0 {
        return;
    }
    let bucket = {
        let mut st = HWY_CP_STATE.lock().unwrap_or_else(|e| e.into_inner());
        highway_checkpoint_bucket(&mut st, seq, dist_m, step_m)
    };
    let Some(bucket) = bucket else { return };
    let Some(dir) = crate::capture::output_folder() else { return };
    // SAFETY: `ADDRESS` remains mapped for process lifetime once `ACTIVE` is true.
    let share = unsafe { &*(ADDRESS as *const BenchShare) };
    let scene_idx = share.scene_index.load(Ordering::Relaxed);
    let scene_id = c_str_bytes(&share.scene_id);
    let safe_id: String = scene_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    let meters = (bucket as f32 * step_m).round() as u32;
    let path = dir.join(format!("scene-{scene_idx:02}-{safe_id}-d{meters:04}m.png"));
    tracing::info!(
        scene = %safe_id,
        dist_m = format_args!("{dist_m:.1}"),
        meters,
        path = %path.display(),
        "bench_ipc: queued distance-keyed highway checkpoint"
    );
    crate::screenshot::ask_checkpoint_with_alias(path, None);
}

/// Fast-path hook called once per presented frame from [`crate::hitch::frame_end`].
/// Executes 1 relaxed atomic load when `LARP_BENCH` is off.
#[inline]
pub(crate) fn on_frame_end(now_unix_ms: u64, world_frames: u64) {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    on_frame_end_active(now_unix_ms, world_frames);
}

#[cold]
fn on_frame_end_active(now_unix_ms: u64, world_frames: u64) {
    let Some(rec_lock) = RECORDER.get() else { return };
    // SAFETY: `ADDRESS` remains mapped for process lifetime once `ACTIVE` is true.
    let share = unsafe { &*(ADDRESS as *const BenchShare) };

    // Signal `host_ready = 1` once world has rendered >= 30 frames and startup prewarm settled.
    if share.host_ready.load(Ordering::Relaxed) == 0 && world_frames >= 30 {
        let [_, _, making, waiting] = crate::pipeline::host_counts();
        if making == 0 && waiting == 0 && !crate::pipeline::holding_input() {
            run_bg_pso_barrier_once();
            share.host_ready.store(1, Ordering::Release);
            tracing::info!(
                world_frames,
                t_ms = now_unix_ms,
                "bench_ipc: world ready & prewarm drained — signalling host_ready=1 to viper_bench"
            );
        }
    }

    let drawn = crate::draw::drawn();
    let seq = share.phase_seq.load(Ordering::Acquire);
    let mut rec = rec_lock.lock().unwrap_or_else(|e| e.into_inner());
    let draws = drawn.saturating_sub(rec.last_drawn);
    rec.last_drawn = drawn;
    if seq == rec.last_seq {
        if rec.pending_checkpoint.is_pending() {
            if let Some((path, alias, deferred_frames, elapsed_ms, timed_out)) =
                rec.pending_checkpoint.on_frame(draws, now_unix_ms)
            {
                if timed_out {
                    tracing::info!(
                        path = %path.display(),
                        draws,
                        deferred_frames,
                        elapsed_ms,
                        "bench_ipc: checkpoint screenshot deferral timed out — capturing anyway"
                    );
                } else {
                    tracing::info!(
                        path = %path.display(),
                        draws,
                        deferred_frames,
                        elapsed_ms,
                        "bench_ipc: firing deferred checkpoint screenshot"
                    );
                }
                crate::screenshot::ask_checkpoint_with_alias(path, alias);
            }
        } else if let Some((path, alias)) = rec.burst.next_shot() {
            crate::screenshot::ask_checkpoint_with_alias(path, alias);
        }
        return;
    }
    rec.last_seq = seq;

    let ev = snapshot_share(share, seq, now_unix_ms);
    let phase = ev.phase;
    if !BG_PSO_BARRIER_DONE.load(Ordering::Acquire) && is_measurement_entry_phase(phase) {
        drop(rec);
        run_bg_pso_barrier_once();
        rec = rec_lock.lock().unwrap_or_else(|e| e.into_inner());
    }
    let scene_id = ev.scene_id.clone();
    let scene_idx = ev.scene_index;
    tracing::info!(
        seq = ev.seq,
        scene = %ev.scene_id,
        scene_index = ev.scene_index,
        scene_count = ev.scene_count,
        phase = ev.phase.as_str(),
        t_ms = ev.unix_ms,
        peds = ev.ped_count,
        vehs = ev.veh_count,
        objs = ev.obj_count,
        hook_mean_us = ev.hook_mean_us,
        hook_max_us = ev.hook_max_us,
        "bench_ipc: phase transition"
    );
    rec.events.push(ev);

    // Cancel any remaining burst frames when leaving the previous phase.
    rec.burst.cancel();

    // Flush any pending deferred checkpoint from the previous phase before moving on.
    if let Some((prev_path, prev_alias)) = rec.pending_checkpoint.flush() {
        tracing::info!(
            path = %prev_path.display(),
            draws,
            next_phase = phase.as_str(),
            "bench_ipc: flushing deferred checkpoint screenshot on phase transition"
        );
        crate::screenshot::ask_checkpoint_with_alias(prev_path, prev_alias);
    }

    // Zero-stall async checkpoint screenshot on entering SteadyHold (deferred while
    // `draws < CHECKPOINT_MIN_DRAWS` so mid-fade frames never produce solid-black PNGs).
    if matches!(phase, BenchPhase::SteadyHold)
        && crate::capture::checkpoint_mode()
        && let Some(dir) = crate::capture::output_folder()
    {
        let safe_id: String = scene_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let stem = format!("scene-{scene_idx:02}-{safe_id}");
        let burst_n = crate::capture::burst_count();
        let (path, alias) = if burst_n >= 2 {
            rec.burst.start(dir.clone(), stem, burst_n);
            rec.burst.next_shot().expect("burst_n >= 2 yields f00")
        } else {
            (dir.join(format!("{stem}.png")), None)
        };
        if let Some((ready_path, ready_alias)) =
            rec.pending_checkpoint.request(path.clone(), alias, draws, now_unix_ms)
        {
            crate::screenshot::ask_checkpoint_with_alias(ready_path, ready_alias);
        } else {
            tracing::info!(
                path = %path.display(),
                draws,
                min_draws = CHECKPOINT_MIN_DRAWS,
                max_defer_ms = CHECKPOINT_MAX_DEFER_MS,
                burst_n,
                "bench_ipc: deferring checkpoint screenshot during low-draw fade frame"
            );
        }
    }

    // FN2-CPU.2: reset LLVM PGO counters once on the first gameplay `SteadyHold`
    // (unless `LARP_PGO_RESET_AFTER_WARM=0`) so boot/menu/loading frames never
    // skew gameplay weights. Zero overhead when `larp_pgo_gen` is not set.
    #[cfg(larp_pgo_gen)]
    if maybe_reset_pgo_on_steady_hold(&PGO_STEADY_RESET_DONE, phase, pgo_reset_enabled()) {
        reset_pgo_counters("steady_hold");
    }

    // Automated F11 profiler trigger for `LARP_BENCH_PROFILE_SCENE=<scene_id|*>`.
    let mut toggle_profile = false;
    if let Some(target) = rec.profile_scene.as_deref() {
        let matches_scene = target == "*" || scene_id.eq_ignore_ascii_case(target);
        if matches_scene && phase == BenchPhase::SteadyHold && !rec.profile_active {
            rec.profile_active = true;
            toggle_profile = true;
        } else if rec.profile_active
            && matches!(phase, BenchPhase::SetupEnv | BenchPhase::TourComplete | BenchPhase::Error)
        {
            rec.profile_active = false;
            toggle_profile = true;
        }
    }
    if toggle_profile && let Some(cb) = PROFILE_TRIGGER.get() {
        cb();
    }

    if matches!(phase, BenchPhase::TourComplete | BenchPhase::Error) && !rec.written {
        write_phases_json(&rec);
        rec.written = true;
        let auto_exit = rec.auto_exit;
        drop(rec);
        if auto_exit {
            tracing::info!("bench_ipc: tour finished (LARP_BENCH_AUTO_EXIT=1); flushing CSV, PSO vault, and closing cleanly");
            crate::hitch::flush_csv_now();
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(600));
                #[cfg(larp_pgo_gen)]
                {
                    unsafe extern "C" {
                        fn __llvm_profile_write_file() -> i32;
                    }
                    // SAFETY: linked by compiler-rt under `-C profile-generate`.
                    // On Windows, `std::process::exit` calls `ExitProcess` and skips
                    // CRT `atexit()`, so flush PGO counters explicitly first.
                    let rc = unsafe { __llvm_profile_write_file() };
                    tracing::info!(rc, "bench_ipc: flushed LLVM PGO counters before exit");
                    if rc == 0 {
                        let _ = reset_pgo_counters("post_flush");
                    }
                }
                // R2-4 P0 #1: seal active ID3D12PipelineLibrary1 shard + drain blob writer,
                // drain async screenshot jobs (including burst PNG aliases), and restore
                // auto-toggled Windows HDR before `ExitProcess` skips normal shutdown.
                crate::screenshot::drain(std::time::Duration::from_secs(30));
                crate::pipeline::blobs::end();
                crate::shader_cache::flush();
                crate::hdrauto::restore();
                std::process::exit(0);
            });
        }
    }
}

#[cfg(larp_pgo_gen)]
static PGO_STEADY_RESET_DONE: AtomicBool = AtomicBool::new(false);

/// Returns `true` unless `LARP_PGO_RESET_AFTER_WARM=0` disables PGO counter resets.
pub fn pgo_reset_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LARP_PGO_RESET_AFTER_WARM").as_deref() != Ok("0"))
}

/// Resets LLVM PGO counters via `__llvm_profile_reset_counters()` when built with
/// `--cfg larp_pgo_gen` (`scripts/build-pgo.ps1` passes it alongside `-F larp-hle/pgo-generate`);
/// zero-cost no-op otherwise.
pub fn reset_pgo_counters(reason: &'static str) -> bool {
    #[cfg(larp_pgo_gen)]
    {
        unsafe extern "C" {
            fn __llvm_profile_reset_counters();
        }
        // SAFETY: LLVM profile runtime function linked by `-C profile-generate`.
        unsafe { __llvm_profile_reset_counters() };
        tracing::info!(reason, "pgo: reset LLVM profile counters");
        true
    }
    #[cfg(not(larp_pgo_gen))]
    {
        let _ = reason;
        false
    }
}

#[allow(dead_code)]
fn maybe_reset_pgo_on_steady_hold(once_flag: &AtomicBool, phase: BenchPhase, enabled: bool) -> bool {
    enabled && phase == BenchPhase::SteadyHold && !once_flag.swap(true, Ordering::AcqRel)
}

#[cfg(test)]
mod pgo_reset_tests {
    use super::*;

    #[test]
    fn steady_hold_reset_fires_once_when_enabled() {
        let done = AtomicBool::new(false);
        assert!(!maybe_reset_pgo_on_steady_hold(&done, BenchPhase::WaitingForWorld, true));
        assert!(!maybe_reset_pgo_on_steady_hold(&done, BenchPhase::Settle, true));
        assert!(!maybe_reset_pgo_on_steady_hold(&done, BenchPhase::SteadyHold, false));
        assert!(maybe_reset_pgo_on_steady_hold(&done, BenchPhase::SteadyHold, true));
        assert!(!maybe_reset_pgo_on_steady_hold(&done, BenchPhase::SteadyHold, true));
        assert!(!maybe_reset_pgo_on_steady_hold(&done, BenchPhase::CameraPan, true));
        assert!(!maybe_reset_pgo_on_steady_hold(&done, BenchPhase::SteadyHold, true));
    }
}

fn snapshot_share(share: &BenchShare, seq: u32, now_unix_ms: u64) -> PhaseEvent {
    let [_, _, making_pso, waiting_pso] = crate::pipeline::host_counts();
    let scene_id = c_str_bytes(&share.scene_id);
    let phase = BenchPhase::from_u32(share.phase.load(Ordering::Relaxed));
    PhaseEvent {
        seq,
        unix_ms: now_unix_ms,
        scene_index: share.scene_index.load(Ordering::Relaxed),
        scene_count: share.scene_count.load(Ordering::Relaxed),
        scene_id,
        phase,
        flags: share.flags.load(Ordering::Relaxed),
        ped_count: share.ped_count.load(Ordering::Relaxed),
        ped_cap: share.ped_cap.load(Ordering::Relaxed),
        veh_count: share.veh_count.load(Ordering::Relaxed),
        veh_cap: share.veh_cap.load(Ordering::Relaxed),
        obj_count: share.obj_count.load(Ordering::Relaxed),
        obj_cap: share.obj_cap.load(Ordering::Relaxed),
        clock_hm: share.clock_hm.load(Ordering::Relaxed),
        weather_hash: share.weather_hash.load(Ordering::Relaxed),
        pos: [
            f32::from_bits(share.pos_x_bits.load(Ordering::Relaxed)),
            f32::from_bits(share.pos_y_bits.load(Ordering::Relaxed)),
            f32::from_bits(share.pos_z_bits.load(Ordering::Relaxed)),
        ],
        hook_mean_us: share.hook_mean_us.load(Ordering::Relaxed),
        hook_max_us: share.hook_max_us.load(Ordering::Relaxed),
        making_pso,
        waiting_pso,
    }
}

/// Formats a live camera/player spot into ButterCream's pipe-delimited `visual.txt` row.
/// Omits the optional `| pitch:<deg>` column when `pitch_deg.abs() < 0.05`.
pub fn format_visual_txt_line(
    id: &str,
    pos: [f32; 3],
    heading_deg: f32,
    pitch_deg: f32,
    clock_hm: u32,
    weather_hash: u32,
) -> String {
    let hour = (clock_hm >> 8) & 0xFF;
    let minute = clock_hm & 0xFF;
    let safe_id = if id.trim().is_empty() { "spot" } else { id.trim() };
    let hdg = heading_deg.rem_euclid(360.0);
    let base = format!(
        "{safe_id} | {:.3},{:.3},{:.3} | {hdg:.1} | {hour:02}:{minute:02} | 0x{weather_hash:08X} | 0.0 | 0 | 0.5 | 0.5 | 4 | 2 | 5 | 0 | 55.0 | 2.4 | static",
        pos[0], pos[1], pos[2]
    );
    if pitch_deg.abs() >= 0.05 {
        format!("{base} | pitch:{pitch_deg:.1}")
    } else {
        base
    }
}

/// Reads live pose telemetry from `BenchShare`, logs the formatted `visual.txt` row,
/// copies it to the Windows clipboard, and flashes a non-blocking confirmation banner.
pub fn copy_visual_spot_line() -> Option<String> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    // SAFETY: `ADDRESS` remains mapped for process lifetime once `ACTIVE` is true.
    let share = unsafe { &*(ADDRESS as *const BenchShare) };
    let id = c_str_bytes(&share.scene_id);
    let pos = [
        f32::from_bits(share.pos_x_bits.load(Ordering::Relaxed)),
        f32::from_bits(share.pos_y_bits.load(Ordering::Relaxed)),
        f32::from_bits(share.pos_z_bits.load(Ordering::Relaxed)),
    ];
    let heading_deg = f32::from_bits(share.heading_bits.load(Ordering::Relaxed));
    let pitch_deg = f32::from_bits(share.pitch_bits.load(Ordering::Relaxed));
    let clock_hm = share.clock_hm.load(Ordering::Relaxed);
    let weather_hash = share.weather_hash.load(Ordering::Relaxed);
    let line = format_visual_txt_line(&id, pos, heading_deg, pitch_deg, clock_hm, weather_hash);
    tracing::info!(line = %line, "bench_ipc: visual.txt spot line = {line}");
    if crate::screenshot::copy_text_to_clipboard(&line) {
        crate::screenshot::show_banner_note("Copied visual.txt spot to clipboard".to_owned());
    } else {
        tracing::warn!("bench_ipc: failed to copy visual.txt spot line to clipboard");
    }
    Some(line)
}

/// Flushes `phases.json` on normal exit if the tour didn't already write it.
pub fn flush_on_exit() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if let Some(rec_lock) = RECORDER.get() {
        let mut rec = rec_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !rec.written && !rec.events.is_empty() {
            write_phases_json(&rec);
            rec.written = true;
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Formats collected phase transitions into `"schema": "tour-v1"` JSON.
pub fn render_tour_json(tour_path: &str, events: &[PhaseEvent]) -> String {
    use std::fmt::Write;
    // Group events by scene_index into per-scene windows.
    #[derive(Default)]
    struct SceneAcc {
        scene_index: u32,
        scene_id: String,
        streaming_burst_start_ms: Option<u64>,
        streaming_burst_end_ms: Option<u64>,
        settle_start_ms: Option<u64>,
        steady_hold_start_ms: Option<u64>,
        steady_hold_end_ms: Option<u64>,
        camera_pan_start_ms: Option<u64>,
        camera_pan_end_ms: Option<u64>,
        ped_count: u32,
        ped_cap: u32,
        veh_count: u32,
        veh_cap: u32,
        obj_count: u32,
        obj_cap: u32,
        clock_hm: u32,
        weather_hash: u32,
        pos: [f32; 3],
        hook_mean_us: u32,
        hook_max_us: u32,
        making_pso_max: u64,
        waiting_pso_max: u64,
    }

    let mut scenes: Vec<SceneAcc> = Vec::new();
    let mut final_hook_mean_us = 0u32;
    let mut final_hook_max_us = 0u32;
    let mut tour_start_ms: Option<u64> = None;
    let mut tour_end_ms: Option<u64> = None;

    for (idx, ev) in events.iter().enumerate() {
        if ev.hook_mean_us > 0 {
            final_hook_mean_us = ev.hook_mean_us;
        }
        if ev.hook_max_us > 0 {
            final_hook_max_us = ev.hook_max_us;
        }
        if ev.phase == BenchPhase::TourComplete {
            tour_end_ms = Some(ev.unix_ms);
            continue;
        }
        if matches!(ev.phase, BenchPhase::Idle | BenchPhase::WaitingForWorld | BenchPhase::Error) {
            continue;
        }
        if tour_start_ms.is_none() {
            tour_start_ms = Some(ev.unix_ms);
        }
        let next_ms = events.get(idx + 1).map(|n| n.unix_ms);
        let acc = match scenes.iter_mut().find(|s| s.scene_index == ev.scene_index) {
            Some(s) => s,
            None => {
                scenes.push(SceneAcc {
                    scene_index: ev.scene_index,
                    scene_id: ev.scene_id.clone(),
                    ..SceneAcc::default()
                });
                scenes.last_mut().unwrap()
            }
        };
        if !ev.scene_id.is_empty() {
            acc.scene_id = ev.scene_id.clone();
        }
        acc.making_pso_max = acc.making_pso_max.max(ev.making_pso);
        acc.waiting_pso_max = acc.waiting_pso_max.max(ev.waiting_pso);
        if ev.ped_cap > 0 || ev.phase == BenchPhase::SteadyHold {
            acc.ped_count = ev.ped_count;
            acc.ped_cap = ev.ped_cap;
            acc.veh_count = ev.veh_count;
            acc.veh_cap = ev.veh_cap;
            acc.obj_count = ev.obj_count;
            acc.obj_cap = ev.obj_cap;
        }
        if ev.clock_hm != 0 || ev.phase == BenchPhase::SteadyHold {
            acc.clock_hm = ev.clock_hm;
        }
        if ev.weather_hash != 0 {
            acc.weather_hash = ev.weather_hash;
        }
        if ev.pos != [0.0, 0.0, 0.0] {
            acc.pos = ev.pos;
        }
        if ev.hook_mean_us > 0 {
            acc.hook_mean_us = ev.hook_mean_us;
        }
        if ev.hook_max_us > 0 {
            acc.hook_max_us = ev.hook_max_us;
        }
        match ev.phase {
            BenchPhase::StreamingBurst => {
                acc.streaming_burst_start_ms = Some(ev.unix_ms);
                acc.streaming_burst_end_ms = next_ms;
            }
            BenchPhase::Settle => {
                acc.settle_start_ms = Some(ev.unix_ms);
                if acc.streaming_burst_end_ms.is_none() {
                    acc.streaming_burst_end_ms = Some(ev.unix_ms);
                }
            }
            BenchPhase::SteadyHold => {
                acc.steady_hold_start_ms = Some(ev.unix_ms);
                acc.steady_hold_end_ms = next_ms;
            }
            BenchPhase::CameraPan => {
                acc.camera_pan_start_ms = Some(ev.unix_ms);
                acc.camera_pan_end_ms = next_ms;
                if acc.steady_hold_end_ms.is_none() {
                    acc.steady_hold_end_ms = Some(ev.unix_ms);
                }
            }
            _ => {}
        }
    }

    let mut j = String::with_capacity(4096);
    let _ = writeln!(j, "{{");
    let _ = writeln!(j, "  \"schema\": \"tour-v1\",");
    let _ = writeln!(j, "  \"attribution\": \"VIper Framework v0.3.12; KLVS and Z-ROX\",");
    let _ = writeln!(j, "  \"tour_path\": \"{}\",", json_escape(tour_path));
    let _ = writeln!(j, "  \"tour_start_ms\": {},", tour_start_ms.unwrap_or(0));
    let _ = writeln!(j, "  \"tour_end_ms\": {},", tour_end_ms.unwrap_or_else(|| events.last().map_or(0, |e| e.unix_ms)));
    let _ = writeln!(j, "  \"hook_mean_us\": {final_hook_mean_us},");
    let _ = writeln!(j, "  \"hook_max_us\": {final_hook_max_us},");
    let _ = writeln!(j, "  \"scenes\": [");
    for (i, s) in scenes.iter().enumerate() {
        let comma = if i + 1 < scenes.len() { "," } else { "" };
        let _ = writeln!(j, "    {{");
        let _ = writeln!(j, "      \"scene_index\": {},", s.scene_index);
        let _ = writeln!(j, "      \"scene_id\": \"{}\",", json_escape(&s.scene_id));
        let _ = writeln!(j, "      \"streaming_burst_start_ms\": {},", s.streaming_burst_start_ms.unwrap_or(0));
        let _ = writeln!(j, "      \"streaming_burst_end_ms\": {},", s.streaming_burst_end_ms.unwrap_or(0));
        let _ = writeln!(j, "      \"settle_start_ms\": {},", s.settle_start_ms.unwrap_or(0));
        let _ = writeln!(j, "      \"steady_hold_start_ms\": {},", s.steady_hold_start_ms.unwrap_or(0));
        let _ = writeln!(j, "      \"steady_hold_end_ms\": {},", s.steady_hold_end_ms.unwrap_or(0));
        let _ = writeln!(j, "      \"camera_pan_start_ms\": {},", s.camera_pan_start_ms.unwrap_or(0));
        let _ = writeln!(j, "      \"camera_pan_end_ms\": {},", s.camera_pan_end_ms.unwrap_or(0));
        let _ = writeln!(j, "      \"ped_count\": {}, \"ped_cap\": {},", s.ped_count, s.ped_cap);
        let _ = writeln!(j, "      \"veh_count\": {}, \"veh_cap\": {},", s.veh_count, s.veh_cap);
        let _ = writeln!(j, "      \"obj_count\": {}, \"obj_cap\": {},", s.obj_count, s.obj_cap);
        let _ = writeln!(j, "      \"clock_hm\": {},", s.clock_hm);
        let _ = writeln!(j, "      \"weather_hash\": {},", s.weather_hash);
        let _ = writeln!(j, "      \"pos\": [{:.3}, {:.3}, {:.3}],", s.pos[0], s.pos[1], s.pos[2]);
        let _ = writeln!(j, "      \"hook_mean_us\": {}, \"hook_max_us\": {},", s.hook_mean_us, s.hook_max_us);
        let _ = writeln!(j, "      \"making_pso\": {}, \"waiting_pso\": {}", s.making_pso_max, s.waiting_pso_max);
        let _ = writeln!(j, "    }}{comma}");
    }
    let _ = writeln!(j, "  ],");
    let _ = writeln!(j, "  \"events\": [");
    for (i, e) in events.iter().enumerate() {
        let comma = if i + 1 < events.len() { "," } else { "" };
        let _ = writeln!(
            j,
            "    {{\"seq\": {}, \"unix_ms\": {}, \"scene_index\": {}, \"scene_id\": \"{}\", \"phase\": \"{}\", \"flags\": {}, \"ped_count\": {}, \"veh_count\": {}, \"obj_count\": {}, \"clock_hm\": {}, \"weather_hash\": {}, \"making_pso\": {}}}{comma}",
            e.seq,
            e.unix_ms,
            e.scene_index,
            json_escape(&e.scene_id),
            e.phase.as_str(),
            e.flags,
            e.ped_count,
            e.veh_count,
            e.obj_count,
            e.clock_hm,
            e.weather_hash,
            e.making_pso,
        );
    }
    let _ = writeln!(j, "  ]");
    let _ = writeln!(j, "}}");
    j
}

fn write_phases_json(rec: &Recorder) {
    let json = render_tour_json(&rec.tour_path, &rec.events);
    if let Some(parent) = rec.phases_out.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::write(&rec.phases_out, &json) {
        Ok(()) => tracing::info!(path = %rec.phases_out.display(), events = rec.events.len(), "bench_ipc: wrote tour-v1 phases.json"),
        Err(e) => tracing::warn!(error = %e, path = %rec.phases_out.display(), "bench_ipc: failed to write phases.json"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_share_layout_fits_single_page_and_matches_abi() {
        assert!(size_of::<BenchShare>() <= 4096);
        assert_eq!(std::mem::offset_of!(BenchShare, magic), 0);
        assert_eq!(std::mem::offset_of!(BenchShare, version), 4);
        assert_eq!(std::mem::offset_of!(BenchShare, heartbeat), 8);
        assert_eq!(std::mem::offset_of!(BenchShare, phase_seq), 12);
        assert_eq!(std::mem::offset_of!(BenchShare, host_ready), 88);
        assert_eq!(std::mem::offset_of!(BenchShare, scene_id), 92);
        assert_eq!(std::mem::offset_of!(BenchShare, tour_path), 156);
        assert_eq!(std::mem::offset_of!(BenchShare, heading_bits), 668);
        assert_eq!(std::mem::offset_of!(BenchShare, pitch_bits), 672);
        assert_eq!(std::mem::offset_of!(BenchShare, cam_glide), 680);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, host_active), 0);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, mode), 4);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, seq), 8);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, cam_handle), 12);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, start_us), 16);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, dur_us), 24);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, start_x_bits), 32);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, delta_x_bits), 44);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, cam_dz_bits), 56);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, heading_deg_bits), 60);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, pitch_deg_bits), 64);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, orbit_radius_bits), 68);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, ground_target_z_bits), 72);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, hook_calls), 76);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, glide_updates), 80);
        assert_eq!(std::mem::offset_of!(BenchCamGlide, max_gap_us), 84);
        assert_eq!(size_of::<BenchShare>(), 768);
        assert_eq!(CamGlideMode::from_u32(5), CamGlideMode::HighwayGlide);
        assert_eq!(CamGlideMode::from_u32(6), CamGlideMode::HighwayGlideFlat);
    }

    #[test]
    fn highway_checkpoint_buckets_fire_once_per_step_and_reset_on_new_seq() {
        let mut st = (0u32, 0u32);
        assert_eq!(highway_checkpoint_bucket(&mut st, 2, 0.0, 500.0), None);
        assert_eq!(highway_checkpoint_bucket(&mut st, 2, 499.9, 500.0), None);
        assert_eq!(highway_checkpoint_bucket(&mut st, 2, 500.0, 500.0), Some(1));
        assert_eq!(highway_checkpoint_bucket(&mut st, 2, 520.0, 500.0), None);
        assert_eq!(highway_checkpoint_bucket(&mut st, 2, 1005.0, 500.0), Some(2));
        // Jumping ahead still records latest bucket once.
        assert_eq!(highway_checkpoint_bucket(&mut st, 2, 2100.0, 500.0), Some(4));
        assert_eq!(highway_checkpoint_bucket(&mut st, 2, 1900.0, 500.0), None);
        // New glide sequence resets bucket state cleanly.
        assert_eq!(highway_checkpoint_bucket(&mut st, 4, 250.0, 500.0), None);
        assert_eq!(highway_checkpoint_bucket(&mut st, 4, 501.0, 500.0), Some(1));
        // Disabled or non-finite values never trigger.
        assert_eq!(highway_checkpoint_bucket(&mut st, 4, 1500.0, 0.0), None);
        assert_eq!(highway_checkpoint_bucket(&mut st, 4, f32::NAN, 500.0), None);
    }

    #[test]
    fn render_tour_json_groups_scenes_and_windows() {
        let events = vec![
            PhaseEvent {
                seq: 1, unix_ms: 1000, scene_index: 0, scene_count: 1, scene_id: "vice_beach".into(),
                phase: BenchPhase::StreamingBurst, flags: 3, ped_count: 10, ped_cap: 128,
                veh_count: 5, veh_cap: 64, obj_count: 40, obj_cap: 512, clock_hm: (12 << 8) | 0,
                weather_hash: 0x36A8_3D84, pos: [100.0, 200.0, 10.5], hook_mean_us: 12, hook_max_us: 45,
                making_pso: 0, waiting_pso: 0,
            },
            PhaseEvent {
                seq: 2, unix_ms: 9000, scene_index: 0, scene_count: 1, scene_id: "vice_beach".into(),
                phase: BenchPhase::Settle, flags: 7, ped_count: 11, ped_cap: 128,
                veh_count: 5, veh_cap: 64, obj_count: 41, obj_cap: 512, clock_hm: (12 << 8) | 0,
                weather_hash: 0x36A8_3D84, pos: [100.0, 200.0, 10.5], hook_mean_us: 14, hook_max_us: 48,
                making_pso: 0, waiting_pso: 0,
            },
            PhaseEvent {
                seq: 3, unix_ms: 12000, scene_index: 0, scene_count: 1, scene_id: "vice_beach".into(),
                phase: BenchPhase::SteadyHold, flags: 7, ped_count: 12, ped_cap: 128,
                veh_count: 6, veh_cap: 64, obj_count: 42, obj_cap: 512, clock_hm: (12 << 8) | 0,
                weather_hash: 0x36A8_3D84, pos: [100.0, 200.0, 10.5], hook_mean_us: 15, hook_max_us: 50,
                making_pso: 0, waiting_pso: 0,
            },
            PhaseEvent {
                seq: 4, unix_ms: 32000, scene_index: 0, scene_count: 1, scene_id: "vice_beach".into(),
                phase: BenchPhase::CameraPan, flags: 7, ped_count: 12, ped_cap: 128,
                veh_count: 6, veh_cap: 64, obj_count: 42, obj_cap: 512, clock_hm: (12 << 8) | 0,
                weather_hash: 0x36A8_3D84, pos: [100.0, 200.0, 10.5], hook_mean_us: 18, hook_max_us: 60,
                making_pso: 0, waiting_pso: 0,
            },
            PhaseEvent {
                seq: 5, unix_ms: 47000, scene_index: 0, scene_count: 1, scene_id: "vice_beach".into(),
                phase: BenchPhase::TourComplete, flags: 0, ped_count: 12, ped_cap: 128,
                veh_count: 6, veh_cap: 64, obj_count: 42, obj_cap: 512, clock_hm: (12 << 8) | 0,
                weather_hash: 0x36A8_3D84, pos: [100.0, 200.0, 10.5], hook_mean_us: 19, hook_max_us: 60,
                making_pso: 0, waiting_pso: 0,
            },
        ];
        let json = render_tour_json("scripts/bench/tours/standard.txt", &events);
        assert!(json.contains("\"schema\": \"tour-v1\""));
        assert!(json.contains("\"attribution\": \"VIper Framework v0.3.12; KLVS and Z-ROX\""));
        assert!(json.contains("\"scene_id\": \"vice_beach\""));
        assert!(json.contains("\"streaming_burst_start_ms\": 1000"));
        assert!(json.contains("\"streaming_burst_end_ms\": 9000"));
        assert!(json.contains("\"steady_hold_start_ms\": 12000"));
        assert!(json.contains("\"steady_hold_end_ms\": 32000"));
        assert!(json.contains("\"camera_pan_start_ms\": 32000"));
        assert!(json.contains("\"camera_pan_end_ms\": 47000"));
    }

    #[test]
    fn checkpoint_gate_defers_low_draw_frames_using_wall_clock_deadline() {
        let mut gate = CheckpointGate::default();
        let p0 = PathBuf::from("scene-00-spawn_clear_noon.png");
        let a0 = Some(PathBuf::from("scene-00-alias.png"));

        // Immediate capture when already at or above threshold.
        assert_eq!(
            gate.request(p0.clone(), a0.clone(), CHECKPOINT_MIN_DRAWS, 1_000),
            Some((p0.clone(), a0.clone()))
        );
        assert_eq!(gate.on_frame(1_000, 1_100), None);
        assert_eq!(gate.flush(), None);

        // Simulated 2000 FPS black fade: 240 frames = 120 ms MUST NOT time out.
        let p1 = PathBuf::from("scene-01-fast_fade.png");
        assert_eq!(gate.request(p1.clone(), a0.clone(), 0, 10_000), None);
        for frame in 1..=240u64 {
            assert_eq!(gate.on_frame(12, 10_000 + frame / 2), None);
        }
        // Still deferred right before 5000 ms.
        assert_eq!(gate.on_frame(12, 14_999), None);
        // Reaching CHECKPOINT_MIN_DRAWS before deadline fires immediately without timeout.
        assert_eq!(
            gate.on_frame(CHECKPOINT_MIN_DRAWS, 11_200),
            Some((p1.clone(), a0.clone(), 242, 1_200, false))
        );
        assert_eq!(gate.on_frame(500, 12_000), None);

        // Wall-clock timeout triggers once elapsed_ms >= CHECKPOINT_MAX_DEFER_MS.
        let p2 = PathBuf::from("scene-02-timeout.png");
        assert_eq!(gate.request(p2.clone(), None, 12, 20_000), None);
        assert_eq!(gate.on_frame(50, 24_999), None);
        assert_eq!(
            gate.on_frame(50, 25_000),
            Some((p2, None, 2, CHECKPOINT_MAX_DEFER_MS, true))
        );
        assert_eq!(gate.on_frame(500, 26_000), None);

        // Phase transition flush emits the pending screenshot (and alias) immediately.
        let p3 = PathBuf::from("scene-03-flush.png");
        assert_eq!(gate.request(p3.clone(), a0.clone(), 42, 30_000), None);
        assert_eq!(gate.on_frame(42, 30_500), None);
        assert_eq!(gate.flush(), Some((p3, a0)));
        assert_eq!(gate.flush(), None);
        assert_eq!(gate.on_frame(500, 31_000), None);
    }

    #[test]
    fn burst_queue_emits_f00_with_alias_and_cancels_cleanly() {
        let dir = PathBuf::from("shots");
        let mut q = BurstQueue::default();
        q.start(dir.clone(), "scene-02-beach".into(), 4);
        assert_eq!(
            q.next_shot(),
            Some((
                dir.join("scene-02-beach-f00.png"),
                Some(dir.join("scene-02-beach.png")),
            ))
        );
        assert_eq!(q.next_shot(), Some((dir.join("scene-02-beach-f01.png"), None)));
        assert_eq!(q.next_shot(), Some((dir.join("scene-02-beach-f02.png"), None)));
        assert_eq!(q.next_shot(), Some((dir.join("scene-02-beach-f03.png"), None)));
        assert_eq!(q.next_shot(), None);

        q.start(dir.clone(), "scene-03-early".into(), 4);
        assert!(q.next_shot().is_some());
        q.cancel();
        assert_eq!(q.next_shot(), None);
    }

    #[test]
    fn format_visual_txt_line_handles_pitch_presence() {
        let flat = format_visual_txt_line(
            "vice_beach",
            [1920.125, 650.5, 2.91],
            -90.0,
            0.02,
            (23 << 8) | 5,
            0x7C1C_4A13,
        );
        assert_eq!(
            flat,
            "vice_beach | 1920.125,650.500,2.910 | 270.0 | 23:05 | 0x7C1C4A13 | 0.0 | 0 | 0.5 | 0.5 | 4 | 2 | 5 | 0 | 55.0 | 2.4 | static"
        );
        let pitched = format_visual_txt_line(
            " ",
            [1.0, 2.0, 3.0],
            45.5,
            -12.5,
            (12 << 8) | 30,
            0x36A8_3D84,
        );
        assert_eq!(
            pitched,
            "spot | 1.000,2.000,3.000 | 45.5 | 12:30 | 0x36A83D84 | 0.0 | 0 | 0.5 | 0.5 | 4 | 2 | 5 | 0 | 55.0 | 2.4 | static | pitch:-12.5"
        );
    }

    #[test]
    fn parse_wait_bg_pso_accepts_truthy_values() {
        assert!(!parse_wait_bg_pso(None));
        assert!(!parse_wait_bg_pso(Some("")));
        assert!(!parse_wait_bg_pso(Some("0")));
        assert!(!parse_wait_bg_pso(Some("false")));
        assert!(!parse_wait_bg_pso(Some("off")));
        assert!(parse_wait_bg_pso(Some("1")));
        assert!(parse_wait_bg_pso(Some("true")));
        assert!(parse_wait_bg_pso(Some(" ON ")));
        assert!(parse_wait_bg_pso(Some("Yes")));
    }

    #[test]
    fn wait_for_bg_pso_drain_handles_immediate_wait_and_timeout() {
        // 1. Immediate pass when count is already 0.
        let mut feeds = 0u32;
        let mut sleeps = 0u32;
        let out_immediate = wait_for_bg_pso_drain(
            BG_PSO_WAIT_TIMEOUT,
            BG_PSO_POLL_INTERVAL,
            || 0,
            || feeds += 1,
            |_| sleeps += 1,
            || Duration::ZERO,
        );
        assert_eq!(
            out_immediate,
            BgPsoWaitOutcome { pending_at_end: 0, wait_ms: 0, timed_out: false, polls: 0 }
        );
        assert_eq!(feeds, 0);
        assert_eq!(sleeps, 0);

        // 2. Waits across 25 ms polls and feeds watchdog until drained to 0.
        let mut remaining = vec![4usize, 2, 1, 0].into_iter();
        let elapsed = std::cell::Cell::new(Duration::ZERO);
        let mut feeds = 0u32;
        let mut step_durations = Vec::new();
        let out_waited = wait_for_bg_pso_drain(
            BG_PSO_WAIT_TIMEOUT,
            BG_PSO_POLL_INTERVAL,
            || remaining.next().unwrap_or(0),
            || feeds += 1,
            |d| {
                step_durations.push(d);
                elapsed.set(elapsed.get() + d);
            },
            || elapsed.get(),
        );
        assert_eq!(
            out_waited,
            BgPsoWaitOutcome { pending_at_end: 0, wait_ms: 75, timed_out: false, polls: 3 }
        );
        assert_eq!(feeds, 3);
        assert_eq!(step_durations, vec![BG_PSO_POLL_INTERVAL; 3]);

        // 3. Caps at 45 s timeout when background compiles remain non-zero.
        let elapsed = std::cell::Cell::new(Duration::ZERO);
        let mut feeds = 0u32;
        let mut last_sleep = Duration::ZERO;
        let out_timeout = wait_for_bg_pso_drain(
            BG_PSO_WAIT_TIMEOUT,
            BG_PSO_POLL_INTERVAL,
            || 7,
            || feeds += 1,
            |d| {
                last_sleep = d;
                elapsed.set(elapsed.get() + d);
            },
            || elapsed.get(),
        );
        assert_eq!(out_timeout.pending_at_end, 7);
        assert_eq!(out_timeout.wait_ms, 45_000);
        assert!(out_timeout.timed_out);
        assert_eq!(out_timeout.polls, 1800);
        assert_eq!(feeds, 1800);
        assert_eq!(last_sleep, BG_PSO_POLL_INTERVAL);
    }
}
