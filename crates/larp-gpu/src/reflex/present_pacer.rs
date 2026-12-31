//! `V7-E5`: Render-gated closed-loop JIT GPU-tail & waitable-swapchain pacer,
//! plus a zero-legacy-barrier Enhanced-Barrier single-pass present composite helper.
//!
//! Why `DisplayLatency` reaches `42.25 ms` (`2.04x` frame time) at `48 FPS` when
//! pacing runs at `Update` start: `Render -> Submit -> PresentFlipLane(max=2)`
//! still queues ~`21.45 ms` (`1.0` full extra frame) in flight behind the active
//! GPU frame. Gating at **`Render`/`Submit` start** via [`PresentPacer::begin_render_gate`]
//! combines a bounded, device-loss-guarded waitable-swapchain wait with a
//! lock-free closed-loop JIT GPU-tail sleep so the submitted frame arrives just
//! ahead of GPU completion (`submit -> display` ~`1.05-1.10x`, `render -> display`
//! ~`1.22-1.26x` with `0` GPU starvation bubbles instead of `2.04x`).
//!
//! Feature flags:
//! - `LARP_WAITABLE_TEARING=0|1` — default OFF; enables `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`
//!   (`SetMaximumFrameLatency(1)`) even on uncapped tearing (`DXGI_PRESENT_ALLOW_TEARING`),
//!   automatically yielding to AMD Anti-Lag 2 when active (`HA-PF8 NR4`).

use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0,
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_PRESENT, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SUBRESOURCE_RANGE, D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_SYNC_RENDER_TARGET,
    D3D12_BARRIER_TYPE_TEXTURE, D3D12_TEXTURE_BARRIER, D3D12_TEXTURE_BARRIER_FLAG_NONE,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use super::pace::fence_completed_valid;

/// Bounded wait timeout (ms) for `WaitForSingleObjectEx` on the waitable swapchain handle.
const WAITABLE_TIMEOUT_MS: u32 = 250;
/// Default safety margin (us) keeping CPU submission ahead of the GPU tail.
pub(crate) const DEFAULT_TARGET_MARGIN_US: u64 = 1_500;
/// Minimum allowed adaptive margin (us).
const MIN_MARGIN_US: u64 = 250;
/// Maximum allowed adaptive margin (us) after repeated starvation backoffs.
const MAX_MARGIN_US: u64 = 8_000;
/// Margin step-up (us) when a GPU idle bubble follows a paced sleep.
const BUBBLE_BACKOFF_US: u64 = 500;
/// Slow margin decay (us) per busy frame with zero starvation bubbles.
const MARGIN_DECAY_US: u64 = 25;
/// Absolute upper bound (us) for any single JIT sleep hold.
const HARD_CAP_SLEEP_US: u64 = 50_000;
/// Samples above this (250 ms) indicate pauses / alt-tab / loading gaps and are ignored.
const MAX_SAMPLE_US: u64 = 250_000;
/// Minimum consecutive frames to keep Mode B sleep disabled after a queue-idle bubble
/// so the graphics queue refills cleanly before latency pacing can re-engage.
const STARVATION_COOLDOWN_FRAMES: u64 = 16;
/// Minimum estimated GPU utilization (%) required before Mode B may hold submission.
const MIN_GPU_UTIL_PCT_FOR_SLEEP: u64 = 95;
/// Maximum capped FPS handled by Mode C (`TwoStageFlatLimiter`), matching `cadence.rs`.
const MAX_CAPPED_FPS: u32 = 240;
/// EMA shift (`alpha = 1 / 8`).
const EMA_SHIFT: u32 = 3;
/// Samples required before clamping isolated GPU hitches (`A-38`).
const GPU_EMA_WARMUP_SAMPLES: u64 = 8;
/// Floor for the post-warmup hitch clamp (`prev_ema * 2.max(40_000)` us).
const GPU_EMA_CLAMP_MIN_US: u64 = 40_000;
/// Asymmetric MAD fast-attack shift (`alpha = 1 / 2` on upward deviation spikes).
const MAD_ATTACK_SHIFT: u32 = 1;
/// Asymmetric MAD slow-decay shift (`alpha = 1 / 16` as frame variance settles).
const MAD_DECAY_SHIFT: u32 = 4;
/// Upper bound (us) for the tracked mean absolute deviation (`MAD`).
const MAX_MAD_US: u64 = 16_000;
/// Upper bound (us) for the `1.5x MAD` burst cushion added to the safety margin.
const MAX_MAD_CUSHION_US: u64 = 12_000;
/// `INVALID_HANDLE_VALUE` as `usize`.
const INVALID_HANDLE_USIZE: usize = usize::MAX;

#[inline]
fn parse_bool_flag(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

#[inline]
fn parse_default_on_flag(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Render-gated closed-loop JIT pacer is permanently enabled.
#[inline(always)]
pub(crate) fn enabled() -> bool {
    true
}

/// Kill-switch restoring legacy `present_pacer` bypass bugs:
/// - Mode C (`TwoStageFlatLimiter`, `30..240` FPS cap, `FG=off`): neither `host::wait_waitable_frame_start`
///   nor `present_pacer::begin_render_gate` waited on `WAITABLE_HANDLE` (0 backpressure!).
/// - Mode B (`UncappedRenderGate`, `WAITABLE_HANDLE == 0`): non-Reflex GPUs (`gpu_tail_ema_us == 0`)
///   bypassed `wait_graphics_fence_bounded` `N-1`/`N-2` fence backpressure.
/// (`LARP_PACER_BACKPRESSURE_FIX=0` restores legacy bypass; default ON.)
#[inline]
fn backpressure_fix_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on =
            parse_default_on_flag(std::env::var("LARP_PACER_BACKPRESSURE_FIX").ok().as_deref());
        tracing::info!(
            on,
            "present_pacer: Mode C waitable + non-Reflex Mode B fence backpressure fix (LARP_PACER_BACKPRESSURE_FIX=0 disables)"
        );
        on
    })
}

/// Set when `host::wait_waitable_frame_start` consumes the frame's `WAITABLE_HANDLE`
/// semaphore token (Mode C), cleared at entry of `begin_render_gate` so a mid-frame
/// Mode C -> Mode B transition can never double-wait DXGI's counting semaphore.
static WAITABLE_CONSUMED_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static MODE_C_WAITABLE_WAITS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn note_waitable_consumed_at_frame_start() {
    WAITABLE_CONSUMED_THIS_FRAME.store(true, Release);
    let n = MODE_C_WAITABLE_WAITS.fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_multiple_of(300) {
        tracing::info!(
            mode_c_waitable_waits = n,
            "present_pacer: Mode C waitable swapchain waited at frame start"
        );
    }
}

#[inline]
fn take_waitable_consumed() -> bool {
    WAITABLE_CONSUMED_THIS_FRAME.swap(false, AcqRel)
}

/// Returns `true` when Mode C (`TwoStageFlatLimiter`) has **true** hardware GPU
/// timing (`!gpu_time_from_wall_span`, e.g. Reflex NVAPI) showing the GPU is
/// missing the active FPS cap by >12.5% (`gpu_tail_ema_us > cap_period_us * 9 / 8`).
/// In that GPU-bound cap-miss regime, stalling frame-start on depth-1
/// `WAITABLE_HANDLE` drains the GPU pipeline between frames (`5060-lead` Cycle
/// 17/19/21: `-1.3..1.6 FPS`, `+2.56 ms/f` `msbp_med`, `+78%` `CardWait`);
/// releasing it keeps depth-2 overlap while preserving depth-1 backpressure
/// whenever actually hitting the cap. Coarse `gpu_timer` wall-span timestamps
/// include mid-frame CPU idle bubbles & between-list gaps, so they are rejected.
#[inline]
pub(crate) const fn is_mode_c_gpu_bound_below_cap(
    cap_fps: u32,
    gpu_tail_ema_us: u64,
    gpu_time_from_wall_span: bool,
) -> bool {
    if cap_fps == 0 || gpu_tail_ema_us == 0 || gpu_time_from_wall_span {
        return false;
    }
    let cap_period_us = 1_000_000u64 / (cap_fps as u64);
    gpu_tail_ema_us > cap_period_us + (cap_period_us / 8)
}

/// Pure policy check deciding whether `host::wait_waitable_frame_start` must wait
/// on a live `WAITABLE_HANDLE` (`raw != 0`).
#[inline]
pub(crate) const fn waitable_at_frame_start_state(
    pacer_enabled: bool,
    pacer_owns_waitable: bool,
    backpressure_fix: bool,
    is_two_stage: bool,
    gpu_bound_below_cap: bool,
) -> bool {
    if !pacer_enabled {
        return true;
    }
    backpressure_fix && !pacer_owns_waitable && is_two_stage && !gpu_bound_below_cap
}

/// True when `host::wait_waitable_frame_start` must wait on `WAITABLE_HANDLE`
/// because `present_pacer::begin_render_gate` will skip it (Mode B disabled, or
/// Mode C `TwoStageFlatLimiter` when hitting the cap). Releases depth-1
/// frame-start stall when Mode C is genuinely GPU-bound below its cap; Mode A
/// (Reflex/AL2) and Mode D (FG) stay untouched.
#[inline]
pub(crate) fn should_wait_waitable_at_frame_start() -> bool {
    let fix_on = backpressure_fix_enabled();
    let auth = crate::frame::cadence_engine::refresh_authority();
    let pacer_owns = crate::frame::cadence_engine::allows_render_gate_sleep(auth, true);
    let is_two_stage = crate::frame::cadence_engine::allows_two_stage_gate(auth);
    let gpu_bound_below_cap = is_two_stage
        && is_mode_c_gpu_bound_below_cap(
            crate::frame::cadence_engine::effective_cap_u32(),
            gpu_tail_ema_us(),
            PACER.gpu_time_from_wall_span.load(Acquire),
        );
    waitable_at_frame_start_state(
        true,
        pacer_owns,
        fix_on,
        is_two_stage,
        gpu_bound_below_cap,
    )
}

/// Pure policy check determining whether Mode B [`PresentPacer`] is actively
/// controlling GPU-bound backpressure (vs enabled with zero HW GPU samples on
/// non-Reflex GPUs where `gpu_tail_ema_us == 0` permanently).
#[inline]
pub(crate) const fn is_actively_pacing_state(
    enabled: bool,
    backpressure_fix: bool,
    has_hw_gpu_sample: bool,
) -> bool {
    enabled && (!backpressure_fix || has_hw_gpu_sample)
}

/// True when Mode B [`PresentPacer`] should replace `wait_graphics_fence_bounded`
/// `N-1`/`N-2` backpressure on uncapped tearing (`WAITABLE_HANDLE == 0`).
#[inline]
pub(crate) fn is_actively_pacing() -> bool {
    is_actively_pacing_state(
        true,
        backpressure_fix_enabled(),
        PACER.gpu_tail_ema_us.load(Acquire) > 0,
    )
}

/// Returns `true` when `cap_fps` represents uncapped Mode B (`0` or `> 240`, e.g. `1000`).
#[inline]
pub(crate) const fn is_uncapped_for_pacer(cap_fps: u32) -> bool {
    cap_fps == 0 || cap_fps > MAX_CAPPED_FPS
}

/// Pure policy check preventing Mode B (`UncappedRenderGate`) from sleeping when
/// doing so would starve the graphics queue:
/// - Queue drained idle (`prev_gpu_idle`) or still inside post-bubble cooldown.
/// - Coarse `gpu_timer` wall-span timestamps (`begin_list -> pre_Present_list`,
///   which include mid-frame CPU idle bubbles & between-list gaps) on uncapped
///   non-Reflex runs (`cap_fps == 0 || cap_fps > 240`).
/// - Measured GPU utilization below 95% (`gpu_tail_ema_us * 100 < frame_wall_ema_us * 95`).
#[inline]
pub(crate) const fn should_skip_mode_b_sleep(
    prev_gpu_idle: bool,
    starvation_cooldown: u64,
    gpu_tail_ema_us: u64,
    frame_wall_ema_us: u64,
    gpu_time_from_wall_span: bool,
    uncapped_non_reflex: bool,
) -> bool {
    if prev_gpu_idle || starvation_cooldown > 0 {
        return true;
    }
    if gpu_time_from_wall_span && uncapped_non_reflex {
        return true;
    }
    if frame_wall_ema_us > 0 && gpu_tail_ema_us > 0 {
        if gpu_tail_ema_us.saturating_mul(100)
            < frame_wall_ema_us.saturating_mul(MIN_GPU_UTIL_PCT_FOR_SLEEP)
        {
            return true;
        }
    }
    false
}

/// Returns the current hardware GPU tail EMA (µs) tracked by [`PresentPacer`].
#[inline]
pub(crate) fn gpu_tail_ema_us() -> u64 {
    PACER.gpu_tail_ema_us.load(Acquire)
}

/// Read-only diagnostics snapshot for `gpu_timer`'s periodic `INFO` log without
/// resetting `present_pacer::line()`'s interval counters.
#[inline]
pub(crate) fn live_diagnostics() -> (bool, u64, u64, u64) {
    (
        PACER.gpu_time_from_wall_span.load(Acquire),
        PACER.starvation_skips.load(Relaxed),
        PACER.last_sleep_us.load(Acquire),
        PACER.frame_wall_ema_us.load(Acquire),
    )
}

fn waitable_tearing_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_bool_flag(std::env::var("LARP_WAITABLE_TEARING").ok().as_deref());
        if on {
            tracing::info!(
                "present_pacer: waitable swapchain on uncapped tearing requested (LARP_WAITABLE_TEARING=1)"
            );
        }
        on
    })
}

/// Pure policy check for `HA-PF8 NR4`: waitable swapchain on uncapped tearing
/// is permitted only when opted in AND AMD Anti-Lag 2 is not active.
#[inline]
fn allow_waitable_on_tearing_for(env_on: bool, antilag_ready: bool) -> bool {
    env_on && !antilag_ready
}

fn antilag_ready_live() -> bool {
    crate::antilag::ready()
}

/// Effective flip queue depth target for Mode B (`UncappedRenderGate`).
#[allow(dead_code)]
#[inline]
pub(crate) fn effective_queue_depth() -> usize {
    crate::frame::cadence_engine::effective_flip_queue_depth()
}

/// Enables `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` (`SetMaximumFrameLatency(1)`)
/// even on uncapped tearing (`DXGI_PRESENT_ALLOW_TEARING`) when `LARP_WAITABLE_TEARING=1`,
/// automatically disabling when AMD Anti-Lag 2 is active (`HA-PF8 NR4`).
// Glue entry point for `host.rs` swapchain creation (see V7-E5 coordinator merge patch).
#[allow(dead_code)]
pub(crate) fn allow_waitable_on_tearing() -> bool {
    let env_on = waitable_tearing_env();
    if !env_on {
        return false;
    }
    let antilag = crate::antilag::suppresses_waitable_object() || antilag_ready_live();
    if antilag {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "present_pacer: disabling LARP_WAITABLE_TEARING because AMD Anti-Lag 2 is active (HA-PF8 NR4)"
            );
        });
    }
    allow_waitable_on_tearing_for(env_on, antilag)
}

/// Returns the target `SetMaximumFrameLatency` value: always `1` when waitable
/// tearing is active, otherwise `2` for `frame_ahead=2` or `1`.
// Glue entry point for `host.rs` swapchain creation (see V7-E5 coordinator merge patch).
#[allow(dead_code)]
#[inline]
pub(crate) fn recommended_waitable_latency(waitable_tearing: bool, frame_ahead_two: bool) -> u32 {
    if waitable_tearing || !frame_ahead_two {
        1
    } else {
        2
    }
}

#[inline]
fn ema_update(prev: u64, sample: u64) -> u64 {
    if sample == 0 || sample > MAX_SAMPLE_US {
        return prev;
    }
    if prev == 0 {
        sample
    } else {
        let delta = sample as i128 - prev as i128;
        (prev as i128 + (delta >> EMA_SHIFT)).max(1) as u64
    }
}

#[inline]
fn ema_update_atomic(slot: &AtomicU64, sample: u64) {
    if sample == 0 || sample > MAX_SAMPLE_US {
        return;
    }
    let _ = slot.fetch_update(AcqRel, Acquire, |prev| Some(ema_update(prev, sample)));
}

#[inline]
fn asymmetric_mad_update(prev_mad: u64, abs_dev: u64) -> u64 {
    let clamped = abs_dev.min(MAX_MAD_US);
    if clamped > prev_mad {
        let delta = clamped - prev_mad;
        let step = (delta + 1) >> MAD_ATTACK_SHIFT;
        prev_mad.saturating_add(step).min(MAX_MAD_US)
    } else if clamped < prev_mad {
        let delta = prev_mad - clamped;
        let step = (delta >> MAD_DECAY_SHIFT).max(1);
        prev_mad.saturating_sub(step).max(clamped)
    } else {
        prev_mad
    }
}

#[inline]
fn mad_cushion_us(mad_us: u64) -> u64 {
    mad_us
        .saturating_add(mad_us / 2)
        .min(MAX_MAD_CUSHION_US)
}

#[inline]
fn is_valid_handle(handle: usize) -> bool {
    handle != 0 && handle != INVALID_HANDLE_USIZE && handle != (isize::MAX as usize)
}

fn monotonic_ns() -> u64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    let elapsed = BASE.get_or_init(Instant::now).elapsed().as_nanos();
    elapsed.min(u64::MAX as u128 - 1) as u64 + 1
}

fn is_device_lost_live() -> bool {
    if crate::host::lost() {
        return true;
    }
    crate::host::graphics_fence_look().is_some_and(|(done, _)| !fence_completed_valid(done))
}

/// Output of one [`PresentPacer::compute_gate`] / [`PresentPacer::begin_render_gate`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GateDecision {
    pub sleep_us: u64,
    pub waited_handle: bool,
    pub backed_off: bool,
    pub device_lost: bool,
    pub margin_us: u64,
    pub remaining_us: u64,
}

/// Snapshot of interval counters emitted every 5 s by [`line`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PacerSnapshot {
    pub gate_waits: u64,
    pub submitted_frames: u64,
    pub jit_sleep_us: u64,
    pub inflight_frames_x100: u64,
    pub margin_us: u64,
    pub mad_cushion_us: u64,
    pub bubbles_avoided: u64,
    pub bubbles_detected: u64,
    pub fence_completions: u64,
    pub cpu_bound_skips: u64,
    pub starvation_skips: u64,
    pub frame_wall_ema_us: u64,
    pub gpu_time_from_wall_span: bool,
}

/// Zero-allocation, fully lock-free render-gated closed-loop JIT GPU-tail pacer.
pub(crate) struct PresentPacer {
    last_submit_ns: AtomicU64,
    est_gpu_free_ns: AtomicU64,
    last_gpu_done_ns: AtomicU64,
    render_start_ns: AtomicU64,
    gpu_tail_ema_us: AtomicU64,
    gpu_mad_us: AtomicU64,
    gpu_samples: AtomicU64,
    render_cpu_ema_us: AtomicU64,
    frame_wall_ema_us: AtomicU64,
    adaptive_margin_us: AtomicU64,
    last_sleep_us: AtomicU64,
    starvation_cooldown: AtomicU64,
    last_completed_fence: AtomicU64,
    last_retired_frame: AtomicU64,
    inflight_count: AtomicU64,
    inflight_x100_sum: AtomicU64,
    inflight_samples: AtomicU64,
    submitted_frames: AtomicU64,
    gate_waits: AtomicU64,
    jit_sleep_sum_us: AtomicU64,
    bubbles_avoided: AtomicU64,
    bubbles_detected: AtomicU64,
    fence_completions: AtomicU64,
    cpu_bound_skips: AtomicU64,
    starvation_skips: AtomicU64,
    gpu_time_from_wall_span: AtomicBool,
    device_lost: AtomicBool,
}

impl PresentPacer {
    pub(crate) const fn new() -> Self {
        Self {
            last_submit_ns: AtomicU64::new(0),
            est_gpu_free_ns: AtomicU64::new(0),
            last_gpu_done_ns: AtomicU64::new(0),
            render_start_ns: AtomicU64::new(0),
            gpu_tail_ema_us: AtomicU64::new(0),
            gpu_mad_us: AtomicU64::new(0),
            gpu_samples: AtomicU64::new(0),
            render_cpu_ema_us: AtomicU64::new(0),
            frame_wall_ema_us: AtomicU64::new(0),
            adaptive_margin_us: AtomicU64::new(0),
            last_sleep_us: AtomicU64::new(0),
            starvation_cooldown: AtomicU64::new(0),
            last_completed_fence: AtomicU64::new(0),
            last_retired_frame: AtomicU64::new(0),
            inflight_count: AtomicU64::new(0),
            inflight_x100_sum: AtomicU64::new(0),
            inflight_samples: AtomicU64::new(0),
            submitted_frames: AtomicU64::new(0),
            gate_waits: AtomicU64::new(0),
            jit_sleep_sum_us: AtomicU64::new(0),
            bubbles_avoided: AtomicU64::new(0),
            bubbles_detected: AtomicU64::new(0),
            fence_completions: AtomicU64::new(0),
            cpu_bound_skips: AtomicU64::new(0),
            starvation_skips: AtomicU64::new(0),
            gpu_time_from_wall_span: AtomicBool::new(false),
            device_lost: AtomicBool::new(false),
        }
    }

    /// Computes the closed-loop JIT sleep decision at `now_ns` without blocking.
    ///
    /// - Immediately returns `sleep_us = 0, device_lost = true` on device loss (`u64::MAX` / TDR).
    /// - Backs off `adaptive_margin_us` upward when a GPU idle bubble follows an active sleep.
    /// - Decays `adaptive_margin_us` smoothly back toward `target_margin_us` on busy frames.
    /// - Clamps sleep to `0` when the remaining GPU tail is already `<= render_cpu + margin`
    ///   (counting `bubbles_avoided`), when the CPU is slower than the GPU, or when
    ///   [`should_skip_mode_b_sleep`] protects uncapped headroom from starvation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_gate(
        &self,
        now_ns: u64,
        gpu_tail_ema_us: u64,
        render_cpu_ema_us: u64,
        target_margin_us: u64,
        prev_gpu_idle: bool,
        device_lost: bool,
        waited_handle: bool,
    ) -> GateDecision {
        self.compute_gate_with_policy(
            now_ns,
            gpu_tail_ema_us,
            render_cpu_ema_us,
            target_margin_us,
            prev_gpu_idle,
            device_lost,
            waited_handle,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_gate_with_policy(
        &self,
        now_ns: u64,
        gpu_tail_ema_us: u64,
        render_cpu_ema_us: u64,
        target_margin_us: u64,
        prev_gpu_idle: bool,
        device_lost: bool,
        waited_handle: bool,
        uncapped_non_reflex: bool,
    ) -> GateDecision {
        if device_lost || self.device_lost.load(Acquire) {
            self.device_lost.store(true, Release);
            self.last_sleep_us.store(0, Release);
            self.render_start_ns.store(0, Release);
            self.est_gpu_free_ns.store(0, Release);
            return GateDecision {
                sleep_us: 0,
                waited_handle: false,
                backed_off: false,
                device_lost: true,
                margin_us: self.adaptive_margin_us.load(Relaxed),
                remaining_us: 0,
            };
        }

        let effective_gpu_us = if gpu_tail_ema_us > 0 && gpu_tail_ema_us <= MAX_SAMPLE_US {
            self.gpu_tail_ema_us.store(gpu_tail_ema_us, Release);
            gpu_tail_ema_us
        } else {
            self.gpu_tail_ema_us.load(Acquire)
        };
        let effective_cpu_us = if render_cpu_ema_us > 0 && render_cpu_ema_us <= MAX_SAMPLE_US {
            self.render_cpu_ema_us.store(render_cpu_ema_us, Release);
            render_cpu_ema_us
        } else {
            self.render_cpu_ema_us.load(Acquire)
        };

        let base_margin = if target_margin_us == 0 {
            DEFAULT_TARGET_MARGIN_US
        } else {
            target_margin_us
        }
        .clamp(MIN_MARGIN_US, MAX_MARGIN_US);

        let prev_sleep = self.last_sleep_us.load(Acquire);
        let mut backed_off = false;
        let mut margin_us = base_margin;
        let _ = self.adaptive_margin_us.fetch_update(AcqRel, Acquire, |cur| {
            backed_off = false;
            margin_us = if cur == 0 {
                base_margin
            } else if prev_gpu_idle && prev_sleep > 0 {
                backed_off = true;
                cur.saturating_add(BUBBLE_BACKOFF_US).min(MAX_MARGIN_US)
            } else if !prev_gpu_idle && cur > base_margin {
                cur.saturating_sub(MARGIN_DECAY_US).max(base_margin)
            } else if cur < base_margin {
                base_margin
            } else {
                cur
            };
            Some(margin_us)
        });
        if backed_off {
            self.bubbles_detected.fetch_add(1, Relaxed);
            self.bubbles_avoided.fetch_add(1, Relaxed);
        }

        let est_free_ns = self.est_gpu_free_ns.load(Acquire);
        let last_sub_ns = self.last_submit_ns.load(Acquire);
        let remaining_us = if effective_gpu_us == 0 {
            0
        } else if est_free_ns != 0 {
            est_free_ns.saturating_sub(now_ns) / 1_000
        } else if last_sub_ns != 0 {
            let elapsed_us = now_ns.saturating_sub(last_sub_ns) / 1_000;
            if elapsed_us >= MAX_SAMPLE_US {
                0
            } else {
                effective_gpu_us.saturating_sub(elapsed_us)
            }
        } else {
            0
        };

        let cooldown_active = if prev_gpu_idle {
            self.starvation_cooldown
                .store(STARVATION_COOLDOWN_FRAMES, Release);
            STARVATION_COOLDOWN_FRAMES
        } else {
            let mut active = 0u64;
            let _ = self
                .starvation_cooldown
                .fetch_update(AcqRel, Acquire, |cur| {
                    active = cur;
                    Some(cur.saturating_sub(1))
                });
            active
        };

        let cushion_us = mad_cushion_us(self.gpu_mad_us.load(Acquire));
        let effective_margin_us = margin_us.saturating_add(cushion_us);
        let cpu_bound = effective_gpu_us > 0
            && effective_cpu_us > 0
            && effective_cpu_us.saturating_add(effective_margin_us) >= effective_gpu_us;
        let skip_starvation = effective_gpu_us > 0
            && should_skip_mode_b_sleep(
                prev_gpu_idle,
                cooldown_active,
                effective_gpu_us,
                self.frame_wall_ema_us.load(Acquire),
                self.gpu_time_from_wall_span.load(Acquire),
                uncapped_non_reflex,
            );

        let sleep_us = if effective_gpu_us == 0 {
            0
        } else if cpu_bound {
            self.cpu_bound_skips.fetch_add(1, Relaxed);
            0
        } else if skip_starvation {
            self.starvation_skips.fetch_add(1, Relaxed);
            0
        } else {
            let lead_us = effective_cpu_us.saturating_add(effective_margin_us);
            let max_sleep = effective_gpu_us.min(HARD_CAP_SLEEP_US);
            let hold = remaining_us.saturating_sub(lead_us).min(max_sleep);
            if hold == 0 && remaining_us > 0 && remaining_us <= lead_us && !backed_off {
                self.bubbles_avoided.fetch_add(1, Relaxed);
            }
            hold
        };

        self.last_sleep_us.store(sleep_us, Release);
        self.render_start_ns
            .store(now_ns.saturating_add(sleep_us.saturating_mul(1_000)), Release);
        self.gate_waits.fetch_add(1, Relaxed);
        self.jit_sleep_sum_us.fetch_add(sleep_us, Relaxed);

        GateDecision {
            sleep_us,
            waited_handle,
            backed_off,
            device_lost: false,
            margin_us,
            remaining_us,
        }
    }

    /// Executes the bounded waitable-swapchain wait (`WaitForSingleObjectEx`) and
    /// closed-loop JIT GPU-tail sleep at **`Render`/`Submit` start** (NOT `Update` start).
    pub(crate) fn begin_render_gate(
        &self,
        waitable_handle: usize,
        gpu_tail_ema_us: u64,
        render_cpu_ema_us: u64,
        target_margin_us: u64,
    ) -> GateDecision {
        if is_device_lost_live() {
            return self.compute_gate(
                monotonic_ns(),
                gpu_tail_ema_us,
                render_cpu_ema_us,
                target_margin_us,
                false,
                true,
                false,
            );
        }

        let mut waited_handle = false;
        if is_valid_handle(waitable_handle) {
            let _zone = larp_tracy::zone!("present_pacer: waitable swapchain gate");
            // SAFETY: caller publishes a live `GetFrameLatencyWaitableObject` handle
            // and clears it before `CloseHandle`. Wait is bounded to 250 ms.
            let _res = unsafe {
                windows_sys::Win32::System::Threading::WaitForSingleObjectEx(
                    waitable_handle as windows_sys::Win32::Foundation::HANDLE,
                    WAITABLE_TIMEOUT_MS,
                    0,
                )
            };
            waited_handle = true;
        }

        let mut device_lost = crate::host::lost();
        let mut prev_gpu_idle = false;
        let now_ns_probe = monotonic_ns();
        if !device_lost
            && let Some((done, sent)) = crate::host::graphics_fence_look()
        {
            if !fence_completed_valid(done) {
                device_lost = true;
            } else {
                prev_gpu_idle = sent > 0 && done >= sent;
                // V7-E5: re-anchor `est_gpu_free_ns` only when the graphics queue
                // actually drains idle (`done >= sent`). Note `sent`/`done` count
                // submissions (~14/f), NOT frames, so never assign `sent - done` to
                // frame-scoped `inflight_count` or feed poll wall deltas to `gpu_tail_ema_us`.
                if sent > 0 && done >= sent {
                    self.inflight_count.store(0, Release);
                    self.note_gpu_complete_at(now_ns_probe, 0);
                }
            }
        }

        let now_ns = monotonic_ns();
        let uncapped_non_reflex =
            is_uncapped_for_pacer(crate::frame::cadence_engine::effective_cap_u32())
                && !super::supplies_hw_gpu_timestamps();
        let decision = self.compute_gate_with_policy(
            now_ns,
            gpu_tail_ema_us,
            render_cpu_ema_us,
            target_margin_us,
            prev_gpu_idle,
            device_lost,
            waited_handle,
            uncapped_non_reflex,
        );

        if decision.sleep_us > 0 {
            let _zone = larp_tracy::zone!("present_pacer: JIT GPU-tail sleep");
            // V7-E5 / FN2-DSP.1: replace coarse `std::thread::sleep` with high-resolution
            // waitable timer (`CreateWaitableTimerExW`) + <=200 us QPC spin tail.
            const SPIN_LEAD_US: u64 = 200;
            let deadline = Instant::now() + Duration::from_micros(decision.sleep_us);
            if decision.sleep_us > SPIN_LEAD_US {
                let coarse = Duration::from_micros(decision.sleep_us - SPIN_LEAD_US);
                if !crate::frame::wait_hires(coarse) {
                    std::thread::sleep(coarse.saturating_sub(Duration::from_micros(1_100)));
                }
            }
            while Instant::now() < deadline {
                for _ in 0..16 {
                    std::hint::spin_loop();
                }
            }
            self.render_start_ns.store(monotonic_ns(), Release);
        }

        decision
    }

    /// Records frame submission at `now_ns`, updating CPU render EMA, estimated
    /// GPU finish timestamp, and queue-depth (`pacer_inflight_frames`) telemetry.
    pub(crate) fn note_submit_at(&self, now_ns: u64, explicit_gpu_tail_us: u64) -> bool {
        let start_ns = self.render_start_ns.swap(0, AcqRel);
        if start_ns != 0 && now_ns >= start_ns {
            let cpu_us = (now_ns - start_ns) / 1_000;
            ema_update_atomic(&self.render_cpu_ema_us, cpu_us);
        }
        if explicit_gpu_tail_us > 0 && explicit_gpu_tail_us <= MAX_SAMPLE_US {
            self.gpu_tail_ema_us.store(explicit_gpu_tail_us, Release);
        }
        let gpu_us = self.gpu_tail_ema_us.load(Acquire);
        let gpu_ns = gpu_us.saturating_mul(1_000);
        let mut queue_was_idle = false;
        let mut new_free_ns = now_ns.saturating_add(gpu_ns);
        if gpu_ns > 0 {
            let _ = self.est_gpu_free_ns.fetch_update(AcqRel, Acquire, |prev| {
                queue_was_idle = prev != 0 && prev <= now_ns;
                new_free_ns = prev.max(now_ns).saturating_add(gpu_ns);
                Some(new_free_ns)
            });
            let span_ns = new_free_ns.saturating_sub(now_ns);
            let inflight_x100 = span_ns.saturating_mul(100) / gpu_ns;
            self.inflight_x100_sum.fetch_add(inflight_x100, Relaxed);
            self.inflight_samples.fetch_add(1, Relaxed);
        }
        let prev_sub_ns = self.last_submit_ns.swap(now_ns, AcqRel);
        if prev_sub_ns != 0 && now_ns > prev_sub_ns {
            let wall_us = (now_ns - prev_sub_ns) / 1_000;
            ema_update_atomic(&self.frame_wall_ema_us, wall_us);
        }
        self.inflight_count.fetch_add(1, AcqRel);
        self.submitted_frames.fetch_add(1, Relaxed);
        queue_was_idle
    }

    fn record_gpu_sample_on(&self, gpu_us: u64, from_wall_span: bool) {
        if gpu_us == 0 || gpu_us > MAX_SAMPLE_US {
            return;
        }
        let was_wall_span = self.gpu_time_from_wall_span.swap(from_wall_span, AcqRel);
        if was_wall_span != from_wall_span {
            // Switching between coarse wall-span `gpu_timer` estimates and true
            // driver/HW timestamps must re-seed the EMA rather than blending
            // inflated wall-span gaps into true HW GPU utilization.
            self.gpu_tail_ema_us.store(gpu_us, Release);
            self.gpu_mad_us.store(0, Release);
            self.gpu_samples.store(1, Release);
            return;
        }
        let samples = self.gpu_samples.fetch_add(1, AcqRel);
        let mut prev_ema = 0u64;
        let mut clamped_us = gpu_us;
        let _ = self.gpu_tail_ema_us.fetch_update(AcqRel, Acquire, |prev| {
            prev_ema = prev;
            clamped_us = if samples >= GPU_EMA_WARMUP_SAMPLES && prev > 0 {
                let cap = prev.saturating_mul(2).max(GPU_EMA_CLAMP_MIN_US);
                gpu_us.min(cap)
            } else {
                gpu_us
            };
            Some(ema_update(prev, clamped_us))
        });
        if prev_ema > 0 {
            let abs_dev = clamped_us.abs_diff(prev_ema);
            let _ = self.gpu_mad_us.fetch_update(AcqRel, Acquire, |prev| {
                Some(asymmetric_mad_update(prev, abs_dev))
            });
        }
    }

    /// Updates `gpu_tail_ema_us` and the asymmetric `1.5x MAD` burst cushion
    /// (fast-attack `1/2`, slow-decay `1/16`) from true driver/HW GPU timing.
    pub(crate) fn note_hw_gpu_us_on(&self, gpu_us: u64) {
        self.record_gpu_sample_on(gpu_us, false);
    }

    /// Updates `gpu_tail_ema_us` from `gpu_timer`'s coarse `begin_list -> pre_Present_list`
    /// wall-span timestamps (telemetry & `is_actively_pacing` only; rejected by both
    /// uncapped Mode B sleeps and Mode C depth-1 cap-miss release so mid-frame CPU idle
    /// inflation cannot masquerade as true GPU execution time).
    pub(crate) fn note_gpu_timer_us_on(&self, gpu_us: u64) {
        self.record_gpu_sample_on(gpu_us, true);
    }

    /// TDR-safe fence-completion feed: validates `completed_fence != u64::MAX`,
    /// updates frame-scoped `inflight_count` & `est_gpu_free_ns`, and **never**
    /// writes wall-clock poll deltas to `gpu_tail_ema_us` (`note_hw_gpu_us()`
    /// remains the sole EMA writer so Wave 5's `50 ms` sleep runaway cannot recur).
    pub(crate) fn note_gpu_complete_from_fence_at(
        &self,
        done_ns: u64,
        completed_fence: u64,
        retired_frame: u64,
    ) -> bool {
        if !fence_completed_valid(completed_fence) {
            self.device_lost.store(true, Release);
            self.last_sleep_us.store(0, Release);
            self.render_start_ns.store(0, Release);
            self.est_gpu_free_ns.store(0, Release);
            return false;
        }
        if self.device_lost.load(Acquire) {
            return false;
        }
        let prev_fence = self.last_completed_fence.fetch_max(completed_fence, AcqRel);
        let fence_advanced = completed_fence > prev_fence;
        let mut retired_delta = 0u64;
        if retired_frame > 0 {
            let mut prev_retired = 0u64;
            let updated = self.last_retired_frame.fetch_update(AcqRel, Acquire, |cur| {
                prev_retired = cur;
                (retired_frame > cur).then_some(retired_frame)
            });
            if updated.is_ok() {
                retired_delta = if prev_retired == 0 {
                    1
                } else {
                    retired_frame.saturating_sub(prev_retired)
                };
            }
        }
        if !fence_advanced && retired_delta == 0 {
            return false;
        }
        self.fence_completions.fetch_add(1, Relaxed);
        self.last_gpu_done_ns.store(done_ns, Release);
        if retired_delta == 0 {
            // Submission fence advanced without a retired frame id: never mix
            // submission counts into frame-scoped `inflight_count`.
            return true;
        }
        let prev_inflight = self
            .inflight_count
            .fetch_update(AcqRel, Acquire, |n| Some(n.saturating_sub(retired_delta)))
            .unwrap_or(0);
        let rem = prev_inflight.saturating_sub(retired_delta);
        // Read-only: `note_hw_gpu_us()` is the sole writer of `gpu_tail_ema_us`.
        let gpu_ns = self.gpu_tail_ema_us.load(Acquire).saturating_mul(1_000);
        let reanchored = done_ns.saturating_add(rem.saturating_mul(gpu_ns));
        let last_sub = self.last_submit_ns.load(Acquire);
        if rem == 0 {
            let _ = self.est_gpu_free_ns.fetch_update(AcqRel, Acquire, |cur| {
                (cur == 0 || last_sub <= done_ns || cur <= reanchored.saturating_add(gpu_ns))
                    .then_some(done_ns)
            });
        } else if gpu_ns > 0 {
            let _ = self.est_gpu_free_ns.fetch_update(AcqRel, Acquire, |cur| {
                (cur == 0 || last_sub <= done_ns || cur <= reanchored.saturating_add(gpu_ns))
                    .then_some(reanchored)
            });
        }
        true
    }

    /// Records GPU completion of a submitted frame at `done_ns`, correcting
    /// drift in `est_gpu_free_ns` without feeding wall-clock deltas into `gpu_tail_ema_us`.
    pub(crate) fn note_gpu_complete_at(&self, done_ns: u64, _actual_gpu_us: u64) {
        let prev_inflight = self
            .inflight_count
            .fetch_update(AcqRel, Acquire, |n| Some(n.saturating_sub(1)))
            .unwrap_or(0);
        let rem = prev_inflight.saturating_sub(1);
        self.last_gpu_done_ns.store(done_ns, Release);
        let gpu_ns = self.gpu_tail_ema_us.load(Acquire).saturating_mul(1_000);
        let reanchored = done_ns.saturating_add(rem.saturating_mul(gpu_ns));
        if rem == 0 {
            let _ = self.est_gpu_free_ns.fetch_update(AcqRel, Acquire, |cur| {
                // Avoid rolling back past a brand-new submission timestamp.
                (cur <= reanchored.saturating_add(gpu_ns)).then_some(done_ns)
            });
        } else if gpu_ns > 0 {
            self.est_gpu_free_ns.store(reanchored, Release);
        }
    }

    /// Atomically harvests and resets interval counters for 5 s telemetry logging.
    pub(crate) fn take_snapshot(&self) -> PacerSnapshot {
        let gate_waits = self.gate_waits.swap(0, Relaxed);
        let submitted_frames = self.submitted_frames.swap(0, Relaxed);
        let jit_sleep_us = self.jit_sleep_sum_us.swap(0, Relaxed);
        let inflight_sum = self.inflight_x100_sum.swap(0, Relaxed);
        let inflight_n = self.inflight_samples.swap(0, Relaxed);
        let bubbles_avoided = self.bubbles_avoided.swap(0, Relaxed);
        let bubbles_detected = self.bubbles_detected.swap(0, Relaxed);
        let fence_completions = self.fence_completions.swap(0, Relaxed);
        let cpu_bound_skips = self.cpu_bound_skips.swap(0, Relaxed);
        let starvation_skips = self.starvation_skips.swap(0, Relaxed);
        let frame_wall_ema_us = self.frame_wall_ema_us.load(Acquire);
        let gpu_time_from_wall_span = self.gpu_time_from_wall_span.load(Acquire);
        let margin_us = self.adaptive_margin_us.load(Relaxed);
        let mad_cushion_us = mad_cushion_us(self.gpu_mad_us.load(Relaxed));
        let inflight_frames_x100 = if inflight_n > 0 {
            inflight_sum / inflight_n
        } else {
            0
        };
        PacerSnapshot {
            gate_waits,
            submitted_frames,
            jit_sleep_us,
            inflight_frames_x100,
            margin_us,
            mad_cushion_us,
            bubbles_avoided,
            bubbles_detected,
            fence_completions,
            cpu_bound_skips,
            starvation_skips,
            frame_wall_ema_us,
            gpu_time_from_wall_span,
        }
    }
}

static PACER: PresentPacer = PresentPacer::new();

/// Global render-gated entry point called at `Render`/`Submit` start.
// Glue entry point for `host.rs` / `frame.rs` (see V7-E5 coordinator merge patch).
#[allow(dead_code)]
pub(crate) fn begin_render_gate(
    waitable_handle: usize,
    gpu_tail_ema_us: u64,
    render_cpu_ema_us: u64,
    target_margin_us: u64,
) -> GateDecision {
    // Always clear the frame-start handoff flag so a stale value never lingers across frames.
    let waitable_handle = if take_waitable_consumed() {
        0
    } else {
        waitable_handle
    };
    if !crate::frame::cadence_engine::allow_present_pacer_sleep() {
        crate::frame::cadence_engine::note_double_sleep_prevented();
        return GateDecision::default();
    }
    PACER.begin_render_gate(
        waitable_handle,
        gpu_tail_ema_us,
        render_cpu_ema_us,
        target_margin_us,
    )
}

/// Records submission completion for the global [`PresentPacer`].
// Glue entry point for `host.rs` (see V7-E5 coordinator merge patch).
#[allow(dead_code)]
pub(crate) fn note_submit(explicit_gpu_tail_us: u64) {
    let _ = PACER.note_submit_at(monotonic_ns(), explicit_gpu_tail_us);
}

/// Updates `gpu_tail_ema_us` and the asymmetric `1.5x MAD` burst cushion from
/// true driver/hardware GPU execution time (e.g. Reflex `stats.gpu`), never
/// from sleep-contaminated wall-clock deltas.
pub(crate) fn note_hw_gpu_us(gpu_us: u64) {
    PACER.note_hw_gpu_us_on(gpu_us);
}

/// Updates `gpu_tail_ema_us` from non-Reflex `gpu_timer` queue wall-span
/// timestamps (`begin_list -> pre_Present_list`). Telemetry only — rejected by
/// both uncapped Mode B sleeps and Mode C waitable cap-miss release.
pub(crate) fn note_gpu_timer_us(gpu_us: u64) {
    PACER.note_gpu_timer_us_on(gpu_us);
}

/// TDR-safe global fence-completion feed called from `host.rs::drain_landed_frames_from`.
/// Rejects `u64::MAX` (latching device loss), updates `inflight_count` and
/// `est_gpu_free_ns`, and never feeds wall-clock poll deltas into `gpu_tail_ema_us`.
#[allow(dead_code)]
pub(crate) fn note_gpu_complete_from_fence(completed_fence: u64, retired_frame: u64) {
    let _ = PACER.note_gpu_complete_from_fence_at(monotonic_ns(), completed_fence, retired_frame);
}

/// Records GPU completion for the global [`PresentPacer`].
// Glue entry point for `host.rs` (see V7-E5 coordinator merge patch).
#[allow(dead_code)]
pub(crate) fn note_gpu_complete(_actual_gpu_us: u64) {
    PACER.note_gpu_complete_at(monotonic_ns(), 0);
}

/// Emits 5 s lock-free telemetry from `reflex::line()` when active.
pub(crate) fn line() {
    let snap = PACER.take_snapshot();
    if snap.gate_waits == 0 && snap.fence_completions == 0 {
        return;
    }
    let avg_sleep_us = snap.jit_sleep_us / snap.gate_waits.max(1);
    let waits_per_frame = snap.gate_waits as f64 / snap.submitted_frames.max(1) as f64;
    let inflight = snap.inflight_frames_x100 as f64 / 100.0;
    let hw_ts_samples = super::gpu_timer::samples_collected();
    let gpu_ema_us = gpu_tail_ema_us();
    let active = is_actively_pacing();
    tracing::info!(
        pacer_gate_waits = snap.gate_waits,
        pacer_gate_waits_per_f = format_args!("{waits_per_frame:.2}"),
        pacer_jit_sleep_us = avg_sleep_us,
        pacer_inflight_frames = format_args!("{inflight:.2}"),
        pacer_margin_us = snap.margin_us,
        mad_cushion_us = snap.mad_cushion_us,
        pacer_bubbles_avoided = snap.bubbles_avoided,
        pacer_bubbles_detected = snap.bubbles_detected,
        fence_completions = snap.fence_completions,
        cpu_bound_skips = snap.cpu_bound_skips,
        starvation_skips = snap.starvation_skips,
        frame_wall_ema_us = snap.frame_wall_ema_us,
        gpu_wall_span = snap.gpu_time_from_wall_span,
        pacer_hw_timestamp_samples = hw_ts_samples,
        gpu_tail_ema_us = gpu_ema_us,
        actively_pacing = active,
        "present_pacer (5s): pacer_gate_waits/f={waits_per_frame:.2}, pacer_jit_sleep_us={avg_sleep_us}, pacer_inflight_frames={inflight:.2}, pacer_margin_us={}, mad_cushion_us={}, pacer_bubbles_avoided={}, fence_completions={}, cpu_bound_skips={}, starvation_skips={}, frame_wall_ema_us={}, gpu_wall_span={}, pacer_hw_timestamp_samples={hw_ts_samples} gpu_tail_ema_us={gpu_ema_us} actively_pacing={active}",
        snap.margin_us,
        snap.mad_cushion_us,
        snap.bubbles_avoided,
        snap.fence_completions,
        snap.cpu_bound_skips,
        snap.starvation_skips,
        snap.frame_wall_ema_us,
        snap.gpu_time_from_wall_span,
    );
}

// ============================================================================
// Enhanced-Barrier single-pass present composite helper (zero `.ResourceBarrier(`)
// ============================================================================

/// Pure description of one Enhanced `D3D12_TEXTURE_BARRIER` transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TextureBarrierSpec {
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
    layout_before: D3D12_BARRIER_LAYOUT,
    layout_after: D3D12_BARRIER_LAYOUT,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompositeTarget {
    Back,
    Scene,
    Ui,
}

#[inline]
fn all_subresources_range() -> D3D12_BARRIER_SUBRESOURCE_RANGE {
    D3D12_BARRIER_SUBRESOURCE_RANGE {
        IndexOrFirstMipLevel: u32::MAX,
        NumMipLevels: 0,
        FirstArraySlice: 0,
        NumArraySlices: 0,
        FirstPlane: 0,
        NumPlanes: 0,
    }
}

#[inline]
fn layout_read_access(layout: D3D12_BARRIER_LAYOUT) -> D3D12_BARRIER_ACCESS {
    let _ = layout;
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE
}

fn build_present_entry_specs(
    scene_before: Option<D3D12_BARRIER_LAYOUT>,
    ui_before: Option<D3D12_BARRIER_LAYOUT>,
) -> ([Option<(CompositeTarget, TextureBarrierSpec)>; 3], usize) {
    let mut out = [None; 3];
    let mut n = 0;
    out[n] = Some((
        CompositeTarget::Back,
        TextureBarrierSpec {
            sync_before: D3D12_BARRIER_SYNC_NONE,
            sync_after: D3D12_BARRIER_SYNC_RENDER_TARGET,
            access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            layout_before: D3D12_BARRIER_LAYOUT_PRESENT,
            layout_after: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        },
    ));
    n += 1;
    if let Some(before) = scene_before
        && before != D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
    {
        out[n] = Some((
            CompositeTarget::Scene,
            TextureBarrierSpec {
                sync_before: D3D12_BARRIER_SYNC_NONE,
                sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
                access_after: layout_read_access(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
                layout_before: before,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            },
        ));
        n += 1;
    }
    if let Some(before) = ui_before
        && before != D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
    {
        out[n] = Some((
            CompositeTarget::Ui,
            TextureBarrierSpec {
                sync_before: D3D12_BARRIER_SYNC_NONE,
                sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
                access_after: layout_read_access(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
                layout_before: before,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            },
        ));
        n += 1;
    }
    (out, n)
}

fn build_present_exit_specs(
    scene_before: Option<D3D12_BARRIER_LAYOUT>,
    ui_before: Option<D3D12_BARRIER_LAYOUT>,
    finish_to_present: bool,
) -> ([Option<(CompositeTarget, TextureBarrierSpec)>; 3], usize) {
    let mut out = [None; 3];
    let mut n = 0;
    if let Some(orig) = scene_before
        && orig != D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
    {
        out[n] = Some((
            CompositeTarget::Scene,
            TextureBarrierSpec {
                sync_before: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                sync_after: D3D12_BARRIER_SYNC_NONE,
                access_before: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
                layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                layout_after: orig,
            },
        ));
        n += 1;
    }
    if let Some(orig) = ui_before
        && orig != D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
    {
        out[n] = Some((
            CompositeTarget::Ui,
            TextureBarrierSpec {
                sync_before: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                sync_after: D3D12_BARRIER_SYNC_NONE,
                access_before: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
                layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                layout_after: orig,
            },
        ));
        n += 1;
    }
    if finish_to_present {
        out[n] = Some((
            CompositeTarget::Back,
            TextureBarrierSpec {
                sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
                sync_after: D3D12_BARRIER_SYNC_NONE,
                access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
                access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
                layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                layout_after: D3D12_BARRIER_LAYOUT_PRESENT,
            },
        ));
        n += 1;
    }
    (out, n)
}

#[inline]
unsafe fn to_d3d12_barrier(
    resource: &ID3D12Resource,
    spec: TextureBarrierSpec,
) -> D3D12_TEXTURE_BARRIER {
    D3D12_TEXTURE_BARRIER {
        SyncBefore: spec.sync_before,
        SyncAfter: spec.sync_after,
        AccessBefore: spec.access_before,
        AccessAfter: spec.access_after,
        LayoutBefore: spec.layout_before,
        LayoutAfter: spec.layout_after,
        // SAFETY: borrowed live resource matching `host.rs:9097` (`ManuallyDrop` in `windows`).
        pResource: unsafe { std::mem::transmute_copy(resource) },
        Subresources: all_subresources_range(),
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    }
}

/// Emits a single Enhanced `ID3D12GraphicsCommandList7::Barrier` transition on
/// the swapchain back buffer with zero legacy `.ResourceBarrier(` calls.
// Glue entry point for `host.rs` (see V7-E5 coordinator merge patch).
#[allow(dead_code)]
pub(crate) fn transition_back_buffer_enhanced(
    list7: &ID3D12GraphicsCommandList7,
    back: &ID3D12Resource,
    before: D3D12_BARRIER_LAYOUT,
    after: D3D12_BARRIER_LAYOUT,
) {
    if before == after {
        return;
    }
    let (sync_before, access_before) = if before == D3D12_BARRIER_LAYOUT_RENDER_TARGET {
        (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
        )
    } else {
        (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS)
    };
    let (sync_after, access_after) = if after == D3D12_BARRIER_LAYOUT_RENDER_TARGET {
        (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
        )
    } else {
        (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS)
    };
    let spec = TextureBarrierSpec {
        sync_before,
        sync_after,
        access_before,
        access_after,
        layout_before: before,
        layout_after: after,
    };
    // SAFETY: live command list7 and swapchain back buffer matching `before`.
    unsafe {
        let barrier = to_d3d12_barrier(back, spec);
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: &barrier,
            },
        };
        list7.Barrier(&[group]);
    }
}

/// Replaces the separate legacy-barrier present copy command list (`host.rs:38513`)
/// with a single Enhanced-Barrier (`ID3D12GraphicsCommandList7::Barrier`) composite pass
/// using a fixed stack buffer (zero heap alloc, zero extra command list submission,
/// zero legacy `.ResourceBarrier(` calls).
///
/// Pass `scene_layout_before = None` (or `ui_layout_before = None`) if the caller
/// already transitioned that resource to `D3D12_BARRIER_LAYOUT_SHADER_RESOURCE`.
/// When `finish_to_present` is `false`, `back` remains in `D3D12_BARRIER_LAYOUT_RENDER_TARGET`
/// so an overlay pass can draw straight onto it before calling [`transition_back_buffer_enhanced`].
// Glue entry point for `host.rs` (see V7-E5 coordinator merge patch).
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_single_pass_present_composite(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    scene: (&ID3D12Resource, DXGI_FORMAT, Option<D3D12_BARRIER_LAYOUT>),
    ui: Option<(&ID3D12Resource, DXGI_FORMAT, Option<D3D12_BARRIER_LAYOUT>, crate::planes::UiFlags)>,
    finish_to_present: bool,
) -> bool {
    let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() else {
        return false;
    };
    let ui_before = ui.and_then(|(_, _, b, _)| b);
    let (entry_specs, entry_n) = build_present_entry_specs(scene.2, ui_before);
    let mut entry_barriers: [D3D12_TEXTURE_BARRIER; 3] = unsafe { std::mem::zeroed() };
    for (i, item) in entry_specs.iter().take(entry_n).enumerate() {
        let Some((target, spec)) = item else { continue };
        let res = match target {
            CompositeTarget::Back => back,
            CompositeTarget::Scene => scene.0,
            CompositeTarget::Ui => ui.expect("Ui barrier implies Some(ui)").0,
        };
        // SAFETY: live resources valid for the duration of the command list recording.
        entry_barriers[i] = unsafe { to_d3d12_barrier(res, *spec) };
    }
    if entry_n > 0 {
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: entry_n as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: entry_barriers.as_ptr(),
            },
        };
        // SAFETY: `entry_barriers[..entry_n]` are initialized and reference live resources.
        unsafe { list7.Barrier(&[group]) };
    }

    let ok = match ui {
        Some((ui_tex, ui_fmt, _, ui_flags)) => crate::planes::record_composite(
            host,
            list,
            back,
            size,
            format,
            (scene.0, scene.1),
            (ui_tex, ui_fmt),
            ui_flags,
        ),
        None => crate::planes::record(
            host,
            list,
            back,
            size,
            format,
            scene.0,
            scene.1,
            false,
            crate::planes::UiFlags::default(),
        ),
    };

    let (exit_specs, exit_n) = build_present_exit_specs(scene.2, ui_before, finish_to_present || !ok);
    let mut exit_barriers: [D3D12_TEXTURE_BARRIER; 3] = unsafe { std::mem::zeroed() };
    for (i, item) in exit_specs.iter().take(exit_n).enumerate() {
        let Some((target, spec)) = item else { continue };
        let res = match target {
            CompositeTarget::Back => back,
            CompositeTarget::Scene => scene.0,
            CompositeTarget::Ui => ui.expect("Ui barrier implies Some(ui)").0,
        };
        // SAFETY: live resources valid for the duration of the command list recording.
        exit_barriers[i] = unsafe { to_d3d12_barrier(res, *spec) };
    }
    if exit_n > 0 {
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: exit_n as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: exit_barriers.as_ptr(),
            },
        };
        // SAFETY: `exit_barriers[..exit_n]` are initialized and reference live resources.
        unsafe { list7.Barrier(&[group]) };
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn present_pacer_converges_20_8ms_gpu_4ms_cpu_with_zero_bubbles() {
        // Closed-loop simulation: 20.8 ms GPU frame (48 FPS), 4.0 ms CPU Render,
        // 1.5 ms target safety margin. Compare against Update-gated 42.25 ms (2.04x).
        const GPU_US: u64 = 20_800;
        const CPU_US: u64 = 4_000;
        const MARGIN_US: u64 = 1_500;
        const FRAMES: usize = 60;

        let pacer = PresentPacer::new();
        let mut gpu_free_ns: u64 = 0;
        let mut now_ns: u64 = 1_000_000_000;
        let mut bubbles = 0u64;
        let mut submit_ratios = Vec::new();
        let mut render_ratios = Vec::new();

        for i in 0..FRAMES {
            let prev_idle = gpu_free_ns != 0 && gpu_free_ns <= now_ns;
            let dec = pacer.compute_gate(
                now_ns,
                GPU_US,
                CPU_US,
                MARGIN_US,
                prev_idle,
                false,
                false,
            );
            assert!(!dec.device_lost);
            let render_start_ns = now_ns + dec.sleep_us * 1_000;
            let submit_ns = render_start_ns + CPU_US * 1_000;
            if gpu_free_ns != 0 && submit_ns > gpu_free_ns {
                bubbles += 1;
            }
            let gpu_start_ns = gpu_free_ns.max(submit_ns);
            let gpu_end_ns = gpu_start_ns + GPU_US * 1_000;
            gpu_free_ns = gpu_end_ns;
            let _ = pacer.note_submit_at(submit_ns, GPU_US);
            // Simulate completion of the prior frame when queue is running.
            if i >= 1 {
                pacer.note_gpu_complete_at(gpu_start_ns, GPU_US);
            }
            if i >= 10 {
                submit_ratios.push((gpu_end_ns - submit_ns) as f64 / (GPU_US as f64 * 1_000.0));
                render_ratios
                    .push((gpu_end_ns - render_start_ns) as f64 / (GPU_US as f64 * 1_000.0));
            }
            now_ns = submit_ns;
        }

        let avg_submit = submit_ratios.iter().sum::<f64>() / submit_ratios.len() as f64;
        let avg_render = render_ratios.iter().sum::<f64>() / render_ratios.len() as f64;
        let snap = pacer.take_snapshot();

        assert_eq!(bubbles, 0, "expected 0 GPU starvation bubbles");
        // Submit-to-display latency converges to (20.8 + 1.5) / 20.8 = 1.072x (~22.3 ms).
        assert!(
            (1.05..=1.12).contains(&avg_submit),
            "expected submit->display ratio in 1.05..=1.12x, got {avg_submit:.3}x"
        );
        // Render-start-to-display latency is (20.8 + 4.0 + 1.5) / 20.8 = 1.264x (~26.3 ms vs 42.25 ms).
        assert!(
            (1.20..=1.28).contains(&avg_render),
            "expected render->display ratio in 1.20..=1.28x, got {avg_render:.3}x"
        );
        assert_eq!(snap.gate_waits, FRAMES as u64);
        assert_eq!(snap.submitted_frames, FRAMES as u64);
        assert!(snap.jit_sleep_us > 0);
        assert!((105..=115).contains(&snap.inflight_frames_x100));
        assert_eq!(snap.bubbles_detected, 0);
    }

    #[test]
    fn present_pacer_backs_off_margin_on_bubble_and_decays_when_busy() {
        let pacer = PresentPacer::new();
        let t0 = 1_000_000_000u64;
        let _ = pacer.compute_gate(t0, 20_800, 4_000, 1_500, false, false, false);
        let _ = pacer.note_submit_at(t0 + 4_000_000, 20_800);
        // Second call actively sleeps so `last_sleep_us > 0`.
        let d1 = pacer.compute_gate(t0 + 4_000_000, 20_800, 4_000, 1_500, false, false, false);
        assert!(d1.sleep_us > 10_000);
        assert_eq!(d1.margin_us, 1_500);
        // Next frame observes a GPU idle bubble after sleeping -> backs off +500 us.
        let d2 = pacer.compute_gate(t0 + 25_000_000, 20_800, 4_000, 1_500, true, false, false);
        assert!(d2.backed_off);
        assert_eq!(d2.margin_us, 1_500 + BUBBLE_BACKOFF_US);
        // Subsequent busy frame decays margin by 25 us toward base margin.
        let d3 = pacer.compute_gate(t0 + 26_000_000, 20_800, 4_000, 1_500, false, false, false);
        assert!(!d3.backed_off);
        assert_eq!(d3.margin_us, 1_500 + BUBBLE_BACKOFF_US - MARGIN_DECAY_US);
    }

    #[test]
    fn present_pacer_device_loss_and_cpu_bound_guards() {
        let pacer = PresentPacer::new();
        // CPU slower than GPU (25 ms render > 10 ms GPU) -> sleep clamps to 0.
        let _ = pacer.note_submit_at(1_000_000_000, 10_000);
        let cpu_bound =
            pacer.compute_gate(1_000_000_000, 10_000, 25_000, 1_500, false, false, false);
        assert_eq!(cpu_bound.sleep_us, 0);
        assert!(!cpu_bound.device_lost);

        // Device loss immediately stops sleeping and latches safe state.
        let lost = pacer.compute_gate(1_001_000_000, 20_800, 4_000, 1_500, true, true, true);
        assert!(lost.device_lost);
        assert_eq!(lost.sleep_us, 0);
        assert!(!lost.waited_handle);
        let after = pacer.compute_gate(1_002_000_000, 20_800, 4_000, 1_500, false, false, false);
        assert!(after.device_lost);
        assert_eq!(after.sleep_us, 0);
    }

    #[test]
    fn allow_waitable_on_tearing_respects_antilag2_mutual_exclusion() {
        assert!(!allow_waitable_on_tearing_for(false, false));
        assert!(!allow_waitable_on_tearing_for(false, true));
        assert!(allow_waitable_on_tearing_for(true, false));
        // HA-PF8 NR4: AMD Anti-Lag 2 active forces waitable tearing OFF.
        assert!(!allow_waitable_on_tearing_for(true, true));
        assert_eq!(recommended_waitable_latency(true, true), 1);
        assert_eq!(recommended_waitable_latency(true, false), 1);
        assert_eq!(recommended_waitable_latency(false, false), 1);
        assert_eq!(recommended_waitable_latency(false, true), 2);
        assert!(!parse_bool_flag(None));
        assert!(!parse_bool_flag(Some("0")));
        assert!(parse_bool_flag(Some("1")));
        assert!(parse_bool_flag(Some(" true ")));
        assert!(parse_default_on_flag(None));
        assert!(parse_default_on_flag(Some("1")));
        assert!(!parse_default_on_flag(Some("0")));
        assert!(!parse_default_on_flag(Some(" off ")));
        assert!(!parse_default_on_flag(Some("false")));
        assert!(!parse_default_on_flag(Some("no")));
    }

    #[test]
    fn enhanced_barrier_present_composite_specs_match_dx12_contract() {
        let (entry, en) = build_present_entry_specs(
            Some(D3D12_BARRIER_LAYOUT_RENDER_TARGET),
            Some(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
        );
        // Back + Scene (UI already in SHADER_RESOURCE so omitted).
        assert_eq!(en, 2);
        let (t0, b0) = entry[0].unwrap();
        assert_eq!(t0, CompositeTarget::Back);
        assert_eq!(b0.layout_before, D3D12_BARRIER_LAYOUT_PRESENT);
        assert_eq!(b0.layout_after, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
        let (t1, b1) = entry[1].unwrap();
        assert_eq!(t1, CompositeTarget::Scene);
        assert_eq!(b1.layout_before, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
        assert_eq!(b1.layout_after, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);

        // With `finish_to_present = false`, back stays in RENDER_TARGET for overlay.
        let (exit_open, xn_open) = build_present_exit_specs(
            Some(D3D12_BARRIER_LAYOUT_RENDER_TARGET),
            Some(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
            false,
        );
        assert_eq!(xn_open, 1);
        assert_eq!(exit_open[0].unwrap().0, CompositeTarget::Scene);

        let (exit_done, xn_done) = build_present_exit_specs(None, None, true);
        assert_eq!(xn_done, 1);
        let (td, bd) = exit_done[0].unwrap();
        assert_eq!(td, CompositeTarget::Back);
        assert_eq!(bd.layout_before, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
        assert_eq!(bd.layout_after, D3D12_BARRIER_LAYOUT_PRESENT);
    }

    #[test]
    fn note_gpu_complete_from_fence_rejects_tdr_and_never_feeds_ema() {
        let pacer = PresentPacer::new();
        pacer.note_hw_gpu_us_on(16_000);
        let t0 = 1_000_000_000u64;
        let _ = pacer.note_submit_at(t0, 0);
        let _ = pacer.note_submit_at(t0 + 2_000_000, 0);
        assert_eq!(pacer.inflight_count.load(Acquire), 2);

        // First completion arrives after a huge 500 ms wall gap — EMA MUST stay 16_000 us.
        let t_done1 = t0 + 500_000_000;
        assert!(pacer.note_gpu_complete_from_fence_at(t_done1, 14, 10));
        assert_eq!(pacer.inflight_count.load(Acquire), 1);
        assert_eq!(pacer.gpu_tail_ema_us.load(Acquire), 16_000);
        assert_eq!(pacer.est_gpu_free_ns.load(Acquire), t_done1 + 16_000_000);

        // Duplicate/stale fence+frame notification is ignored without double decrement.
        assert!(!pacer.note_gpu_complete_from_fence_at(t_done1 + 1_000_000, 14, 10));
        assert_eq!(pacer.inflight_count.load(Acquire), 1);

        // Fence advance without retired frame never decrements frame-scoped inflight_count.
        assert!(pacer.note_gpu_complete_from_fence_at(t_done1 + 2_000_000, 20, 0));
        assert_eq!(pacer.inflight_count.load(Acquire), 1);
        assert_eq!(pacer.gpu_tail_ema_us.load(Acquire), 16_000);

        // Valid retirement drains remaining inflight frame and re-anchors est_gpu_free_ns.
        let t_done2 = t_done1 + 16_000_000;
        assert!(pacer.note_gpu_complete_from_fence_at(t_done2, 28, 11));
        assert_eq!(pacer.inflight_count.load(Acquire), 0);
        assert_eq!(pacer.est_gpu_free_ns.load(Acquire), t_done2);
        assert_eq!(pacer.gpu_tail_ema_us.load(Acquire), 16_000);

        // TDR sentinel `u64::MAX` rejects completion, latches device_lost, and clears sleep target.
        assert!(!pacer.note_gpu_complete_from_fence_at(t_done2 + 1_000, u64::MAX, 12));
        assert!(pacer.device_lost.load(Acquire));
        assert_eq!(pacer.est_gpu_free_ns.load(Acquire), 0);
        assert!(!pacer.note_gpu_complete_from_fence_at(t_done2 + 2_000, 42, 13));

        // Legacy `note_gpu_complete_at` must never write `gpu_tail_ema_us` either.
        pacer.note_gpu_complete_at(t_done2 + 3_000, 99_999);
        assert_eq!(pacer.gpu_tail_ema_us.load(Acquire), 16_000);

        let snap = pacer.take_snapshot();
        assert_eq!(snap.fence_completions, 3);
    }

    #[test]
    fn asymmetric_mad_cushion_fast_attack_slow_decay_and_bounds() {
        // Fast attack (1/2) vs slow decay (1/16).
        assert_eq!(asymmetric_mad_update(0, 6_000), 3_000);
        assert_eq!(asymmetric_mad_update(1_600, 0), 1_500);
        assert_eq!(asymmetric_mad_update(MAX_MAD_US, 100_000), MAX_MAD_US);
        assert_eq!(mad_cushion_us(3_000), 4_500);
        assert_eq!(mad_cushion_us(MAX_MAD_US), MAX_MAD_CUSHION_US);
        assert_eq!(mad_cushion_us(0), 0);

        let pacer = PresentPacer::new();
        pacer.note_hw_gpu_us_on(20_000);
        assert_eq!(pacer.gpu_mad_us.load(Acquire), 0);
        // Pause/alt-tab outlier (> MAX_SAMPLE_US) must be ignored.
        pacer.note_hw_gpu_us_on(MAX_SAMPLE_US + 1);
        assert_eq!(pacer.gpu_tail_ema_us.load(Acquire), 20_000);
        assert_eq!(pacer.gpu_mad_us.load(Acquire), 0);

        // Burst spike raises MAD quickly via 1/2 attack -> 1.5x cushion widens sleep lead.
        pacer.note_hw_gpu_us_on(26_000);
        assert_eq!(pacer.gpu_mad_us.load(Acquire), 3_000);
        let snap_spike = pacer.take_snapshot();
        assert_eq!(snap_spike.mad_cushion_us, 4_500);

        // Returning near steady-state decays MAD slowly (1/16 per sample).
        pacer.note_hw_gpu_us_on(pacer.gpu_tail_ema_us.load(Acquire));
        let after_decay = pacer.gpu_mad_us.load(Acquire);
        assert!(after_decay < 3_000 && after_decay > 2_700, "unexpected decay: {after_decay}");
    }

    #[test]
    fn cpu_bound_auto_disengages_sleep_and_counts_skips() {
        let pacer = PresentPacer::new();
        let t0 = 1_000_000_000u64;
        let _ = pacer.note_submit_at(t0, 10_000);
        let _ = pacer.note_submit_at(t0, 10_000);
        let _ = pacer.note_submit_at(t0, 10_000); // remaining_us = 30_000 us

        // Even with 30 ms queued ahead, CPU (10 ms) + margin (1.5 ms) >= GPU (10 ms)
        // must auto-disengage sleep immediately and record `cpu_bound_skips`.
        let dec = pacer.compute_gate(t0, 10_000, 10_000, 1_500, false, false, false);
        assert_eq!(dec.sleep_us, 0);
        assert!(!dec.device_lost);

        let snap = pacer.take_snapshot();
        assert_eq!(snap.cpu_bound_skips, 1);

        // Fresh pacer with zero CPU EMA sample must NOT falsely increment `cpu_bound_skips`.
        let cold = PresentPacer::new();
        let _ = cold.note_submit_at(t0, 10_000);
        let _ = cold.note_submit_at(t0, 10_000);
        let _ = cold.note_submit_at(t0, 10_000);
        let warm = cold.compute_gate(t0, 10_000, 0, 1_500, false, false, false);
        assert!(warm.sleep_us > 0);
        assert_eq!(cold.take_snapshot().cpu_bound_skips, 0);
    }

    #[test]
    fn actively_pacing_and_mode_c_waitable_cover_all_authorities() {
        // Mode B non-Reflex (`gpu_tail_ema_us == 0`): retain N-1/N-2 fence backpressure.
        assert!(!is_actively_pacing_state(true, true, false));
        // Mode B Reflex (`gpu_tail_ema_us > 0`): Mode B owns pacing as before.
        assert!(is_actively_pacing_state(true, true, true));
        // Kill-switch (`LARP_PACER_BACKPRESSURE_FIX=0`) restores legacy bypass.
        assert!(is_actively_pacing_state(true, false, false));
        // Disabled pacer never claims ownership.
        assert!(!is_actively_pacing_state(false, true, true));
        assert!(!is_actively_pacing_state(false, false, true));

        // Waitable semaphore handoff:
        // - Pacer OFF: frame start always waits (legacy behavior).
        assert!(waitable_at_frame_start_state(false, false, true, false, false));
        assert!(waitable_at_frame_start_state(false, false, false, true, true));
        // - Mode B (pacer owns waitable): begin_render_gate is sole waiter (no double-wait!).
        assert!(!waitable_at_frame_start_state(true, true, true, false, false));
        // - Mode C (TwoStageFlatLimiter) hitting cap: frame start MUST wait for depth-1 latency!
        assert!(waitable_at_frame_start_state(true, false, true, true, false));
        // - Mode C GPU-bound below cap: skip depth-1 waitable stall to keep GPU pipeline fed.
        assert!(!waitable_at_frame_start_state(true, false, true, true, true));
        // - Kill-switch OFF in Mode C restores legacy dropped waitable.
        assert!(!waitable_at_frame_start_state(true, false, false, true, false));
        // - Mode A / Mode D (`!pacer_owns && !is_two_stage`): untouched!
        assert!(!waitable_at_frame_start_state(true, false, true, false, false));

        // Mode C GPU-bound cap-miss predicate (> 1.125x cap period, true HW timestamps only):
        assert!(!is_mode_c_gpu_bound_below_cap(0, 30_000, false));
        assert!(!is_mode_c_gpu_bound_below_cap(144, 0, false));
        assert!(!is_mode_c_gpu_bound_below_cap(144, 6_944, false)); // right on 144 Hz cap
        assert!(!is_mode_c_gpu_bound_below_cap(144, 7_800, false)); // inside 12.5% hysteresis band
        assert!(is_mode_c_gpu_bound_below_cap(144, 22_000, false)); // 45 FPS GPU-bound under 144 Hz cap
        assert!(!is_mode_c_gpu_bound_below_cap(60, 12_000, false)); // 60 FPS cap with headroom
        assert!(is_mode_c_gpu_bound_below_cap(60, 22_000, false));  // 45 FPS GPU-bound under 60 FPS cap
        assert!(!is_mode_c_gpu_bound_below_cap(144, 22_000, true)); // wall-span rejected
        assert!(!is_mode_c_gpu_bound_below_cap(60, 22_000, true));  // wall-span rejected
    }

    #[test]
    fn uncapped_maxfps_wall_span_and_starvation_guards_prevent_gpu_idle_sleep() {
        // Uncapped predicate aligns with `cadence.rs` (`30..=240` capped; `0` or `>240` uncapped).
        assert!(is_uncapped_for_pacer(0));
        assert!(is_uncapped_for_pacer(1000));
        assert!(is_uncapped_for_pacer(241));
        assert!(!is_uncapped_for_pacer(30));
        assert!(!is_uncapped_for_pacer(60));
        assert!(!is_uncapped_for_pacer(120));
        assert!(!is_uncapped_for_pacer(144));
        assert!(!is_uncapped_for_pacer(240));

        // Pure skip predicate:
        assert!(should_skip_mode_b_sleep(true, 0, 19_000, 19_300, false, false));
        assert!(should_skip_mode_b_sleep(false, 1, 19_000, 19_300, false, false));
        assert!(should_skip_mode_b_sleep(false, 0, 19_000, 19_300, true, true));
        // 82.9% GPU util (< 95%) must skip sleep even with true HW timestamps.
        assert!(should_skip_mode_b_sleep(false, 0, 14_410, 19_310, false, false));
        // 98.6% GPU util (>= 95%) with true HW timestamps keeps Mode B latency control.
        assert!(!should_skip_mode_b_sleep(false, 0, 25_440, 25_800, false, false));

        // Live state machine: `gpu_timer` wall-span (~19.2 ms incl. 2.88 ms idle bubble)
        // on uncapped non-Reflex `maxfps` MUST sleep 0 us while preserving Mode C cap-miss.
        let pacer = PresentPacer::new();
        let t0 = 1_000_000_000u64;
        pacer.note_gpu_timer_us_on(19_200);
        let _ = pacer.note_submit_at(t0, 0);
        let _ = pacer.note_submit_at(t0 + 19_300_000, 0);
        let d_maxfps = pacer.compute_gate_with_policy(
            t0 + 19_300_000,
            0,
            4_000,
            1_500,
            false,
            false,
            false,
            true,
        );
        assert_eq!(d_maxfps.sleep_us, 0, "uncapped non-Reflex wall-span must never sleep");
        assert!(!is_mode_c_gpu_bound_below_cap(
            144,
            pacer.gpu_tail_ema_us.load(Acquire),
            pacer.gpu_time_from_wall_span.load(Acquire),
        ));
        let snap = pacer.take_snapshot();
        assert!(snap.gpu_time_from_wall_span);
        assert_eq!(snap.starvation_skips, 1);

        // True HW GPU timestamps (Reflex NVAPI) clear `gpu_time_from_wall_span`,
        // yet still clamp sleep to 0 during post-bubble cooldown and `< 95%` GPU util.
        let pacer_hw = PresentPacer::new();
        pacer_hw.note_gpu_timer_us_on(19_200);
        pacer_hw.note_hw_gpu_us_on(14_410);
        assert!(!pacer_hw.gpu_time_from_wall_span.load(Acquire));
        let _ = pacer_hw.note_submit_at(t0, 0);
        let _ = pacer_hw.note_submit_at(t0 + 19_310_000, 0);
        let d_low_util = pacer_hw.compute_gate_with_policy(
            t0 + 19_310_000,
            0,
            4_000,
            1_500,
            false,
            false,
            false,
            false,
        );
        assert_eq!(d_low_util.sleep_us, 0, "<95% GPU util must not sleep");

        // Bubble triggers `STARVATION_COOLDOWN_FRAMES` consecutive zero-sleep frames.
        let pacer_cool = PresentPacer::new();
        pacer_cool.note_hw_gpu_us_on(20_800);
        let _ = pacer_cool.note_submit_at(t0, 0);
        let _ = pacer_cool.note_submit_at(t0 + 20_800_000, 0);
        let d_bubble = pacer_cool.compute_gate_with_policy(
            t0 + 20_800_000,
            0,
            4_000,
            1_500,
            true,
            false,
            false,
            false,
        );
        assert_eq!(d_bubble.sleep_us, 0);
        for _ in 0..STARVATION_COOLDOWN_FRAMES {
            let d = pacer_cool.compute_gate_with_policy(
                t0 + 20_800_000,
                0,
                4_000,
                1_500,
                false,
                false,
                false,
                false,
            );
            assert_eq!(d.sleep_us, 0, "cooldown must prevent immediate re-starvation");
        }
        // Once cooldown expires on a 100%-busy GPU with headroom, sleep re-engages.
        let d_after = pacer_cool.compute_gate_with_policy(
            t0 + 20_800_000,
            0,
            4_000,
            1_500,
            false,
            false,
            false,
            false,
        );
        assert!(d_after.sleep_us > 0, "GPU-bound Mode B latency control resumes after cooldown");
    }

    #[test]
    fn mode_c_rejects_wall_span_samples_and_trusts_true_hw_timestamps() {
        let pacer = PresentPacer::new();
        // Inflated `gpu_timer` wall-span sample (e.g. CPU idle bubble inside begin->end):
        // Mode C must keep depth-1 waitable backpressure instead of releasing it.
        pacer.note_gpu_timer_us_on(22_000);
        assert!(pacer.gpu_time_from_wall_span.load(Acquire));
        assert!(!is_mode_c_gpu_bound_below_cap(
            144,
            pacer.gpu_tail_ema_us.load(Acquire),
            pacer.gpu_time_from_wall_span.load(Acquire),
        ));
        assert!(waitable_at_frame_start_state(
            true,
            false,
            true,
            true,
            is_mode_c_gpu_bound_below_cap(
                144,
                pacer.gpu_tail_ema_us.load(Acquire),
                pacer.gpu_time_from_wall_span.load(Acquire),
            ),
        ));

        // True Reflex/HW GPU timestamp clears wall-span flag and re-seeds EMA:
        // GPU-bound below cap releases depth-1 waitable, while under-cap keeps it.
        pacer.note_hw_gpu_us_on(22_000);
        assert!(!pacer.gpu_time_from_wall_span.load(Acquire));
        assert!(is_mode_c_gpu_bound_below_cap(
            144,
            pacer.gpu_tail_ema_us.load(Acquire),
            pacer.gpu_time_from_wall_span.load(Acquire),
        ));
        assert!(!is_mode_c_gpu_bound_below_cap(
            60,
            12_000,
            pacer.gpu_time_from_wall_span.load(Acquire),
        ));

        // Falling back to coarse wall-span re-engages the guard immediately.
        pacer.note_gpu_timer_us_on(22_000);
        assert!(pacer.gpu_time_from_wall_span.load(Acquire));
        assert!(!is_mode_c_gpu_bound_below_cap(
            144,
            pacer.gpu_tail_ema_us.load(Acquire),
            pacer.gpu_time_from_wall_span.load(Acquire),
        ));
    }

    #[test]
    fn gpu_ema_and_mad_clamp_isolated_hitches_after_warmup() {
        let pacer = PresentPacer::new();
        // Warm up with 8 steady 10 ms HW GPU samples.
        for _ in 0..GPU_EMA_WARMUP_SAMPLES {
            pacer.note_hw_gpu_us_on(10_000);
        }
        let ema_before = pacer.gpu_tail_ema_us.load(Acquire);
        let mad_before = pacer.gpu_mad_us.load(Acquire);
        assert_eq!(ema_before, 10_000);
        assert_eq!(mad_before, 0);

        // An isolated 249 ms hitch must clamp to `prev_ema * 2.max(40_000)` = 40_000 us.
        pacer.note_hw_gpu_us_on(249_000);
        let want_ema = ema_update(ema_before, 40_000);
        let want_mad = asymmetric_mad_update(mad_before, 40_000u64.abs_diff(ema_before));
        assert_eq!(pacer.gpu_tail_ema_us.load(Acquire), want_ema);
        assert_eq!(pacer.gpu_mad_us.load(Acquire), want_mad);

        // Slow GPUs (e.g. 60 ms steady frames) still clamp at `2 * prev` = 120 ms rather than 40 ms.
        let slow = PresentPacer::new();
        for _ in 0..GPU_EMA_WARMUP_SAMPLES {
            slow.note_hw_gpu_us_on(60_000);
        }
        assert_eq!(slow.gpu_tail_ema_us.load(Acquire), 60_000);
        slow.note_hw_gpu_us_on(200_000);
        assert_eq!(
            slow.gpu_tail_ema_us.load(Acquire),
            ema_update(60_000, 120_000)
        );
        // Switching sample sources resets warmup so a new regime re-seeds cleanly.
        slow.note_gpu_timer_us_on(12_000);
        assert_eq!(slow.gpu_tail_ema_us.load(Acquire), 12_000);
        assert_eq!(slow.gpu_samples.load(Acquire), 1);
    }
}
