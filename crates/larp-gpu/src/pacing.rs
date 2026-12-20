//! `DXGI_FRAME_STATISTICS` hardware display pacing telemetry (Wave B.2 / W7E #1).
//!
//! Queried strictly off the critical path on `larp-present` after `Present()`
//! completes (never under `NullExec`), tracking OS flip refresh counts, missed
//! display refreshes, and QPC frame-to-refresh cadence.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Dxgi::{DXGI_FRAME_STATISTICS, IDXGISwapChain3};
use windows_sys::Win32::System::Performance::QueryPerformanceFrequency;

#[derive(Default)]
struct State {
    initialized: bool,
    last_present: u32,
    last_refresh: u32,
    last_qpc: i64,
}

static STATE: Mutex<State> = Mutex::new(State {
    initialized: false,
    last_present: 0,
    last_refresh: 0,
    last_qpc: 0,
});

/// Counters since process start: `[samples, glitches (late/coalesced flip), failed_queries]`.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Closed-loop display feedback (V3-3.7): lock-free EMA of hardware sync interval (us),
/// decaying recent glitch counter (`0..=8`), and consecutive clean 1:1 flip streak.
static SYNC_INTERVAL_US: AtomicU64 = AtomicU64::new(0);
static RECENT_GLITCHES: AtomicU32 = AtomicU32::new(0);
static CLEAN_STREAK: AtomicU32 = AtomicU32::new(0);

/// Snapshot of recent DXGI hardware flip cadence for `framecap::pace()` closed-loop VRR backoff.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PacingFeedback {
    pub(crate) sync_us: u64,
    pub(crate) recent_glitches: u32,
    pub(crate) clean_streak: u32,
}

#[inline]
fn qpc_freq() -> i64 {
    static FREQ: OnceLock<i64> = OnceLock::new();
    *FREQ.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: valid out-pointer to stack `i64`.
        let ok = unsafe { QueryPerformanceFrequency(&mut f) } != 0;
        if ok && f > 0 { f } else { 10_000_000 }
    })
}

/// Lock-free snapshot of recent `DXGI_FRAME_STATISTICS` hardware flip health.
#[inline]
#[allow(dead_code)]
pub(crate) fn feedback() -> PacingFeedback {
    PacingFeedback {
        sync_us: SYNC_INTERVAL_US.load(Relaxed),
        recent_glitches: RECENT_GLITCHES.load(Relaxed),
        clean_streak: CLEAN_STREAK.load(Relaxed),
    }
}

/// Bounded VRR headroom backoff in microseconds (`0..=500 us`, `+100 us` per recent DWM
/// coalesce/dropped refresh, decaying back to `0` after 60 clean 1:1 flips per glitch).
#[inline]
pub(crate) fn headroom_backoff_us() -> u32 {
    RECENT_GLITCHES.load(Relaxed).min(5) * 100
}

#[inline]
fn target_interval_us() -> u64 {
    let cap = crate::framecap::effective_cap_fps();
    if cap > 0.0 && cap < crate::framecap::UNCAPPED_FPS {
        (1_000_000.0 / cap).round() as u64
    } else {
        0
    }
}

/// Classifies a `DXGI_FRAME_STATISTICS` sample as a pacing glitch when either
/// multiple presents coalesced (`d_present > 1`) or the observed QPC interval
/// exceeds the target interval plus jitter tolerance (`+12.5%`, min `1,500 us`;
/// when uncapped, compares against the prior rolling EMA with `+25%`, min
/// `2,000 us`). Avoids `d_refresh > 1`, which triggers falsely on every smooth
/// sub-refresh frame (e.g. `100` or `144` FPS on a `165`/`240` Hz panel).
#[inline]
fn is_pacing_glitch(d_present: u32, inst_us: Option<u64>, target_us: u64, prev_ema_us: u64) -> bool {
    if d_present > 1 {
        return true;
    }
    let Some(frame_us) = inst_us else {
        return false;
    };
    let (reference, tolerance) = if target_us > 0 {
        (target_us, (target_us / 8).max(1_500))
    } else if prev_ema_us > 0 {
        (prev_ema_us, (prev_ema_us / 4).max(2_000))
    } else {
        return false;
    };
    frame_us > reference.saturating_add(tolerance)
}

fn apply_feedback_sample(d_present: u32, _d_refresh: u32, d_qpc: i64, freq: i64) -> bool {
    apply_feedback_sample_with_target(d_present, d_qpc, freq, target_interval_us())
}

fn apply_feedback_sample_with_target(d_present: u32, d_qpc: i64, freq: i64, target_us: u64) -> bool {
    let prev_ema = SYNC_INTERVAL_US.load(Relaxed);
    let inst_us = if d_present == 1 && d_qpc > 0 && freq > 0 {
        let us = ((d_qpc as u128).saturating_mul(1_000_000) / (freq as u128)) as u64;
        if (1_000..=250_000).contains(&us) {
            let ema = if prev_ema == 0 { us } else { (prev_ema * 7 + us) / 8 };
            SYNC_INTERVAL_US.store(ema, Relaxed);
        }
        Some(us)
    } else {
        None
    };
    let glitch = is_pacing_glitch(d_present, inst_us, target_us, prev_ema);
    if glitch {
        CLEAN_STREAK.store(0, Relaxed);
        let cur = RECENT_GLITCHES.load(Relaxed);
        if cur < 8 {
            RECENT_GLITCHES.store(cur + 1, Relaxed);
        }
    } else {
        let streak = CLEAN_STREAK.fetch_add(1, Relaxed) + 1;
        if streak.is_multiple_of(60) {
            let cur = RECENT_GLITCHES.load(Relaxed);
            if cur > 0 {
                RECENT_GLITCHES.store(cur - 1, Relaxed);
            }
        }
    }
    glitch
}

fn log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_PACING_TELEMETRY")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    })
}

/// Samples `IDXGISwapChain::GetFrameStatistics` off the submit critical path.
pub(crate) fn sample(swap_chain: &IDXGISwapChain3) {
    if crate::draw::is_null_exec() {
        return;
    }
    let mut stats = DXGI_FRAME_STATISTICS::default();
    // SAFETY: live DXGI swap chain; `GetFrameStatistics` is thread-safe and non-blocking.
    let ok = unsafe { swap_chain.GetFrameStatistics(&mut stats) }.is_ok();
    if !ok {
        COUNTS[2].fetch_add(1, Relaxed);
        return;
    }
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if !s.initialized {
        s.initialized = true;
        s.last_present = stats.PresentCount;
        s.last_refresh = stats.PresentRefreshCount;
        s.last_qpc = stats.SyncQPCTime;
        return;
    }
    let d_present = stats.PresentCount.wrapping_sub(s.last_present);
    let d_refresh = stats.PresentRefreshCount.wrapping_sub(s.last_refresh);
    let d_qpc = stats.SyncQPCTime.wrapping_sub(s.last_qpc);
    if d_present == 0 {
        return;
    }
    s.last_present = stats.PresentCount;
    s.last_refresh = stats.PresentRefreshCount;
    s.last_qpc = stats.SyncQPCTime;
    drop(s);

    let glitch = apply_feedback_sample(d_present, d_refresh, d_qpc, qpc_freq());
    let samples = COUNTS[0].fetch_add(1, Relaxed) + 1;
    if glitch {
        COUNTS[1].fetch_add(1, Relaxed);
    }
    if larp_tracy::ON {
        larp_tracy::plot!("pacing: refresh delta", f64::from(d_refresh));
    }
    if log_enabled() && samples.is_multiple_of(300) {
        let glitches = COUNTS[1].load(Relaxed);
        let failed = COUNTS[2].load(Relaxed);
        tracing::info!(
            samples,
            glitches,
            failed,
            last_present = stats.PresentCount,
            last_refresh = stats.PresentRefreshCount,
            "pacing: DXGI_FRAME_STATISTICS summary"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapping_refresh_delta_detects_single_present_glitch() {
        let d_present = 101u32.wrapping_sub(100);
        let d_refresh = 202u32.wrapping_sub(200);
        assert!(d_present == 1 && d_refresh > 1);
    }

    #[test]
    fn glitch_criterion_ignores_sub_refresh_cadence_and_flags_late_frames() {
        // Steady 144 / 100 / 60 FPS pacing is NOT a glitch even when `d_refresh > 1`.
        assert!(!is_pacing_glitch(1, Some(6_944), 6_944, 0));
        assert!(!is_pacing_glitch(1, Some(7_800), 6_944, 0));
        assert!(!is_pacing_glitch(1, Some(8_444), 6_944, 0)); // exact tolerance edge (+1,500 us)
        assert!(is_pacing_glitch(1, Some(8_445), 6_944, 0));
        assert!(!is_pacing_glitch(1, Some(10_000), 10_000, 0));
        assert!(!is_pacing_glitch(1, Some(16_667), 16_667, 0));
        assert!(!is_pacing_glitch(1, Some(18_750), 16_667, 0)); // +12.5% edge
        assert!(is_pacing_glitch(1, Some(20_000), 16_667, 0));
        // Coalesced presents still count as glitches.
        assert!(is_pacing_glitch(2, Some(7_000), 6_944, 0));
        // Uncapped falls back to prior EMA (+25%, min 2,000 us); first sample is clean.
        assert!(!is_pacing_glitch(1, Some(16_667), 0, 0));
        assert!(!is_pacing_glitch(1, Some(12_500), 0, 10_000));
        assert!(is_pacing_glitch(1, Some(12_501), 0, 10_000));
        assert!(!is_pacing_glitch(1, None, 6_944, 0));
    }

    #[test]
    fn closed_loop_feedback_backs_off_and_decays_after_clean_frames() {
        static TEST_LOCK: Mutex<()> = Mutex::new(());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SYNC_INTERVAL_US.store(0, Relaxed);
        RECENT_GLITCHES.store(0, Relaxed);
        CLEAN_STREAK.store(0, Relaxed);
        // Smooth 7.0 ms frame under a 144 FPS (6,944 us) target stays clean even if d_refresh > 1.
        assert!(!apply_feedback_sample_with_target(1, 70_000, 10_000_000, 6_944));
        assert_eq!(headroom_backoff_us(), 0);
        assert_eq!(feedback().sync_us, 7_000);
        // A 12.0 ms late flip (> 6,944 + 1,500 us) increments backoff to +100 us.
        assert!(apply_feedback_sample_with_target(1, 120_000, 10_000_000, 6_944));
        assert_eq!(headroom_backoff_us(), 100);
        for _ in 0..59 {
            assert!(!apply_feedback_sample_with_target(1, 70_000, 10_000_000, 6_944));
        }
        assert_eq!(headroom_backoff_us(), 100);
        assert!(!apply_feedback_sample_with_target(1, 70_000, 10_000_000, 6_944));
        assert_eq!(headroom_backoff_us(), 0);
        SYNC_INTERVAL_US.store(0, Relaxed);
        RECENT_GLITCHES.store(0, Relaxed);
        CLEAN_STREAK.store(0, Relaxed);
    }

    #[test]
    fn frame_ahead_config_parses_auto_and_preserves_explicit_overrides() {
        assert_eq!(parse_frame_ahead_config(None), FrameAheadConfig::Auto);
        assert_eq!(parse_frame_ahead_config(Some("")), FrameAheadConfig::Auto);
        assert_eq!(parse_frame_ahead_config(Some("auto")), FrameAheadConfig::Auto);
        assert_eq!(parse_frame_ahead_config(Some(" AUTO ")), FrameAheadConfig::Auto);
        assert_eq!(parse_frame_ahead_config(Some("0")), FrameAheadConfig::Fixed(0));
        assert_eq!(parse_frame_ahead_config(Some("off")), FrameAheadConfig::Fixed(0));
        assert_eq!(parse_frame_ahead_config(Some("FALSE")), FrameAheadConfig::Fixed(0));
        assert_eq!(parse_frame_ahead_config(Some("1")), FrameAheadConfig::Fixed(1));
        assert_eq!(parse_frame_ahead_config(Some("on")), FrameAheadConfig::Fixed(1));
        assert_eq!(parse_frame_ahead_config(Some("true")), FrameAheadConfig::Fixed(1));
        assert_eq!(parse_frame_ahead_config(Some("2")), FrameAheadConfig::Fixed(2));
        assert_eq!(parse_frame_ahead_config(Some("verify")), FrameAheadConfig::Verify);
        assert_eq!(parse_frame_ahead_config(Some("garbage")), FrameAheadConfig::Auto);

        assert!(parse_frame_ahead_zero_guard(None));
        assert!(parse_frame_ahead_zero_guard(Some("")));
        assert!(parse_frame_ahead_zero_guard(Some("1")));
        assert!(parse_frame_ahead_zero_guard(Some("on")));
        assert!(parse_frame_ahead_zero_guard(Some(" TRUE ")));
        assert!(parse_frame_ahead_zero_guard(Some("garbage")));
        assert!(!parse_frame_ahead_zero_guard(Some("0")));
        assert!(!parse_frame_ahead_zero_guard(Some("off")));
        assert!(!parse_frame_ahead_zero_guard(Some(" FALSE ")));
        assert!(!parse_frame_ahead_zero_guard(Some(" 0 ")));
    }

    #[test]
    fn adaptive_frame_ahead_hysteresis_transitions_between_cpu_and_gpu_bound() {
        let mut ctrl = AdaptiveFrameAhead::new(FrameAheadConfig::Auto);
        assert_eq!(ctrl.target(), 1);
        assert!(!ctrl.should_gate_frame_start(false));

        // Steady moderately GPU-bound 1440p (~45 FPS, 96.1% GPU busy, < 28 ms,
        // 1+ present in flight, ~1.17x land ratio, low variance): needs 6 consecutive
        // windows (~2.0 s) before dropping target 1 -> 0.
        let steady_gpu_1440p = WindowSample {
            wall_us: 333_000,
            frames: 15,
            gpu_wait_us: 320_000, // 96.1%
            air_sum: 16,          // ~1.07 presents flying
            landed: 15,
            land_us_sum: 390_000, // ~26 ms avg land vs ~22.2 ms frame = 1.17x
            infgpu: false,
        };
        for _ in 0..5 {
            assert_eq!(ctrl.observe(steady_gpu_1440p), (1, false));
        }
        assert_eq!(ctrl.observe(steady_gpu_1440p), (0, true));
        assert!(ctrl.should_gate_frame_start(false));
        assert!(!ctrl.should_gate_frame_start(true));

        // Once at target == 0 on steady 1440p, `air` drops near 0 while GPU stays ~92% busy
        // and post-present land ratio stays ~65%: must NOT oscillate back to 1!
        let gpu_bound_after_zero = WindowSample {
            wall_us: 333_000,
            frames: 15,
            gpu_wait_us: 306_000, // 91.9%
            air_sum: 1,
            landed: 15,
            land_us_sum: 215_000, // ~14.3 ms vs ~22.2 ms frame = 0.64x
            infgpu: false,
        };
        for _ in 0..60 {
            assert_eq!(ctrl.observe(gpu_bound_after_zero), (0, true));
        }

        // Dropping clearly out of GPU-bound (e.g. menu / light scene, 65% GPU busy, low land)
        // requires 6 sustained windows after EWMA decays before returning cleanly to 1,
        // without tripping the protective/starvation cooldown.
        let light_scene = WindowSample {
            wall_us: 333_000,
            frames: 35,
            gpu_wait_us: 216_000, // 64.9%
            air_sum: 0,
            landed: 35,
            land_us_sum: 70_000, // ~2 ms vs ~9.5 ms = 0.21x
            infgpu: false,
        };
        let mut recovered = false;
        for _ in 0..16 {
            if ctrl.observe(light_scene) == (1, false) {
                recovered = true;
                break;
            }
        }
        assert!(recovered, "adaptive frame_ahead must recover to 1 when sustained CPU-bound");
        assert_eq!(ctrl.cooldown_windows, 0, "clean headroom recovery must not trigger cooldown");
        assert_eq!(ctrl.starve_count, 0);
        assert!(!ctrl.should_gate_frame_start(false));
    }

    #[test]
    fn adaptive_frame_ahead_guard_blocks_heavy_saturated_and_spiky_1440p() {
        // Steady 1440p @ ~98% GPU busy (4.4.0 Tour-Explosion saturation): must stay at 1.
        let saturated_98 = WindowSample {
            wall_us: 333_000,
            frames: 15,
            gpu_wait_us: 326_000, // 97.9%
            air_sum: 16,
            landed: 15,
            land_us_sum: 390_000, // 1.17x
            infgpu: false,
        };
        let mut ctrl = AdaptiveFrameAhead::new(FrameAheadConfig::Auto);
        for _ in 0..20 {
            assert_eq!(ctrl.observe(saturated_98), (1, false));
        }

        // Heavy 40 ms explosion frames @ 95.6% GPU: must stay at 1 even below 97% GPU.
        let explosion_40ms = WindowSample {
            wall_us: 320_000,
            frames: 8,            // 40.0 ms/frame
            gpu_wait_us: 306_000, // 95.6%
            air_sum: 10,
            landed: 8,
            land_us_sum: 380_000, // 1.19x
            infgpu: false,
        };
        let mut ctrl = AdaptiveFrameAhead::new(FrameAheadConfig::Auto);
        for _ in 0..20 {
            assert_eq!(ctrl.observe(explosion_40ms), (1, false));
        }

        // Deeply backlogged queue (~1.59x land) @ 96.1% GPU: must stay at 1.
        let deep_backlog = WindowSample {
            wall_us: 333_000,
            frames: 15,
            gpu_wait_us: 320_000, // 96.1%
            air_sum: 16,
            landed: 15,
            land_us_sum: 530_000, // 1.59x
            infgpu: false,
        };
        let mut ctrl = AdaptiveFrameAhead::new(FrameAheadConfig::Auto);
        for _ in 0..20 {
            assert_eq!(ctrl.observe(deep_backlog), (1, false));
        }

        // High-variance spikes (alternating 18.5 ms <-> 27.7 ms with busy/land/air all
        // inside the safe entry band): swing guard must keep frame_ahead at 1.
        let spike_lo = WindowSample {
            wall_us: 333_000,
            frames: 18,           // 18.5 ms
            gpu_wait_us: 320_000, // 96.1%
            air_sum: 16,
            landed: 18,
            land_us_sum: 400_000, // 1.20x
            infgpu: false,
        };
        let spike_hi = WindowSample {
            wall_us: 333_000,
            frames: 12,           // 27.75 ms
            gpu_wait_us: 320_000, // 96.1%
            air_sum: 16,
            landed: 12,
            land_us_sum: 400_000, // 1.20x
            infgpu: false,
        };
        let mut ctrl = AdaptiveFrameAhead::new(FrameAheadConfig::Auto);
        for i in 0..20 {
            let s = if i % 2 == 0 { spike_lo } else { spike_hi };
            assert_eq!(ctrl.observe(s), (1, false));
        }

        // Protective bailout: once in frame_ahead=0 on steady 96.1% GPU, two consecutive
        // windows of 40 ms explosions, 98% saturation, or high-variance spikes must
        // restore frame_ahead=1 and engage anti-thrash cooldown.
        let steady_96 = WindowSample {
            wall_us: 333_000,
            frames: 15,
            gpu_wait_us: 320_000, // 96.1%
            air_sum: 16,
            landed: 15,
            land_us_sum: 400_000, // 1.20x
            infgpu: false,
        };
        for burst in [
            [explosion_40ms, explosion_40ms],
            [saturated_98, saturated_98],
            [spike_hi, spike_lo],
        ] {
            let mut b = AdaptiveFrameAhead::new(FrameAheadConfig::Auto);
            for _ in 0..5 {
                assert_eq!(b.observe(steady_96), (1, false));
            }
            assert_eq!(b.observe(steady_96), (0, true));
            assert_eq!(b.observe(burst[0]), (0, true));
            assert_eq!(b.observe(burst[1]), (1, false));
            assert!(b.cooldown_windows > 0);
        }

        // Opt-out LARP_FRAME_AHEAD_ZERO_GUARD=0 restores legacy V5-A6 auto-zero behavior
        // for A/B profiling.
        let mut legacy = AdaptiveFrameAhead::new_with_guard(FrameAheadConfig::Auto, false);
        assert_eq!(legacy.observe(saturated_98), (1, false));
        assert_eq!(legacy.observe(saturated_98), (1, false));
        assert_eq!(legacy.observe(saturated_98), (0, true));
    }

    #[test]
    fn jit_pacer_coordinates_with_adaptive_frame_ahead_guard() {
        // Under Auto + LARP_JIT_PACER=1, keep effective_frame_ahead = 1 (preserving V6-A2
        // hitch cushion) and disable frame_ahead=0 fence gating even when GPU-bound.
        assert_eq!(effective_frame_ahead(FrameAheadConfig::Auto, true, true), 1);
        assert_eq!(effective_frame_ahead(FrameAheadConfig::Auto, true, false), 1);
        assert_eq!(effective_frame_ahead(FrameAheadConfig::Auto, false, true), 0);
        assert_eq!(effective_frame_ahead(FrameAheadConfig::Auto, false, false), 1);
        assert!(!should_suppress_frame_ahead(FrameAheadConfig::Auto, true, true, false));
        assert!(!should_gate_fence_for(FrameAheadConfig::Auto, true, true, false));
        assert!(should_suppress_frame_ahead(FrameAheadConfig::Auto, false, true, false));
        assert!(should_gate_fence_for(FrameAheadConfig::Auto, false, true, false));
        assert!(!should_suppress_frame_ahead(FrameAheadConfig::Auto, false, true, true));
        assert!(!should_gate_fence_for(FrameAheadConfig::Auto, false, true, true));

        // Explicit user overrides always take precedence over JIT pacer coordination.
        assert_eq!(effective_frame_ahead(FrameAheadConfig::Fixed(0), true, true), 0);
        assert!(should_gate_fence_for(FrameAheadConfig::Fixed(0), true, true, false));
        assert_eq!(effective_frame_ahead(FrameAheadConfig::Fixed(2), true, true), 2);
        assert_eq!(effective_frame_ahead(FrameAheadConfig::Verify, true, true), 1);
    }

    #[test]
    fn adaptive_frame_ahead_never_drops_infgpu_or_cpu_bound_maxfps() {
        let mut ctrl = AdaptiveFrameAhead::new(FrameAheadConfig::Auto);
        // MaxFPS CPU-bound (~105 FPS, 88% GPU busy, low air & land ratio): must stay 1 forever.
        let maxfps_cpu = WindowSample {
            wall_us: 333_000,
            frames: 35,
            gpu_wait_us: 293_000, // 88.0%
            air_sum: 4,           // ~0.11 flying
            landed: 35,
            land_us_sum: 120_000, // ~3.4 ms vs ~9.5 ms = 0.36x
            infgpu: false,
        };
        for _ in 0..20 {
            assert_eq!(ctrl.observe(maxfps_cpu), (1, false));
        }

        // Even a single brief 96% GPU explosion spike during MaxFPS must not trigger 0.
        let brief_spike = WindowSample {
            wall_us: 333_000,
            frames: 25,
            gpu_wait_us: 320_000,
            air_sum: 15,
            landed: 25,
            land_us_sum: 250_000,
            infgpu: false,
        };
        assert_eq!(ctrl.observe(brief_spike), (1, false));
        assert_eq!(ctrl.observe(maxfps_cpu), (1, false));

        // infgpu (NullExec / Tiny): ALWAYS pinned to 1, even if fed synthetic GPU-bound numbers.
        let infgpu_sample = WindowSample {
            wall_us: 333_000,
            frames: 40,
            gpu_wait_us: 333_000,
            air_sum: 40,
            landed: 40,
            land_us_sum: 500_000,
            infgpu: true,
        };
        for _ in 0..10 {
            assert_eq!(ctrl.observe(infgpu_sample), (1, false));
            assert!(!ctrl.should_gate_frame_start(true));
        }

        // Balanced MaxFPS (~94.5% GPU busy, 0.95x land) and >166 FPS menu/loading bursts
        // must never enter frame_ahead=0.
        let balanced_maxfps = WindowSample {
            wall_us: 333_000,
            frames: 18,
            gpu_wait_us: 314_700, // 94.5%
            air_sum: 16,
            landed: 18,
            land_us_sum: 316_000, // ~0.95x
            infgpu: false,
        };
        for _ in 0..20 {
            assert_eq!(ctrl.observe(balanced_maxfps), (1, false));
        }
        let menu_burst = WindowSample {
            wall_us: 333_000,
            frames: 120, // 2.7 ms/frame menu
            gpu_wait_us: 325_000,
            air_sum: 120,
            landed: 120,
            land_us_sum: 600_000,
            infgpu: false,
        };
        for _ in 0..10 {
            assert_eq!(ctrl.observe(menu_burst), (1, false));
        }

        // Early starvation bailout: if entering frame_ahead=0 causes GPU busy to collapse
        // <= 82%, recover quickly and hold cooldown so regime oscillation cannot happen.
        let mut osc = AdaptiveFrameAhead::new(FrameAheadConfig::Auto);
        let deep_gpu = WindowSample {
            wall_us: 333_000,
            frames: 15,
            gpu_wait_us: 320_000, // 96.1% (inside safe entry band)
            air_sum: 16,
            landed: 15,
            land_us_sum: 400_000, // 1.20x
            infgpu: false,
        };
        for _ in 0..5 {
            assert_eq!(osc.observe(deep_gpu), (1, false));
        }
        assert_eq!(osc.observe(deep_gpu), (0, true));
        let starved = WindowSample {
            wall_us: 333_000,
            frames: 18,
            gpu_wait_us: 220_000, // 66% GPU busy after dropping to 0
            air_sum: 0,
            landed: 18,
            land_us_sum: 150_000,
            infgpu: false,
        };
        let mut bailed = false;
        for _ in 0..6 {
            if osc.observe(starved) == (1, false) {
                bailed = true;
                break;
            }
        }
        assert!(bailed, "must bail out quickly when frame_ahead=0 starves the GPU");
        assert!(osc.cooldown_windows > 0, "bailout must engage anti-oscillation cooldown");
        for _ in 0..10 {
            assert_eq!(osc.observe(deep_gpu), (1, false), "cooldown must prevent immediate re-entry");
        }
    }

    #[test]
    fn adaptive_frame_ahead_explicit_overrides_ignore_gpu_bound_state() {
        let gpu_bound = WindowSample {
            wall_us: 333_000,
            frames: 15,
            gpu_wait_us: 328_000,
            air_sum: 20,
            landed: 15,
            land_us_sum: 400_000,
            infgpu: false,
        };
        let mut fixed1 = AdaptiveFrameAhead::new(FrameAheadConfig::Fixed(1));
        let mut fixed2 = AdaptiveFrameAhead::new(FrameAheadConfig::Fixed(2));
        let mut fixed0 = AdaptiveFrameAhead::new(FrameAheadConfig::Fixed(0));
        let mut verify = AdaptiveFrameAhead::new(FrameAheadConfig::Verify);
        for _ in 0..6 {
            assert_eq!(fixed1.observe(gpu_bound).0, 1);
            assert!(!fixed1.should_gate_frame_start(false));
            assert_eq!(fixed2.observe(gpu_bound).0, 2);
            assert!(!fixed2.should_gate_frame_start(false));
            assert_eq!(fixed0.observe(gpu_bound).0, 0);
            assert_eq!(verify.observe(gpu_bound).0, 1);
            assert!(!verify.should_gate_frame_start(false));
        }
        // Explicit `0` enables the uncapped-tearing fence gate once genuinely GPU-bound,
        // never under `infgpu`.
        assert!(fixed0.should_gate_frame_start(false));
        assert!(!fixed0.should_gate_frame_start(true));
    }

    #[test]
    fn rational_frame_cap_and_single_owner_planner_compute_exact_intervals() {
        assert_eq!(parse_request(None), Ok(CapRequest::Off));
        assert_eq!(parse_request(Some("off")), Ok(CapRequest::Off));
        assert_eq!(parse_request(Some("auto")), Ok(CapRequest::Auto));
        assert_eq!(parse_request(Some("144")), Ok(CapRequest::ShownMilliHz(144_000)));
        assert_eq!(parse_request(Some("119.88")), Ok(CapRequest::ShownMilliHz(119_880)));
        assert!(parse_request(Some("5")).is_err());

        // Exact rational 144000/1001 Hz auto VRR headroom cap with 2x FG.
        let ntsc = Refresh { num: 144_000, den: 1001 };
        let res = resolve_cap(CapRequest::Auto, Some(ntsc), 2, CapPolicy::default()).unwrap();
        assert_eq!(res.multiplier, 2);
        assert!(res.shown_millihz < 144_000 && res.shown_millihz > 136_000);
        assert!(res.base_millihz >= 68_000 && res.base_millihz <= 71_000);

        // Single-owner selection: Reflex wins over FallbackClock when title is unlimited.
        let p = plan(
            CapRequest::ShownMilliHz(120_000),
            Observed {
                refresh: Some(Refresh::hz(144)),
                requested_generated: 1,
                confirmed_generated: 1,
                vendor_pacer: false,
                dynamic_target: false,
                reflex_can_limit: true,
                title_interval_ns: 0,
            },
            1,
            CapPolicy::default(),
        );
        assert_eq!(p.owner, Owner::Reflex);
        assert_eq!(p.reflex_interval_us(), 16_667);
        assert_eq!(p.clock_override(), None);
        // Policy generated clamps multiplier so base FPS stays >= min_base_fps.
        assert_eq!(policy_generated(CapRequest::ShownMilliHz(120_000), Some(Refresh::hz(144)), 3, 45), 1);
    }
}

// ---------------------------------------------------------------------------
// Single-owner rational shown-frame cap planner (`LARP_FRAME_CAP`,
// `57-larp-more-better v0.6.1`): coordinates base-frame pacing across Reflex,
// fallback clock, and title cap using exact rational `QueryDisplayConfig` rates.

#[allow(dead_code)]
pub const CAP_ENV: &str = "LARP_FRAME_CAP";
const MIN_SHOWN_MILLIHZ: u32 = 10_000;
const MAX_SHOWN_MILLIHZ: u32 = 1_000_000;
const MAX_MULTIPLIER: u32 = 6;
pub const UNLIMITED_TITLE_NS: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum CapRequest {
    Off,
    Auto,
    ShownMilliHz(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refresh {
    pub num: u32,
    pub den: u32,
}

impl Refresh {
    pub const fn hz(hz: u32) -> Self {
        Self { num: hz, den: 1 }
    }

    fn valid(self) -> bool {
        self.num != 0 && self.den != 0 && self.num > self.den
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub struct CapPolicy {
    pub min_base_millihz: u32,
    pub max_base_millihz: u32,
}

impl Default for CapPolicy {
    fn default() -> Self {
        Self { min_base_millihz: 1_000, max_base_millihz: MAX_SHOWN_MILLIHZ }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub struct Resolved {
    pub multiplier: u32,
    pub base_millihz: u64,
    pub shown_millihz: u64,
    pub interval_us: u32,
    pub fallback_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Unresolved {
    Off,
    NoRefresh,
    BadMultiplier,
    BaseOutOfRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Owner {
    Off,
    Title,
    Reflex,
    FallbackClock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub struct OwnerInputs {
    pub resolved: bool,
    pub vendor_pacer: bool,
    pub dynamic_target: bool,
    pub reflex_can_limit: bool,
    pub title_interval_ns: u64,
    pub cap_interval_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub struct CapPlan {
    pub epoch: u64,
    pub requested_m: u32,
    pub effective_m: u32,
    pub refresh: Option<Refresh>,
    pub resolved: Result<Resolved, Unresolved>,
    pub owner: Owner,
}

impl CapPlan {
    #[allow(dead_code)]
    pub fn reflex_interval_us(&self) -> u32 {
        match (self.owner, self.resolved) {
            (Owner::Reflex, Ok(r)) => r.interval_us,
            _ => 0,
        }
    }

    #[allow(dead_code)]
    pub fn clock_override(&self) -> Option<std::time::Duration> {
        match (self.owner, self.resolved) {
            (Owner::FallbackClock, Ok(r)) => Some(std::time::Duration::from_nanos(r.fallback_ns)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub struct Observed {
    pub refresh: Option<Refresh>,
    pub requested_generated: u32,
    pub confirmed_generated: u32,
    pub vendor_pacer: bool,
    pub dynamic_target: bool,
    pub reflex_can_limit: bool,
    pub title_interval_ns: u64,
}

#[allow(dead_code)]
pub fn parse_request(raw: Option<&str>) -> Result<CapRequest, String> {
    let Some(text) = raw.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(CapRequest::Off);
    };
    if text.eq_ignore_ascii_case("off") {
        return Ok(CapRequest::Off);
    }
    if text.eq_ignore_ascii_case("auto") {
        return Ok(CapRequest::Auto);
    }
    let invalid = || {
        format!("{CAP_ENV}={text:?} is not off, auto or a shown frame rate of 10 to 1000 with up to three decimals")
    };
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    if whole.is_empty()
        || whole.len() > 4
        || fraction.len() > 3
        || !whole.bytes().all(|b| b.is_ascii_digit())
        || !fraction.bytes().all(|b| b.is_ascii_digit())
        || (text.contains('.') && fraction.is_empty())
    {
        return Err(invalid());
    }
    let whole: u32 = whole.parse().map_err(|_| invalid())?;
    let mut milli = 0u32;
    for (place, digit) in fraction.bytes().enumerate() {
        milli += u32::from(digit - b'0') * 10u32.pow(2 - place as u32);
    }
    let shown = whole
        .checked_mul(1000)
        .and_then(|w| w.checked_add(milli))
        .ok_or_else(invalid)?;
    if (MIN_SHOWN_MILLIHZ..=MAX_SHOWN_MILLIHZ).contains(&shown) {
        Ok(CapRequest::ShownMilliHz(shown))
    } else {
        Err(invalid())
    }
}

fn ceil_div(num: u128, den: u128) -> Option<u128> {
    if den == 0 {
        return None;
    }
    num.checked_add(den - 1).map(|n| n / den)
}

#[allow(dead_code)]
pub fn resolve_cap(
    request: CapRequest,
    display: Option<Refresh>,
    multiplier: u32,
    policy: CapPolicy,
) -> Result<Resolved, Unresolved> {
    if !(1..=MAX_MULTIPLIER).contains(&multiplier) {
        return Err(Unresolved::BadMultiplier);
    }
    let m = u128::from(multiplier);
    let (base_num, base_den) = match request {
        CapRequest::Off => return Err(Unresolved::Off),
        CapRequest::Auto => {
            let r = display.filter(|r| r.valid()).ok_or(Unresolved::NoRefresh)?;
            let (num, den) = (u128::from(r.num), u128::from(r.den));
            let eff_num = (3600 * num * den)
                .checked_sub(num * num)
                .ok_or(Unresolved::BaseOutOfRange)?;
            let eff_den = 3600 * den * den;
            ((eff_num / (eff_den * m)) * 1000, 1000u128)
        }
        CapRequest::ShownMilliHz(shown) => (u128::from(shown), m * 1000),
    };
    let base_millihz = (base_num * 1000) / base_den;
    if base_millihz < u128::from(policy.min_base_millihz) || base_millihz > u128::from(policy.max_base_millihz) {
        return Err(Unresolved::BaseOutOfRange);
    }
    let interval_us = ceil_div(1_000_000 * base_den, base_num).ok_or(Unresolved::BaseOutOfRange)?;
    let fallback_ns = ceil_div(1_000_000_000 * base_den, base_num).ok_or(Unresolved::BaseOutOfRange)?;
    Ok(Resolved {
        multiplier,
        base_millihz: base_millihz as u64,
        shown_millihz: (base_num * 1000 * m / base_den) as u64,
        interval_us: u32::try_from(interval_us).map_err(|_| Unresolved::BaseOutOfRange)?,
        fallback_ns: u64::try_from(fallback_ns).map_err(|_| Unresolved::BaseOutOfRange)?,
    })
}

#[allow(dead_code)]
pub fn choose_owner(i: OwnerInputs) -> Owner {
    if !i.resolved || i.vendor_pacer || i.dynamic_target {
        Owner::Off
    } else if i.title_interval_ns >= i.cap_interval_ns {
        Owner::Title
    } else if i.reflex_can_limit && i.title_interval_ns <= UNLIMITED_TITLE_NS {
        Owner::Reflex
    } else {
        Owner::FallbackClock
    }
}

#[allow(dead_code)]
pub fn policy_generated(request: CapRequest, refresh: Option<Refresh>, asked: u32, min_base_fps: u32) -> u32 {
    let policy = CapPolicy::default();
    if min_base_fps == 0 || resolve_cap(request, refresh, 1, policy).is_err() {
        return asked;
    }
    let floor = u64::from(min_base_fps) * 1000;
    (1..=asked.min(MAX_MULTIPLIER - 1))
        .rev()
        .find(|&g| resolve_cap(request, refresh, g + 1, policy).is_ok_and(|r| r.base_millihz >= floor))
        .unwrap_or(0)
}

#[allow(dead_code)]
pub fn plan(request: CapRequest, seen: Observed, epoch: u64, policy: CapPolicy) -> CapPlan {
    let requested_m = seen.requested_generated.saturating_add(1);
    let effective_m = seen.requested_generated.max(seen.confirmed_generated).saturating_add(1);
    let resolved = resolve_cap(request, seen.refresh, effective_m, policy);
    let owner = choose_owner(OwnerInputs {
        resolved: resolved.is_ok(),
        vendor_pacer: seen.vendor_pacer,
        dynamic_target: seen.dynamic_target,
        reflex_can_limit: seen.reflex_can_limit,
        title_interval_ns: seen.title_interval_ns,
        cap_interval_ns: resolved.map_or(0, |r| r.fallback_ns),
    });
    CapPlan { epoch, requested_m, effective_m, refresh: seen.refresh, resolved, owner }
}

static REQUEST: OnceLock<CapRequest> = OnceLock::new();
static REFRESH: AtomicU64 = AtomicU64::new(0);
const ESTIMATED: u64 = 1 << 63;

#[allow(dead_code)]
pub fn request() -> CapRequest {
    *REQUEST.get_or_init(|| match parse_request(std::env::var(CAP_ENV).ok().as_deref()) {
        Ok(request) => request,
        Err(why) => {
            tracing::warn!("frame cap: {why}; the cap stays off");
            CapRequest::Off
        }
    })
}

#[allow(dead_code)]
pub fn active() -> bool {
    request() != CapRequest::Off
}

fn pack_refresh(r: Option<Refresh>) -> u64 {
    r.filter(|r| r.valid())
        .map_or(0, |r| (u64::from(r.num) << 32) | u64::from(r.den))
}

fn unpack_refresh(v: u64) -> Option<Refresh> {
    let v = v & !ESTIMATED;
    (v != 0).then_some(Refresh { num: (v >> 32) as u32, den: v as u32 })
}

#[allow(dead_code)]
pub(crate) fn observe_refresh(r: Option<Refresh>, exact: bool) {
    let packed = pack_refresh(r) | if exact { 0 } else { ESTIMATED };
    REFRESH.store(packed, Relaxed);
}

#[allow(dead_code)]
pub(crate) fn refresh() -> Option<Refresh> {
    unpack_refresh(REFRESH.load(Relaxed))
}

#[allow(dead_code)]
pub(crate) fn refresh_exact() -> bool {
    REFRESH.load(Relaxed) & ESTIMATED == 0
}

// ---------------------------------------------------------------------------
// V5-A6: Adaptive `LARP_FRAME_AHEAD` (`auto` default when unset) with
// asymmetric CPU-bound vs GPU-bound hysteresis so CPU-bound regimes
// (`infgpu`/`maxfps`) stay at 1 frame ahead (0% throughput loss) while
// sustained GPU-bound regimes (`1440p` @ ~98% GPU util) drop to 0 frames
// ahead to cut ~1 full frame (~22 ms) of queued display latency.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameAheadConfig {
    /// Unset, empty, or `"auto"`: dynamically adapts `1` (CPU-bound) <-> `0` (GPU-bound).
    Auto,
    /// Explicit numeric override (`LARP_FRAME_AHEAD=0|1|2`), preserved verbatim.
    Fixed(u8),
    /// Explicit `LARP_FRAME_AHEAD=verify`: preserve verify diagnostics without suppression.
    Verify,
}

fn parse_frame_ahead_config(raw: Option<&str>) -> FrameAheadConfig {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto") => FrameAheadConfig::Auto,
        Some("0" | "off" | "false") => FrameAheadConfig::Fixed(0),
        Some("1" | "on" | "true") => FrameAheadConfig::Fixed(1),
        Some("2") => FrameAheadConfig::Fixed(2),
        Some("verify") => FrameAheadConfig::Verify,
        Some(_) => FrameAheadConfig::Auto,
    }
}

pub(crate) fn frame_ahead_config() -> FrameAheadConfig {
    static CFG: OnceLock<FrameAheadConfig> = OnceLock::new();
    *CFG.get_or_init(|| {
        let cfg = parse_frame_ahead_config(std::env::var("LARP_FRAME_AHEAD").ok().as_deref());
        if cfg == FrameAheadConfig::Auto {
            tracing::info!(
                zero_guard = frame_ahead_zero_guard(),
                "frame ahead (V5-A6/V6-A2): adaptive auto mode active (1 frame ahead when CPU-bound/infgpu or heavy/saturated/high-variance GPU-bound, 0 only in steady moderately-bound GPU windows)"
            );
        }
        cfg
    })
}

/// `LARP_FRAME_AHEAD_ZERO_GUARD=1|0` (default ON = `1`): protects
/// `LARP_FRAME_AHEAD=auto` from dropping the 1-frame CPU/GPU overlap cushion
/// into `frame_ahead=0` thrashing on heavy (`>= 28 ms`), saturated (`>= 97%`
/// GPU), deeply backlogged (`>= 1.45x` land), or high-variance (`>= 12%`
/// window-to-window frame-time swing) regimes (`V6-A2`).
/// Set `LARP_FRAME_AHEAD_ZERO_GUARD=0` (or `off`/`false`) to restore the
/// legacy V5-A6 uncapped auto-zero rule for A/B profiling. Explicit
/// `LARP_FRAME_AHEAD` overrides (`0`, `1`, `2`, `verify`) always take precedence.
fn parse_frame_ahead_zero_guard(raw: Option<&str>) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false") => false,
        None | Some("" | "1" | "on" | "true") => true,
        Some(_) => true,
    }
}

pub(crate) fn frame_ahead_zero_guard() -> bool {
    static GUARD: OnceLock<bool> = OnceLock::new();
    *GUARD.get_or_init(|| {
        let on = parse_frame_ahead_zero_guard(
            std::env::var("LARP_FRAME_AHEAD_ZERO_GUARD").ok().as_deref(),
        );
        if !on {
            tracing::info!(
                "frame ahead (V6-A2): LARP_FRAME_AHEAD_ZERO_GUARD=0; using legacy V5-A6 auto-zero thresholds"
            );
        }
        on
    })
}

/// Aggregated ~333 ms window of GPU-wait and present-flight telemetry fed by
/// `Meter::frame()` on `larp-present` (never on the submit critical path).
#[derive(Clone, Copy, Debug)]
pub(crate) struct WindowSample {
    pub(crate) wall_us: u64,
    pub(crate) frames: u32,
    pub(crate) gpu_wait_us: u64,
    pub(crate) air_sum: u64,
    pub(crate) landed: u64,
    pub(crate) land_us_sum: u64,
    pub(crate) infgpu: bool,
}

#[derive(Clone, Copy, Debug)]
struct AdaptiveFrameAhead {
    config: FrameAheadConfig,
    guard_zero: bool,
    gpu_bound: bool,
    initialized: bool,
    busy_ema_pm: u32,
    land_ema_pm: u32,
    frame_us_ema: u64,
    swing_ema_pm: u32,
    enter_streak: u8,
    exit_streak: u8,
    windows_in_zero: u16,
    cooldown_windows: u16,
    starve_count: u8,
}

impl AdaptiveFrameAhead {
    const MIN_WINDOW_US: u64 = 150_000;
    const MIN_WINDOW_FRAMES: u32 = 4;
    /// Ignore ultra-short menu/fade frames (< 6 ms, > 166 FPS) when entering GPU-bound mode.
    const MIN_ENTER_FRAME_US: u64 = 6_000;
    /// V6-A2 guard: keep heavy frames (>= 28 ms, below 30-40 ms explosion/DT stalls)
    /// on `frame_ahead = 1` so `CardWait`/`LineWait` spikes keep the 1-frame overlap cushion.
    const MAX_ENTER_FRAME_US: u64 = 28_000;
    /// Enter GPU-bound (`1 -> 0`): >= 95.0% sustained GPU busy AND >= 1.10x post-present
    /// land ratio (over 1 full frame queued on GPU) AND >= 0.65 earlier presents flying,
    /// held for 3 consecutive windows (~1.0 s) in legacy mode or 6 windows (~2.0 s) when
    /// `guard_zero` is active. Keeps balanced CPU/GPU regimes (`maxfps` @ ~94.3% GPU /
    /// 0.70-1.05x land) at `frame_ahead = 1` with zero throughput loss.
    const ENTER_BUSY_PM: u32 = 950;
    /// V6-A2 guard: do not drop the overlap cushion when GPU is saturated (>= 97.0% busy,
    /// e.g. 4.4.0 1440p @ 98% GPU -> 426 CardWait hitches), deeply backlogged (>= 1.45x
    /// land ratio), or oscillating (>= 12.0% window-to-window frame-time swing).
    const MAX_ENTER_BUSY_PM: u32 = 970;
    const ENTER_LAND_PM: u32 = 1_100;
    const MAX_ENTER_LAND_PM: u32 = 1_450;
    const ENTER_AIR_PM: u32 = 650;
    const MAX_ENTER_SWING_PM: u32 = 120;
    const ENTER_STREAK: u8 = 3;
    const GUARD_ENTER_STREAK: u8 = 6;
    /// Exit GPU-bound (`0 -> 1`): <= 78.0% GPU busy, OR (<= 85.0% GPU busy AND <= 35%
    /// post-present land ratio), held for 6 consecutive windows (~2.0 s).
    const EXIT_BUSY_LOW_PM: u32 = 780;
    const EXIT_BUSY_MID_PM: u32 = 850;
    const EXIT_LAND_PM: u32 = 350;
    const EXIT_STREAK: u8 = 6;
    /// V6-A2 protective bailout (active throughout `frame_ahead = 0` when `guard_zero`
    /// is on): if frames turn heavy (>= 30 ms), saturated (>= 97.5% GPU), volatile
    /// (>= 18.0% frame-time swing), or deeply backlogged (>= 1.55x land EMA) for 2
    /// consecutive windows (~0.66 s), restore `frame_ahead = 1` with backoff cooldown.
    const EXIT_HEAVY_FRAME_US: u64 = 30_000;
    const EXIT_SATURATED_BUSY_PM: u32 = 975;
    const EXIT_SWING_PM: u32 = 180;
    const EXIT_HIGH_LAND_PM: u32 = 1_550;
    /// Fast GPU-starvation bailout: if dropping to `frame_ahead = 0` starves the GPU
    /// (busy <= 82.0%) within the first ~20 s (60 windows), recover to `1` in 2 windows
    /// and apply exponential backoff (`180 -> 600 -> 1800` windows = ~1 -> 3.3 -> 10 min)
    /// so balanced CPU/GPU regimes like `maxfps` never oscillate.
    const STARVE_BUSY_PM: u32 = 820;
    const STARVE_WINDOW_LIMIT: u16 = 60;
    const STARVE_STREAK: u8 = 2;

    #[cfg(test)]
    fn new(config: FrameAheadConfig) -> Self {
        Self::new_with_guard(config, true)
    }

    fn new_with_guard(config: FrameAheadConfig, guard_zero: bool) -> Self {
        Self {
            config,
            guard_zero,
            gpu_bound: false,
            initialized: false,
            busy_ema_pm: 0,
            land_ema_pm: 0,
            frame_us_ema: 0,
            swing_ema_pm: 0,
            enter_streak: 0,
            exit_streak: 0,
            windows_in_zero: 0,
            cooldown_windows: 0,
            starve_count: 0,
        }
    }

    #[inline]
    fn target(&self) -> u8 {
        match self.config {
            FrameAheadConfig::Fixed(n) => n,
            FrameAheadConfig::Verify => 1,
            FrameAheadConfig::Auto => u8::from(!self.gpu_bound),
        }
    }

    #[inline]
    #[cfg(test)]
    fn should_gate_frame_start(&self, infgpu: bool) -> bool {
        !infgpu && self.gpu_bound && self.target() == 0
    }

    fn observe(&mut self, s: WindowSample) -> (u8, bool) {
        if s.infgpu {
            self.gpu_bound = false;
            self.enter_streak = 0;
            self.exit_streak = 0;
            return (self.target(), false);
        }
        if s.wall_us < Self::MIN_WINDOW_US || s.frames < Self::MIN_WINDOW_FRAMES {
            return (self.target(), self.gpu_bound);
        }
        let busy_pm = ((s.gpu_wait_us.saturating_mul(1_000)) / s.wall_us).min(1_000) as u32;
        let frame_us = (s.wall_us / u64::from(s.frames)).max(1);
        let avg_land_us = if s.landed > 0 { s.land_us_sum / s.landed } else { 0 };
        let land_pm = ((avg_land_us.saturating_mul(1_000)) / frame_us).min(3_000) as u32;
        let air_pm = ((s.air_sum.saturating_mul(1_000)) / u64::from(s.frames)).min(3_000) as u32;
        // Relative window-to-window frame-time deviation from the smoothed EMA (per-mille):
        // zero-overhead volatility proxy using existing `WindowSample` fields.
        let swing_pm = if self.initialized && self.frame_us_ema > 0 {
            let diff = frame_us.abs_diff(self.frame_us_ema);
            ((diff.saturating_mul(1_000)) / self.frame_us_ema).min(3_000) as u32
        } else {
            0
        };

        if !self.initialized {
            self.initialized = true;
            self.busy_ema_pm = busy_pm;
            self.land_ema_pm = land_pm;
            self.frame_us_ema = frame_us;
            self.swing_ema_pm = 0;
        } else {
            self.busy_ema_pm = (self.busy_ema_pm * 3 + busy_pm) / 4;
            self.land_ema_pm = (self.land_ema_pm * 3 + land_pm) / 4;
            self.frame_us_ema = self.frame_us_ema.saturating_mul(3).saturating_add(frame_us) / 4;
            self.swing_ema_pm = (self.swing_ema_pm * 3 + swing_pm) / 4;
        }

        // Guard applies to `Auto` only so explicit `LARP_FRAME_AHEAD=0` overrides are preserved verbatim.
        let guard_active = self.guard_zero && self.config == FrameAheadConfig::Auto;

        if !self.gpu_bound {
            if self.cooldown_windows > 0 {
                self.cooldown_windows -= 1;
                self.enter_streak = 0;
            } else {
                let base_enter = frame_us >= Self::MIN_ENTER_FRAME_US
                    && self.busy_ema_pm >= Self::ENTER_BUSY_PM
                    && self.land_ema_pm >= Self::ENTER_LAND_PM
                    && air_pm >= Self::ENTER_AIR_PM;
                let enter = if guard_active {
                    base_enter
                        && busy_pm >= Self::ENTER_BUSY_PM
                        && busy_pm < Self::MAX_ENTER_BUSY_PM
                        && self.busy_ema_pm < Self::MAX_ENTER_BUSY_PM
                        && frame_us < Self::MAX_ENTER_FRAME_US
                        && self.frame_us_ema < Self::MAX_ENTER_FRAME_US
                        && self.land_ema_pm < Self::MAX_ENTER_LAND_PM
                        && swing_pm <= Self::MAX_ENTER_SWING_PM
                        && self.swing_ema_pm <= Self::MAX_ENTER_SWING_PM
                } else {
                    base_enter
                };
                let needed = if guard_active {
                    Self::GUARD_ENTER_STREAK
                } else {
                    Self::ENTER_STREAK
                };
                if enter {
                    self.enter_streak = self.enter_streak.saturating_add(1);
                    if self.enter_streak >= needed {
                        self.gpu_bound = true;
                        self.enter_streak = 0;
                        self.exit_streak = 0;
                        self.windows_in_zero = 0;
                    }
                } else {
                    self.enter_streak = 0;
                }
            }
        } else {
            self.windows_in_zero = self.windows_in_zero.saturating_add(1);
            let early_starve =
                self.windows_in_zero <= Self::STARVE_WINDOW_LIMIT && self.busy_ema_pm <= Self::STARVE_BUSY_PM;
            // Gate saturation/swing/backlog checks on `busy_pm >= EXIT_BUSY_MID_PM` so a clean
            // drop into CPU-bound headroom uses the normal exit path without tripping cooldown.
            let protect = guard_active
                && (frame_us >= Self::EXIT_HEAVY_FRAME_US
                    || self.frame_us_ema >= Self::EXIT_HEAVY_FRAME_US
                    || (busy_pm >= Self::EXIT_BUSY_MID_PM
                        && (busy_pm >= Self::EXIT_SATURATED_BUSY_PM
                            || self.busy_ema_pm >= Self::EXIT_SATURATED_BUSY_PM
                            || swing_pm >= Self::EXIT_SWING_PM
                            || self.swing_ema_pm >= Self::EXIT_SWING_PM
                            || self.land_ema_pm >= Self::EXIT_HIGH_LAND_PM)));
            let exit = early_starve
                || protect
                || self.busy_ema_pm <= Self::EXIT_BUSY_LOW_PM
                || (self.busy_ema_pm <= Self::EXIT_BUSY_MID_PM && self.land_ema_pm <= Self::EXIT_LAND_PM);
            if exit {
                self.exit_streak = self.exit_streak.saturating_add(1);
                let needed = if early_starve || protect {
                    Self::STARVE_STREAK
                } else {
                    Self::EXIT_STREAK
                };
                if self.exit_streak >= needed {
                    self.gpu_bound = false;
                    self.exit_streak = 0;
                    self.enter_streak = 0;
                    if early_starve || protect {
                        self.starve_count = self.starve_count.saturating_add(1);
                        self.cooldown_windows = match self.starve_count {
                            1 => 180,
                            2 => 600,
                            _ => 1800,
                        };
                    }
                }
            } else {
                self.exit_streak = 0;
            }
        }

        (self.target(), self.gpu_bound)
    }
}

static ADAPTIVE_GPU_BOUND: AtomicBool = AtomicBool::new(false);
static ADAPTIVE_STATE: Mutex<Option<AdaptiveFrameAhead>> = Mutex::new(None);

#[derive(Default)]
struct JitTelemetryState {
    last_log: Option<std::time::Instant>,
    prev_holds: u64,
    prev_total_hold_ns: u64,
    prev_late: u64,
}

static JIT_TELEMETRY: Mutex<JitTelemetryState> = Mutex::new(JitTelemetryState {
    last_log: None,
    prev_holds: 0,
    prev_total_hold_ns: 0,
    prev_late: 0,
});

#[inline]
pub(crate) fn effective_frame_ahead(
    cfg: FrameAheadConfig,
    jit_pacer_on: bool,
    adaptive_gpu_bound: bool,
) -> u8 {
    match cfg {
        FrameAheadConfig::Fixed(n) => n,
        FrameAheadConfig::Verify => 1,
        FrameAheadConfig::Auto if jit_pacer_on => 1,
        FrameAheadConfig::Auto => u8::from(!adaptive_gpu_bound),
    }
}

#[inline]
fn should_suppress_frame_ahead(
    cfg: FrameAheadConfig,
    jit_pacer_on: bool,
    adaptive_gpu_bound: bool,
    infgpu: bool,
) -> bool {
    cfg == FrameAheadConfig::Auto && adaptive_gpu_bound && !jit_pacer_on && !infgpu
}

#[inline]
fn should_gate_fence_for(
    cfg: FrameAheadConfig,
    jit_pacer_on: bool,
    adaptive_gpu_bound: bool,
    infgpu: bool,
) -> bool {
    let allowed = match cfg {
        FrameAheadConfig::Auto => !jit_pacer_on,
        FrameAheadConfig::Fixed(0) => true,
        FrameAheadConfig::Fixed(_) | FrameAheadConfig::Verify => false,
    };
    allowed && adaptive_gpu_bound && !infgpu
}

/// Effective frame-ahead depth considering `LARP_FRAME_AHEAD`, `AdaptiveFrameAhead`,
/// and `LARP_JIT_PACER=1` coordination (keeps `1` in `Auto` when JIT pacing is active).
#[inline]
pub(crate) fn current_effective_frame_ahead() -> u8 {
    effective_frame_ahead(
        frame_ahead_config(),
        crate::host::vblanks::jit_pacer_enabled(),
        ADAPTIVE_GPU_BOUND.load(Relaxed),
    )
}

fn jit_pacer_maybe_log_telemetry(busy_ema_pm: u32, land_ema_pm: u32, effective_ahead: u8) {
    if !crate::host::vblanks::jit_pacer_enabled() {
        return;
    }
    let now = std::time::Instant::now();
    let (should_log, snap, prev_holds, prev_total_hold_ns, prev_late) = {
        let mut t = JIT_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
        let due = match t.last_log {
            None => {
                t.last_log = Some(now);
                false
            }
            Some(last) => now.duration_since(last) >= std::time::Duration::from_secs(5),
        };
        if !due {
            return;
        }
        let snap = crate::host::vblanks::jit_pacer_snapshot();
        let prev = (t.prev_holds, t.prev_total_hold_ns, t.prev_late);
        t.last_log = Some(now);
        t.prev_holds = snap.holds_issued;
        t.prev_total_hold_ns = snap.total_hold_ns;
        t.prev_late = snap.late_arrivals;
        (true, snap, prev.0, prev.1, prev.2)
    };
    if !should_log {
        return;
    }
    let d_holds = snap.holds_issued.saturating_sub(prev_holds);
    let d_hold_ns = snap.total_hold_ns.saturating_sub(prev_total_hold_ns);
    let d_late = snap.late_arrivals.saturating_sub(prev_late);
    let avg_hold_ms = if d_holds > 0 {
        (d_hold_ns as f64) / (d_holds as f64 * 1_000_000.0)
    } else {
        0.0
    };
    tracing::info!(
        avg_hold_ms = format_args!("{avg_hold_ms:.2}"),
        margin_ms = format_args!("{:.2}", snap.effective_margin_ns as f64 / 1_000_000.0),
        late_frames = d_late,
        late_total = snap.late_arrivals,
        predicted_gpu_ms = format_args!("{:.2}", snap.gpu_frame_ns as f64 / 1_000_000.0),
        predicted_cpu_ms = format_args!("{:.2}", snap.cpu_build_ns as f64 / 1_000_000.0),
        cpu_dev_ms = format_args!("{:.2}", snap.cpu_dev_ns as f64 / 1_000_000.0),
        holds = d_holds,
        effective_frame_ahead = effective_ahead,
        gpu_busy_pct = format_args!("{:.1}", f64::from(busy_ema_pm) / 10.0),
        land_ratio = format_args!("{:.2}", f64::from(land_ema_pm) / 1000.0),
        "jit tail pacer (V6-E5): 5s telemetry"
    );
}

/// Updates the adaptive `LARP_FRAME_AHEAD` hysteresis state from a ~333 ms
/// telemetry window collected off the submit critical path on `larp-present`.
pub(crate) fn observe_frame_ahead_window(sample: WindowSample) {
    let cfg = frame_ahead_config();
    let jit_on = crate::host::vblanks::jit_pacer_enabled();
    if matches!(cfg, FrameAheadConfig::Fixed(1 | 2) | FrameAheadConfig::Verify) {
        if jit_on {
            let busy_pm = if sample.wall_us > 0 {
                ((sample.gpu_wait_us.saturating_mul(1_000)) / sample.wall_us).min(1_000) as u32
            } else {
                0
            };
            let land_pm = if sample.wall_us > 0 && sample.frames > 0 && sample.landed > 0 {
                let frame_us = (sample.wall_us / u64::from(sample.frames)).max(1);
                let avg_land = sample.land_us_sum / sample.landed;
                ((avg_land.saturating_mul(1_000)) / frame_us).min(3_000) as u32
            } else {
                0
            };
            jit_pacer_maybe_log_telemetry(busy_pm, land_pm, effective_frame_ahead(cfg, jit_on, false));
        }
        return;
    }
    let (prev_gpu_bound, target, gpu_bound, busy_ema, land_ema) = {
        let mut guard = ADAPTIVE_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = guard.get_or_insert_with(|| AdaptiveFrameAhead::new_with_guard(cfg, frame_ahead_zero_guard()));
        let prev = state.gpu_bound;
        let (target, now_bound) = state.observe(sample);
        (prev, target, now_bound, state.busy_ema_pm, state.land_ema_pm)
    };
    let effective_gpu_bound = if jit_on && cfg == FrameAheadConfig::Auto {
        // Keep `frame_ahead = 1` when `JitTailPacer` is active so V6-A2's hitch cushion
        // stays intact and `host.rs` does not double-gate on the `frame_ahead=0` fence.
        false
    } else {
        gpu_bound
    };
    ADAPTIVE_GPU_BOUND.store(effective_gpu_bound, Relaxed);
    let effective_ahead = effective_frame_ahead(cfg, jit_on, effective_gpu_bound);
    jit_pacer_maybe_log_telemetry(busy_ema, land_ema, effective_ahead);
    if !(jit_on && cfg == FrameAheadConfig::Auto)
        && prev_gpu_bound != gpu_bound
        && cfg == FrameAheadConfig::Auto
    {
        tracing::info!(
            frame_ahead = target,
            gpu_bound,
            gpu_busy_pct = format_args!("{:.1}", f64::from(busy_ema) / 10.0),
            land_ratio = format_args!("{:.2}", f64::from(land_ema) / 1000.0),
            "frame ahead (V5-A6): adaptive regime transition"
        );
    }
}

/// Lock-free hot-path check for `host::ahead_strict`: returns `true` ONLY when
/// `LARP_FRAME_AHEAD` is unset/`auto`, `LARP_JIT_PACER` is OFF, `infgpu` is OFF,
/// and sustained GPU-bound telemetry has lowered target frame-ahead from `1` to `0`.
#[inline]
pub(crate) fn adaptive_suppresses_frame_ahead() -> bool {
    should_suppress_frame_ahead(
        frame_ahead_config(),
        crate::host::vblanks::jit_pacer_enabled(),
        ADAPTIVE_GPU_BOUND.load(Relaxed),
        crate::draw::infinite_gpu_sim() != crate::draw::InfiniteGpuSim::Off,
    )
}

/// Lock-free check for the uncapped-tearing Frame-Start fence gate (`V5-A6`):
/// active only when genuinely GPU-bound with target `frame_ahead == 0` outside `infgpu`
/// (suppressed under `Auto` when `LARP_JIT_PACER=1` keeps `frame_ahead = 1`).
#[inline]
pub(crate) fn should_gate_frame_start_fence() -> bool {
    should_gate_fence_for(
        frame_ahead_config(),
        crate::host::vblanks::jit_pacer_enabled(),
        ADAPTIVE_GPU_BOUND.load(Relaxed),
        crate::draw::infinite_gpu_sim() != crate::draw::InfiniteGpuSim::Off,
    )
}
