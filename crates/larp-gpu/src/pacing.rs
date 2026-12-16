//! `DXGI_FRAME_STATISTICS` hardware display pacing telemetry (Wave B.2 / W7E #1).
//!
//! Queried strictly off the critical path on `larp-present` after `Present()`
//! completes (never under `NullExec`), tracking OS flip refresh counts, missed
//! display refreshes, and QPC frame-to-refresh cadence.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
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

/// Counters since process start: `[samples, glitches (refresh_delta > 1 && present_delta == 1), failed_queries]`.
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

fn apply_feedback_sample(d_present: u32, d_refresh: u32, d_qpc: i64, freq: i64) {
    if d_present == 1 && d_qpc > 0 && freq > 0 {
        let inst_us = ((d_qpc as u128).saturating_mul(1_000_000) / (freq as u128)) as u64;
        if (1_000..=250_000).contains(&inst_us) {
            let prev = SYNC_INTERVAL_US.load(Relaxed);
            let ema = if prev == 0 { inst_us } else { (prev * 7 + inst_us) / 8 };
            SYNC_INTERVAL_US.store(ema, Relaxed);
        }
    }
    let glitch = (d_present == 1 && d_refresh > 1) || d_present > 1;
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

    apply_feedback_sample(d_present, d_refresh, d_qpc, qpc_freq());
    let samples = COUNTS[0].fetch_add(1, Relaxed) + 1;
    let glitch = d_present == 1 && d_refresh > 1;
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
    fn closed_loop_feedback_backs_off_and_decays_after_clean_frames() {
        SYNC_INTERVAL_US.store(0, Relaxed);
        RECENT_GLITCHES.store(0, Relaxed);
        CLEAN_STREAK.store(0, Relaxed);
        apply_feedback_sample(1, 2, 70_000, 10_000_000);
        assert_eq!(headroom_backoff_us(), 100);
        assert_eq!(feedback().sync_us, 7_000);
        for _ in 0..59 {
            apply_feedback_sample(1, 1, 70_000, 10_000_000);
        }
        assert_eq!(headroom_backoff_us(), 100);
        apply_feedback_sample(1, 1, 70_000, 10_000_000);
        assert_eq!(headroom_backoff_us(), 0);
        SYNC_INTERVAL_US.store(0, Relaxed);
        RECENT_GLITCHES.store(0, Relaxed);
        CLEAN_STREAK.store(0, Relaxed);
    }
}
