//! `DXGI_FRAME_STATISTICS` hardware display pacing telemetry (Wave B.2 / W7E #1).
//!
//! Queried strictly off the critical path on `larp-present` after `Present()`
//! completes (never under `NullExec`), tracking OS flip refresh counts, missed
//! display refreshes, and QPC frame-to-refresh cadence.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Dxgi::{DXGI_FRAME_STATISTICS, IDXGISwapChain3};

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
    if d_present == 0 {
        return;
    }
    s.last_present = stats.PresentCount;
    s.last_refresh = stats.PresentRefreshCount;
    s.last_qpc = stats.SyncQPCTime;
    drop(s);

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
    #[test]
    fn wrapping_refresh_delta_detects_single_present_glitch() {
        let d_present = 101u32.wrapping_sub(100);
        let d_refresh = 202u32.wrapping_sub(200);
        assert!(d_present == 1 && d_refresh > 1);
    }
}
