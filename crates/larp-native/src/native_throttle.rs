//! Native KBM vehicle throttle/burnout helpers, stale synthetic-trigger
//! watchdog (`109-jf e60047c`), and overlay cursor reclaim (`karma_mouse`).
//!
//! Loaded from `native_input.rs` via `#[path = "native_throttle.rs"]`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Minimum brake floor applied when both gas (`W`) and brake (`S`) are held
/// during a stationary burnout or brake-boost launch.
pub const THROTTLE_MIN_BRAKE: f32 = 0.9;

/// Maximum vehicle speed (m/s) treated as stationary for `W+S` burnout preservation.
pub const BURNOUT_STATIONARY_MPS: f32 = 1.5;

/// Timeout after which an unrefreshed synthetic trigger hold is forced back to `0.0`
/// so a missed key-up or overlay transition cannot stick gas/brake/fire (`109-jf e60047c`).
pub const SYNTHETIC_TRIGGER_STALE_AFTER: Duration = Duration::from_millis(750);

/// Stage 0 counter: stale synthetic triggers cleared by [`SyntheticTriggerWatchdog`].
static WATCHDOG_RESETS: AtomicU64 = AtomicU64::new(0);
/// Stage 0 counter: stationary `W+S` burnouts preserved with [`THROTTLE_MIN_BRAKE`].
static BURNOUT_HOLDS: AtomicU64 = AtomicU64::new(0);
/// Stage 0 counter: cursor reclaim nudges triggered when an overlay closes.
static CURSOR_RECLAIMS: AtomicU64 = AtomicU64::new(0);
static WATCHDOG_WARNED: AtomicBool = AtomicBool::new(false);

/// Result of resolving keyboard gas/brake inputs with stationary burnout support.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrottleResult {
    pub gas: f32,
    pub brake: f32,
    pub burnout: bool,
}

/// Preserves stationary `W+S` `keyboard_burnout` and enforces the [`THROTTLE_MIN_BRAKE`]
/// (`0.9`) floor when both gas and brake are held simultaneously at low speed.
pub fn resolve_throttle(gas_raw: f32, brake_raw: f32, speed_mps: f32) -> ThrottleResult {
    let clamp01 = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let gas = clamp01(gas_raw);
    let brake = clamp01(brake_raw);
    let stationary = speed_mps.is_finite() && speed_mps.abs() <= BURNOUT_STATIONARY_MPS;
    if gas > 0.0 && brake > 0.0 && stationary {
        BURNOUT_HOLDS.fetch_add(1, Ordering::Relaxed);
        ThrottleResult {
            gas,
            brake: brake.max(THROTTLE_MIN_BRAKE),
            burnout: true,
        }
    } else {
        ThrottleResult {
            gas,
            brake,
            burnout: false,
        }
    }
}

/// Convenience predicate returning true when stationary `W+S` burnout is active.
pub fn keyboard_burnout(gas_down: bool, brake_down: bool, speed_mps: f32) -> bool {
    gas_down
        && brake_down
        && speed_mps.is_finite()
        && speed_mps.abs() <= BURNOUT_STATIONARY_MPS
}

/// Watchdog preventing synthetic trigger values (`[LT, RT]`) from remaining stuck
/// after focus loss, overlay open, or a missed release packet (`109-jf e60047c`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SyntheticTriggerWatchdog {
    values: [f32; 2],
    last_refresh: Option<Instant>,
}

impl SyntheticTriggerWatchdog {
    pub const fn new() -> Self {
        Self {
            values: [0.0, 0.0],
            last_refresh: None,
        }
    }

    /// Updates a synthetic trigger (`index`: `0` = LT/brake, `1` = RT/gas) and refreshes the timer.
    pub fn refresh(&mut self, index: usize, value: f32, now: Instant) {
        if let Some(slot) = self.values.get_mut(index) {
            *slot = if value.is_finite() { value.clamp(0.0, 1.0) } else { 0.0 };
            self.last_refresh = Some(now);
        }
    }

    /// Returns active `[LT, RT]` values, clearing both and returning `true` in `.1`
    /// if the watchdog tripped due to staleness or an overlay/unfocused state.
    pub fn poll(&mut self, now: Instant, focused: bool, overlay_open: bool) -> ([f32; 2], bool) {
        let nonzero = self.values[0] > 0.0 || self.values[1] > 0.0;
        if !nonzero {
            return ([0.0, 0.0], false);
        }
        let stale = self
            .last_refresh
            .is_none_or(|at| now.saturating_duration_since(at) > SYNTHETIC_TRIGGER_STALE_AFTER);
        if !focused || overlay_open || stale {
            self.values = [0.0, 0.0];
            self.last_refresh = None;
            WATCHDOG_RESETS.fetch_add(1, Ordering::Relaxed);
            return ([0.0, 0.0], true);
        }
        (self.values, false)
    }

    /// Clears all synthetic trigger state immediately.
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.values = [0.0, 0.0];
        self.last_refresh = None;
    }
}

/// Overlay cursor reclaim state machine (`karma_mouse`): detects overlay
/// open -> close edges and requests a cursor recapture once focus is back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KarmaCursorReclaim {
    was_overlay_open: bool,
    pending_reclaim: bool,
}

impl KarmaCursorReclaim {
    pub const fn new() -> Self {
        Self {
            was_overlay_open: false,
            pending_reclaim: false,
        }
    }

    /// Advances reclaim tracking; returns `true` on the frame where cursor capture
    /// should be restored to the game window.
    pub fn step(&mut self, overlay_open: bool, focused: bool, captured: bool) -> bool {
        if overlay_open {
            self.was_overlay_open = true;
            self.pending_reclaim = false;
            return false;
        }
        if self.was_overlay_open {
            self.was_overlay_open = false;
            self.pending_reclaim = true;
        }
        if self.pending_reclaim && focused {
            self.pending_reclaim = false;
            if !captured {
                CURSOR_RECLAIMS.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        false
    }
}

static WATCHDOG: Mutex<SyntheticTriggerWatchdog> = Mutex::new(SyntheticTriggerWatchdog::new());
static CURSOR_RECLAIM: Mutex<KarmaCursorReclaim> = Mutex::new(KarmaCursorReclaim::new());

/// Records a live synthetic trigger update from `native_input::analog_vehicle_trigger`.
pub fn note_trigger(is_brake: bool, depth: f32) {
    let mut guard = WATCHDOG.lock().unwrap_or_else(|e| e.into_inner());
    guard.refresh(usize::from(!is_brake), depth, Instant::now());
}

/// Per-frame watchdog and `karma_mouse` cursor reclaim tick called from `native_input::input_update`.
pub fn step_frame(focused: bool, overlay_open: bool) {
    let tripped = {
        let mut guard = WATCHDOG.lock().unwrap_or_else(|e| e.into_inner());
        guard.poll(Instant::now(), focused, overlay_open).1
    };
    if tripped && !WATCHDOG_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            resets = WATCHDOG_RESETS.load(Ordering::Relaxed),
            "native_throttle: cleared stale synthetic trigger (109-jf e60047c watchdog)"
        );
    }

    let captured = larp_hle::native::mouse_captured();
    let should_reclaim = CURSOR_RECLAIM
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .step(overlay_open, focused, captured);
    if should_reclaim {
        reclaim_foreground_cursor();
    }
}

fn reclaim_foreground_cursor() {
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId, PostMessageW, WM_NULL,
    };
    // SAFETY: queries foreground HWND owned by this process and posts a benign WM_NULL nudge
    // so the window thread re-enters its capture restoration path on the cursor owner thread.
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return;
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, &mut pid);
        if pid == GetCurrentProcessId() {
            let _ = PostMessageW(hwnd, WM_NULL, 0, 0);
        }
    }
}

/// Stage 0 snapshot `(burnout_holds, watchdog_resets, cursor_reclaims)`.
#[allow(dead_code)]
pub fn counters() -> (u64, u64, u64) {
    (
        BURNOUT_HOLDS.load(Ordering::Relaxed),
        WATCHDOG_RESETS.load(Ordering::Relaxed),
        CURSOR_RECLAIMS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_ws_burnout_enforces_min_brake_floor() {
        let held = resolve_throttle(1.0, 0.2, 0.0);
        assert!(held.burnout);
        assert_eq!(held.gas, 1.0);
        assert_eq!(held.brake, THROTTLE_MIN_BRAKE);
        assert!(keyboard_burnout(true, true, 1.5));

        let moving = resolve_throttle(1.0, 0.2, 12.0);
        assert!(!moving.burnout);
        assert_eq!(moving.brake, 0.2);
        assert!(!keyboard_burnout(true, true, 5.0));

        let single = resolve_throttle(1.0, 0.0, 0.0);
        assert!(!single.burnout);
        assert_eq!(single.brake, 0.0);
    }

    #[test]
    fn synthetic_trigger_watchdog_clears_stale_unfocused_or_overlay_holds() {
        let t0 = Instant::now();
        let mut wd = SyntheticTriggerWatchdog::new();
        wd.refresh(1, 0.85, t0);
        assert_eq!(wd.poll(t0 + Duration::from_millis(100), true, false), ([0.0, 0.85], false));

        // Stale past timeout resets cleanly.
        assert_eq!(
            wd.poll(t0 + SYNTHETIC_TRIGGER_STALE_AFTER + Duration::from_millis(1), true, false),
            ([0.0, 0.0], true)
        );

        // Focus loss or overlay open clears immediately.
        wd.refresh(0, 0.6, t0);
        assert_eq!(wd.poll(t0, false, false), ([0.0, 0.0], true));
        wd.refresh(1, 0.5, t0);
        assert_eq!(wd.poll(t0, true, true), ([0.0, 0.0], true));
    }

    #[test]
    fn karma_cursor_reclaim_fires_once_after_overlay_closes() {
        let mut r = KarmaCursorReclaim::new();
        assert!(!r.step(false, true, false));
        assert!(!r.step(true, true, false));
        assert!(!r.step(true, true, false));
        // Unfocused when overlay closes: waits until focus returns.
        assert!(!r.step(false, false, false));
        // Focus returns while still uncaptured: fires once.
        assert!(r.step(false, true, false));
        assert!(!r.step(false, true, false));
        // Already captured when overlay closes: does not fire redundantly.
        assert!(!r.step(true, true, true));
        assert!(!r.step(false, true, true));
    }
}
