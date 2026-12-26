//! Wheel-slip and ABS Xbox impulse-trigger synthesis (`W20E-1`, clean-room).
//!
//! Maps normalized left/right tire-slip telemetry plus brake/throttle demand
//! to left/right Xbox impulse-trigger motor speeds (`0..=65535`). Disabled when
//! `LARP_TRIGGER_RUMBLE=0` or `LARP_IMPULSE_WHEELS=0`. Automatically decays to
//! `(0, 0)` when telemetry goes stale or speed drops below [`MIN_SPEED_MPS`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Minimum vehicle speed (m/s) before slip feedback drives the triggers.
pub const MIN_SPEED_MPS: f32 = 2.0;
/// Telemetry age after which cached wheel-slip values are considered stale and stop firing.
pub const STALE_AFTER: Duration = Duration::from_millis(250);
/// Minimum slip ratio (`0.0..=1.0`) before trigger feedback engages.
pub const SLIP_DEADZONE: f32 = 0.08;
/// Maximum impulse motor contribution mixed onto Xbox triggers (`~75%` of `u16::MAX`).
pub const MAX_IMPULSE: u16 = 49_152;

/// Stage 0 counter: non-zero wheel-slip impulse frames emitted.
static WHEEL_PULSES: AtomicU64 = AtomicU64::new(0);

/// Latest wheel telemetry sample shared between gameplay hooks and the SDL thread.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelTelemetry {
    /// Front/left lockup or slip ratio (`0.0..=1.0`).
    pub slip_left: f32,
    /// Rear/right wheelspin or slip ratio (`0.0..=1.0`).
    pub slip_right: f32,
    /// Brake pedal demand (`0.0..=1.0`).
    pub brake: f32,
    /// Throttle pedal demand (`0.0..=1.0`).
    pub throttle: f32,
    /// Vehicle speed in meters per second.
    pub speed_mps: f32,
}

static STATE: std::sync::Mutex<Option<(WheelTelemetry, Instant)>> = std::sync::Mutex::new(None);

/// Whether wheel-slip Xbox impulse synthesis is active (`LARP_IMPULSE_WHEELS`, default ON).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_IMPULSE_WHEELS").map_or(true, |v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            )
        })
    })
}

/// Publishes a fresh wheel-slip sample (called from gameplay/vehicle hooks).
#[allow(dead_code)]
pub fn set_telemetry(sample: WheelTelemetry) {
    set_telemetry_at(sample, Instant::now());
}

/// Publishes a wheel-slip sample stamped at `at` (deterministic test entry point).
pub fn set_telemetry_at(sample: WheelTelemetry, at: Instant) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some((sample, at));
}

/// Clears cached wheel telemetry immediately (e.g. on exit vehicle or disconnect).
#[allow(dead_code)]
pub fn clear() {
    *STATE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Total non-zero wheel-slip impulse frames emitted since process start (Stage 0 counter).
#[allow(dead_code)]
pub fn pulse_count() -> u64 {
    WHEEL_PULSES.load(Ordering::Relaxed)
}

/// Pure synthesis curve: converts `sample` to `(left_trigger, right_trigger)` speeds.
/// Left trigger tracks braking/ABS lockup; right trigger tracks wheelspin under throttle.
pub fn compute(sample: WheelTelemetry) -> (u16, u16) {
    if !sample.speed_mps.is_finite() || sample.speed_mps < MIN_SPEED_MPS {
        return (0, 0);
    }
    let clean = |v: f32| {
        if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
    };
    let speed_gain = ((sample.speed_mps - MIN_SPEED_MPS) / 18.0).clamp(0.25, 1.0);
    let shape = |slip: f32, pedal: f32| -> u16 {
        let s = clean(slip);
        let p = clean(pedal);
        if s <= SLIP_DEADZONE || p <= 0.05 {
            return 0;
        }
        let norm = ((s - SLIP_DEADZONE) / (1.0 - SLIP_DEADZONE)).clamp(0.0, 1.0);
        // Mild squared response keeps light scrubbing subtle and hard lockup/spin crisp.
        let shaped = (norm * (0.4 + 0.6 * norm)) * p * speed_gain;
        (shaped * f32::from(MAX_IMPULSE)).round().clamp(0.0, f32::from(MAX_IMPULSE)) as u16
    };
    let lt = shape(sample.slip_left, sample.brake);
    let rt = shape(sample.slip_right, sample.throttle);
    (lt, rt)
}

/// Returns the current wheel-slip impulse speeds, or `(0, 0)` when disabled or stale.
pub fn current_at(now: Instant) -> (u16, u16) {
    if !enabled() {
        return (0, 0);
    }
    let sample = {
        let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some((s, at)) = *guard else {
            return (0, 0);
        };
        if now.saturating_duration_since(at) > STALE_AFTER {
            return (0, 0);
        }
        s
    };
    let out = compute(sample);
    if out != (0, 0) {
        WHEEL_PULSES.fetch_add(1, Ordering::Relaxed);
    }
    out
}

/// Mixes title trigger rumble with wheel-slip impulse triggers without overflowing `u16`.
#[inline]
pub fn mix(base: (u16, u16), wheels: (u16, u16)) -> (u16, u16) {
    (base.0.saturating_add(wheels.0), base.1.saturating_add(wheels.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_or_below_deadzone_emits_zero() {
        assert_eq!(
            compute(WheelTelemetry {
                slip_left: 1.0,
                slip_right: 1.0,
                brake: 1.0,
                throttle: 1.0,
                speed_mps: 0.5,
            }),
            (0, 0)
        );
        assert_eq!(
            compute(WheelTelemetry {
                slip_left: SLIP_DEADZONE,
                slip_right: SLIP_DEADZONE,
                brake: 1.0,
                throttle: 1.0,
                speed_mps: 25.0,
            }),
            (0, 0)
        );
        assert_eq!(
            compute(WheelTelemetry {
                slip_left: f32::NAN,
                slip_right: f32::INFINITY,
                brake: 1.0,
                throttle: 1.0,
                speed_mps: 20.0,
            }),
            (0, 0)
        );
    }

    #[test]
    fn braking_drives_left_and_throttle_drives_right_with_bounded_mix() {
        let lockup = compute(WheelTelemetry {
            slip_left: 0.9,
            slip_right: 0.0,
            brake: 1.0,
            throttle: 0.0,
            speed_mps: 25.0,
        });
        assert!(lockup.0 > 0 && lockup.0 <= MAX_IMPULSE);
        assert_eq!(lockup.1, 0);

        let wheelspin = compute(WheelTelemetry {
            slip_left: 0.0,
            slip_right: 0.85,
            brake: 0.0,
            throttle: 1.0,
            speed_mps: 20.0,
        });
        assert_eq!(wheelspin.0, 0);
        assert!(wheelspin.1 > 0 && wheelspin.1 <= MAX_IMPULSE);

        assert_eq!(mix((60_000, 100), (10_000, 200)), (u16::MAX, 300));
    }

    #[test]
    fn stale_wheel_telemetry_decays_to_zero() {
        let t0 = Instant::now();
        set_telemetry_at(
            WheelTelemetry {
                slip_left: 0.7,
                slip_right: 0.7,
                brake: 1.0,
                throttle: 1.0,
                speed_mps: 22.0,
            },
            t0,
        );
        if enabled() {
            assert_ne!(current_at(t0 + Duration::from_millis(50)), (0, 0));
        }
        assert_eq!(current_at(t0 + STALE_AFTER + Duration::from_millis(1)), (0, 0));
        clear();
    }
}
