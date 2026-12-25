//! Pure, zero-global-lock `FrameCadenceEngine` Mode A/B/C/D state machine (`FN2-DSP.1`).

use std::time::{Duration, Instant};

/// Stall threshold above which the two-stage limiter resets its reserve and phase.
pub const STALL_RESET_GAP: Duration = Duration::from_millis(250);
pub const RESERVE_MIN: Duration = Duration::from_millis(1);
pub const RESERVE_MAX: Duration = Duration::from_millis(6);
pub const RESERVE_MARGIN: Duration = Duration::from_micros(300);
pub const RESERVE_INITIAL: Duration = Duration::from_millis(4);
/// Overrun reporting threshold (sub-100 us pre-`Present()` precision target).
pub const REPORT_OVERRUN: Duration = Duration::from_micros(100);
/// Final QPC spin tail budget (`<= 200 us`).
pub const SPIN_TAIL: Duration = Duration::from_micros(200);
pub const MIN_CAPPED_FPS: u32 = 30;
pub const MAX_CAPPED_FPS: u32 = 240;

/// Single mutually-exclusive pacing owner for the current frame.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CadenceAuthority {
    VendorLatencySdk = 0,
    UncappedRenderGate = 1,
    TwoStageFlatLimiter = 2,
    FrameGenPaced = 3,
}

impl CadenceAuthority {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::VendorLatencySdk,
            1 => Self::UncappedRenderGate,
            2 => Self::TwoStageFlatLimiter,
            3 => Self::FrameGenPaced,
            _ => Self::UncappedRenderGate,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VendorLatencySdk => "VendorLatencySdk",
            Self::UncappedRenderGate => "UncappedRenderGate",
            Self::TwoStageFlatLimiter => "TwoStageFlatLimiter",
            Self::FrameGenPaced => "FrameGenPaced",
        }
    }
}

/// Pure inputs determining which [`CadenceAuthority`] owns pacing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuthorityInputs {
    pub fg_active: bool,
    pub reflex_sleep_pacing: bool,
    pub reflex_has_limit: bool,
    pub antilag_ready: bool,
    pub cap_fps: u32,
    pub present_gate_enabled: bool,
}

/// Resolves the single mutually-exclusive [`CadenceAuthority`] from runtime inputs.
#[inline]
pub const fn select_authority(inputs: AuthorityInputs) -> CadenceAuthority {
    let capped = inputs.cap_fps >= MIN_CAPPED_FPS && inputs.cap_fps <= MAX_CAPPED_FPS;
    if inputs.fg_active {
        CadenceAuthority::FrameGenPaced
    } else if inputs.reflex_sleep_pacing && (!capped || inputs.reflex_has_limit) {
        CadenceAuthority::VendorLatencySdk
    } else if inputs.antilag_ready && !capped {
        CadenceAuthority::VendorLatencySdk
    } else if capped && inputs.present_gate_enabled {
        CadenceAuthority::TwoStageFlatLimiter
    } else {
        CadenceAuthority::UncappedRenderGate
    }
}

/// Whether Mode B (`present_pacer.rs` closed-loop render gate) is permitted to sleep.
#[inline]
pub const fn allows_render_gate_sleep(
    authority: CadenceAuthority,
    present_pacer_enabled: bool,
) -> bool {
    matches!(authority, CadenceAuthority::UncappedRenderGate) && present_pacer_enabled
}

/// Whether legacy `frame.rs` origin sleep is permitted. Always `false` under
/// the single-authority engine.
#[inline]
pub const fn allows_origin_sleep(_authority: CadenceAuthority) -> bool {
    false
}

/// Whether Mode C (`TwoStageFlatLimiter`) owns the `FLIP` split deadline + pre-`Present()` gate.
#[inline]
pub const fn allows_two_stage_gate(authority: CadenceAuthority) -> bool {
    matches!(authority, CadenceAuthority::TwoStageFlatLimiter)
}

/// Whether Mode A (`VendorLatencySdk`) owns submission sleep.
#[inline]
pub const fn allows_vendor_sdk_sleep(authority: CadenceAuthority) -> bool {
    matches!(authority, CadenceAuthority::VendorLatencySdk)
}

/// Maximum absorption jitter before restarting the grid: `min(3% of interval, 500 us)`.
#[inline]
pub fn wake_tolerance(interval: Duration) -> Duration {
    (interval.saturating_mul(3) / 100).min(Duration::from_micros(500))
}

/// Refines rounded microsecond intervals for standard refresh caps (`30/60/92/120/144/165/240`)
/// to exact integer-nanosecond periods (sub-0.5 ns drift per frame).
pub fn precise_period(period: Duration) -> Duration {
    let us = period.as_micros();
    if us == 0 {
        return period;
    }
    let fps = (1_000_000 + us / 2) / us;
    if fps > 0 {
        let rounded_us = (1_000_000 + fps / 2) / fps;
        if rounded_us == us {
            return Duration::from_nanos(((1_000_000_000 + fps / 2) / fps) as u64);
        }
    }
    period
}

/// Parses a default-ON boolean environment value (`0/off/false/no` disables).
pub fn parse_default_on(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Pending second-stage deadline armed at `FLIP` for consumption right before `Present()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateToken {
    pub deadline: Instant,
    pub released: Instant,
    pub reserve: Duration,
    pub interval: Duration,
}

/// Outcome of one [`TwoStageState::complete_gate`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateOutcome {
    pub held: bool,
    pub overrun: bool,
    pub stall_reset: bool,
    pub blocked: Duration,
    pub late: Duration,
    pub anchored_deadline: Instant,
    pub reserve: Duration,
}

/// Pure, lock-free-owned state machine for Mode C (`TwoStageFlatLimiter`).
#[derive(Default)]
pub struct TwoStageState {
    pending: Option<GateToken>,
    last_complete: Option<Instant>,
    peak_work: Duration,
}

impl TwoStageState {
    pub const fn new() -> Self {
        Self {
            pending: None,
            last_complete: None,
            peak_work: Duration::ZERO,
        }
    }

    #[inline]
    pub fn take_pending(&mut self) -> Option<GateToken> {
        self.pending.take()
    }

    #[inline]
    pub fn set_pending(&mut self, token: GateToken) {
        self.pending = Some(token);
    }

    #[inline]
    pub fn clear_pending(&mut self) {
        self.pending = None;
    }

    #[inline]
    pub fn peak_work(&self) -> Duration {
        self.peak_work
    }

    /// Computes the stage-1 coarse release time (`deadline - reserve`) and arms
    /// the stage-2 pre-`Present()` [`GateToken`] on one shared `FLIP` deadline.
    pub fn split_flip(
        &mut self,
        now: Instant,
        interval: Duration,
        deadline: Instant,
        planned: Duration,
    ) -> Option<Instant> {
        let period = precise_period(interval);
        if period < Duration::from_millis(4) || planned.is_zero() {
            self.pending = None;
            return None;
        }
        if self.pending.take().is_some()
            || self
                .last_complete
                .is_none_or(|prev| now.saturating_duration_since(prev) > STALL_RESET_GAP)
        {
            self.peak_work = RESERVE_INITIAL;
        }
        let reserve = (self.peak_work + RESERVE_MARGIN)
            .clamp(RESERVE_MIN, RESERVE_MAX.min(period * 55 / 100));
        let release_at = deadline.checked_sub(reserve.min(planned))?;
        self.pending = Some(GateToken {
            deadline,
            released: release_at,
            reserve,
            interval: period,
        });
        Some(release_at)
    }

    /// Consumes the armed [`GateToken`] right before `Present()`, running `wait_fn`
    /// only when arriving ahead of `deadline`, resetting cleanly on `>250 ms` stalls.
    pub fn complete_gate(
        &mut self,
        ready: Instant,
        wait_fn: impl FnOnce(Instant) -> Instant,
    ) -> Option<GateOutcome> {
        let token = self.pending.take()?;
        let held = ready < token.deadline;
        let entry = if held { wait_fn(token.deadline) } else { ready };
        let blocked = entry.saturating_duration_since(ready);
        let late = entry.saturating_duration_since(token.deadline);
        let stall_reset = entry.saturating_duration_since(token.released) > STALL_RESET_GAP;
        let overrun = held && late > REPORT_OVERRUN;
        if stall_reset {
            self.peak_work = RESERVE_INITIAL;
            self.last_complete = None;
        } else {
            let work = ready.saturating_duration_since(token.released);
            self.peak_work = work
                .max(self.peak_work.saturating_sub(self.peak_work / 500))
                .min(RESERVE_MAX - RESERVE_MARGIN);
            self.last_complete = Some(entry);
        }
        let anchored_deadline = if ready <= token.deadline && late <= wake_tolerance(token.interval)
        {
            token.deadline
        } else {
            entry
        };
        Some(GateOutcome {
            held,
            overrun,
            stall_reset,
            blocked,
            late,
            anchored_deadline,
            reserve: token.reserve,
        })
    }
}

/// Convenience alias representing the pure `FrameCadenceEngine` state machine.
pub type FrameCadenceEngine = TwoStageState;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_authority_covers_all_four_mutually_exclusive_modes() {
        let fg = AuthorityInputs {
            fg_active: true,
            reflex_sleep_pacing: true,
            reflex_has_limit: true,
            antilag_ready: true,
            cap_fps: 60,
            present_gate_enabled: true,
        };
        assert_eq!(select_authority(fg), CadenceAuthority::FrameGenPaced);
        assert!(!allows_render_gate_sleep(CadenceAuthority::FrameGenPaced, true));
        assert!(!allows_origin_sleep(CadenceAuthority::FrameGenPaced));
        assert!(!allows_two_stage_gate(CadenceAuthority::FrameGenPaced));
        assert!(!allows_vendor_sdk_sleep(CadenceAuthority::FrameGenPaced));

        for cap in [30, 60, 92, 120, 144, 165, 240] {
            let auth = select_authority(AuthorityInputs {
                cap_fps: cap,
                present_gate_enabled: true,
                ..Default::default()
            });
            assert_eq!(auth, CadenceAuthority::TwoStageFlatLimiter, "cap={cap}");
            assert!(allows_two_stage_gate(auth));
            assert!(!allows_render_gate_sleep(auth, true));
        }

        for fg_active in [false, true] {
            for reflex_sleep_pacing in [false, true] {
                for reflex_has_limit in [false, true] {
                    for antilag_ready in [false, true] {
                        for cap_fps in [0, 60, 144, 1000] {
                            for present_gate_enabled in [false, true] {
                                let auth = select_authority(AuthorityInputs {
                                    fg_active,
                                    reflex_sleep_pacing,
                                    reflex_has_limit,
                                    antilag_ready,
                                    cap_fps,
                                    present_gate_enabled,
                                });
                                let owners = usize::from(allows_vendor_sdk_sleep(auth))
                                    + usize::from(allows_render_gate_sleep(auth, true))
                                    + usize::from(allows_two_stage_gate(auth))
                                    + usize::from(allows_origin_sleep(auth))
                                    + usize::from(auth == CadenceAuthority::FrameGenPaced);
                                assert_eq!(owners, 1);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn two_stage_limiter_absorbs_variance_and_resets_after_250ms_stall() {
        let mut st = FrameCadenceEngine::new();
        let t0 = Instant::now();
        let interval = Duration::from_micros(8_333);
        let d1 = t0 + interval;
        let rel1 = st.split_flip(t0, interval, d1, interval).expect("split armed");
        let out1 = st
            .complete_gate(rel1 + Duration::from_micros(2_500), |dl| {
                dl + Duration::from_micros(40)
            })
            .expect("outcome");
        assert!(out1.held && !out1.overrun && !out1.stall_reset);
        assert_eq!(out1.anchored_deadline, d1);

        let d2 = d1 + interval;
        let _ = st.split_flip(d1, interval, d2, interval).expect("split armed");
        let stalled = d2 + Duration::from_millis(300);
        let out2 = st.complete_gate(stalled, |dl| dl).expect("outcome");
        assert!(!out2.held && out2.stall_reset);
        assert_eq!(st.peak_work(), RESERVE_INITIAL);
    }

    #[test]
    fn wake_tolerance_and_precise_period_and_kill_switch_behave_cleanly() {
        assert_eq!(wake_tolerance(Duration::from_micros(33_333)), Duration::from_micros(500));
        assert_eq!(wake_tolerance(Duration::from_micros(8_333)), Duration::from_nanos(249_990));
        assert_eq!(precise_period(Duration::from_micros(8_333)), Duration::from_nanos(8_333_333));
        assert_eq!(precise_period(Duration::from_micros(6_944)), Duration::from_nanos(6_944_444));
        assert!(parse_default_on(None));
        assert!(parse_default_on(Some("1")));
        assert!(!parse_default_on(Some("0")));
        assert!(!parse_default_on(Some(" off ")));
    }
}
