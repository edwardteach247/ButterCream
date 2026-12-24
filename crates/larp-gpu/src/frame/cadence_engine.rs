//! `FN2-DSP.1`: Unified single-authority frame cadence state machine.
//!
//! Consolidates pacing authority across the runtime into four mutually-exclusive
//! modes so vendor latency SDKs, the uncapped closed-loop render gate, the capped
//! two-stage flat limiter, and frame generation never double-sleep or fight over
//! the swapchain flip queue:
//!
//! - **Mode A (`VendorLatencySdk`):** NVIDIA Reflex Sleep or AMD Anti-Lag 2 owns
//!   submission pacing. Both `present_pacer` and `frame.rs` origin sleep auto-bypass.
//!   DXGI waitable swapchain flag is omitted whenever `antilag::suppresses_waitable_object()`
//!   is true (`HA-PF8 #2`, `66-native 49bf62b3`).
//! - **Mode B (`UncappedRenderGate`):** Uncapped GPU-bound (no Reflex/AL2/FG).
//!   `present_pacer.rs` closed-loop QPC + hardware-GPU-time render gate owns pacing
//!   with effective flip queue depth `1` (`DisplayLatency < 1.25x FT`).
//! - **Mode C (`TwoStageFlatLimiter`):** Capped `30..=240` FPS with FG off
//!   (`W19A-1`, `01-vodka 2c42a212..cf1a1825` concept, `LARP_PRESENT_GATE=0`
//!   kill-switch, default ON). Splits one `FLIP` deadline into a coarse
//!   `D - reserve` wake at `FLIP` plus a sub-100 us pre-`Present()` high-res wait
//!   ([`pre_present_gate`]) absorbing `<= min(3%, 500 us)` submission variance,
//!   while suppressing Mode B `present_pacer` sleep so capped GPU-bound scenes
//!   never double-sleep.
//! - **Mode D (`FrameGenPaced`):** DLSS-FG / FSR-FG / XeSS-FG / MVFG active.
//!   FG pacer owns cadence plus `slfg::FocusGate` pause-on-unfocus (`W18A-7 #3`).
//!   Never creates a dedicated FG present queue (`0x887A002B` TDR hazard).
//!   Preserves ButterCream's `LARP_FRAME_GENERATOR` numeric ABI
//!   (`1=dlss, 2=fsr, 3=mvfg, 4=ditto, 5=skodar, 6=xess`).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Stall threshold above which the two-stage limiter resets its reserve and phase.
pub(crate) const STALL_RESET_GAP: Duration = Duration::from_millis(250);
const RESERVE_MIN: Duration = Duration::from_millis(1);
const RESERVE_MAX: Duration = Duration::from_millis(6);
const RESERVE_MARGIN: Duration = Duration::from_micros(300);
const RESERVE_INITIAL: Duration = Duration::from_millis(4);
/// Overrun reporting threshold (sub-100 us pre-`Present()` precision target).
const REPORT_OVERRUN: Duration = Duration::from_micros(100);
/// Final QPC spin tail budget (`<= 200 us`).
const SPIN_TAIL: Duration = Duration::from_micros(200);
const MIN_CAPPED_FPS: u32 = 30;
const MAX_CAPPED_FPS: u32 = 240;

/// Single mutually-exclusive pacing owner for the current frame.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CadenceAuthority {
    VendorLatencySdk = 0,
    UncappedRenderGate = 1,
    TwoStageFlatLimiter = 2,
    FrameGenPaced = 3,
}

impl CadenceAuthority {
    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::VendorLatencySdk,
            1 => Self::UncappedRenderGate,
            2 => Self::TwoStageFlatLimiter,
            3 => Self::FrameGenPaced,
            _ => Self::UncappedRenderGate,
        }
    }

    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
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
pub(crate) struct AuthorityInputs {
    pub(crate) fg_active: bool,
    pub(crate) reflex_sleep_pacing: bool,
    pub(crate) reflex_has_limit: bool,
    pub(crate) antilag_ready: bool,
    pub(crate) cap_fps: u32,
    pub(crate) present_gate_enabled: bool,
}

/// Resolves the single mutually-exclusive [`CadenceAuthority`] from runtime inputs.
#[inline]
pub(crate) const fn select_authority(inputs: AuthorityInputs) -> CadenceAuthority {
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
pub(crate) const fn allows_render_gate_sleep(
    authority: CadenceAuthority,
    present_pacer_enabled: bool,
) -> bool {
    matches!(authority, CadenceAuthority::UncappedRenderGate) && present_pacer_enabled
}

/// Whether legacy `frame.rs` origin sleep is permitted. Always `false` under
/// the single-authority engine: Mode A uses vendor SDK sleep, Mode B uses
/// `present_pacer`, Mode C splits `FLIP` + [`pre_present_gate`], Mode D uses FG.
#[inline]
pub(crate) const fn allows_origin_sleep(_authority: CadenceAuthority) -> bool {
    false
}

/// Whether Mode C (`TwoStageFlatLimiter`) owns the `FLIP` split deadline + pre-`Present()` gate.
#[inline]
pub(crate) const fn allows_two_stage_gate(authority: CadenceAuthority) -> bool {
    matches!(authority, CadenceAuthority::TwoStageFlatLimiter)
}

/// Whether Mode A (`VendorLatencySdk`) owns submission sleep.
#[inline]
pub(crate) const fn allows_vendor_sdk_sleep(authority: CadenceAuthority) -> bool {
    matches!(authority, CadenceAuthority::VendorLatencySdk)
}

/// Maximum absorption jitter before restarting the grid: `min(3% of interval, 500 us)`.
#[inline]
pub(crate) fn wake_tolerance(interval: Duration) -> Duration {
    (interval.saturating_mul(3) / 100).min(Duration::from_micros(500))
}

/// Refines rounded microsecond intervals for standard refresh caps (`30/60/92/120/144/165/240`)
/// to exact integer-nanosecond periods (sub-0.5 ns drift per frame).
pub(crate) fn precise_period(period: Duration) -> Duration {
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

fn parse_default_on(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Kill-switch for Mode C Two-Stage Flat Limiter (`LARP_PRESENT_GATE=0` disables; default ON).
pub(crate) fn present_gate_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_default_on(std::env::var("LARP_PRESENT_GATE").ok().as_deref());
        tracing::info!(
            on,
            "cadence_engine: two-stage flat limiter (LARP_PRESENT_GATE=0 disables)"
        );
        on
    })
}

#[inline]
fn fg_active_live() -> bool {
    crate::slfg::live()
        || crate::xefg::presents()
        || crate::dlssfg::running().is_some()
        || crate::dlssfg::generated_each() != 0
}

#[inline]
fn effective_cap_u32() -> u32 {
    let cap = crate::framecap::effective_cap_fps();
    if cap > 0.0 && cap < crate::framecap::UNCAPPED_FPS {
        cap.round() as u32
    } else {
        super::cap_fps()
    }
}

fn live_inputs() -> AuthorityInputs {
    AuthorityInputs {
        fg_active: fg_active_live(),
        reflex_sleep_pacing: crate::reflex::is_sleep_pacing(),
        reflex_has_limit: crate::reflex::has_limit(),
        antilag_ready: crate::antilag::ready(),
        cap_fps: effective_cap_u32(),
        present_gate_enabled: present_gate_enabled(),
    }
}

static AUTHORITY: AtomicU8 = AtomicU8::new(CadenceAuthority::UncappedRenderGate as u8);
static GATE_HELD: AtomicU64 = AtomicU64::new(0);
static GATE_OVERRUNS: AtomicU64 = AtomicU64::new(0);
static DOUBLE_SLEEPS_PREVENTED: AtomicU64 = AtomicU64::new(0);
static AL2_WAITABLE_OMITTED: AtomicU64 = AtomicU64::new(0);
static FOCUS_FG_PAUSED: AtomicBool = AtomicBool::new(false);
static TWO_PLANE_FG_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Refreshes and publishes the current frame's mutually-exclusive [`CadenceAuthority`].
#[inline]
pub(crate) fn refresh_authority() -> CadenceAuthority {
    let next = select_authority(live_inputs());
    let prev = CadenceAuthority::from_u8(AUTHORITY.swap(next as u8, Ordering::AcqRel));
    if prev != next {
        tracing::debug!(from = prev.as_str(), to = next.as_str(), "cadence_engine: authority switched");
    }
    next
}

/// Returns the current published [`CadenceAuthority`] without locking.
#[inline]
pub(crate) fn authority() -> CadenceAuthority {
    CadenceAuthority::from_u8(AUTHORITY.load(Ordering::Acquire))
}

/// True when `present_pacer.rs` (Mode B) is the sole sleep authority right now.
#[inline]
pub(crate) fn allow_present_pacer_sleep() -> bool {
    let auth = refresh_authority();
    allows_render_gate_sleep(auth, crate::reflex::present_pacer::enabled())
}

/// True when Mode C (`TwoStageFlatLimiter`) is the active authority.
#[inline]
pub(crate) fn is_two_stage_active() -> bool {
    allows_two_stage_gate(refresh_authority())
}

/// Effective flip queue depth (`1` in Modes B and C so `DisplayLatency < 1.25x FT`,
/// `< 8.5 ms` @ 144 Hz). Coordinator hook for `host.rs` `PresentFlipLane`.
#[allow(dead_code)]
#[inline]
pub(crate) fn effective_flip_queue_depth() -> usize {
    let _ = authority();
    1
}

#[inline]
pub(crate) fn note_double_sleep_prevented() {
    DOUBLE_SLEEPS_PREVENTED.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_al2_waitable_omitted() {
    AL2_WAITABLE_OMITTED.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn set_focus_fg_paused(paused: bool) {
    FOCUS_FG_PAUSED.store(paused, Ordering::Release);
}

#[inline]
pub(crate) fn note_two_plane_fg_frame() {
    TWO_PLANE_FG_FRAMES.fetch_add(1, Ordering::Relaxed);
}

#[allow(dead_code)]
#[inline]
pub(crate) fn two_plane_fg_frames() -> u64 {
    TWO_PLANE_FG_FRAMES.load(Ordering::Relaxed)
}

/// Pending second-stage deadline armed at `FLIP` for consumption right before `Present()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GateToken {
    pub(crate) deadline: Instant,
    pub(crate) released: Instant,
    pub(crate) reserve: Duration,
    pub(crate) interval: Duration,
}

/// Outcome of one [`TwoStageState::complete_gate`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GateOutcome {
    pub(crate) held: bool,
    pub(crate) overrun: bool,
    pub(crate) stall_reset: bool,
    pub(crate) blocked: Duration,
    pub(crate) late: Duration,
    pub(crate) anchored_deadline: Instant,
    pub(crate) reserve: Duration,
}

/// Pure, testable state machine for Mode C (`TwoStageFlatLimiter`).
#[derive(Default)]
pub(crate) struct TwoStageState {
    pending: Option<GateToken>,
    last_complete: Option<Instant>,
    peak_work: Duration,
}

impl TwoStageState {
    pub(crate) const fn new() -> Self {
        Self {
            pending: None,
            last_complete: None,
            peak_work: Duration::ZERO,
        }
    }

    /// Computes the stage-1 coarse release time (`deadline - reserve`) and arms
    /// the stage-2 pre-`Present()` [`GateToken`] on one shared `FLIP` deadline.
    pub(crate) fn split_flip(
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
        // Allow up to 55% of the frame interval within the 6 ms ceiling (120 FPS headroom).
        let reserve =
            (self.peak_work + RESERVE_MARGIN).clamp(RESERVE_MIN, RESERVE_MAX.min(period * 55 / 100));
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
    pub(crate) fn complete_gate(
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
        let anchored_deadline = if ready <= token.deadline && late <= wake_tolerance(token.interval) {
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

    #[cfg(test)]
    fn peak(&self) -> Duration {
        self.peak_work
    }
}

static TWO_STAGE: Mutex<TwoStageState> = Mutex::new(TwoStageState::new());
static GATE_ARMED: AtomicBool = AtomicBool::new(false);

/// Arms the Mode C stage-2 pre-`Present()` gate from `frame.rs` on `FLIP`, returning
/// the stage-1 coarse wake timestamp (`D - reserve`).
pub(crate) fn split_flip_deadline(
    now: Instant,
    interval: Duration,
    start: Instant,
    target: Duration,
    planned: Duration,
) -> Option<Instant> {
    if !allows_two_stage_gate(refresh_authority()) {
        return None;
    }
    let deadline = start.checked_add(target)?;
    let mut state = TWO_STAGE.lock().unwrap_or_else(|e| e.into_inner());
    let release_at = state.split_flip(now, interval, deadline, planned);
    GATE_ARMED.store(release_at.is_some(), Ordering::Release);
    release_at
}

/// Drops any stale armed Mode C gate when the frame cap or authority changes.
pub(crate) fn clear_two_stage_gate() {
    if !GATE_ARMED.swap(false, Ordering::AcqRel) {
        return;
    }
    TWO_STAGE.lock().unwrap_or_else(|e| e.into_inner()).pending = None;
}

/// Sub-100 us pre-`Present()` high-resolution wait for Mode C (`TwoStageFlatLimiter`).
///
/// Exact 1-line hook for `host.rs` right before `swap_chain.Present()` (after
/// dropping any `guest_order` mutex so submit/present threads never stall behind
/// the remaining microseconds of the frame interval).
#[allow(dead_code)]
pub(crate) fn pre_present_gate() {
    if !GATE_ARMED.load(Ordering::Acquire) {
        return;
    }
    let auth = refresh_authority();
    if !allows_two_stage_gate(auth) {
        clear_two_stage_gate();
        return;
    }
    let ready = Instant::now();
    let outcome = {
        let mut state = TWO_STAGE.lock().unwrap_or_else(|e| e.into_inner());
        let token = state.pending.take();
        GATE_ARMED.store(false, Ordering::Release);
        let Some(token) = token else { return };
        state.pending = Some(token);
        drop(state);
        // Perform the sleep outside `TWO_STAGE` lock so `FLIP` never blocks on it.
        let entry = if ready < token.deadline {
            let rem = token.deadline.saturating_duration_since(ready);
            if rem > SPIN_TAIL {
                let coarse = rem - SPIN_TAIL;
                if !super::wait_hires(coarse)
                    && let Some(fb) = coarse.checked_sub(Duration::from_micros(1_100))
                    && !fb.is_zero()
                {
                    std::thread::sleep(fb);
                }
            }
            while Instant::now() < token.deadline {
                for _ in 0..16 {
                    std::hint::spin_loop();
                }
            }
            Instant::now()
        } else {
            ready
        };
        let mut state = TWO_STAGE.lock().unwrap_or_else(|e| e.into_inner());
        state.pending = Some(token);
        state.complete_gate(ready, |_| entry)
    };
    if let Some(out) = outcome {
        if out.held {
            GATE_HELD.fetch_add(1, Ordering::Relaxed);
        }
        if out.overrun {
            GATE_OVERRUNS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Emits 5 s Stage 0 telemetry from `reflex::line()`.
pub(crate) fn line() {
    let authority = refresh_authority();
    let gate_held = GATE_HELD.swap(0, Ordering::Relaxed);
    let overruns = GATE_OVERRUNS.swap(0, Ordering::Relaxed);
    let double_sleeps_prevented = DOUBLE_SLEEPS_PREVENTED.swap(0, Ordering::Relaxed);
    let al2_waitable_omitted = AL2_WAITABLE_OMITTED.swap(0, Ordering::Relaxed);
    let focus_fg_paused = FOCUS_FG_PAUSED.load(Ordering::Relaxed);
    let two_plane_fg_frames = TWO_PLANE_FG_FRAMES.load(Ordering::Relaxed);
    tracing::info!(
        authority = authority.as_str(),
        gate_held,
        overruns,
        double_sleeps_prevented,
        al2_waitable_omitted,
        focus_fg_paused,
        two_plane_fg_frames,
        "cadence_engine: authority={} gate_held={} overruns={} double_sleeps_prevented={} al2_waitable_omitted={} focus_fg_paused={}",
        authority.as_str(),
        gate_held,
        overruns,
        double_sleeps_prevented,
        al2_waitable_omitted,
        focus_fg_paused,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_authority_covers_all_four_mutually_exclusive_modes() {
        // Mode D: FG always wins regardless of Reflex, Anti-Lag 2, or cap.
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

        // Mode A: Uncapped Reflex or Anti-Lag 2 owns submission pacing.
        let reflex = AuthorityInputs {
            reflex_sleep_pacing: true,
            cap_fps: 0,
            present_gate_enabled: true,
            ..Default::default()
        };
        assert_eq!(select_authority(reflex), CadenceAuthority::VendorLatencySdk);
        let reflex_capped = AuthorityInputs {
            reflex_sleep_pacing: true,
            reflex_has_limit: true,
            cap_fps: 120,
            present_gate_enabled: true,
            ..Default::default()
        };
        assert_eq!(select_authority(reflex_capped), CadenceAuthority::VendorLatencySdk);
        let al2 = AuthorityInputs {
            antilag_ready: true,
            cap_fps: 1000,
            present_gate_enabled: true,
            ..Default::default()
        };
        assert_eq!(select_authority(al2), CadenceAuthority::VendorLatencySdk);
        assert!(allows_vendor_sdk_sleep(CadenceAuthority::VendorLatencySdk));
        assert!(!allows_render_gate_sleep(CadenceAuthority::VendorLatencySdk, true));
        assert!(!allows_two_stage_gate(CadenceAuthority::VendorLatencySdk));

        // Mode C: Capped 30..=240 FPS with FG off selects TwoStageFlatLimiter and suppresses Mode B!
        for cap in [30, 60, 92, 120, 144, 165, 240] {
            let capped = AuthorityInputs {
                cap_fps: cap,
                present_gate_enabled: true,
                ..Default::default()
            };
            let auth = select_authority(capped);
            assert_eq!(auth, CadenceAuthority::TwoStageFlatLimiter, "cap={cap}");
            assert!(allows_two_stage_gate(auth));
            assert!(!allows_render_gate_sleep(auth, true), "Mode C MUST suppress Mode B sleep");
            assert!(!allows_origin_sleep(auth));
            assert!(!allows_vendor_sdk_sleep(auth));
        }

        // Mode C kill-switch (`LARP_PRESENT_GATE=0`) falls back cleanly to Mode B.
        let gate_off = AuthorityInputs {
            cap_fps: 120,
            present_gate_enabled: false,
            ..Default::default()
        };
        assert_eq!(select_authority(gate_off), CadenceAuthority::UncappedRenderGate);

        // Mode B: Uncapped with no vendor SDK or FG selects UncappedRenderGate.
        let uncapped = AuthorityInputs {
            cap_fps: 0,
            present_gate_enabled: true,
            ..Default::default()
        };
        let auth_b = select_authority(uncapped);
        assert_eq!(auth_b, CadenceAuthority::UncappedRenderGate);
        assert!(allows_render_gate_sleep(auth_b, true));
        assert!(!allows_render_gate_sleep(auth_b, false));
        assert!(!allows_origin_sleep(auth_b));
        assert!(!allows_two_stage_gate(auth_b));
        assert!(!allows_vendor_sdk_sleep(auth_b));

        // Exactly at most ONE sleep owner across every combination of inputs.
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
                                assert_eq!(owners, 1, "exactly one cadence owner required");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn two_stage_limiter_absorbs_variance_and_resets_after_250ms_stall() {
        let mut st = TwoStageState::new();
        let t0 = Instant::now();
        let interval = Duration::from_micros(8_333); // 120 FPS

        // Frame 1: splits 8.333 ms deadline with initial 4.3 ms reserve (<= 55% = 4.583 ms).
        let d1 = t0 + interval;
        let rel1 = st.split_flip(t0, interval, d1, interval).expect("split armed");
        assert!(rel1 < d1 && rel1 >= t0);
        let ready1 = rel1 + Duration::from_micros(2_500);
        // Simulate 40 us wake jitter (well under 3% / 250 us tolerance).
        let out1 = st
            .complete_gate(ready1, |dl| dl + Duration::from_micros(40))
            .expect("outcome");
        assert!(out1.held);
        assert!(!out1.overrun);
        assert!(!out1.stall_reset);
        assert_eq!(out1.anchored_deadline, d1);

        // Exceeding 100 us reports overrun while staying anchored under wake_tolerance.
        let d2 = d1 + interval;
        let rel2 = st.split_flip(d1, interval, d2, interval).expect("split armed");
        let out2 = st
            .complete_gate(rel2 + Duration::from_micros(2_000), |dl| {
                dl + Duration::from_micros(150)
            })
            .expect("outcome");
        assert!(out2.overrun);
        assert_eq!(out2.anchored_deadline, d2);

        // Stall > 250 ms resets peak_work back to RESERVE_INITIAL and re-anchors to entry.
        let d3 = d2 + interval;
        let _ = st.split_flip(d2, interval, d3, interval).expect("split armed");
        let stalled_at = d3 + Duration::from_millis(300);
        let out3 = st.complete_gate(stalled_at, |dl| dl).expect("outcome");
        assert!(!out3.held);
        assert!(out3.stall_reset);
        assert_eq!(out3.anchored_deadline, stalled_at);
        assert_eq!(st.peak(), RESERVE_INITIAL);
        assert_eq!(effective_flip_queue_depth(), 1);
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
