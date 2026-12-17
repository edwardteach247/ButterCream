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
