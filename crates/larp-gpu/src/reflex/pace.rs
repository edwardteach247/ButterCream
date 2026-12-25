// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! `LARP_REFLEX_SLEEP=margin:<ms>` and `adapt[:<max ms>]`: the driver's
//! Reflex sleep, cut short on a dedicated helper thread so the GPU graphics
//! queue never runs dry (`55-larp-lite bf51c70f`).
//!
//! - `margin:<ms>`: fixed trim (`margin:0`: helper thread with no trim).
//! - `adapt[:<max ms>]` (default max 6 ms): adapts the trim per frame from the
//!   GPU graphics queue idle time before the frame's work is queued
//!   ([`title_send`]), growing by `idle + SLACK_US` (capped at `STEP_US`) and
//!   decaying by `DECAY_US` per non-idle frame.
//! - `LARP_REFLEX_SUBMIT_MARK=first` (unset: `origin`): places `SubmitStart`
//!   at the frame's first title send rather than at the origin event.

use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Fence};
use windows::Win32::System::Threading::CreateEventW;

#[inline]
pub(super) fn fence_completed_valid(done: u64) -> bool {
    done != u64::MAX
}

/// True when a `NvAPI_D3D_GetLatency` timestamp is neither unset (`0`) nor a
/// device-loss / sentinel value (`u64::MAX`, `V7-A2`).
#[inline]
pub(super) fn ts_valid(ts: u64) -> bool {
    ts != 0 && ts != u64::MAX
}

/// Target render-to-present queue slack (us) for `CpuSleep::Auto` (`W14C-8`).
const AUTO_TARGET_SLACK_US: u64 = 1_000;
/// Maximum sleep trim (us) applied by `CpuSleep::Auto`.
const AUTO_MAX_TRIM_US: u64 = ADAPT_MAX_US;
/// Maximum valid interval sample (us) accepted from `GetLatency` (250 ms).
const AUTO_MAX_SAMPLE_US: u64 = 250_000;
/// Minimum trim step-up (us) when queue slack exceeds `AUTO_TARGET_SLACK_US`.
const AUTO_MIN_STEP_US: u64 = 100;

/// Live render-to-present queue slack extracted from `NV_LATENCY_RESULT_PARAMS_V1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct QueueSlackSample {
    pub sim_to_submit_us: u64,
    pub submit_to_present_us: u64,
    pub sim_to_present_us: u64,
    pub os_queue_us: u64,
    pub gpu_us: u64,
    pub excess_queue_us: u64,
}

fn span_us([start, end]: [u64; 2]) -> Option<u64> {
    if !ts_valid(start) || !ts_valid(end) || end < start {
        return None;
    }
    let us = end - start;
    (us <= AUTO_MAX_SAMPLE_US).then_some(us)
}

fn has_sentinel_ts(r: &super::FrameTiming) -> bool {
    [
        r.input,
        r.sim[0],
        r.sim[1],
        r.submit[0],
        r.submit[1],
        r.present[0],
        r.present[1],
        r.driver[0],
        r.driver[1],
        r.os_queue[0],
        r.os_queue[1],
        r.gpu[0],
        r.gpu[1],
    ]
    .contains(&u64::MAX)
}

/// Computes `sim_start -> render_submit -> present_end` queue slack from one
/// `FrameTiming` report, rejecting `0` / `u64::MAX` sentinels and >250 ms gaps.
pub(super) fn compute_queue_slack(r: &super::FrameTiming) -> Option<QueueSlackSample> {
    if has_sentinel_ts(r) {
        return None;
    }
    let sim_to_submit_us = span_us([r.sim[0], r.submit[0]]).unwrap_or(0);
    let submit_to_present_us = span_us([r.submit[0], r.present[1]]).unwrap_or(0);
    let sim_to_present_us = span_us([r.sim[0], r.present[1]]).unwrap_or(0);
    let os_queue_us = span_us(r.os_queue).unwrap_or(0);
    let gpu_us = span_us(r.gpu).unwrap_or(0);
    if sim_to_submit_us == 0 && submit_to_present_us == 0 && os_queue_us == 0 {
        return None;
    }
    let overhang_us = submit_to_present_us.saturating_sub(gpu_us);
    let excess_queue_us = os_queue_us.max(overhang_us).min(AUTO_MAX_SAMPLE_US);
    Some(QueueSlackSample {
        sim_to_submit_us,
        submit_to_present_us,
        sim_to_present_us,
        os_queue_us,
        gpu_us,
        excess_queue_us,
    })
}

/// Computes consecutive-frame GPU idle gap (us) between the previous frame's
/// GPU finish and the current frame's GPU start, rejecting gaps >250 ms or sentinels.
fn frame_gpu_idle_us(prev_frame_id: u64, prev_gpu_end: u64, r: &super::FrameTiming) -> u64 {
    if prev_frame_id == 0 || r.frame_id != prev_frame_id.saturating_add(1) {
        return 0;
    }
    if !ts_valid(prev_gpu_end) || !ts_valid(r.gpu[0]) || r.gpu[0] < prev_gpu_end {
        return 0;
    }
    let gap = r.gpu[0] - prev_gpu_end;
    if gap > AUTO_MAX_SAMPLE_US { 0 } else { gap }
}

/// Pure adaptive sleep-trim step for `CpuSleep::Auto` (`W14C-8`).
///
/// Only grows trim (shortens the driver's Reflex sleep) when the OS queue is
/// tight (`os_queue_us <= AUTO_TARGET_SLACK_US`) AND the GPU actually sat idle
/// between consecutive frames (`gpu_idle_us > SLACK_US`). When `os_queue_us` is
/// elevated (GPU-bound), cutting sleep shorter piles more frames onto an already
/// saturated queue (`CardWait` +70%, `>=100ms` +45%, `Disp p99` +8.2 ms on 1440p
/// RTX 5060 Laptop), so trim decays back toward `0`. Immediately resets to `0`
/// on `device_lost` (`u64::MAX` TDR guard).
pub(super) fn slack_trim_step(
    cur_trim_us: u64,
    os_queue_us: u64,
    gpu_idle_us: u64,
    device_lost: bool,
) -> u64 {
    if device_lost {
        return 0;
    }
    if os_queue_us > AUTO_TARGET_SLACK_US {
        return cur_trim_us.saturating_sub(DECAY_US);
    }
    if gpu_idle_us > SLACK_US {
        let grow = ((gpu_idle_us - SLACK_US) / 2).clamp(AUTO_MIN_STEP_US, STEP_US);
        cur_trim_us.saturating_add(grow).min(AUTO_MAX_TRIM_US)
    } else {
        cur_trim_us.saturating_sub(DECAY_US)
    }
}

static AUTO_TRIM_US: AtomicU64 = AtomicU64::new(0);
static AUTO_LAST_FRAME_ID: AtomicU64 = AtomicU64::new(0);
static AUTO_PREV_GPU_END: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn auto_trim_us() -> u64 {
    AUTO_TRIM_US.load(Relaxed)
}

/// Feeds fresh `NvAPI_D3D_GetLatency` reports into the lock-free `CpuSleep::Auto`
/// controller, preserving `u64::MAX` device-loss safety (`V7-A2`).
pub(super) fn observe_latency_reports(reports: &[super::FrameTiming], device_lost: bool) -> u64 {
    if device_lost {
        AUTO_TRIM_US.store(0, Release);
        AUTO_PREV_GPU_END.store(0, Release);
        return 0;
    }
    let mut last_id = AUTO_LAST_FRAME_ID.load(Acquire);
    let mut prev_gpu_end = AUTO_PREV_GPU_END.load(Acquire);
    let start_id = last_id;
    let mut trim = AUTO_TRIM_US.load(Acquire);
    let mut saw_sentinel = false;
    for r in reports {
        if has_sentinel_ts(r) {
            saw_sentinel = true;
            continue;
        }
        if r.frame_id <= last_id {
            continue;
        }
        if let Some(sample) = compute_queue_slack(r) {
            let idle_us = frame_gpu_idle_us(last_id, prev_gpu_end, r);
            trim = slack_trim_step(trim, sample.os_queue_us, idle_us, false);
            last_id = r.frame_id;
            prev_gpu_end = if ts_valid(r.gpu[1]) { r.gpu[1] } else { 0 };
        }
    }
    if saw_sentinel {
        AUTO_TRIM_US.store(0, Release);
        AUTO_PREV_GPU_END.store(0, Release);
        return 0;
    }
    if last_id > start_id {
        AUTO_LAST_FRAME_ID.fetch_max(last_id, Release);
        AUTO_PREV_GPU_END.store(prev_gpu_end, Release);
        AUTO_TRIM_US.store(trim, Release);
    }
    trim
}

/// How the update thread waits for the driver's Reflex sleep.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Pace {
    /// On the update thread itself, to completion.
    Driver,
    /// On the dedicated sleeper thread, cut short by a fixed trim (µs).
    Margin { us: u64 },
    /// On the dedicated sleeper thread, cut short by an adaptive trim (µs).
    Adapt { max_us: u64 },
}

/// Default ceiling for `adapt` without an explicit `<max ms>`.
const ADAPT_MAX_US: u64 = 6_000;
/// Hard cap for any trim or adaptive max.
const TRIM_CAP_US: u64 = 20_000;
/// Queued headroom aimed for beyond measured GPU idle (`adapt`).
pub(super) const SLACK_US: u64 = 750;
/// Maximum trim growth per frame (`adapt`).
pub(super) const STEP_US: u64 = 2_000;
/// Trim decay per busy frame (`adapt`).
pub(super) const DECAY_US: u64 = 20;
/// Idle intervals shorter than this are ignored as fence-observation jitter.
const IDLE_FLOOR_US: u64 = 50;

/// Parses `margin:<ms>`, `adapt`, or `adapt:<ms>`; returns `None` for other tokens.
pub(super) fn parse(word: &str) -> Option<Result<Pace, String>> {
    let ms = |text: &str| -> Result<u64, String> {
        match text.trim().parse::<f64>() {
            Ok(ms) if ms.is_finite() && ms >= 0.0 => Ok(((ms * 1000.0).round() as u64).min(TRIM_CAP_US)),
            _ => Err(format!("{word:?}: {text:?} is not a number of ms")),
        }
    };
    if let Some(rest) = word.strip_prefix("margin:") {
        return Some(ms(rest).map(|us| Pace::Margin { us }));
    }
    if word == "adapt" {
        return Some(Ok(Pace::Adapt { max_us: ADAPT_MAX_US }));
    }
    if let Some(rest) = word.strip_prefix("adapt:") {
        return Some(ms(rest).map(|max_us| Pace::Adapt { max_us }));
    }
    None
}

/// Current adaptive trim (µs).
static TRIM_US: AtomicU64 = AtomicU64::new(0);

fn trim_us(pace: Pace) -> u64 {
    match pace {
        Pace::Driver => 0,
        Pace::Margin { us } => us,
        Pace::Adapt { .. } => TRIM_US.load(Relaxed),
    }
}

/// Pure adaptive-trim update step (exported for tests).
pub(super) fn adapt_step(trim: u64, idle_us: u64, max_us: u64) -> u64 {
    let next = if idle_us >= IDLE_FLOOR_US {
        trim + (idle_us + SLACK_US).min(STEP_US)
    } else {
        trim.saturating_sub(DECAY_US)
    };
    next.min(max_us)
}

/// Pure cut-time calculation: returns when the update thread should wake early,
/// or `None` to wait for the driver's full sleep.
pub(super) fn cut_at(
    start: Instant,
    last_full_us: Option<u64>,
    trim_us: u64,
    earliest: Option<Instant>,
) -> Option<Instant> {
    if trim_us == 0 {
        return None;
    }
    let full = last_full_us?;
    let at = start + Duration::from_micros(full.saturating_sub(trim_us));
    Some(earliest.map_or(at, |e| at.max(e)))
}

#[derive(Default)]
struct State {
    asked: Option<(u64, Instant)>,
    busy: bool,
    done: u64,
    last_full_us: Option<u64>,
    cut: Option<Instant>,
}

static HELPER: AtomicBool = AtomicBool::new(false);

struct Sleeper {
    state: Mutex<State>,
    changed: Condvar,
}

fn sleeper() -> &'static Sleeper {
    static SLEEPER: OnceLock<Sleeper> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let s = SLEEPER.get_or_init(|| Sleeper { state: Mutex::default(), changed: Condvar::new() });
    STARTED.call_once(|| {
        match std::thread::Builder::new().name("larp-reflex-sleep".into()).spawn(|| run(sleeper())) {
            Ok(_) => HELPER.store(true, Relaxed),
            Err(e) => tracing::warn!(
                %e,
                "LARP_REFLEX_SLEEP: no helper thread for the driver's sleep; sleeping on update thread"
            ),
        }
    });
    s
}

fn lock(s: &Sleeper) -> MutexGuard<'_, State> {
    s.state.lock().unwrap_or_else(PoisonError::into_inner)
}

fn run(s: &'static Sleeper) {
    loop {
        let (frame, asked) = {
            let mut st = lock(s);
            loop {
                if let Some(a) = st.asked.take() {
                    break a;
                }
                st = s.changed.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let ok = super::driver_sleep(frame);
        let end = Instant::now();
        let full = end.saturating_duration_since(asked).as_micros() as u64;
        let mut st = lock(s);
        st.busy = false;
        st.done += 1;
        st.last_full_us = Some(full);
        if let Some(cut) = st.cut.take() {
            TRIMMED_US.fetch_add(end.saturating_duration_since(cut).as_micros() as u64, Relaxed);
        }
        drop(st);
        s.changed.notify_all();
        FULL_US.fetch_add(full, Relaxed);
        FULL_N.fetch_add(1, Relaxed);
        if !ok {
            super::REFUSED.fetch_add(1, Relaxed);
        }
    }
}

static FULL_N: AtomicU64 = AtomicU64::new(0);
static FULL_US: AtomicU64 = AtomicU64::new(0);
static CUTS: AtomicU64 = AtomicU64::new(0);
static TRIMMED_US: AtomicU64 = AtomicU64::new(0);
static OVERLAPPED: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static WAITED_US: AtomicU64 = AtomicU64::new(0);
static TRIM_SUM_US: AtomicU64 = AtomicU64::new(0);
static LAST_GO: AtomicU64 = AtomicU64::new(0);

fn base() -> Instant {
    static BASE: OnceLock<Instant> = OnceLock::new();
    *BASE.get_or_init(Instant::now)
}

fn ns(t: Instant) -> u64 {
    t.saturating_duration_since(base()).as_nanos().min(u64::MAX as u128 - 1) as u64 + 1
}

fn min_tick_us() -> u64 {
    let limit = u64::from(super::LIMIT_GIVEN.load(Relaxed));
    if limit == 0 {
        return 0;
    }
    let shown = crate::slfg::shown_per_frame().max(1);
    limit.saturating_mul(u64::from(shown))
}

/// Runs `NvAPI_D3D_Sleep()` on the dedicated helper thread and waits on the
/// update thread until completion or the trimmed deadline.
pub(super) fn sleep(frame: u64, pace: Pace) {
    let s = sleeper();
    if !HELPER.load(Relaxed) {
        if !super::driver_sleep(frame) {
            super::REFUSED.fetch_add(1, Relaxed);
        }
        return;
    }
    let start = Instant::now();
    let mut st = lock(s);
    if st.busy {
        OVERLAPPED.fetch_add(1, Relaxed);
        LAST_GO.store(ns(start), Relaxed);
        return;
    }
    st.asked = Some((frame, start));
    st.busy = true;
    st.cut = None;
    let asked_as = st.done;
    s.changed.notify_all();
    let min_tick = min_tick_us();
    let last_go = LAST_GO.load(Relaxed);
    let earliest = (min_tick > 0 && last_go != 0)
        .then(|| base() + Duration::from_nanos(last_go - 1) + Duration::from_micros(min_tick));
    let trim = loop {
        if st.done != asked_as {
            break 0;
        }
        let trim = trim_us(pace);
        let now = Instant::now();
        match cut_at(start, st.last_full_us, trim, earliest) {
            Some(at) if now >= at => {
                st.cut = Some(now);
                CUTS.fetch_add(1, Relaxed);
                break trim;
            }
            Some(at) => {
                st = s
                    .changed
                    .wait_timeout(st, at - now)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
            None => st = s.changed.wait(st).unwrap_or_else(PoisonError::into_inner),
        }
    };
    drop(st);
    let now = Instant::now();
    WAITS.fetch_add(1, Relaxed);
    WAITED_US.fetch_add(now.saturating_duration_since(start).as_micros() as u64, Relaxed);
    TRIM_SUM_US.fetch_add(trim, Relaxed);
    LAST_GO.store(ns(now), Relaxed);
}

fn measuring() -> bool {
    super::sleep_pace() != Pace::Driver
}

/// `LARP_REFLEX_SUBMIT_MARK=first`: move `SubmitStart` from origin event to first graphics send.
pub(super) fn submit_mark_at_first_send() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let text = std::env::var("LARP_REFLEX_SUBMIT_MARK")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        match text.as_str() {
            "" | "origin" => false,
            "first" => {
                tracing::info!(
                    "LARP_REFLEX_SUBMIT_MARK=first: Reflex SubmitStart marker moved to first title send"
                );
                true
            }
            other => {
                tracing::warn!("LARP_REFLEX_SUBMIT_MARK: {other:?} is not origin or first; using origin");
                false
            }
        }
    })
}

static SUBMIT_OWED: AtomicU64 = AtomicU64::new(0);

pub(super) fn submit_owed(frame: u64) -> bool {
    if !submit_mark_at_first_send() {
        return false;
    }
    SUBMIT_OWED.store(frame, Relaxed);
    true
}

pub(super) fn pay_submit(frame: Option<u64>) {
    let owed = SUBMIT_OWED.load(Relaxed);
    if owed != 0
        && frame.is_none_or(|f| f == owed)
        && SUBMIT_OWED.compare_exchange(owed, 0, Relaxed, Relaxed).is_ok()
    {
        super::mark(owed, super::Kind::SubmitStart);
    }
}

struct WatchFence {
    fence: ID3D12Fence,
    signalled: AtomicU64,
}

// SAFETY: D3D12 fence COM object is free-threaded.
unsafe impl Send for WatchFence {}
// SAFETY: as above.
unsafe impl Sync for WatchFence {}

static WATCH_FENCE: OnceLock<Option<WatchFence>> = OnceLock::new();
static DONE_VALUE: AtomicU64 = AtomicU64::new(0);
static DONE_AT: AtomicU64 = AtomicU64::new(0);

fn watch_fence() -> Option<&'static WatchFence> {
    WATCH_FENCE
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain fence creation on the live host device.
            let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
            Some(WatchFence { fence, signalled: AtomicU64::new(0) })
        })
        .as_ref()
}

fn watch() {
    let Some(wf) = watch_fence() else { return };
    // SAFETY: plain win32 event.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("LARP_REFLEX_SLEEP: no event for GPU idle watcher");
        return;
    };
    loop {
        let signalled = wf.signalled.load(Acquire);
        // SAFETY: live fence and auto-reset event handle.
        unsafe {
            let done = wf.fence.GetCompletedValue();
            if !fence_completed_valid(done) {
                tracing::warn!("LARP_REFLEX_SLEEP: GPU idle watcher stopping (fence returned u64::MAX / device lost)");
                break;
            }
            let at = if done < signalled { signalled } else { done.saturating_add(1) };
            let status = crate::fence::wait_d3d12_fence_event(&wf.fence, at, event, 100);
            if status == crate::fence::FenceWaitStatus::DeviceLost {
                tracing::warn!("LARP_REFLEX_SLEEP: GPU idle watcher stopping (device lost during fence wait)");
                break;
            }
            if status == crate::fence::FenceWaitStatus::Failed {
                std::thread::sleep(Duration::from_millis(1));
            }
            let done = wf.fence.GetCompletedValue();
            if !fence_completed_valid(done) {
                tracing::warn!("LARP_REFLEX_SLEEP: GPU idle watcher stopping (fence returned u64::MAX after wait)");
                break;
            }
            if done > DONE_VALUE.load(Relaxed) {
                DONE_AT.store(ns(Instant::now()), Relaxed);
                DONE_VALUE.store(done, Release);
            }
        }
    }
    // SAFETY: `event` was created above for this thread only.
    unsafe {
        let _ = CloseHandle(event);
    }
}

#[derive(Default)]
struct Lead {
    on: bool,
    idle_us: u64,
}

#[derive(Default)]
struct Card {
    lead: Lead,
    frames: Vec<u64>,
    sends: u64,
    sends_idle: u64,
    idle_all_us: u64,
}

fn card() -> MutexGuard<'static, Card> {
    static CARD: Mutex<Card> = Mutex::new(Card {
        lead: Lead { on: false, idle_us: 0 },
        frames: Vec::new(),
        sends: 0,
        sends_idle: 0,
        idle_all_us: 0,
    });
    CARD.lock().unwrap_or_else(PoisonError::into_inner)
}

fn frame_done(card: &mut Card) {
    let idle = card.lead.idle_us;
    card.lead = Lead::default();
    if card.frames.len() < 4096 {
        card.frames.push(idle);
    }
    if let Pace::Adapt { max_us } = super::sleep_pace() {
        let trim = TRIM_US.load(Relaxed);
        let next = adapt_step(trim, idle, max_us);
        if next != trim {
            TRIM_US.store(next, Relaxed);
            if next > trim {
                sleeper().changed.notify_all();
            }
        }
    }
}

/// Submit thread begins a new frame (origin event).
pub(super) fn frame_begins() {
    if !measuring() {
        return;
    }
    static WATCHING: std::sync::Once = std::sync::Once::new();
    WATCHING.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-reflex-card-idle".into()).spawn(watch) {
            tracing::warn!(%e, "LARP_REFLEX_SLEEP: no GPU idle watcher thread");
        }
    });
    let mut card = card();
    if card.lead.on {
        frame_done(&mut card);
    }
    card.lead = Lead { on: true, idle_us: 0 };
}

/// Called right before a title graphics queue submission (`queue == 0` graphics)
/// to measure graphics-queue idle time and pay any owed `SubmitStart` marker.
#[allow(dead_code)]
pub(crate) fn title_send(host: &crate::host::Host, is_graphics: bool) {
    if SUBMIT_OWED.load(Relaxed) != 0 {
        pay_submit(None);
    }
    if !is_graphics || !measuring() {
        return;
    }
    let Some(wf) = watch_fence() else { return };
    let signalled = wf.signalled.load(Acquire);
    // SAFETY: plain fence query.
    let done = unsafe { wf.fence.GetCompletedValue() };
    if !fence_completed_valid(done) {
        return;
    }
    let idle_us = if signalled > 0 && done >= signalled {
        let seen = DONE_VALUE.load(Acquire);
        let at = DONE_AT.load(Relaxed);
        if seen >= done && at != 0 {
            ns(Instant::now()).saturating_sub(at) / 1000
        } else {
            0
        }
    } else {
        u64::MAX
    };
    let next_sig = signalled.saturating_add(1);
    if host.signal_graphics(&wf.fence, next_sig).is_ok() {
        wf.signalled.store(next_sig, Release);
    }
    let mut card = card();
    card.sends += 1;
    if idle_us == u64::MAX {
        if card.lead.on {
            frame_done(&mut card);
        }
        return;
    }
    card.sends_idle += 1;
    card.idle_all_us += idle_us;
    if card.lead.on {
        card.lead.idle_us += idle_us;
    }
}

/// Periodic diagnostic summary line (called from `reflex::line`).
pub(super) fn line() {
    let pace = super::sleep_pace();
    let auto_on = super::cpu_sleep_auto_enabled();
    if !measuring() && !submit_mark_at_first_send() && !auto_on {
        return;
    }
    if auto_on {
        tracing::debug!(
            auto_trim_us = auto_trim_us(),
            "Reflex CpuSleep::Auto (LARP_REFLEX_SLEEP=auto): active slack trim"
        );
    }
    if !measuring() && !submit_mark_at_first_send() {
        return;
    }
    let (mut frames, sends, sends_idle, idle_all) = {
        let mut card = card();
        let out = (std::mem::take(&mut card.frames), card.sends, card.sends_idle, card.idle_all_us);
        (card.sends, card.sends_idle, card.idle_all_us) = (0, 0, 0);
        out
    };
    let n = frames.len().max(1) as f64;
    let with_idle = frames.iter().filter(|&&i| i >= IDLE_FLOOR_US).count();
    let mean = frames.iter().sum::<u64>() as f64 / n / 1e3;
    frames.sort_unstable();
    let pct = |p: f64| {
        frames
            .get(((frames.len().max(1) - 1) as f64 * p).round() as usize)
            .map_or(0.0, |&v| v as f64 / 1e3)
    };
    let (p50, p90, max) = (pct(0.5), pct(0.9), frames.last().map_or(0.0, |&v| v as f64 / 1e3));
    let waits = WAITS.swap(0, Relaxed);
    let full_n = FULL_N.swap(0, Relaxed);
    let per = |sum: u64, count: u64| sum as f64 / 1e3 / count.max(1) as f64;
    let mode = match pace {
        Pace::Driver => "driver".to_owned(),
        Pace::Margin { us } => format!("margin {:.2} ms", us as f64 / 1e3),
        Pace::Adapt { max_us } => {
            format!("adapt (max {:.2} ms, slack {:.2} ms)", max_us as f64 / 1e3, SLACK_US as f64 / 1e3)
        }
    };
    let cuts = CUTS.swap(0, Relaxed);
    tracing::debug!(
        "Reflex pace ({mode}; submit mark {}): helper sleeps {} (full {:.2} ms), waits {} ({:.2} ms), cuts {} (trimmed {:.2} ms/cut, trim now {:.2} ms), overlapped {}, card idle {}/{} frames (avg {:.2}, p50 {:.2}, p90 {:.2}, max {:.2} ms), sends {}/{} idle ({:.2} ms/f)",
        if submit_mark_at_first_send() { "first" } else { "origin" },
        full_n,
        per(FULL_US.swap(0, Relaxed), full_n),
        waits,
        per(WAITED_US.swap(0, Relaxed), waits),
        cuts,
        per(TRIMMED_US.swap(0, Relaxed), cuts),
        trim_us(pace) as f64 / 1e3,
        OVERLAPPED.swap(0, Relaxed),
        with_idle,
        frames.len(),
        mean,
        p50,
        p90,
        max,
        sends_idle,
        sends,
        idle_all as f64 / 1e3 / n,
    );
    let _ = TRIM_SUM_US.swap(0, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_parse() {
        assert_eq!(parse("margin:1.5"), Some(Ok(Pace::Margin { us: 1500 })));
        assert_eq!(parse("margin:0"), Some(Ok(Pace::Margin { us: 0 })));
        assert_eq!(parse("adapt"), Some(Ok(Pace::Adapt { max_us: ADAPT_MAX_US })));
        assert_eq!(parse("adapt:4"), Some(Ok(Pace::Adapt { max_us: 4000 })));
        assert_eq!(parse("margin:99"), Some(Ok(Pace::Margin { us: TRIM_CAP_US })));
        assert!(matches!(parse("margin:x"), Some(Err(_))));
        assert!(matches!(parse("margin:-1"), Some(Err(_))));
        assert_eq!(parse("report"), None);
    }

    #[test]
    fn adapt_grows_by_the_idle_and_gives_back_slowly() {
        assert_eq!(adapt_step(0, 3_200, 6_000), STEP_US);
        assert_eq!(adapt_step(0, 500, 6_000), 500 + SLACK_US);
        assert_eq!(adapt_step(1_000, 0, 6_000), 1_000 - DECAY_US);
        assert_eq!(adapt_step(10, 0, 6_000), 0);
        assert_eq!(adapt_step(5_500, 3_000, 6_000), 6_000);
        assert_eq!(adapt_step(1_000, IDLE_FLOOR_US - 1, 6_000), 1_000 - DECAY_US);
    }

    #[test]
    fn the_cut_never_waits_longer_than_the_driver_and_keeps_the_limit() {
        let t = Instant::now();
        assert_eq!(cut_at(t, None, 1_000, None), None);
        assert_eq!(cut_at(t, Some(24_000), 0, None), None);
        assert_eq!(cut_at(t, Some(24_000), 3_000, None), Some(t + Duration::from_micros(21_000)));
        assert_eq!(cut_at(t, Some(2_000), 3_000, None), Some(t));
        let later = t + Duration::from_micros(22_000);
        assert_eq!(cut_at(t, Some(24_000), 3_000, Some(later)), Some(later));
    }

    #[test]
    fn device_loss_sentinel_is_rejected() {
        assert!(!fence_completed_valid(u64::MAX));
        assert!(fence_completed_valid(0));
        assert!(fence_completed_valid(u64::MAX - 1));
        assert!(!ts_valid(0));
        assert!(!ts_valid(u64::MAX));
        assert!(ts_valid(1_000));
    }

    #[test]
    fn cpu_sleep_auto_slack_convergence_and_tdr_guard() {
        // GPU-bound frame with elevated `os_queue` (3_500 us > AUTO_TARGET_SLACK_US)
        // must NOT grow trim — cutting driver sleep shorter would pile CPU frames
        // onto a full GPU queue and inflate CardWait/p99.
        let gpu_bound = super::super::FrameTiming {
            frame_id: 1,
            input: 1_000,
            sim: [1_000, 2_500],
            submit: [2_500, 4_000],
            present: [4_000, 27_500],
            driver: [4_000, 6_000],
            os_queue: [6_000, 9_500],
            gpu: [9_500, 29_500],
        };
        let s = compute_queue_slack(&gpu_bound).expect("valid slack sample");
        assert_eq!(s.sim_to_submit_us, 1_500);
        assert_eq!(s.submit_to_present_us, 25_000);
        assert_eq!(s.sim_to_present_us, 26_500);
        assert_eq!(s.os_queue_us, 3_500);
        assert_eq!(s.gpu_us, 20_000);
        assert_eq!(s.excess_queue_us, 5_000);

        // Even with a large apparent idle gap, high `os_queue_us` decays trim toward 0.
        assert_eq!(slack_trim_step(0, s.os_queue_us, 4_000, false), 0);
        assert_eq!(slack_trim_step(1_000, s.os_queue_us, 4_000, false), 1_000 - DECAY_US);

        // Tight queue (`os_queue <= 1_000 us`) + consecutive-frame GPU idle bubble
        // (> SLACK_US = 750 us) grows trim smoothly up to `AUTO_MAX_TRIM_US`.
        let mut trim = 0u64;
        for _ in 0..8 {
            trim = slack_trim_step(trim, 200, 4_750, false);
        }
        assert_eq!(trim, AUTO_MAX_TRIM_US);
        // Tight queue with no GPU idle gap decays gently.
        assert_eq!(slack_trim_step(trim, 200, 300, false), trim - DECAY_US);
        // Device loss immediately zeroes trim (`u64::MAX` TDR guard).
        assert_eq!(slack_trim_step(trim, 200, 4_750, true), 0);

        // `u64::MAX` sentinel timestamp must be rejected and zero `AUTO_TRIM_US` & `AUTO_PREV_GPU_END`.
        AUTO_TRIM_US.store(2_000, Release);
        AUTO_LAST_FRAME_ID.store(0, Release);
        AUTO_PREV_GPU_END.store(0, Release);
        let mut tdr = gpu_bound;
        tdr.frame_id = 2;
        tdr.present[1] = u64::MAX;
        assert!(compute_queue_slack(&tdr).is_none());
        assert_eq!(observe_latency_reports(&[tdr], false), 0);
        assert_eq!(auto_trim_us(), 0);
        assert_eq!(AUTO_PREV_GPU_END.load(Acquire), 0);

        // Device-loss flag also zeroes trim even on clean reports.
        AUTO_TRIM_US.store(1_500, Release);
        AUTO_PREV_GPU_END.store(29_500, Release);
        assert_eq!(observe_latency_reports(&[gpu_bound], true), 0);
        assert_eq!(auto_trim_us(), 0);
        assert_eq!(AUTO_PREV_GPU_END.load(Acquire), 0);

        // Live GPU-bound report keeps trim at 0.
        assert_eq!(observe_latency_reports(&[gpu_bound], false), 0);
        assert_eq!(auto_trim_us(), 0);

        // Non-consecutive frame gap is ignored (does not spike trim).
        let starved_gap = super::super::FrameTiming {
            frame_id: 5,
            input: 40_000,
            sim: [40_000, 42_000],
            submit: [42_000, 43_000],
            present: [43_000, 50_000],
            driver: [43_000, 43_200],
            os_queue: [43_200, 43_400],
            gpu: [43_400, 49_000],
        };
        assert_eq!(observe_latency_reports(&[starved_gap], false), 0);

        // Consecutive tight-queue GPU-starved frame (5_000 us gap) advances trim upward.
        let starved_next = super::super::FrameTiming {
            frame_id: 6,
            input: 52_000,
            sim: [52_000, 53_500],
            submit: [53_500, 53_800],
            present: [53_800, 60_000],
            driver: [53_800, 53_900],
            os_queue: [53_900, 54_000],
            gpu: [54_000, 59_500],
        };
        let updated = observe_latency_reports(&[starved_next], false);
        assert!(updated > 0 && updated <= AUTO_MAX_TRIM_US);
        assert_eq!(auto_trim_us(), updated);

        // Subsequent GPU-bound frame decays trim back down.
        let busy_next = super::super::FrameTiming {
            frame_id: 7,
            os_queue: [60_000, 64_000],
            gpu: [64_000, 80_000],
            ..starved_next
        };
        assert_eq!(observe_latency_reports(&[busy_next], false), updated.saturating_sub(DECAY_US));

        // Reset global test state cleanly.
        AUTO_TRIM_US.store(0, Release);
        AUTO_LAST_FRAME_ID.store(0, Release);
        AUTO_PREV_GPU_END.store(0, Release);
    }
}
