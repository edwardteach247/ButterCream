//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

pub(crate) mod cadence_engine;
pub mod mip_limits;

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// The blocking flip event right before each present.
const FLIP: u32 = 2;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
    /// True once a `wait()` ran under an external pacer so `LAST` may have
    /// advanced far ahead of `start + elapsed`.
    was_external: bool,
    mip_sample: Option<mip_limits::Sample>,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);
static TITLE_US: AtomicU32 = AtomicU32::new(16_667);
static CAP_FPS: AtomicU32 = AtomicU32::new(0);
static MAP_FPS_UNLOCKS: AtomicU64 = AtomicU64::new(0);
const THIRTIETH_US: u32 = 33_333;

/// True when a pause/frontend overlay is active or no 3D world frame has been
/// rendered yet. Used by pause/map FPS unlock (`NS3-9.1` / `20-tequila 2a47aeae`).
#[inline]
pub(crate) fn pause_or_map_active() -> bool {
    crate::overlay::menu_shown()
        || crate::hdr::world_drawn_for().is_none()
        || crate::pager::paused_now()
}

/// While paused/on-map with no film playing, allow a player FPS cap `> 30`
/// (from `LARP_FRAME_CAP` or `LARP_FRAME_RATE`) to lift the title's default
/// 30 FPS (`33_333 us`) interval to 60 Hz (`16_667 us`), preserving explicit
/// `<= 30` / Series S 30 FPS profiles when no higher cap is requested.
#[inline]
pub(crate) fn on_pause_or_map(asked_us: u32, player_cap_fps: f64, paused: bool) -> u32 {
    if asked_us.abs_diff(THIRTIETH_US) <= 2 && player_cap_fps > 30.0 && paused {
        16_667
    } else {
        asked_us
    }
}

/// True when an external pacer (`VendorLatencySdk`, `FrameGenPaced`,
/// `UncappedRenderGate`, `framecap::pace()`, or Reflex `NvAPI_D3D_Sleep`) owns
/// frame timing rather than `frame.rs`'s own Mode C (`TwoStageFlatLimiter`)
/// clock. Mode C skips sleeping on `ORIGIN`/`VBLANK` while pacing `FLIP`
/// against the continuous `CLOCK`; marking `CLOCK.was_external = true` on
/// `ORIGIN` would make every `FLIP` rebase `elapsed = 0` and unconditionally
/// sleep `period - reserve` (`3.125 ms` @ 144 Hz, `10.67 ms` @ 60 Hz) even
/// when heavily GPU-bound.
#[inline]
fn wait_clock_flags(
    kind: u32,
    auth: cadence_engine::CadenceAuthority,
    render_gate_on: bool,
    framecap_pacing: bool,
    reflex_sleep_pacing: bool,
    reflex_has_limit: bool,
    cap_fps: u32,
) -> (bool, bool, bool) {
    let two_stage_flip = kind == FLIP && cadence_engine::allows_two_stage_gate(auth);
    let external_clock = if two_stage_flip
        || matches!(auth, cadence_engine::CadenceAuthority::TwoStageFlatLimiter)
    {
        false
    } else {
        matches!(
            auth,
            cadence_engine::CadenceAuthority::VendorLatencySdk
                | cadence_engine::CadenceAuthority::FrameGenPaced
        ) || cadence_engine::allows_render_gate_sleep(auth, render_gate_on)
            || framecap_pacing
            || (reflex_sleep_pacing && (reflex_has_limit || cap_fps >= 500))
    };
    let skip_sleep = external_clock
        || (!two_stage_flip
            && matches!(auth, cadence_engine::CadenceAuthority::TwoStageFlatLimiter));
    (two_stage_flip, external_clock, skip_sleep)
}

/// Currently configured menu/CLI frame-rate cap (`0` if unset).
#[inline]
pub(crate) fn cap_fps() -> u32 {
    CAP_FPS.load(Ordering::Relaxed)
}

/// Reusable per-thread Windows 10 1803+ high-resolution waitable timer
/// (`CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`) for sub-millisecond frame pacing
/// without burning a full CPU core in `QueryPerformanceCounter` spin loops.
struct HiResTimer(*mut std::ffi::c_void);

impl Drop for HiResTimer {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: valid handle created by `CreateWaitableTimerExW`.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
        }
    }
}

pub(crate) fn wait_hires(dur: Duration) -> bool {
    use windows_sys::Win32::System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, INFINITE, SetWaitableTimer,
        TIMER_ALL_ACCESS, WaitForSingleObject,
    };
    thread_local! {
        static TIMER: HiResTimer = {
            // SAFETY: standard Win32 high-resolution waitable timer creation.
            let h = unsafe {
                CreateWaitableTimerExW(
                    std::ptr::null(),
                    std::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            HiResTimer(h)
        };
    }
    let ticks_100ns = (dur.as_nanos() / 100) as i64;
    if ticks_100ns <= 0 {
        return true;
    }
    let due = -ticks_100ns;
    TIMER.with(|t| {
        if t.0.is_null() {
            return false;
        }
        // SAFETY: valid waitable timer handle and due-time pointer.
        unsafe {
            if SetWaitableTimer(t.0, &due, 0, None, std::ptr::null(), 0) == 0 {
                return false;
            }
            WaitForSingleObject(t.0, INFINITE) == 0
        }
    })
}

/// Blocks until `deadline` using our hybrid high-resolution waitable timer,
/// measuring actual `(blocked, late)` against the original absolute target
/// (`01-vodka 0e53bc9`).
fn wait_until(
    deadline: Instant,
    mut now: impl FnMut() -> Instant,
    coarse_wait: impl FnOnce(Duration),
) -> (Duration, Duration) {
    const HIRES_SPIN_LEAD: Duration = Duration::from_micros(400);
    const YIELD_LEAD: Duration = Duration::from_micros(100);
    let began = now();
    let rem = deadline.saturating_duration_since(began);
    if rem > HIRES_SPIN_LEAD {
        coarse_wait(rem - HIRES_SPIN_LEAD);
    }
    let mut end = began;
    if end < deadline {
        end = now();
        while end < deadline {
            // W15C-6 (`09-darner`): avoid `yield_now()` inside the final 400 us
            // high-resolution spin tail so Windows never forfeits a full timeslice
            // right before the frame deadline.
            let _ = YIELD_LEAD;
            for _ in 0..16 {
                std::hint::spin_loop();
            }
            end = now();
        }
    }
    (end.saturating_duration_since(began), end.saturating_duration_since(deadline))
}

#[inline]
fn precise_sleep_until(deadline: Instant) -> (Duration, Duration) {
    const FALLBACK_EXTRA: Duration = Duration::from_micros(1100);
    wait_until(deadline, Instant::now, |coarse| {
        if !wait_hires(coarse)
            && let Some(fallback) = coarse.checked_sub(FALLBACK_EXTRA)
            && !fallback.is_zero()
        {
            std::thread::sleep(fallback);
        }
    })
}

#[derive(Debug, PartialEq, Eq)]
struct Plan {
    tick: u64,
    poll: bool,
    hr: HRESULT,
    target: Duration,
    planned: Duration,
}

fn plan(
    elapsed: Duration,
    interval: Duration,
    first: u64,
    last: u64,
    limit: Duration,
    external_pacer: bool,
) -> Option<Plan> {
    let period = interval.as_nanos().max(1);
    let poll = limit < interval;
    let after = last.checked_add(1)?;
    let next = first
        .checked_add(u64::try_from(elapsed.as_nanos() / period).ok()?)?
        .checked_add(1)?
        .max(after);
    let at = u128::from(next - first).checked_mul(period)?;
    let remaining = at.saturating_sub(elapsed.as_nanos());
    let (tick, hr, planned) = if external_pacer && !poll {
        (next, S_OK, Duration::ZERO)
    } else if limit.as_nanos() >= remaining && next > after {
        (next - 1, S_OK, Duration::ZERO)
    } else if remaining > limit.as_nanos() {
        (next, TIMEOUT, limit)
    } else {
        (next, S_OK, Duration::from_nanos(u64::try_from(remaining).ok()?))
    };
    Some(Plan {
        tick,
        poll,
        hr,
        target: elapsed.checked_add(planned)?,
        planned,
    })
}

fn issues_token(kind: u32, hr: HRESULT, flags: u32) -> bool {
    kind == ORIGIN && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0)
}

fn effective_interval_for(
    title_us: u32,
    cap_fps: u32,
    player_cap_fps: f64,
    paused: bool,
) -> (Duration, bool) {
    let adjusted_us = if cap_fps == 0 && title_us > 0 {
        on_pause_or_map(title_us, player_cap_fps, paused)
    } else {
        title_us
    };
    let unlocked = adjusted_us != title_us;
    let base = match adjusted_us {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    let interval = if cap_fps > 0 {
        // Explicit frame-rate caps (`frame_rate` / `LARP_FRAME_RATE`) must override
        // any title interval, including 30 FPS (`33_333 us`) on Series S profiles.
        Duration::from_micros(((1_000_000.0 / f64::from(cap_fps)).round() as u64).max(1))
    } else {
        base
    };
    (interval, unlocked)
}

#[cfg(test)]
fn effective_interval(title_us: u32, cap_fps: u32) -> Duration {
    effective_interval_for(title_us, cap_fps, f64::from(cap_fps), false).0
}

fn live_effective_interval(title_us: u32, cap_fps: u32) -> Duration {
    let player_cap = crate::framecap::effective_cap_fps();
    let paused = cap_fps == 0 && title_us.abs_diff(THIRTIETH_US) <= 2 && player_cap > 30.0 && pause_or_map_active();
    let (interval, unlocked) = effective_interval_for(title_us, cap_fps, player_cap, paused);
    if unlocked {
        let count = MAP_FPS_UNLOCKS.fetch_add(1, Ordering::Relaxed) + 1;
        if count == 1 || count.is_multiple_of(64) {
            tracing::info!(
                map_fps_unlocks = count,
                asked_us = title_us,
                ?interval,
                player_cap,
                "frame interval: pause/map unlocked above title 30 FPS (map_fps_unlocks)"
            );
        }
    }
    interval
}

/// Sets an explicit frame-rate cap (e.g. `40`, `60`, `144`, or `1000` for
/// `uncapped`) from `frame_rate` / `LARP_FRAME_RATE` so the pacing clock
/// honors it even when the title requests a lower interval (such as `33_333` us
/// on Xbox Series S or `16_667` us on Series X).
pub fn set_cap_fps(fps: u32) {
    CAP_FPS.store(fps, Ordering::Relaxed);
    cadence_engine::clear_two_stage_gate();
    let interval = live_effective_interval(TITLE_US.load(Ordering::Relaxed), fps);
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
        was_external: false,
        mip_sample: None,
    });
}

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The frame clock's current interval (for profile captures).
pub(crate) fn clock_interval() -> Duration {
    clock().as_ref().map_or(SIXTIETH, |c| c.interval)
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    TITLE_US.store(length, Ordering::Relaxed);
    let interval = live_effective_interval(length, CAP_FPS.load(Ordering::Relaxed));
    tracing::info!(?interval, "frame interval: asked by the title");
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
        was_external: false,
        mip_sample: None,
    });
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
#[inline(always)]
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Cumulative host draw calls recorded so far (`WL-B17`: used by scripted
/// `w<seconds>s` world-anchored waits in `larp-hle`).
#[inline(always)]
pub fn drawn_total() -> u64 {
    crate::draw::drawn()
}

#[cfg(test)]
pub(crate) fn ensure_min_for_test(min: u64) {
    FRAME.fetch_max(min, Ordering::Relaxed);
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

fn max_last_tick() -> u64 {
    LAST.iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0)
}

fn take_clock_snapshot(
    c: &mut Clock,
    now: Instant,
    previous: u64,
    max_last: u64,
    external_pacer: bool,
) -> (bool, Instant, Duration, Duration, u64, u64) {
    let mut rebased = false;
    if external_pacer {
        c.was_external = true;
    } else if c.was_external {
        // External pacing (Reflex Sleep / framecap) can advance `LAST` far ahead
        // of `c.start + elapsed` (e.g. 980 FPS intro under a 60 Hz interval).
        // Rebase onto `now` and `max_last` so resuming `frame::wait()` never
        // sleeps for minutes/hours waiting for wall time to catch up.
        c.start = now;
        c.first = max_last;
        c.was_external = false;
        rebased = true;
    }
    (
        rebased,
        c.start,
        now.saturating_duration_since(c.start),
        c.interval,
        c.first,
        previous,
    )
}

fn snapshot_clock(kind: u32, external_pacer: bool) -> (Instant, Duration, Duration, u64, u64) {
    let (_rebased, start, elapsed, interval, first, previous) = {
        let mut clock = clock();
        let now = Instant::now();
        let c = clock.get_or_insert(Clock {
            start: now,
            interval: SIXTIETH,
            first: 0,
            was_external: false,
            mip_sample: None,
        });
        take_clock_snapshot(
            c,
            now,
            last(kind).load(Ordering::Relaxed),
            max_last_tick(),
            external_pacer,
        )
    };
    (start, elapsed, interval, first, previous)
}

/// `LARP_BACKGROUND_FPS=<5..60>` (`04-jaxe a3f6f5c`): while another window has
/// OS focus, limits frame cadence to this FPS so GPU/CPU rest without pausing
/// simulation or audio. Off unless set.
fn parse_background_fps(raw: Option<&str>) -> Option<Duration> {
    let n: u32 = raw?.trim().parse().ok()?;
    (5..=60)
        .contains(&n)
        .then(|| Duration::from_secs_f64(1.0 / f64::from(n)))
}

fn background_fps() -> Option<Duration> {
    static GAP: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        let gap = parse_background_fps(std::env::var("LARP_BACKGROUND_FPS").ok().as_deref());
        if let Some(d) = gap {
            tracing::info!(
                fps = (1.0 / d.as_secs_f64()).round() as u32,
                "frame rate while unfocused capped (LARP_BACKGROUND_FPS)"
            );
        }
        gap
    })
}

fn process_focused() -> bool {
    use std::sync::atomic::AtomicBool;
    static AT_MS: AtomicU64 = AtomicU64::new(0);
    static FOCUSED: AtomicBool = AtomicBool::new(true);
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let now = T0.get_or_init(Instant::now).elapsed().as_millis() as u64;
    if now.saturating_sub(AT_MS.load(Ordering::Relaxed)) >= 250 {
        AT_MS.store(now, Ordering::Relaxed);
        // SAFETY: plain queries of the desktop foreground window and its owning PID.
        let mine = unsafe {
            let w = windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow();
            let mut pid = 0u32;
            windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId(w, Some(&mut pid));
            pid == std::process::id()
        };
        FOCUSED.store(mine, Ordering::Relaxed);
    }
    FOCUSED.load(Ordering::Relaxed)
}

/// Static PSO-loading 60 FPS cap (`WL-B17`, `[CLEAN-ROOM]`): while no 3D world
/// frame has drawn yet and background PSO compiles are active, capping the
/// static loading screen to 60 FPS (`SIXTIETH`) frees a full CPU core for
/// shader/PSO workers without affecting gameplay or benchmarks.
static PSO_LOAD_CAP_FRAMES: AtomicU64 = AtomicU64::new(0);

#[inline]
fn loading_pso_cap_due(world_drawn: bool, pso_compiling: bool) -> bool {
    !world_drawn && pso_compiling
}

#[inline]
fn pso_load_sleep_needed(prev: Option<Instant>, now: Instant) -> Option<Duration> {
    let target = prev? + SIXTIETH;
    target
        .checked_duration_since(now)
        .filter(|d| !d.is_zero())
        .map(|d| d.min(SIXTIETH))
}

fn pso_load_hold() {
    static PREV: Mutex<Option<Instant>> = Mutex::new(None);
    let world_drawn = crate::hdr::world_drawn_for().is_some();
    let pso_compiling = !world_drawn
        && (crate::pipeline::make::bg_gfx_pending_count() > 0
            || crate::pipeline::make::making_now() > 0
            || crate::pipeline::make::waiting() > 0);
    if !loading_pso_cap_due(world_drawn, pso_compiling) {
        if let Ok(mut prev) = PREV.try_lock() {
            *prev = None;
        }
        return;
    }
    let mut prev = PREV.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if let Some(wait) = pso_load_sleep_needed(*prev, now) {
        let _ = precise_sleep_until(now + wait);
        let n = PSO_LOAD_CAP_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 {
            tracing::info!(
                pso_load_cap_frames = n,
                "frame pacing: capping static PSO-loading screen to 60 FPS while pipelines compile (WL-B17)"
            );
        }
    }
    *prev = Some(Instant::now());
}

fn background_hold() {
    static PREV: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(gap) = background_fps() else { return };
    let mut prev = PREV.lock().unwrap_or_else(|e| e.into_inner());
    if !process_focused()
        && let Some(p) = *prev
    {
        let left = (p + gap).saturating_duration_since(Instant::now());
        if !left.is_zero() {
            std::thread::sleep(left.min(Duration::from_millis(250)));
        }
    }
    *prev = Some(Instant::now());
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    crate::profile::role(crate::profile::FRAME_EVENTS);
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // Re-check authority before snapshotting so a transition from an external
    // pacer back to `frame::wait()` (including Mode C) rebases `CLOCK` once,
    // without letting Mode C's own `ORIGIN` wait poison `was_external`.
    let auth = cadence_engine::refresh_authority();
    let (two_stage_flip, external_clock, skip_sleep) = wait_clock_flags(
        kind,
        auth,
        crate::reflex::present_pacer::enabled(),
        crate::framecap::is_pacing(),
        crate::reflex::is_sleep_pacing(),
        crate::reflex::has_limit(),
        CAP_FPS.load(Ordering::Relaxed),
    );
    let (start, elapsed, interval, first, previous) = snapshot_clock(kind, external_clock);
    let Plan {
        tick,
        poll,
        mut hr,
        target,
        planned,
    } = plan(elapsed, interval, first, previous, limit, skip_sleep).unwrap_or(Plan {
        tick: previous,
        poll: limit < interval,
        hr: TIMEOUT,
        target: elapsed,
        planned: Duration::ZERO,
    });
    if external_clock && !poll && !planned.is_zero() {
        cadence_engine::note_double_sleep_prevented();
    }
    let _timed = crate::framewaits::call(if poll {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    let sleep_t0 = crate::hitch::enabled().then(Instant::now);
    let (blocked, _late) = if two_stage_flip && !poll && hr == S_OK && !planned.is_zero() {
        if let Some(release_at) =
            cadence_engine::split_flip_deadline(Instant::now(), interval, start, target, planned)
        {
            if release_at > Instant::now() {
                precise_sleep_until(release_at)
            } else {
                (Duration::ZERO, Duration::ZERO)
            }
        } else if let Some(deadline) = start.checked_add(target) {
            precise_sleep_until(deadline)
        } else {
            hr = TIMEOUT;
            (Duration::ZERO, Duration::ZERO)
        }
    } else if planned.is_zero() {
        (Duration::ZERO, Duration::ZERO)
    } else if let Some(deadline) = start.checked_add(target) {
        precise_sleep_until(deadline)
    } else {
        hr = TIMEOUT;
        (Duration::ZERO, Duration::ZERO)
    };
    if hr == S_OK {
        last(kind).fetch_max(tick, Ordering::Relaxed);
    }
    let wait_us = blocked.as_micros() as u64;
    crate::framewaits::slept(wait_us);
    if let Some(t0) = sleep_t0 {
        crate::hitch::record_extra(crate::hitch::Extra::FrameWait, t0.elapsed().as_micros() as u64, u64::from(kind));
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait_us);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && hr == S_OK {
        background_hold();
        pso_load_hold();
    }
    if issues_token(kind, hr, flags) {
        // V5-A6: Under uncapped tearing when GPU-bound (`frame_ahead == 0`) and
        // neither waitable swapchain nor Reflex sleep is pacing, ensure at most
        // one uncompleted present is queued ahead of frame origin.
        if cadence_engine::allow_present_pacer_sleep() {
            crate::host::wait_frame_origin_fence_gate();
        }
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // Wave B.2 (Wall V2-12): offload periodic `old_pool_tick`/`pressure_tick`
        // maintenance onto `larp-housekeeping` (throttled to <=10 Hz) so frame-origin
        // wakeups never acquire pool/VRAM locks on the title's submit thread.
        crate::host::wake_frame_housekeeping();
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::draw::kick_async_heap_pass_at_frame_begin(frame);
        crate::stall::start();
        crate::reflex::present_pacer::begin_render_gate(
            crate::host::waitable_handle(),
            0,
            0,
            crate::reflex::present_pacer::DEFAULT_TARGET_MARGIN_US,
        );
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us,
        planned_us = planned.as_micros() as u64,
        late_us = _late.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_interval_overrides_series_s_30fps_when_cap_is_set() {
        // No override keeps the title's requested interval (30 FPS on Series S).
        assert_eq!(effective_interval(33_333, 0), Duration::from_micros(33_333));
        assert_eq!(effective_interval(0, 0), SIXTIETH);

        // Live/startup `frame_rate` caps must override 33_333 us (Series S default).
        assert_eq!(effective_interval(33_333, 40), Duration::from_micros(25_000));
        assert_eq!(effective_interval(33_333, 60), Duration::from_micros(16_667));
        assert_eq!(effective_interval(33_333, 144), Duration::from_micros(6_944));
        assert_eq!(effective_interval(33_333, 1000), Duration::from_micros(1_000));
        assert_eq!(effective_interval(16_667, 1000), Duration::from_micros(1_000));
    }

    #[test]
    fn background_fps_parses_only_5_to_60_hz() {
        assert_eq!(parse_background_fps(None), None);
        assert_eq!(parse_background_fps(Some("0")), None);
        assert_eq!(parse_background_fps(Some("4")), None);
        assert_eq!(parse_background_fps(Some("61")), None);
        let d15 = parse_background_fps(Some(" 15 ")).unwrap();
        assert!((d15.as_secs_f64() - (1.0 / 15.0)).abs() < 1e-6);
        let d60 = parse_background_fps(Some("60")).unwrap();
        assert!((d60.as_secs_f64() - (1.0 / 60.0)).abs() < 1e-6);
    }

    #[test]
    fn plan_and_wait_until_preserve_phase_catch_up_and_external_pacer() {
        let ms = Duration::from_millis;
        let us = Duration::from_micros;
        let p = plan(ms(19), ms(10), 0, 0, ms(0), true).unwrap();
        assert_eq!((p.tick, p.hr, p.poll, p.planned), (2, TIMEOUT, true, ms(0)));
        let p = plan(ms(19), ms(10), 0, 0, ms(1), false).unwrap();
        assert_eq!((p.tick, p.hr, p.poll, p.planned), (1, S_OK, true, ms(0)));
        let p = plan(ms(1), ms(10), 0, 2, ms(10), true).unwrap();
        assert_eq!((p.tick, p.hr, p.poll, p.planned), (3, S_OK, false, ms(0)));
        assert!(plan(ms(1), ms(1), u64::MAX, 0, ms(1), false).is_none());
        assert!(plan(ms(1), ms(1), 0, u64::MAX, ms(1), false).is_none());

        assert!(issues_token(ORIGIN, S_OK, 0));
        assert!(!issues_token(ORIGIN, TIMEOUT, 0));
        assert!(issues_token(ORIGIN, TIMEOUT, TOKEN_ON_TIMEOUT));
        assert!(!issues_token(1, S_OK, TOKEN_ON_TIMEOUT));

        let epoch = Instant::now();
        let now = std::cell::Cell::new(epoch + us(2000));
        let (blocked, late) = wait_until(
            epoch + us(8000),
            || {
                let t = now.get();
                now.set(t + us(1));
                t
            },
            |d| now.set(now.get() + d),
        );
        assert_eq!(blocked, us(6000));
        assert_eq!(late, us(0));
    }

    #[test]
    fn rebases_clock_when_external_pacer_hands_back_ownership() {
        let ms = Duration::from_millis;
        let t0 = Instant::now();
        let interval = Duration::from_micros(16_667);
        let mut c = Clock {
            start: t0,
            interval,
            first: 0,
            was_external: false,
            mip_sample: None,
        };
        // Simulate 24 min of intro frames running at ~980 FPS while external_pacer=true.
        let runaway_last = 1_421_512u64;
        let t_press = t0 + Duration::from_secs(24 * 60);
        let (rebased, _, _, _, _, _) =
            take_clock_snapshot(&mut c, t_press, runaway_last, runaway_last, true);
        assert!(!rebased);
        assert!(c.was_external);

        // First in-game tick flips Reflex ON -> external_pacer drops to false.
        let (rebased, start, elapsed, iv, first, prev) =
            take_clock_snapshot(&mut c, t_press, runaway_last, runaway_last, false);
        assert!(rebased);
        assert!(!c.was_external);
        assert_eq!(start, t_press);
        assert_eq!(first, runaway_last);
        let p = plan(elapsed, iv, first, prev, Duration::from_millis(u32::MAX as u64), false)
            .expect("plan must succeed");
        assert_eq!(p.tick, runaway_last + 1);
        assert_eq!(p.hr, S_OK);
        assert!(
            p.planned <= interval,
            "expected <= 16.667ms after rebase, got {:?}",
            p.planned
        );
        // Subsequent call stays on the normal clock without re-rebasing.
        let (rebased2, start2, _, _, _, _) =
            take_clock_snapshot(&mut c, t_press + ms(17), runaway_last + 1, runaway_last + 1, false);
        assert!(!rebased2);
        assert_eq!(start2, t_press);
    }

    #[test]
    fn mode_c_origin_never_poisons_was_external_or_sleeps_when_gpu_bound() {
        let ms = Duration::from_millis;
        let us = Duration::from_micros;
        let auth_c = cadence_engine::CadenceAuthority::TwoStageFlatLimiter;
        let auth_a = cadence_engine::CadenceAuthority::VendorLatencySdk;
        let auth_b = cadence_engine::CadenceAuthority::UncappedRenderGate;
        let blocking = Duration::from_millis(u32::MAX as u64);

        // Mode C: ORIGIN skips sleep without marking `was_external`; FLIP uses the live clock.
        assert_eq!(wait_clock_flags(ORIGIN, auth_c, true, true, false, false, 144), (false, false, true));
        assert_eq!(wait_clock_flags(1, auth_c, true, true, false, false, 144), (false, false, true));
        assert_eq!(wait_clock_flags(FLIP, auth_c, true, true, false, false, 144), (true, false, false));
        // Mode A and Mode B still mark `was_external` and rebase cleanly on return.
        assert_eq!(wait_clock_flags(ORIGIN, auth_a, false, false, true, true, 144), (false, true, true));
        assert_eq!(wait_clock_flags(FLIP, auth_b, true, false, false, false, 1000), (false, true, true));

        // Simulate GPU-bound 25 ms frames at 144 Hz (6.944 ms) and 40 ms frames at 60 Hz (16.667 ms).
        for (interval, frame_dt) in [(us(6_944), ms(25)), (us(16_667), ms(40))] {
            let t0 = Instant::now();
            let mut c = Clock {
                start: t0,
                interval,
                first: 0,
                was_external: false,
                mip_sample: None,
            };
            let mut last_origin = 0u64;
            let mut last_flip = 0u64;
            let mut now = t0;
            for _ in 0..4 {
                let (_, origin_ext, origin_skip) =
                    wait_clock_flags(ORIGIN, auth_c, true, false, false, false, 144);
                let (rebased_o, _, el_o, iv_o, f_o, _) =
                    take_clock_snapshot(&mut c, now, last_origin, last_origin.max(last_flip), origin_ext);
                assert!(!rebased_o && !c.was_external);
                let po = plan(el_o, iv_o, f_o, last_origin, blocking, origin_skip).unwrap();
                assert_eq!(po.planned, Duration::ZERO);
                last_origin = last_origin.max(po.tick);

                now += frame_dt;
                let (_, flip_ext, flip_skip) =
                    wait_clock_flags(FLIP, auth_c, true, false, false, false, 144);
                let (rebased_f, _, el_f, iv_f, f_f, _) =
                    take_clock_snapshot(&mut c, now, last_flip, last_origin.max(last_flip), flip_ext);
                assert!(!rebased_f && !c.was_external);
                let pf = plan(el_f, iv_f, f_f, last_flip, blocking, flip_skip).unwrap();
                assert_eq!(pf.planned, Duration::ZERO, "GPU-bound frame {frame_dt:?} @ {interval:?} must not sleep");
                last_flip = last_flip.max(pf.tick);
            }
        }

        // CPU-fast 2 ms frames at 60 Hz (16.667 ms) still sleep to enforce the cap.
        let t0 = Instant::now();
        let iv60 = us(16_667);
        let mut c = Clock { start: t0, interval: iv60, first: 0, was_external: false, mip_sample: None };
        let (_, _, el0, _, _, _) = take_clock_snapshot(&mut c, t0 + ms(2), 0, 0, false);
        let p0 = plan(el0, iv60, 0, 0, blocking, false).unwrap();
        assert_eq!(p0.planned, iv60 - ms(2));
        let (_, _, el_o, _, _, _) = take_clock_snapshot(&mut c, t0 + iv60, 0, p0.tick, false);
        let po = plan(el_o, iv60, 0, 0, blocking, true).unwrap();
        let (_, _, el1, _, _, _) = take_clock_snapshot(&mut c, t0 + iv60 + ms(2), p0.tick, po.tick, false);
        let p1 = plan(el1, iv60, 0, p0.tick, blocking, false).unwrap();
        assert_eq!(p1.planned, iv60 - ms(2));

        // Transition Mode B (`was_external = true`) -> Mode C rebases cleanly once.
        let mut c_tr = Clock { start: t0, interval: iv60, first: 0, was_external: true, mip_sample: None };
        let (rebased, _, _, _, _, _) = take_clock_snapshot(&mut c_tr, t0 + ms(5_000), 1_000, 1_000, false);
        assert!(rebased && !c_tr.was_external);
        let (rebased_next, _, _, _, _, _) = take_clock_snapshot(&mut c_tr, t0 + ms(5_025), 1_000, 1_000, false);
        assert!(!rebased_next);
    }

    #[test]
    fn pause_or_map_unlocks_only_thirtieth_with_higher_player_cap() {
        assert_eq!(on_pause_or_map(33_333, 144.0, true), 16_667);
        assert_eq!(on_pause_or_map(33_335, 60.0, true), 16_667);
        assert_eq!(on_pause_or_map(33_333, 144.0, false), 33_333);
        assert_eq!(on_pause_or_map(33_333, 30.0, true), 33_333);
        assert_eq!(on_pause_or_map(33_333, 0.0, true), 33_333);
        assert_eq!(on_pause_or_map(50_000, 144.0, true), 50_000);
        assert_eq!(on_pause_or_map(16_667, 144.0, true), 16_667);
        let (iv, unlocked) = effective_interval_for(33_333, 0, 144.0, true);
        assert!(unlocked && iv == SIXTIETH);
        let (iv_explicit, unlocked_explicit) = effective_interval_for(33_333, 30, 30.0, true);
        assert!(!unlocked_explicit && iv_explicit == Duration::from_micros(33_333));
        assert_eq!(effective_interval(33_333, 0), Duration::from_micros(33_333));
    }

    #[test]
    fn pso_load_cap_only_paces_unrendered_loading_screens_while_compiling() {
        assert!(loading_pso_cap_due(false, true));
        assert!(!loading_pso_cap_due(false, false));
        assert!(!loading_pso_cap_due(true, true));
        assert!(!loading_pso_cap_due(true, false));

        let t0 = Instant::now();
        assert_eq!(pso_load_sleep_needed(None, t0), None);
        assert_eq!(
            pso_load_sleep_needed(Some(t0), t0 + Duration::from_micros(4_000)),
            Some(Duration::from_micros(12_667))
        );
        assert_eq!(pso_load_sleep_needed(Some(t0), t0 + SIXTIETH), None);
        assert_eq!(
            pso_load_sleep_needed(Some(t0), t0 + SIXTIETH + Duration::from_millis(5)),
            None
        );
    }
}
