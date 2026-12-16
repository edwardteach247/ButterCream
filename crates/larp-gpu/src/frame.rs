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

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);
static TITLE_US: AtomicU32 = AtomicU32::new(16_667);
static CAP_FPS: AtomicU32 = AtomicU32::new(0);
static LAST_BEGIN: Mutex<Option<Instant>> = Mutex::new(None);

/// Opt-in (`LARP_EVEN_PACING=1`): don't shorten a frame-start interval to
/// catch up after a late frame.
fn even_pacing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_EVEN_PACING").is_some_and(|v| v == "1"))
}

/// Opt-out (`LARP_FRAME_WAIT_SLEEP=1`): force `frame::wait()` to keep its legacy
/// `precise_sleep()` even when Reflex Sleep or `framecap` is pacing frame starts.
fn frame_wait_sleep_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_FRAME_WAIT_SLEEP").is_some_and(|v| v == "1"))
}

/// True when an upstream start-of-frame pacer (Reflex `NvAPI_D3D_Sleep` or
/// `framecap::pace()`) already owns frame timing so `frame::wait()` should not
/// introduce dual-clock phase beating on the submit thread (V3-3.7).
#[inline]
fn external_pacer_active() -> bool {
    if frame_wait_sleep_forced() || even_pacing() {
        return false;
    }
    if crate::framecap::is_pacing() {
        return true;
    }
    crate::reflex::is_sleep_pacing()
        && (crate::reflex::has_limit() || CAP_FPS.load(Ordering::Relaxed) >= 500)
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

fn wait_hires(dur: Duration) -> bool {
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

/// Hybrid high-resolution waitable timer + yield + batched PAUSE spin so capped
/// framerates avoid both Windows `Sleep` jitter and 150M+ QPC spin iterations.
#[inline]
fn precise_sleep(dur: Duration) {
    if dur.is_zero() {
        return;
    }
    const HIRES_SPIN_LEAD: Duration = Duration::from_micros(400);
    const FALLBACK_SPIN_LEAD: Duration = Duration::from_micros(1500);
    const YIELD_LEAD: Duration = Duration::from_micros(100);
    let target = Instant::now() + dur;
    if dur > HIRES_SPIN_LEAD {
        if !wait_hires(dur - HIRES_SPIN_LEAD) && dur > FALLBACK_SPIN_LEAD {
            std::thread::sleep(dur - FALLBACK_SPIN_LEAD);
        }
    }
    while let Some(left) = target.checked_duration_since(Instant::now()) {
        if left > YIELD_LEAD {
            std::thread::yield_now();
        } else {
            for _ in 0..16 {
                std::hint::spin_loop();
            }
        }
    }
}

fn effective_interval(title_us: u32, cap_fps: u32) -> Duration {
    let base = match title_us {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    if cap_fps > 0 {
        // Explicit frame-rate caps (`frame_rate` / `LARP_FRAME_RATE`) must override
        // any title interval, including 30 FPS (`33_333 us`) on Series S profiles.
        Duration::from_micros(((1_000_000.0 / f64::from(cap_fps)).round() as u64).max(1))
    } else {
        base
    }
}

/// Sets an explicit frame-rate cap (e.g. `40`, `60`, `144`, or `1000` for
/// `uncapped`) from `frame_rate` / `LARP_FRAME_RATE` so the pacing clock
/// honors it even when the title requests a lower interval (such as `33_333` us
/// on Xbox Series S or `16_667` us on Series X).
pub fn set_cap_fps(fps: u32) {
    CAP_FPS.store(fps, Ordering::Relaxed);
    let interval = effective_interval(TITLE_US.load(Ordering::Relaxed), fps);
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
    if even_pacing() {
        *LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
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
    let interval = effective_interval(length, CAP_FPS.load(Ordering::Relaxed));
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
    });
    if even_pacing() {
        *LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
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

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), how long until it, and the clock's
/// interval (all under one `CLOCK` lock).
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval_dur = c.interval;
    let interval = interval_dur.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        interval_dur,
    )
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
    let (mut tick, mut wait, interval) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    let even = origin && limit >= interval && even_pacing();
    let target = if even {
        let target = LAST_BEGIN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .map_or_else(Instant::now, |begun| begun + interval);
        wait = target.saturating_duration_since(Instant::now());
        Some(target)
    } else {
        None
    };
    let external_pacer = limit >= interval && external_pacer_active();
    if external_pacer {
        wait = Duration::ZERO;
    } else if !even && limit >= wait && tick > last(kind).load(Ordering::Relaxed) + 1 {
        tick -= 1;
        wait = Duration::ZERO;
    }
    let sleep_dur = wait.min(limit);
    crate::framewaits::slept(sleep_dur.as_micros() as u64);
    let sleep_t0 = crate::hitch::enabled().then(std::time::Instant::now);
    let hr = if wait > limit {
        precise_sleep(limit);
        TIMEOUT
    } else {
        precise_sleep(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        if let Some(target) = target {
            let now = Instant::now();
            // Carry the target over for ordinary timer overshoot, but
            // begin a new cadence after an actual missed frame start.
            let chosen = if now.saturating_duration_since(target) < Duration::from_millis(2) {
                target
            } else {
                now
            };
            *LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner()) = Some(chosen);
        }
        S_OK
    };
    if let Some(t0) = sleep_t0 {
        crate::hitch::record_extra(crate::hitch::Extra::FrameWait, t0.elapsed().as_micros() as u64, u64::from(kind));
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && hr == S_OK {
        background_hold();
    }
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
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
        wait_us = wait.as_micros() as u64,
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
}
