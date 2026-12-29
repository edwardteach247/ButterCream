//! VRR Auto Frame Cap & Smooth Pacing (`LARP_FRAME_CAP`, `LARP_FRAME_PACING`,
//! ported from `05-larp-dilih`, GPL-3.0-or-later). Both off by default.
//!
//! - `frame_cap`: `off`, `auto` (`refresh - refresh^2 / 3600`, keeping G-SYNC/FreeSync
//!   inside its VRR range), or a numeric FPS target (30..=360). FG-aware.
//! - `frame_pacing`: `cap` (default) or `smooth` (holds game frames to the 90th
//!   percentile of the last 120 frames + 3% so frame generation doesn't judder).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

fn refresh_hz() -> u32 {
    use windows::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
    let mut mode = DEVMODEW {
        dmSize: size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    let device: Option<Vec<u16>> = crate::monitor::chosen_device()
        .map(|d| d.encode_utf16().chain(std::iter::once(0)).collect());
    let name = device.as_ref().map_or(windows::core::PCWSTR::null(), |d| {
        windows::core::PCWSTR(d.as_ptr())
    });
    // SAFETY: properly sized `DEVMODEW` and NUL-terminated device name (or null for primary).
    let ok = unsafe { EnumDisplaySettingsW(name, ENUM_CURRENT_SETTINGS, &mut mode) };
    if ok.as_bool() && mode.dmDisplayFrequency > 1 {
        mode.dmDisplayFrequency
    } else {
        0
    }
}

fn under_refresh(refresh: f64) -> f64 {
    refresh - refresh * (refresh / 3600.0)
}

fn parse_cap(text: &str) -> Result<Option<Option<f64>>, ()> {
    match text.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "0" | "none" => Ok(None),
        "auto" => Ok(Some(None)),
        n => match n.parse::<f64>() {
            Ok(cap) if (30.0..=360.0).contains(&cap) => Ok(Some(Some(cap))),
            _ => Err(()),
        },
    }
}

static ASKED_CAP: Mutex<Option<String>> = Mutex::new(None);
static ASKED_SMOOTH: AtomicBool = AtomicBool::new(false);

pub fn ask_cap(text: Option<String>) {
    *ASKED_CAP.lock().unwrap_or_else(|e| e.into_inner()) = text;
}

pub fn ask_smooth(on: bool) {
    ASKED_SMOOTH.store(on, Relaxed);
}

pub(crate) fn cap_fps() -> f64 {
    static CAP: OnceLock<f64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let asked = std::env::var("LARP_FRAME_CAP")
            .ok()
            .or_else(|| ASKED_CAP.lock().unwrap_or_else(|e| e.into_inner()).clone())
            .unwrap_or_default();
        match parse_cap(&asked) {
            Ok(None) => 0.0,
            Ok(Some(None)) => match refresh_hz() {
                0 => {
                    tracing::warn!("frame cap: auto, but monitor refresh unknown; no cap");
                    0.0
                }
                hz => {
                    let cap = under_refresh(f64::from(hz));
                    tracing::info!(
                        refresh_hz = hz,
                        cap = format_args!("{cap:.2}"),
                        "frame cap: VRR auto"
                    );
                    cap
                }
            },
            Ok(Some(Some(cap))) => {
                tracing::info!(cap, "frame cap: active");
                cap
            }
            Err(()) => {
                tracing::warn!(
                    value = asked.trim(),
                    "frame cap: expected off, auto, or 30..=360 (LARP_FRAME_CAP); no cap"
                );
                0.0
            }
        }
    })
}

fn smooth_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("LARP_FRAME_PACING") {
            Ok(v) => v.trim().eq_ignore_ascii_case("smooth"),
            Err(_) => ASKED_SMOOTH.load(Relaxed),
        };
        if on {
            tracing::info!("frame pacing: smooth (p90 pacing active)");
        }
        on
    })
}

/// Minimum interval between two pictures before the world is entered (the
/// loading screen and menu): they have next to nothing to draw and otherwise
/// run at 600-970 FPS, burning a core in `Present` and risking races with
/// driver pipeline creation (`80-vcrr 97a40c1`).
const LOADING_FRAME: Duration = Duration::from_millis(8);

/// How long the next picture of the loading screen waits, `since` after the last one.
#[inline]
fn loading_wait(since: Duration) -> Option<Duration> {
    LOADING_FRAME.checked_sub(since).filter(|left| !left.is_zero())
}

/// Only pace uncapped / ultra-high-cap loading screens (`effective_cap_fps`
/// unset or `>= UNCAPPED_FPS`): finite caps (60/120/144/240) are already
/// paced by `frame::wait()` / `cadence_engine` and must not be forced down
/// to 125 fps (`dev-pc` 144 Hz boot-hang fix).
#[inline]
fn loading_pace_needed(cap_fps: f64) -> bool {
    cap_fps == 0.0 || cap_fps >= UNCAPPED_FPS
}

/// Holds the `larp-present` thread, strictly before acquiring the graphics queue
/// and `Present()`, to [`LOADING_FRAME`] (125 fps) before the first 3D world
/// frame (`world_frames_drawn() == 0`) when running uncapped. Must NEVER be
/// called on `larp-submit` (`present_inner`), where sleeping stalls copy/fence
/// draining. Single relaxed load and immediate return once in-world or in `NullExec`.
pub(crate) fn pace_loading() {
    if crate::hitch::world_frames_drawn() != 0
        || crate::draw::is_null_exec()
        || !loading_pace_needed(effective_cap_fps())
    {
        return;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let wait = {
        let last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        last.and_then(|at| loading_wait(at.elapsed()))
    };
    if let Some(left) = wait {
        std::thread::sleep(left);
    }
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
}

fn shown_each() -> u32 {
    if crate::slfg::live() {
        crate::slfg::shown_per_frame()
            .max(crate::slfg::asked_per_frame())
            .max(1)
    } else if crate::xefg::presents() {
        crate::xefg::shown_each()
    } else if crate::dlssfg::running().is_some() {
        crate::dlssfg::generated_each() + 1
    } else {
        1
    }
}

static SMOOTH_US: AtomicU32 = AtomicU32::new(0);
static WAITED_US: AtomicU64 = AtomicU64::new(0);

/// Menu/CLI caps `>= 500` mean "uncapped" (e.g. `LARP_FRAME_RATE=1000`).
pub(crate) const UNCAPPED_FPS: f64 = 500.0;

/// Effective frame-rate cap in FPS, unifying `LARP_FRAME_CAP` (VRR auto / numeric)
/// with the title/menu `frame_rate` (`frame::CAP_FPS`) so waitable-swapchain gating
/// honors `frame_rate=144` / `LARP_FRAME_RATE=144` while keeping `uncapped` (`>=500`) off.
#[inline]
pub(crate) fn effective_cap_fps() -> f64 {
    let explicit = cap_fps();
    if explicit > 0.0 {
        return explicit;
    }
    let menu = crate::frame::cap_fps();
    if menu > 0 { f64::from(menu) } else { 0.0 }
}

#[inline]
fn active_cap_fps(effective: f64) -> f64 {
    if effective > 0.0 && effective < UNCAPPED_FPS { effective } else { 0.0 }
}

/// True when `framecap` (`LARP_FRAME_CAP`, `LARP_FRAME_PACING=smooth`, or a bounded
/// `LARP_FRAME_RATE` `< 500` when `framecap::pace()` is the active owner) is pacing.
/// When Reflex sleep runs without SLFG/XeFG, `reflex::tick_begin()` skips
/// `framecap::pace()`, so `frame::wait()` retains enforcement of `LARP_FRAME_RATE`.
#[inline]
pub(crate) fn is_pacing() -> bool {
    if cap_fps() > 0.0 || smooth_asked() {
        return true;
    }
    let fg_pacing = crate::slfg::live() || crate::xefg::presents();
    active_cap_fps(effective_cap_fps()) > 0.0
        && (fg_pacing || (crate::reflex::ticked() && !crate::reflex::is_sleep_pacing()))
}

#[inline]
fn frame_interval_for(effective_cap: f64, shown: u32, backoff_us: u32, smooth_us: u32) -> u32 {
    let cap = active_cap_fps(effective_cap);
    let base = if cap <= 0.0 {
        0
    } else {
        let target = (1_000_000.0 * f64::from(shown.max(1)) / cap).round() as u32;
        // Closed-loop DXGI_FRAME_STATISTICS VRR backoff (V3-3.7): nudge interval
        // +100..=500 us when DWM reports coalesces/late flips, decaying cleanly
        // back to 0 after 60 clean flips per glitch.
        target.saturating_add(backoff_us).min(33_333)
    };
    base.max(smooth_us)
}

fn frame_interval_us() -> u32 {
    frame_interval_for(
        effective_cap_fps(),
        shown_each(),
        crate::pacing::headroom_backoff_us(),
        SMOOTH_US.load(Relaxed),
    )
}

/// Bounds a streaming/hitch p90 outlier so smooth pacing does not drop to
/// 20-30 FPS during uneven scenes while staying >= the median frame time.
fn held_p90(p90: u32, median: u32) -> u32 {
    let most = (f64::from(median) * 1.2 / 1.03) as u32;
    p90.min(most.max(median))
}

fn smooth_next(now: u32, p90: u32, looks: u32) -> u32 {
    let want = f64::from(p90) * 1.03;
    let next = if now == 0 || f64::from(p90) > f64::from(now) * 1.05 {
        want as u32
    } else if want < f64::from(now) * 0.97 {
        want.max(f64::from(now) * 0.8) as u32
    } else if looks.is_multiple_of(4) && f64::from(p90) <= f64::from(now) * 1.01 {
        (f64::from(now) * 0.97) as u32
    } else {
        now
    };
    next.min(50_000)
}

fn frame_took(gap: Duration) {
    static RECENT: Mutex<(VecDeque<u32>, u32, u32)> = Mutex::new((VecDeque::new(), 0, 0));
    let us = gap.as_micros().min(u128::from(u32::MAX)) as u32;
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    if us <= 250_000 {
        if recent.0.len() == 120 {
            recent.0.pop_front();
        }
        recent.0.push_back(us);
    }
    recent.1 += 1;
    if recent.1 < 120 || recent.0.len() < 120 {
        return;
    }
    recent.1 = 0;
    recent.2 += 1;
    let looks = recent.2;
    let mut sorted: Vec<u32> = recent.0.iter().copied().collect();
    drop(recent);
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let p90 = held_p90(sorted[sorted.len() * 9 / 10], median);
    let now = SMOOTH_US.load(Relaxed);
    let next = smooth_next(now, p90, looks);
    if next != now {
        SMOOTH_US.store(next, Relaxed);
        tracing::debug!(interval_us = next, p90_us = p90, median_us = median, "frame pacing: updated");
    }
}

pub(crate) fn pace(all_pictures: bool, game_frame: bool) {
    if active_cap_fps(effective_cap_fps()) <= 0.0 && !smooth_asked() {
        return;
    }
    let _zone = larp_tracy::zone!("frame cap: wait");
    static LAST_GAME: Mutex<Option<Instant>> = Mutex::new(None);
    if game_frame && smooth_asked() {
        let now = Instant::now();
        let waited = Duration::from_micros(WAITED_US.swap(0, Relaxed));
        if let Some(last) = LAST_GAME.lock().unwrap_or_else(|e| e.into_inner()).replace(now) {
            frame_took(now.saturating_duration_since(last).saturating_sub(waited));
        }
    }
    let frame = frame_interval_us();
    let interval = u64::from(if all_pictures {
        frame
    } else {
        frame / shown_each().max(1)
    });
    if interval == 0 {
        return;
    }
    static NEXT: Mutex<Option<Instant>> = Mutex::new(None);
    let now = Instant::now();
    let step = Duration::from_micros(interval);
    // V3-3.7: compute deadline and advance `*next` under `NEXT.lock()`, then DROP
    // the mutex BEFORE sleeping/spinning so concurrent present/update threads never block.
    let due = {
        let mut next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
        let due = match *next {
            Some(due) if due + step > now => due,
            _ => now,
        };
        *next = Some(due + step);
        due
    };
    if due > now {
        // Use a TLS Windows high-resolution waitable timer (`CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`)
        // to sleep until `150 us` before `due` instead of burning `1.5 ms` of busy-spin CPU
        // inside `Host::present` (auto-falls back to `thread::sleep` + `1500 us` spin if unavailable).
        let used_hires = sleep_until_hires(due, now);
        if !used_hires {
            let coarse = Duration::from_micros(1500);
            if due - now > coarse {
                std::thread::sleep(due - now - coarse);
            }
        }
        while Instant::now() < due {
            std::hint::spin_loop();
        }
        let waited = Instant::now()
            .saturating_duration_since(now)
            .as_micros()
            .min(u128::from(u32::MAX)) as u64;
        WAITED_US.fetch_add(waited, Relaxed);
    }
}

struct HiResTimer(windows_sys::Win32::Foundation::HANDLE);

impl Drop for HiResTimer {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: handle created by `CreateWaitableTimerExW` for this thread.
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.0);
            }
        }
    }
}

/// Sleeps via a thread-local Windows high-resolution waitable timer until `150 us`
/// before `due`. Returns `true` if a high-res timer is available on this thread.
fn sleep_until_hires(due: Instant, now: Instant) -> bool {
    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    thread_local! {
        static TIMER: Option<HiResTimer> = {
            // SAFETY: anonymous high-resolution waitable timer owned by this thread.
            let h = unsafe {
                windows_sys::Win32::System::Threading::CreateWaitableTimerExW(
                    std::ptr::null(),
                    std::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            if h.is_null() { None } else { Some(HiResTimer(h)) }
        };
    }
    TIMER.with(|t| {
        let Some(timer) = t.as_ref() else {
            return false;
        };
        let coarse = Duration::from_micros(150);
        if due > now + coarse {
            let wait = due - now - coarse;
            let ticks_100ns = (wait.as_nanos() / 100).min(i64::MAX as u128) as i64;
            if ticks_100ns > 0 {
                let rel = -ticks_100ns;
                // SAFETY: valid timer handle owned by this thread; relative wait in 100 ns units.
                unsafe {
                    if windows_sys::Win32::System::Threading::SetWaitableTimer(
                        timer.0,
                        &rel,
                        0,
                        None,
                        std::ptr::null(),
                        0,
                    ) != 0
                    {
                        windows_sys::Win32::System::Threading::WaitForSingleObject(
                            timer.0,
                            windows_sys::Win32::System::Threading::INFINITE,
                        );
                    }
                }
            }
        }
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_loading_screen_waits_out_the_rest_of_its_frame_and_no_more() {
        assert_eq!(loading_wait(Duration::ZERO), Some(LOADING_FRAME));
        assert_eq!(
            loading_wait(Duration::from_millis(3)),
            Some(LOADING_FRAME - Duration::from_millis(3))
        );
        assert_eq!(loading_wait(LOADING_FRAME), None);
        assert_eq!(loading_wait(Duration::from_secs(1)), None);
        assert!(loading_pace_needed(0.0));
        assert!(loading_pace_needed(UNCAPPED_FPS));
        assert!(loading_pace_needed(1000.0));
        assert!(!loading_pace_needed(144.0));
        assert!(!loading_pace_needed(60.0));
    }

    #[test]
    fn auto_is_just_under_the_refresh() {
        assert!((under_refresh(240.0) - 224.0).abs() < 1e-9);
        assert!((under_refresh(144.0) - 138.24).abs() < 1e-9);
        assert!((under_refresh(120.0) - 116.0).abs() < 1e-9);
        assert!((under_refresh(60.0) - 59.0).abs() < 1e-9);
    }

    #[test]
    fn cap_texts_and_smooth_step() {
        assert_eq!(parse_cap("off"), Ok(None));
        assert_eq!(parse_cap(" Auto "), Ok(Some(None)));
        assert_eq!(parse_cap("141"), Ok(Some(Some(141.0))));
        assert_eq!(parse_cap("10"), Err(()));
        assert_eq!(smooth_next(0, 20_000, 1), 20_600);
        assert_eq!(smooth_next(20_000, 22_000, 2), 22_660);
        assert_eq!(smooth_next(20_000, 19_000, 3), 20_000);
        assert_eq!(smooth_next(20_000, 19_000, 4), 19_400);
        // Fast recovery after a loading screen / heavy spike (up to 20% drop per look).
        assert_eq!(smooth_next(40_000, 16_000, 1), 32_000);
        assert_eq!(smooth_next(20_000, 18_000, 1), 18_540);
        // Outlier p90 is capped relative to the median.
        assert_eq!(held_p90(45_000, 16_000), (16_000.0 * 1.2 / 1.03) as u32);
        assert_eq!(held_p90(17_000, 16_000), 17_000);
    }

    #[test]
    fn frame_interval_uses_effective_cap_and_preserves_uncapped() {
        // 0 and uncapped (>= 500) stay 0 regardless of VRR backoff.
        assert_eq!(frame_interval_for(0.0, 1, 500, 0), 0);
        assert_eq!(frame_interval_for(-60.0, 1, 500, 0), 0);
        assert_eq!(frame_interval_for(500.0, 1, 500, 0), 0);
        assert_eq!(frame_interval_for(1000.0, 1, 500, 0), 0);
        // Smooth p90 floor still applies when uncapped.
        assert_eq!(frame_interval_for(0.0, 1, 0, 8_500), 8_500);
        // Bounded cap (e.g. LARP_FRAME_RATE=144) drives target interval + backoff (and FG scaling).
        assert_eq!(frame_interval_for(144.0, 1, 0, 0), 6_944);
        assert_eq!(frame_interval_for(144.0, 1, 300, 0), 7_244);
        assert_eq!(frame_interval_for(144.0, 2, 200, 0), 14_089);
        assert_eq!(frame_interval_for(30.0, 1, 500, 0), 33_333);

        // Live wiring through `frame::set_cap_fps` when explicit `LARP_FRAME_CAP` is unset.
        struct RestoreCap(u32);
        impl Drop for RestoreCap {
            fn drop(&mut self) {
                crate::frame::set_cap_fps(self.0);
            }
        }
        if cap_fps() <= 0.0 && SMOOTH_US.load(Relaxed) == 0 {
            let _restore = RestoreCap(crate::frame::cap_fps());
            crate::frame::set_cap_fps(0);
            assert_eq!(frame_interval_us(), 0);
            crate::frame::set_cap_fps(1000);
            assert_eq!(frame_interval_us(), 0);
            crate::frame::set_cap_fps(144);
            let us = frame_interval_us();
            assert!((6_944..=7_444).contains(&us), "expected 144 FPS interval (+0..=500 us backoff), got {us}");
        }
    }
}
