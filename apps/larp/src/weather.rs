// GIMZZY: taken from github.com/sov87/larp-weather-fix (commit 4a675df, GPL-3.0-or-later), replacing
// the "classic" weather fix of 3.0. Changed here: off when LARP_WEATHER_FIX is unset (the package's
// defaults set it), and nothing is placed unless all eleven sites match.
//! Dynamic weather progression and seasonal schedule fixes, installed before
//! the title runs (`larp_game::hooks::Weather`).
//!
//! Atomic install/rollback and trampoline zero-checks ported from
//! `04-jaxe 6a57cb3` and `12-funk-larp 76ff15e`.
//!
//! All seasonal weather equivalences and cycle/subseason hashes are discovered
//! at runtime from the title's own loaded in-memory `SetEntry` / `CycleEntry` /
//! `DayPattern` tables — no title data tables or asset strings are embedded.
//!
//! `LARP_WEATHER_FIX` defaults OFF (opt-in via `LARP_WEATHER_FIX=1` / `on` / `true`,
//! citing MiniXS RC4 `#668` TDR reports); `LARP_RAIN_FIX` is independent and also defaults OFF
//! (opt-in via `LARP_RAIN_FIX=1|on|true|yes`, matching `DROPS_ON` and `SETTINGS_SCHEMA` default `"0"`).

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_game::hooks::{Function, Weather};

const MAX_WEATHER_TYPES: usize = 256;
const MAX_SUBSEASONS: usize = 8;

const POST_MISSION_GRACE_SEC: f32 = 15.0;
const POST_SAVE_GRACE_SEC: f32 = 30.0;
const FREEROAM_TIMEOUT_SEC: f32 = 120.0;
const RECENT_WINDOW: Duration = Duration::from_secs(600);
const CLOCK_RUNNING_WINDOW: Duration = Duration::from_secs(5);

struct At {
    w: Weather,
    base: usize,
}

static AT: OnceLock<At> = OnceLock::new();

fn at() -> &'static At {
    AT.get().expect("weather hooks installed before title runs")
}

// Original trampolines populated by `larp_loader::detour`.
static ORIG_CLEAR_WEATHER_PERSIST: AtomicUsize = AtomicUsize::new(0);
static ORIG_RESET_WEATHER_OVERRIDES: AtomicUsize = AtomicUsize::new(0);
static ORIG_FIND_WEATHER_IN_SEASON: AtomicUsize = AtomicUsize::new(0);
static ORIG_HANDOFF_TO_DYNAMIC: AtomicUsize = AtomicUsize::new(0);
static ORIG_EVAL_OFFSET_HOURS: AtomicUsize = AtomicUsize::new(0);
static ORIG_GET_PREV_DAY_PATTERN: AtomicUsize = AtomicUsize::new(0);
static ORIG_UPDATE_DYNAMIC: AtomicUsize = AtomicUsize::new(0);
static ORIG_UPDATE_OVERTIME: AtomicUsize = AtomicUsize::new(0);
static ORIG_WEATHER_CLOCK_SAVE: AtomicUsize = AtomicUsize::new(0);
static ORIG_WEATHER_CLOCK_LOAD: AtomicUsize = AtomicUsize::new(0);

// Runtime equivalence map built once from the title's loaded `DayPattern` tables.
struct RuntimeSeasonMap {
    /// Generic (`arr_a`) index for a given seasonal (`arr_b`) index, or `-1`.
    b_to_a: [i16; MAX_WEATHER_TYPES],
    /// Seasonal (`arr_b`) index for `(generic_idx, subseason_rank)`, or `-1`.
    a_to_b: [[i16; MAX_SUBSEASONS]; MAX_WEATHER_TYPES],
    /// Whether a weather type appears in any of the four seasonal schedules (`arr_a` or `arr_b`).
    in_schedule: [bool; MAX_WEATHER_TYPES],
    /// True once at least one seasonal `DayPattern` entry populated `in_schedule`.
    any_populated: bool,
}

impl RuntimeSeasonMap {
    /// Returns true when `type_idx` is a valid weather type absent from all four
    /// normal seasonal schedules (e.g. scripted hurricane / chapter weather).
    fn is_scripted_only_weather(&self, type_idx: i32) -> bool {
        if !self.any_populated || type_idx < 0 {
            return false;
        }
        let idx = type_idx as usize;
        idx < MAX_WEATHER_TYPES && !self.in_schedule[idx]
    }
}

static SEASON_MAP: OnceLock<RuntimeSeasonMap> = OnceLock::new();

// Diagnostic counters (logged at powers of two / milestones).
static DAY0_WRAPS_FIXED: AtomicU32 = AtomicU32::new(0);

// Game-thread state.
static PENDING_SEASON_SYNC: AtomicBool = AtomicBool::new(true);
static WEATHER_FIX_ON: AtomicBool = AtomicBool::new(false);
/// Tracks a weather type whose overtime persistence was explicitly cancelled via
/// `CLEAR_WEATHER_TYPE_PERSIST` mid-transition, or `-1` when none was cleared.
static EXPLICIT_OVER_CLEAR: AtomicI32 = AtomicI32::new(-1);

struct WatchdogState {
    last_story_rank: i32,
    prev_on_mission: u8,
    prev_active_presets: u32,
    mission_ended_at: Option<Instant>,
    last_save_at: Option<Instant>,
    last_clock_sec_key: Option<i32>,
    last_clock_adv_at: Option<Instant>,
    last_tick_at: Option<Instant>,
    lock_accum_sec: f32,
    tracked_lock_type: i32,
    tracked_frozen: u8,
}

impl Default for WatchdogState {
    fn default() -> Self {
        Self {
            last_story_rank: -2,
            prev_on_mission: 0,
            prev_active_presets: 0,
            mission_ended_at: None,
            last_save_at: None,
            last_clock_sec_key: None,
            last_clock_adv_at: None,
            last_tick_at: None,
            lock_accum_sec: 0.0,
            tracked_lock_type: -2,
            tracked_frozen: 0,
        }
    }
}

impl WatchdogState {
    /// Records the current displayed second-of-day (`0..=86_399`) and returns
    /// whether the game clock advanced within [`CLOCK_RUNNING_WINDOW`].
    /// The first sample establishes a baseline without marking the clock running;
    /// any subsequent change (including midnight wrap `86_399 -> 0`) refreshes
    /// the running window (`WL-B15`, `126-suspect 4239c23`).
    fn observe_clock(&mut self, sec_key: i32, now: Instant) -> bool {
        if self
            .last_clock_sec_key
            .replace(sec_key)
            .is_some_and(|prev| prev != sec_key)
        {
            self.last_clock_adv_at = Some(now);
        }
        self.last_clock_adv_at
            .is_some_and(|t0| now.saturating_duration_since(t0) < CLOCK_RUNNING_WINDOW)
    }
}

static WATCHDOG: OnceLock<Mutex<WatchdogState>> = OnceLock::new();

fn watchdog() -> &'static Mutex<WatchdogState> {
    WATCHDOG.get_or_init(|| Mutex::new(WatchdogState::default()))
}

// ---------------------------------------------------------------------------
// Title binary layouts (verified against build b99f876b)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DateTime {
    weekday: i32,
    day: i32,    // 1..=31
    month: i32,  // 0..=11
    year: i32,   // >= 1970
    hour: i32,   // 0..=23
    minute: i32, // 0..=59
    second: i32, // 0..=59
    ms: i32,     // 0..=999
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SeasonDayState {
    cycle_idx: u32,
    season_idx: u32,
    day_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WeatherEvalOut {
    prev_type: u32,
    next_type: u32,
    interp: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CycleEntry {
    hash: u32,
    day_of_year: i32,
    days: *const u32,
    count: u16,
    capacity: u16,
    _pad: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SetEntry {
    hash: u32,
    _pad0: u32,
    cycles: *const CycleEntry,
    count: u16,
    capacity: u16,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DayPattern {
    _header: [u8; 16],
    arr_a: *const u32,
    count_a: u16,
    _cap_a: u16,
    _pad_a: u32,
    arr_b: *const u32,
    count_b: u16,
    _cap_b: u16,
    _pad_b: u32,
    cum_times: *const f32,
    count_t: u16,
    _cap_t: u16,
    _pad_t: u32,
    _tail: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<DateTime>() == 32);
const _: () = assert!(std::mem::size_of::<CycleEntry>() == 40);
const _: () = assert!(std::mem::size_of::<SetEntry>() == 24);
const _: () = assert!(std::mem::size_of::<DayPattern>() == 80);

// ---------------------------------------------------------------------------
// Memory & title call helpers
// ---------------------------------------------------------------------------

/// # Safety
/// `addr` must be readable for `T`.
unsafe fn get<T: Copy>(addr: usize) -> T {
    unsafe { (addr as *const T).read_unaligned() }
}

/// # Safety
/// `addr` must be writable for `T`.
unsafe fn put<T>(addr: usize, value: T) {
    unsafe { (addr as *mut T).write_unaligned(value) }
}

impl At {
    fn g(&self, rva: usize) -> usize {
        self.base + rva
    }

    fn f(&self, rva: usize) -> usize {
        self.base + rva
    }

    unsafe fn lock_mutex(&self) {
        let f: extern "system" fn(usize) = unsafe { std::mem::transmute(self.f(self.w.calls.lock_mutex)) };
        f(self.g(self.w.globals.script_mutex));
    }

    unsafe fn unlock_mutex(&self) {
        let f: extern "system" fn(usize) = unsafe { std::mem::transmute(self.f(self.w.calls.unlock_mutex)) };
        f(self.g(self.w.globals.script_mutex));
    }

    unsafe fn lock_weather_mutex(&self) {
        let f: extern "system" fn(usize) = unsafe { std::mem::transmute(self.f(self.w.calls.lock_mutex)) };
        f(self.g(self.w.globals.weather_mutex));
    }

    unsafe fn unlock_weather_mutex(&self) {
        let f: extern "system" fn(usize) = unsafe { std::mem::transmute(self.f(self.w.calls.unlock_mutex)) };
        f(self.g(self.w.globals.weather_mutex));
    }

    unsafe fn condition_is_active(&self, hash: u32) -> bool {
        let f: extern "system" fn(u32) -> u8 =
            unsafe { std::mem::transmute(self.f(self.w.calls.condition_is_active)) };
        f(hash) != 0
    }

    unsafe fn get_ms_per_game_min(&self) -> i32 {
        let f: extern "system" fn() -> i32 = unsafe { std::mem::transmute(self.f(self.w.calls.get_ms_per_game_min)) };
        f()
    }

    unsafe fn eval_dynamic_at_date(&self, dt: *mut DateTime, sd: *mut SeasonDayState, out: *mut WeatherEvalOut) {
        let f: extern "system" fn(*mut DateTime, *mut SeasonDayState, *mut WeatherEvalOut) -> u64 =
            unsafe { std::mem::transmute(self.f(self.w.calls.eval_dynamic_at_date)) };
        f(dt, sd, out);
    }

    unsafe fn set_weather_cycle_season(&self, cycle_hash: u32, season_hash: u32) {
        let f: extern "system" fn(u32, u32) =
            unsafe { std::mem::transmute(self.f(self.w.calls.set_weather_cycle_season)) };
        f(cycle_hash, season_hash);
    }

    unsafe fn clear_forced_weather(&self) {
        let f: extern "system" fn() -> u64 =
            unsafe { std::mem::transmute(self.f(self.w.calls.clear_forced_weather)) };
        f();
    }

    unsafe fn start_overtime_weather(&self, type_idx: u32, dur_sec: f32, persist_after: u8) {
        let f: extern "system" fn(u32, f32, u8) =
            unsafe { std::mem::transmute(self.f(self.w.calls.start_overtime_weather)) };
        f(type_idx, dur_sec, persist_after);
    }

    unsafe fn find_segment_end_time(&self, state: *const SeasonDayState, frac_day: f32) -> f32 {
        let f: extern "system" fn(*const SeasonDayState, f32) -> f32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.find_segment_end_time)) };
        f(state, frac_day)
    }

    unsafe fn find_segment_start_time(&self, state: *const SeasonDayState, frac_day: f32) -> f32 {
        let f: extern "system" fn(*const SeasonDayState, f32) -> f32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.find_segment_start_time)) };
        f(state, frac_day)
    }

    unsafe fn get_time_scale_for_tod(&self, frac_day: f32) -> f32 {
        let f: extern "system" fn(f32) -> f32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.get_time_scale_for_tod)) };
        f(frac_day)
    }

    unsafe fn frac_day_to_hms(&self, frac_day: f32, h: *mut u32, m: *mut u32, s: *mut u32) {
        let f: extern "system" fn(f32, *mut u32, *mut u32, *mut u32) =
            unsafe { std::mem::transmute(self.f(self.w.calls.frac_day_to_hms)) };
        f(frac_day, h, m, s);
    }

    unsafe fn diff_seconds(&self, a: *const DateTime, b: *const DateTime) -> i32 {
        let f: extern "system" fn(*const DateTime, *const DateTime) -> i32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.diff_seconds)) };
        f(a, b)
    }

    unsafe fn add_seconds(&self, dt: *mut DateTime, seconds: i32) {
        let f: extern "system" fn(*mut DateTime, i32) -> u64 =
            unsafe { std::mem::transmute(self.f(self.w.calls.add_seconds)) };
        f(dt, seconds);
    }

    unsafe fn add_days(&self, dt: *mut DateTime, days: i32) {
        let f: extern "system" fn(*mut DateTime, i32) -> u64 =
            unsafe { std::mem::transmute(self.f(self.w.calls.add_days)) };
        f(dt, days);
    }

    unsafe fn epoch_seconds(&self, dt: *const DateTime, epoch_year: u32) -> i32 {
        let f: extern "system" fn(*const DateTime, u32) -> i32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.epoch_seconds)) };
        f(dt, epoch_year)
    }

    unsafe fn days_since_year(&self, dt: *const DateTime, epoch_year: u32) -> i32 {
        let f: extern "system" fn(*const DateTime, u32) -> i32 =
            unsafe { std::mem::transmute(self.f(self.w.calls.days_since_year)) };
        f(dt, epoch_year)
    }
}

fn time_of_day_fraction(dt: &DateTime) -> f32 {
    let h = dt.hour as f32
        + (dt.minute as f32) / 60.0
        + (dt.second as f32) / 3600.0
        + (dt.ms as f32) / 3_600_000.0;
    h / 24.0
}

fn clock_is_valid(c: &DateTime) -> bool {
    (1970..2600).contains(&c.year)
        && (0..12).contains(&c.month)
        && (1..=31).contains(&c.day)
        && (0..24).contains(&c.hour)
        && (0..60).contains(&c.minute)
        && (0..60).contains(&c.second)
}

unsafe fn weather_tables_ready(t: &At) -> bool {
    let g = &t.w.globals;
    let set_count = unsafe { get::<u16>(t.g(g.weather_set_count)) };
    let pat_count = unsafe { get::<u16>(t.g(g.day_patterns_count)) };
    let sets = unsafe { get::<*const SetEntry>(t.g(g.weather_sets_ptr)) };
    let pats = unsafe { get::<*const DayPattern>(t.g(g.day_patterns_ptr)) };
    if set_count < 4 || pat_count == 0 || sets.is_null() || pats.is_null() {
        return false;
    }
    let ci = unsafe { get::<u32>(t.g(g.active_cycle_idx)) };
    let si = unsafe { get::<u32>(t.g(g.active_season_idx)) };
    if ci >= u32::from(set_count) {
        return false;
    }
    let set = unsafe { *sets.add(ci as usize) };
    if set.cycles.is_null() || si >= u32::from(set.count) {
        return false;
    }
    let cyc = unsafe { *set.cycles.add(si as usize) };
    !cyc.days.is_null() && cyc.count > 0
}

unsafe fn get_active_preset_count(t: &At) -> u32 {
    let mgr = unsafe { get::<usize>(t.g(t.w.globals.atmos_preset_mgr_ptr)) };
    if mgr == 0 {
        return 0;
    }
    unsafe { get::<u32>(mgr + 4) }
}

/// Builds the generic <-> seasonal weather equivalence map once from the
/// title's loaded in-memory `DayPattern` `arr_a` / `arr_b` pairs.
unsafe fn ensure_season_map(t: &At) -> &'static RuntimeSeasonMap {
    SEASON_MAP.get_or_init(|| {
        let mut map = RuntimeSeasonMap {
            b_to_a: [-1; MAX_WEATHER_TYPES],
            a_to_b: [[-1; MAX_SUBSEASONS]; MAX_WEATHER_TYPES],
            in_schedule: [false; MAX_WEATHER_TYPES],
            any_populated: false,
        };
        let g = &t.w.globals;
        let set_count = unsafe { get::<u16>(t.g(g.weather_set_count)) }.min(4);
        let pat_count = usize::from(unsafe { get::<u16>(t.g(g.day_patterns_count)) });
        let sets = unsafe { get::<*const SetEntry>(t.g(g.weather_sets_ptr)) };
        let pats = unsafe { get::<*const DayPattern>(t.g(g.day_patterns_ptr)) };
        if sets.is_null() || pats.is_null() || pat_count == 0 {
            return map;
        }
        for ci in 0..usize::from(set_count) {
            let set = unsafe { *sets.add(ci) };
            if set.cycles.is_null() {
                continue;
            }
            let sub_count = usize::from(set.count).min(2);
            for si in 0..sub_count {
                let rank = ci * 2 + si;
                if rank >= MAX_SUBSEASONS {
                    continue;
                }
                let cyc = unsafe { *set.cycles.add(si) };
                if cyc.days.is_null() {
                    continue;
                }
                for d in 0..usize::from(cyc.count) {
                    let pat_idx = unsafe { *cyc.days.add(d) } as usize;
                    if pat_idx >= pat_count {
                        continue;
                    }
                    let pat = unsafe { *pats.add(pat_idx) };
                    if !pat.arr_a.is_null() {
                        for j in 0..usize::from(pat.count_a) {
                            let a = unsafe { *pat.arr_a.add(j) } as usize;
                            if a < MAX_WEATHER_TYPES {
                                map.in_schedule[a] = true;
                                map.any_populated = true;
                            }
                        }
                    }
                    if !pat.arr_b.is_null() {
                        for j in 0..usize::from(pat.count_b) {
                            let b = unsafe { *pat.arr_b.add(j) } as usize;
                            if b < MAX_WEATHER_TYPES {
                                map.in_schedule[b] = true;
                                map.any_populated = true;
                            }
                        }
                    }
                    if pat.arr_a.is_null() || pat.arr_b.is_null() {
                        continue;
                    }
                    let n = usize::from(pat.count_a.min(pat.count_b));
                    for j in 0..n {
                        let a = unsafe { *pat.arr_a.add(j) } as usize;
                        let b = unsafe { *pat.arr_b.add(j) } as usize;
                        if a < MAX_WEATHER_TYPES && b < MAX_WEATHER_TYPES {
                            if map.b_to_a[b] < 0 {
                                map.b_to_a[b] = a as i16;
                            }
                            if map.a_to_b[a][rank] < 0 {
                                map.a_to_b[a][rank] = b as i16;
                            }
                        }
                    }
                }
            }
        }
        map
    })
}

unsafe fn is_scripted_only_weather(t: &At, type_idx: i32) -> bool {
    if type_idx < 0 || !unsafe { weather_tables_ready(t) } {
        return false;
    }
    unsafe { ensure_season_map(t) }.is_scripted_only_weather(type_idx)
}

#[inline]
fn is_mission_or_preset_active(on_mission: u8, active_presets: u32) -> bool {
    on_mission != 0 || active_presets > 0
}

#[inline]
fn overtime_will_complete(over_rem_ms: f32, dur_ms: f32, dt: f32) -> bool {
    let next_rem = over_rem_ms - 1000.0 * dt;
    let ratio = next_rem / dur_ms;
    let interp = if ratio < 0.0 { 1.0 } else { 1.0 - ratio.min(1.0) };
    interp >= 1.0
}

#[inline]
fn should_preserve_overtime_as_persist(
    on_mission: u8,
    active_presets: u32,
    rel_pending: u8,
    pers_before: u8,
    over_type: i32,
    is_scripted_only: bool,
    explicitly_cleared: bool,
) -> bool {
    rel_pending == 0
        && pers_before == 0
        && over_type >= 0
        && !explicitly_cleared
        && (is_mission_or_preset_active(on_mission, active_presets) || is_scripted_only)
}

#[inline]
fn should_fallback_unmapped_handoff(
    allow_fallback: u8,
    force: i32,
    over: i32,
    on_mission: u8,
    active_presets: u32,
    is_scripted_only: bool,
) -> bool {
    allow_fallback == 0
        && force >= 0
        && over == -1
        && !is_mission_or_preset_active(on_mission, active_presets)
        && !is_scripted_only
}

#[inline]
fn should_reset_overrides_run(on_mission: u8, active_presets: u32) -> bool {
    !is_mission_or_preset_active(on_mission, active_presets)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn should_sync_season(
    cur_ci: u32,
    override_type: i32,
    on_mission: u8,
    active_presets: u32,
    force_type: i32,
    frozen: u8,
    over_type: i32,
    script_trans_active: bool,
) -> bool {
    cur_ci < 4
        && override_type < 0
        && !is_mission_or_preset_active(on_mission, active_presets)
        && force_type < 0
        && frozen == 0
        && over_type == -1
        && !script_trans_active
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn watchdog_policy(
    cur_ci: u32,
    on_mission: u8,
    active_presets: u32,
    release_in_flight: bool,
    script_trans_active: bool,
    force_type: i32,
    frozen: u8,
    is_scripted_only_lock: bool,
    recent_mission: bool,
    recent_save: bool,
) -> Option<(f32, &'static str)> {
    let has_lock = force_type >= 0 || frozen != 0;
    if !has_lock
        || cur_ci >= 4
        || is_mission_or_preset_active(on_mission, active_presets)
        || release_in_flight
        || script_trans_active
    {
        return None;
    }
    if is_scripted_only_lock && !recent_mission {
        return None;
    }
    if recent_mission {
        Some((POST_MISSION_GRACE_SEC, "post-mission grace elapsed"))
    } else if recent_save {
        Some((POST_SAVE_GRACE_SEC, "post-save grace elapsed"))
    } else {
        Some((FREEROAM_TIMEOUT_SEC, "free-roam timeout elapsed"))
    }
}

/// Scans the active subseason's generic `arr_a` slots directly for `type_idx`.
unsafe fn find_in_season_array_a(t: &At, type_idx: i32, out_day_off: *mut i32, out_time_off: *mut f32) -> bool {
    if type_idx < 0 || out_day_off.is_null() || out_time_off.is_null() || !unsafe { weather_tables_ready(t) } {
        return false;
    }
    let g = &t.w.globals;
    let ci = unsafe { get::<u32>(t.g(g.active_cycle_idx)) } as usize;
    let si = unsafe { get::<u32>(t.g(g.active_season_idx)) } as usize;
    let sets = unsafe { get::<*const SetEntry>(t.g(g.weather_sets_ptr)) };
    let pats = unsafe { get::<*const DayPattern>(t.g(g.day_patterns_ptr)) };
    let pat_count = usize::from(unsafe { get::<u16>(t.g(g.day_patterns_count)) });
    let cyc = unsafe { *(*sets.add(ci)).cycles.add(si) };
    let num_days = u32::from(cyc.count);
    if num_days == 0 {
        return false;
    }

    let clk = unsafe { get::<DateTime>(t.g(g.clock)) };
    if !clock_is_valid(&clk) {
        return false;
    }
    let raw_days = unsafe { t.days_since_year(&clk, 1970) }.max(0);
    let base_idx = (raw_days as u32) % num_days;
    let cur_frac = time_of_day_fraction(&clk);

    for d in 0..num_days {
        let idx = ((base_idx + d) % num_days) as usize;
        let pat_idx = unsafe { *cyc.days.add(idx) } as usize;
        if pat_idx >= pat_count {
            continue;
        }
        let pat = unsafe { *pats.add(pat_idx) };
        if pat.arr_a.is_null() || pat.cum_times.is_null() || pat.count_a == 0 || pat.count_t < pat.count_a {
            continue;
        }
        let mut found = false;
        let mut best_time = 0.0f32;
        let mut best_dist = 2.0f32;
        for j in 0..usize::from(pat.count_a) {
            if unsafe { *pat.arr_a.add(j) } as i32 == type_idx {
                let frac = unsafe { *pat.cum_times.add(j) };
                let dist = (frac - cur_frac).abs();
                if dist < best_dist {
                    best_dist = dist;
                    best_time = frac;
                    found = true;
                }
            }
        }
        if found {
            let mut diff = best_time - cur_frac;
            if diff.abs() < 0.01 {
                diff = 0.0;
            }
            unsafe {
                *out_day_off = d as i32;
                *out_time_off = diff;
            }
            return true;
        }
    }
    false
}

unsafe fn query_story_min_rank(t: &At) -> i32 {
    let g = &t.w.globals;
    let slots = unsafe { get::<u32>(t.g(g.story_cond_slots)) };
    let table = unsafe { get::<usize>(t.g(g.story_cond_table_ptr)) };
    if slots == 0 || table == 0 {
        return 0;
    }
    for &(cond_hash, ci, si) in &t.w.story_stages {
        if unsafe { t.condition_is_active(cond_hash) } {
            return (ci * 2 + si) as i32;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Detour implementations
// ---------------------------------------------------------------------------

/// Fix 2a: Season-suffix / runtime `DayPattern` lookup + non-negative `day_offset`.
extern "system" fn hook_find_weather_in_season(type_idx: i32, out_day_off: *mut i32, out_time_off: *mut f32) -> u8 {
    let t = at();
    let orig: extern "system" fn(i32, *mut i32, *mut f32) -> u8 =
        unsafe { std::mem::transmute(ORIG_FIND_WEATHER_IN_SEASON.load(Ordering::Acquire)) };
    let mut ok = orig(type_idx, out_day_off, out_time_off);

    unsafe {
        if ok == 0 && weather_tables_ready(t) {
            let g = &t.w.globals;
            let ci = get::<u32>(t.g(g.active_cycle_idx)) as usize;
            let si = get::<u32>(t.g(g.active_season_idx)) as usize;
            let rank = ci * 2 + si;

            // 1. Direct scan of the active subseason's generic `arr_a` slots.
            if find_in_season_array_a(t, type_idx, out_day_off, out_time_off) {
                ok = 1;
                tracing::debug!("weather: matched type #{type_idx} via active subseason arr_a (cycle={ci}, sub={si})");
            }

            // 2. Runtime equivalence graph across loaded `DayPattern` tables.
            if ok == 0 && type_idx >= 0 && (type_idx as usize) < MAX_WEATHER_TYPES && rank < MAX_SUBSEASONS {
                let map = ensure_season_map(t);
                let mut candidate = i32::from(map.a_to_b[type_idx as usize][rank]);
                if candidate < 0 {
                    let canon = map.b_to_a[type_idx as usize];
                    if canon >= 0 && (canon as usize) < MAX_WEATHER_TYPES {
                        candidate = i32::from(map.a_to_b[canon as usize][rank]);
                        if candidate < 0 && find_in_season_array_a(t, i32::from(canon), out_day_off, out_time_off) {
                            ok = 1;
                            tracing::debug!(
                                "weather: remapped type #{type_idx} via canonical #{canon} in arr_a (cycle={ci}, sub={si})"
                            );
                        }
                    }
                }
                if ok == 0 && candidate >= 0 && candidate != type_idx {
                    ok = orig(candidate, out_day_off, out_time_off);
                    if ok != 0 {
                        tracing::debug!(
                            "weather: remapped type #{type_idx} -> #{candidate} (cycle={ci}, sub={si})"
                        );
                    }
                }
            }
        }

        // Keep `*out_day_off >= 0` so negative offsets never push 1970-01-XX
        // into 1969 inside `days_since_year(..., 1970)`.
        if ok != 0 && !out_day_off.is_null() && !out_time_off.is_null() && weather_tables_ready(t) {
            let g = &t.w.globals;
            let ci = get::<u32>(t.g(g.active_cycle_idx)) as usize;
            let si = get::<u32>(t.g(g.active_season_idx)) as usize;
            let sets = get::<*const SetEntry>(t.g(g.weather_sets_ptr));
            let num_days = i32::from((*(*sets.add(ci)).cycles.add(si)).count);
            if num_days > 0 {
                let mut day_off = *out_day_off;
                while day_off < 0 {
                    day_off += num_days;
                }
                let clk = get::<DateTime>(t.g(g.clock));
                let raw_days = t.days_since_year(&clk, 1970);
                if raw_days + day_off <= 0 && *out_time_off < 0.0 {
                    day_off += num_days;
                }
                *out_day_off = day_off;
            }
        }
    }
    ok
}

/// Fix 2b: Never leave `force_type_idx` stuck when `allow_fallback == 0` fails lookup
/// in free roam, while preserving active mission, atmosphere preset, and scripted-only
/// (e.g. hurricane) weather transitions.
extern "system" fn hook_handoff_to_dynamic(type_idx: i32, allow_fallback: u8) {
    let orig_addr = ORIG_HANDOFF_TO_DYNAMIC.load(Ordering::Acquire);
    if orig_addr == 0 {
        return;
    }
    let t = at();
    let orig: extern "system" fn(i32, u8) = unsafe { std::mem::transmute(orig_addr) };
    orig(type_idx, allow_fallback);

    unsafe {
        let g = &t.w.globals;
        let force = get::<i32>(t.g(g.force_type_idx));
        let over = get::<i32>(t.g(g.over_type_idx));
        let on_mission = get::<u8>(t.g(g.on_mission_flag));
        let active_presets = get_active_preset_count(t);
        let scripted_only = is_scripted_only_weather(t, type_idx) || is_scripted_only_weather(t, force);
        if should_fallback_unmapped_handoff(allow_fallback, force, over, on_mission, active_presets, scripted_only) {
            tracing::debug!("weather: unmapped handoff for type #{type_idx}, falling back to dynamic");
            orig(type_idx, 1);
            if get::<i32>(t.g(g.force_type_idx)) >= 0 && get::<i32>(t.g(g.over_type_idx)) == -1 {
                t.clear_forced_weather();
            }
        }
    }
}

/// Updates the host-side `EXPLICIT_OVER_CLEAR` / `persist_after_over` flags for
/// `CLEAR_WEATHER_TYPE_PERSIST` without invoking any guest function that acquires
/// `script_mutex`. Safe to call while holding `script_mutex`.
unsafe fn clear_weather_persist_state(t: &At) {
    unsafe {
        let g = &t.w.globals;
        let force = get::<i32>(t.g(g.force_type_idx));
        let over = get::<i32>(t.g(g.over_type_idx));
        let pers_after = get::<u8>(t.g(g.persist_after_over));
        if over != -1 {
            EXPLICIT_OVER_CLEAR.store(over, Ordering::Release);
        }
        if force < 0 && over != -1 && pers_after == 1 {
            put::<u8>(t.g(g.persist_after_over), 0);
            tracing::debug!("weather: cleared mid-overtime persist flag for type #{over}");
        }
    }
}

/// Calls the original guest `CLEAR_WEATHER_TYPE_PERSIST` (if detoured) and, if
/// a forced weather remains with no active overtime transition, calls
/// `clear_forced_weather()`. Caller MUST NOT hold `script_mutex` (both guest
/// routines manage guest weather/script locking internally).
unsafe fn clear_weather_persist_unlocked(t: &At) {
    let orig_addr = ORIG_CLEAR_WEATHER_PERSIST.load(Ordering::Acquire);
    if orig_addr != 0 {
        let orig: extern "system" fn() = unsafe { std::mem::transmute(orig_addr) };
        orig();
    }
    unsafe {
        let g = &t.w.globals;
        if get::<i32>(t.g(g.force_type_idx)) >= 0 && get::<i32>(t.g(g.over_type_idx)) == -1 {
            t.clear_forced_weather();
        }
    }
}

/// Fix 2c: Also clear `persist_after_over` when `CLEAR_WEATHER_TYPE_PERSIST`
/// runs mid-overtime transition, and record explicit clear for scripted-weather guard.
extern "system" fn hook_clear_weather_persist() {
    let t = at();
    if WEATHER_FIX_ON.load(Ordering::Acquire) {
        // SAFETY: title script-thread call to `CLEAR_WEATHER_TYPE_PERSIST`.
        unsafe { clear_weather_persist_state(t) };
    }
    let orig_addr = ORIG_CLEAR_WEATHER_PERSIST.load(Ordering::Acquire);
    if orig_addr != 0 {
        let orig: extern "system" fn() = unsafe { std::mem::transmute(orig_addr) };
        orig();
    }
}

/// Fix 5: Implement `_RESET_WEATHER_OVERRIDES` (empty lock/unlock stub in this build),
/// without clobbering active mission or atmosphere-preset weather.
extern "system" fn hook_reset_weather_overrides(ctx: usize) -> i64 {
    let t = at();
    let orig: extern "system" fn(usize) -> i64 =
        unsafe { std::mem::transmute(ORIG_RESET_WEATHER_OVERRIDES.load(Ordering::Acquire)) };
    let ret = orig(ctx);
    if ctx == 0 || !WEATHER_FIX_ON.load(Ordering::Acquire) {
        return ret;
    }

    unsafe {
        let arg_count = get::<i32>(ctx + 16);
        if arg_count < 0 {
            return ret;
        }
        let mut need_clear_persist = false;
        t.lock_mutex();
        let g = &t.w.globals;
        let on_mission = get::<u8>(t.g(g.on_mission_flag));
        let active_presets = get_active_preset_count(t);
        if should_reset_overrides_run(on_mission, active_presets) {
            let force = get::<i32>(t.g(g.force_type_idx));
            let over = get::<i32>(t.g(g.over_type_idx));
            let freeze = get::<u8>(t.g(g.freeze_weather));
            let pers_after = get::<u8>(t.g(g.persist_after_over));
            if force >= 0 || freeze != 0 || (over != -1 && pers_after == 1) {
                put::<u8>(t.g(g.freeze_weather), 0);
                if over != -1 && pers_after == 1 {
                    put::<u8>(t.g(g.persist_after_over), 0);
                }
                clear_weather_persist_state(t);
                need_clear_persist = true;
            }
        }
        t.unlock_mutex();
        if need_clear_persist {
            clear_weather_persist_unlocked(t);
            tracing::debug!("weather: _RESET_WEATHER_OVERRIDES cleared residual lock/freeze");
        }
    }
    ret
}

/// Fix 4: Fix unsigned `(day_idx - 1) % num_days` wraparound on day 0.
extern "system" fn hook_get_prev_day_pattern(state: *const SeasonDayState) -> usize {
    let t = at();
    let orig: extern "system" fn(*const SeasonDayState) -> usize =
        unsafe { std::mem::transmute(ORIG_GET_PREV_DAY_PATTERN.load(Ordering::Acquire)) };
    if state.is_null() || !unsafe { weather_tables_ready(t) } {
        return orig(state);
    }

    unsafe {
        let g = &t.w.globals;
        let s = *state;
        let set_count = get::<u16>(t.g(g.weather_set_count));
        if s.cycle_idx >= u32::from(set_count) {
            return orig(state);
        }
        let sets = get::<*const SetEntry>(t.g(g.weather_sets_ptr));
        let set = *sets.add(s.cycle_idx as usize);
        if set.cycles.is_null() || s.season_idx >= u32::from(set.count) {
            return orig(state);
        }
        let cyc = *set.cycles.add(s.season_idx as usize);
        let num_days = u32::from(cyc.count);
        if cyc.days.is_null() || num_days == 0 {
            return orig(state);
        }

        if s.day_idx == 0 {
            let n = DAY0_WRAPS_FIXED.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                tracing::debug!("weather: day-0 previous-day wraparound prevented ({n}x)");
            }
        }
        let prev_idx = (s.day_idx + num_days - 1) % num_days;
        let pat_idx = *cyc.days.add(prev_idx as usize) as usize;
        let pat_count = usize::from(get::<u16>(t.g(g.day_patterns_count)));
        if pat_idx >= pat_count {
            return orig(state);
        }
        let pat_base = get::<usize>(t.g(g.day_patterns_ptr));
        pat_base + pat_idx * std::mem::size_of::<DayPattern>()
    }
}

/// Fix 3c: Align forecast/check queries with `time_offset`.
extern "system" fn hook_eval_offset_hours(hours_ahead: f32, out: *mut WeatherEvalOut) {
    let t = at();
    let time_off_hours = unsafe { get::<f32>(t.g(t.w.globals.time_offset)) } * 24.0;
    let orig: extern "system" fn(f32, *mut WeatherEvalOut) =
        unsafe { std::mem::transmute(ORIG_EVAL_OFFSET_HOURS.load(Ordering::Acquire)) };
    orig(hours_ahead + time_off_hours, out);
}

/// Fix 3a: Align Stage-2 overtime release probe and `hold_until_epoch_sec` to
/// the shifted `(clock + day_offset + time_offset)` domain.
extern "system" fn hook_update_overtime(allow_complete: u8) -> u8 {
    let t = at();
    let orig: extern "system" fn(u8) -> u8 =
        unsafe { std::mem::transmute(ORIG_UPDATE_OVERTIME.load(Ordering::Acquire)) };

    unsafe {
        let g = &t.w.globals;
        let over_before = get::<i32>(t.g(g.over_type_idx));
        if over_before == -1 {
            EXPLICIT_OVER_CLEAR.store(-1, Ordering::Release);
            return 0;
        }
        let saved_clear = EXPLICIT_OVER_CLEAR.load(Ordering::Acquire);
        if saved_clear != -1 && saved_clear != over_before {
            EXPLICIT_OVER_CLEAR.store(-1, Ordering::Release);
        }

        // Guard against 0/0 NaN if duration <= 0 or NaN.
        let mut dur_ms = get::<f32>(t.g(g.over_dur_ms));
        if !(dur_ms > 0.0) {
            dur_ms = 1.0;
            put::<f32>(t.g(g.over_dur_ms), dur_ms);
            put::<f32>(t.g(g.over_rem_ms), 0.0);
        }

        let pers_before = get::<u8>(t.g(g.persist_after_over));
        let rel_pending_before = get::<u8>(t.g(g.release_pending));
        let dt = get::<f32>(t.g(g.frame_dt));
        let rem_before = get::<f32>(t.g(g.over_rem_ms));

        if allow_complete == 0 || rel_pending_before != 1 {
            let on_mission = get::<u8>(t.g(g.on_mission_flag));
            let active_presets = get_active_preset_count(t);
            let scripted_only = is_scripted_only_weather(t, over_before);
            let explicitly_cleared = EXPLICIT_OVER_CLEAR.load(Ordering::Acquire) == over_before;

            let promoted_persist = allow_complete != 0
                && overtime_will_complete(rem_before, dur_ms, dt)
                && should_preserve_overtime_as_persist(
                    on_mission,
                    active_presets,
                    rel_pending_before,
                    pers_before,
                    over_before,
                    scripted_only,
                    explicitly_cleared,
                );
            if promoted_persist {
                put::<u8>(t.g(g.persist_after_over), 1);
            }

            let done = orig(allow_complete);
            if done != 0 {
                EXPLICIT_OVER_CLEAR.store(-1, Ordering::Release);
                if promoted_persist {
                    tracing::debug!(
                        "weather: preserved scripted/mission overtime type #{over_before} as persistent"
                    );
                }
            } else if promoted_persist {
                put::<u8>(t.g(g.persist_after_over), 0);
            }

            if done != 0 && !promoted_persist && allow_complete != 0 && rel_pending_before == 0 && pers_before == 0 {
                let force_after = get::<i32>(t.g(g.force_type_idx));
                let over_after = get::<i32>(t.g(g.over_type_idx));
                let scripted_after = scripted_only || is_scripted_only_weather(t, force_after);
                if should_fallback_unmapped_handoff(
                    0,
                    force_after,
                    over_after,
                    on_mission,
                    active_presets,
                    scripted_after,
                ) {
                    let handoff_addr = ORIG_HANDOFF_TO_DYNAMIC.load(Ordering::Acquire);
                    if handoff_addr == 0 {
                        return done;
                    }
                    let handoff: extern "system" fn(i32, u8) = std::mem::transmute(handoff_addr);
                    handoff(over_before, 1);
                    if get::<i32>(t.g(g.force_type_idx)) >= 0 && get::<i32>(t.g(g.over_type_idx)) == -1 {
                        t.clear_forced_weather();
                    }
                    tracing::debug!("weather: released unmapped overtime handoff for type #{over_before}");
                }
            }
            return done;
        }

        if !overtime_will_complete(rem_before, dur_ms, dt) {
            return orig(allow_complete);
        }

        let rel_dur = get::<f32>(t.g(g.release_dur));
        put::<u8>(t.g(g.release_pending), 0);
        let done = orig(allow_complete);
        if done == 0 {
            put::<u8>(t.g(g.release_pending), 1);
            return 0;
        }
        EXPLICIT_OVER_CLEAR.store(-1, Ordering::Release);

        let cur_clock = get::<DateTime>(t.g(g.clock));
        if !clock_is_valid(&cur_clock) {
            return 1;
        }

        let mut ms_per_min = t.get_ms_per_game_min();
        if ms_per_min <= 0 {
            ms_per_min = 5000;
        }
        let base_game_sec = (rel_dur * 60_000.0) / (ms_per_min as f32);
        let mut cur_scale = get::<f32>(t.g(g.clock_time_scale));
        if cur_scale <= 0.0 {
            cur_scale = 1.0;
        }

        let day_off = get::<i32>(t.g(g.day_offset));
        let time_off = get::<f32>(t.g(g.time_offset));
        let time_off_sec = (time_off * 86_400.0) as i32;

        let mut probe = cur_clock;
        t.add_seconds(&mut probe, (cur_scale * base_game_sec) as i32);
        let future_scale = t.get_time_scale_for_tod(time_of_day_fraction(&probe));
        if future_scale > cur_scale {
            probe = cur_clock;
            t.add_seconds(&mut probe, (future_scale * base_game_sec) as i32);
        }

        // Include `time_offset` before probing dynamic weather.
        t.add_seconds(&mut probe, time_off_sec);
        let mut probe_copy = probe;
        let mut sd_state = SeasonDayState::default();
        let mut eval_out = WeatherEvalOut::default();
        t.eval_dynamic_at_date(&mut probe_copy, &mut sd_state, &mut eval_out);

        t.start_overtime_weather(eval_out.next_type, rel_dur, 0);
        put::<u8>(t.g(g.release_pending), 0);
        put::<i32>(t.g(g.hold_until_epoch_sec), 0);

        if eval_out.interp < 1.0 {
            let shifted_frac = time_of_day_fraction(&probe_copy);
            let seg_end = t.find_segment_end_time(&sd_state, shifted_frac);
            let seg_start = t.find_segment_start_time(&sd_state, shifted_frac);
            let trans_frac = get::<f32>(t.g(g.transition_frac));
            let hold_frac = (seg_start + trans_frac * (seg_end - seg_start)).clamp(0.0, 0.9999);

            let (mut h, mut m, mut s) = (0u32, 0u32, 0u32);
            t.frac_day_to_hms(hold_frac, &mut h, &mut m, &mut s);

            // Compute `hold_until` in the same shifted clock domain as expiry checks.
            let mut shifted_now = cur_clock;
            t.add_days(&mut shifted_now, day_off);
            t.add_seconds(&mut shifted_now, time_off_sec);

            let mut hold_date = shifted_now;
            hold_date.hour = h.min(23) as i32;
            hold_date.minute = m.min(59) as i32;
            hold_date.second = s.min(59) as i32;
            hold_date.ms = 0;

            if t.diff_seconds(&shifted_now, &hold_date) < 0 {
                t.add_days(&mut hold_date, 1);
            }
            put::<i32>(t.g(g.hold_until_epoch_sec), t.epoch_seconds(&hold_date, 1970));
        }

        tracing::debug!(
            "weather: synced Stage-2 release -> type #{} (rel={rel_dur:.0}s, hold={})",
            eval_out.next_type,
            get::<i32>(t.g(g.hold_until_epoch_sec))
        );
    }
    1
}

extern "system" fn hook_weather_clock_save(save_buf: usize) -> i64 {
    let orig: extern "system" fn(usize) -> i64 =
        unsafe { std::mem::transmute(ORIG_WEATHER_CLOCK_SAVE.load(Ordering::Acquire)) };
    let ret = orig(save_buf);
    if let Ok(mut wd) = watchdog().lock() {
        wd.last_save_at = Some(Instant::now());
    }
    ret
}

extern "system" fn hook_weather_clock_load(save_buf: usize) -> u64 {
    let orig: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(ORIG_WEATHER_CLOCK_LOAD.load(Ordering::Acquire)) };
    let ret = orig(save_buf);
    PENDING_SEASON_SYNC.store(true, Ordering::Release);
    EXPLICIT_OVER_CLEAR.store(-1, Ordering::Release);
    RAIN_RECHECK.store(true, Ordering::Release);
    if let Ok(mut wd) = watchdog().lock() {
        wd.lock_accum_sec = 0.0;
        wd.mission_ended_at = None;
    }
    ret
}

unsafe fn release_weather_lock_on_game_thread(t: &At, reason: &str) {
    unsafe {
        t.lock_mutex();
        let g = &t.w.globals;
        let old_force = get::<i32>(t.g(g.force_type_idx));
        let old_freeze = get::<u8>(t.g(g.freeze_weather));

        put::<u8>(t.g(g.freeze_weather), 0);
        put::<i32>(t.g(g.override_type_idx), -1);
        put::<u8>(t.g(g.release_pending), 0);
        if get::<i32>(t.g(g.over_type_idx)) != -1 && get::<u8>(t.g(g.persist_after_over)) == 1 {
            put::<u8>(t.g(g.persist_after_over), 0);
        }
        let need_clear_persist = get::<i32>(t.g(g.force_type_idx)) >= 0;
        if need_clear_persist {
            clear_weather_persist_state(t);
        }
        t.unlock_mutex();
        if need_clear_persist {
            clear_weather_persist_unlocked(t);
        }
        tracing::info!("weather: released orphaned lock (force=#{old_force}, frozen={old_freeze}) — {reason}");
    }
}

unsafe fn sync_season_on_game_thread(t: &At, target_rank: i32) {
    if !(0..MAX_SUBSEASONS as i32).contains(&target_rank) {
        return;
    }
    let dst_ci = (target_rank as usize) / 2;
    let dst_si = (target_rank as usize) % 2;
    unsafe {
        let g = &t.w.globals;
        let set_count = usize::from(get::<u16>(t.g(g.weather_set_count)));
        let sets = get::<*const SetEntry>(t.g(g.weather_sets_ptr));
        if sets.is_null() || dst_ci >= set_count {
            return;
        }
        let set = *sets.add(dst_ci);
        if set.cycles.is_null() || dst_si >= usize::from(set.count) {
            return;
        }
        let cyc = *set.cycles.add(dst_si);
        let cur_ci = get::<u32>(t.g(g.active_cycle_idx));
        let cur_si = get::<u32>(t.g(g.active_season_idx));

        t.lock_weather_mutex();
        t.set_weather_cycle_season(set.hash, cyc.hash);
        t.unlock_weather_mutex();
        tracing::info!(
            "weather: synced season ({cur_ci}, {cur_si}) -> ({dst_ci}, {dst_si}) (DOY {})",
            cyc.day_of_year
        );
    }
}

/// Fix 3b (stale hold timer), Fix 6 (monotonic season sync), and Fix 7
/// (free-roam orphaned-lock watchdog).
extern "system" fn hook_update_dynamic() {
    let t = at();
    if !WEATHER_FIX_ON.load(Ordering::Acquire) {
        let orig: extern "system" fn() =
            unsafe { std::mem::transmute(ORIG_UPDATE_DYNAMIC.load(Ordering::Acquire)) };
        orig();
        // SAFETY: the title's weather step, on its thread.
        unsafe {
            rain_tick(t);
            drops_falling_tick(t);
        }
        return;
    }

    // Fix 3b: Clear expired or mismatched hold timer before dynamic evaluation.
    unsafe {
        let g = &t.w.globals;
        let hold = get::<i32>(t.g(g.hold_until_epoch_sec));
        if hold > 0 {
            let clk = get::<DateTime>(t.g(g.clock));
            if clock_is_valid(&clk) {
                let mut shifted = clk;
                let day_off = get::<i32>(t.g(g.day_offset));
                let time_off = get::<f32>(t.g(g.time_offset));
                t.add_days(&mut shifted, day_off);
                t.add_seconds(&mut shifted, (time_off * 86_400.0) as i32);
                let now_sec = i64::from(t.epoch_seconds(&shifted, 1970));
                let hold64 = i64::from(hold);
                if hold64 < now_sec || hold64 > now_sec + 86_400 {
                    put::<i32>(t.g(g.hold_until_epoch_sec), 0);
                    tracing::debug!("weather: cleared stale/mismatched hold timer ({:+}h)", (hold64 - now_sec) / 3600);
                }
            }
        }
    }

    let orig: extern "system" fn() =
        unsafe { std::mem::transmute(ORIG_UPDATE_DYNAMIC.load(Ordering::Acquire)) };
    orig();

    unsafe {
        rain_tick(t);
        drops_falling_tick(t);
        if !weather_tables_ready(t) {
            return;
        }
        let g = &t.w.globals;
        let clk = get::<DateTime>(t.g(g.clock));
        if !clock_is_valid(&clk) {
            return;
        }

        // Prime the runtime `DayPattern` map once tables are populated.
        let _ = ensure_season_map(t);

        let now = Instant::now();
        let on_mission = get::<u8>(t.g(g.on_mission_flag));
        let active_presets = get_active_preset_count(t);
        let force_type = get::<i32>(t.g(g.force_type_idx));
        let over_type = get::<i32>(t.g(g.over_type_idx));
        let pers_after = get::<u8>(t.g(g.persist_after_over));
        let rel_pending = get::<u8>(t.g(g.release_pending));
        let frozen = get::<u8>(t.g(g.freeze_weather));
        let override_type = get::<i32>(t.g(g.override_type_idx));
        let script_prev = get::<i32>(t.g(g.script_trans_prev));
        let script_next = get::<i32>(t.g(g.script_trans_next));
        let cur_ci = get::<u32>(t.g(g.active_cycle_idx));
        let cur_si = get::<u32>(t.g(g.active_season_idx));
        let cur_rank = (cur_ci * 2 + cur_si) as i32;
        let story_min_rank = query_story_min_rank(t);
        let is_scripted_only_lock = force_type >= 0 && is_scripted_only_weather(t, force_type);

        let release_in_flight = rel_pending != 0 || (over_type != -1 && pers_after == 0);
        let script_trans_active = script_prev != -1 && script_next != -1;

        let mut release_reason: Option<&'static str> = None;
        let mut sync_target: Option<i32> = None;

        if let Ok(mut wd) = watchdog().lock() {
            let elapsed_sec = wd
                .last_tick_at
                .map(|prev| now.saturating_duration_since(prev).as_secs_f32().min(0.25))
                .unwrap_or(0.0);
            wd.last_tick_at = Some(now);

            // Rely solely on game-clock motion: `g.clock_paused_flag` (`bCheatHasBeenActivated`)
            // latches non-zero for the session after any cheat and would freeze this watchdog.
            let sec_key = clk.hour * 3600 + clk.minute * 60 + clk.second;
            let clock_running = wd.observe_clock(sec_key, now);

            if (wd.prev_on_mission != 0 && on_mission == 0)
                || (wd.prev_active_presets > 0 && active_presets == 0)
            {
                wd.mission_ended_at = Some(now);
                wd.lock_accum_sec = 0.0;
            }
            wd.prev_on_mission = on_mission;
            wd.prev_active_presets = active_presets;

            if story_min_rank != wd.last_story_rank {
                if wd.last_story_rank >= 0 && story_min_rank > wd.last_story_rank {
                    PENDING_SEASON_SYNC.store(true, Ordering::Release);
                }
                wd.last_story_rank = story_min_rank;
            }

            // Fix 6: Monotonic season reconciliation (never demotes subseasons and never
            // overrides special non-seasonal cycle sets or explicit weather overrides).
            if PENDING_SEASON_SYNC.load(Ordering::Acquire) {
                if cur_ci < 4 && story_min_rank <= cur_rank {
                    PENDING_SEASON_SYNC.store(false, Ordering::Release);
                } else if should_sync_season(
                    cur_ci,
                    override_type,
                    on_mission,
                    active_presets,
                    force_type,
                    frozen,
                    over_type,
                    script_trans_active,
                ) {
                    PENDING_SEASON_SYNC.store(false, Ordering::Release);
                    sync_target = Some(story_min_rank);
                }
            }

            // Fix 7: Free-roam orphaned-lock / freeze watchdog (guards scripted-only weather).
            let recent_mission = wd
                .mission_ended_at
                .is_some_and(|t0| now.saturating_duration_since(t0) < RECENT_WINDOW);
            let recent_save = wd
                .last_save_at
                .is_some_and(|t0| now.saturating_duration_since(t0) < RECENT_WINDOW);
            if let Some((target_sec, why)) = watchdog_policy(
                cur_ci,
                on_mission,
                active_presets,
                release_in_flight,
                script_trans_active,
                force_type,
                frozen,
                is_scripted_only_lock,
                recent_mission,
                recent_save,
            ) {
                if force_type != wd.tracked_lock_type || frozen != wd.tracked_frozen {
                    wd.tracked_lock_type = force_type;
                    wd.tracked_frozen = frozen;
                    wd.lock_accum_sec = 0.0;
                }
                if clock_running {
                    wd.lock_accum_sec += elapsed_sec;
                    if wd.lock_accum_sec >= target_sec {
                        wd.lock_accum_sec = 0.0;
                        wd.tracked_lock_type = -2;
                        wd.tracked_frozen = 0;
                        wd.mission_ended_at = None;
                        release_reason = Some(why);
                    }
                }
            } else {
                wd.lock_accum_sec = 0.0;
                wd.tracked_lock_type = -2;
                wd.tracked_frozen = 0;
            }
        }

        if let Some(target_rank) = sync_target {
            sync_season_on_game_thread(t, target_rank);
        }
        if let Some(why) = release_reason {
            release_weather_lock_on_game_thread(t, why);
        }
    }
}

// ---------------------------------------------------------------------------
// Rain fix (#249; KetcappDev's Universal Rain Fix, MIT; via DropItLikeItsHot)
// ---------------------------------------------------------------------------

/// The title's name hash (lower case, one byte at a time), as its weather kinds are named.
const fn joaat(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < b.len() {
        h = h.wrapping_add(b[i].to_ascii_lowercase() as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// The weather types the cycle uses start here; below are the base types, the donors among them.
const FIRST_CYCLE_TYPE: usize = 17;
const TYPE_STRIDE: usize = 0x38;
const TYPE_PRESET_AT: usize = 0x28;
const TYPE_KIND_AT: usize = 0x30;
/// Base weather type `#12` (`SHOWER` donor) and cloud/preset field offsets
/// verified clean-room from retail `1.0.2.1` (`+0x236f400` / `+0x236fef0`).
const BASE_SHOWER_INDEX: usize = 12;
const PRESET_CLOUD_AT: usize = 0x14c;
const CLOUDLESS_PRESET_HASH: u32 = 0x6c98_f28e;
/// A precipitation preset's rain amount (f32; 0: dry).
const PRESET_RAIN_AT: usize = 0x18;
const RAIN_RECHECK_EVERY: Duration = Duration::from_secs(5);

/// Each rainy kind and the base type whose preset rains like it (the Universal Rain Fix's map).
const RAINY: [(u32, usize); 6] = [
    (joaat("rain"), 8),
    (joaat("heavyrain"), 10),
    (joaat("shower"), 12),
    (joaat("drizzle"), 7),
    (joaat("thunderstorm"), 10),
    (joaat("tropicalstorm"), 11),
];

/// The rain fix is on (`LARP_RAIN_FIX`, and its byte check passed).
static RAIN_ON: AtomicBool = AtomicBool::new(false);
/// `Q-0.6` (`116-ryuki 401ee99`): explicit opt-in (`LARP_RAIN_FIX=1|on|true|yes`)
/// for falling-rain `Drops` strength; stays strictly OFF by default.
static DROPS_ON: AtomicBool = AtomicBool::new(false);
static DROPS: Mutex<Drops> = Mutex::new(Drops::new());

/// `joaat("w_mod_precip_<strength>_<family>")` modifier weights (`Q-0.6`).
const PRECIPITATION: [(u32, f32); 16] = [
    (0x03ab_85b6, 0.0),
    (0xccf4_59bc, 0.2),
    (0x342d_c4b6, 0.4),
    (0x2c20_7b4e, 0.6),
    (0xce5f_f86f, 0.8),
    (0x2add_2736, 1.0),
    (0x2f81_3006, 0.2),
    (0xdab7_c79c, 0.4),
    (0x7534_96ae, 0.6),
    (0x341e_67d4, 0.8),
    (0x2045_4440, 1.0),
    (0xf959_e7d1, 0.2),
    (0xe45b_8e26, 0.4),
    (0xf10e_1333, 0.6),
    (0x2574_1297, 0.8),
    (0x60ce_51bb, 1.0),
];

/// Active weather blend indices and weights (`Q-0.6`).
#[derive(Clone, Copy, Debug)]
struct DropsBlend {
    from: i32,
    to: i32,
    weight: f32,
    timed: i32,
    timed_weight: f32,
}

/// Tracks our override of the falling-rain strength float (`< 0`: title's camera lookup).
#[derive(Debug, Default)]
struct Drops {
    ours: Option<(u32, u32)>,
}

impl Drops {
    const fn new() -> Self {
        Self { ours: None }
    }

    fn step(&mut self, now: u32, want: Option<f32>) -> Option<u32> {
        self.ours = self.ours.filter(|&(_, mine)| mine == now);
        let Some(want) = want.filter(|w| w.is_finite() && *w > 0.0) else {
            return self.ours.take().map(|(own, _)| own);
        };
        let own = match self.ours {
            Some((own, _)) => own,
            None if f32::from_bits(now) < 0.0 => now,
            None => return None,
        };
        let mine = want.min(1.0).to_bits();
        self.ours = Some((own, mine));
        (mine != now).then_some(mine)
    }

    fn kept(&self, copy: u32) -> Option<u32> {
        self.ours.filter(|&(_, mine)| mine == copy).map(|(own, _)| own)
    }
}

fn drops_strength_for_type(table: usize, count: usize, index: i32) -> Option<f32> {
    let idx = usize::try_from(index).ok().filter(|&i| i < count)?;
    let rec = table + idx * TYPE_STRIDE;
    // SAFETY: verified table pointer and `idx < count` on the title's weather step.
    unsafe {
        let preset = get::<usize>(rec + TYPE_PRESET_AT);
        let base_rain = if plausible(preset) {
            let r = get::<f32>(preset + PRESET_RAIN_AT);
            if r.is_finite() { r.max(0.0) } else { 0.0 }
        } else {
            0.0
        };
        let mut named = 0.0f32;
        for k in 0..8usize {
            let tag = get::<u32>(rec + 0x04 + k * 4);
            if let Some(&(_, w)) = PRECIPITATION.iter().find(|p| p.0 == tag) {
                named = named.max(w);
            }
        }
        Some(base_rain.max(named))
    }
}

unsafe fn drops_falling_tick(t: &At) {
    use larp_loader::larp_titledb::w22_b2::{
        RAIN_BLEND_FROM_RVA, RAIN_BLEND_TO_RVA, RAIN_BLEND_WEIGHT_RVA, RAIN_DROPS_KEPT_RVA,
        RAIN_DROPS_RVA, RAIN_FORCED_TYPE_RVA, RAIN_HELD_TYPE_RVA, RAIN_OVER_TYPE_RVA,
        RAIN_OVER_WEIGHT_RVA, RAIN_TRANSITION_FROM_RVA,
    };
    if !DROPS_ON.load(Ordering::Relaxed) {
        return;
    }
    let Ok(mut drops) = DROPS.try_lock() else { return };
    let g = &t.w.globals;
    // SAFETY: verified retail 1.0.2.1 weather globals read on the title's weather thread.
    unsafe {
        let scripted = get::<i32>(t.base + RAIN_OVER_TYPE_RVA) >= 0
            || get::<i32>(t.base + RAIN_FORCED_TYPE_RVA) >= 0
            || get::<i32>(t.base + RAIN_HELD_TYPE_RVA) >= 0
            || get::<i32>(t.base + RAIN_TRANSITION_FROM_RVA) >= 0;
        let count = get::<u32>(t.g(g.weather_type_count)) as usize;
        let table = get::<usize>(t.g(g.weather_types_ptr));
        let want = if scripted || !plausible(table) || count == 0 {
            None
        } else {
            let blend = DropsBlend {
                from: get::<i32>(t.base + RAIN_BLEND_FROM_RVA),
                to: get::<i32>(t.base + RAIN_BLEND_TO_RVA),
                weight: get::<f32>(t.base + RAIN_BLEND_WEIGHT_RVA),
                timed: get::<i32>(t.base + RAIN_OVER_TYPE_RVA),
                timed_weight: get::<f32>(t.base + RAIN_OVER_WEIGHT_RVA),
            };
            let share = |w: f32| if w.is_finite() { w.clamp(0.0, 1.0) } else { 0.0 };
            let mut rain = drops_strength_for_type(table, count, blend.from).unwrap_or(0.0);
            for (i, w) in [(blend.to, share(blend.weight)), (blend.timed, share(blend.timed_weight))] {
                if let Some(more) = drops_strength_for_type(table, count, i) {
                    rain += (more - rain) * w;
                }
            }
            (rain > 0.0).then_some(rain.min(1.0))
        };
        let now_bits = get::<u32>(t.base + RAIN_DROPS_RVA);
        if let Some(write_bits) = drops.step(now_bits, want) {
            put::<u32>(t.base + RAIN_DROPS_RVA, write_bits);
        }
        let kept_bits = get::<u32>(t.base + RAIN_DROPS_KEPT_RVA);
        if let Some(restore_bits) = drops.kept(kept_bits) {
            put::<u32>(t.base + RAIN_DROPS_KEPT_RVA, restore_bits);
        }
    }
}
/// Look at the table at the next step (a save loaded).
static RAIN_RECHECK: AtomicBool = AtomicBool::new(true);

struct RainState {
    table: usize,
    count: usize,
    at: Option<Instant>,
    /// The table's layout was not the one expected: left alone until it is made again.
    refused: bool,
    /// Clean-room `#12` (`SHOWER`) diagnostic logged once per loaded table (`W11A++-17`).
    shower_checked: bool,
}

static RAIN: Mutex<RainState> = Mutex::new(RainState {
    table: 0,
    count: 0,
    at: None,
    refused: false,
    shower_checked: false,
});

/// Clean-room verification of base weather type `#12` (`SHOWER`, `W11A++-17`):
/// checks whether the retail `1.0.2.1` `0x38`-byte record or its `0x170`-byte
/// preset references cloudless hash `0x6c98f28e` while carrying `rain > 0.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BaseShowerDiag {
    name_hash: u32,
    kind_hash: Option<u32>,
    preset_hash: Option<u32>,
    preset_rain: Option<f32>,
    preset_cloud: Option<u32>,
    fields: [u32; 8],
}

fn detect_cloudless_shower_preset(d: &BaseShowerDiag) -> bool {
    let rains = d.preset_rain.is_some_and(|r| r > 0.0);
    rains
        && (d.preset_hash == Some(CLOUDLESS_PRESET_HASH)
            || d.preset_cloud == Some(CLOUDLESS_PRESET_HASH)
            || d.fields.contains(&CLOUDLESS_PRESET_HASH))
}

unsafe fn inspect_base_shower(table: usize, count: usize) -> Option<BaseShowerDiag> {
    if count <= BASE_SHOWER_INDEX || !plausible(table) {
        return None;
    }
    let rec = table + BASE_SHOWER_INDEX * TYPE_STRIDE;
    // SAFETY: `BASE_SHOWER_INDEX < count`, `table` checked plausible, nested pointers checked plausible.
    unsafe {
        let name_hash = get::<u32>(rec);
        let mut fields = [0u32; 8];
        for (i, slot) in fields.iter_mut().enumerate() {
            *slot = get::<u32>(rec + 4 + i * 4);
        }
        let preset = get::<usize>(rec + TYPE_PRESET_AT);
        let kind = get::<usize>(rec + TYPE_KIND_AT);
        let kind_hash = plausible(kind).then(|| get::<u32>(kind));
        let (preset_hash, preset_rain, preset_cloud) = if plausible(preset) {
            (
                Some(get::<u32>(preset)),
                Some(get::<f32>(preset + PRESET_RAIN_AT)),
                Some(get::<u32>(preset + PRESET_CLOUD_AT)),
            )
        } else {
            (None, None, None)
        };
        Some(BaseShowerDiag {
            name_hash,
            kind_hash,
            preset_hash,
            preset_rain,
            preset_cloud,
            fields,
        })
    }
}

/// One weather type as read: its kind's name hash and its preset's rain, where readable.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TypeView {
    kind: Option<u32>,
    rain: Option<f32>,
}

#[derive(Debug, PartialEq)]
enum RainPlan {
    /// `(type, donor base type)` pairs: the type takes the donor's preset.
    Repairs(Vec<(usize, usize)>),
    /// A donor base type's preset does not rain: not the layout expected, nothing to change.
    DonorDry(usize),
}

fn rain_repairs(types: &[TypeView]) -> RainPlan {
    let mut out = Vec::new();
    for (i, t) in types.iter().enumerate().skip(FIRST_CYCLE_TYPE) {
        let Some(kind) = t.kind else { continue };
        let Some(&(_, donor)) = RAINY.iter().find(|(k, _)| *k == kind) else { continue };
        let Some(rain) = t.rain else { continue };
        if rain > 0.0 {
            continue;
        }
        match types.get(donor).and_then(|d| d.rain) {
            Some(r) if r > 0.0 => out.push((i, donor)),
            _ => return RainPlan::DonorDry(donor),
        }
    }
    RainPlan::Repairs(out)
}

/// An address in the title's heap (user space, aligned).
fn plausible(p: usize) -> bool {
    (0x1_0000..0x8000_0000_0000).contains(&p) && p.is_multiple_of(4)
}

fn image_bytes_match(base: usize, size: usize, rva: usize, want: &[u8]) -> bool {
    if rva.checked_add(want.len()).is_none_or(|end| end > size) {
        return false;
    }
    // SAFETY: bounds checked against the mapped image size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, want.len()) == want }
}

unsafe fn read_types(t: &At) -> Option<(usize, Vec<TypeView>)> {
    let g = &t.w.globals;
    let n = unsafe { get::<u32>(t.g(g.weather_type_count)) } as usize;
    let table = unsafe { get::<usize>(t.g(g.weather_types_ptr)) };
    if !(FIRST_CYCLE_TYPE + 1..=MAX_WEATHER_TYPES).contains(&n) || !plausible(table) {
        return None;
    }
    let types = (0..n)
        .map(|i| {
            let rec = table + i * TYPE_STRIDE;
            // SAFETY: the title's loaded table of `n` records; pointers checked plausible.
            unsafe {
                let kind = get::<usize>(rec + TYPE_KIND_AT);
                let preset = get::<usize>(rec + TYPE_PRESET_AT);
                TypeView {
                    kind: plausible(kind).then(|| get::<u32>(kind)),
                    rain: plausible(preset).then(|| get::<f32>(preset + PRESET_RAIN_AT)),
                }
            }
        })
        .collect();
    Some((table, types))
}

unsafe fn rain_tick(t: &At) {
    if !RAIN_ON.load(Ordering::Relaxed) {
        return;
    }
    let Ok(mut st) = RAIN.try_lock() else { return };
    let g = &t.w.globals;
    let count = unsafe { get::<u32>(t.g(g.weather_type_count)) } as usize;
    let table = unsafe { get::<usize>(t.g(g.weather_types_ptr)) };
    let now = Instant::now();
    let changed = table != st.table || count != st.count;
    let due = RAIN_RECHECK.swap(false, Ordering::AcqRel)
        || changed
        || st.at.is_none_or(|at| now.saturating_duration_since(at) >= RAIN_RECHECK_EVERY);
    if !due {
        return;
    }
    st.at = Some(now);
    if changed {
        st.table = table;
        st.count = count;
        st.refused = false;
        st.shower_checked = false;
    }
    if !st.shower_checked
        && let Some(diag) = (unsafe { inspect_base_shower(table, count) })
    {
        st.shower_checked = true;
        if detect_cloudless_shower_preset(&diag) {
            tracing::warn!(
                name = format_args!("{:#010x}", diag.name_hash),
                kind = ?diag.kind_hash.map(|h| format!("{h:#010x}")),
                preset = ?diag.preset_hash.map(|h| format!("{h:#010x}")),
                rain = ?diag.preset_rain,
                cloud = ?diag.preset_cloud.map(|h| format!("{h:#010x}")),
                "weather: base type #12 (SHOWER) carries cloudless preset 0x6c98f28e alongside rain > 0 (diagnostic only; unmodified)"
            );
        } else {
            tracing::info!(
                name = format_args!("{:#010x}", diag.name_hash),
                kind = ?diag.kind_hash.map(|h| format!("{h:#010x}")),
                preset = ?diag.preset_hash.map(|h| format!("{h:#010x}")),
                rain = ?diag.preset_rain,
                cloud = ?diag.preset_cloud.map(|h| format!("{h:#010x}")),
                "weather: base type #12 (SHOWER) verified clean-room (no cloudless 0x6c98f28e mismatch)"
            );
        }
    }
    if st.refused {
        return;
    }
    let Some((table, types)) = (unsafe { read_types(t) }) else { return };
    match rain_repairs(&types) {
        RainPlan::Repairs(r) if r.is_empty() => {}
        RainPlan::Repairs(r) => {
            for &(i, donor) in &r {
                // SAFETY: two records of the loaded table (indices below its count).
                unsafe {
                    let preset = get::<usize>(table + donor * TYPE_STRIDE + TYPE_PRESET_AT);
                    put::<usize>(table + i * TYPE_STRIDE + TYPE_PRESET_AT, preset);
                }
            }
            tracing::info!(
                "weather: rain fix: {} rainy weather types given a precipitation preset that rains ({} types in the table)",
                r.len(),
                types.len()
            );
        }
        RainPlan::DonorDry(donor) => {
            st.refused = true;
            tracing::warn!("weather: rain fix: base type #{donor}'s preset does not rain: not the layout expected, nothing changed");
        }
    }
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

fn parse_enabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn env_enabled(var: &str) -> bool {
    parse_enabled(std::env::var(var).ok().as_deref())
}

/// Installs the dynamic weather/season fixes (`LARP_WEATHER_FIX`, opt-in) and
/// Atomically places the 1 byte patch + 10 detours; if any site fails, rolls
/// back every previously placed site and zeroes all trampoline pointers
/// (including the failing detour's slot) so the title is never half-patched
/// (`04-jaxe 6a57cb3`).
fn install_all_atomic<FPatch, FDetour, FRestore>(
    w: Weather,
    base: usize,
    detours: &[(&str, Function, usize, &AtomicUsize); 10],
    mut apply_patch: FPatch,
    mut apply_detour: FDetour,
    mut restore_bytes: FRestore,
) -> Result<usize, String>
where
    FPatch: FnMut(usize, &[u8], &[u8]) -> Result<(), String>,
    FDetour: FnMut(usize, &[u8], &[usize], usize, &AtomicUsize) -> Result<(), String>,
    FRestore: FnMut(usize, &[u8]),
{
    let p = w.overtime_persist_patch;
    apply_patch(base + p.rva, p.old, p.new)
        .map_err(|e| format!("overtime persist patch at title+{:#x} failed: {e}", p.rva))?;

    let mut placed_detours: Vec<(usize, &'static [u8], &AtomicUsize)> = Vec::with_capacity(detours.len());
    for &(name, f, hook, original) in detours {
        if let Err(e) = apply_detour(base + f.rva, f.entry, f.rip_relative, hook, original) {
            original.store(0, Ordering::Release);
            for (addr, orig_bytes, orig_tramp) in placed_detours.into_iter().rev() {
                restore_bytes(addr, orig_bytes);
                orig_tramp.store(0, Ordering::Release);
            }
            restore_bytes(base + p.rva, p.old);
            return Err(format!(
                "{name} at title+{:#x} not detoured: {e}; rolled back all weather hooks",
                f.rva
            ));
        }
        placed_detours.push((base + f.rva, f.entry, original));
    }

    Ok(1 + placed_detours.len())
}

/// Restores original instructions over a patched or detoured site during rollback.
unsafe fn restore_code_bytes(target: usize, orig: &[u8]) {
    let mut current = vec![0u8; orig.len()];
    // SAFETY: mapped code verified readable at `target`; reading current bytes
    // lets `larp_loader::patch` restore `orig` via `VirtualProtect` + flush.
    unsafe { core::ptr::copy_nonoverlapping(target as *const u8, current.as_mut_ptr(), orig.len()) };
    if current != orig
        && let Err(e) = unsafe { larp_loader::patch(target, &current, orig) }
    {
        tracing::error!("weather: rollback at {target:#x} failed: {e}");
    }
}

/// Parses `LARP_RAIN_FIX` (`Q-0.6`): defaults OFF to match `DROPS_ON` and `SETTINGS_SCHEMA` (`"0"`).
#[inline]
fn rain_fix_enabled(raw: Option<&str>) -> bool {
    parse_enabled(raw)
}

static READ_AT: OnceLock<At> = OnceLock::new();

/// Lock-free, read-only live weather snapshot for diagnostic bug bundles.
/// Never acquires `weather_mutex` or `script_mutex`, so it cannot deadlock if a
/// title thread is paused or stalled.
fn read_weather_telemetry() -> Option<larp_hle::overlay::perf::WeatherTelemetry> {
    let t = READ_AT.get()?;
    let g = &t.w.globals;
    // SAFETY: `READ_AT` is set only after matching the title build's hook table.
    // All reads are unaligned snapshots guarded by `plausible()` pointer checks.
    unsafe {
        let cycle_idx = Some(get::<u32>(t.g(g.active_cycle_idx)));
        let season_idx = Some(get::<u32>(t.g(g.active_season_idx)));
        let forced_type_idx = {
            let v = get::<i32>(t.g(g.force_type_idx));
            (v >= 0).then_some(v)
        };
        let override_type_idx = {
            let v = get::<i32>(t.g(g.override_type_idx));
            (v >= 0).then_some(v)
        };
        let over_type_idx = {
            let v = get::<i32>(t.g(g.over_type_idx));
            (v >= 0).then_some(v)
        };
        let prev_idx = {
            let v = get::<i32>(t.g(g.script_trans_prev));
            (v >= 0).then_some(v)
        };
        let next_idx = {
            let v = get::<i32>(t.g(g.script_trans_next));
            (v >= 0).then_some(v)
        };
        let interp = {
            let v = get::<f32>(t.g(g.transition_frac));
            (v.is_finite() && (0.0..=1.0).contains(&v)).then_some(v)
        };
        let lookup_type = |idx: i32| -> (Option<u32>, Option<f32>) {
            let n = get::<u32>(t.g(g.weather_type_count)) as usize;
            let table = get::<usize>(t.g(g.weather_types_ptr));
            if !(1..=MAX_WEATHER_TYPES).contains(&n) || !plausible(table) {
                return (None, None);
            }
            let i = idx as usize;
            if i >= n {
                return (None, None);
            }
            let rec = table + i * TYPE_STRIDE;
            let kind_ptr = get::<usize>(rec + TYPE_KIND_AT);
            let preset_ptr = get::<usize>(rec + TYPE_PRESET_AT);
            let hash = plausible(kind_ptr).then(|| get::<u32>(kind_ptr));
            let rain = plausible(preset_ptr)
                .then(|| get::<f32>(preset_ptr + PRESET_RAIN_AT))
                .filter(|r| r.is_finite() && (0.0..=4.0).contains(r));
            (hash, rain)
        };
        let active_idx = forced_type_idx
            .or(override_type_idx)
            .or(over_type_idx)
            .or(prev_idx)
            .or(next_idx);
        let (weather_hash, rain) = active_idx.map_or((None, None), lookup_type);
        let (next_weather_hash, _) = next_idx.map_or((None, None), lookup_type);
        Some(larp_hle::overlay::perf::WeatherTelemetry {
            weather_hash,
            next_weather_hash,
            interp,
            rain,
            cycle_idx,
            season_idx,
            day_idx: None,
            forced_type_idx,
            override_type_idx,
        })
    }
}

/// universal rain fix (`LARP_RAIN_FIX`, opt-in) in the mapped image at `base` (`size` bytes).
/// Call before the title runs.
pub fn install(blake3_hex: &str, base: usize, size: usize) {
    let weather_on = env_enabled("LARP_WEATHER_FIX");
    let rain_on = rain_fix_enabled(std::env::var("LARP_RAIN_FIX").ok().as_deref());
    if !weather_on {
        tracing::info!("weather: fix off by default (set LARP_WEATHER_FIX=1 to enable)");
    }
    if !rain_on {
        tracing::info!("weather: rain fix off by default (set LARP_RAIN_FIX=1 to enable)");
    }
    let Some(w) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.weather) else {
        tracing::debug!("weather: no hook table for this build");
        return;
    };
    let _ = READ_AT.set(At { w, base });
    larp_hle::overlay::perf::set_weather_reader(read_weather_telemetry);
    if !weather_on && !rain_on {
        return;
    }

    if rain_on {
        let c = w.rain_check;
        if image_bytes_match(base, size, c.rva, c.old) {
            RAIN_ON.store(true, Ordering::Relaxed);
            // `Q-0.6` falling-rain `Drops` strength stays aligned with explicit opt-in `LARP_RAIN_FIX=1|on|true|yes`.
            DROPS_ON.store(true, Ordering::Relaxed);
            tracing::info!(
                "weather: rain fix & Q-0.6 falling-rain Drops strength armed (bytes at title+{:#x}; explicit LARP_RAIN_FIX=1)",
                c.rva
            );
        } else {
            tracing::warn!("weather: rain fix off: the bytes at title+{:#x} are not the ones expected", c.rva);
        }
    }
    if !weather_on {
        if RAIN_ON.load(Ordering::Relaxed) {
            let f = w.update_dynamic;
            let hook = hook_update_dynamic as *const () as usize;
            // SAFETY: exact build image mapped at `base`, before any title thread starts;
            // `detour` verifies `f.entry` before patching.
            match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &ORIG_UPDATE_DYNAMIC) } {
                Ok(()) => {
                    let _ = AT.set(At { w, base });
                    tracing::info!("weather: rain fix alone (weather step at title+{:#x})", f.rva);
                }
                Err(e) => {
                    ORIG_UPDATE_DYNAMIC.store(0, Ordering::Release);
                    RAIN_ON.store(false, Ordering::Release);
                    tracing::warn!("weather: rain fix off: update_dynamic at title+{:#x} not detoured: {e}", f.rva);
                }
            }
        }
        return;
    }

    // All or nothing: the hooks call one another, so a half-placed set could call a missing one.
    let p = w.overtime_persist_patch;
    let entries = [
        w.clear_weather_persist,
        w.reset_weather_overrides,
        w.find_weather_in_season,
        w.handoff_to_dynamic,
        w.eval_offset_hours,
        w.get_prev_day_pattern,
        w.update_dynamic,
        w.update_overtime,
        w.weather_clock_save,
        w.weather_clock_load,
    ];
    if !image_bytes_match(base, size, p.rva, p.old) || !entries.iter().all(|f| image_bytes_match(base, size, f.rva, f.entry)) {
        RAIN_ON.store(false, Ordering::Release);
        tracing::warn!("weather: a site does not match; nothing placed");
        return;
    }

    let detours: [(&str, Function, usize, &AtomicUsize); 10] = [
        (
            "clear_weather_persist",
            w.clear_weather_persist,
            hook_clear_weather_persist as *const () as usize,
            &ORIG_CLEAR_WEATHER_PERSIST,
        ),
        (
            "reset_weather_overrides",
            w.reset_weather_overrides,
            hook_reset_weather_overrides as *const () as usize,
            &ORIG_RESET_WEATHER_OVERRIDES,
        ),
        (
            "find_weather_in_season",
            w.find_weather_in_season,
            hook_find_weather_in_season as *const () as usize,
            &ORIG_FIND_WEATHER_IN_SEASON,
        ),
        (
            "handoff_to_dynamic",
            w.handoff_to_dynamic,
            hook_handoff_to_dynamic as *const () as usize,
            &ORIG_HANDOFF_TO_DYNAMIC,
        ),
        (
            "eval_offset_hours",
            w.eval_offset_hours,
            hook_eval_offset_hours as *const () as usize,
            &ORIG_EVAL_OFFSET_HOURS,
        ),
        (
            "get_prev_day_pattern",
            w.get_prev_day_pattern,
            hook_get_prev_day_pattern as *const () as usize,
            &ORIG_GET_PREV_DAY_PATTERN,
        ),
        (
            "update_dynamic",
            w.update_dynamic,
            hook_update_dynamic as *const () as usize,
            &ORIG_UPDATE_DYNAMIC,
        ),
        (
            "update_overtime",
            w.update_overtime,
            hook_update_overtime as *const () as usize,
            &ORIG_UPDATE_OVERTIME,
        ),
        (
            "weather_clock_save",
            w.weather_clock_save,
            hook_weather_clock_save as *const () as usize,
            &ORIG_WEATHER_CLOCK_SAVE,
        ),
        (
            "weather_clock_load",
            w.weather_clock_load,
            hook_weather_clock_load as *const () as usize,
            &ORIG_WEATHER_CLOCK_LOAD,
        ),
    ];

    let expected = 1 + detours.len();
    match install_all_atomic(
        w,
        base,
        &detours,
        |addr, old, new| {
            // SAFETY: exact build image mapped at `base`, before any title thread starts.
            unsafe { larp_loader::patch(addr, old, new) }.map_err(|e| e.to_string())
        },
        |addr, entry, rip_rel, hook, orig| {
            // SAFETY: exact build image mapped at `base`, before any title thread starts.
            unsafe { larp_loader::detour(addr, entry, rip_rel, hook, orig) }.map_err(|e| e.to_string())
        },
        |addr, orig| {
            // SAFETY: `addr` was just patched by `install_all_atomic` inside the mapped image.
            unsafe { restore_code_bytes(addr, orig) }
        },
    ) {
        Ok(placed) if should_activate_weather_fix(true, detours.len(), detours.len()) => {
            let _ = AT.set(At { w, base });
            WEATHER_FIX_ON.store(true, Ordering::Release);
            tracing::info!("weather: dynamic weather & season fixes installed ({placed}/{expected} hooks)");
        }
        Ok(_) => {
            RAIN_ON.store(false, Ordering::Release);
        }
        Err(why) => {
            RAIN_ON.store(false, Ordering::Release);
            tracing::warn!("weather: {why}; leaving weather fix disabled");
        }
    }
}

#[inline]
fn should_activate_weather_fix(patch_ok: bool, detours_ok: usize, detours_total: usize) -> bool {
    patch_ok && detours_ok == detours_total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_defaults_off_and_respects_opt_in() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!rain_fix_enabled(None));
        assert!(!rain_fix_enabled(Some("")));
        assert!(!rain_fix_enabled(Some("0")));
        assert!(!rain_fix_enabled(Some("off")));
        assert!(!rain_fix_enabled(Some("false")));
        assert!(rain_fix_enabled(Some("1")));
        assert!(rain_fix_enabled(Some("on")));
        assert!(rain_fix_enabled(Some("true")));
        assert!(rain_fix_enabled(Some("YES")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("on")));
        assert!(parse_enabled(Some("true")));
        assert!(parse_enabled(Some("YES")));
    }

    #[test]
    fn clock_validation_and_fraction() {
        let valid = DateTime { weekday: 0, day: 15, month: 6, year: 2026, hour: 12, minute: 0, second: 0, ms: 0 };
        assert!(clock_is_valid(&valid));
        assert!((time_of_day_fraction(&valid) - 0.5).abs() < 1e-6);

        let invalid = DateTime { year: 1969, ..valid };
        assert!(!clock_is_valid(&invalid));
    }

    #[test]
    fn drops_restores_title_value_and_respects_external_writes() {
        let (own, half) = ((-1.0f32).to_bits(), 0.5f32.to_bits());
        let mut d = Drops::new();
        assert_eq!(d.step(own, None), None);
        assert_eq!(d.step(own, Some(0.5)), Some(half));
        assert_eq!(d.step(half, Some(0.5)), None);
        assert_eq!(d.step(half, Some(4.0)), Some(1.0f32.to_bits()));
        assert_eq!(d.kept(1.0f32.to_bits()), Some(own));
        assert_eq!(d.kept(half), None);
        assert_eq!(d.step(1.0f32.to_bits(), None), Some(own));
        // Title-owned non-negative value is left untouched.
        assert_eq!(d.step(half, Some(0.7)), None);
        assert_eq!(d.step(own, Some(f32::NAN)), None);
    }

    #[test]
    fn rain_fix_hashes_and_repairs() {
        assert_eq!(joaat("RAIN"), 0x54A6_9840);
        assert_eq!(joaat("heavyrain"), 0x7D71_0BF6);
        assert_eq!(joaat("shower"), 0xE726_79D5);
        assert_eq!(joaat("drizzle"), 0x995C_7F44);
        assert_eq!(joaat("thunderstorm"), 0x7C1C_4A13);
        assert_eq!(joaat("tropicalstorm"), 0x6515_D1FA);

        let mut t: Vec<TypeView> = (0..FIRST_CYCLE_TYPE)
            .map(|i| TypeView {
                kind: Some(0x1000 + i as u32),
                rain: Some(match i {
                    7 => 0.4,
                    8 => 0.6,
                    10 => 1.0,
                    11 => 0.8,
                    12 => 0.2,
                    _ => 0.0,
                }),
            })
            .collect();
        t.push(TypeView { kind: Some(joaat("rain")), rain: Some(0.0) }); // 17
        t.push(TypeView { kind: Some(joaat("clouds")), rain: Some(0.0) }); // 18
        t.push(TypeView { kind: Some(joaat("shower")), rain: Some(0.3) }); // 19
        t.push(TypeView { kind: Some(joaat("tropicalstorm")), rain: Some(0.0) }); // 20
        assert_eq!(rain_repairs(&t), RainPlan::Repairs(vec![(17, 8), (20, 11)]));
        t[8].rain = Some(0.0);
        assert_eq!(rain_repairs(&t), RainPlan::DonorDry(8));
        assert!(!plausible(0));
        assert!(plausible(0x1_4000_0000));
        assert!(!plausible(0x1_4000_0002));
    }

    #[test]
    fn weather_fix_activation_requires_all_detours_and_patch() {
        assert!(should_activate_weather_fix(true, 10, 10));
        assert!(!should_activate_weather_fix(false, 10, 10));
        assert!(!should_activate_weather_fix(true, 9, 10));
        assert!(!should_activate_weather_fix(true, 0, 10));
        assert!(!should_activate_weather_fix(false, 0, 10));
    }

    #[test]
    fn partial_install_rolls_back_patch_detours_and_trampolines() {
        let w = larp_game::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
            .and_then(|h| h.weather)
            .expect("1.0.2.1 weather hook table");
        let origs: [AtomicUsize; 10] = std::array::from_fn(|_| AtomicUsize::new(0));
        let detours = [
            ("clear_weather_persist", w.clear_weather_persist, 1, &origs[0]),
            ("reset_weather_overrides", w.reset_weather_overrides, 2, &origs[1]),
            ("find_weather_in_season", w.find_weather_in_season, 3, &origs[2]),
            ("handoff_to_dynamic", w.handoff_to_dynamic, 4, &origs[3]),
            ("eval_offset_hours", w.eval_offset_hours, 5, &origs[4]),
            ("get_prev_day_pattern", w.get_prev_day_pattern, 6, &origs[5]),
            ("update_dynamic", w.update_dynamic, 7, &origs[6]),
            ("update_overtime", w.update_overtime, 8, &origs[7]),
            ("weather_clock_save", w.weather_clock_save, 9, &origs[8]),
            ("weather_clock_load", w.weather_clock_load, 10, &origs[9]),
        ];
        let patched: std::cell::RefCell<std::collections::BTreeMap<usize, Vec<u8>>> =
            std::cell::RefCell::new(std::collections::BTreeMap::new());
        let mut calls = 0usize;
        let base = 0x1000_0000usize;
        let res = install_all_atomic(
            w,
            base,
            &detours,
            |addr, _old, new| {
                patched.borrow_mut().insert(addr, new.to_vec());
                Ok(())
            },
            |addr, entry, _rip, _hook, orig| {
                calls += 1;
                orig.store(0xCAFE_0000 + calls, Ordering::Release);
                if calls == 4 {
                    return Err("injected failure on handoff_to_dynamic".to_owned());
                }
                patched.borrow_mut().insert(addr, vec![0xE9; entry.len()]);
                Ok(())
            },
            |addr, orig_bytes| {
                patched.borrow_mut().insert(addr, orig_bytes.to_vec());
            },
        );
        assert!(res.is_err());
        assert!(AT.get().is_none());
        let patched = patched.borrow();
        assert_eq!(patched.get(&(base + w.overtime_persist_patch.rva)).map(Vec::as_slice), Some(w.overtime_persist_patch.old));
        assert_eq!(patched.get(&(base + w.clear_weather_persist.rva)).map(Vec::as_slice), Some(w.clear_weather_persist.entry));
        assert_eq!(patched.get(&(base + w.reset_weather_overrides.rva)).map(Vec::as_slice), Some(w.reset_weather_overrides.entry));
        assert_eq!(patched.get(&(base + w.find_weather_in_season.rva)).map(Vec::as_slice), Some(w.find_weather_in_season.entry));
        for orig in &origs {
            assert_eq!(orig.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn clean_room_base_shower_cloudless_detector() {
        let mut diag = BaseShowerDiag {
            name_hash: joaat("shower"),
            kind_hash: Some(joaat("shower")),
            preset_hash: Some(0x1234_5678),
            preset_rain: Some(0.25),
            preset_cloud: Some(0xABCD_0001),
            fields: [0; 8],
        };
        assert!(!detect_cloudless_shower_preset(&diag));
        diag.preset_cloud = Some(CLOUDLESS_PRESET_HASH);
        assert!(detect_cloudless_shower_preset(&diag));
        diag.preset_cloud = Some(0);
        diag.fields[3] = CLOUDLESS_PRESET_HASH;
        assert!(detect_cloudless_shower_preset(&diag));
        diag.preset_rain = Some(0.0);
        assert!(!detect_cloudless_shower_preset(&diag), "dry preset should not trigger");
    }

    #[test]
    fn watchdog_clock_baseline_and_midnight_wrap_use_option_sec_key() {
        let mut wd = WatchdogState::default();
        assert_eq!(wd.last_clock_sec_key, None);
        let start = Instant::now();
        let midnight = start + Duration::from_secs(2);
        let window_end = midnight + CLOCK_RUNNING_WINDOW;

        // First observation sets baseline cleanly without falsely marking clock running.
        assert!(!wd.observe_clock(86_399, start));
        assert!(!wd.observe_clock(86_399, start + Duration::from_secs(1)));
        // Midnight wrap (86_399 -> 0) counts as forward clock motion.
        assert!(wd.observe_clock(0, midnight));
        assert!(wd.observe_clock(0, window_end - Duration::from_millis(1)));
        assert!(!wd.observe_clock(0, window_end));
        // Subsequent advance refreshes the running window.
        assert!(wd.observe_clock(1, window_end + Duration::from_secs(1)));
    }
}
