// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `121-cointosser` (`Hustler v2.1`,
// `crates/hustler-pc/src/engine/jobs.rs`, GPL-3.0-or-later).
//! Opt-in `>= 12 LP` worker pool spin-look (`LARP_PC_JOB_LOOK=<us>x<workers>`,
//! default OFF pending ETW `infgpu` `A-B-A-B` vs `LARP_JOB_FUTEX=1`).
//!
//! When a worker in a multi-worker pool (`count > 1`) receives no job from
//! `+0x04D9_D9F0`, it briefly polls its own pool and `pool.second` while
//! remaining marked awake (`awake == 1`), avoiding the OS sleep + wake
//! round-trip for jobs arriving within `<us>` microseconds.
//!
//! **Hardware gate:** Hard-refused with an `INFO` log on `< 12 LP` CPUs where
//! spinning caused a `+0.82 ms/f` regression.
//!
//! **`LARP_JOB_FUTEX` safety:** `hooks::install_sysdep_futex` (default ON, runs
//! after `jobpool::install`) detours `0x04DA_4240` (`WakeWorkers`, enclosing
//! `WAKES`) and patches `0x0221_C3B9` (enclosing `SLEEPS`) to `WaitOnAddress`.
//! When `LARP_JOB_FUTEX` is NOT explicitly disabled (`0|false|off|no`), this
//! module patches **only** `ASKS` (`0x0221_C25C`), avoiding a mixed
//! `WaitForSingleObject`/`WakeByAddressSingle` deadlock. When `LARP_JOB_FUTEX=0`,
//! all three call sites (`ASKS`, `SLEEPS`, `WAKES`) are patched cleanly.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{_mm_pause, _rdtsc};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// Minimum logical processors required to allow `LARP_PC_JOB_LOOK`.
pub const MIN_USABLE_LPS: usize = 12;

/// Default maximum concurrent spinners when `<workers>` is omitted (`<us>`).
pub const ALL_SPINNERS: u32 = 64;
const MAX_LOOK_US: u32 = 1000;
const STAGE0_LOG_INTERVAL_SECS: u64 = 5;
const STAGE0_CHECK_MASK: u64 = 0x0FFF;

/// Verified retail `1.0.2.1` `game_scarlett_master.exe` call site (`E8 rel32`).
#[derive(Clone, Copy, Debug)]
struct Call {
    at: usize,
    is: [u8; 5],
    to: usize,
}

/// Worker asks its pool for a job (`0x0221_C25C` -> `0x04D9_D9F0`).
const ASKS: Call = Call {
    at: 0x0221_C25C,
    is: [0xE8, 0x8F, 0x17, 0xB8, 0x02],
    to: 0x04D9_D9F0,
};
/// Worker sleeps on its OS event (`0x0221_C3BD` -> `0x0017_84D0`).
const SLEEPS: Call = Call {
    at: 0x0221_C3BD,
    is: [0xE8, 0x0E, 0xC1, 0xF5, 0xFD],
    to: 0x0017_84D0,
};
/// Pool wakes one of its sleeping workers (`0x04DA_42B1` -> `0x0000_5930`).
const WAKES: Call = Call {
    at: 0x04DA_42B1,
    is: [0xE8, 0x7A, 0x16, 0x26, 0xFB],
    to: 0x0000_5930,
};

static TAKE: AtomicUsize = AtomicUsize::new(0);
static SLEEP: AtomicUsize = AtomicUsize::new(0);
static WAKE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static FULL_HOOKS: AtomicBool = AtomicBool::new(false);

type Take = unsafe extern "system" fn(*const Pool) -> usize;

/// Retail `1.0.2.1` worker pool struct (`0x40` bytes, `0x071B_FD00`).
#[repr(C)]
struct Pool {
    _workers: usize,
    queues: *const Queue,
    _number: u32,
    count: u32,
    last: i32,
    _left: AtomicU32,
    runs: AtomicU32,
    _4: u32,
    _helped_by: *const Pool,
    second: *const Pool,
    _8: usize,
}
const _: () = assert!(size_of::<Pool>() == 0x40);

/// Retail `1.0.2.1` worker job ring queue (`0x6008` bytes).
#[repr(C)]
struct Queue {
    put: AtomicU32,
    taken: AtomicU32,
    _places: [AtomicU32; 0x1800],
}
const _: () = assert!(size_of::<Queue>() == 0x6008);

impl Pool {
    fn queues(&self) -> &[Queue] {
        if self.queues.is_null() || self.last < 0 {
            return &[];
        }
        // SAFETY: initialized by the title alongside the pool and kept alive.
        unsafe { std::slice::from_raw_parts(self.queues, self.last as usize + 1) }
    }

    #[inline]
    fn has_some(&self) -> bool {
        self.queues()
            .iter()
            .any(|q| q.put.load(Relaxed) != q.taken.load(Relaxed))
    }
}

/// Parsed spin-look configuration (`LARP_PC_JOB_LOOK=<us>[x<workers>]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look {
    pub micros: u32,
    pub at_once: u32,
}

/// Snapshot of Stage 0 `job_look_*` counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JobLookStats {
    pub on: bool,
    pub us: u32,
    pub max_spinners: u32,
    pub spins: u64,
    pub hits: u64,
    pub sleeps_saved: u64,
    pub wakes_saved: u64,
    pub slept: u64,
    pub woke: u64,
    pub full_hooks: bool,
}

/// Parses `LARP_PC_JOB_LOOK`.
///
/// - `None` / `""` / `"0"` / `"off"` / `"false"` / `"no"` -> `Ok(None)` (OFF).
/// - `"<us>"` (`1..=1000`) -> `Ok(Some(Look { micros, at_once: ALL_SPINNERS }))`.
/// - `"<us>x<workers>"` (`0..=1000`, `workers >= 1`) -> `Ok(Some(...))`, with `0xN` -> `Ok(None)`.
pub fn parse_look(raw: Option<&str>) -> Result<Option<Look>, String> {
    let Some(text) = raw.map(str::trim) else {
        return Ok(None);
    };
    if matches!(
        text.to_ascii_lowercase().as_str(),
        "" | "0" | "off" | "false" | "no"
    ) {
        return Ok(None);
    }
    let (us_str, workers_opt) = text
        .split_once('x')
        .or_else(|| text.split_once('X'))
        .map_or((text, None), |(m, n)| (m.trim(), Some(n.trim())));
    let micros: u32 = us_str
        .parse()
        .ok()
        .filter(|&m| m <= MAX_LOOK_US)
        .ok_or_else(|| format!("LARP_PC_JOB_LOOK={text}: expected <0..={MAX_LOOK_US}>[x<workers>]"))?;
    let at_once = match workers_opt {
        None => ALL_SPINNERS,
        Some(n) => n
            .parse::<u32>()
            .ok()
            .filter(|&w| w >= 1)
            .ok_or_else(|| format!("LARP_PC_JOB_LOOK={text}: worker cap must be >= 1"))?,
    };
    if micros == 0 {
        return Ok(None);
    }
    Ok(Some(Look { micros, at_once }))
}

/// Hard hardware gate: `LARP_PC_JOB_LOOK` is strictly refused on `< 12 LP` CPUs.
pub fn gate_for_lps(look: Option<Look>, usable_lps: usize) -> Result<Option<Look>, String> {
    let Some(look) = look else {
        return Ok(None);
    };
    if usable_lps < MIN_USABLE_LPS {
        return Err(format!(
            "refused on {usable_lps} LP (< {MIN_USABLE_LPS} LP minimum; +0.82 ms/f regression on 8-LP CPUs)"
        ));
    }
    Ok(Some(look))
}

fn job_futex_explicitly_off(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

#[derive(Clone, Copy)]
enum What {
    Spins = 0,
    Hits = 1,
    SleepsSaved = 2,
    WakesSaved = 3,
    Slept = 4,
    Woke = 5,
}
const WHATS: usize = 6;

/// Cache-line-isolated per-thread counters to prevent cross-core false sharing.
#[repr(align(128))]
#[derive(Default)]
struct Counts([AtomicU64; WHATS]);

impl Counts {
    #[inline]
    fn add(&self, what: What, n: u64) {
        let slot = &self.0[what as usize];
        slot.store(slot.load(Relaxed).wrapping_add(n), Relaxed);
    }
}

static COUNTS: Mutex<Vec<&'static Counts>> = Mutex::new(Vec::new());
thread_local! {
    static MINE: &'static Counts = {
        let mine: &'static Counts = Box::leak(Box::default());
        COUNTS.lock().unwrap_or_else(PoisonError::into_inner).push(mine);
        mine
    };
}

/// Isolated line for the active spinner count written by all worker threads.
#[repr(align(128))]
struct Alone(AtomicU32);

struct State {
    look: Look,
    ticks_per_us: u64,
    started: Instant,
    last_log_secs: AtomicU64,
    looking: Alone,
}

static STATE: OnceLock<State> = OnceLock::new();

#[inline]
fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: baseline x86-64 RDTSC.
    unsafe {
        _rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

#[inline]
fn pause_hint() {
    #[cfg(target_arch = "x86_64")]
    _mm_pause();
    #[cfg(not(target_arch = "x86_64"))]
    std::hint::spin_loop();
}

impl State {
    fn new(look: Look) -> Self {
        let started = Instant::now();
        let t0 = ticks();
        while started.elapsed() < Duration::from_millis(2) {
            std::hint::spin_loop();
        }
        let elapsed_us = (started.elapsed().as_secs_f64() * 1e6).max(1.0);
        let ticks_per_us = ((ticks().saturating_sub(t0) as f64) / elapsed_us).max(1.0) as u64;
        Self {
            look,
            ticks_per_us,
            started,
            last_log_secs: AtomicU64::new(0),
            looking: Alone(AtomicU32::new(0)),
        }
    }

    #[inline]
    fn maybe_log(&self, sample_counter: u64) {
        if (sample_counter & STAGE0_CHECK_MASK) != 0 {
            return;
        }
        let now_s = self.started.elapsed().as_secs();
        let prev = self.last_log_secs.load(Relaxed);
        if now_s >= prev.saturating_add(STAGE0_LOG_INTERVAL_SECS)
            && self
                .last_log_secs
                .compare_exchange(prev, now_s, Relaxed, Relaxed)
                .is_ok()
        {
            log_stage0_stats("periodic");
        }
    }
}

/// Returns a snapshot of all Stage 0 `job_look_*` counters.
pub fn stage0_stats() -> JobLookStats {
    let Some(state) = STATE.get() else {
        return JobLookStats::default();
    };
    let counts = COUNTS.lock().unwrap_or_else(PoisonError::into_inner);
    let sum = |w: What| counts.iter().map(|c| c.0[w as usize].load(Relaxed)).sum::<u64>();
    JobLookStats {
        on: INSTALLED.load(Relaxed),
        us: state.look.micros,
        max_spinners: state.look.at_once,
        spins: sum(What::Spins),
        hits: sum(What::Hits),
        sleeps_saved: sum(What::SleepsSaved),
        wakes_saved: sum(What::WakesSaved),
        slept: sum(What::Slept),
        woke: sum(What::Woke),
        full_hooks: FULL_HOOKS.load(Relaxed),
    }
}

/// Emits the Stage 0 telemetry line for `LARP_PC_JOB_LOOK`.
pub fn log_stage0_stats(context: &str) {
    let s = stage0_stats();
    tracing::info!(
        context,
        job_look_on = s.on,
        job_look_us = s.us,
        job_look_max_spinners = s.max_spinners,
        job_look_spins = s.spins,
        job_look_hits = s.hits,
        job_look_sleeps_saved = s.sleeps_saved,
        job_look_wakes_saved = s.wakes_saved,
        job_look_slept = s.slept,
        job_look_woke = s.woke,
        job_look_full_hooks = s.full_hooks,
        "job_look stage0"
    );
}

unsafe extern "system" fn next(pool: *const Pool) -> usize {
    // SAFETY: original `+0x04D9_D9F0` target saved before patching.
    let take = unsafe { std::mem::transmute::<usize, Take>(TAKE.load(Relaxed)) };
    // SAFETY: engine passes a valid `Pool*`.
    let job = unsafe { take(pool) };
    if job != 0 || pool.is_null() {
        return job;
    }
    let Some(state) = STATE.get() else {
        return 0;
    };
    // SAFETY: checked non-null above.
    let pool_ref = unsafe { &*pool };
    if pool_ref.count <= 1 {
        return 0;
    }
    // SAFETY: `take` is `+0x04D9_D9F0`, `pool_ref` is valid for the duration of this call.
    MINE.with(|mine| unsafe {
        let mut spins_seen = 0u64;
        let found = look_on(state, state.look, pool_ref, take, |what, n| {
            mine.add(what, n);
            if matches!(what, What::Spins) {
                spins_seen = mine.0[What::Spins as usize].load(Relaxed);
            }
        });
        state.maybe_log(spins_seen);
        found
    })
}

/// Polls `pool` and `pool.second` for up to `look.micros` while keeping at most
/// `look.at_once` workers spinning concurrently.
///
/// # Safety
/// `take` pops a job from a valid `Pool*`.
unsafe fn look_on(
    state: &State,
    look: Look,
    pool: &Pool,
    take: Take,
    mut count: impl FnMut(What, u64),
) -> usize {
    const PAUSES: u32 = 8;
    if look.micros == 0 || look.at_once == 0 {
        return 0;
    }
    let mut found = 0;
    if state.looking.0.fetch_add(1, Relaxed) < look.at_once {
        count(What::Spins, 1);
        // SAFETY: `pool.second` is either null or points at the sibling pool.
        let second = unsafe { pool.second.as_ref() };
        let begun = ticks();
        let budget = u64::from(look.micros).saturating_mul(state.ticks_per_us);
        loop {
            for from in [Some(pool), second].into_iter().flatten() {
                if from.has_some() {
                    // SAFETY: caller contract.
                    found = unsafe { take(from) };
                    if found != 0 {
                        break;
                    }
                }
            }
            if found != 0
                || ticks().saturating_sub(begun) >= budget
                || pool.runs.load(Relaxed) == 0
            {
                break;
            }
            for _ in 0..PAUSES {
                pause_hint();
            }
        }
        if found != 0 {
            count(What::Hits, 1);
            count(What::SleepsSaved, 1);
            count(What::WakesSaved, 1);
        }
    }
    state.looking.0.fetch_sub(1, Relaxed);
    found
}

unsafe extern "system" fn sleep(event: usize) -> u32 {
    // SAFETY: original `+0x0017_84D0` saved before patching.
    let orig =
        unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> u32>(SLEEP.load(Relaxed)) };
    let answer = unsafe { orig(event) };
    MINE.with(|mine| mine.add(What::Slept, 1));
    answer
}

unsafe extern "system" fn wake(event: usize) -> i32 {
    // SAFETY: original `+0x0000_5930` saved before patching.
    let orig =
        unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> i32>(WAKE.load(Relaxed)) };
    let answer = unsafe { orig(event) };
    MINE.with(|mine| mine.add(What::Woke, 1));
    answer
}

/// Installs opt-in `LARP_PC_JOB_LOOK=<us>x<workers>` when `usable_lps >= 12`.
/// Safe no-op (with Stage 0 `INFO` line) when unset, disabled, invalid, or `< 12 LP`.
pub fn install(blake3_hex: &str, base: usize, usable_lps: usize) {
    let raw = std::env::var("LARP_PC_JOB_LOOK").ok();
    let parsed = match parse_look(raw.as_deref()) {
        Ok(parsed) => parsed,
        Err(why) => {
            tracing::warn!(
                job_look_on = false,
                job_look_us = 0,
                job_look_max_spinners = 0,
                "job_look: {why}; leaving disabled"
            );
            return;
        }
    };
    let look = match gate_for_lps(parsed, usable_lps) {
        Ok(Some(look)) => look,
        Ok(None) => {
            tracing::debug!(
                job_look_on = false,
                job_look_us = 0,
                job_look_max_spinners = 0,
                usable_lps,
                "job_look: disabled (default OFF)"
            );
            return;
        }
        Err(why) => {
            tracing::info!(
                job_look_on = false,
                job_look_us = 0,
                job_look_max_spinners = 0,
                usable_lps,
                "job_look: {why}"
            );
            return;
        }
    };
    if larp_game::hooks::hooks(blake3_hex).and_then(|h| h.job_pool).is_none() {
        tracing::warn!(
            job_look_on = false,
            job_look_us = 0,
            job_look_max_spinners = 0,
            "job_look: unsupported build; leaving disabled"
        );
        return;
    }

    let full_hooks = job_futex_explicitly_off(std::env::var("LARP_JOB_FUTEX").ok().as_deref());
    let _ = STATE.set(State::new(look));
    TAKE.store(base + ASKS.to, Release);
    // SAFETY: exact retail 1.0.2.1 5-byte `call rel32` verified by `call_site` before title runs.
    if let Err(e) =
        unsafe { larp_loader::call_site(base + ASKS.at, &ASKS.is, next as *const () as usize) }
    {
        tracing::warn!(
            job_look_on = false,
            job_look_us = 0,
            job_look_max_spinners = 0,
            "job_look: ASKS hook at title+{:#x} failed: {e}",
            ASKS.at
        );
        return;
    }
    if full_hooks {
        let mut ok = true;
        for (call, ours, orig_slot, label) in [
            (&SLEEPS, sleep as *const () as usize, &SLEEP, "SLEEPS"),
            (&WAKES, wake as *const () as usize, &WAKE, "WAKES"),
        ] {
            orig_slot.store(base + call.to, Release);
            // SAFETY: `LARP_JOB_FUTEX=0`, so `0x0221_C3B9` and `0x04DA_4240` are untouched.
            if let Err(e) = unsafe { larp_loader::call_site(base + call.at, &call.is, ours) } {
                tracing::warn!("job_look: {label} hook at title+{:#x} failed: {e}", call.at);
                ok = false;
            }
        }
        FULL_HOOKS.store(ok, Relaxed);
    } else {
        tracing::info!(
            "job_look: LARP_JOB_FUTEX active; patched ASKS only (skipped SLEEPS/WAKES to avoid WaitOnAddress mismatch)"
        );
    }
    INSTALLED.store(true, Release);
    log_stage0_stats("install");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retail_call_targets_match_rel32_encoding() {
        for call in [ASKS, SLEEPS, WAKES] {
            let disp = i32::from_le_bytes(call.is[1..].try_into().unwrap());
            assert_eq!(call.is[0], 0xE8);
            assert_eq!((call.at + 5).wrapping_add_signed(disp as isize), call.to);
        }
    }

    #[test]
    fn parse_look_accepts_expected_forms_and_rejects_invalid() {
        assert_eq!(parse_look(None), Ok(None));
        assert_eq!(parse_look(Some("")), Ok(None));
        assert_eq!(parse_look(Some("0")), Ok(None));
        assert_eq!(parse_look(Some("off")), Ok(None));
        assert_eq!(parse_look(Some("0x4")), Ok(None));
        assert_eq!(
            parse_look(Some("30")),
            Ok(Some(Look { micros: 30, at_once: ALL_SPINNERS }))
        );
        assert_eq!(
            parse_look(Some(" 30x4 ")),
            Ok(Some(Look { micros: 30, at_once: 4 }))
        );
        assert_eq!(
            parse_look(Some("45X8")),
            Ok(Some(Look { micros: 45, at_once: 8 }))
        );
        for bad in ["30x0", "30x", "x4", "1001", "abc", "-5", "30x4,10"] {
            assert!(parse_look(Some(bad)).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn gate_hard_refuses_below_12_lps() {
        let cfg = Some(Look { micros: 30, at_once: 4 });
        assert_eq!(gate_for_lps(None, 8), Ok(None));
        for lps in [1, 4, 6, 8, 10, 11] {
            assert!(gate_for_lps(cfg, lps).is_err(), "must refuse on {lps} LP");
        }
        for lps in [12, 16, 24, 32] {
            assert_eq!(gate_for_lps(cfg, lps), Ok(cfg), "must allow on {lps} LP");
        }
    }

    #[test]
    fn job_futex_off_detection() {
        assert!(!job_futex_explicitly_off(None));
        assert!(!job_futex_explicitly_off(Some("1")));
        assert!(job_futex_explicitly_off(Some("0")));
        assert!(job_futex_explicitly_off(Some("off")));
        assert!(job_futex_explicitly_off(Some("FALSE")));
    }

    fn make_pools(counts: [u32; 2]) -> &'static mut [Pool; 2] {
        let queues = || -> &'static [Queue] {
            Vec::leak(
                (0..4)
                    .map(|_| Queue {
                        put: AtomicU32::new(0),
                        taken: AtomicU32::new(0),
                        _places: [const { AtomicU32::new(0) }; 0x1800],
                    })
                    .collect(),
            )
        };
        let all: &'static mut [Pool; 2] = Box::leak(Box::new(counts.map(|count| Pool {
            _workers: 0,
            queues: queues().as_ptr(),
            _number: 0,
            count,
            last: 3,
            _left: AtomicU32::new(0),
            runs: AtomicU32::new(1),
            _4: 0,
            _helped_by: std::ptr::null(),
            second: std::ptr::null(),
            _8: 0,
        })));
        let p0 = &raw const all[0];
        all[0].second = &raw const all[1];
        all[1].second = p0;
        all
    }

    unsafe extern "system" fn fake_take(pool: *const Pool) -> usize {
        // SAFETY: test pool layout.
        for (idx, q) in unsafe { &*pool }.queues().iter().enumerate().rev() {
            if let Ok(before) =
                q.taken
                    .fetch_update(AcqRel, Acquire, |t| (t != q.put.load(Acquire)).then(|| t + 1))
            {
                return (idx + 1) * 100 + before as usize;
            }
        }
        0
    }

    #[test]
    fn look_on_finds_job_and_respects_spinner_cap() {
        let state = State::new(Look { micros: 50_000, at_once: 2 });
        let pools = make_pools([8, 5]);
        pools[1].queues()[2].put.store(1, Release);
        let mut stats = [0u64; WHATS];
        let job = unsafe {
            look_on(&state, state.look, &pools[0], fake_take, |w, n| stats[w as usize] += n)
        };
        assert_eq!(job, 300);
        assert_eq!(stats[What::Spins as usize], 1);
        assert_eq!(stats[What::Hits as usize], 1);
        assert_eq!(stats[What::SleepsSaved as usize], 1);
        assert_eq!(stats[What::WakesSaved as usize], 1);
        assert_eq!(state.looking.0.load(Relaxed), 0);

        pools[0].queues()[1].put.store(1, Release);
        state.looking.0.store(2, Relaxed);
        let mut capped = [0u64; WHATS];
        let skipped = unsafe {
            look_on(&state, state.look, &pools[0], fake_take, |w, n| capped[w as usize] += n)
        };
        assert_eq!(skipped, 0);
        assert_eq!(capped[What::Spins as usize], 0);
        assert_eq!(state.looking.0.load(Relaxed), 2);
    }
}
