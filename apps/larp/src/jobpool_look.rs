// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `121-cointosser` (`Hustler v2.1`, `crates/hustler-pc/src/engine/jobs.rs`,
// GPL-3.0-or-later) and `47-clancy-larp` (`032c9cd1`, `apps/clancy/src/queue_put.rs`,
// GPL-3.0-or-later).
//! Selectable RAGE job-wait mode (`LARP_JOB_WAIT_MODE=futex|spinlook|waitonaddress`,
//! default `futex` pending 3-way unconfounded `ETW infgpu` `A-B-A-B`):
//!
//! - `futex` (default): leaves `hooks::install_sysdep_futex` active with zero
//!   extra hooks.
//! - `spinlook` (`>= 12 LP` ONLY; hard-refused on `< 12 LP` with
//!   `jobpool_spinlook_refused_low_lp=1` to cure the `119-tempo` `+0.82 ms/f`
//!   8-LP regression): enables `LARP_PC_JOB_LOOK=<us>x<workers>` (defaults to
//!   `30x4` when `LARP_JOB_WAIT_MODE=spinlook` and `LARP_PC_JOB_LOOK` is unset).
//!   When `LARP_JOB_FUTEX` is active, patches **only** `ASKS` to avoid a mixed
//!   `WaitForSingleObject`/`WakeByAddressSingle` deadlock.
//! - `waitonaddress`: verifies all four retail `1.0.2.1` RAGE queue-put
//!   symbols (`[rsi+14h]` turn counter) and all five spinlock symbols in
//!   `larp-titledb` before installing a `call_stub` at `RageQueuePutWait`
//!   (`spin -> yield -> WaitOnAddress`/`WakeByAddressAll` via striped `Beds`).
//!   Completely disjoint from `hooks::install_sysdep_futex` (`0x0221_C3B9` /
//!   `0x04DA_4240`).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{_mm_pause, _rdtsc};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use std::ffi::c_void;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use std::sync::atomic::AtomicU16;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use larp_loader::larp_titledb::{PrologueByte, SymbolEntry, SymbolId, TitleDb};

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const c_void,
        compare_address: *const c_void,
        address_size: usize,
        dw_milliseconds: u32,
    ) -> i32;
    fn WakeByAddressAll(address: *const c_void);
}

/// Minimum logical processors required to allow `LARP_PC_JOB_LOOK` / `spinlook`.
pub const MIN_USABLE_LPS: usize = 12;

/// Default maximum concurrent spinners when `<workers>` is omitted (`<us>`).
pub const ALL_SPINNERS: u32 = 64;
/// Default spin-look budget when `LARP_JOB_WAIT_MODE=spinlook` and `LARP_PC_JOB_LOOK` is unset.
pub const DEFAULT_SPINLOOK: Look = Look { micros: 30, at_once: 4 };
const MAX_LOOK_US: u32 = 1000;
const STAGE0_LOG_INTERVAL_SECS: u64 = 5;
const STAGE0_CHECK_MASK: u64 = 0x0FFF;
const QUEUE_PUT_SPINS: u32 = 64;
const QUEUE_PUT_YIELDS: u32 = 16;
const QUEUE_PUT_BED_MS: u32 = 2;

/// 3-way selectable job wait mode (`LARP_JOB_WAIT_MODE=futex|spinlook|waitonaddress`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobWaitMode {
    Futex = 0,
    SpinLook = 1,
    WaitOnAddress = 2,
}

impl JobWaitMode {
    /// Canonical lowercase label emitted in Stage 0 `jobpool_wait_mode=` logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Futex => "futex",
            Self::SpinLook => "spinlook",
            Self::WaitOnAddress => "waitonaddress",
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::SpinLook,
            2 => Self::WaitOnAddress,
            _ => Self::Futex,
        }
    }
}

/// Parses `LARP_JOB_WAIT_MODE`, falling back to `LARP_PC_JOB_LOOK` auto-selection
/// when `LARP_JOB_WAIT_MODE` is unset or empty.
pub fn parse_wait_mode(
    wait_mode_raw: Option<&str>,
    job_look_raw: Option<&str>,
) -> Result<JobWaitMode, String> {
    if let Some(raw) = wait_mode_raw.map(str::trim).filter(|s| !s.is_empty()) {
        return match raw.to_ascii_lowercase().as_str() {
            "futex" => Ok(JobWaitMode::Futex),
            "spinlook" | "spin_look" | "spin-look" | "look" => Ok(JobWaitMode::SpinLook),
            "waitonaddress" | "wait_on_address" | "wait-on-address" | "woa" | "queue_put" => {
                Ok(JobWaitMode::WaitOnAddress)
            }
            other => Err(format!(
                "LARP_JOB_WAIT_MODE={other}: expected futex|spinlook|waitonaddress"
            )),
        };
    }
    if matches!(parse_look(job_look_raw), Ok(Some(_))) {
        return Ok(JobWaitMode::SpinLook);
    }
    Ok(JobWaitMode::Futex)
}

/// Enforces the hard `< 12 LP` refusal on `SpinLook`, returning
/// `(effective_mode, spinlook_refused_low_lp)`.
pub const fn resolve_effective_wait_mode(
    requested: JobWaitMode,
    usable_lps: usize,
) -> (JobWaitMode, bool) {
    if matches!(requested, JobWaitMode::SpinLook) && usable_lps < MIN_USABLE_LPS {
        (JobWaitMode::Futex, true)
    } else {
        (requested, false)
    }
}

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
static WAIT_MODE_ACTIVE: AtomicU8 = AtomicU8::new(JobWaitMode::Futex as u8);
static WOA_WAKES: AtomicU64 = AtomicU64::new(0);
static SPINLOOK_REFUSED_LOW_LP: AtomicU64 = AtomicU64::new(0);

/// Returns the active [`JobWaitMode`] resolved during [`install`].
pub fn active_wait_mode() -> JobWaitMode {
    JobWaitMode::from_u8(WAIT_MODE_ACTIVE.load(Relaxed))
}

/// Returns total `WakeByAddressAll` calls issued by the queue-put `WaitOnAddress` hook.
pub fn waitonaddress_wakes() -> u64 {
    WOA_WAKES.load(Relaxed)
}

/// Returns `1` if `spinlook` / `LARP_PC_JOB_LOOK` was hard-refused due to `< 12 LP`.
pub fn spinlook_refused_low_lp() -> u64 {
    SPINLOOK_REFUSED_LOW_LP.load(Relaxed)
}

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

/// Snapshot of Stage 0 `job_look_*` and `jobpool_*` wait-mode counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JobLookStats {
    pub wait_mode: &'static str,
    pub waitonaddress_wakes: u64,
    pub spinlook_refused_low_lp: u64,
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

/// Returns a snapshot of all Stage 0 `job_look_*` and `jobpool_*` counters.
pub fn stage0_stats() -> JobLookStats {
    let wait_mode = active_wait_mode().as_str();
    let waitonaddress_wakes = waitonaddress_wakes();
    let spinlook_refused_low_lp = spinlook_refused_low_lp();
    let Some(state) = STATE.get() else {
        return JobLookStats {
            wait_mode,
            waitonaddress_wakes,
            spinlook_refused_low_lp,
            ..JobLookStats::default()
        };
    };
    let counts = COUNTS.lock().unwrap_or_else(PoisonError::into_inner);
    let sum = |w: What| counts.iter().map(|c| c.0[w as usize].load(Relaxed)).sum::<u64>();
    JobLookStats {
        wait_mode,
        waitonaddress_wakes,
        spinlook_refused_low_lp,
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

/// Emits the Stage 0 telemetry line for `LARP_JOB_WAIT_MODE` / `LARP_PC_JOB_LOOK`.
pub fn log_stage0_stats(context: &str) {
    let s = stage0_stats();
    tracing::info!(
        context,
        jobpool_wait_mode = s.wait_mode,
        jobpool_waitonaddress_wakes = s.waitonaddress_wakes,
        jobpool_spinlook_refused_low_lp = s.spinlook_refused_low_lp,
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

#[repr(align(64))]
struct Bed {
    call: AtomicU32,
    in_it: AtomicU32,
}

struct Beds([Bed; 256]);

static BEDS: Beds =
    Beds([const { Bed { call: AtomicU32::new(0), in_it: AtomicU32::new(0) } }; 256]);

impl Beds {
    #[inline]
    fn slot_index(&self, counter: usize, place: u16) -> usize {
        let queue = (counter >> 4) ^ (counter >> 12);
        queue.wrapping_add(usize::from(place)) % self.0.len()
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    fn sleep(&self, counter: &AtomicU16, mine: u16, most_ms: u32) {
        let bed = &self.0[self.slot_index(counter.as_ptr() as usize, mine)];
        bed.in_it.fetch_add(1, SeqCst);
        let call = bed.call.load(SeqCst);
        if counter.load(SeqCst) != mine {
            // SAFETY: `bed.call` is a static aligned `AtomicU32`; `call` is live on stack.
            unsafe {
                let _ = WaitOnAddress(
                    bed.call.as_ptr().cast(),
                    (&raw const call).cast(),
                    size_of::<u32>(),
                    most_ms,
                );
            }
        }
        bed.in_it.fetch_sub(1, SeqCst);
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    fn wake(&self, counter: &AtomicU16, place: u16) {
        let bed = &self.0[self.slot_index(counter.as_ptr() as usize, place)];
        if bed.in_it.load(SeqCst) != 0 {
            bed.call.fetch_add(1, SeqCst);
            // SAFETY: `bed.call` lives in the static `BEDS` table for the whole process.
            unsafe { WakeByAddressAll(bed.call.as_ptr().cast()) };
            WOA_WAKES.fetch_add(1, Relaxed);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueuePutPause {
    Spin,
    Yield,
    Sleep,
}

#[inline]
const fn queue_put_pause_for(turn: u32) -> QueuePutPause {
    if turn < QUEUE_PUT_SPINS {
        QueuePutPause::Spin
    } else if turn < QUEUE_PUT_SPINS + QUEUE_PUT_YIELDS {
        QueuePutPause::Yield
    } else {
        QueuePutPause::Sleep
    }
}

fn queue_put_in_turn(mut open: impl FnMut() -> bool, mut pause: impl FnMut(QueuePutPause)) -> u32 {
    let mut turn = 0u32;
    while !open() {
        pause(queue_put_pause_for(turn));
        turn = turn.saturating_add(1);
    }
    turn
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
extern "system" fn queue_put_open_in_turn(counter: usize, mine: u32, next: u32) {
    // SAFETY: title queue's aligned 16-bit sequence counter at `[rsi + 0x14]`.
    let counter = unsafe { &*(counter as *const AtomicU16) };
    let (mine, next) = (mine as u16, next as u16);
    let _turns = queue_put_in_turn(
        || counter.compare_exchange(mine, next, SeqCst, SeqCst).is_ok(),
        |p| match p {
            QueuePutPause::Spin => pause_hint(),
            QueuePutPause::Yield => std::thread::yield_now(),
            QueuePutPause::Sleep => BEDS.sleep(counter, mine, QUEUE_PUT_BED_MS),
        },
    );
    BEDS.wake(counter, next);
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn queue_put_wait_stub(entry: usize) -> Vec<u8> {
    let mut s = Vec::with_capacity(34);
    s.extend_from_slice(&[
        0x44, 0x0F, 0xB7, 0xC2, // movzx r8d, dx
        0x0F, 0xB7, 0xD7, // movzx edx, di
        0x48, 0x8D, 0x4E, 0x14, // lea rcx, [rsi+14h]
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 28h (32B shadow + 16B align)
        0x48, 0xB8, // mov rax, imm64
    ]);
    s.extend_from_slice(&(entry as u64).to_le_bytes());
    s.extend_from_slice(&[
        0xFF, 0xD0, // call rax
        0x48, 0x83, 0xC4, 0x28, // add rsp, 28h
        0x89, 0xF8, // mov eax, edi
        0xC3, // ret
    ]);
    s
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn extract_exact_bytes(mask: &[PrologueByte]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(mask.len());
    for &item in mask {
        match item {
            PrologueByte::Exact(b) => out.push(b),
            PrologueByte::Wildcard | PrologueByte::TlsMovGs => return None,
        }
    }
    Some(out)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn pe_image_size(base: usize) -> Option<usize> {
    if base == 0 {
        return None;
    }
    // SAFETY: `base` is the mapped title PE image header verified before title threads start.
    unsafe {
        let dos = base as *const u8;
        if dos.cast::<u16>().read_unaligned() != 0x5A4D {
            return None;
        }
        let e_lfanew = dos.add(0x3C).cast::<u32>().read_unaligned() as usize;
        if e_lfanew == 0 || e_lfanew > 0x1000 {
            return None;
        }
        let nt = dos.add(e_lfanew);
        if nt.cast::<u32>().read_unaligned() != 0x0000_4550 {
            return None;
        }
        let size = nt.add(0x50).cast::<u32>().read_unaligned() as usize;
        (size > 0x1000).then_some(size)
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn verify_titledb_entry(
    db: &TitleDb,
    base: usize,
    image_size: usize,
    id: SymbolId,
) -> Result<&'static SymbolEntry, String> {
    let entry = db
        .get(id)
        .ok_or_else(|| format!("TitleDb missing {id:?}"))?;
    let end = (entry.rva as usize).saturating_add(entry.mask_byte_len());
    if end > image_size {
        return Err(format!(
            "{} (title+{:#x}) exceeds mapped image ({image_size:#x})",
            entry.name, entry.rva
        ));
    }
    // SAFETY: bounds checked against mapped PE `SizeOfImage` before title threads start.
    unsafe { db.verify_prologue(base, entry) }.map_err(|e| format!("{}: {e}", entry.name))?;
    Ok(entry)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn install_queue_put_waitonaddress(blake3_hex: &str, base: usize) -> Result<(), String> {
    let db = TitleDb::retail_1_0_2_1();
    if !db.build().matches_hex(blake3_hex) {
        return Err("unsupported build (retail 1.0.2.1 only)".to_owned());
    }
    let image_size =
        pe_image_size(base).ok_or_else(|| "could not read mapped PE SizeOfImage".to_owned())?;
    let _entry = verify_titledb_entry(db, base, image_size, SymbolId::RageQueuePutEntry)?;
    let _full = verify_titledb_entry(db, base, image_size, SymbolId::RageQueuePutFullTest)?;
    let wait = verify_titledb_entry(db, base, image_size, SymbolId::RageQueuePutWait)?;
    let _epil = verify_titledb_entry(db, base, image_size, SymbolId::RageQueuePutEpilogue)?;

    let mut spinlock_verified = true;
    for id in [
        SymbolId::RageSpinLockEntry,
        SymbolId::RageSpinLockLoop,
        SymbolId::RageSpinLockSlow,
        SymbolId::RageSpinLockAcquired,
        SymbolId::RagePauseLeaf,
    ] {
        if let Err(err) = verify_titledb_entry(db, base, image_size, id) {
            tracing::warn!(%err, "job_wait: spinlock symbol verification failed");
            spinlock_verified = false;
        }
    }

    let wait_bytes = extract_exact_bytes(wait.prologue_mask)
        .ok_or_else(|| "rage_queue_put_wait mask contains non-exact bytes".to_owned())?;
    let wait_addr = base
        .checked_add(wait.rva as usize)
        .ok_or_else(|| "address overflow for rage_queue_put_wait".to_owned())?;
    let stub = queue_put_wait_stub(queue_put_open_in_turn as *const () as usize);
    // SAFETY: all 4 queue-put retail `1.0.2.1` sites verified via `larp-titledb`;
    // `wait_addr` is a 10-byte self-loop immediately preceding `epilogue`.
    unsafe { larp_loader::call_stub(wait_addr, &wait_bytes, &stub) }
        .map_err(|e| format!("call_stub at title+{:#x} failed: {e}", wait.rva))?;
    tracing::info!(
        jobpool_wait_mode = JobWaitMode::WaitOnAddress.as_str(),
        queue_put_wait_rva = format_args!("{:#x}", wait.rva),
        spinlock_verified,
        "job_wait: WaitOnAddress/WakeByAddressAll queue_put hook installed (disjoint from LARP_JOB_FUTEX)"
    );
    Ok(())
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
fn install_queue_put_waitonaddress(_blake3_hex: &str, _base: usize) -> Result<(), String> {
    Err("WaitOnAddress queue_put hook is Windows x86-64 only".to_owned())
}

/// Installs the selected `LARP_JOB_WAIT_MODE` (`futex` default, `spinlook` `>= 12 LP`
/// only, or `waitonaddress` queue-put hook). Safe no-op on `< 12 LP` spinlook requests
/// (hard-refused with `jobpool_spinlook_refused_low_lp=1`).
pub fn install(blake3_hex: &str, base: usize, usable_lps: usize) {
    let wait_mode_raw = std::env::var("LARP_JOB_WAIT_MODE").ok();
    let look_raw = std::env::var("LARP_PC_JOB_LOOK").ok();
    let requested = match parse_wait_mode(wait_mode_raw.as_deref(), look_raw.as_deref()) {
        Ok(mode) => mode,
        Err(why) => {
            tracing::warn!(
                jobpool_wait_mode = JobWaitMode::Futex.as_str(),
                jobpool_waitonaddress_wakes = 0u64,
                jobpool_spinlook_refused_low_lp = 0u64,
                "job_wait: {why}; falling back to futex"
            );
            WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
            return;
        }
    };

    let (effective, refused_low_lp) = resolve_effective_wait_mode(requested, usable_lps);
    if refused_low_lp {
        SPINLOOK_REFUSED_LOW_LP.store(1, Relaxed);
        WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
        tracing::info!(
            jobpool_wait_mode = JobWaitMode::Futex.as_str(),
            jobpool_waitonaddress_wakes = 0u64,
            jobpool_spinlook_refused_low_lp = 1u64,
            usable_lps,
            "job_look: refused on {usable_lps} LP (< {MIN_USABLE_LPS} LP minimum; +0.82 ms/f regression on 8-LP CPUs); falling back to futex"
        );
        return;
    }

    match effective {
        JobWaitMode::Futex => {
            WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
            tracing::info!(
                jobpool_wait_mode = JobWaitMode::Futex.as_str(),
                jobpool_waitonaddress_wakes = 0u64,
                jobpool_spinlook_refused_low_lp = 0u64,
                usable_lps,
                "job_wait: using futex mode (default)"
            );
        }
        JobWaitMode::WaitOnAddress => {
            match install_queue_put_waitonaddress(blake3_hex, base) {
                Ok(()) => {
                    WAIT_MODE_ACTIVE.store(JobWaitMode::WaitOnAddress as u8, Relaxed);
                    log_stage0_stats("install-waitonaddress");
                }
                Err(why) => {
                    WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
                    tracing::warn!(
                        jobpool_wait_mode = JobWaitMode::Futex.as_str(),
                        jobpool_waitonaddress_wakes = 0u64,
                        jobpool_spinlook_refused_low_lp = 0u64,
                        "job_wait: WaitOnAddress unavailable ({why}); falling back to futex"
                    );
                }
            }
        }
        JobWaitMode::SpinLook => {
            let parsed = match parse_look(look_raw.as_deref()) {
                Ok(Some(look)) => Some(look),
                Ok(None) if look_raw.as_deref().is_some_and(|s| !s.trim().is_empty()) => None,
                Ok(None) => Some(DEFAULT_SPINLOOK),
                Err(why) => {
                    tracing::warn!(
                        jobpool_wait_mode = JobWaitMode::Futex.as_str(),
                        job_look_on = false,
                        job_look_us = 0,
                        job_look_max_spinners = 0,
                        "job_look: {why}; falling back to futex"
                    );
                    WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
                    return;
                }
            };
            let look = match gate_for_lps(parsed, usable_lps) {
                Ok(Some(look)) => look,
                Ok(None) => {
                    WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
                    tracing::info!(
                        jobpool_wait_mode = JobWaitMode::Futex.as_str(),
                        job_look_on = false,
                        usable_lps,
                        "job_look: explicitly disabled via LARP_PC_JOB_LOOK; using futex"
                    );
                    return;
                }
                Err(why) => {
                    SPINLOOK_REFUSED_LOW_LP.store(1, Relaxed);
                    WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
                    tracing::info!(
                        jobpool_wait_mode = JobWaitMode::Futex.as_str(),
                        jobpool_spinlook_refused_low_lp = 1u64,
                        usable_lps,
                        "job_look: {why}"
                    );
                    return;
                }
            };
            if larp_game::hooks::hooks(blake3_hex).and_then(|h| h.job_pool).is_none() {
                WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
                tracing::warn!(
                    jobpool_wait_mode = JobWaitMode::Futex.as_str(),
                    job_look_on = false,
                    job_look_us = 0,
                    job_look_max_spinners = 0,
                    "job_look: unsupported build; falling back to futex"
                );
                return;
            }

            let full_hooks =
                job_futex_explicitly_off(std::env::var("LARP_JOB_FUTEX").ok().as_deref());
            let _ = STATE.set(State::new(look));
            TAKE.store(base + ASKS.to, Release);
            // SAFETY: exact retail 1.0.2.1 5-byte `call rel32` verified by `call_site` before title runs.
            if let Err(e) =
                unsafe { larp_loader::call_site(base + ASKS.at, &ASKS.is, next as *const () as usize) }
            {
                WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
                tracing::warn!(
                    jobpool_wait_mode = JobWaitMode::Futex.as_str(),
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
            WAIT_MODE_ACTIVE.store(JobWaitMode::SpinLook as u8, Relaxed);
            INSTALLED.store(true, Release);
            log_stage0_stats("install");
        }
    }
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

    #[test]
    fn parse_wait_mode_three_way_and_low_lp_refusal() {
        assert_eq!(parse_wait_mode(None, None), Ok(JobWaitMode::Futex));
        assert_eq!(parse_wait_mode(Some(""), None), Ok(JobWaitMode::Futex));
        assert_eq!(parse_wait_mode(Some("futex"), Some("30x4")), Ok(JobWaitMode::Futex));
        assert_eq!(parse_wait_mode(None, Some("30x4")), Ok(JobWaitMode::SpinLook));
        assert_eq!(parse_wait_mode(None, Some("0")), Ok(JobWaitMode::Futex));
        assert_eq!(parse_wait_mode(Some("spinlook"), None), Ok(JobWaitMode::SpinLook));
        assert_eq!(parse_wait_mode(Some("SPIN-LOOK"), None), Ok(JobWaitMode::SpinLook));
        assert_eq!(
            parse_wait_mode(Some("waitonaddress"), None),
            Ok(JobWaitMode::WaitOnAddress)
        );
        assert_eq!(
            parse_wait_mode(Some("woa"), None),
            Ok(JobWaitMode::WaitOnAddress)
        );
        assert!(parse_wait_mode(Some("bogus"), None).is_err());

        for lps in [1, 4, 6, 8, 11] {
            assert_eq!(
                resolve_effective_wait_mode(JobWaitMode::SpinLook, lps),
                (JobWaitMode::Futex, true)
            );
            assert_eq!(
                resolve_effective_wait_mode(JobWaitMode::WaitOnAddress, lps),
                (JobWaitMode::WaitOnAddress, false)
            );
            assert_eq!(
                resolve_effective_wait_mode(JobWaitMode::Futex, lps),
                (JobWaitMode::Futex, false)
            );
        }
        for lps in [12, 16, 24, 32] {
            assert_eq!(
                resolve_effective_wait_mode(JobWaitMode::SpinLook, lps),
                (JobWaitMode::SpinLook, false)
            );
        }
        assert_eq!(JobWaitMode::Futex.as_str(), "futex");
        assert_eq!(JobWaitMode::SpinLook.as_str(), "spinlook");
        assert_eq!(JobWaitMode::WaitOnAddress.as_str(), "waitonaddress");
    }

    #[test]
    fn queue_put_backoff_and_bed_striping() {
        let mut seen = Vec::new();
        let mut attempts = 0u32;
        let total = queue_put_in_turn(
            || {
                attempts += 1;
                attempts > QUEUE_PUT_SPINS + QUEUE_PUT_YIELDS + 2
            },
            |p| seen.push(p),
        );
        assert_eq!(total, QUEUE_PUT_SPINS + QUEUE_PUT_YIELDS + 2);
        assert!(seen[..QUEUE_PUT_SPINS as usize].iter().all(|&p| p == QueuePutPause::Spin));
        assert!(
            seen[QUEUE_PUT_SPINS as usize..(QUEUE_PUT_SPINS + QUEUE_PUT_YIELDS) as usize]
                .iter()
                .all(|&p| p == QueuePutPause::Yield)
        );
        assert_eq!(seen.last().copied(), Some(QueuePutPause::Sleep));
        assert_ne!(BEDS.slot_index(0x1000, 1), BEDS.slot_index(0x1000, 2));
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
