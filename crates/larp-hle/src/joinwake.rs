// Contains work from Larp-Lite (https://git.gtahub.st/oplite/Larp-Lite), GPL-3.0-or-later.

//! `LARP_JOIN_WAKE=1|all|report|0` (default `1`; `0`/`off` disables: nothing
//! placed, behaviour unchanged): when the title's main thread enters a
//! task-graph join (`TaskGraph_WaitAndReset` `0x145098940`) whose graph is not
//! done, sleeping job workers are woken for the work queued in their pools
//! instead of leaving that work to the workers the title happened to signal.
//!
//! Ported from Gimzzy larp v4.0.4 (`joinwake.rs`) with ButterCreme hardening:
//! - Uses ButterCreme's 256-bit YMM-safe `larp_loader::callhook::hook_entry`.
//! - Hooks ONLY `TaskGraph_WaitAndReset` function entry (`0x145098940`), never
//!   the mid-function `WAIT_END` (`0x145098990`) whose 16-byte-aligned stack
//!   caused 8-byte misalignment GPFs (`0xC0000005`) under `callhook::hook_entry`
//!   (`27-cnf-kittygasm b856123`).
//! - Verifies the executable BLAKE3 hash and all 7 code sites byte-for-byte
//!   before patching a single byte, and guards all pointer derefs inside `hookguard`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

use larp_loader::callhook::{self, Regs};
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
};

const KNOWN_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Report,
    Queued,
    All,
}

impl Mode {
    fn text(self) -> &'static str {
        match self {
            Mode::Off => "0",
            Mode::Report => "report",
            Mode::Queued => "1",
            Mode::All => "all",
        }
    }

    fn wakes(self) -> bool {
        matches!(self, Mode::Queued | Mode::All)
    }
}

fn parse_mode(raw: Option<&str>) -> Mode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("1") | Some("on") | Some("true") => Mode::Queued,
        Some("0") | Some("off") | Some("false") => Mode::Off,
        Some("report") => Mode::Report,
        Some("all") => Mode::All,
        Some(other) => {
            tracing::warn!("join wake (LARP_JOIN_WAKE={other}): not 0, report, 1 or all; nothing placed");
            Mode::Off
        }
    }
}

fn stats_requested(mode: Mode) -> bool {
    if mode == Mode::Report {
        return true;
    }
    if cfg!(feature = "diagnostics") {
        return true;
    }
    std::env::var("LARP_JOIN_WAKE_STATS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

// ---- places (image offsets, build b99f876b) ----

const WAIT_RESET: usize = 0x0509_8940;
const WAIT_RESET_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];

const CREATE_POOL: usize = 0x0582_cab0;
const CREATE_POOL_BYTES: [u8; 21] = [
    0x89, 0xc8, 0x49, 0x89, 0xd0, 0x89, 0xca, 0x48, 0x8d, 0x0d, 0x42, 0x32, 0x99, 0x01, 0x48, 0xc1, 0xe0, 0x06,
    0x48, 0x01, 0xc1,
];
const POOL_POP: usize = 0x04d9_d9f0;
const POOL_POP_BYTES: [u8; 33] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x63, 0x79, 0x18, 0x48, 0x85, 0xff, 0x78, 0x44, 0x48, 0x69,
    0xdf, 0x08, 0x60, 0x00, 0x00, 0x48, 0x89, 0xce, 0x48, 0xff, 0xc7, 0x48, 0x8b, 0x4e, 0x08,
];
const QUEUE_EMPTY: usize = 0x04d9_da50;
const QUEUE_EMPTY_BYTES: [u8; 11] = [0x8b, 0x01, 0x8b, 0x49, 0x04, 0x39, 0xc8, 0x0f, 0x94, 0xc0, 0xc3];
const QUEUE_POP: usize = 0x04d9_da60;
const QUEUE_POP_BYTES: [u8; 15] = [
    0x8b, 0x41, 0x04, 0x41, 0x89, 0xc0, 0x89, 0xc2, 0x41, 0x81, 0xe0, 0xff, 0x07, 0x00, 0x00,
];
pub(crate) const SIGNAL_PENDING: usize = 0x04da_4200;
pub(crate) const SIGNAL_BYTES: [u8; 60] = [
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x89, 0xd6, 0x48, 0x89, 0xcf, 0x83, 0xc6, 0x0f, 0xc1, 0xee,
    0x04, 0x89, 0xf2, 0xe8, 0x28, 0x00, 0x00, 0x00, 0x2b, 0x77, 0x14, 0x85, 0xf6, 0x7e, 0x09, 0x48,
    0x8b, 0x4f, 0x28, 0x48, 0x85, 0xc9, 0x75, 0x07, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xc3, 0x89,
    0xf2, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xe9, 0x04, 0x00, 0x00, 0x00,
];
pub(crate) const WAKE_WORKERS: usize = 0x04da_4240;
pub(crate) const WAKE_BYTES: [u8; 150] = [
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20, 0x8b, 0x71, 0x14, 0x48, 0x85, 0xf6,
    0x74, 0x79, 0x48, 0x8b, 0x01, 0x39, 0xf2, 0x49, 0x89, 0xf0, 0x0f, 0x4d, 0xd6, 0x49, 0xc1, 0xe0,
    0x06, 0x45, 0x31, 0xc9, 0x66, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x46, 0x8b, 0x54, 0x08, 0x10, 0x49, 0x83, 0xc1, 0x40, 0x44, 0x29, 0xd2, 0x4d, 0x39, 0xc8, 0x75,
    0xef, 0x85, 0xd2, 0x7e, 0x46, 0xbf, 0x01, 0x00, 0x00, 0x00, 0xbb, 0x10, 0x00, 0x00, 0x00, 0x48,
    0x8b, 0x01, 0x44, 0x8b, 0x04, 0x18, 0x45, 0x85, 0xc0, 0x75, 0x20, 0xc7, 0x04, 0x18, 0x01, 0x00,
    0x00, 0x00, 0xff, 0xca, 0x49, 0x89, 0xce, 0x48, 0x8b, 0x44, 0x18, 0x08, 0x89, 0xd5, 0x48, 0x89,
    0xc1, 0xe8, 0x7a, 0x16, 0x26, 0xfb, 0x4c, 0x89, 0xf1, 0x89, 0xea, 0x48, 0x39, 0xf7, 0x73, 0x0b,
    0x48, 0xff, 0xc7, 0x48, 0x83, 0xc3, 0x40, 0x85, 0xd2, 0x7f, 0xc4, 0x48, 0x83, 0xc4, 0x20, 0x5b,
    0x5d, 0x5f, 0x5e, 0x41, 0x5e, 0xc3,
];

/// Descriptor wait (`0x1405df600`) pre-wake call site (`0x1405df640`, W9C+-4 `LARP_JOINWAKE_5DF640`).
const DESC_WAIT_FN: usize = 0x005d_f600;
const DESC_WAIT_BODY: [u8; 81] = [
    0x56, 0x48, 0x83, 0xec, 0x20, 0x41, 0x0f, 0xb6, 0xc0, 0x48, 0x8d, 0x04, 0x80, 0x83, 0x7c, 0x81,
    0x08, 0x00, 0x78, 0x37, 0x8a, 0x44, 0x81, 0x10, 0x84, 0xc0, 0x78, 0x2f, 0x0f, 0xb6, 0xc0, 0x48,
    0x89, 0xd6, 0xc1, 0xe0, 0x04, 0x8b, 0x0c, 0x02, 0x85, 0xc9, 0x74, 0x1f, 0x48, 0x01, 0xc6, 0xb9,
    0x00, 0x00, 0x00, 0x80, 0xf0, 0x0f, 0xc1, 0x0e, 0x85, 0xc9, 0x74, 0x09, 0x48, 0x8b, 0x4e, 0x08,
    0xe8, 0x8b, 0x8e, 0xb9, 0xff, 0xc7, 0x06, 0x00, 0x00, 0x00, 0x00, 0x48, 0x83, 0xc4, 0x20, 0x5e,
    0xc3,
];
const DESC_WAIT_CALL: usize = 0x005d_f640;
const DESC_WAIT_CALL_BYTES: [u8; 5] = [0xe8, 0x8b, 0x8e, 0xb9, 0xff];
const WAIT_THUNK: usize = 0x0017_84d0;
const WAIT_THUNK_BYTES: [u8; 12] = [0xba, 0xff, 0xff, 0xff, 0xff, 0x48, 0xff, 0x25, 0x44, 0xb6, 0x61, 0x06];

/// Four pool objects (0x40 bytes each) from `0x1471bfd00`.
const POOLS: usize = 0x071b_fd00;
const POOL_STRIDE: usize = 0x40;
/// `World_JoinGraphUpdate` return address (`call` at `0x14067b774`): learns the main thread.
const MAIN_JOIN_RET: u64 = 0x0067_b779;

// ---- state ----

static MODE: AtomicU32 = AtomicU32::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static TRACK_STATS: AtomicBool = AtomicBool::new(false);
static POOLS_OK: AtomicBool = AtomicBool::new(false);
static BASE: AtomicUsize = AtomicUsize::new(0);
static MAIN_TID: AtomicU32 = AtomicU32::new(0);
static DESC_ACTIVE: AtomicBool = AtomicBool::new(false);
static AFTER_WAIT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Return-address stack for `TaskGraph_WaitAndReset` when `LARP_JOIN_WAKE_PENDING=1`
    /// intercepts function return via `after_stub_int` (never touches mid-function `WAIT_END`!).
    static JOIN_RET_STACK: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}
static SEEN_MADE: [AtomicBool; 4] = [
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
];

struct Counters {
    joins: AtomicU64,
    queued0: AtomicU64,
    queued_any: AtomicU64,
    could_help: AtomicU64,
    wake_calls: AtomicU64,
    woken: [AtomicU64; 4],
    woken_spill: AtomicU64,
    would_wake: AtomicU64,
    bad_pool: AtomicU64,
    bad_link: AtomicU64,
    before_main: AtomicU64,
    desc_waits: AtomicU64,
    desc_wake_calls: AtomicU64,
}

static C: Counters = Counters {
    joins: AtomicU64::new(0),
    queued0: AtomicU64::new(0),
    queued_any: AtomicU64::new(0),
    could_help: AtomicU64::new(0),
    wake_calls: AtomicU64::new(0),
    woken: [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ],
    woken_spill: AtomicU64::new(0),
    would_wake: AtomicU64::new(0),
    bad_pool: AtomicU64::new(0),
    bad_link: AtomicU64::new(0),
    before_main: AtomicU64::new(0),
    desc_waits: AtomicU64::new(0),
    desc_wake_calls: AtomicU64::new(0),
};

fn mode() -> Mode {
    match MODE.load(Relaxed) {
        1 => Mode::Report,
        2 => Mode::Queued,
        3 => Mode::All,
        _ => Mode::Off,
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct PoolState {
    pub(crate) n: u32,
    pub(crate) busy: u32,
    pub(crate) queued: u32,
}

pub(crate) fn pools_ok() -> bool {
    POOLS_OK.load(Relaxed)
}

pub(crate) fn active() -> bool {
    ACTIVE.load(Relaxed)
}

pub(crate) fn pool_addr(i: usize) -> usize {
    BASE.load(Relaxed) + POOLS + i * POOL_STRIDE
}

/// Jobs queued from each level's `(push, pop)` cursors; pairs read out of
/// order or exceeding the 2048-slot ring are ignored.
fn queued_from(cursors: &[(u32, u32)]) -> u32 {
    cursors
        .iter()
        .map(|&(push, pop)| push.wrapping_sub(pop))
        .filter(|&d| d <= 2048)
        .sum()
}

/// Pure wake-count calculation for unit testing and hook execution.
#[cfg(test)]
fn compute_wake_ask(m: Mode, p: PoolState) -> (u32, u32) {
    compute_wake_ask_capped(m, p, usize::MAX)
}

/// Wake-count calculation capped by the active affinity mask's P-core logical
/// processor count (`fast_logical`) in `Mode::Queued` / `Mode::Report` so tiny
/// affinity masks do not wake more concurrent workers than hardware threads.
/// `Mode::All` preserves the explicit full-pool wake.
fn compute_wake_ask_capped(m: Mode, p: PoolState, fast_logical: usize) -> (u32, u32) {
    let cap = match m {
        Mode::All => p.n,
        _ => p.n.min(u32::try_from(fast_logical.max(1)).unwrap_or(u32::MAX)),
    };
    let ask = match m {
        Mode::All => cap,
        _ => p.busy.saturating_add(p.queued).min(cap),
    };
    let wake = ask.saturating_sub(p.busy);
    (ask, wake)
}

pub(crate) fn state(i: usize) -> Option<PoolState> {
    if !POOLS_OK.load(Relaxed) || i > 3 {
        return None;
    }
    let p = pool_addr(i);
    // SAFETY: pool objects live in image .data (verified at install); worker
    // and queue arrays are allocated once by the title at process init.
    unsafe {
        let workers = (p as *const usize).read_volatile();
        let queues = ((p + 8) as *const usize).read_volatile();
        let index = ((p + 0x10) as *const u32).read_volatile();
        let n = ((p + 0x14) as *const u32).read_volatile();
        let levels = ((p + 0x18) as *const i32).read_volatile();
        if workers == 0 || queues == 0 || index as usize != i || !(1..=64).contains(&n) || !(0..16).contains(&levels) {
            return None;
        }
        let busy = (0..n as usize)
            .map(|k| ((workers + k * 0x40 + 0x10) as *const u32).read_volatile().min(1))
            .sum();
        let mut cursors = [(0u32, 0u32); 16];
        for (l, c) in cursors.iter_mut().enumerate().take(levels as usize + 1) {
            let q = queues + l * 0x6008;
            *c = ((q as *const u32).read_volatile(), ((q + 4) as *const u32).read_volatile());
        }
        Some(PoolState {
            n,
            busy,
            queued: queued_from(&cursors[..levels as usize + 1]),
        })
    }
}

type WakeFn = unsafe extern "C" fn(u64, u32);

pub(crate) fn title_wake(pool: usize, ask: u32) {
    // SAFETY: `Job_PoolWakeWorkers` bytes were verified whole at install;
    // `pool` was validated by `state()`.
    unsafe {
        let f: WakeFn = std::mem::transmute::<usize, WakeFn>(BASE.load(Relaxed) + WAKE_WORKERS);
        f(pool as u64, ask);
    }
}

/// For tests that lay the title's pools out in virtual memory.
#[cfg(test)]
pub(crate) fn set_for_test(base: usize) {
    BASE.store(base, Relaxed);
    POOLS_OK.store(true, Relaxed);
}

/// Computes `LARP_MAIN_PRIO` target priority (default `1` = `ABOVE_NORMAL` when
/// active and not in report-only mode; only raises above `before`).
fn main_priority(raw: Option<&str>, before: i32, report_only: bool) -> Option<i32> {
    let p = match raw.map(str::trim) {
        None | Some("") if report_only => return None,
        None | Some("" | "on" | "true") => 1,
        Some("0" | "off" | "false" | "no") => return None,
        Some(v) => v.parse::<i32>().ok()?,
    };
    ((1..=2).contains(&p) && p > before).then_some(p)
}

#[cold]
#[inline(never)]
fn identify_main() {
    // SAFETY: pseudo-handle of the current (title-main) thread.
    let thread = unsafe { GetCurrentThread() };
    let before = unsafe { GetThreadPriority(thread) };
    if before == i32::MAX {
        let error = std::io::Error::last_os_error();
        tracing::warn!(%error, "could not read title-main thread priority");
        return;
    }
    tracing::info!(priority = before, "join wake: title-main identified");
    // Keep the latency-critical join/main thread off E-cores on hybrid CPUs
    // (strict no-op on symmetric CPUs and when `LARP_CORES=free`).
    if crate::cpus::pin_to_p_cores_if_hybrid() {
        tracing::info!(
            p_mask = format_args!("{:#x}", crate::cpus::p_core_mask()),
            fast_logical = crate::cpus::fast_logical(),
            "join wake: title-main selected CPU sets restricted to P-cores"
        );
    }
    let Some(p) = main_priority(
        std::env::var("LARP_MAIN_PRIO").ok().as_deref(),
        before,
        mode() == Mode::Report,
    ) else {
        return;
    };
    if unsafe { SetThreadPriority(thread, p) } != 0 {
        tracing::info!(from = before, to = p, "title-main priority raised (LARP_MAIN_PRIO)");
    } else {
        let error = std::io::Error::last_os_error();
        tracing::warn!(%error, from = before, to = p, "could not raise title-main priority (LARP_MAIN_PRIO)");
    }
}

fn acts_on(main: u32, tid: u32) -> bool {
    main != 0 && main == tid
}

pub type WaitThunk = unsafe extern "system" fn(usize) -> u32;

pub fn descriptor_wait_installed() -> bool {
    DESC_ACTIVE.load(Relaxed)
}

pub fn descriptor_wait_requested() -> bool {
    default_on(std::env::var("LARP_JOINWAKE_5DF640").ok().as_deref())
}

fn default_on(raw: Option<&str>) -> bool {
    !matches!(raw.map(str::trim), Some("0" | "off" | "false" | "no"))
}

/// Descriptor wait (`0x1405df640`) with pre-wake policy on `title-main`.
///
/// # Safety
/// The descriptor wait hook is installed and the guest handle is valid.
pub unsafe extern "system" fn desc_wait(handle: usize) -> u32 {
    if DESC_ACTIVE.load(Relaxed) {
        desc_entered();
    }
    unsafe {
        let wait = std::mem::transmute::<usize, WaitThunk>(BASE.load(Relaxed) + WAIT_THUNK);
        wait(handle)
    }
}

fn desc_entered() {
    // SAFETY: plain Win32 query.
    let tid = unsafe { GetCurrentThreadId() };
    if !acts_on(MAIN_TID.load(Relaxed), tid) {
        return;
    }
    let m = mode();
    let track = TRACK_STATS.load(Relaxed);
    let plan = crate::hookguard::guard("join wake (LARP_JOINWAKE_5DF640) at descriptor wait", || {
        C.desc_waits.fetch_add(1, Relaxed);
        compute_pool_plan(m, track)
    });
    if m.wakes() {
        for &(pool, ask) in plan.iter().filter(|p| p.0 != 0) {
            C.desc_wake_calls.fetch_add(1, Relaxed);
            title_wake(pool, ask);
        }
    }
}

unsafe fn install_desc_wait(base: usize, hook: WaitThunk) {
    // SAFETY: mapped title image at `base`, verified before patching.
    let body = unsafe { std::slice::from_raw_parts((base + DESC_WAIT_FN) as *const u8, DESC_WAIT_BODY.len()) };
    let thunk = unsafe { std::slice::from_raw_parts((base + WAIT_THUNK) as *const u8, WAIT_THUNK_BYTES.len()) };
    if body != DESC_WAIT_BODY || thunk != WAIT_THUNK_BYTES {
        tracing::warn!("join wake: descriptor wait at 0x1405df640 did not match expected bytes; not placed");
        return;
    }
    if let Err(e) = unsafe {
        larp_loader::call_site(base + DESC_WAIT_CALL, &DESC_WAIT_CALL_BYTES, hook as *const () as usize)
    } {
        tracing::warn!("join wake: descriptor wait hook not placed ({e})");
        return;
    }
    DESC_ACTIVE.store(true, Relaxed);
    tracing::info!("join wake (LARP_JOINWAKE_5DF640=1): active on descriptor wait 0x1405df640 (main thread only)");
}

/// Safe function-return exit hook for `TaskGraph_WaitAndReset` (replaces
/// `(*regs).ret` only when `LARP_JOIN_WAKE_PENDING=1`; never touches mid-function `WAIT_END`).
unsafe extern "C" fn wait_exited(_rax: u64, slot: *mut u64) {
    let saved = JOIN_RET_STACK.with(|s| {
        let mut s = s.borrow_mut();
        let ret = s.pop();
        if s.is_empty() {
            crate::joinpending::join_closed();
        }
        ret
    });
    let Some(ret) = saved else {
        std::process::abort();
    };
    // SAFETY: `after_stub_int`'s return-address slot.
    unsafe { *slot = ret };
}

fn compute_pool_plan(m: Mode, track: bool) -> [(usize, u32); 5] {
    let mut plan = [(0usize, 0u32); 5];
    let s: [Option<PoolState>; 4] = [state(0), state(1), state(2), state(3)];
    for i in 0..4 {
        if s[i].is_some() {
            SEEN_MADE[i].store(true, Relaxed);
        } else if SEEN_MADE[i].load(Relaxed) {
            C.bad_pool.fetch_add(1, Relaxed);
        }
    }
    if track {
        if s[0].is_some_and(|p| p.queued > 0) {
            C.queued0.fetch_add(1, Relaxed);
        }
        if s.iter().flatten().any(|p| p.queued > 0) {
            C.queued_any.fetch_add(1, Relaxed);
        }
        if s.iter().flatten().any(|p| p.queued > 0 && p.busy < p.n) {
            C.could_help.fetch_add(1, Relaxed);
        }
    }
    let fast_logical = crate::cpus::fast_logical();
    for i in 0..4 {
        if let Some(p) = s[i] {
            let (ask, wake) = compute_wake_ask_capped(m, p, fast_logical);
            if m == Mode::Report {
                let (_, would) = compute_wake_ask_capped(Mode::Queued, p, fast_logical);
                C.would_wake.fetch_add(u64::from(would), Relaxed);
            } else if wake > 0 {
                plan[i] = (pool_addr(i), ask);
                C.woken[i].fetch_add(u64::from(wake), Relaxed);
            }
        }
    }
    // Pool 0's demand above its workers spills to its linked pool (+0x28).
    if m == Mode::Queued
        && let Some(p) = s[0]
    {
        let excess = p.busy.saturating_add(p.queued).saturating_sub(p.n);
        if excess > 0 {
            // SAFETY: pool 0 object was validated by `state(0)`.
            let link = unsafe { ((pool_addr(0) + 0x28) as *const usize).read_volatile() };
            if link != 0 {
                match (0..4).find(|&k| pool_addr(k) == link) {
                    Some(k) if k != 0 => {
                        if let Some(q) = state(k) {
                            let q_cap = q.n.min(u32::try_from(fast_logical.max(1)).unwrap_or(u32::MAX));
                            let ask = q.busy.saturating_add(excess).min(q_cap);
                            let wake = ask.saturating_sub(q.busy);
                            if wake > 0 {
                                if plan[k].0 != 0 {
                                    plan[k].1 = plan[k].1.max(ask);
                                } else {
                                    plan[4] = (link, ask);
                                }
                                C.woken_spill.fetch_add(u64::from(wake), Relaxed);
                            }
                        } else {
                            C.bad_pool.fetch_add(1, Relaxed);
                        }
                    }
                    Some(_) => {}
                    None => {
                        C.bad_link.fetch_add(1, Relaxed);
                    }
                }
            }
        }
    }
    plan
}

/// Computes scaled RAGE internal job-pool worker count for high-core PCs
/// (`>= 24` P-core logical CPUs inside the active process affinity mask,
/// Wave C.2 Wall V2-2 + V4-E3) while keeping `<= 16T` symmetric CPUs (e.g.
/// 8C/16T 7700X), affinity-restricted masks, and Intel hybrid CPUs whose
/// P-core threads are `<= 16T` (e.g. 8P/16T + 8E/8T or 8P/16T + 16E/16T) at
/// stock counts to avoid oversubscribing P-cores.
/// `LARP_JOB_POOL_WORKERS=0|off` disables; `=N` sets an explicit Pool 0 target (up to 16).
fn scaled_job_pool_workers(
    pool_idx: u32,
    orig_workers: u32,
    fast_logical_cpus: usize,
    env_override: Option<&str>,
) -> u32 {
    if orig_workers == 0 || orig_workers >= 16 {
        return orig_workers;
    }
    let trimmed = env_override.map(str::trim).unwrap_or("");
    if matches!(trimmed.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") {
        return orig_workers;
    }
    if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
        if let Ok(explicit) = trimmed.parse::<u32>() {
            let cap = explicit.clamp(1, 16);
            return match pool_idx {
                0 => orig_workers.max(cap),
                1 => orig_workers.max((cap * 2 / 3).max(1)),
                _ => orig_workers,
            };
        }
    }
    if fast_logical_cpus < 24 {
        return orig_workers;
    }
    // V3-2.7 + V4-E3: scale Pool 0/1 cleanly alongside `<= 10` recording workers
    // (GH #3 cap; excess spilled onto CCD1 on dual-CCD X3D) without
    // oversubscribing CCD1's 16 threads.
    match pool_idx {
        0 => orig_workers.max(((fast_logical_cpus / 4) as u32).clamp(orig_workers, 8)),
        1 => orig_workers.max(((fast_logical_cpus / 5) as u32).clamp(orig_workers, 6)),
        _ => orig_workers,
    }
}

/// RAGE `Job_CreatePoolN` descriptor (`desc` at `rdx`, verified at `0x141AD0D60`).
#[repr(C)]
#[derive(Clone, Copy)]
struct PoolDesc {
    max_priority_level: u32,
    worker_count: u32,
    priority: u32,
    _pad: u32,
    affinity_array: usize,
}

unsafe extern "C" fn on_create_pool(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers at `Job_CreatePoolN(pool_idx=rcx, desc=rdx)`.
    let (pool_idx, desc_ptr) = unsafe { ((*regs).rcx as u32, (*regs).rdx as usize) };
    if pool_idx >= 4 || !(0x1_0000..0x0000_8000_0000_0000).contains(&desc_ptr) || (desc_ptr & 7) != 0 {
        return;
    }
    // Use P-core logical processors intersected with `GetProcessAffinityMask`
    // (not raw `available_parallelism`) so hybrid E-cores and affinity caps do
    // not inflate Pool 0/1 beyond P-core headroom.
    let fast_logical = crate::cpus::fast_logical();
    let usable = crate::cpus::usable();
    let hybrid = crate::cpus::is_hybrid();
    let env_raw = std::env::var("LARP_JOB_POOL_WORKERS").ok();
    // SAFETY: `desc_ptr` is a live `PoolDesc` passed by the title during pool startup.
    let desc = unsafe { (desc_ptr as *const PoolDesc).read() };
    let target = scaled_job_pool_workers(pool_idx, desc.worker_count, fast_logical, env_raw.as_deref());
    if target <= desc.worker_count {
        return;
    }
    // Extend optional per-worker affinity array so `0x141AD0EA5` never reads past
    // the caller's original array when `r13 >= orig_workers`.
    let new_aff = if desc.affinity_array != 0 {
        let mut aff = vec![u32::MAX; target as usize];
        // SAFETY: title provided `desc.worker_count` u32 affinities.
        unsafe {
            std::ptr::copy_nonoverlapping(
                desc.affinity_array as *const u32,
                aff.as_mut_ptr(),
                desc.worker_count as usize,
            );
        }
        let leaked: &'static [u32] = Vec::leak(aff);
        leaked.as_ptr() as usize
    } else {
        0
    };
    let leaked_desc: &'static PoolDesc = Box::leak(Box::new(PoolDesc {
        worker_count: target,
        affinity_array: new_aff,
        ..desc
    }));
    // SAFETY: redirecting `rdx` to our longer-lived identical `PoolDesc`.
    unsafe { (*regs).rdx = (leaked_desc as *const PoolDesc as usize) as u64 };
    tracing::info!(
        pool = pool_idx,
        orig = desc.worker_count,
        scaled = target,
        fast_logical,
        usable_cpus = usable,
        hybrid,
        "job pool: scaled worker count for high-core host (LARP_JOB_POOL_WORKERS=0 disables)"
    );
}

// ---- hooks ----

unsafe extern "C" fn wait_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers.
    let (graph, ret) = unsafe { ((*regs).rcx, (*regs).ret) };
    // Reject null, kernel/non-canonical, or unaligned graph pointers before any dereference.
    if !(0x1_0000..0x0000_8000_0000_0000).contains(&graph) || (graph & 7) != 0 {
        return;
    }
    // SAFETY: a plain Win32 query.
    let tid = unsafe { GetCurrentThreadId() };
    let main = MAIN_TID.load(Relaxed);
    if main == 0 {
        let ret_off = ret.wrapping_sub(BASE.load(Relaxed) as u64);
        if ret_off == MAIN_JOIN_RET {
            if MAIN_TID.compare_exchange(0, tid, Relaxed, Relaxed).is_ok() {
                identify_main();
            }
        } else {
            crate::hookguard::guard("join wake (LARP_JOIN_WAKE) before main", || {
                // SAFETY: `graph` validated above; title is about to read graph+0x48 and +0xb0.
                let (count, nodes) = unsafe {
                    (
                        ((graph + 0x48) as *const u32).read_volatile(),
                        ((graph + 0xb0) as *const u32).read_volatile(),
                    )
                };
                if count != 0 && nodes != 0 {
                    C.before_main.fetch_add(1, Relaxed);
                }
            });
            return;
        }
    } else if main != tid {
        return;
    }

    let track = TRACK_STATS.load(Relaxed);
    let m = mode();

    // Guard our Rust inspection (including graph+0x48/+0xb0 reads); invoke the title's wake loop outside catch_unwind.
    let (active_join, plan): (bool, [(usize, u32); 5]) =
        crate::hookguard::guard("join wake (LARP_JOIN_WAKE) at a join", || {
            // SAFETY: `graph` validated above; title is about to read graph+0x48 and +0xb0.
            let (count, nodes) = unsafe {
                (
                    ((graph + 0x48) as *const u32).read_volatile(),
                    ((graph + 0xb0) as *const u32).read_volatile(),
                )
            };
            if count == 0 || nodes == 0 {
                return (false, [(0usize, 0u32); 5]);
            }
            // Mark join open BEFORE reading queues (`LARP_JOIN_WAKE_PENDING`; no-op when off).
            crate::joinpending::join_open();
            C.joins.fetch_add(1, Relaxed);
            (true, compute_pool_plan(m, track))
        });

    if active_join && crate::joinpending::active() {
        let after = AFTER_WAIT.load(Relaxed);
        if after != 0 {
            JOIN_RET_STACK.with(|s| s.borrow_mut().push(ret));
            // SAFETY: `callhook::before_thunk_int` stack return slot.
            unsafe { (*regs).ret = after as u64 };
        }
    }

    if m.wakes() {
        for &(pool, ask) in plan.iter().filter(|p| p.0 != 0) {
            C.wake_calls.fetch_add(1, Relaxed);
            title_wake(pool, ask);
        }
    }
}

// ---- install & reporting ----

unsafe fn verify_all_sites(base: usize) -> bool {
    let checks: [(&str, usize, &[u8]); 7] = [
        ("Job_CreatePoolN", CREATE_POOL, &CREATE_POOL_BYTES),
        ("Job_PoolPop", POOL_POP, &POOL_POP_BYTES),
        ("Job_QueueEmpty", QUEUE_EMPTY, &QUEUE_EMPTY_BYTES),
        ("Job_QueuePop", QUEUE_POP, &QUEUE_POP_BYTES),
        ("Job_PoolSignalPending", SIGNAL_PENDING, &SIGNAL_BYTES),
        ("Job_PoolWakeWorkers", WAKE_WORKERS, &WAKE_BYTES),
        ("TaskGraph_WaitAndReset", WAIT_RESET, &WAIT_RESET_PROLOGUE),
    ];
    for (what, off, want) in checks {
        // SAFETY: caller guarantees mapped image at `base`.
        let found = unsafe { std::slice::from_raw_parts((base + off) as *const u8, want.len()) };
        if found != want {
            tracing::warn!(
                "join wake: {what} at {:#x} mismatch ({found:02x?} != {want:02x?}); nothing placed",
                0x1_4000_0000usize + off
            );
            return false;
        }
    }
    POOLS_OK.store(true, Relaxed);
    true
}

/// Installs the task-graph join worker wake hook before title code runs.
///
/// # Safety
/// `base` is the mapped title image and no title thread has started yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    let want_pending = crate::joinpending::requested();
    let mut m = parse_mode(std::env::var("LARP_JOIN_WAKE").ok().as_deref());
    if m == Mode::Off {
        if want_pending {
            // `LARP_JOIN_WAKE_PENDING=1` needs join entry/return hooks; place in report mode.
            m = Mode::Report;
        } else {
            tracing::info!("join wake (LARP_JOIN_WAKE=0): off");
            return;
        }
    }
    if blake3_hex != KNOWN_BLAKE3 {
        tracing::debug!("join wake: unknown build hash {blake3_hex}; nothing placed");
        return;
    }
    BASE.store(base, Relaxed);
    // SAFETY: mapped image at `base`, no title threads running.
    if !unsafe { verify_all_sites(base) } {
        return;
    }
    let track = stats_requested(m) || want_pending;
    if want_pending {
        match callhook::after_stub_int(wait_exited) {
            Ok(stub) => AFTER_WAIT.store(stub, Relaxed),
            Err(e) => {
                tracing::warn!("join wake pending: failed to allocate return stub ({e}); pending disabled");
            }
        }
    }
    // Only hook function entry `TaskGraph_WaitAndReset` (`WAIT_RESET`); never hook
    // mid-function `WAIT_END` (its 16B-aligned stack caused 8B misalignment GPFs, `b856123`).
    // Uses thin integer-ABI `hook_entry_int` (`rcx = graph` only, zero YMM spills!).
    // SAFETY: bytes verified above; no title threads running.
    if let Err(e) = unsafe { callhook::hook_entry_int(base + WAIT_RESET, &WAIT_RESET_PROLOGUE, wait_entered) } {
        tracing::warn!("join wake: failed to hook TaskGraph_WaitAndReset ({e}); nothing placed");
        return;
    }
    // Wave C.2 (Wall V2-2): Hook `Job_CreatePoolN` (`+0x582cab0`, first 5 bytes
    // `89 C8 49 89 D0`, zero RIP-relative) to scale RAGE's internal job pools
    // above Xbox's 7-core topology on >= 24T CPUs (no-op on <= 16T CPUs).
    if let Err(e) = unsafe { callhook::hook_entry_int(base + CREATE_POOL, &CREATE_POOL_BYTES[..5], on_create_pool) } {
        tracing::warn!("job pool scaling: failed to hook Job_CreatePoolN ({e}); keeping stock pool sizes");
    }
    // Stage 3.4: Proactive worker wake (`LARP_PROACTIVE_WAKE`, default ON when waking
    // and `LARP_JOIN_WAKE_PENDING` is off): retail `Job_PoolSignalPending` (`+0x4da4200`)
    // computes `ask = (pending + 15) >> 4`. When `LARP_JOIN_WAKE_PENDING=1`, keep the
    // retail divisor so `joinpending`'s exact `16 * want` scaling matches unmodified bytes.
    let pending_ready = want_pending && AFTER_WAIT.load(Relaxed) != 0;
    let proactive = m.wakes()
        && !pending_ready
        && !matches!(
            std::env::var("LARP_PROACTIVE_WAKE").ok().as_deref().map(str::trim),
            Some("0" | "off" | "false" | "no")
        );
    let proactive_ok = if proactive {
        const OLD_DIV16: [u8; 6] = [0x83, 0xC6, 0x0F, 0xC1, 0xEE, 0x04]; // add esi, 15; shr esi, 4
        const NEW_DIV2: [u8; 6] = [0x83, 0xC6, 0x01, 0xC1, 0xEE, 0x01]; // add esi, 1; shr esi, 1
        // SAFETY: `SIGNAL_PENDING` bytes verified above; no title threads running yet.
        match unsafe { callhook::patch_bytes(base + SIGNAL_PENDING + 11, &OLD_DIV16, &NEW_DIV2) } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!("join wake: proactive SignalPending patch skipped ({e})");
                false
            }
        }
    } else {
        false
    };

    MODE.store(
        match m {
            Mode::Report => 1,
            Mode::Queued => 2,
            Mode::All => 3,
            Mode::Off => 0,
        },
        Relaxed,
    );
    TRACK_STATS.store(track, Relaxed);
    ACTIVE.store(true, Relaxed);
    if pending_ready {
        // SAFETY: `base` is mapped title image; `joinwake` verified all pool bytes and is active.
        unsafe { crate::joinpending::setup(base) };
    }
    if descriptor_wait_requested() {
        // SAFETY: `base` is mapped title image; bytes verified inside `install_desc_wait`.
        unsafe { install_desc_wait(base, desc_wait) };
    } else {
        tracing::info!("join wake (LARP_JOINWAKE_5DF640=0): descriptor wait hook disabled");
    }
    tracing::info!(
        "join wake (LARP_JOIN_WAKE={}, stats={}, pools=4, proactive_signal={}, pending_hook={}, desc_wait={}): hooked TaskGraph_WaitAndReset 0x145098940",
        m.text(),
        if track { "on" } else { "off" },
        proactive_ok,
        crate::joinpending::active(),
        descriptor_wait_installed(),
    );

    if track {
        let _ = std::thread::Builder::new().name("larp-join-wake".into()).spawn(|| {
            // SAFETY: lowering our own telemetry thread priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            let mut before = take();
            let mut pending_before = crate::joinpending::counts();
            loop {
                std::thread::sleep(Duration::from_secs(5));
                let now = take();
                let d: Vec<u64> = now.iter().zip(before.iter()).map(|(a, b)| a.wrapping_sub(*b)).collect();
                before = now;
                if std::panic::catch_unwind(|| log_line(&d, ": 5 s")).is_err() {
                    return;
                }
                if let Some(pnow) = crate::joinpending::counts() {
                    let pwas = pending_before.unwrap_or([0; crate::joinpending::KINDS]);
                    pending_before = Some(pnow);
                    if std::panic::catch_unwind(|| {
                        crate::joinpending::line(&pnow, &pwas, d[0], ": 5 s")
                    })
                    .is_err()
                    {
                        return;
                    }
                }
            }
        });
    }
}

const N: usize = 14;

fn take() -> [u64; N] {
    [
        C.joins.load(Relaxed),
        C.queued0.load(Relaxed),
        C.queued_any.load(Relaxed),
        C.could_help.load(Relaxed),
        C.wake_calls.load(Relaxed),
        C.woken[0].load(Relaxed),
        C.woken[1].load(Relaxed),
        C.woken[2].load(Relaxed),
        C.woken[3].load(Relaxed),
        C.woken_spill.load(Relaxed),
        C.would_wake.load(Relaxed),
        C.bad_pool.load(Relaxed),
        C.bad_link.load(Relaxed),
        C.before_main.load(Relaxed),
    ]
}

fn log_line(d: &[u64], when: &str) {
    let m = mode();
    let wakes = match m {
        Mode::Report => format!("report only: would wake {} workers", d[10]),
        _ => format!(
            "wake calls {}, workers woken {} (pool0 {}, pool1 {}, pool2 {}, pool3 {}, spill {})",
            d[4],
            d[5] + d[6] + d[7] + d[8] + d[9],
            d[5],
            d[6],
            d[7],
            d[8],
            d[9]
        ),
    };
    tracing::info!(
        "join wake (LARP_JOIN_WAKE={}){when}: joins {} (q0 {}, q_any {}, could_help {}); \
         {wakes}; MUST BE ZERO: bad_pool {}, bad_link {}; before_main {}",
        m.text(),
        d[0],
        d[1],
        d[2],
        d[3],
        d[11],
        d[12],
        d[13],
    );
}

/// Logs the cumulative summary at process exit when active.
pub fn at_exit() {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let snap = take();
    if TRACK_STATS.load(Relaxed) || snap[11] > 0 || snap[12] > 0 {
        log_line(&snap, ": summary at exit");
    } else {
        tracing::info!(
            "join wake (LARP_JOIN_WAKE={}): exit summary: joins {}, wake_calls {}, woken {} (pool0 {}, pool1 {}, pool2 {}, pool3 {}, spill {}), desc_waits {} (wakes {}); bad_pool=0 bad_link=0",
            mode().text(),
            snap[0],
            snap[4],
            snap[5] + snap[6] + snap[7] + snap[8] + snap[9],
            snap[5],
            snap[6],
            snap[7],
            snap[8],
            snap[9],
            C.desc_waits.load(Relaxed),
            C.desc_wake_calls.load(Relaxed),
        );
    }
    if let Some(pnow) = crate::joinpending::counts() {
        crate::joinpending::line(&pnow, &[0; crate::joinpending::KINDS], snap[0], ": summary at exit");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mode_defaults_on_and_handles_all_values() {
        assert_eq!(parse_mode(None), Mode::Queued);
        assert_eq!(parse_mode(Some("")), Mode::Queued);
        assert_eq!(parse_mode(Some("1")), Mode::Queued);
        assert_eq!(parse_mode(Some("on")), Mode::Queued);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("off")), Mode::Off);
        assert_eq!(parse_mode(Some("report")), Mode::Report);
        assert_eq!(parse_mode(Some("all")), Mode::All);
        assert_eq!(parse_mode(Some("bogus")), Mode::Off);
    }

    #[test]
    fn queued_from_handles_wrap_and_ignores_stale_pairs() {
        assert_eq!(queued_from(&[(10, 4), (20, 20)]), 6);
        // u32 wraparound: push=3, pop=u32::MAX-1 => diff = 5
        assert_eq!(queued_from(&[(3, u32::MAX - 1)]), 5);
        // Out-of-order read (pop > push => diff > 2048) ignored
        assert_eq!(queued_from(&[(4, 10), (15, 10)]), 5);
    }

    #[test]
    fn compute_wake_ask_caps_at_worker_count() {
        let p = PoolState { n: 8, busy: 3, queued: 10 };
        assert_eq!(compute_wake_ask(Mode::Queued, p), (8, 5));
        assert_eq!(compute_wake_ask(Mode::All, p), (8, 5));

        let idle_empty = PoolState { n: 8, busy: 2, queued: 0 };
        assert_eq!(compute_wake_ask(Mode::Queued, idle_empty), (2, 0));
        assert_eq!(compute_wake_ask(Mode::All, idle_empty), (8, 6));

        let all_busy = PoolState { n: 8, busy: 8, queued: 4 };
        assert_eq!(compute_wake_ask(Mode::Queued, all_busy), (8, 0));
    }

    #[test]
    fn job_pool_scaling_preserves_8c_and_scales_high_core_hosts() {
        // 8C/16T (7700X) keeps stock counts by default to avoid oversubscription.
        assert_eq!(scaled_job_pool_workers(0, 6, 16, None), 6);
        assert_eq!(scaled_job_pool_workers(1, 4, 16, None), 4);
        // 12C/24T scales Pool 0 -> 6 (min orig), Pool 1 -> 4 (min orig).
        assert_eq!(scaled_job_pool_workers(0, 6, 24, None), 6);
        assert_eq!(scaled_job_pool_workers(1, 4, 24, None), 4);
        // 16C/32T scales Pool 0 -> 8, Pool 1 -> 6 (leaves CCD1 headroom for spilled recorders), leaves Pool 2/3 untouched.
        assert_eq!(scaled_job_pool_workers(0, 6, 32, None), 8);
        assert_eq!(scaled_job_pool_workers(1, 4, 32, None), 6);
        assert_eq!(scaled_job_pool_workers(2, 2, 32, None), 2);
        // Hybrid 8P/16T + 8E/8T (24T total, 16 fast) and 8P/16T + 16E/16T (32T total, 16 fast),
        // plus affinity-restricted 6C/12T, stay at stock P-core counts.
        assert_eq!(scaled_job_pool_workers(0, 6, 12, None), 6);
        assert_eq!(scaled_job_pool_workers(1, 4, 12, None), 4);
        assert_eq!(scaled_job_pool_workers(0, 4, 16, None), 4);
        assert_eq!(scaled_job_pool_workers(0, 4, 24, None), 6);
        // Explicit env kill-switch and override.
        assert_eq!(scaled_job_pool_workers(0, 6, 32, Some("0")), 6);
        assert_eq!(scaled_job_pool_workers(0, 6, 16, Some("9")), 9);
    }

    #[test]
    fn compute_wake_ask_capped_respects_tight_affinity_and_mode_all() {
        let p = PoolState { n: 6, busy: 1, queued: 8 };
        // Tight 2C/4T affinity caps queued wake at 4 total awake workers.
        assert_eq!(compute_wake_ask_capped(Mode::Queued, p, 4), (4, 3));
        assert_eq!(compute_wake_ask_capped(Mode::Report, p, 4), (4, 3));
        // Mode::All keeps full pool wake.
        assert_eq!(compute_wake_ask_capped(Mode::All, p, 4), (6, 5));
        // Zero fast_logical clamps safely to 1.
        assert_eq!(compute_wake_ask_capped(Mode::Queued, PoolState { n: 6, busy: 0, queued: 4 }, 0), (1, 1));
        // Already busier than cap wakes 0.
        assert_eq!(compute_wake_ask_capped(Mode::Queued, PoolState { n: 6, busy: 5, queued: 4 }, 4), (4, 0));
        // Standard 8C/16T or 8P/16T hybrid leaves full pool capacity untouched.
        assert_eq!(compute_wake_ask_capped(Mode::Queued, p, 16), (6, 5));
    }

    #[test]
    fn main_priority_defaults_to_above_normal_and_only_raises() {
        assert_eq!(main_priority(None, 0, false), Some(1));
        assert_eq!(main_priority(Some(""), 0, false), Some(1));
        assert_eq!(main_priority(Some(" on "), 0, false), Some(1));
        assert_eq!(main_priority(Some("2"), 0, false), Some(2));
        assert_eq!(main_priority(Some("2"), 1, false), Some(2));
        for raw in ["0", "off", "false", "no", "-1", "-2", "3", "15", "typo"] {
            assert_eq!(main_priority(Some(raw), -15, false), None, "{raw}");
        }
        assert_eq!(main_priority(Some("1"), 1, false), None);
        assert_eq!(main_priority(None, 2, false), None);
    }

    #[test]
    fn report_mode_raises_main_only_when_asked_explicitly() {
        assert_eq!(main_priority(None, 0, true), None);
        assert_eq!(main_priority(Some(" "), 0, true), None);
        assert_eq!(main_priority(Some("1"), 0, true), Some(1));
        assert_eq!(main_priority(Some("on"), 0, true), Some(1));
    }

    #[test]
    fn descriptor_wait_flag_defaults_on_and_zero_turns_it_off() {
        for raw in [None, Some(""), Some("1"), Some("on")] {
            assert!(default_on(raw), "{raw:?}");
        }
        for raw in ["0", " off ", "false", "no"] {
            assert!(!default_on(Some(raw)), "{raw}");
        }
    }

    #[test]
    fn descriptor_wait_acts_only_on_the_learned_main_thread() {
        assert!(!acts_on(0, 0));
        assert!(!acts_on(0, 7));
        assert!(!acts_on(7, 8));
        assert!(acts_on(7, 7));
    }

    #[test]
    fn descriptor_wait_call_is_inside_the_verified_body() {
        let at = DESC_WAIT_CALL - DESC_WAIT_FN;
        assert_eq!(DESC_WAIT_BODY[at..at + 5], DESC_WAIT_CALL_BYTES);
        let rel = i32::from_le_bytes(DESC_WAIT_CALL_BYTES[1..].try_into().unwrap());
        assert_eq!((DESC_WAIT_CALL as i64 + 5 + i64::from(rel)) as usize, WAIT_THUNK);
    }
}
