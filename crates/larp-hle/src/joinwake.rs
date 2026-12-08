//! `LARP_JOIN_WAKE=1|all|report|0` (default `1`; `0`/`off` disables: nothing
//! placed, behaviour unchanged): when the title's main thread enters a
//! task-graph join (`TaskGraph_WaitAndReset` `0x145098940`) whose graph is not
//! done, sleeping job workers are woken for the work queued in their pools
//! instead of leaving that work to the workers the title happened to signal.
//!
//! Ported from Gimzzy larp v4.0.4 (`joinwake.rs`) with ButterCreme hardening:
//! - Uses ButterCreme's 256-bit YMM-safe `larp_loader::callhook::hook_entry`.
//! - Zero startup `thread::sleep` TSC calibration (uses `Instant` only when
//!   duration telemetry is active).
//! - In default Release live mode (`1`/`all` without `LARP_JOIN_WAKE_STATS=1`
//!   or `diagnostics`), skips the `WAIT_END` hook, timestamp reads, and 5 s
//!   background logging thread so hot-path overhead is minimal.
//! - Verifies the executable BLAKE3 hash and all 8 code sites byte-for-byte
//!   before patching a single byte.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use larp_loader::callhook::{self, Regs};
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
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

const WAIT_END: usize = 0x0509_8990;
const WAIT_END_BYTES: [u8; 7] = [0xc7, 0x41, 0x48, 0x00, 0x00, 0x00, 0x00];
const WAIT_END_AFTER: [u8; 2] = [0xeb, 0xb3];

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
const SIGNAL_PENDING: usize = 0x04da_4200;
const SIGNAL_BYTES: [u8; 60] = [
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x89, 0xd6, 0x48, 0x89, 0xcf, 0x83, 0xc6, 0x0f, 0xc1, 0xee,
    0x04, 0x89, 0xf2, 0xe8, 0x28, 0x00, 0x00, 0x00, 0x2b, 0x77, 0x14, 0x85, 0xf6, 0x7e, 0x09, 0x48,
    0x8b, 0x4f, 0x28, 0x48, 0x85, 0xc9, 0x75, 0x07, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xc3, 0x89,
    0xf2, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xe9, 0x04, 0x00, 0x00, 0x00,
];
const WAKE_WORKERS: usize = 0x04da_4240;
const WAKE_BYTES: [u8; 150] = [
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
static MARK_US: AtomicU64 = AtomicU64::new(12_000);
static SEEN_MADE: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];

struct Counters {
    joins: AtomicU64,
    queued0: AtomicU64,
    queued_any: AtomicU64,
    could_help: AtomicU64,
    wake_calls: AtomicU64,
    woken: [AtomicU64; 2],
    woken_spill: AtomicU64,
    would_wake: AtomicU64,
    under_woke: AtomicU64,
    over_woke: AtomicU64,
    under_not: AtomicU64,
    over_not: AtomicU64,
    us_total: AtomicU64,
    ended: AtomicU64,
    longest_us: AtomicU64,
    bad_pool: AtomicU64,
    bad_link: AtomicU64,
    nested: AtomicU64,
    before_main: AtomicU64,
}

static C: Counters = Counters {
    joins: AtomicU64::new(0),
    queued0: AtomicU64::new(0),
    queued_any: AtomicU64::new(0),
    could_help: AtomicU64::new(0),
    wake_calls: AtomicU64::new(0),
    woken: [AtomicU64::new(0), AtomicU64::new(0)],
    woken_spill: AtomicU64::new(0),
    would_wake: AtomicU64::new(0),
    under_woke: AtomicU64::new(0),
    over_woke: AtomicU64::new(0),
    under_not: AtomicU64::new(0),
    over_not: AtomicU64::new(0),
    us_total: AtomicU64::new(0),
    ended: AtomicU64::new(0),
    longest_us: AtomicU64::new(0),
    bad_pool: AtomicU64::new(0),
    bad_link: AtomicU64::new(0),
    nested: AtomicU64::new(0),
    before_main: AtomicU64::new(0),
};

thread_local! {
    /// Active join when duration tracking is enabled: (graph, start_instant, woke).
    static OPEN: Cell<(u64, Option<Instant>, bool)> = const { Cell::new((0, None, false)) };
}

fn mode() -> Mode {
    match MODE.load(Relaxed) {
        1 => Mode::Report,
        2 => Mode::Queued,
        3 => Mode::All,
        _ => Mode::Off,
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct PoolState {
    n: u32,
    busy: u32,
    queued: u32,
}

fn pool_addr(i: usize) -> usize {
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
fn compute_wake_ask(m: Mode, p: PoolState) -> (u32, u32) {
    let ask = match m {
        Mode::All => p.n,
        _ => p.busy.saturating_add(p.queued).min(p.n),
    };
    let wake = ask.saturating_sub(p.busy);
    (ask, wake)
}

fn state(i: usize) -> Option<PoolState> {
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

fn title_wake(pool: usize, ask: u32) {
    // SAFETY: `Job_PoolWakeWorkers` bytes were verified whole at install;
    // `pool` was validated by `state()`.
    unsafe {
        let f: WakeFn = std::mem::transmute::<usize, WakeFn>(BASE.load(Relaxed) + WAKE_WORKERS);
        f(pool as u64, ask);
    }
}

// ---- hooks ----

unsafe extern "C" fn wait_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers.
    let (graph, ret) = unsafe { ((*regs).rcx, (*regs).ret) };
    if graph == 0 {
        return;
    }
    // SAFETY: a plain Win32 query.
    let tid = unsafe { GetCurrentThreadId() };
    let main = MAIN_TID.load(Relaxed);
    if main == 0 {
        let ret_off = ret.wrapping_sub(BASE.load(Relaxed) as u64);
        if ret_off == MAIN_JOIN_RET {
            MAIN_TID.store(tid, Relaxed);
        } else {
            // SAFETY: title is about to read graph+0x48 and +0xb0.
            let (count, nodes) = unsafe {
                (
                    ((graph + 0x48) as *const u32).read_volatile(),
                    ((graph + 0xb0) as *const u32).read_volatile(),
                )
            };
            if count != 0 && nodes != 0 {
                C.before_main.fetch_add(1, Relaxed);
            }
            return;
        }
    } else if main != tid {
        return;
    }

    // SAFETY: title is about to read graph+0x48; +0xb0 is in the same graph object.
    let (count, nodes) = unsafe {
        (
            ((graph + 0x48) as *const u32).read_volatile(),
            ((graph + 0xb0) as *const u32).read_volatile(),
        )
    };
    if count == 0 || nodes == 0 {
        return;
    }

    let track = TRACK_STATS.load(Relaxed);
    let started = if track { Some(Instant::now()) } else { None };
    let m = mode();

    // Guard our Rust inspection; invoke the title's wake loop outside catch_unwind.
    let plan: [(usize, u32); 3] = crate::hookguard::guard("join wake (LARP_JOIN_WAKE) at a join", || {
        C.joins.fetch_add(1, Relaxed);
        if track && OPEN.try_with(|o| o.get().0).unwrap_or(0) != 0 {
            C.nested.fetch_add(1, Relaxed);
        }
        let mut plan = [(0usize, 0u32); 3];
        let s: [Option<PoolState>; 2] = [state(0), state(1)];
        for i in 0..2 {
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
        for i in 0..2 {
            if let Some(p) = s[i] {
                let (ask, wake) = compute_wake_ask(m, p);
                if m == Mode::Report {
                    let (_, would) = compute_wake_ask(Mode::Queued, p);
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
                                let ask = q.busy.saturating_add(excess).min(q.n);
                                let wake = ask.saturating_sub(q.busy);
                                if wake > 0 {
                                    if k == 1 && plan[1].0 != 0 {
                                        plan[1].1 = plan[1].1.max(ask);
                                    } else {
                                        plan[2] = (link, ask);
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
    });

    let mut woke = false;
    if m.wakes() {
        for &(pool, ask) in plan.iter().filter(|p| p.0 != 0) {
            C.wake_calls.fetch_add(1, Relaxed);
            title_wake(pool, ask);
            woke = true;
        }
    }
    if track {
        let _ = OPEN.try_with(|o| o.set((graph, started, woke)));
    }
}

unsafe extern "C" fn wait_ended(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers.
    let graph = unsafe { (*regs).rcx };
    let Ok(open) = OPEN.try_with(Cell::get) else { return };
    if open.0 == 0 || open.0 != graph {
        return;
    }
    let _ = OPEN.try_with(|o| o.set((0, None, false)));
    let Some(t0) = open.1 else { return };
    let us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
    crate::hookguard::guard("join wake (LARP_JOIN_WAKE) at a join's end", || {
        let over = us >= MARK_US.load(Relaxed);
        let c = match (open.2, over) {
            (true, false) => &C.under_woke,
            (true, true) => &C.over_woke,
            (false, false) => &C.under_not,
            (false, true) => &C.over_not,
        };
        c.fetch_add(1, Relaxed);
        C.ended.fetch_add(1, Relaxed);
        C.us_total.fetch_add(us, Relaxed);
        C.longest_us.fetch_max(us, Relaxed);
    });
}

// ---- install & reporting ----

unsafe fn verify_all_sites(base: usize) -> bool {
    let checks: [(&str, usize, &[u8]); 9] = [
        ("Job_CreatePoolN", CREATE_POOL, &CREATE_POOL_BYTES),
        ("Job_PoolPop", POOL_POP, &POOL_POP_BYTES),
        ("Job_QueueEmpty", QUEUE_EMPTY, &QUEUE_EMPTY_BYTES),
        ("Job_QueuePop", QUEUE_POP, &QUEUE_POP_BYTES),
        ("Job_PoolSignalPending", SIGNAL_PENDING, &SIGNAL_BYTES),
        ("Job_PoolWakeWorkers", WAKE_WORKERS, &WAKE_BYTES),
        ("TaskGraph_WaitAndReset", WAIT_RESET, &WAIT_RESET_PROLOGUE),
        ("TaskGraph_WaitAndReset end", WAIT_END, &WAIT_END_BYTES),
        ("TaskGraph_WaitAndReset end+7", WAIT_END + WAIT_END_BYTES.len(), &WAIT_END_AFTER),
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
    let m = parse_mode(std::env::var("LARP_JOIN_WAKE").ok().as_deref());
    if m == Mode::Off {
        tracing::info!("join wake (LARP_JOIN_WAKE=0): off");
        return;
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
    if let Some(v) = std::env::var("LARP_JOIN_WAKE_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        MARK_US.store(v.clamp(1, 1000) * 1000, Relaxed);
    }
    let track = stats_requested(m);
    if track {
        // SAFETY: bytes verified above; no title threads running.
        if let Err(e) = unsafe { callhook::hook_entry(base + WAIT_END, &WAIT_END_BYTES, wait_ended) } {
            tracing::warn!("join wake: failed to hook WAIT_END ({e}); nothing placed");
            return;
        }
    }
    // SAFETY: bytes verified above; no title threads running.
    if let Err(e) = unsafe { callhook::hook_entry(base + WAIT_RESET, &WAIT_RESET_PROLOGUE, wait_entered) } {
        tracing::warn!("join wake: failed to hook TaskGraph_WaitAndReset ({e}); nothing placed");
        return;
    }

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
    tracing::info!(
        "join wake (LARP_JOIN_WAKE={}, stats={}): hooked TaskGraph_WaitAndReset 0x145098940{}",
        m.text(),
        if track { "on" } else { "off" },
        if track { " + end 0x145098990" } else { "" },
    );

    if track {
        let _ = std::thread::Builder::new().name("larp-join-wake".into()).spawn(|| {
            // SAFETY: lowering our own telemetry thread priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            let mut before = take();
            loop {
                std::thread::sleep(Duration::from_secs(5));
                let now = take();
                let d: Vec<u64> = now.iter().zip(before.iter()).map(|(a, b)| a.wrapping_sub(*b)).collect();
                before = now;
                if std::panic::catch_unwind(|| log_line(&d, ": 5 s", None)).is_err() {
                    return;
                }
            }
        });
    }
}

const N: usize = 19;

fn take() -> [u64; N] {
    [
        C.joins.load(Relaxed),
        C.queued0.load(Relaxed),
        C.queued_any.load(Relaxed),
        C.could_help.load(Relaxed),
        C.wake_calls.load(Relaxed),
        C.woken[0].load(Relaxed),
        C.woken[1].load(Relaxed),
        C.woken_spill.load(Relaxed),
        C.would_wake.load(Relaxed),
        C.under_woke.load(Relaxed),
        C.over_woke.load(Relaxed),
        C.under_not.load(Relaxed),
        C.over_not.load(Relaxed),
        C.us_total.load(Relaxed),
        C.ended.load(Relaxed),
        C.bad_pool.load(Relaxed),
        C.bad_link.load(Relaxed),
        C.nested.load(Relaxed),
        C.before_main.load(Relaxed),
    ]
}

fn log_line(d: &[u64], when: &str, longest_us: Option<u64>) {
    let m = mode();
    let mark_ms = MARK_US.load(Relaxed) / 1000;
    let wakes = match m {
        Mode::Report => format!("report only: would wake {} workers", d[8]),
        _ => format!(
            "wake calls {}, workers woken {} (pool0 {}, pool1 {}, spill {})",
            d[4],
            d[5] + d[6] + d[7],
            d[5],
            d[6],
            d[7]
        ),
    };
    let longest = longest_us
        .map(|l| format!(", longest {:.1} ms", l as f64 / 1000.0))
        .unwrap_or_default();
    let mean_ms = if d[14] > 0 {
        d[13] as f64 / d[14] as f64 / 1000.0
    } else {
        0.0
    };
    tracing::info!(
        "join wake (LARP_JOIN_WAKE={}, mark {mark_ms} ms){when}: joins {} (q0 {}, q_any {}, could_help {}); \
         {wakes}; ended under/over {}/{} (woke {}/{}, not {}/{}), mean {:.2} ms{longest}; \
         MUST BE ZERO: bad_pool {}, bad_link {}, nested {}; before_main {}",
        m.text(),
        d[0],
        d[1],
        d[2],
        d[3],
        d[9] + d[11],
        d[10] + d[12],
        d[9],
        d[10],
        d[11],
        d[12],
        mean_ms,
        d[15],
        d[16],
        d[17],
        d[18],
    );
}

/// Logs the cumulative summary at process exit when active.
pub fn at_exit() {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let snap = take();
    if TRACK_STATS.load(Relaxed) || snap[15] > 0 || snap[16] > 0 || snap[17] > 0 {
        log_line(&snap, ": summary at exit", Some(C.longest_us.load(Relaxed)));
    } else {
        tracing::info!(
            "join wake (LARP_JOIN_WAKE={}): exit summary: joins {}, wake_calls {}, woken {} (pool0 {}, pool1 {}, spill {}); bad_pool=0 bad_link=0 nested=0",
            mode().text(),
            snap[0],
            snap[4],
            snap[5] + snap[6] + snap[7],
            snap[5],
            snap[6],
            snap[7],
        );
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
}
