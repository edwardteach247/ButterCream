// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
// Task-graph join periodic watcher (`RAVANA_JOIN_WATCH`) after ravana (`46-ravana 91b961ce`,
// Sandakelum Senevirathna), GPL-3.0-or-later.

//! `LARP_JOIN_WAKE=1|all|report|0` (default `1`; `0`/`off` disables: nothing
//! placed, behaviour unchanged): when the title's main thread enters a
//! task-graph join (`TaskGraph_WaitAndReset`, `rvadb::hle::joinwake::WAIT_RESET`)
//! whose graph is not done, sleeping job workers are woken for the work queued
//! in their pools instead of leaving that work to the workers the title happened
//! to signal.
//!
//! Ported from Gimzzy larp v4.0.4 (`joinwake.rs`) with ButterCream hardening:
//! - Uses a direct `larp_loader::detour` Win64 wrapper with a `.pdata`-registered
//!   leaf trampoline on `TaskGraph_WaitAndReset` (`WAIT_RESET`) so `CALL`/`RET`
//!   stay balanced (zero RSB poisoning) while preserving exact caller return
//!   address identity (`MAIN_JOIN_RET`) and nested `LARP_JOIN_WAKE_PENDING` depth.
//! - Hooks ONLY `TaskGraph_WaitAndReset` function entry (`WAIT_RESET`), never
//!   the mid-function `WAIT_END` (`RVA 0x0509_8990`) whose 16-byte-aligned stack
//!   caused 8-byte misalignment GPFs (`0xC0000005`) under `callhook::hook_entry`
//!   (`27-cnf-kittygasm b856123`).
//! - Verifies the executable BLAKE3 hash and all 7 code sites byte-for-byte
//!   before patching a single byte, and guards all pointer derefs inside `hookguard`.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::time::{Duration, Instant};

use larp_loader::callhook::{self, Regs};
use larp_titledb::rvadb::{
    self,
    hle::joinwake::{
        CREATE_POOL, DESC_WAIT_CALL, DESC_WAIT_FN, MAIN_JOIN_RET, POOL_POP, POOLS, QUEUE_EMPTY,
        QUEUE_POP, RUN_WAIT, WAIT_RESET, WAIT_THUNK,
    },
};
pub(crate) use larp_titledb::rvadb::hle::joinwake::{SIGNAL_PENDING, WAKE_WORKERS};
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

// ---- places (image offsets, build b99f876b; RVAs live in larp_titledb::rvadb::hle::joinwake) ----

const WAIT_RESET_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
/// `TaskGraph_RunAndWait` (`RVA 0x0509_b3e0..0x0509_b890`): `push r15; push r14; push r13`
/// (`UNWIND_INFO ver=1 flags=0 prolog=0x19 codes=10`, zero RIP-relative, 1-arg `rcx`).
const RUN_WAIT_PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];

const CREATE_POOL_BYTES: [u8; 21] = [
    0x89, 0xc8, 0x49, 0x89, 0xd0, 0x89, 0xca, 0x48, 0x8d, 0x0d, 0x42, 0x32, 0x99, 0x01, 0x48, 0xc1, 0xe0, 0x06,
    0x48, 0x01, 0xc1,
];
const POOL_POP_BYTES: [u8; 33] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x63, 0x79, 0x18, 0x48, 0x85, 0xff, 0x78, 0x44, 0x48, 0x69,
    0xdf, 0x08, 0x60, 0x00, 0x00, 0x48, 0x89, 0xce, 0x48, 0xff, 0xc7, 0x48, 0x8b, 0x4e, 0x08,
];
const QUEUE_EMPTY_BYTES: [u8; 11] = [0x8b, 0x01, 0x8b, 0x49, 0x04, 0x39, 0xc8, 0x0f, 0x94, 0xc0, 0xc3];
const QUEUE_POP_BYTES: [u8; 15] = [
    0x8b, 0x41, 0x04, 0x41, 0x89, 0xc0, 0x89, 0xc2, 0x41, 0x81, 0xe0, 0xff, 0x07, 0x00, 0x00,
];
pub(crate) const SIGNAL_BYTES: [u8; 60] = [
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x89, 0xd6, 0x48, 0x89, 0xcf, 0x83, 0xc6, 0x0f, 0xc1, 0xee,
    0x04, 0x89, 0xf2, 0xe8, 0x28, 0x00, 0x00, 0x00, 0x2b, 0x77, 0x14, 0x85, 0xf6, 0x7e, 0x09, 0x48,
    0x8b, 0x4f, 0x28, 0x48, 0x85, 0xc9, 0x75, 0x07, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xc3, 0x89,
    0xf2, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xe9, 0x04, 0x00, 0x00, 0x00,
];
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

/// Descriptor wait (`DESC_WAIT_FN`) pre-wake call site (`DESC_WAIT_CALL`, W9C+-4 `LARP_JOINWAKE_5DF640`).
const DESC_WAIT_BODY: [u8; 81] = [
    0x56, 0x48, 0x83, 0xec, 0x20, 0x41, 0x0f, 0xb6, 0xc0, 0x48, 0x8d, 0x04, 0x80, 0x83, 0x7c, 0x81,
    0x08, 0x00, 0x78, 0x37, 0x8a, 0x44, 0x81, 0x10, 0x84, 0xc0, 0x78, 0x2f, 0x0f, 0xb6, 0xc0, 0x48,
    0x89, 0xd6, 0xc1, 0xe0, 0x04, 0x8b, 0x0c, 0x02, 0x85, 0xc9, 0x74, 0x1f, 0x48, 0x01, 0xc6, 0xb9,
    0x00, 0x00, 0x00, 0x80, 0xf0, 0x0f, 0xc1, 0x0e, 0x85, 0xc9, 0x74, 0x09, 0x48, 0x8b, 0x4e, 0x08,
    0xe8, 0x8b, 0x8e, 0xb9, 0xff, 0xc7, 0x06, 0x00, 0x00, 0x00, 0x00, 0x48, 0x83, 0xc4, 0x20, 0x5e,
    0xc3,
];
const DESC_WAIT_CALL_BYTES: [u8; 5] = [0xe8, 0x8b, 0x8e, 0xb9, 0xff];
const WAIT_THUNK_BYTES: [u8; 12] = [0xba, 0xff, 0xff, 0xff, 0xff, 0x48, 0xff, 0x25, 0x44, 0xb6, 0x61, 0x06];

/// Stride of each of the four pool objects starting at `POOLS`.
const POOL_STRIDE: usize = 0x40;

// ---- state ----

static MODE: AtomicU32 = AtomicU32::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static TRACK_STATS: AtomicBool = AtomicBool::new(false);
static POOLS_OK: AtomicBool = AtomicBool::new(false);
static BASE: AtomicUsize = AtomicUsize::new(0);
static MAIN_TID: AtomicU32 = AtomicU32::new(0);
static DESC_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Trampoline to the original `TaskGraph_WaitAndReset` (`WAIT_RESET`) placed via
/// `larp_loader::detour` (balanced `CALL`/`RET`, zero RSB poisoning).
static WAIT_RESET_ORIG: AtomicUsize = AtomicUsize::new(0);
/// Trampoline to the original `TaskGraph_RunAndWait` (`RUN_WAIT`, `BNT-073`).
static RUN_WAIT_ORIG: AtomicUsize = AtomicUsize::new(0);

// ---- `BNT-073` lock-free 8-slot `TaskGraph_RunAndWait` tracker (0 alloc, 0 mutex) ----

const RUN_WAIT_SLOTS: usize = 8;
const RW_EMPTY: u8 = 0;
const RW_FILLING: u8 = 1;
const RW_ACTIVE: u8 = 2;
const RW_MAX_RACE_LOGS: u64 = 16;

struct RunWaitSlot {
    state: AtomicU8,
    told: AtomicBool,
    tid: AtomicU32,
    graph: AtomicUsize,
    caller_ret: AtomicU64,
    entered_ms: AtomicU64,
}

impl RunWaitSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(RW_EMPTY),
            told: AtomicBool::new(false),
            tid: AtomicU32::new(0),
            graph: AtomicUsize::new(0),
            caller_ret: AtomicU64::new(0),
            entered_ms: AtomicU64::new(0),
        }
    }
}

struct RunWaitTracker {
    slots: [RunWaitSlot; RUN_WAIT_SLOTS],
    races: AtomicU64,
    overdue: AtomicU64,
}

impl RunWaitTracker {
    const fn new() -> Self {
        Self {
            slots: [const { RunWaitSlot::new() }; RUN_WAIT_SLOTS],
            races: AtomicU64::new(0),
            overdue: AtomicU64::new(0),
        }
    }

    fn enter(&self, graph: usize, tid: u32, caller_ret: u64, now_ms: u64) -> (Option<usize>, Option<(u32, u64, bool)>) {
        let mut mine = None;
        for (idx, s) in self.slots.iter().enumerate() {
            if s.state.load(Relaxed) == RW_EMPTY
                && s.state.compare_exchange(RW_EMPTY, RW_FILLING, Acquire, Relaxed).is_ok()
            {
                s.tid.store(tid, Relaxed);
                s.graph.store(graph, Relaxed);
                s.caller_ret.store(caller_ret, Relaxed);
                s.entered_ms.store(now_ms, Relaxed);
                s.told.store(false, Relaxed);
                s.state.store(RW_ACTIVE, Release);
                mine = Some(idx);
                break;
            }
        }
        let mut conflict = None;
        for (idx, s) in self.slots.iter().enumerate() {
            if Some(idx) == mine || s.state.load(Acquire) != RW_ACTIVE {
                continue;
            }
            if s.graph.load(Relaxed) == graph && s.state.load(Acquire) == RW_ACTIVE {
                let other_tid = s.tid.load(Relaxed);
                let other_ret = s.caller_ret.load(Relaxed);
                if s.state.load(Acquire) == RW_ACTIVE && s.graph.load(Relaxed) == graph {
                    self.races.fetch_add(1, Relaxed);
                    conflict = Some((other_tid, other_ret, other_tid == tid));
                    break;
                }
            }
        }
        (mine, conflict)
    }

    fn leave(&self, slot_idx: usize) {
        let s = &self.slots[slot_idx];
        s.graph.store(0, Relaxed);
        s.told.store(false, Relaxed);
        s.state.store(RW_EMPTY, Release);
    }

    fn take_overdue(&self, now_ms: u64, threshold_ms: u64) -> [(usize, u32, u64, u64); RUN_WAIT_SLOTS] {
        let mut out = [(0usize, 0u32, 0u64, 0u64); RUN_WAIT_SLOTS];
        for (idx, s) in self.slots.iter().enumerate() {
            if s.state.load(Acquire) != RW_ACTIVE {
                continue;
            }
            let entered = s.entered_ms.load(Relaxed);
            let elapsed = now_ms.saturating_sub(entered);
            if elapsed < threshold_ms {
                continue;
            }
            let graph = s.graph.load(Relaxed);
            let tid = s.tid.load(Relaxed);
            let ret = s.caller_ret.load(Relaxed);
            if graph != 0
                && s.state.load(Acquire) == RW_ACTIVE
                && s.graph.load(Relaxed) == graph
                && !s.told.swap(true, Relaxed)
            {
                self.overdue.fetch_add(1, Relaxed);
                out[idx] = (graph, tid, ret, elapsed);
            }
        }
        out
    }
}

static RUN_WAIT_TRACKER: RunWaitTracker = RunWaitTracker::new();
static RUN_WAIT_EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn run_wait_now_ms() -> u64 {
    let origin = RUN_WAIT_EPOCH.get_or_init(Instant::now);
    u64::try_from(origin.elapsed().as_millis()).unwrap_or(u64::MAX)
}

struct RunWaitSlotGuard(Option<usize>);

impl Drop for RunWaitSlotGuard {
    fn drop(&mut self) {
        if let Some(idx) = self.0.take() {
            RUN_WAIT_TRACKER.leave(idx);
        }
    }
}

#[cfg(test)]
thread_local! {
    static TEST_RUN_WAIT_RET: Cell<u64> = const { Cell::new(0) };
}

thread_local! {
    /// Active nested `TaskGraph_WaitAndReset` join depth on this thread when
    /// `LARP_JOIN_WAKE_PENDING=1`; closes the join when the outermost call returns.
    static JOIN_OPEN_DEPTH: Cell<u32> = const { Cell::new(0) };
    #[cfg(test)]
    static TEST_LAST_RET: Cell<u64> = const { Cell::new(0) };
}
static SEEN_MADE: [AtomicBool; 4] = [
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
];

/// Bit 31 set by the title's join on `graph+0x48` while waiting on the graph event.
const WAITER: u32 = 0x8000_0000;
/// Watcher polling interval while the title's main thread is inside a join.
const WATCH_EVERY: Duration = Duration::from_millis(1);
/// Duration after which a waiting join is logged once with graph + pool state.
const OVERDUE: Duration = Duration::from_secs(2);

/// Active join serial being waited on by the main thread (`0` when not waiting).
static JOINING: AtomicU64 = AtomicU64::new(0);
/// Graph pointer for the currently watched join.
static WATCH_GRAPH: AtomicUsize = AtomicUsize::new(0);
/// Background 1 ms join watcher thread handle, once started.
static WATCHER: OnceLock<std::thread::Thread> = OnceLock::new();

/// Extracts unfinished task count from `graph+0x48`, masking off [`WAITER`].
const fn unfinished_of(word: u32) -> u32 {
    word & !WAITER
}

/// Parses `RAVANA_JOIN_WATCH` (or fallback `LARP_JOIN_WATCH`): ON unless `0`/`off`/`false`/`no`.
#[cfg(test)]
fn parse_watch_enabled(ravana: Option<&str>, larp: Option<&str>) -> bool {
    if ravana.is_some() {
        default_on(ravana)
    } else {
        default_on(larp)
    }
}

fn watch_enabled() -> bool {
    default_on(std::env::var("LARP_JOIN_WATCH").ok().as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Watch {
    join: u64,
    since: Instant,
    counted: bool,
    told: bool,
}

impl Watch {
    const fn new(now: Instant) -> Self {
        Self {
            join: 0,
            since: now,
            counted: false,
            told: false,
        }
    }

    fn of(self, join: u64, now: Instant) -> Self {
        if join == self.join {
            self
        } else {
            Self {
                join,
                ..Self::new(now)
            }
        }
    }

    fn overdue(&self, now: Instant) -> bool {
        !self.told && now.saturating_duration_since(self.since) >= OVERDUE
    }
}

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
    watched: AtomicU64,
    rewoken: AtomicU64,
    rewoken_workers: AtomicU64,
    overdue: AtomicU64,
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
    watched: AtomicU64::new(0),
    rewoken: AtomicU64::new(0),
    rewoken_workers: AtomicU64::new(0),
    overdue: AtomicU64::new(0),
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

/// Descriptor wait (`DESC_WAIT_CALL`) with pre-wake policy on `title-main`.
///
/// # Safety
/// The descriptor wait hook is installed and the guest handle is valid.
pub unsafe extern "system" fn desc_wait(handle: usize) -> u32 {
    if DESC_ACTIVE.load(Relaxed) {
        desc_entered();
    }
    unsafe {
        let wait = std::mem::transmute::<usize, WaitThunk>(rvadb::resolve_rva(BASE.load(Relaxed), WAIT_THUNK));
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
    let body = unsafe { std::slice::from_raw_parts(rvadb::resolve_rva(base, DESC_WAIT_FN) as *const u8, DESC_WAIT_BODY.len()) };
    let thunk = unsafe { std::slice::from_raw_parts(rvadb::resolve_rva(base, WAIT_THUNK) as *const u8, WAIT_THUNK_BYTES.len()) };
    if body != DESC_WAIT_BODY || thunk != WAIT_THUNK_BYTES {
        tracing::warn!(
            at = format_args!("{:#x}", rvadb::retail_va(DESC_WAIT_CALL)),
            "join wake: descriptor wait did not match expected bytes; not placed"
        );
        return;
    }
    if let Err(e) = unsafe {
        larp_loader::call_site(rvadb::resolve_rva(base, DESC_WAIT_CALL), &DESC_WAIT_CALL_BYTES, hook as *const () as usize)
    } {
        tracing::warn!("join wake: descriptor wait hook not placed ({e})");
        return;
    }
    DESC_ACTIVE.store(true, Relaxed);
    tracing::info!(
        at = format_args!("{:#x}", rvadb::retail_va(DESC_WAIT_CALL)),
        "join wake (LARP_JOINWAKE_5DF640=1): active on descriptor wait (main thread only)"
    );
}

/// Records entry into a tracked `LARP_JOIN_WAKE_PENDING` join on this thread.
fn enter_pending_join() -> bool {
    JOIN_OPEN_DEPTH
        .try_with(|d| {
            d.set(d.get().saturating_add(1));
            true
        })
        .unwrap_or(false)
}

/// Records exit from a tracked `LARP_JOIN_WAKE_PENDING` join on this thread,
/// returning `true` when the outermost nested join finished.
fn leave_pending_join() -> bool {
    JOIN_OPEN_DEPTH
        .try_with(|d| {
            let cur = d.get();
            if cur == 0 {
                return false;
            }
            let next = cur - 1;
            d.set(next);
            next == 0
        })
        .unwrap_or(false)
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

/// RAGE `Job_CreatePoolN` descriptor (`desc` at `rdx`, verified at `RVA 0x01ad_0d60`).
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
    // Extend optional per-worker affinity array so `RVA 0x01ad_0ea5` never reads past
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

/// Computes a watcher wake plan while the main thread sleeps in a join without
/// touching initial-join counters (`W12A-9`).
fn compute_watcher_plan(graph: usize, m: Mode) -> ([(usize, u32); 5], u32) {
    crate::hookguard::guard("join watch (RAVANA_JOIN_WATCH) polling waiting join", || {
        // SAFETY: `graph` was validated as a live user-space aligned pointer by `wait_reset_wrapper`
        // and remains pinned on the main thread's stack until `JOINING` is cleared.
        let (count, nodes) = unsafe {
            (
                ((graph + 0x48) as *const u32).read_volatile(),
                ((graph + 0xb0) as *const u32).read_volatile(),
            )
        };
        if unfinished_of(count) == 0 || nodes == 0 {
            return ([(0usize, 0u32); 5], 0);
        }
        let s: [Option<PoolState>; 4] = [state(0), state(1), state(2), state(3)];
        let fast_logical = crate::cpus::fast_logical();
        let mut plan = [(0usize, 0u32); 5];
        let mut woken = 0u32;
        for i in 0..4 {
            if let Some(p) = s[i] {
                let (ask, wake) = compute_wake_ask_capped(m, p, fast_logical);
                if wake > 0 {
                    plan[i] = (pool_addr(i), ask);
                    woken = woken.saturating_add(wake);
                }
            }
        }
        if m == Mode::Queued
            && let Some(p) = s[0]
        {
            let excess = p.busy.saturating_add(p.queued).saturating_sub(p.n);
            if excess > 0 {
                // SAFETY: pool 0 object was validated by `state(0)`.
                let link = unsafe { ((pool_addr(0) + 0x28) as *const usize).read_volatile() };
                if link != 0
                    && let Some(k) = (0..4).find(|&k| pool_addr(k) == link)
                    && k != 0
                    && let Some(q) = state(k)
                {
                    let q_cap = q.n.min(u32::try_from(fast_logical.max(1)).unwrap_or(u32::MAX));
                    let ask = q.busy.saturating_add(excess).min(q_cap);
                    let wake = ask.saturating_sub(q.busy);
                    if wake > 0 {
                        if plan[k].0 != 0 {
                            let prev = plan[k].1;
                            if ask > prev {
                                plan[k].1 = ask;
                                woken = woken.saturating_add(ask - prev);
                            }
                        } else {
                            plan[4] = (link, ask);
                            woken = woken.saturating_add(wake);
                        }
                    }
                }
            }
        }
        (plan, woken)
    })
}

fn tell_overdue(graph: usize, waited: Duration) {
    let (unfinished, pools) = crate::hookguard::guard("join watch (RAVANA_JOIN_WATCH) overdue dump", || {
        // SAFETY: `graph` is pinned on the waiting main thread until `JOINING` clears.
        let unfinished = unfinished_of(unsafe { ((graph + 0x48) as *const u32).read_volatile() });
        let pools: Vec<String> = (0..4)
            .map(|i| match state(i) {
                Some(p) => format!("pool{i}: {} busy of {}, {} queued", p.busy, p.n, p.queued),
                None => format!("pool{i}: unread"),
            })
            .collect();
        (unfinished, pools.join("; "))
    });
    tracing::warn!(
        waited_ms = waited.as_millis(),
        unfinished,
        pools = %pools,
        "join watch (RAVANA_JOIN_WATCH): main thread waited in task-graph join past 2 s"
    );
}

fn watch_loop() {
    let mut watch = Watch::new(Instant::now());
    loop {
        let join = JOINING.load(Acquire);
        if join == 0 {
            std::thread::park();
            continue;
        }
        watch = watch.of(join, Instant::now());
        std::thread::sleep(WATCH_EVERY);
        if JOINING.load(Acquire) != join {
            continue;
        }
        let graph = WATCH_GRAPH.load(Acquire);
        if graph == 0 {
            continue;
        }
        let m = mode();
        if m.wakes() {
            let (plan, woken) = compute_watcher_plan(graph, m);
            if woken > 0 {
                for &(pool, ask) in plan.iter().filter(|p| p.0 != 0) {
                    title_wake(pool, ask);
                }
                if !watch.counted {
                    watch.counted = true;
                    C.rewoken.fetch_add(1, Relaxed);
                }
                C.rewoken_workers.fetch_add(u64::from(woken), Relaxed);
            }
        }
        let now = Instant::now();
        if watch.overdue(now) {
            watch.told = true;
            C.overdue.fetch_add(1, Relaxed);
            tell_overdue(graph, now.saturating_duration_since(watch.since));
        }
        poll_run_wait_overdue(run_wait_now_ms());
    }
}

fn poll_run_wait_overdue(now_ms: u64) {
    let thresh = u64::try_from(OVERDUE.as_millis()).unwrap_or(2_000);
    let hits = RUN_WAIT_TRACKER.take_overdue(now_ms, thresh);
    if hits.iter().all(|h| h.0 == 0) {
        return;
    }
    let base = BASE.load(Acquire) as u64;
    for (graph, tid, caller_ret, waited_ms) in hits {
        if graph == 0 {
            continue;
        }
        let (raw_count, event, pools) =
            crate::hookguard::guard("join watch (BNT-073) TaskGraph_RunAndWait overdue dump", || {
                // SAFETY: `graph` validated as user-space aligned ptr and held by active worker slot.
                let (raw_count, event) = unsafe {
                    (
                        ((graph + 0x48) as *const u32).read_volatile(),
                        ((graph + 0x50) as *const usize).read_volatile(),
                    )
                };
                let pools: Vec<String> = (0..4)
                    .map(|i| match state(i) {
                        Some(p) => format!("pool{i}: {} busy of {}, {} queued", p.busy, p.n, p.queued),
                        None => format!("pool{i}: unread"),
                    })
                    .collect();
                (raw_count, event, pools.join("; "))
            });
        tracing::warn!(
            tid,
            graph = format_args!("{graph:#x}"),
            raw_count = format_args!("{raw_count:#010x}"),
            unfinished = unfinished_of(raw_count),
            waiter = (raw_count & WAITER) != 0,
            event = format_args!("{event:#x}"),
            caller_rva = format_args!("{:#x}", caller_ret.wrapping_sub(base)),
            waited_ms,
            pools = %pools,
            "join watch (BNT-073): TaskGraph_RunAndWait (+0x0509_b3e0) blocked past 2 s"
        );
    }
}

fn start_watcher() {
    match std::thread::Builder::new().name("larp-join-watch".into()).spawn(watch_loop) {
        Ok(handle) => {
            let _ = WATCHER.set(handle.thread().clone());
            tracing::info!(
                "join watch (RAVANA_JOIN_WATCH=1): 1 ms watcher active while main thread waits in a join (RAVANA_JOIN_WATCH=0 disables)"
            );
        }
        Err(error) => {
            tracing::warn!(%error, "join watch (RAVANA_JOIN_WATCH): failed to spawn watcher thread");
        }
    }
}

/// Restores the outer watched join (or clears `JOINING` to 0) when `orig(graph)` returns or unwinds.
struct JoinWatchGuard {
    prev_graph: usize,
    prev_joining: u64,
}

impl Drop for JoinWatchGuard {
    fn drop(&mut self) {
        WATCH_GRAPH.store(self.prev_graph, Release);
        JOINING.store(self.prev_joining, Release);
    }
}

// ---- hooks ----

fn wait_pre(graph: u64, ret: u64, tid: u32, main: u32) -> (bool, bool, bool, [(usize, u32); 5]) {
    if main == 0 {
        let ret_off = ret.wrapping_sub(BASE.load(Acquire) as u64);
        if ret_off == MAIN_JOIN_RET {
            if MAIN_TID.compare_exchange(0, tid, Relaxed, Relaxed).is_ok() {
                identify_main();
            }
        } else {
            crate::hookguard::guard("join wake (LARP_JOIN_WAKE) before main", || {
                // SAFETY: `graph` validated by caller; title is about to read graph+0x48 and +0xb0.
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
            return (false, false, false, [(0usize, 0u32); 5]);
        }
    }

    let track = TRACK_STATS.load(Relaxed);
    let m = mode();

    // Guard our Rust inspection (including graph+0x48/+0xb0 reads); invoke the title's wake loop outside catch_unwind.
    let (active_join, plan): (bool, [(usize, u32); 5]) =
        crate::hookguard::guard("join wake (LARP_JOIN_WAKE) at a join", || {
            // SAFETY: `graph` validated by caller; title is about to read graph+0x48 and +0xb0.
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

    let entered_pending = active_join && crate::joinpending::active() && enter_pending_join();
    (active_join, entered_pending, m.wakes(), plan)
}

/// Returns the `.pdata`-registered leaf entry trampoline for
/// `TaskGraph_WaitAndReset` (`RVA 0x0509_8940..0x0509_89a1`).
///
/// Verified against `game_scarlett_master.exe` 1.0.2.1 (`UNWIND_INFO` `flags = 0`):
/// 1-arg Win64 ABI `(rcx = TaskGraph *) -> void`; `rdx` is overwritten at
/// `RVA 0x0509_8953` (`lea rdx, [rip + 0x56]`) and neither `r8`/`r9`/`xmm0..xmm5` nor
/// stack args are read (and the wait path calls `WaitForSingleObject` at
/// `RVA 0x0509_8988` before tail-jumping `[rcx] + 0x40`). Captures the caller's exact
/// return address from `[rsp]` into `rdx` without mutating the stack so `CALL`/`RET`
/// remain paired (zero RSB poisoning) and `MAIN_JOIN_RET` (`+0x67b779`) stays intact.
fn wait_reset_detour_addr() -> Result<usize, &'static str> {
    static ENTRY: OnceLock<Result<usize, &'static str>> = OnceLock::new();
    *ENTRY.get_or_init(|| {
        crate::modules::waits::pdata_stub::emit_leaf_capture_ret(
            wait_reset_wrapper as *const () as usize,
        )
    })
}

/// Direct Win64 wrapper for `TaskGraph_WaitAndReset` (`rcx = graph`, `rdx = caller ret`).
unsafe extern "win64" fn wait_reset_wrapper(graph: u64, ret: u64) -> u64 {
    #[cfg(test)]
    let _ = TEST_LAST_RET.try_with(|c| c.set(ret));
    let orig_addr = WAIT_RESET_ORIG.load(Acquire);
    if orig_addr == 0 {
        std::process::abort();
    }
    // SAFETY: `WAIT_RESET_ORIG` is published with `Release` by `larp_loader::detour` before patching.
    let orig: unsafe extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(orig_addr) };

    // Reject null, kernel/non-canonical, or unaligned graph pointers before any dereference,
    // and skip worker threads immediately once `MAIN_TID` is known.
    let mut entered_pending = false;
    let mut active_join = false;
    if (0x1_0000..0x0000_8000_0000_0000).contains(&graph) && (graph & 7) == 0 {
        // SAFETY: a plain Win32 query.
        let tid = unsafe { GetCurrentThreadId() };
        let main = MAIN_TID.load(Relaxed);
        if main == 0 || main == tid {
            let (active, pending, wakes, plan) = std::panic::catch_unwind(|| wait_pre(graph, ret, tid, main))
                .unwrap_or((false, false, false, [(0usize, 0u32); 5]));
            active_join = active;
            entered_pending = pending;
            if wakes {
                for &(pool, ask) in plan.iter().filter(|p| p.0 != 0) {
                    C.wake_calls.fetch_add(1, Relaxed);
                    title_wake(pool, ask);
                }
            }
        }
    }

    let _watch_guard = if active_join
        && let Some(watcher) = WATCHER.get()
    {
        let prev_graph = WATCH_GRAPH.swap(graph as usize, Release);
        let id = C.watched.fetch_add(1, Relaxed) + 1;
        let prev_joining = JOINING.swap(id, Release);
        watcher.unpark();
        Some(JoinWatchGuard { prev_graph, prev_joining })
    } else {
        None
    };

    // SAFETY: verified 1-arg `TaskGraph_WaitAndReset`; invoked outside `catch_unwind`
    // with balanced `CALL`/`RET` (preserves `rax`).
    let retval = unsafe { orig(graph) };
    drop(_watch_guard);
    if entered_pending {
        let _ = std::panic::catch_unwind(|| {
            if leave_pending_join() {
                crate::joinpending::join_closed();
            }
        });
    }
    retval
}

/// Returns the `.pdata`-registered leaf entry trampoline for sibling
/// `TaskGraph_RunAndWait` (`RVA 0x0509_b3e0..0x0509_b890`, `BNT-073`).
fn run_wait_detour_addr() -> Result<usize, &'static str> {
    static ENTRY: OnceLock<Result<usize, &'static str>> = OnceLock::new();
    *ENTRY.get_or_init(|| {
        crate::modules::waits::pdata_stub::emit_leaf_capture_ret(
            run_wait_wrapper as *const () as usize,
        )
    })
}

/// Direct Win64 wrapper for `TaskGraph_RunAndWait` (`rcx = graph`, `rdx = caller ret`).
unsafe extern "win64" fn run_wait_wrapper(graph: u64, ret: u64) -> u64 {
    #[cfg(test)]
    let _ = TEST_RUN_WAIT_RET.try_with(|c| c.set(ret));
    let orig_addr = RUN_WAIT_ORIG.load(Acquire);
    if orig_addr == 0 {
        std::process::abort();
    }
    // SAFETY: `RUN_WAIT_ORIG` is published with `Release` by `larp_loader::detour` before patching.
    let orig: unsafe extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(orig_addr) };

    let mut slot = RunWaitSlotGuard(None);
    if (0x1_0000..0x0000_8000_0000_0000).contains(&graph) && (graph & 7) == 0 {
        // SAFETY: plain Win32 query.
        let tid = unsafe { GetCurrentThreadId() };
        let (mine, conflict) = RUN_WAIT_TRACKER.enter(graph as usize, tid, ret, run_wait_now_ms());
        slot.0 = mine;
        if let Some((other_tid, other_ret, reentrant)) = conflict {
            let races = RUN_WAIT_TRACKER.races.load(Relaxed);
            if races <= RW_MAX_RACE_LOGS {
                let base = BASE.load(Acquire) as u64;
                tracing::warn!(
                    races,
                    reentrant,
                    tid,
                    other_tid,
                    graph = format_args!("{graph:#x}"),
                    caller_rva = format_args!("{:#x}", ret.wrapping_sub(base)),
                    other_caller_rva = format_args!("{:#x}", other_ret.wrapping_sub(base)),
                    "join watch (BNT-073): concurrent/re-entrant TaskGraph_RunAndWait (+0x0509_b3e0) on same graph"
                );
            }
        }
    }

    // SAFETY: verified 1-arg `TaskGraph_RunAndWait`; invoked outside `catch_unwind` with balanced `CALL`/`RET`.
    let retval = unsafe { orig(graph) };
    drop(slot);
    retval
}

unsafe fn install_run_wait(base: usize) -> bool {
    let addr = rvadb::resolve_rva(base, RUN_WAIT);
    // SAFETY: mapped image at `base`, no title threads running yet.
    let found = unsafe { std::slice::from_raw_parts(addr as *const u8, RUN_WAIT_PROLOGUE.len()) };
    if found != RUN_WAIT_PROLOGUE {
        tracing::warn!(
            "join watch (BNT-073): TaskGraph_RunAndWait at {:#x} mismatch ({found:02x?} != {RUN_WAIT_PROLOGUE:02x?}); skipped",
            rvadb::retail_va(RUN_WAIT)
        );
        return false;
    }
    let stub = match run_wait_detour_addr() {
        Ok(a) => a,
        Err(e) => {
            tracing::warn!("join watch (BNT-073): failed to emit .pdata trampoline ({e}); skipped");
            return false;
        }
    };
    let _ = RUN_WAIT_EPOCH.get_or_init(Instant::now);
    // SAFETY: 6-byte prologue verified above, zero RIP-relative, no title threads running.
    match unsafe { larp_loader::detour(addr, &RUN_WAIT_PROLOGUE, &[], stub, &RUN_WAIT_ORIG) } {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!("join watch (BNT-073): failed to hook TaskGraph_RunAndWait ({e}); skipped");
            false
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
                rvadb::retail_va(off)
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
    BASE.store(base, Release);
    // SAFETY: mapped image at `base`, no title threads running.
    if !unsafe { verify_all_sites(base) } {
        return;
    }
    let track = stats_requested(m) || want_pending;
    // Only hook function entry `TaskGraph_WaitAndReset` (`WAIT_RESET`); never hook
    // mid-function `WAIT_END` (its 16B-aligned stack caused 8B misalignment GPFs, `b856123`).
    // `WAIT_RESET_PROLOGUE` is `push rsi; sub rsp, 0x20` (5 whole bytes, zero RIP-relative).
    // SAFETY: bytes verified above; no title threads running; `BASE` is already published.
    let detour_stub = match wait_reset_detour_addr() {
        Ok(addr) => addr,
        Err(e) => {
            tracing::warn!("join wake: failed to emit .pdata trampoline ({e}); nothing placed");
            return;
        }
    };
    if let Err(e) = unsafe {
        larp_loader::detour(
            rvadb::resolve_rva(base, WAIT_RESET),
            &WAIT_RESET_PROLOGUE,
            &[],
            detour_stub,
            &WAIT_RESET_ORIG,
        )
    } {
        tracing::warn!("join wake: failed to hook TaskGraph_WaitAndReset ({e}); nothing placed");
        return;
    }
    // Wave C.2 (Wall V2-2): Hook `Job_CreatePoolN` (`+0x582cab0`, first 5 bytes
    // `89 C8 49 89 D0`, zero RIP-relative) to scale RAGE's internal job pools
    // above Xbox's 7-core topology on >= 24T CPUs (no-op on <= 16T CPUs).
    if let Err(e) = unsafe { callhook::hook_entry_int(base + CREATE_POOL, &CREATE_POOL_BYTES[..5], on_create_pool) } {
        tracing::warn!("job pool scaling: failed to hook Job_CreatePoolN ({e}); keeping stock pool sizes");
    }
    // Stage 3.4: Proactive worker wake (default ON when waking and
    // `LARP_JOIN_WAKE_PENDING` is off): retail `Job_PoolSignalPending` (`+0x4da4200`)
    // computes `ask = (pending + 15) >> 4`. When `LARP_JOIN_WAKE_PENDING=1`, keep the
    // retail divisor so `joinpending`'s exact `16 * want` scaling matches unmodified bytes.
    let pending_ready = want_pending;
    let proactive = m.wakes() && !pending_ready;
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
    if m.wakes() {
        if watch_enabled() {
            start_watcher();
        } else {
            tracing::info!("join watch (RAVANA_JOIN_WATCH=0): disabled");
        }
    }
    let run_wait_ok = unsafe { install_run_wait(base) };
    tracing::info!(
        "join wake (LARP_JOIN_WAKE={}, stats={}, pools=4, proactive_signal={}, pending_hook={}, desc_wait={}, watch={}, run_wait_watch={}): hooked TaskGraph_WaitAndReset {:#x}",
        m.text(),
        if track { "on" } else { "off" },
        proactive_ok,
        crate::joinpending::active(),
        descriptor_wait_installed(),
        WATCHER.get().is_some(),
        run_wait_ok,
        rvadb::retail_va(WAIT_RESET),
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

const N: usize = 18;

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
        C.watched.load(Relaxed),
        C.rewoken.load(Relaxed),
        C.rewoken_workers.load(Relaxed),
        C.overdue.load(Relaxed),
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
         {wakes}; watch(watched {}, rewoken {}, rewoken_workers {}, overdue {}); \
         MUST BE ZERO: bad_pool {}, bad_link {}; before_main {}",
        m.text(),
        d[0],
        d[1],
        d[2],
        d[3],
        d[14],
        d[15],
        d[16],
        d[17],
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
            "join wake (LARP_JOIN_WAKE={}): exit summary: joins {}, wake_calls {}, woken {} (pool0 {}, pool1 {}, pool2 {}, pool3 {}, spill {}), desc_waits {} (wakes {}), watch(watched {}, rewoken {}, rewoken_workers {}, overdue {}); bad_pool=0 bad_link=0",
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
            snap[14],
            snap[15],
            snap[16],
            snap[17],
        );
    }
    if let Some(pnow) = crate::joinpending::counts() {
        crate::joinpending::line(&pnow, &[0; crate::joinpending::KINDS], snap[0], ": summary at exit");
    }
    let rw_races = RUN_WAIT_TRACKER.races.load(Relaxed);
    let rw_overdue = RUN_WAIT_TRACKER.overdue.load(Relaxed);
    if rw_races > 0 || rw_overdue > 0 {
        tracing::warn!(
            rw_races,
            rw_overdue,
            "join watch (BNT-073): exit summary for TaskGraph_RunAndWait (+0x0509_b3e0)"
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

    #[test]
    fn pending_join_depth_closes_only_on_outermost_exit() {
        JOIN_OPEN_DEPTH.with(|d| d.set(0));
        assert!(!leave_pending_join());
        assert!(enter_pending_join());
        assert!(enter_pending_join());
        assert!(!leave_pending_join());
        assert!(leave_pending_join());
        assert!(!leave_pending_join());
    }

    #[test]
    fn a_waiting_join_counts_its_tasks_without_its_mark() {
        assert_eq!(unfinished_of(WAITER | 3), 3);
        assert_eq!(unfinished_of(WAITER), 0);
        assert_eq!(unfinished_of(5), 5);
        assert_eq!(unfinished_of(0), 0);
    }

    #[test]
    fn a_join_waiting_long_is_told_once() {
        let start = Instant::now();
        let watch = Watch::new(start).of(1, start);
        assert!(!watch.overdue(start + Duration::from_millis(1_999)));
        assert!(watch.overdue(start + OVERDUE));
        let told = Watch { told: true, ..watch };
        assert!(!told.overdue(start + OVERDUE * 3));
        assert_eq!(told.of(1, start + OVERDUE), told);
        let next = told.of(2, start + OVERDUE);
        assert_eq!(next.join, 2);
        assert!(!next.told);
        assert!(!next.counted);
        assert!(!next.overdue(start + OVERDUE + Duration::from_millis(5)));
    }

    #[test]
    fn join_watch_flag_defaults_on_and_zero_disables() {
        assert!(parse_watch_enabled(None, None));
        assert!(parse_watch_enabled(Some("1"), None));
        assert!(parse_watch_enabled(Some("on"), Some("0")));
        assert!(!parse_watch_enabled(Some("0"), None));
        assert!(!parse_watch_enabled(Some("off"), Some("1")));
        assert!(!parse_watch_enabled(None, Some("0")));
    }

    #[test]
    fn wait_reset_detour_preserves_caller_ret_and_return_value() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        // SAFETY: isolated RWX scratch page; never mutates `BASE` or `MAIN_TID` so it
        // cannot race with `joinpending::tests::with_the_titles_code`.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);
        let caller = page;
        let target = page + 0x40;
        let rel = i32::try_from((target as isize) - ((caller + 4 + 5) as isize)).unwrap();
        let mut caller_bytes = [
            0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
            0xE8, 0, 0, 0, 0,       // call target
            0x48, 0x83, 0xC4, 0x28, // add rsp, 0x28
            0xC3,                   // ret
        ];
        caller_bytes[5..9].copy_from_slice(&rel.to_le_bytes());
        // `push rsi; sub rsp, 0x20` (WAIT_RESET_PROLOGUE) + `lea rax, [rcx + 0x55]; add rsp, 0x20; pop rsi; ret`
        let target_bytes: [u8; 14] = [
            0x56, 0x48, 0x83, 0xEC, 0x20,
            0x48, 0x8D, 0x41, 0x55,
            0x48, 0x83, 0xC4, 0x20,
            0x5E,
        ];
        let prev_orig = WAIT_RESET_ORIG.load(Acquire);
        unsafe {
            std::ptr::copy_nonoverlapping(caller_bytes.as_ptr(), caller as *mut u8, caller_bytes.len());
            std::ptr::copy_nonoverlapping(target_bytes.as_ptr(), target as *mut u8, target_bytes.len());
            (target as *mut u8).add(target_bytes.len()).write(0xC3); // ret
            let stub = wait_reset_detour_addr().expect(".pdata wait_reset trampoline");
            let mut img = 0u64;
            let rt = windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry(
                stub as u64,
                &mut img,
                std::ptr::null_mut(),
            );
            assert!(!rt.is_null(), "wait_reset detour stub must register .pdata");
            larp_loader::detour(
                target,
                &WAIT_RESET_PROLOGUE,
                &[],
                stub,
                &WAIT_RESET_ORIG,
            )
            .expect("detour");
            TEST_LAST_RET.with(|c| c.set(0));
            let f: unsafe extern "win64" fn(u64) -> u64 = std::mem::transmute(caller);
            // `0x100` is below `0x1_0000`, so `wait_reset_wrapper` skips guest derefs and `BASE`/`MAIN_TID`.
            let got = f(0x100);
            assert_eq!(got, 0x155);
            assert_eq!(TEST_LAST_RET.with(Cell::get), (caller + 9) as u64);
            WAIT_RESET_ORIG.store(prev_orig, Release);
            let _ = VirtualFree(page as _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn run_wait_tracker_detects_concurrent_race_overdue_and_reuses_slots() {
        let t = RunWaitTracker::new();
        let (s0, c0) = t.enter(0x2000_0000, 10, 0xAAAA, 100);
        assert_eq!(s0, Some(0));
        assert_eq!(c0, None);

        // Concurrent entry on same graph reports conflict with original tid/ret.
        let (s1, c1) = t.enter(0x2000_0000, 20, 0xBBBB, 110);
        assert_eq!(s1, Some(1));
        assert_eq!(c1, Some((10, 0xAAAA, false)));
        assert_eq!(t.races.load(Relaxed), 1);

        // Same-thread re-entrant entry flags `reentrant=true`.
        let (s2, c2) = t.enter(0x2000_0000, 10, 0xCCCC, 120);
        assert_eq!(s2, Some(2));
        assert_eq!(c2, Some((10, 0xAAAA, true)));

        // Overdue fires once per slot (slot 0 at 2100; slots 1 & 2 at 3000; none at 4000).
        assert_eq!(t.take_overdue(2_099, 2_000)[0].0, 0);
        let hits = t.take_overdue(2_100, 2_000);
        assert_eq!(hits[0], (0x2000_0000, 10, 0xAAAA, 2_000));
        assert_eq!(hits[1].0, 0);
        let hits2 = t.take_overdue(3_000, 2_000);
        assert_eq!(hits2[0].0, 0);
        assert_eq!(hits2[1], (0x2000_0000, 20, 0xBBBB, 2_890));
        assert_eq!(hits2[2], (0x2000_0000, 10, 0xCCCC, 2_880));
        assert_eq!(t.overdue.load(Relaxed), 3);
        assert_eq!(t.take_overdue(4_000, 2_000)[0].0, 0);
        assert_eq!(t.overdue.load(Relaxed), 3);

        // Release frees slots cleanly for reuse.
        t.leave(0);
        t.leave(1);
        t.leave(2);
        let (s_reused, c_reused) = t.enter(0x3000_0000, 30, 0xDDDD, 3_000);
        assert_eq!(s_reused, Some(0));
        assert_eq!(c_reused, None);
    }

    #[test]
    fn run_wait_detour_preserves_caller_ret_and_return_value() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        // SAFETY: isolated RWX scratch page; never mutates `BASE` or `RUN_WAIT` (`0x100 < 0x1_0000`).
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);
        let caller = page;
        let target = page + 0x40;
        let rel = i32::try_from((target as isize) - ((caller + 4 + 5) as isize)).unwrap();
        let mut caller_bytes = [
            0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
            0xE8, 0, 0, 0, 0,       // call target
            0x48, 0x83, 0xC4, 0x28, // add rsp, 0x28
            0xC3,                   // ret
        ];
        caller_bytes[5..9].copy_from_slice(&rel.to_le_bytes());
        // `push r15; push r14; push r13` (RUN_WAIT_PROLOGUE) + `lea rax, [rcx + 0x77]; pop r13; pop r14; pop r15; ret`
        let target_bytes: [u8; 17] = [
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
            0x48, 0x8D, 0x41, 0x77,
            0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F,
            0xC3,
        ];
        let prev_orig = RUN_WAIT_ORIG.load(Acquire);
        unsafe {
            std::ptr::copy_nonoverlapping(caller_bytes.as_ptr(), caller as *mut u8, caller_bytes.len());
            std::ptr::copy_nonoverlapping(target_bytes.as_ptr(), target as *mut u8, target_bytes.len());
            let stub = run_wait_detour_addr().expect(".pdata run_wait trampoline");
            let mut img = 0u64;
            let rt = windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry(
                stub as u64,
                &mut img,
                std::ptr::null_mut(),
            );
            assert!(!rt.is_null(), "run_wait detour stub must register .pdata");
            larp_loader::detour(target, &RUN_WAIT_PROLOGUE, &[], stub, &RUN_WAIT_ORIG)
                .expect("detour");
            TEST_RUN_WAIT_RET.with(|c| c.set(0));
            let f: unsafe extern "win64" fn(u64) -> u64 = std::mem::transmute(caller);
            let got = f(0x100);
            assert_eq!(got, 0x177);
            assert_eq!(TEST_RUN_WAIT_RET.with(Cell::get), (caller + 9) as u64);
            RUN_WAIT_ORIG.store(prev_orig, Release);
            let _ = VirtualFree(page as _, 0, MEM_RELEASE);
        }
    }
}
