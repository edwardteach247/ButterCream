//! What our threads are waiting for when the title stops making frames.
//!
//! Each thread that waits at one of our locks or conditions notes what it
//! waits for in a slot of its own ([`doing`]: a word, an address or number,
//! and since when), and puts back what it noted before when the wait ends.
//! The noting is a few atomic stores, made only where a thread is about to
//! block (a lock found held, a condition waited on), so it costs nothing
//! on the paths that do not wait.
//!
//! A thread of ours ([`start`]) looks at the frame count once a second.
//! When no frame has begun for `LARP_STALL_S` seconds (20 by default; 0
//! turns it off) it says, once per stall, every slot that is not idle: the
//! thread (its id and name), what it waits for, where, and for how long;
//! and the state of the locks it can look at without waiting (the guards'
//! and the journal's: held or free, and the thread that last took each).
//! One run stopped for 4 min 30 s with nothing said; this says who waits for
//! whom.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// What a thread is doing, as noted in its slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Doing {
    /// Nothing noted (running, or never waited).
    Nothing = 0,
    /// A kept thread with nothing to do (`crate::shadow`'s wide refresh).
    Idle,
    /// Waiting for the guards' lock (`crate::watch`).
    GuardsLock,
    /// Waiting for the write-watch journal's lock.
    JournalLock,
    /// Waiting to read title memory in place while the runtime changes its
    /// mapping (argument: the address).
    ReadingWait,
    /// The runtime waiting to change title memory's mapping until reads in
    /// place end (argument: the address).
    ChangeWait,
    /// Our handler of a write to a guarded block (argument: the address).
    Handler,
    /// Waiting for the card (a fence).
    CardWait,
    /// Waiting for the line of submissions sent ahead to move (a flight
    /// landed, joined, or the relay moved).
    LineWait,
    /// Waiting for the other threads' jobs of a wide refresh.
    WideWait,
    /// Waiting for a pipeline another thread makes.
    PipelineWait,
    /// Making a pipeline on this thread (a draw or dispatch waits for it).
    PipelineMake,
    /// Submitting command lists to the GPU driver (`ExecuteCommandLists`).
    CardSubmit,
    /// Waiting for a background texture detile worker (`W11A++-9`).
    TextureRead,
}

impl Doing {
    fn from(n: u32) -> Doing {
        const ALL: [Doing; 14] = [
            Doing::Nothing,
            Doing::Idle,
            Doing::GuardsLock,
            Doing::JournalLock,
            Doing::ReadingWait,
            Doing::ChangeWait,
            Doing::Handler,
            Doing::CardWait,
            Doing::LineWait,
            Doing::WideWait,
            Doing::PipelineWait,
            Doing::PipelineMake,
            Doing::CardSubmit,
            Doing::TextureRead,
        ];
        ALL.get(n as usize).copied().unwrap_or(Doing::Nothing)
    }
}

/// Threads with a slot at most; later ones note nothing.
const SLOTS: usize = 256;

/// A cache line of its own: only its thread writes it, and a slot shared
/// a line with two others before (each store of one thread took the line
/// from the others).
#[repr(align(64))]
struct Slot {
    /// The thread's id (0: free).
    thread: AtomicU32,
    what: AtomicU32,
    arg: AtomicU64,
    /// Milliseconds since the process's clock began, as [`COARSE`] had it.
    since: AtomicU64,
    /// Notes made ([`doing`]) and locks taken ([`NotedLock::took`]) by the thread
    /// (diagnostics; only the thread itself counts, with a plain store).
    #[cfg(feature = "diagnostics")]
    counts: [AtomicU64; 2],
}

static SLOT: [Slot; SLOTS] = [const {
    Slot {
        thread: AtomicU32::new(0),
        what: AtomicU32::new(0),
        arg: AtomicU64::new(0),
        since: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        counts: [const { AtomicU64::new(0) }; 2],
    }
}; SLOTS];

/// The process's clock in milliseconds ([`now_ms`]) as the thread that
/// watches for stalls last read it (every 100 ms): what a note stores,
/// with no clock read of its own. One run: 8,346 notes and 26,239 locks
/// taken a frame, each with a read of the clock.
static COARSE: AtomicU64 = AtomicU64::new(0);

/// [`COARSE`], or the clock itself while nothing keeps it (the watching
/// thread not started, or `LARP_STALL_S=0`).
fn coarse() -> u64 {
    match COARSE.load(Relaxed) {
        0 => now_ms(),
        at => at,
    }
}
static TAKEN: AtomicU32 = AtomicU32::new(0);

thread_local! {
    /// This thread's slot (`u32::MAX`: none yet; `SLOTS`: none left).
    static MINE: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
}

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

fn slot() -> Option<&'static Slot> {
    let i = MINE.try_with(|m| {
        if m.get() == u32::MAX {
            let i = TAKEN.fetch_add(1, Relaxed).min(SLOTS as u32);
            if (i as usize) < SLOTS {
                SLOT[i as usize].thread.store(thread_id(), Relaxed);
            }
            m.set(i);
        }
        m.get()
    });
    i.ok().and_then(|i| SLOT.get(i as usize))
}

/// What [`doing`] returns: puts the slot back as it was when dropped.
pub(crate) struct Noted {
    before: Option<(u32, u64, u64)>,
    timed: Option<(usize, u64, std::time::Instant)>,
    /// The profiler's zone of it (`larp_tracy`).
    #[allow(dead_code)]
    zone: larp_tracy::Zone,
}

/// The profiler's zone of `what`.
fn zone(what: Doing) -> larp_tracy::Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return larp_tracy::Zone::off();
    }
    larp_tracy::Zone::at(match what {
        Doing::Nothing => return larp_tracy::Zone::off(),
        Doing::Idle => at!("idle"),
        Doing::GuardsLock => at!("wait: the guards' lock"),
        Doing::JournalLock => at!("wait: the write-watch journal's lock"),
        Doing::ReadingWait => at!("wait: reading in place while the mapping changes"),
        Doing::ChangeWait => at!("wait: a mapping change until reads in place end"),
        Doing::Handler => at!("guard fault: a write to a guarded block"),
        Doing::CardWait => at!("wait: the card (a fence)"),
        Doing::LineWait => at!("wait: the line of flights"),
        Doing::WideWait => at!("wait: the other threads' refresh jobs"),
        Doing::PipelineWait => at!("pipeline: wait for another thread's"),
        Doing::PipelineMake => at!("pipeline: make here"),
        Doing::CardSubmit => at!("submit: lists to the card's driver"),
        Doing::TextureRead => at!("wait: texture detile worker"),
    })
}

static LAST_CARD_WAIT_MS: AtomicU64 = AtomicU64::new(0);

/// Duration in milliseconds of the most recently completed `Doing::CardWait`
/// fence wait (`0` before the first wait). Lock-free shadow for gating
/// `EVICTION_GFX_FLIGHT_CAP` on `> 9 GiB` GPUs (`BNT-146`).
#[inline]
pub(crate) fn last_card_wait_ms() -> u64 {
    LAST_CARD_WAIT_MS.load(Relaxed)
}

impl Drop for Noted {
    fn drop(&mut self) {
        if let Some((what_idx, arg, t0)) = self.timed {
            let us = t0.elapsed().as_micros() as u64;
            if what_idx == Doing::CardWait as usize {
                LAST_CARD_WAIT_MS.store(us / 1_000, Relaxed);
            }
            if crate::hitch::enabled() {
                crate::hitch::record_doing(what_idx, us, arg);
            }
        }
        if let (Some((what, arg, since)), Some(s)) = (self.before, slot()) {
            s.what.store(what, Relaxed);
            s.arg.store(arg, Relaxed);
            s.since.store(since, Relaxed);
        }
    }
}

/// Notes in this thread's slot that it is doing `what` (at `arg`) until
/// what this returns is dropped: plain stores into the thread's own cache
/// line, the time from [`COARSE`].
pub(crate) fn doing(what: Doing, arg: u64) -> Noted {
    let zone = zone(what);
    let timed = ((crate::hitch::enabled() && !matches!(what, Doing::Nothing | Doing::Idle))
        || what == Doing::CardWait)
        .then(|| (what as usize, arg, std::time::Instant::now()));
    let Some(s) = slot() else {
        return Noted { before: None, timed, zone };
    };
    #[cfg(feature = "diagnostics")]
    s.counts[0].store(s.counts[0].load(Relaxed) + 1, Relaxed);
    let before = (s.what.load(Relaxed), s.arg.load(Relaxed), s.since.load(Relaxed));
    s.arg.store(arg, Relaxed);
    s.since.store(noted_since(Doing::from(before.0), before.2, what, coarse()), Relaxed);
    s.what.store(what as u32, Relaxed);
    Noted { before: Some(before), timed, zone }
}

/// Diagnostics: notes made ([`doing`]) and locks taken ([`NotedLock::took`]) since
/// the last call, all threads: summed from the slots.
#[cfg(feature = "diagnostics")]
pub(crate) fn notes() -> [u64; 2] {
    static LAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    std::array::from_fn(|i| {
        let all: u64 = SLOT[..taken].iter().map(|s| s.counts[i].load(Relaxed)).sum();
        all.saturating_sub(LAST[i].swap(all, Relaxed))
    })
}

/// A lock and, for the stall report, the thread that last took it and when
/// ([`COARSE`]). The notes lie before the lock's own word in one 64-byte cache
/// line so the thread that just acquired the lock writes its own line instead
/// of bouncing a shared global array across cores (`A-05`, `#1689`).
#[repr(C, align(64))]
pub(crate) struct NotedLock<L> {
    thread: AtomicU64,
    at: AtomicU64,
    lock: L,
}

impl<L> NotedLock<L> {
    pub(crate) const fn new(lock: L) -> Self {
        Self { thread: AtomicU64::new(0), at: AtomicU64::new(0), lock }
    }

    /// Notes that this thread took the lock.
    pub(crate) fn took(&self) {
        #[cfg(feature = "diagnostics")]
        if let Some(s) = slot() {
            s.counts[1].store(s.counts[1].load(Relaxed) + 1, Relaxed);
        }
        self.thread.store(u64::from(thread_id()), Relaxed);
        self.at.store(coarse(), Relaxed);
    }

    /// The thread that last took it (`0`: none yet), and when ([`COARSE`]).
    pub(crate) fn taker(&self) -> (u64, u64) {
        (self.thread.load(Relaxed), self.at.load(Relaxed))
    }
}

impl<L> std::ops::Deref for NotedLock<L> {
    type Target = L;
    #[inline(always)]
    fn deref(&self) -> &L {
        &self.lock
    }
}

/// The seconds without a new frame after which the stall is said
/// (`LARP_STALL_S`, 20 by default; 0: never; also honors `LARP_STALL_WATCH`
/// alias: `1`/`on` -> 10 s or explicit seconds).
fn after_s() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_STALL_S") {
            return parse_stall_s(Some(&v));
        }
        if let Ok(v) = std::env::var("LARP_STALL_WATCH") {
            let t = v.trim().to_ascii_lowercase();
            return match t.as_str() {
                "1" | "on" | "true" | "yes" => 10,
                "0" | "off" | "false" | "no" => 0,
                _ => t.parse().unwrap_or(20),
            };
        }
        20
    })
}

fn parse_stall_s(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(20)
}

/// Dump thread stacks at both the first stall report (e.g. 20 s) and second
/// (`#5891`); [`stacks`] itself stays once per run.
fn stack_reason(said: u32) -> Option<&'static str> {
    match said {
        1 => Some("no frame for a while"),
        2 => Some("still no frame"),
        _ => None,
    }
}

/// How many planned waits are under way ([`planned_wait`]).
static PLANNED: AtomicU32 = AtomicU32::new(0);

/// A wait of ours under way that is meant to take long.
#[must_use = "the wait is planned while this lives"]
pub(crate) struct PlannedWait(&'static AtomicU32);

impl Drop for PlannedWait {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

/// Marks a wait that holds frames on purpose (such as a driver cache probe)
/// while the returned guard lives, capped at [`PLANNED_MOST`] (`610 s`).
pub(crate) fn planned_wait() -> PlannedWait {
    planned_in(&PLANNED)
}

fn planned_in(count: &'static AtomicU32) -> PlannedWait {
    count.fetch_add(1, Relaxed);
    PlannedWait(count)
}

/// Longest consecutive duration planned waits suppress stall reports (`610 s`).
const PLANNED_MOST: std::time::Duration = std::time::Duration::from_secs(610);

#[derive(Default)]
struct PlannedSince(Option<std::time::Instant>);

impl PlannedSince {
    fn holds(&mut self, marks: u32, now: std::time::Instant) -> bool {
        if marks == 0 {
            self.0 = None;
            return false;
        }
        now.duration_since(*self.0.get_or_insert(now)) < PLANNED_MOST
    }
}

/// Whether the stall thread queries the device for a removal now: once a
/// second from the first stall report on, until a frame begins again.
fn removal_check_due(said: u32, s: u64, checked_s: u64) -> bool {
    said > 0 && s > checked_s
}

/// Optional post-report device-removal callback registered by `host.rs`
/// (`host::fail_if_removed_in_stall(elapsed_s, frame)`).
static REMOVAL_CHECK: std::sync::OnceLock<fn(u64, u64)> = std::sync::OnceLock::new();

/// Registers the once-per-second post-stall-report device-removal check.
#[allow(dead_code)] // Registered by Wave 17 Glue Worker B in host.rs.
pub(crate) fn removal_check_from(check: fn(u64, u64)) {
    let _ = REMOVAL_CHECK.set(check);
}

/// Starts the stall/lease/VRAM-sample watcher threads, once.
/// Always starts even when `LARP_STALL_S=0` so `COARSE`, `SubmissionStall`
/// watchdog lease tracking, and spill trims stay active; only stall reports
/// and stack dumps are gated on `after_s() > 0` (`57-larp-more-better af6892c`).
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        COARSE.store(now_ms(), Relaxed);
        let _ = std::thread::Builder::new().name("larp-stall-lease".into()).spawn(keep_lease);
        let _ = std::thread::Builder::new().name("larp-card-sample".into()).spawn(sample_card);
        if card_watch_enabled() {
            let _ = std::thread::Builder::new().name("larp-card-watch".into()).spawn(watch_card);
        }
        let _ = std::thread::Builder::new().name("larp-stall".into()).spawn(|| {
            let mut frame = crate::frame::current();
            let mut since = std::time::Instant::now();
            let mut last_fed: Option<std::time::Instant> = None;
            // Said at the time, and once more at three times it (what
            // moved between the two tells a slow wait from a stuck one).
            let mut said = 0u32;
            let mut checked_s = 0u64;
            let mut planned = PlannedSince::default();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(100));
                crate::host::tick();
                if let Some((seen, steps)) = TOLD.take() {
                    tell(seen, steps);
                }
                if let Some(text) = NOTICES.get().and_then(|take| take()) {
                    tracing::warn!("{text}");
                }
                if feeds_title_watchdog()
                    && last_fed.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(1))
                {
                    last_fed = Some(std::time::Instant::now());
                    crate::host::feed_title_watchdog();
                }
                let now = crate::frame::current();
                if planned.holds(PLANNED.load(Relaxed), std::time::Instant::now()) {
                    (frame, since, said, checked_s, last_fed) =
                        (now, std::time::Instant::now(), 0, 0, None);
                    continue;
                }
                if now != frame {
                    (frame, since, said, checked_s, last_fed) =
                        (now, std::time::Instant::now(), 0, 0, None);
                    continue;
                }
                let limit = after_s();
                let s = since.elapsed().as_secs();
                let report = limit > 0 && ((said == 0 && s >= limit) || (said == 1 && s >= 3 * limit));
                said += u32::from(report);
                if removal_check_due(said, s, checked_s) {
                    checked_s = s;
                    if let Some(check) = REMOVAL_CHECK.get() {
                        check(s, frame);
                    }
                }
                if report {
                    say(&format!("no frame begun for {s} s (frame {frame})"));
                    if let Some(reason) = stack_reason(said) {
                        stacks(reason);
                    }
                }
            }
        });
    });
}

/// What prints every thread's stack (`larp_loader::dump_stacks`,
/// [`stacks_with`]).
static STACKS: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// What has something to log now and then ([`notices_from`]).
static NOTICES: std::sync::OnceLock<fn() -> Option<String>> = std::sync::OnceLock::new();

/// Has the stall thread ask `take` for something to log at each look, ten times a second: for code that runs
/// where it may not log itself.
pub fn notices_from(take: fn() -> Option<String>) {
    let _ = NOTICES.set(take);
}

/// Keeps `dump` for [`stacks`].
pub(crate) fn stacks_with(dump: fn()) {
    let _ = STACKS.set(dump);
}

/// Every thread's stack, once per run: where each thread waits during a
/// stall (at a lock of ours, the title's, or in the system). At the second
/// report of a stall, three times `LARP_STALL_S` without a frame: a
/// title that has stopped for good says nothing else, and no debugger
/// attaches from outside under Proton. `LARP_STACKS` (diagnostics
/// builds) prints them at set times instead.
fn stacks(why: &str) {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some(dump) = STACKS.get() else { return };
    if DONE.swap(true, Relaxed) {
        return;
    }
    tracing::warn!("stall: {why}; every thread's stack follows (said once)");
    dump();
}

/// The name a thread was given (`SetThreadDescription`), if any.
fn name_of(thread: u32) -> String {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    // SAFETY: a handle opened and closed here; the description is the
    // system's string, freed with `LocalFree`.
    unsafe {
        let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, thread);
        if handle.is_null() {
            return String::new();
        }
        let mut text: *mut u16 = std::ptr::null_mut();
        let ok = GetThreadDescription(handle, &mut text) >= 0 && !text.is_null();
        let mut name = String::new();
        if ok {
            let mut n = 0;
            while *text.add(n) != 0 && n < 256 {
                n += 1;
            }
            name = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
            windows_sys::Win32::Foundation::LocalFree(text.cast());
        }
        CloseHandle(handle);
        name
    }
}

/// Says what every thread with a slot is waiting for, and the locks'
/// state, under `why`.
pub(crate) fn say(why: &str) {
    let now = now_ms();
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    let mut lines = Vec::new();
    let mut idle = 0;
    for s in &SLOT[..taken] {
        let what = Doing::from(s.what.load(Relaxed));
        match what {
            Doing::Nothing => continue,
            Doing::Idle => {
                idle += 1;
                continue;
            }
            _ => {}
        }
        let thread = s.thread.load(Relaxed);
        let arg = s.arg.load(Relaxed);
        let at = format!("at {arg:#x}");
        lines.push(format!(
            "thread {thread} \"{}\": {what:?} {at} for {} ms",
            name_of(thread),
            now.saturating_sub(s.since.load(Relaxed))
        ));
    }
    // What waiting queues hold: a title thread may wait for a fence whose
    // signal a queue holds behind a wait (`crate::queue::held_report`).
    let queues = crate::queue::held_report();
    let locks = crate::watch::locks_state();
    let takers = crate::watch::lock_takers();
    let taker = |w: usize| {
        let (t, at) = takers[w];
        format!("last taken by thread {t} \"{}\" {} ms ago", name_of(t as u32), now.saturating_sub(at))
    };
    let head = format!(
        "stall: {why}; {}; {} threads of ours noted a wait ({idle} more idle); guards' lock {} ({}), journal's {} ({}); {}",
        crate::host::submitting_now(),
        lines.len(),
        if locks.0 { "held" } else { "free" },
        taker(0),
        if locks.1 { "held" } else { "free" },
        taker(1),
        locks.2
    );
    // Into a file of its own first (`stalls.log` in `LARP_DATA_DIR`):
    // if what stopped the title is the log itself (a writer that no
    // longer reads the output), the lines below never come out.
    if let Some(dir) = std::env::var_os("LARP_DATA_DIR") {
        use std::io::Write;
        if let Ok(mut file) =
            std::fs::OpenOptions::new().create(true).append(true).open(std::path::Path::new(&dir).join("stalls.log"))
        {
            let _ = writeln!(file, "{head}");
            for line in lines.iter().chain(&queues) {
                let _ = writeln!(file, "  {line}");
            }
        }
    }
    tracing::warn!("{head}");
    for line in lines.iter().chain(&queues) {
        tracing::warn!("  stall: {line}");
    }
}

/// Compact one-line summary of active waiters + lock state for `hitch::mid_hitch`
/// (no file I/O, lock-free reads).
pub(crate) fn brief_snapshot() -> String {
    let now = now_ms();
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    let mut active = Vec::new();
    for s in &SLOT[..taken] {
        let what = Doing::from(s.what.load(Relaxed));
        if matches!(what, Doing::Nothing | Doing::Idle) {
            continue;
        }
        let tid = s.thread.load(Relaxed);
        let arg = s.arg.load(Relaxed);
        let dur = now.saturating_sub(s.since.load(Relaxed));
        let name = name_of(tid);
        if name.is_empty() {
            active.push(format!("t{tid}:{what:?}({dur}ms,{arg:#x})"));
        } else {
            active.push(format!("t{tid}({name}):{what:?}({dur}ms,{arg:#x})"));
        }
        if active.len() >= 8 {
            break;
        }
    }
    let locks = crate::watch::locks_state();
    let mut parts = Vec::new();
    if locks.0 {
        parts.push("guards=HELD".to_owned());
    }
    if locks.1 {
        parts.push("journal=HELD".to_owned());
    }
    if active.is_empty() {
        parts.push("waiters=none".to_owned());
    } else {
        parts.push(active.join(","));
    }
    let queues = crate::queue::held_report();
    if !queues.is_empty() {
        parts.push(format!("held_q={}", queues.len()));
    }
    parts.join("; ")
}

/// True when any layer thread is currently blocked inside a noted wait
/// (`CardWait`, `LineWait`, `PipelineWait`, `PipelineMake`, `WideWait`, locks).
/// Used by `larp-hle::stallfeed` to feed the title watchdog ONLY during our own waits.
pub fn our_wait_open() -> bool {
    if feeds_title_watchdog() {
        return true;
    }
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    SLOT[..taken]
        .iter()
        .any(|s| !matches!(Doing::from(s.what.load(Relaxed)), Doing::Nothing | Doing::Idle))
}

// ----- Submission stall watchdog lease (`57-larp-more-better af6892c`) -----

const FEED_AFTER_MS: u64 = 2_000;
const TRIM_AFTER_MS: u64 = 5_000;
const FEED_CAP_MS: u64 = 120_000;
const FEED_LEASE_MS: u64 = 1_000;
const SAMPLE_EVERY_MS: u64 = 500;
const SAMPLE_FRESH_MS: u64 = 2_000;
const QUERY_STUCK_MS: u64 = 2_000;

static FEED_UNTIL: AtomicU64 = AtomicU64::new(0);

/// Whether either the 1 s submission-stall lease or the 1.5 s `larp-card-watch`
/// deadline is currently active (`W12A-23a`, `47-clancy-larp 04ad985`).
pub(crate) fn feeds_title_watchdog() -> bool {
    let now = now_ms();
    leased(FEED_UNTIL.load(Relaxed), now) || leased(CARD_STALL_UNTIL.load(Relaxed), now)
}

// ----- Dedicated 250 ms `larp-card-watch` watchdog feeder (`W12A-23a`, `47-clancy-larp 04ad985`) -----

const CARD_WATCH_EVERY_MS: u64 = 250;
const CARD_STALL_AFTER_MS: u64 = 5_000;
const CARD_STALL_MOST_MS: u64 = 60_000;
const CARD_STALL_DEADLINE_MS: u64 = 1_500;
const REMOVAL_PENDING_AFTER_MS: u64 = 1_000;

static CARD_STALL_UNTIL: AtomicU64 = AtomicU64::new(0);

fn parse_card_watch_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn card_watch_enabled() -> bool {
    parse_card_watch_enabled(std::env::var("LARP_STALL_FEEDS").ok().as_deref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CardLook {
    done: u64,
    sent: u64,
    removed: bool,
    removal_pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StallEnd {
    Recovered,
    Removed,
    ReadsReached,
    TimeLimit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CardWatchSeen {
    Quiet,
    Feed,
    Ended { stood_ms: u64, end: StallEnd },
}

fn card_stall_feeds(look: CardLook, stood_ms: u64) -> bool {
    if look.removed || stood_ms >= CARD_STALL_MOST_MS {
        return false;
    }
    if look.removal_pending {
        return true;
    }
    look.done != u64::MAX && look.done < look.sent && stood_ms >= CARD_STALL_AFTER_MS
}

fn card_stall_end(look: CardLook, stood_ms: u64) -> StallEnd {
    if look.removed {
        StallEnd::Removed
    } else if stood_ms >= CARD_STALL_MOST_MS {
        StallEnd::TimeLimit
    } else if look.done == u64::MAX {
        StallEnd::ReadsReached
    } else {
        StallEnd::Recovered
    }
}

struct CardWatch {
    last_done: u64,
    moved_at: u64,
    feeding: bool,
    last_ended_queries: u64,
    query_stuck_since: Option<u64>,
}

impl CardWatch {
    fn new(now_ms: u64) -> Self {
        Self {
            last_done: 0,
            moved_at: now_ms,
            feeding: false,
            last_ended_queries: 0,
            query_stuck_since: None,
        }
    }

    fn see(
        &mut self,
        now_ms: u64,
        done: u64,
        sent: u64,
        removed: bool,
        queries: (u64, u64),
    ) -> CardWatchSeen {
        let (begun, ended) = queries;
        if ended != self.last_ended_queries || begun <= ended {
            self.last_ended_queries = ended;
            self.query_stuck_since = (begun > ended).then_some(now_ms);
        } else if self.query_stuck_since.is_none() {
            self.query_stuck_since = Some(now_ms);
        }
        let removal_pending = self
            .query_stuck_since
            .is_some_and(|since| now_ms.saturating_sub(since) >= REMOVAL_PENDING_AFTER_MS);

        let stood_ms = now_ms.saturating_sub(self.moved_at);
        if done != u64::MAX && done != self.last_done {
            self.last_done = done;
            self.moved_at = now_ms;
        }
        let look = CardLook { done, sent, removed, removal_pending };
        let effective_stood = if done != u64::MAX && done == self.last_done {
            now_ms.saturating_sub(self.moved_at)
        } else {
            stood_ms
        };
        if card_stall_feeds(look, effective_stood) {
            self.feeding = true;
            return CardWatchSeen::Feed;
        }
        if self.feeding {
            self.feeding = false;
            return CardWatchSeen::Ended { stood_ms, end: card_stall_end(look, stood_ms) };
        }
        CardWatchSeen::Quiet
    }
}

fn watch_card() {
    let mut watch = CardWatch::new(now_ms());
    loop {
        std::thread::sleep(std::time::Duration::from_millis(CARD_WATCH_EVERY_MS));
        let Some((done, sent)) = crate::host::graphics_fence_look() else {
            continue;
        };
        let now = now_ms();
        let removed = crate::host::removal_seen();
        let queries = crate::host::removal_queries();
        match watch.see(now, done, sent, removed, queries) {
            CardWatchSeen::Feed => {
                CARD_STALL_UNTIL.store(now.saturating_add(CARD_STALL_DEADLINE_MS), Relaxed);
                crate::host::feed_title_watchdog();
            }
            CardWatchSeen::Ended { stood_ms, end } => {
                CARD_STALL_UNTIL.store(0, Relaxed);
                let why = match end {
                    StallEnd::Recovered => "graphics fence moved again",
                    StallEnd::Removed => "device removal reported",
                    StallEnd::ReadsReached => "graphics fence jumped to u64::MAX",
                    StallEnd::TimeLimit => "reached 60 s watchdog-feed cap",
                };
                let (io_inflight, io_slow_total, io_last_slow_ms, io_last_slow_age_ms, suspected_storage_stall) =
                    crate::watchdog::io_stall_snapshot();
                tracing::warn!(
                    stood_ms,
                    end = ?end,
                    io_inflight,
                    io_slow_total,
                    io_last_slow_ms,
                    io_last_slow_age_ms,
                    suspected_storage_stall,
                    "card-watch: GPU stood still for {stood_ms} ms ({why}; LARP_STALL_FEEDS=0 disables){}",
                    if suspected_storage_stall {
                        " [suspected storage/NVMe stall — check iaStorVD/stornvme 129/153]"
                    } else {
                        ""
                    }
                );
            }
            CardWatchSeen::Quiet => {}
        }
    }
}

fn leased(until: u64, now: u64) -> bool {
    now < until
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Pressure {
    #[default]
    None,
    PastTarget,
    QueryStuck,
}

impl Pressure {
    fn from_word(word: u64) -> Pressure {
        [Pressure::None, Pressure::PastTarget, Pressure::QueryStuck]
            .get(word as usize)
            .copied()
            .unwrap_or_default()
    }
}

struct Sample {
    started: AtomicU64,
    done: AtomicU64,
    past: AtomicU64,
}

impl Sample {
    const fn new() -> Sample {
        Sample { started: AtomicU64::new(0), done: AtomicU64::new(0), past: AtomicU64::new(0) }
    }

    fn begin(&self, now: u64) {
        self.started.store(now, Relaxed);
    }

    fn end(&self, past: Option<bool>, now: u64) {
        self.past.store(past.map_or(0, |p| 1 + u64::from(p)), Relaxed);
        self.done.store(now, std::sync::atomic::Ordering::Release);
    }

    fn pressure(&self, now: u64) -> Pressure {
        let done = self.done.load(std::sync::atomic::Ordering::Acquire);
        let started = self.started.load(Relaxed);
        if started > done && now.saturating_sub(started) >= QUERY_STUCK_MS {
            return Pressure::QueryStuck;
        }
        if done != 0 && self.past.load(Relaxed) == 2 && now.saturating_sub(done) <= SAMPLE_FRESH_MS {
            Pressure::PastTarget
        } else {
            Pressure::None
        }
    }
}

static SAMPLE: Sample = Sample::new();

fn sample_card() {
    loop {
        SAMPLE.begin(now_ms());
        let past = crate::cardmem::past_target_now();
        SAMPLE.end(past, now_ms());
        std::thread::sleep(std::time::Duration::from_millis(SAMPLE_EVERY_MS));
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Seen {
    now_ms: u64,
    frame_moved: bool,
    frameless_ms: u64,
    phase: u64,
    phase_ms: u64,
    pressure: Pressure,
    card_ms: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Steps {
    feed_until: u64,
    trim: bool,
    began: bool,
    capped: bool,
    ended: bool,
}

#[derive(Default)]
struct SubmissionStall {
    fed: bool,
    trimmed: bool,
    capped: bool,
}

impl SubmissionStall {
    fn see(&mut self, seen: Seen) -> Steps {
        let mut steps = Steps::default();
        if seen.frame_moved {
            steps.ended = self.fed;
            *self = Self::default();
            return steps;
        }
        if !matches!(seen.phase, 1 | 2) || seen.phase_ms < FEED_AFTER_MS {
            return steps;
        }
        if seen.phase == 1 && seen.phase_ms >= TRIM_AFTER_MS && seen.pressure == Pressure::PastTarget && !self.trimmed {
            self.trimmed = true;
            steps.trim = true;
        }
        if seen.frameless_ms >= FEED_CAP_MS {
            steps.capped = self.fed && !self.capped;
            self.capped = true;
            return steps;
        }
        if seen.pressure != Pressure::None || seen.card_ms >= FEED_AFTER_MS {
            steps.began = !self.fed;
            self.fed = true;
            steps.feed_until = seen.now_ms + FEED_LEASE_MS.min(FEED_CAP_MS - seen.frameless_ms);
        }
        steps
    }
}

fn noted_since(before: Doing, before_since: u64, what: Doing, now: u64) -> u64 {
    if waits_on_card(before) && waits_on_card(what) { before_since } else { now }
}

fn waits_on_card(doing: Doing) -> bool {
    matches!(doing, Doing::CardWait | Doing::CardSubmit)
}

fn slot_notes() -> impl Iterator<Item = (Doing, u64)> {
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    SLOT[..taken].iter().map(|s| (Doing::from(s.what.load(Relaxed)), s.since.load(Relaxed)))
}

fn card_ms_from_notes(now: u64, notes: impl Iterator<Item = (Doing, u64)>) -> u64 {
    notes
        .filter(|&(doing, _)| waits_on_card(doing))
        .map(|(_, since)| now.saturating_sub(since))
        .max()
        .unwrap_or(0)
}

const BEGAN: u64 = 1;
const TRIM: u64 = 2;
const CAPPED: u64 = 4;
const ENDED: u64 = 8;

struct Told {
    events: AtomicU64,
    seen: [AtomicU64; 5],
}

impl Told {
    const fn new() -> Told {
        Told { events: AtomicU64::new(0), seen: [const { AtomicU64::new(0) }; 5] }
    }

    fn publish(&self, seen: Seen, steps: Steps) {
        let events = [(steps.began, BEGAN), (steps.trim, TRIM), (steps.capped, CAPPED), (steps.ended, ENDED)]
            .iter()
            .filter(|&&(on, _)| on)
            .fold(0, |all, &(_, bit)| all | bit);
        if events == 0 {
            return;
        }
        let values = [seen.phase, seen.phase_ms, seen.frameless_ms, seen.card_ms, seen.pressure as u64];
        for (word, value) in self.seen.iter().zip(values) {
            word.store(value, Relaxed);
        }
        self.events.fetch_or(events, std::sync::atomic::Ordering::Release);
    }

    fn take(&self) -> Option<(Seen, Steps)> {
        let events = self.events.swap(0, std::sync::atomic::Ordering::Acquire);
        if events == 0 {
            return None;
        }
        let [phase, phase_ms, frameless_ms, card_ms, pressure] = self.seen.each_ref().map(|w| w.load(Relaxed));
        let seen = Seen {
            phase,
            phase_ms,
            frameless_ms,
            card_ms,
            pressure: Pressure::from_word(pressure),
            ..Seen::default()
        };
        let steps = Steps {
            began: events & BEGAN != 0,
            trim: events & TRIM != 0,
            capped: events & CAPPED != 0,
            ended: events & ENDED != 0,
            ..Steps::default()
        };
        Some((seen, steps))
    }
}

static TOLD: Told = Told::new();

struct Lease<'a> {
    stall: SubmissionStall,
    frame: u64,
    since: u64,
    until: &'a AtomicU64,
    told: &'a Told,
}

impl<'a> Lease<'a> {
    fn new(frame: u64, now: u64, until: &'a AtomicU64, told: &'a Told) -> Lease<'a> {
        Lease { stall: SubmissionStall::default(), frame, since: now, until, told }
    }

    fn tick(&mut self, now: u64, frame: u64, submitting: (u64, u64), pressure: Pressure, card_ms: u64) -> Steps {
        let frame_moved = frame != self.frame;
        let (phase, phase_ms) = submitting;
        let seen = Seen {
            now_ms: now,
            frame_moved,
            frameless_ms: now.saturating_sub(self.since),
            phase,
            phase_ms,
            pressure,
            card_ms,
        };
        if frame_moved {
            (self.frame, self.since) = (frame, now);
        }
        let steps = self.stall.see(seen);
        self.until.store(steps.feed_until, Relaxed);
        self.told.publish(seen, steps);
        steps
    }
}

fn keep_lease() {
    let mut lease = Lease::new(crate::frame::current(), now_ms(), &FEED_UNTIL, &TOLD);
    loop {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let now = now_ms();
        COARSE.store(now, Relaxed);
        lease.tick(
            now,
            crate::frame::current(),
            crate::host::submitting_phase(),
            SAMPLE.pressure(now),
            card_ms_from_notes(now, slot_notes()),
        );
    }
}

fn tell(seen: Seen, steps: Steps) {
    let fed = crate::host::title_watchdog_known();
    let phase = if seen.phase == 1 { "preparing a submission" } else { "waiting for the card to run a submission" };
    let why = match seen.pressure {
        Pressure::PastTarget => "the card's memory past larp's target under the system's budget".to_owned(),
        Pressure::QueryStuck => "the system's video memory query stuck for 2 s or more".to_owned(),
        Pressure::None => format!("the card's driver busy for {} ms", seen.card_ms),
    };
    if steps.began && fed {
        tracing::warn!(
            "stall: the submitting thread has been {phase} for {} ms with {why}; feeding the title's watchdog for \
             up to {} s without a frame",
            seen.phase_ms,
            FEED_CAP_MS / 1000
        );
    }
    if steps.trim {
        let what = match crate::cardmem::trim_spill_now() {
            crate::cardmem::SpillTrim::Started => "trimming spare card memory now",
            crate::cardmem::SpillTrim::StillRunning => "a trim asked before is still running",
            crate::cardmem::SpillTrim::NoThread => "no thread could be made to trim on",
        };
        tracing::warn!(
            "stall: the submitting thread has been {phase} for {} ms with the card's memory past larp's target under \
             the system's budget; {what}",
            seen.phase_ms
        );
    }
    if steps.capped && fed {
        tracing::warn!(
            "stall: no frame for {} s; this stall no longer feeds the title's watchdog, which ends the run unless \
             frames resume",
            seen.frameless_ms / 1000
        );
    }
    if steps.ended && fed {
        tracing::info!(
            "stall: frames resumed after {} ms without one; the title's watchdog was fed through it",
            seen.frameless_ms
        );
    }
}

#[cfg(test)]
mod submission_stall_tests {
    use super::*;

    fn stalled(now_ms: u64, frameless_ms: u64, phase: u64, phase_ms: u64, pressure: bool, card_ms: u64) -> Seen {
        let pressure = if pressure { Pressure::PastTarget } else { Pressure::None };
        Seen { now_ms, frame_moved: false, frameless_ms, phase, phase_ms, pressure, card_ms }
    }

    #[test]
    fn parse_stall_s_reads_padded_number_and_defaults_to_20() {
        assert_eq!(parse_stall_s(None), 20);
        assert_eq!(parse_stall_s(Some("30")), 30);
        assert_eq!(parse_stall_s(Some(" 0 ")), 0);
        assert_eq!(parse_stall_s(Some("soon")), 20);
    }

    #[test]
    fn submission_stall_feed_trim_and_cap_transitions() {
        let mut stall = SubmissionStall::default();
        assert_eq!(stall.see(stalled(10_000, 10_000, 0, 10_000, true, 10_000)), Steps::default());
        assert_eq!(stall.see(stalled(10_000, 10_000, 3, 10_000, true, 10_000)), Steps::default());
        assert_eq!(stall.see(stalled(10_000, 10_000, 1, 1_999, true, 10_000)), Steps::default());
        assert_eq!(stall.see(stalled(10_000, 10_000, 1, 4_000, false, 1_999)), Steps::default());
        assert!(!stall.fed);

        let first = stall.see(stalled(50_000, 3_000, 2, 2_500, false, 2_500));
        assert_eq!(first, Steps { feed_until: 51_000, began: true, ..Steps::default() });
        let later = stall.see(stalled(70_000, 23_000, 2, 22_500, false, 22_500));
        assert_eq!(later, Steps { feed_until: 71_000, ..Steps::default() });

        assert_eq!(stall.see(stalled(166_600, 119_600, 2, 119_600, true, 119_600)).feed_until, 167_000);
        assert_eq!(
            stall.see(stalled(167_000, 120_000, 2, 120_000, true, 120_000)),
            Steps { capped: true, ..Steps::default() }
        );
        assert_eq!(stall.see(stalled(200_000, 153_000, 2, 153_000, true, 153_000)), Steps::default());

        assert_eq!(
            stall.see(Seen { now_ms: 201_000, frame_moved: true, ..Seen::default() }),
            Steps { ended: true, ..Steps::default() }
        );
        assert_eq!(
            SubmissionStall::default().see(Seen { frame_moved: true, ..Seen::default() }),
            Steps::default()
        );
    }

    #[test]
    fn query_stuck_feeds_without_trim_and_past_target_trims_once_at_5s() {
        let mut s1 = SubmissionStall::default();
        let stuck = Seen { pressure: Pressure::QueryStuck, ..stalled(30_000, 9_000, 1, 9_000, false, 0) };
        assert_eq!(s1.see(stuck), Steps { feed_until: 31_000, began: true, ..Steps::default() });

        let mut s2 = SubmissionStall::default();
        assert!(!s2.see(stalled(10_000, 10_000, 1, 4_999, true, 0)).trim);
        assert!(!s2.see(stalled(10_000, 10_000, 2, 6_000, true, 6_000)).trim);
        assert!(s2.see(stalled(10_000, 10_000, 1, 5_000, true, 0)).trim);
        assert!(!s2.see(stalled(11_000, 11_000, 1, 6_000, true, 0)).trim);

        let late = SubmissionStall::default().see(stalled(200_000, 150_000, 1, 6_000, true, 0));
        assert!(late.trim && late.feed_until == 0);
    }

    #[test]
    fn sample_pressure_notes_lease_and_told_mailbox() {
        assert!(leased(51_000, 50_999));
        assert!(!leased(51_000, 51_000));
        assert!(!leased(0, 50_000));

        assert_eq!(noted_since(Doing::CardSubmit, 4_000, Doing::CardWait, 9_000), 4_000);
        assert_eq!(noted_since(Doing::GuardsLock, 4_000, Doing::CardWait, 9_000), 9_000);
        let notes = [(Doing::GuardsLock, 1_000), (Doing::CardSubmit, 4_000), (Doing::CardWait, 7_000)];
        assert_eq!(card_ms_from_notes(10_000, notes.into_iter()), 6_000);

        let sample = Sample::new();
        assert_eq!(sample.pressure(60_000), Pressure::None);
        sample.begin(10_000);
        sample.end(Some(true), 10_010);
        assert_eq!(sample.pressure(12_010), Pressure::PastTarget);
        assert_eq!(sample.pressure(12_011), Pressure::None);
        sample.begin(20_000);
        assert_eq!(sample.pressure(21_999), Pressure::None);
        assert_eq!(sample.pressure(22_000), Pressure::QueryStuck);
        sample.end(Some(false), 22_050);
        assert_eq!(sample.pressure(22_100), Pressure::None);

        let (until, told) = (AtomicU64::new(0), Told::new());
        let mut lease = Lease::new(7, 1_000, &until, &told);
        lease.tick(4_000, 7, (2, 2_500), Pressure::None, 2_500);
        assert_eq!(until.load(Relaxed), 5_000);
        assert!(told.take().expect("began").1.began);
        lease.tick(4_200, 7, (2, 2_700), Pressure::None, 0);
        assert_eq!(until.load(Relaxed), 0);
        let moved = lease.tick(4_300, 8, (0, 0), Pressure::None, 0);
        assert!(moved.ended);
        assert_eq!(told.take().expect("ended").0.frameless_ms, 3_300);
        assert_eq!(told.take(), None);
    }

    #[test]
    fn card_watch_feeds_on_5s_fence_stall_or_1s_removal_query_and_caps_at_60s() {
        assert!(parse_card_watch_enabled(None));
        assert!(parse_card_watch_enabled(Some("1")));
        assert!(!parse_card_watch_enabled(Some("0")));
        assert!(!parse_card_watch_enabled(Some("off")));

        let mut w = CardWatch::new(0);
        assert_eq!(w.see(100, 10, 12, false, (0, 0)), CardWatchSeen::Quiet);
        assert_eq!(w.see(4_999, 10, 26, false, (0, 0)), CardWatchSeen::Quiet);
        assert_eq!(w.see(5_100, 10, 26, false, (0, 0)), CardWatchSeen::Feed);
        assert_eq!(w.see(13_000, 10, 26, false, (5, 5)), CardWatchSeen::Feed);
        assert_eq!(
            w.see(13_500, 26, 26, false, (5, 5)),
            CardWatchSeen::Ended { stood_ms: 13_400, end: StallEnd::Recovered }
        );

        let mut capped = CardWatch::new(0);
        capped.see(1_000, 10, 26, false, (0, 0));
        assert_eq!(capped.see(30_000, 10, 26, false, (0, 0)), CardWatchSeen::Feed);
        assert_eq!(capped.see(60_999, 10, 26, false, (0, 0)), CardWatchSeen::Feed);
        assert_eq!(
            capped.see(61_000, 10, 26, false, (0, 0)),
            CardWatchSeen::Ended { stood_ms: 60_000, end: StallEnd::TimeLimit }
        );
        assert_eq!(capped.see(90_000, 10, 26, false, (0, 0)), CardWatchSeen::Quiet);

        let mut removing = CardWatch::new(0);
        removing.see(1_000, 10, 26, false, (3, 3));
        assert_eq!(removing.see(8_000, 10, 26, false, (3, 3)), CardWatchSeen::Feed);
        assert_eq!(
            removing.see(14_000, u64::MAX, 26, false, (4, 3)),
            CardWatchSeen::Ended { stood_ms: 13_000, end: StallEnd::ReadsReached }
        );
        assert_eq!(removing.see(14_900, u64::MAX, 26, false, (4, 3)), CardWatchSeen::Quiet);
        assert_eq!(removing.see(15_000, u64::MAX, 26, false, (5, 3)), CardWatchSeen::Feed);
        assert_eq!(
            removing.see(32_000, u64::MAX, 26, true, (6, 5)),
            CardWatchSeen::Ended { stood_ms: 31_000, end: StallEnd::Removed }
        );
    }

    #[test]
    fn planned_wait_holds_until_drop_or_610s_cap() {
        let count = Box::leak(Box::new(AtomicU32::new(0)));
        let mut since = PlannedSince::default();
        let t0 = std::time::Instant::now();
        assert!(!since.holds(count.load(Relaxed), t0));
        let guard = planned_in(count);
        assert!(since.holds(count.load(Relaxed), t0));
        assert!(since.holds(count.load(Relaxed), t0 + std::time::Duration::from_secs(609)));
        assert!(!since.holds(count.load(Relaxed), t0 + PLANNED_MOST));
        drop(guard);
        assert_eq!(count.load(Relaxed), 0);
        assert!(!since.holds(count.load(Relaxed), t0 + std::time::Duration::from_secs(1)));
    }

    #[test]
    fn removal_check_due_runs_once_per_second_after_first_report() {
        assert!(!removal_check_due(0, 19, 0));
        assert!(!removal_check_due(0, 25, 0));
        assert!(removal_check_due(1, 20, 0));
        assert!(!removal_check_due(1, 20, 20));
        assert!(removal_check_due(1, 21, 20));
        assert!(removal_check_due(2, 60, 59));
    }

    #[test]
    fn noted_lock_is_64b_aligned_and_tracks_last_taker() {
        assert_eq!(std::mem::align_of::<NotedLock<std::sync::Mutex<u32>>>(), 64);
        assert_eq!(std::mem::align_of::<NotedLock<std::sync::RwLock<u32>>>(), 64);
        let lock = NotedLock::new(std::sync::Mutex::new(0u32));
        assert_eq!(lock.taker(), (0, 0));
        assert_eq!(std::mem::align_of_val(&lock), 64);
        let lock_offset = (&raw const lock.lock as usize) - (&raw const lock as usize);
        assert_eq!(lock_offset, 16);
        let other = std::thread::scope(|s| {
            s.spawn(|| {
                let _g = lock.lock().unwrap();
                lock.took();
                u64::from(thread_id())
            })
            .join()
            .unwrap()
        });
        assert_eq!(lock.taker().0, other);
        let _g = lock.lock().unwrap();
        lock.took();
        assert_eq!(lock.taker().0, u64::from(thread_id()));
        assert_ne!(lock.taker().0, other);
    }
}
