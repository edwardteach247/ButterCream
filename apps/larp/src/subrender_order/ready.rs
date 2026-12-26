// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! `LARP_RECORD_READY`: a recording thread takes a task that can run now.
//!
//! A task's list may depend on something (its first word: a counter the
//! title makes negative, `sub_140005940`, when the thing is done; a thread
//! that steps it up and finds it above zero waits on the kernel object beside
//! it, `title+0x43C42E6`). The title's thread takes the ring's next task first
//! and waits afterwards, so it stands still with a task while others that
//! could run lie in the ring. With the longest first that is worse than as
//! queued: the longest of the tasks that depend on something are taken at the
//! row's begin.
//!
//! When `LARP_LF_RING=0` (stock `RING_LOCK` path), the thread's taking of the
//! ring's lock (`title+0x43C42AC`) is replaced here (`lock_and_look`). Under the
//! lock the ring's first task is looked at: if it can run, all is as before.
//! If not, the first one in the ring's order that can, and that is in reach of
//! the hand-over places (`super::REACH`), is put before it, keeping relative
//! order. If none can while the render thread is still making the row's tasks,
//! the lock is released and rechecked when a task is added, up to [`LOOK`].
//!
//! When ButterCream's 256-slot lock-free ring (`LF_RING`, default ON) is
//! active, `lf_ring_pop_hook` already scans for ready tasks within `REACH`;
//! `can_take` integrates `LARP_RECORD_WAITS_APART` (phase 90's 56-item wait)
//! and `LARP_RECORD_READY=1|report` invariant checks (`EARLY`, `TWICE`, `FAR`,
//! `ORDER`, `PARTLY`) and `LARP_RECORD_BOOST` seamlessly.

use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed},
};
use std::time::{Duration, Instant};

use super::{BASE, COUNT, LOCK, REACH, RING, RING_LEN, TAKEN, TASK, TASKS, UNLOCK, bytes, read};

/// The call with which a thread takes the ring's lock to take a task.
const TAKE_CALL: usize = 0x043c_42ac;
/// Title wait helper (`title+0x02a1be0`) for `LARP_RECORD_WAITS_APART`.
const WAIT: usize = 0x002a_1be0;
/// How long a thread that finds no task that can run looks again before it
/// takes one that cannot.
const LOOK: Duration = Duration::from_micros(300);

/// The ring's put index, stepped under its lock with every task added.
const PUT: usize = 0x09c3_be48;

/// The render thread is still making the row's tasks.
static MAKING: AtomicBool = AtomicBool::new(false);
/// Counted (`LARP_RECORD_READY=1|report`).
static CHECKING: AtomicBool = AtomicBool::new(false);
/// Tasks are taken by whether they can run (`lock_and_look` or `LF_RING`).
static TAKING: AtomicBool = AtomicBool::new(false);
/// Whether `ready` replaced `TAKE_CALL` (`title+0x43C42AC`) on the `RING_LOCK` path.
static OWNS_TAKE_CALL: AtomicBool = AtomicBool::new(false);

/// Returns `true` when `ready` installed `lock_and_look` at `0x043C_42AC`
/// (so `subrender_lpt` must not attempt to overwrite the same call site).
#[inline]
pub(crate) fn owns_take_call() -> bool {
    OWNS_TAKE_CALL.load(Relaxed)
}

/// Whether the list of `task` can run now.
///
/// # Safety
/// `task` is a task of the title's whose list lives.
pub(super) unsafe fn can_run(task: u64) -> bool {
    // SAFETY: a task's first word is its list, a list's the counter of what
    // it depends on or none; the title changes it with interlocked steps.
    unsafe {
        let depends = read::<u64>(read::<u64>(task as usize) as usize);
        depends == 0 || (*(depends as *const AtomicI32)).load(Acquire) < 0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Take {
    /// The ring's first entry, which can run or ends the row.
    First,
    /// Another task, put first.
    Moved,
    /// No task can run now.
    NoneCan,
}

/// Puts the first task that can run, fewer than `reach` numbers above the
/// lowest one left, before the others of its row. The ring's entries are the
/// `count` behind `taken`; a zero ends the row.
fn put_first(
    ring: &mut [u64],
    taken: usize,
    count: usize,
    reach: usize,
    can_run: impl Fn(u64) -> bool,
    number: impl Fn(u64) -> usize,
) -> Take {
    let long = ring.len();
    let at = |k: usize| (taken + 1 + k) % long;
    if count == 0 || ring[at(0)] == 0 || can_run(ring[at(0)]) {
        return Take::First;
    }
    let tasks = (0..count.min(long)).take_while(|&k| ring[at(k)] != 0).count();
    let lowest = (0..tasks).map(|k| number(ring[at(k)])).min().unwrap_or(0);
    let Some(found) = (1..tasks).find(|&k| number(ring[at(k)]) < lowest + reach && can_run(ring[at(k)])) else {
        return Take::NoneCan;
    };
    let task = ring[at(found)];
    for k in (1..=found).rev() {
        ring[at(k)] = ring[at(k - 1)];
    }
    ring[at(0)] = task;
    Take::Moved
}

/// In place of the title's `lock(ring)` at [`TAKE_CALL`]: the lock, taken with
/// a task that can run first in the ring.
extern "system" fn lock_and_look(lock: usize) -> u64 {
    let base = BASE.load(Relaxed);
    type Locking = unsafe extern "system" fn(usize) -> u64;
    // SAFETY: the title's lock and unlock, as its own code calls them.
    let (take, let_go) = unsafe {
        (
            std::mem::transmute::<usize, Locking>(base + LOCK),
            std::mem::transmute::<usize, Locking>(base + UNLOCK),
        )
    };
    let mut since: Option<Instant> = None;
    loop {
        // SAFETY: as the call replaced.
        let result = unsafe { take(lock) };
        if !TAKING.load(Relaxed) {
            return result;
        }
        // SAFETY: the ring and its words, under its lock; the tasks in it
        // live until the render thread has waited for them.
        let found = unsafe {
            let ring = std::slice::from_raw_parts_mut((base + RING) as *mut u64, RING_LEN);
            let (taken, count) = (read::<u32>(base + TAKEN) as usize, read::<u32>(base + COUNT) as usize);
            put_first(
                ring,
                taken,
                count,
                REACH,
                |task| can_take(base, task),
                |task| (task as usize).wrapping_sub(base + TASKS) / TASK,
            )
        };
        let done = match found {
            Take::First => true,
            Take::Moved => {
                MOVED.fetch_add(1, Relaxed);
                true
            }
            Take::NoneCan => {
                let over = !MAKING.load(Relaxed) || since.get_or_insert_with(Instant::now).elapsed() >= LOOK;
                if over {
                    NONE_CAN.fetch_add(1, Relaxed);
                }
                over
            }
        };
        if done {
            if let Some(at) = since {
                LOOKED.fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
            }
            return result;
        }
        // SAFETY: the title's word, read while this thread holds the lock
        // and, after it, as a hint only.
        let put = unsafe { &*((base + PUT) as *const AtomicU32) };
        let seen = put.load(Relaxed);
        // SAFETY: as above; taken by this thread.
        unsafe { let_go(lock) };
        while put.load(Relaxed) == seen && MAKING.load(Relaxed) && since.is_some_and(|at| at.elapsed() < LOOK) {
            for _ in 0..32 {
                std::hint::spin_loop();
            }
        }
    }
}

// ------------------------------------------------------------- the checks

static ROWS: AtomicU32 = AtomicU32::new(0);
static RAN: AtomicU64 = AtomicU64::new(0);
/// Tasks put first; tasks taken though they could not run, no other could;
/// ns spent looking again.
static MOVED: AtomicU64 = AtomicU64::new(0);
static NONE_CAN: AtomicU64 = AtomicU64::new(0);
static LOOKED: AtomicU64 = AtomicU64::new(0);
/// Must be zero: began before what it depends on; began twice; handed on out
/// of order; a row not handed on whole. (`FAR` is allowed: began 64 or more
/// above one not done.)
static EARLY: AtomicU64 = AtomicU64::new(0);
static TWICE: AtomicU64 = AtomicU64::new(0);
static FAR: AtomicU64 = AtomicU64::new(0);
static ORDER: AtomicU64 = AtomicU64::new(0);
static PARTLY: AtomicU64 = AtomicU64::new(0);

/// The row ([`ROWS`]) each task last began and was done in, by its number.
static BEGAN: [AtomicU32; RING_LEN] = [const { AtomicU32::new(0) }; RING_LEN];
static DONE: [AtomicU32; RING_LEN] = [const { AtomicU32::new(0) }; RING_LEN];
/// Tasks made and handed on in the row (the render thread's).
static MADE: AtomicUsize = AtomicUsize::new(0);
static HANDED: AtomicUsize = AtomicUsize::new(0);
/// Places the lists are handed on through.
const PLACES: usize = 64;

#[inline]
pub(super) fn checking() -> bool {
    CHECKING.load(Relaxed)
}

/// The render thread begins a row; no task of it is made yet.
pub(super) fn row() {
    if TAKING.load(Relaxed) {
        MAKING.store(true, Relaxed);
    }
    if !checking() {
        return;
    }
    if MADE.swap(0, Relaxed) != HANDED.swap(0, Relaxed) {
        PARTLY.fetch_add(1, Relaxed);
    }
    ROWS.fetch_add(1, Relaxed);
    static SAID: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    if let Ok(mut said) = SAID.try_lock()
        && said.get_or_insert_with(Instant::now).elapsed() >= Duration::from_secs(60)
    {
        *said = Some(Instant::now());
        say("so far");
    }
}

pub(super) fn made() {
    if checking() {
        MADE.fetch_add(1, Relaxed);
    }
}

/// The render thread begins to wait for the task `number`, to hand it on.
pub(super) fn awaited(number: usize) {
    if MAKING.load(Relaxed) {
        MAKING.store(false, Relaxed);
    }
    if checking() && HANDED.fetch_add(1, Relaxed) != number {
        ORDER.fetch_add(1, Relaxed);
    }
}

/// A thread is about to run `task`, the row's task `number`.
///
/// # Safety
/// As [`can_run`].
pub(super) unsafe fn begins(task: u64, number: usize) {
    if !checking() || number >= RING_LEN {
        return;
    }
    RAN.fetch_add(1, Relaxed);
    // SAFETY: the caller's promise.
    if unsafe { !can_run(task) } {
        EARLY.fetch_add(1, Relaxed);
    }
    let row = ROWS.load(Relaxed);
    if BEGAN[number].swap(row, Relaxed) == row {
        TWICE.fetch_add(1, Relaxed);
    }
    if number >= PLACES && DONE[..=number - PLACES].iter().any(|d| d.load(Relaxed) != row) {
        FAR.fetch_add(1, Relaxed);
    }
}

/// It has run.
pub(super) fn ended(number: usize) {
    if checking()
        && let Some(done) = DONE.get(number)
    {
        done.store(ROWS.load(Relaxed), Relaxed);
    }
}

/// Logs summary at process exit when `LARP_RECORD_READY` checking is enabled.
pub(super) fn at_exit() {
    if checking() {
        say("at exit");
    }
}

fn say(when: &str) {
    let n = |a: &AtomicU64| a.load(Relaxed);
    let rows = ROWS.load(Relaxed).max(1);
    tracing::info!(
        "recording tasks that can run first (LARP_RECORD_READY{}) {when}: {} rows, {} tasks; put first {} ({:.2} a row), none could run {} \
         ({:.2} a row), looked again {:.3} ms a row, begun 64 or more above one not done {}; must be zero: begun before what they depend on {}, begun twice {}, \
         handed on out of order {}, rows not handed on whole {}",
        if TAKING.load(Relaxed) { "" } else { "=report, the order unchanged" },
        rows,
        n(&RAN),
        n(&MOVED),
        n(&MOVED) as f64 / f64::from(rows),
        n(&NONE_CAN),
        n(&NONE_CAN) as f64 / f64::from(rows),
        n(&LOOKED) as f64 / 1e6 / f64::from(rows),
        n(&FAR),
        n(&EARLY),
        n(&TWICE),
        n(&ORDER),
        n(&PARTLY)
    );
}

// -------------------------------------------------------------- phase 90

/// `LARP_RECORD_WAITS_APART=1` (off by default): phase 90 (`+0x527B80`)
/// goes through up to 56 things registered for it (`+0x32B500`) and waits for
/// the counter of each, at +20h, before it uses it (`title+0x0527B99`).
const WAIT_CALL: usize = 0x0052_7bcd;
const PHASE_90: u64 = 0x0052_7b80;
/// How many are registered, and the pointers to them.
const REGISTERED: usize = 0x0856_4294;
const THINGS: usize = 0x0765_09b0;
const MOST_THINGS: usize = 56;
/// The phase's loop over them, as the build has it: its length and FNV-1a 64.
const LOOP: (usize, usize, u64) = (0x0052_7b80, 0x58, 0x5d52_e0f2_af42_640c);
static APART: AtomicBool = AtomicBool::new(false);

/// Whether a thread should take `task` now: it can run, `subrender_lpt` deems
/// it ready, and if it is phase 90's (with `LARP_RECORD_WAITS_APART=1`), all
/// registered items are done.
///
/// # Safety
/// As [`can_run`], the task in the ring.
pub(super) unsafe fn can_take(base: usize, task: u64) -> bool {
    // SAFETY: the caller's promise; the words phase 90 itself reads.
    unsafe {
        if !can_run(task) || !crate::subrender_lpt::is_task_ready(task) {
            return false;
        }
        phase90_ready(base, task)
    }
}

/// Fast extra readiness check for `LF_RING`'s `lf_ring_pop_hook` (after
/// `subrender_lpt::is_task_ready` has already verified the dependency counter).
///
/// # Safety
/// As [`can_run`].
#[inline]
pub(super) unsafe fn phase90_ready(base: usize, task: u64) -> bool {
    if !APART.load(Relaxed) {
        return true;
    }
    // SAFETY: live task pointer and verified build 1.0.2.1 phase 90 globals.
    unsafe {
        if read::<u64>(read::<u64>(task as usize) as usize + 8) != base as u64 + PHASE_90 {
            return true;
        }
        let count = (read::<u32>(base + REGISTERED) as usize).min(MOST_THINGS);
        all_done(std::slice::from_raw_parts((base + THINGS) as *const u64, count))
    }
}

/// # Safety
/// Each is a thing of the title's with its counter at +20h.
unsafe fn all_done(things: &[u64]) -> bool {
    // SAFETY: the caller's promise.
    things.iter().all(|&t| unsafe { (*((t + 0x20) as *const AtomicI32)).load(Acquire) } < 0)
}

thread_local! {
    /// Micros the thread's task has waited at [`WAIT_CALL`].
    static WAITED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

extern "system" fn wait(object: usize, times: u32) -> u64 {
    type Wait = unsafe extern "system" fn(usize, u32) -> u64;
    // SAFETY: the title's function the call went to.
    let wait = unsafe { std::mem::transmute::<usize, Wait>(BASE.load(Relaxed) + WAIT) };
    let began = Instant::now();
    // SAFETY: the title's own arguments.
    let result = unsafe { wait(object, times) };
    WAITED.set(
        WAITED
            .get()
            .saturating_add(began.elapsed().as_micros().min(u128::from(u32::MAX)) as u32),
    );
    result
}

/// What the task that ran on this thread waited at [`WAIT_CALL`], in micros.
pub(super) fn waited() -> u32 {
    if !APART.load(Relaxed) {
        return 0;
    }
    WAITED.take()
}

// ------------------------------------------------------------- the boost

/// `LARP_RECORD_BOOST=78` (off by default): the thread that runs a task of a
/// phase given by number has the highest priority of its class meanwhile.
static BOOST: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
static BOOSTING: AtomicBool = AtomicBool::new(false);

fn phases(text: &str) -> Option<Vec<u32>> {
    match text.trim() {
        "" | "0" | "off" => Some(Vec::new()),
        text => text.split(',').map(|p| p.trim().parse().ok()).collect(),
    }
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut core::ffi::c_void;
    fn GetThreadPriority(thread: *mut core::ffi::c_void) -> i32;
    fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
}
const TIME_CRITICAL: i32 = 15;
const ERROR: i32 = i32::MAX;

/// Raises this thread's priority if it is about to run a task of a phase
/// asked for; what it was, for [`lower`].
///
/// # Safety
/// As [`can_run`].
pub(super) unsafe fn raise(task: u64) -> Option<i32> {
    if !BOOSTING.load(Relaxed) {
        return None;
    }
    // SAFETY: the caller's promise; a list's phase is at +1Ch.
    let phase = unsafe { read::<u32>(read::<u64>(task as usize) as usize + 0x1c) };
    if !BOOST.get().is_some_and(|b| b.contains(&phase)) {
        return None;
    }
    // SAFETY: this thread's pseudo handle.
    unsafe {
        let was = GetThreadPriority(GetCurrentThread());
        (was != ERROR && SetThreadPriority(GetCurrentThread(), TIME_CRITICAL) != 0).then_some(was)
    }
}

pub(super) fn lower(was: Option<i32>) {
    if let Some(was) = was {
        // SAFETY: as above.
        unsafe { SetThreadPriority(GetCurrentThread(), was) };
    }
}

// ----------------------------------------------------------- the switches

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    /// The counting alone.
    Report,
    On,
}

fn mode_of(text: &str) -> Option<Mode> {
    match text.trim() {
        "" | "0" | "off" => Some(Mode::Off),
        "report" => Some(Mode::Report),
        "1" | "on" => Some(Mode::On),
        _ => None,
    }
}

/// Puts `hook` in the place of the title's call of `target` at `site`.
///
/// # Safety
/// As [`install`]; `hook` can stand in for `target`.
unsafe fn in_place(base: usize, site: usize, target: usize, hook: usize) -> bool {
    let old: [u8; 5] = match bytes(base, site, 5).try_into() {
        Ok(old) if larp_loader::callhook::is_call_to(bytes(base, site, 5), base + site, base + target) => old,
        _ => return false,
    };
    // SAFETY: the caller's promise; the call was found there.
    unsafe { larp_loader::call_site(base + site, &old, hook) }.is_ok()
}

/// The switches above, on top of the order's hooks.
///
/// # Safety
/// `base` is the title's mapped image as `super::check` found it, the order's
/// hooks are placed, and no title code runs yet.
pub(super) unsafe fn install(base: usize, lf_active: bool) {
    let text = |name: &str| std::env::var(name).unwrap_or_default();
    let asked = text("LARP_RECORD_READY");
    let mode = mode_of(&asked).unwrap_or_else(|| {
        tracing::warn!("LARP_RECORD_READY={asked}: not 1, report or 0; off");
        Mode::Off
    });
    if mode != Mode::Off {
        let taking = if mode == Mode::On {
            if lf_active {
                // ButterCream's LF_RING already replaces `0x043C_42A9..0x043C_42E1`
                // and checks readiness via `lf_ring_pop_hook`.
                true
            } else {
                // SAFETY: the caller's promise; `lock_and_look` takes the ring lock
                // in place of `TAKE_CALL`.
                let ok = unsafe { in_place(base, TAKE_CALL, LOCK, lock_and_look as *const () as usize) };
                if ok {
                    OWNS_TAKE_CALL.store(true, Relaxed);
                } else {
                    tracing::warn!(
                        "LARP_RECORD_READY: the call at title+0x43c42ac not replaced: the tasks are taken without regard to what they depend on"
                    );
                }
                ok
            }
        } else {
            false
        };
        TAKING.store(taking, Relaxed);
        CHECKING.store(true, Relaxed);
        tracing::info!(
            taking,
            lf_ring = lf_active,
            "LARP_RECORD_READY: recording tasks that can run are taken first; what must not happen is counted"
        );
    }
    if matches!(text("LARP_RECORD_WAITS_APART").trim(), "1" | "on") {
        // SAFETY: as above; the function given calls the one it stands for.
        let placed = super::fnv1a64(bytes(base, LOOP.0, LOOP.1)) == LOOP.2
            && unsafe { in_place(base, WAIT_CALL, WAIT, wait as *const () as usize) };
        APART.store(placed, Relaxed);
        tracing::info!(
            placed,
            "LARP_RECORD_WAITS_APART: phase 90's wait for its jobs is left out of how long it is taken to be"
        );
    }
    let asked = text("LARP_RECORD_BOOST");
    match phases(&asked) {
        Some(phases) if phases.is_empty() => {}
        Some(phases) => {
            tracing::info!(
                ?phases,
                "LARP_RECORD_BOOST: these phases are recorded at the highest priority of the process's class"
            );
            let _ = BOOST.set(phases);
            BOOSTING.store(true, Relaxed);
        }
        None => tracing::warn!("LARP_RECORD_BOOST={asked}: no phase numbers with commas between; off"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tasks are their number plus one.
    fn number(task: u64) -> usize {
        task as usize - 1
    }

    #[test]
    fn the_first_that_can_run_is_put_first() {
        let mut ring = [0u64; 8];
        // Across the ring's end: 3, 1, 4, 2, then the row's end, then 9.
        for (k, t) in [3, 1, 4, 2, 0, 9].into_iter().enumerate() {
            ring[(6 + 1 + k) % 8] = t;
        }
        let order = |ring: &[u64]| (0..6).map(|k| ring[(7 + k) % 8]).collect::<Vec<_>>();
        assert_eq!(put_first(&mut ring, 6, 6, 60, |t| t == 3 || t == 2, number), Take::First);
        assert_eq!(put_first(&mut ring, 6, 6, 60, |t| t == 4 || t == 2, number), Take::Moved);
        assert_eq!(order(&ring), [4, 3, 1, 2, 0, 9]);
        // Nothing of this row can run; the next row's is not looked at.
        assert_eq!(put_first(&mut ring, 6, 6, 60, |t| t == 9, number), Take::NoneCan);
        assert_eq!(order(&ring), [4, 3, 1, 2, 0, 9]);
        // Out of reach of the lowest left.
        assert_eq!(put_first(&mut ring, 6, 6, 1, |t| t == 2, number), Take::NoneCan);
        assert_eq!(put_first(&mut ring, 6, 6, 2, |t| t == 2, number), Take::Moved);
        assert_eq!(order(&ring), [2, 4, 3, 1, 0, 9]);
        // The row's end, and an empty ring.
        assert_eq!(put_first(&mut ring, 2, 2, 60, |_| false, number), Take::First);
        assert_eq!(put_first(&mut ring, 0, 0, 60, |_| false, number), Take::First);
    }

    #[test]
    fn rows_are_taken_whole_and_in_reach() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..300 {
            let tasks = 1 + next(119) as usize;
            let from: Vec<u64> = (0..tasks).map(|_| if next(3) == 0 { next(150) } else { 0 }).collect();
            let listed: Vec<(u32, u64, usize)> = (0..tasks).map(|n| (next(1000) as u32, n as u64 + 1, n)).collect();
            let mut ring = [0u64; RING_LEN];
            let mut taken = next(128) as usize;
            for (k, t) in super::super::in_reach(&listed, REACH).iter().enumerate() {
                ring[(taken + 1 + k) % RING_LEN] = t.1;
            }
            let mut count = tasks + 8;
            let mut done = vec![false; tasks];
            for now in 0..tasks as u64 {
                let can = |t: u64| from[number(t)] <= now;
                let found = put_first(&mut ring, taken, count, REACH, can, number);
                taken = (taken + 1) % RING_LEN;
                count -= 1;
                let task = number(ring[taken]);
                let lowest = done.iter().position(|d| !d).unwrap();
                assert!(!done[task] && task < lowest + PLACES, "{task} above {lowest}");
                let others = (lowest..tasks.min(lowest + REACH)).any(|n| !done[n] && from[n] <= now);
                assert_eq!(found == Take::NoneCan, !others, "only if none can");
                assert!(found == Take::NoneCan || from[task] <= now);
                done[task] = true;
            }
            assert!(done.iter().all(|&d| d));
            assert_eq!(
                put_first(&mut ring, taken, count, REACH, |_| false, number),
                Take::First,
                "the row's end"
            );
        }
    }

    #[test]
    fn a_list_can_run_once_its_counter_is_negative() {
        let counter = AtomicI32::new(0);
        let list = [std::ptr::from_ref(&counter) as u64, 0];
        let task = [list.as_ptr() as u64];
        let free = [0u64];
        let task_free = [free.as_ptr() as u64];
        // SAFETY: laid out as the title's: a task, its list, the counter.
        let can = || unsafe { can_run(task.as_ptr() as u64) };
        assert!(!can());
        counter.store(2, Relaxed);
        assert!(!can(), "two threads wait");
        counter.fetch_add(i32::MIN, Relaxed);
        assert!(can(), "done");
        counter.fetch_add(1, Relaxed);
        assert!(can(), "a thread that came later");
        // SAFETY: as above, with nothing it depends on.
        assert!(unsafe { can_run(task_free.as_ptr() as u64) });
    }

    #[test]
    fn phase_90_goes_through_things_that_are_done() {
        let things: Vec<[AtomicI32; 10]> = (0..3).map(|_| [const { AtomicI32::new(0) }; 10]).collect();
        let at: Vec<u64> = things.iter().map(|t| t.as_ptr() as u64).collect();
        // SAFETY: laid out as the title's, the counter at +20h.
        let done = |n: usize| unsafe { all_done(&at[..n]) };
        assert!(done(0) && !done(3));
        things[0][8].store(i32::MIN, Relaxed);
        things[1][8].store(i32::MIN + 1, Relaxed);
        assert!(done(2) && !done(3));
    }

    #[test]
    fn the_switches() {
        assert_eq!(mode_of(""), Some(Mode::Off));
        assert_eq!(mode_of("1"), Some(Mode::On));
        assert_eq!(mode_of("report"), Some(Mode::Report));
        assert_eq!(mode_of("yes"), None);
        assert_eq!(phases("0"), Some(vec![]));
        assert_eq!(phases("78, 1"), Some(vec![78, 1]));
        assert_eq!(phases("rt"), None);
    }
}
