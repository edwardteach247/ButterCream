// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! `LARP_JOIN_WAKE_PENDING=1` (off by default; read at start; unset, `0`,
//! `off` or empty: nothing placed): while the title's main thread is in a
//! task-graph join, every `Job_PoolSignalPending` (`rvadb::hle::joinwake::SIGNAL_PENDING`)
//! of pools 0 and 1 asks the title's own wake loop for `min(busy + queued, workers)`
//! where the title's rule would ask for fewer.
//!
//! **The title's rule (build 1.0.2.1):** `pool+0x1c` is the weight of the
//! pool's unfinished jobs. `Job_PoolSignalPending` asks for `ceil(weight / 16)`
//! workers and `Job_PoolWakeWorkers` (`rvadb::hle::joinwake::WAKE_WORKERS`) wakes
//! `min(that, workers) - busy`. When pool-0 workers are busy running pool-1
//! jobs (linked via `+0x28`/`+0x30`) or jobs are light (<16), `ceil(w/16)` can
//! under-wake. This entry hook raises `edx` (`weight`) to `16 * want` while a
//! main-thread join is open and spills pool 0's excess to its linked pool.

use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Relaxed, SeqCst},
};

use larp_loader::callhook::{self, Regs};

use crate::joinwake::{PoolState, SIGNAL_PENDING};

/// `push rsi; push rdi; sub rsp,0x28` (full body verified by `joinwake`).
const SIGNAL_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28];

fn parse(v: Option<&str>) -> Result<bool, String> {
    match v.map(str::trim) {
        None | Some("") | Some("0") | Some("off") => Ok(false),
        Some("1") | Some("on") => Ok(true),
        Some(o) => Err(o.to_string()),
    }
}

/// Whether `LARP_JOIN_WAKE_PENDING=1` is requested (invalid value warns, off).
pub(crate) fn requested() -> bool {
    parse(std::env::var("LARP_JOIN_WAKE_PENDING").ok().as_deref()).unwrap_or_else(|o| {
        tracing::warn!("join wake pending (LARP_JOIN_WAKE_PENDING={o}): not 1; nothing placed");
        false
    })
}

/// Whether `LARP_JOIN_WAKE_PENDING` hook is active.
#[inline]
pub(crate) fn active() -> bool {
    ON.load(Relaxed)
}

// ---- state ----

/// Alone on its cache line: read at every signal.
#[repr(align(128))]
struct Line<T>(T);

static ON: AtomicBool = AtomicBool::new(false);
/// Whether a main-thread join is open.
static OPEN: Line<AtomicBool> = Line(AtomicBool::new(false));

const SIGNALS: usize = 0;
const RAISED: usize = 1;
const RAISED_LINKED: usize = 2;
const EXTRA0: usize = 3;
const EXTRA1: usize = 4;
const EXTRA_SPILL: usize = 5;
const BAD_POOL: usize = 6;
const BAD_LINK: usize = 7;
pub(crate) const KINDS: usize = 8;

const STRIPES: usize = 32;
/// Counters, a cache line a stripe, the stripe by thread id.
static C: [Line<[AtomicU64; KINDS]>; STRIPES] = [const { Line([const { AtomicU64::new(0) }; KINDS]) }; STRIPES];

fn stripe() -> &'static [AtomicU64; KINDS] {
    // SAFETY: plain Win32 TEB query.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    &C[(tid >> 2) as usize % STRIPES].0
}

fn take() -> [u64; KINDS] {
    std::array::from_fn(|k| C.iter().map(|s| s.0[k].load(Relaxed)).sum())
}

/// A main-thread join that will wait begins. Called before its queues are read.
pub(crate) fn join_open() {
    if ON.load(Relaxed) {
        OPEN.0.swap(true, SeqCst);
    }
}

/// That join has ended.
pub(crate) fn join_closed() {
    if ON.load(Relaxed) {
        OPEN.0.store(false, Relaxed);
    }
}

// ---- the rule ----

/// The workers the title's signal asks its wake loop for at `weight`.
fn title_ask(weight: u32) -> u32 {
    weight.wrapping_add(15) >> 4
}

/// The weight to signal with instead of `weight`, and how many more workers
/// that wakes, if the title's rule asks for fewer than `min(busy + queued, workers)`.
fn raise(weight: u32, p: PoolState) -> Option<(u32, u32)> {
    if p.queued == 0 {
        return None;
    }
    let want = (p.busy + p.queued).min(p.n);
    let title = title_ask(weight);
    // `title >= n`: the title asks for all (and spills the rest): kept.
    if want <= title.max(p.busy) {
        return None;
    }
    Some((want * 16, want - title.max(p.busy)))
}

/// The same for the linked pool `q`: what to ask its wake loop for when pool
/// `p` has more queued than workers, and how many more that wakes than the
/// title's own overflow.
fn spill(weight: u32, p: PoolState, q: PoolState) -> Option<(u32, u32)> {
    let excess = (p.busy + p.queued).saturating_sub(p.n);
    if excess == 0 {
        return None;
    }
    let ask = (q.busy + excess).min(q.n);
    // As the title compares it (signed).
    let title = (title_ask(weight) as i32).saturating_sub(p.n as i32).max(0) as u32;
    let have = title.min(q.n).max(q.busy);
    (ask > have).then(|| (ask, ask - have))
}

/// `Job_PoolSignalPending` entered: `rcx` = the pool, `edx` = its weight.
unsafe extern "C" fn signalled(regs: *mut Regs) {
    // After the caller's `lock xadd`: not read before it.
    if !OPEN.0.load(Relaxed) {
        return;
    }
    // SAFETY: `callhook`'s saved registers.
    let (pool, weight) = unsafe { ((*regs).rcx as usize, (*regs).rdx as u32) };
    let Some(i) = (0..2).find(|&i| crate::joinwake::pool_addr(i) == pool) else {
        return;
    };
    let plan = crate::hookguard::guard("join wake pending (LARP_JOIN_WAKE_PENDING) at a signal", || {
        let c = stripe();
        c[SIGNALS].fetch_add(1, Relaxed);
        let Some(p) = crate::joinwake::state(i) else {
            c[BAD_POOL].fetch_add(1, Relaxed);
            return Plan::default();
        };
        let mut plan = Plan::default();
        if let Some((w, extra)) = raise(weight, p) {
            plan.weight = Some(w);
            c[RAISED].fetch_add(1, Relaxed);
            c[if i == 0 { EXTRA0 } else { EXTRA1 }].fetch_add(u64::from(extra), Relaxed);
            // SAFETY: the pool object `state` just checked.
            if unsafe { ((pool + 0x30) as *const usize).read_volatile() } != 0 {
                c[RAISED_LINKED].fetch_add(1, Relaxed);
            }
        }
        if i == 0 && p.busy + p.queued > p.n {
            // SAFETY: as above. Read once: main unlinks after the join.
            let link = unsafe { ((pool + 0x28) as *const usize).read_volatile() };
            if link != 0 {
                match (1..4)
                    .find(|&k| crate::joinwake::pool_addr(k) == link)
                    .and_then(crate::joinwake::state)
                {
                    Some(q) => {
                        if let Some((ask, extra)) = spill(weight, p, q) {
                            plan.link = (link, ask);
                            c[EXTRA_SPILL].fetch_add(u64::from(extra), Relaxed);
                        }
                    }
                    None => {
                        c[BAD_LINK].fetch_add(1, Relaxed);
                    }
                }
            }
        }
        plan
    });
    if let Some(w) = plan.weight {
        // SAFETY: `callhook`'s saved registers, restored before the function
        // runs. Its callers do not read `edx` after the call.
        unsafe { (*regs).rdx = u64::from(w) };
    }
    if plan.link.0 != 0 {
        crate::joinwake::title_wake(plan.link.0, plan.link.1);
    }
}

#[derive(Default)]
struct Plan {
    weight: Option<u32>,
    link: (usize, u32),
}

/// Places the hook. Called from `joinwake::install` once `joinwake` has
/// verified all pool bytes and hooked `TaskGraph_WaitAndReset`.
///
/// # Safety
/// `base` is the mapped title image and no title code runs yet.
pub(crate) unsafe fn setup(base: usize) -> bool {
    let refused = |e: &str| {
        let text = format!(
            "join wake pending (LARP_JOIN_WAKE_PENDING=1): refused: {e}; nothing placed (the title's wake rule is unchanged)"
        );
        eprintln!("{text}");
        tracing::warn!("{text}");
        false
    };
    if !crate::joinwake::pools_ok() {
        return refused("the job pools' code is not the known bytes");
    }
    if !crate::joinwake::active() {
        return refused("the join's start and return are not hooked");
    }
    // SAFETY: the caller's promise; the bytes are compared again there. No
    // code jumps into the first six bytes (the function's only entry).
    // Uses `hook_entry_int` because `Job_PoolSignalPending` takes only integer
    // arguments (`rcx = pool`, `edx = weight`).
    if let Err(e) = unsafe {
        callhook::hook_entry_int(
            larp_titledb::rvadb::resolve_rva(base, SIGNAL_PENDING),
            &SIGNAL_PROLOGUE,
            signalled,
        )
    } {
        return refused(&format!(
            "Job_PoolSignalPending's entry {:#x} not hooked ({e})",
            larp_titledb::rvadb::retail_va(SIGNAL_PENDING)
        ));
    }
    ON.store(true, Relaxed);
    tracing::info!(
        "join wake pending (LARP_JOIN_WAKE_PENDING=1): placed: Job_PoolSignalPending {:#x}; while a main-thread join is open a signal of \
         pools 0 and 1 asks the title's wake loop for min(busy + queued, workers) where the title's ceil(weight / 16) is less, pool 0's excess \
         for its linked pool (+0x28); no job, order or dependency changes",
        larp_titledb::rvadb::retail_va(SIGNAL_PENDING),
    );
    true
}

/// The counts so far (for periodic / exit differences); `None` when off.
pub(crate) fn counts() -> Option<[u64; KINDS]> {
    ON.load(Relaxed).then(take)
}

/// Logs one summary line. `joins`: main-thread joins ended.
pub(crate) fn line(now: &[u64; KINDS], before: &[u64; KINDS], joins: u64, when: &str) {
    let d: [u64; KINDS] = std::array::from_fn(|k| now[k].wrapping_sub(before[k]));
    tracing::info!(
        "join wake pending (LARP_JOIN_WAKE_PENDING=1){when}: signals with a join open {}, asked for more than the title in {} (pools linked in \
         {}), extra workers asked for {} (pool 0 {}, pool 1 {}, linked pool {}); main-thread joins {}; MUST BE ZERO: \
         pool not as made {}, linked pool unknown {}",
        d[SIGNALS],
        d[RAISED],
        d[RAISED_LINKED],
        d[EXTRA0] + d[EXTRA1] + d[EXTRA_SPILL],
        d[EXTRA0],
        d[EXTRA1],
        d[EXTRA_SPILL],
        joins,
        d[BAD_POOL],
        d[BAD_LINK],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's wake loop's count: workers it signals when asked.
    fn title_wakes(ask: u32, p: PoolState) -> u32 {
        ask.min(p.n).saturating_sub(p.busy)
    }

    #[test]
    fn switch_values() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("0")), Ok(false));
        assert_eq!(parse(Some(" off ")), Ok(false));
        assert_eq!(parse(Some("1")), Ok(true));
        assert!(parse(Some("report")).is_err());
    }

    #[test]
    fn same_pool_jobs_of_weight_16_need_no_help() {
        assert_eq!(raise(64, PoolState { n: 8, busy: 3, queued: 1 }), None);
    }

    #[test]
    fn a_node_behind_workers_busy_with_the_other_pools_jobs() {
        let p = PoolState { n: 8, busy: 3, queued: 1 };
        assert_eq!(title_wakes(title_ask(16), p), 0, "the title wakes nobody");
        let (w, extra) = raise(16, p).expect("raised");
        assert_eq!((w, extra), (64, 1));
        assert_eq!(title_wakes(title_ask(w), p), 1);
    }

    #[test]
    fn every_small_state_wakes_enough_and_never_too_many() {
        for n in [1u32, 5, 8] {
            for busy in 0..=n {
                for queued in 0..=20u32 {
                    for weight in (0..=400u32).step_by(8) {
                        let p = PoolState { n, busy, queued };
                        let used = raise(weight, p).map_or(weight, |r| r.0);
                        assert!(used >= weight, "never lowered");
                        let (was, is) = (title_wakes(title_ask(weight), p), title_wakes(title_ask(used), p));
                        assert_eq!(is - was, raise(weight, p).map_or(0, |r| r.1), "the count is what is added");
                        assert!(is + busy <= n);
                        assert!(is >= queued.min(n - busy), "a sleeper for each queued job");
                        assert_eq!(title_ask(used).saturating_sub(n), title_ask(weight).saturating_sub(n));
                    }
                }
            }
        }
    }

    #[test]
    fn overflow_to_the_linked_pool() {
        let p = PoolState { n: 8, busy: 8, queued: 1 };
        let q = PoolState { n: 5, busy: 2, queued: 0 };
        assert_eq!(spill(16 * 9, p, q), Some((3, 1)));
        assert_eq!(spill(16, PoolState { queued: 100, ..p }, q), Some((5, 3)), "at most its workers");
        assert_eq!(spill(16 * 13, PoolState { queued: 5, ..p }, q), None, "the title already asks for all five");
        assert_eq!(spill(16, p, PoolState { busy: 5, ..q }), None);
        assert_eq!(spill(16, PoolState { busy: 7, ..p }, q), None, "room in the pool itself");
    }

    #[test]
    fn prologue_is_the_compared_functions() {
        assert_eq!(SIGNAL_PROLOGUE, crate::joinwake::SIGNAL_BYTES[..6]);
    }

    #[test]
    fn with_the_titles_code() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        };
        use crate::joinwake::{SIGNAL_BYTES, WAKE_BYTES, WAKE_WORKERS};

        // SAFETY: fresh memory of ours; every write below is inside it.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 0x0720_0000, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        crate::joinwake::set_for_test(base);
        let (p0, p1) = (crate::joinwake::pool_addr(0), crate::joinwake::pool_addr(1));
        let mut signalled_events = vec![0u32; 13];
        let mut records = vec![0u64; 13 * 8];
        let mut queues = vec![0u8; 2 * 7 * 0x6008 + 8];
        // SAFETY: as above.
        unsafe {
            assert!(!VirtualAlloc((base + SIGNAL_PENDING) as _, 0x1000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
            assert!(!VirtualAlloc(p0 as _, 0x1000, MEM_COMMIT, PAGE_READWRITE).is_null());
            let put = |at: usize, b: &[u8]| std::ptr::copy_nonoverlapping(b.as_ptr(), at as *mut u8, b.len());
            put(base + SIGNAL_PENDING, &SIGNAL_BYTES);
            let mut wake = WAKE_BYTES;
            assert_eq!(wake[0x71], 0xe8);
            wake[0x72..0x76].copy_from_slice(&(0x100i32 - 0x76).to_le_bytes());
            put(base + WAKE_WORKERS, &wake);
            put(base + WAKE_WORKERS + 0x100, &[0xf0, 0xff, 0x01, 0xc3]);
            for (p, index, n, first) in [(p0, 0u32, 8u32, 0usize), (p1, 1, 5, 8)] {
                (p as *mut usize).write(records.as_mut_ptr().add(first * 8) as usize);
                ((p + 8) as *mut usize).write(queues.as_mut_ptr() as usize + index as usize * 7 * 0x6008);
                ((p + 0x10) as *mut u32).write(index);
                ((p + 0x14) as *mut u32).write(n);
                ((p + 0x18) as *mut u32).write(6);
                ((p + 0x28) as *mut usize).write(if index == 0 { p1 } else { p0 });
                ((p + 0x30) as *mut usize).write(if index == 0 { p1 } else { p0 });
            }
        }
        for (k, e) in signalled_events.iter_mut().enumerate() {
            records[k * 8 + 3] = e as *mut u32 as u64;
        }
        let recs = records.as_mut_ptr();
        let evs = signalled_events.as_mut_ptr();
        let q = queues.as_mut_ptr() as usize;
        let run = |busy: [usize; 2], queued: u32, weight: u32| -> (u32, u32) {
            // SAFETY: the arrays above; the title's code (its copy).
            unsafe {
                for k in 0..13 {
                    let b = if k < 8 { k < busy[0] } else { k - 8 < busy[1] };
                    (recs.add(k * 8 + 2) as *mut u32).write_volatile(u32::from(b));
                    evs.add(k).write_volatile(0);
                }
                ((q + 5 * 0x6008) as *mut u32).write_volatile(queued);
                let f: unsafe extern "C" fn(usize, u32) = std::mem::transmute(base + SIGNAL_PENDING);
                f(p0, weight);
                let sum = |r: std::ops::Range<usize>| r.map(|k| evs.add(k).read_volatile()).sum();
                (sum(0..8), sum(8..13))
            }
        };
        assert_eq!(run([3, 0], 1, 16), (0, 0));
        assert_eq!(run([3, 0], 1, 64), (1, 0));
        let title: Vec<_> = (0..=8).map(|b| run([b, 2], 3, 16 * 11)).collect();
        // SAFETY: our copy; nothing runs it now.
        unsafe { callhook::hook_entry_int(base + SIGNAL_PENDING, &SIGNAL_PROLOGUE, signalled) }.expect("hook");
        ON.store(true, Relaxed);
        assert_eq!(run([3, 0], 1, 16), (0, 0));
        assert_eq!((0..=8).map(|b| run([b, 2], 3, 16 * 11)).collect::<Vec<_>>(), title);
        assert_eq!(take(), [0; KINDS]);
        join_open();
        assert_eq!(run([3, 0], 1, 16), (1, 0));
        assert_eq!(run([3, 0], 0, 16), (0, 0), "nothing queued: the title's rule");
        assert_eq!(run([3, 0], 100, 16), (5, 5));
        assert_eq!(run([8, 2], 1, 16), (0, 1), "pool 0 full: one of pool 1");
        assert_eq!(run([8, 5], 9, 16), (0, 0));
        let c = take();
        assert_eq!(
            (c[SIGNALS], c[RAISED], c[EXTRA0], c[EXTRA_SPILL], c[BAD_POOL], c[BAD_LINK]),
            (5, 2, 6, 6, 0, 0)
        );
        join_closed();
        assert_eq!(run([3, 0], 1, 16), (0, 0));
        ON.store(false, Relaxed);
    }
}
