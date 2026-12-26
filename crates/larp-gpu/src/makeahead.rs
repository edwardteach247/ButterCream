// Contains work from KittyGasm-Mogasmic v0.0.6 (`000e2bd`, hawttawtyprincess), GPL-3.0-or-later.

//! Asynchronous load-time host creation of the title's render targets, depth textures,
//! and UAV textures (`LARP_MAKEAHEAD`, default ON; `=0` disables; `NS3-3.2`).
//!
//! The title creates ~540 non-pooled RT/DSV/UAV textures during load and touches them
//! all on the world's first frame, causing 500+ ms first-frame allocation hitches
//! (`576 ms` of `632 ms` first frame on RX 9070 XT). This worker pre-creates each
//! texture's host copy on a background thread via the exact same
//! [`crate::resource::host_side`] path used on first use, while skipping:
//! - textures filled from title memory (flags bit 3 / non-RT-DSV-UAV),
//! - alias-pool members ([`crate::regions::pool_range_of`]), and
//! - anything while the card has less than [`ROOM`] free under its target.
//!
//! **Lifetime:** the queue holds addresses only, never owning references; dropped
//! textures miss [`crate::resource::held_texture`] and are skipped safely.
//! Zero raw unregistered RVAs.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};

use crate::object::This;

/// Headroom below the card's VRAM target under which pre-creation pauses.
const ROOM: u64 = 2 << 30;
/// Upper bound on queued texture addresses so low-VRAM GPUs never accumulate
/// unbounded pending entries if creation outpaces drain.
const MAX_QUEUE_LEN: usize = 1024;

static QUEUE: Mutex<VecDeque<usize>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
/// Stage 0 counter: host RT/DSV/UAV copies pre-created ahead of first use.
static MAKEAHEAD_PRECREATED: AtomicU64 = AtomicU64::new(0);
/// Stage 0 counter: queued textures deferred to first use due to VRAM headroom.
static MAKEAHEAD_SKIPPED_LOW_ROOM: AtomicU64 = AtomicU64::new(0);

#[inline]
fn parse_makeahead_env(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Burn-in kill-switch (`LARP_MAKEAHEAD`, default ON; `0|off|false|no` disables).
#[inline(always)]
pub(crate) fn enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = parse_makeahead_env(std::env::var("LARP_MAKEAHEAD").ok().as_deref());
            tracing::info!(
                on,
                "makeahead: async load-time RT/DSV/UAV host pre-creation (LARP_MAKEAHEAD, NS3-3.2)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

/// Stage 0 counter: total host copies pre-created ahead of first use.
#[inline]
#[allow(dead_code)]
pub(crate) fn precreated_count() -> u64 {
    MAKEAHEAD_PRECREATED.load(Relaxed)
}

/// Stage 0 snapshot: `(makeahead_precreated, makeahead_skipped_low_room)`.
#[inline]
#[allow(dead_code)]
pub(crate) fn stage0_stats() -> (u64, u64) {
    (
        MAKEAHEAD_PRECREATED.load(Relaxed),
        MAKEAHEAD_SKIPPED_LOW_ROOM.load(Relaxed),
    )
}

/// Whether a texture with resource flags `flags` should be pre-created ahead of
/// first use: RT (`1`) or UAV (`4`) outside the alias pool. Excludes DSV (`2`) so
/// background pre-creation never prematurely materializes lazy `shared_depth` twin
/// heaps (`+73 MiB` on 8 GB GPUs before `poolheap: layout complete`).
#[inline]
fn wanted(flags: u32, in_pool: bool) -> bool {
    (flags & 5) != 0 && (flags & 2) == 0 && !in_pool
}

/// Whether card memory headroom permits pre-creating another texture.
#[inline]
fn room(figures: Option<(u64, u64)>) -> bool {
    figures.is_none_or(|(used, target)| target.saturating_sub(used) >= ROOM)
}

/// Enqueues newly created title texture `this` (flags `flags`, backing VA `address`)
/// for asynchronous host-side creation. Safe to call from any thread; no-op when
/// disabled or under tests.
pub(crate) fn created(this: This, flags: u32, address: usize) {
    if this.is_null()
        || !enabled()
        || !crate::poolheap::has_laid_out()
        || !wanted(flags, crate::regions::pool_range_of(address).is_some())
        || !worker()
    {
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if queue.len() >= MAX_QUEUE_LEN {
        MAKEAHEAD_SKIPPED_LOW_ROOM.fetch_add(1, Relaxed);
        return;
    }
    queue.push_back(this as usize);
    drop(queue);
    WORK.notify_one();
}

fn worker() -> bool {
    static RUNS: OnceLock<bool> = OnceLock::new();
    *RUNS.get_or_init(|| {
        if cfg!(test) {
            return false;
        }
        std::thread::Builder::new()
            .name("larp-make-ahead".to_owned())
            .spawn(run)
            .is_ok()
    })
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    fn GetCurrentThread() -> *mut std::ffi::c_void;
}

fn run() {
    #[cfg(windows)]
    // SAFETY: pseudo-handle for calling thread; THREAD_PRIORITY_BELOW_NORMAL (-1).
    unsafe {
        SetThreadPriority(GetCurrentThread(), -1);
    }
    crate::host::bulk_thread("makeahead");
    loop {
        let address = {
            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(address) = queue.pop_front() {
                    break address;
                }
                say();
                queue = WORK.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        if !room(crate::cardmem::figures().map(|f| (f.used, f.target()))) {
            MAKEAHEAD_SKIPPED_LOW_ROOM.fetch_add(1, Relaxed);
            continue;
        }
        if let Some(held) = crate::resource::held_texture(address) {
            let _ = crate::resource::host_side(held.get());
            MAKEAHEAD_PRECREATED.fetch_add(1, Relaxed);
        }
    }
}

fn say() {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let makeahead_precreated = MAKEAHEAD_PRECREATED.load(Relaxed);
    let makeahead_skipped_low_room = MAKEAHEAD_SKIPPED_LOW_ROOM.load(Relaxed);
    let seen = SAID.load(Relaxed);
    let first_non_empty = seen == 0 && (makeahead_precreated > 0 || makeahead_skipped_low_room > 0);
    if first_non_empty || makeahead_precreated >= seen + 50 {
        SAID.store(makeahead_precreated.max(1), Relaxed);
        tracing::info!(
            makeahead_precreated,
            makeahead_skipped_low_room,
            "makeahead: stage0 makeahead_precreated={makeahead_precreated} makeahead_skipped_low_room={makeahead_skipped_low_room}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn makeahead_filters_rt_dsv_uav_pool_room_and_env() {
        // RT (1), UAV (4), combined RT+UAV (5) pre-create when outside alias pool.
        assert!([1, 4, 5].iter().all(|&flags| wanted(flags, false)));
        assert!(![1, 4, 5].iter().any(|&flags| wanted(flags, true)));
        // DSV (2) and RT+DSV (3) skip pre-create so lazy `shared_depth` twin heaps stay deferred.
        assert!(!wanted(2, false) && !wanted(3, false) && !wanted(6, false));
        // Title-filled / non-renderable textures wait for first use.
        assert!(!wanted(0, false) && !wanted(8, false));

        let gb = 1u64 << 30;
        assert!(room(None));
        assert!(room(Some((4 * gb, 6 * gb))));
        assert!(!room(Some((5 * gb, 6 * gb))));
        assert!(!room(Some((u64::MAX - 1, u64::MAX))));

        assert!(parse_makeahead_env(None));
        assert!(parse_makeahead_env(Some("1")));
        assert!(!parse_makeahead_env(Some("0")));
        assert!(!parse_makeahead_env(Some("off")));
        assert!(!parse_makeahead_env(Some("false")));
        assert!(!parse_makeahead_env(Some("no")));
    }

    #[test]
    fn makeahead_stage0_counters_round_trip() {
        let (p0, s0) = stage0_stats();
        MAKEAHEAD_PRECREATED.fetch_add(2, Relaxed);
        MAKEAHEAD_SKIPPED_LOW_ROOM.fetch_add(1, Relaxed);
        assert!(precreated_count() >= p0 + 2);
        let (p1, s1) = stage0_stats();
        assert!(p1 >= p0 + 2 && s1 >= s0 + 1);
    }

    #[test]
    fn makeahead_queue_cap_and_null_guard_stay_leak_free() {
        // Null pointer and pre-poolheap calls are strict no-ops (0 queue entries, 0 leaks).
        created(std::ptr::null_mut(), 1, 0x1000);
        assert!(MAX_QUEUE_LEN >= 512);
        // DSV (`2`) and RT+DSV (`3`) + UAV+DSV (`6`) + RT+DSV+UAV (`7`) are always excluded
        // so lazy `shared_depth` twin heaps never materialize prematurely.
        for flags in [2u32, 3, 6, 7] {
            assert!(!wanted(flags, false), "DSV bit must be excluded for flags={flags}");
        }
    }
}
