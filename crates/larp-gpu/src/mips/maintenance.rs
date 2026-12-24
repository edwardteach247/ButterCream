//! Off-thread mip compaction worker (`01-vodka` `mips/maintenance.rs`).
//!
//! Moves `choose` / `place_moves` (`texheap::relocate` / `CreatePlacedResource`)
//! onto a `THREAD_PRIORITY_BELOW_NORMAL` `larp-mip-compaction` worker with
//! `NoFit=16f` / `Rejected=8f` / `Driver=0f` refusal backoff and a single-slot
//! `READY` handoff to `Host::mips_send` (publication stays inline in `mips_send`).
//!
//! - Default (`LARP_COMPACT_TEXTURES` unset): `Worker` mode (off-thread placement).
//! - `LARP_COMPACT_TEXTURES=sync`: inline submission-thread placement (`1 ms / 2 ms`).
//! - `LARP_COMPACT_TEXTURES=always`: off-thread placement skipping VRAM pressure gate.
//! - `LARP_COMPACT_TEXTURES=0|off|false`: disabled.

use super::*;
use std::sync::{Condvar, OnceLock};

static LAST_REQUEST: AtomicU64 = AtomicU64::new(u64::MAX);
static READY: Mutex<Vec<PlacedMove>> = Mutex::new(Vec::new());
static WORKER_PLACED: AtomicU64 = AtomicU64::new(0);
static WORKER_RUNS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RefusalKind {
    NoFit,
    Rejected,
    Driver,
}

impl RefusalKind {
    pub(super) fn retry_after(self) -> u64 {
        match self {
            Self::NoFit => 16,
            Self::Rejected => 8,
            Self::Driver => 0,
        }
    }
}

/// Classifies a failed `texheap::relocate` without modifying `texheap.rs`.
#[inline]
pub(super) fn classify_refusal(bytes: u64, sparse_free: u64, device_lost: bool) -> RefusalKind {
    if device_lost {
        RefusalKind::Driver
    } else if bytes > sparse_free {
        RefusalKind::NoFit
    } else {
        RefusalKind::Rejected
    }
}

struct Request {
    sparse: Vec<u64>,
    sparse_free: u64,
    frame: u64,
    card_over: bool,
    most_textures: usize,
    choose_cap: std::time::Duration,
    place_cap: std::time::Duration,
}

struct Worker {
    slot: Mutex<Option<Request>>,
    wake: Condvar,
}

fn worker() -> Option<&'static Worker> {
    static WORKER: OnceLock<Option<&'static Worker>> = OnceLock::new();
    *WORKER
        .get_or_init(|| {
            let state: &'static Worker = Box::leak(Box::new(Worker {
                slot: Mutex::new(None),
                wake: Condvar::new(),
            }));
            let spawned = std::thread::Builder::new()
                .name("larp-mip-compaction".into())
                .spawn(move || {
                    // SAFETY: lowers only this background compaction worker's priority
                    // so relocation never preempts title or recording threads.
                    unsafe {
                        use windows::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                        };
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                    loop {
                        let req = {
                            let mut guard = state.slot.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some(req) = guard.take() {
                                    break req;
                                }
                                guard = state.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        run_worker_pass(req);
                    }
                });
            match spawned {
                Ok(_) => Some(state),
                Err(error) => {
                    tracing::warn!(%error, "mips: failed to start larp-mip-compaction worker; using sync fallback");
                    None
                }
            }
        })
}

fn run_worker_pass(req: Request) {
    WORKER_RUNS.fetch_add(1, Relaxed);
    if !READY.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    // Snapshot in-flight compaction sources outside `MIPS` to prevent lock nesting.
    let in_flight = in_flight_compact_keys();
    // Only the background worker blocks on `MIPS`; submission uses `try_lock`.
    let (candidates, evicted, evicted_resources) = {
        let mut guard = MIPS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = guard.as_mut() else {
            return;
        };
        let refusals = COMPACT_REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
        let mut cursor = CHOOSE_CURSOR.load(Relaxed);
        let candidates = choose(
            m,
            &req.sparse,
            req.frame,
            refusals.as_ref(),
            &in_flight,
            req.most_textures,
            req.choose_cap,
            &mut cursor,
        );
        CHOOSE_CURSOR.store(cursor, Relaxed);
        (
            candidates,
            std::mem::take(&mut m.store.evicted),
            std::mem::take(&mut m.store.evicted_resources),
        )
    };
    if !evicted_resources.is_empty() {
        crate::host::retire_release(0, evicted_resources);
    }
    if !evicted.is_empty() {
        crate::host::reap_now(0, evicted);
    }
    if candidates.is_empty() {
        return;
    }
    let placed = place_moves_with_free(
        host,
        candidates,
        req.frame,
        req.place_cap,
        req.card_over,
        req.sparse_free,
    );
    if !placed.is_empty() {
        WORKER_PLACED.fetch_add(placed.len() as u64, Relaxed);
        *READY.lock().unwrap_or_else(|e| e.into_inner()) = placed;
    }
}

/// Non-blocking stage of any completed background compaction batch into
/// Phase 1 GPU copies ([`stage_compact_copies`]).
/// Returns `(stale_allocations, staged_count)`.
pub(super) fn drain_ready() -> (Vec<Arc<Hosted>>, usize) {
    let placed = {
        let Ok(mut batch) = READY.try_lock() else {
            return (Vec::new(), 0);
        };
        if batch.is_empty() {
            return (Vec::new(), 0);
        }
        std::mem::take(&mut *batch)
    };
    stage_compact_copies(placed)
}

/// Returns `true` if a ready batch is currently waiting to be published.
pub(super) fn has_ready() -> bool {
    READY
        .try_lock()
        .is_ok_and(|batch| !batch.is_empty())
}

/// Submits a compaction pass to the `larp-mip-compaction` worker thread
/// (coalesced to at most 1 pending wake). Returns `false` if worker creation
/// failed so the caller can fall back synchronously.
pub(super) fn submit(
    sparse: Vec<u64>,
    sparse_free: u64,
    frame: u64,
    card_over: bool,
    most_textures: usize,
    choose_cap: std::time::Duration,
    place_cap: std::time::Duration,
) -> bool {
    if LAST_REQUEST.load(Relaxed) == frame {
        return true;
    }
    let Some(w) = worker() else {
        return false;
    };
    let mut slot = w.slot.lock().unwrap_or_else(|e| e.into_inner());
    let was_empty = slot.is_none();
    *slot = Some(Request {
        sparse,
        sparse_free,
        frame,
        card_over,
        most_textures,
        choose_cap,
        place_cap,
    });
    LAST_REQUEST.store(frame, Relaxed);
    drop(slot);
    if was_empty {
        w.wake.notify_one();
    }
    true
}

/// Stage 0 counters: `[worker_runs, worker_placed]`.
#[allow(dead_code)]
pub(super) fn worker_stats() -> [u64; 2] {
    [WORKER_RUNS.load(Relaxed), WORKER_PLACED.load(Relaxed)]
}

/// Coordinator hook for `host.rs::mips_send`: publishes any ready compaction
/// placements inline without blocking on the background worker.
#[allow(dead_code)]
pub(crate) fn flush_ready_for_send() -> usize {
    let (stale, moved) = drain_ready();
    drop(stale);
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusal_backoff_matches_no_fit_rejected_and_driver() {
        assert_eq!(RefusalKind::NoFit.retry_after(), 16);
        assert_eq!(RefusalKind::Rejected.retry_after(), 8);
        assert_eq!(RefusalKind::Driver.retry_after(), 0);
        assert_eq!(classify_refusal(4096, 2048, false), RefusalKind::NoFit);
        assert_eq!(classify_refusal(4096, 8192, false), RefusalKind::Rejected);
        assert_eq!(classify_refusal(4096, 2048, true), RefusalKind::Driver);
    }

    #[test]
    fn refusals_respect_per_kind_frame_cooldowns() {
        let mut rf = Refusals::default();
        rf.record_kind(1, 10, RefusalKind::NoFit);
        rf.record_kind(2, 10, RefusalKind::Rejected);
        rf.record_kind(3, 10, RefusalKind::Driver);

        assert!(rf.is_cooled(1, 25));
        assert!(!rf.is_cooled(1, 26));
        assert!(rf.is_cooled(2, 17));
        assert!(!rf.is_cooled(2, 18));
        assert!(!rf.is_cooled(3, 10));
    }
}
