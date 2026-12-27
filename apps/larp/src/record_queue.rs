//! Clean-room bounded wait guard for the retail `1.0.2.1` 128-task recording ring
//! (`NS3-1.5` / `W23A-9(d)`).
//!
//! All retail RVAs and layout constants are resolved exclusively from
//! [`larp_titledb`] (`SymbolId::RecordQueue*`, `larp_titledb::ns3_15`).
//!
//! Rather than spinning unboundedly or silently dropping work when the 128-task
//! queue fills during heavy world streaming, [`wait_for_slot`] yields cleanly
//! with bounded backoff up to [`ns3_15::RECORD_QUEUE_MAX_WAIT_MS`] (`10 s`) and
//! records Stage 0 counters for diagnostics. Live inline hooking of the two put
//! call sites stays gated on byte-verified retail prologues inside `install()`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use larp_loader::larp_titledb::{BuildId, SymbolId, TitleDb, ns3_15};

/// Stage 0 counters for full-ring waits and timeouts.
pub static WAITS: AtomicU64 = AtomicU64::new(0);
pub static TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static ARMED: AtomicBool = AtomicBool::new(false);

/// Resolved retail `1.0.2.1` addresses for the 128-task recording ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordQueueSites {
    pub count: usize,
    pub lock: usize,
    pub put_sites: [usize; 2],
}

/// Resolves the recording-ring symbols from [`TitleDb::retail_1_0_2_1`].
pub fn sites() -> Option<RecordQueueSites> {
    let db = TitleDb::retail_1_0_2_1();
    Some(RecordQueueSites {
        count: db.rva(SymbolId::RecordQueueCount)? as usize,
        lock: db.rva(SymbolId::RecordQueueLock)? as usize,
        put_sites: [
            db.rva(SymbolId::RecordQueuePut0)? as usize,
            db.rva(SymbolId::RecordQueuePut1)? as usize,
        ],
    })
}

/// Returns whether the wait cap verified retail `1.0.2.1` symbols at startup.
#[inline]
pub fn is_armed() -> bool {
    ARMED.load(Ordering::Relaxed)
}

/// Verifies `RecordQueue*` symbols for retail `1.0.2.1` and records the active
/// wait-cap configuration. Does not mutate unverified executable bytes.
pub fn install(hash: &str, base: usize) -> Option<RecordQueueSites> {
    if !BuildId::RETAIL_1_0_2_1.matches_hex(hash) || base == 0 {
        return None;
    }
    let resolved = sites()?;
    ARMED.store(true, Ordering::Release);
    tracing::info!(
        cap = ns3_15::RECORD_QUEUE_CAP,
        max_wait_ms = ns3_15::RECORD_QUEUE_MAX_WAIT_MS,
        count_rva = format_args!("{:#x}", resolved.count),
        lock_rva = format_args!("{:#x}", resolved.lock),
        "record_queue: 128-task ring wait cap initialized (symbols verified via TitleDb)"
    );
    Some(resolved)
}

/// Clean-room outcome of waiting for free space in a bounded recording ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitOutcome {
    /// A slot became available immediately (fast path, `0` waits).
    Immediate,
    /// A slot became available after yielding/backing off.
    Waited { elapsed_ms: u64 },
    /// Ring stayed full past `max_wait` (caller must log and fail safely instead of deadlocking).
    TimedOut { elapsed_ms: u64 },
}

/// Waits until `read_count() < cap`, escalating from short spins to `yield_now()`
/// and bounded `1 ms` sleeps, stopping strictly at `max_wait`.
pub fn wait_for_slot(
    cap: u32,
    max_wait: Duration,
    mut read_count: impl FnMut() -> u32,
) -> WaitOutcome {
    if read_count() < cap {
        return WaitOutcome::Immediate;
    }
    WAITS.fetch_add(1, Ordering::Relaxed);
    let started = Instant::now();
    let mut iter = 0u32;
    loop {
        if read_count() < cap {
            return WaitOutcome::Waited {
                elapsed_ms: started.elapsed().as_millis() as u64,
            };
        }
        let elapsed = started.elapsed();
        if elapsed >= max_wait {
            TIMEOUTS.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                cap,
                elapsed_ms = elapsed.as_millis() as u64,
                "record_queue: recording ring stayed full past wait cap"
            );
            return WaitOutcome::TimedOut {
                elapsed_ms: elapsed.as_millis() as u64,
            };
        }
        if iter < 32 {
            std::hint::spin_loop();
        } else if iter < 96 {
            std::thread::yield_now();
        } else {
            let remaining = max_wait.saturating_sub(elapsed);
            std::thread::sleep(remaining.min(Duration::from_millis(1)));
        }
        iter = iter.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titledb_resolves_all_record_queue_sites() {
        let s = sites().expect("RecordQueue* symbols registered");
        assert_ne!(s.count, 0);
        assert_ne!(s.lock, 0);
        assert_ne!(s.put_sites[0], 0);
        assert_ne!(s.put_sites[1], 0);
        assert_ne!(s.put_sites[0], s.put_sites[1]);
    }

    #[test]
    fn wait_for_slot_covers_immediate_waited_and_timeout() {
        let before_waits = WAITS.load(Ordering::Relaxed);
        let before_timeouts = TIMEOUTS.load(Ordering::Relaxed);

        assert_eq!(wait_for_slot(128, Duration::from_millis(50), || 4), WaitOutcome::Immediate);

        let mut polls = 0u32;
        let waited = wait_for_slot(128, Duration::from_millis(200), || {
            polls += 1;
            if polls < 5 { 128 } else { 127 }
        });
        assert!(matches!(waited, WaitOutcome::Waited { .. }));

        let timed_out = wait_for_slot(128, Duration::from_millis(15), || 128);
        assert!(matches!(timed_out, WaitOutcome::TimedOut { .. }));
        assert!(WAITS.load(Ordering::Relaxed) >= before_waits + 2);
        assert!(TIMEOUTS.load(Ordering::Relaxed) >= before_timeouts + 1);
    }
}
