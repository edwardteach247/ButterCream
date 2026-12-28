//! Clean-room bounded wait guard for the retail `1.0.2.1` 128-task recording ring
//! (`NS3-1.5` / `W23A-9(d)`).
//!
//! All retail RVAs and verified 5-byte `call rel32` put-site encodings are
//! resolved exclusively from [`larp_titledb`] (`SymbolId::RecordQueue*`,
//! `rvadb::apps::SUBRENDER_UNLOCK_QUEUE_RVA`, and `larp_titledb::ns3_15`).
//!
//! Both put call sites (`0x043C_3C77`, `0x043C_3B41`) are `.pdata`-safe 5-byte
//! `call RecordQueueLock(rcx)` instructions that [`install_put_site_hooks`]
//! redirects in place via `larp_loader::call_site` (zero frame/unwind changes).
//! Because `run.rs` invokes [`install`] before `subrender_order::check()` (which
//! FNV-1a hashes `0x043C_3C77`) and `subrender_order::install_lf_ring()` replaces
//! both sites with the 256-slot wait-free ring by default:
//! - When `LARP_RECORD_ORDER=0`, [`install`] hooks both put sites immediately.
//! - When `LARP_RECORD_ORDER != 0 && LARP_LF_RING != 0` (default), `LF_RING`
//!   supersedes both sites so [`install`] does not disturb `subrender_order`.
//! - When `LARP_RECORD_ORDER != 0 && LARP_LF_RING == 0`, [`install`] preserves
//!   `subrender_order::check()` and exposes [`install_deferred`] for post-order
//!   wiring once `subrender_order::install()` returns.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use larp_loader::larp_titledb::{
    BuildId, PrologueByte, SymbolEntry, SymbolId, TitleDb, ns3_15, rvadb,
};

/// Stage 0 counters for guarded put calls, full-ring waits, timeouts, and installed sites.
pub static PUTS_GUARDED: AtomicU64 = AtomicU64::new(0);
pub static WAITS: AtomicU64 = AtomicU64::new(0);
pub static TIMEOUTS: AtomicU64 = AtomicU64::new(0);
pub static HOOKS_INSTALLED: AtomicU64 = AtomicU64::new(0);

static ARMED: AtomicBool = AtomicBool::new(false);
static COUNT_ADDR: AtomicUsize = AtomicUsize::new(0);
static LOCK_ADDR: AtomicUsize = AtomicUsize::new(0);
static UNLOCK_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Copyable Stage 0 counter snapshot for `record_queue`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordQueueSnapshot {
    pub record_queue_puts_guarded: u64,
    pub record_queue_waits: u64,
    pub record_queue_timeouts: u64,
    pub hooks_installed: u64,
}

/// Returns the current Stage 0 counter snapshot.
#[allow(dead_code)]
#[inline]
pub fn snapshot() -> RecordQueueSnapshot {
    RecordQueueSnapshot {
        record_queue_puts_guarded: PUTS_GUARDED.load(Ordering::Relaxed),
        record_queue_waits: WAITS.load(Ordering::Relaxed),
        record_queue_timeouts: TIMEOUTS.load(Ordering::Relaxed),
        hooks_installed: HOOKS_INSTALLED.load(Ordering::Relaxed),
    }
}

/// Resolved retail `1.0.2.1` addresses for the 128-task recording ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordQueueSites {
    pub count: usize,
    pub lock: usize,
    pub unlock: usize,
    pub put_sites: [usize; 2],
}

/// Startup installation mode coordinating cleanly with `subrender_order` and `LF_RING`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PutHookMode {
    /// `LARP_RECORD_ORDER=0`: patch both 5-byte `call rel32` put sites immediately.
    InstallNow,
    /// Default (`LARP_LF_RING != 0`): superseded by `subrender_order`'s 256-slot wait-free ring.
    SupersededByLfRing,
    /// `LARP_RECORD_ORDER != 0 && LARP_LF_RING == 0`: wait for `install_deferred()` post-`check()`.
    DeferAfterSubrenderOrder,
}

fn env_disabled(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

/// Determines whether put-site patching should run immediately, defer, or yield to `LF_RING`.
#[inline]
pub const fn put_hook_mode(record_order_off: bool, lf_ring_off: bool) -> PutHookMode {
    if record_order_off {
        PutHookMode::InstallNow
    } else if lf_ring_off {
        PutHookMode::DeferAfterSubrenderOrder
    } else {
        PutHookMode::SupersededByLfRing
    }
}

/// Extracts exact 5-byte `call rel32` machine code bytes from a [`TitleDb`] symbol entry.
fn exact_call_bytes(entry: &SymbolEntry) -> Option<[u8; 5]> {
    if entry.prologue_mask.len() != 5 {
        return None;
    }
    let mut out = [0u8; 5];
    for (dst, &b) in out.iter_mut().zip(entry.prologue_mask.iter()) {
        match b {
            PrologueByte::Exact(v) => *dst = v,
            _ => return None,
        }
    }
    (out[0] == 0xE8).then_some(out)
}

/// Resolves the recording-ring symbols from [`TitleDb::retail_1_0_2_1`].
pub fn sites() -> Option<RecordQueueSites> {
    let db = TitleDb::retail_1_0_2_1();
    Some(RecordQueueSites {
        count: db.rva(SymbolId::RecordQueueCount)? as usize,
        lock: db.rva(SymbolId::RecordQueueLock)? as usize,
        unlock: rvadb::apps::SUBRENDER_UNLOCK_QUEUE_RVA,
        put_sites: [
            db.rva(SymbolId::RecordQueuePut0)? as usize,
            db.rva(SymbolId::RecordQueuePut1)? as usize,
        ],
    })
}

/// Returns whether the wait cap verified retail `1.0.2.1` symbols at startup.
#[allow(dead_code)]
#[inline]
pub fn is_armed() -> bool {
    ARMED.load(Ordering::Relaxed)
}

/// `.pdata`-safe replacement for the 5-byte `call RecordQueueLock(rcx)` instructions
/// at `RecordQueuePut0` (`0x043C_3C77`) and `RecordQueuePut1` (`0x043C_3B41`).
///
/// Waits up to `ns3_15::RECORD_QUEUE_MAX_WAIT_MS` whenever `COUNT >= 128`, releasing
/// the queue lock if `COUNT` raced to `128` before returning. On timeout, returns
/// **with the queue lock held** so the title's own handler/epilogue stays lock-balanced.
extern "win64" fn put_lock_guard(lock_ptr: usize) -> u64 {
    let count_addr = COUNT_ADDR.load(Ordering::Relaxed);
    let lock_addr = LOCK_ADDR.load(Ordering::Relaxed);
    let unlock_addr = UNLOCK_ADDR.load(Ordering::Relaxed);
    // SAFETY: verified retail `1.0.2.1` `RecordQueueLock` / `SUBRENDER_UNLOCK_QUEUE_RVA`.
    let lock_fn: extern "win64" fn(usize) -> u64 = unsafe { std::mem::transmute(lock_addr) };
    let unlock_fn: extern "win64" fn(usize) -> u64 = unsafe { std::mem::transmute(unlock_addr) };
    let mut lock_ret = 0u64;
    let _ = guard_put_lock(
        ns3_15::RECORD_QUEUE_CAP,
        Duration::from_millis(ns3_15::RECORD_QUEUE_MAX_WAIT_MS),
        || {
            // SAFETY: `count_addr` points to the live retail `u32` ring count word (`0x09C3_BE50`).
            unsafe { (*(count_addr as *const AtomicU32)).load(Ordering::Acquire) }
        },
        || {
            lock_ret = lock_fn(lock_ptr);
        },
        || {
            let _ = unlock_fn(lock_ptr);
        },
    );
    lock_ret
}

/// Installs the `.pdata`-safe inline `call_site` hooks on both retail `1.0.2.1`
/// put sites (`RecordQueuePut0`, `RecordQueuePut1`). Returns the number of hooked sites (`0..=2`).
///
/// # Safety
/// `base` must point to the mapped retail `1.0.2.1` image before title threads start.
unsafe fn install_put_site_hooks(base: usize, resolved: RecordQueueSites) -> usize {
    let db = TitleDb::retail_1_0_2_1();
    let Some(put0) = db.get(SymbolId::RecordQueuePut0) else {
        return 0;
    };
    let Some(put1) = db.get(SymbolId::RecordQueuePut1) else {
        return 0;
    };
    let (Some(put0_old), Some(put1_old)) = (exact_call_bytes(put0), exact_call_bytes(put1)) else {
        return 0;
    };

    COUNT_ADDR.store(base + resolved.count, Ordering::Release);
    LOCK_ADDR.store(base + resolved.lock, Ordering::Release);
    UNLOCK_ADDR.store(base + resolved.unlock, Ordering::Release);

    let hook = put_lock_guard as *const () as usize;
    let mut hooked = 0usize;
    for (name, rva, old) in [
        ("RecordQueuePut0", resolved.put_sites[0], put0_old),
        ("RecordQueuePut1", resolved.put_sites[1], put1_old),
    ] {
        // SAFETY: both sites are verified 5-byte `call RecordQueueLock(rcx)` instructions
        // inside mapped `.text`; patching the rel32 preserves `.pdata` unwind tables verbatim.
        match unsafe { larp_loader::call_site(base + rva, &old, hook) } {
            Ok(()) => hooked += 1,
            Err(err) => {
                tracing::warn!(site = name, rva = format_args!("{rva:#x}"), %err, "record_queue: put-site hook failed");
            }
        }
    }
    HOOKS_INSTALLED.store(hooked as u64, Ordering::Release);
    hooked
}

/// Deferred hook installer for `LARP_RECORD_ORDER != 0 && LARP_LF_RING == 0`,
/// callable safely after `subrender_order::install()` has finished hashing `0x043C_3C77`.
///
/// # Safety
/// Must be called single-threaded before title worker threads begin running.
#[allow(dead_code)]
pub unsafe fn install_deferred(base: usize) -> usize {
    if !ARMED.load(Ordering::Acquire) || base == 0 || HOOKS_INSTALLED.load(Ordering::Acquire) > 0 {
        return 0;
    }
    let Some(resolved) = sites() else {
        return 0;
    };
    let hooked = unsafe { install_put_site_hooks(base, resolved) };
    if hooked > 0 {
        tracing::info!(
            hooked,
            cap = ns3_15::RECORD_QUEUE_CAP,
            max_wait_ms = ns3_15::RECORD_QUEUE_MAX_WAIT_MS,
            "record_queue: installed deferred .pdata-safe inline put-site guards"
        );
    }
    hooked
}

/// Verifies `RecordQueue*` symbols for retail `1.0.2.1` and installs the `.pdata`-safe
/// inline put-site guard whenever `subrender_order` / `LF_RING` will not supersede
/// `[0x043C_3C77, 0x043C_3B41]`.
pub fn install(hash: &str, base: usize) -> Option<RecordQueueSites> {
    if !BuildId::RETAIL_1_0_2_1.matches_hex(hash) || base == 0 {
        return None;
    }
    let resolved = sites()?;
    let mode = put_hook_mode(env_disabled("LARP_RECORD_ORDER"), env_disabled("LARP_LF_RING"));
    ARMED.store(true, Ordering::Release);
    match mode {
        PutHookMode::InstallNow => {
            // SAFETY: `LARP_RECORD_ORDER=0`, so `subrender_order` will not hash or rewrite S2/S3.
            let hooked = unsafe { install_put_site_hooks(base, resolved) };
            tracing::info!(
                hooked,
                cap = ns3_15::RECORD_QUEUE_CAP,
                max_wait_ms = ns3_15::RECORD_QUEUE_MAX_WAIT_MS,
                count_rva = format_args!("{:#x}", resolved.count),
                lock_rva = format_args!("{:#x}", resolved.lock),
                "record_queue: 128-task ring wait cap active ({hooked}/2 inline put-site guards installed)"
            );
        }
        PutHookMode::SupersededByLfRing => {
            tracing::info!(
                cap = ns3_15::RECORD_QUEUE_CAP,
                max_wait_ms = ns3_15::RECORD_QUEUE_MAX_WAIT_MS,
                "record_queue: symbols verified via TitleDb (put sites superseded by 256-slot LF_RING)"
            );
        }
        PutHookMode::DeferAfterSubrenderOrder => {
            tracing::info!(
                cap = ns3_15::RECORD_QUEUE_CAP,
                max_wait_ms = ns3_15::RECORD_QUEUE_MAX_WAIT_MS,
                "record_queue: symbols verified via TitleDb (put-site patch deferred past subrender_order::check)"
            );
        }
    }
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

/// Guards acquiring the recording-ring mutex so full-ring puts wait cleanly up to
/// `max_wait` instead of spinning unboundedly or dropping tasks.
///
/// Always returns with `acquire_lock` held (including on timeout) so the caller's
/// matching unlock stays balanced.
pub fn guard_put_lock(
    cap: u32,
    max_wait: Duration,
    mut read_count: impl FnMut() -> u32,
    mut acquire_lock: impl FnMut(),
    mut release_lock: impl FnMut(),
) -> WaitOutcome {
    PUTS_GUARDED.fetch_add(1, Ordering::Relaxed);
    if read_count() < cap {
        acquire_lock();
        if read_count() < cap {
            return WaitOutcome::Immediate;
        }
        // Raced to full between pre-lock peek and lock acquire; drop lock and wait.
        release_lock();
    }
    let started = Instant::now();
    loop {
        let remaining = max_wait.saturating_sub(started.elapsed());
        let outcome = wait_for_slot(cap, remaining, &mut read_count);
        acquire_lock();
        if read_count() < cap {
            return WaitOutcome::Waited {
                elapsed_ms: started.elapsed().as_millis() as u64,
            };
        }
        if matches!(outcome, WaitOutcome::TimedOut { .. }) || started.elapsed() >= max_wait {
            return WaitOutcome::TimedOut {
                elapsed_ms: started.elapsed().as_millis() as u64,
            };
        }
        release_lock();
    }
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
    fn titledb_resolves_all_record_queue_sites_and_call_masks() {
        let s = sites().expect("RecordQueue* symbols registered");
        assert_ne!(s.count, 0);
        assert_ne!(s.lock, 0);
        assert_eq!(s.unlock, 0x04E9_B630);
        assert_ne!(s.put_sites[0], 0);
        assert_ne!(s.put_sites[1], 0);
        assert_ne!(s.put_sites[0], s.put_sites[1]);

        let db = TitleDb::retail_1_0_2_1();
        for (id, rva) in [
            (SymbolId::RecordQueuePut0, s.put_sites[0]),
            (SymbolId::RecordQueuePut1, s.put_sites[1]),
        ] {
            let call = exact_call_bytes(db.get(id).unwrap()).expect("5-byte call rel32 mask");
            let disp = i32::from_le_bytes(call[1..5].try_into().unwrap());
            assert_eq!((rva + 5).wrapping_add_signed(disp as isize), s.lock);
        }
    }

    #[test]
    fn put_hook_mode_protects_subrender_order_and_lf_ring() {
        assert_eq!(put_hook_mode(true, false), PutHookMode::InstallNow);
        assert_eq!(put_hook_mode(true, true), PutHookMode::InstallNow);
        assert_eq!(put_hook_mode(false, false), PutHookMode::SupersededByLfRing);
        assert_eq!(put_hook_mode(false, true), PutHookMode::DeferAfterSubrenderOrder);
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

    #[test]
    fn guard_put_lock_handles_fast_path_prelock_wait_race_retry_and_timeout() {
        use std::cell::Cell;
        let before = snapshot();

        // 1. Immediate fast path: 1 acquire, 0 releases, 0 waits.
        let locked = Cell::new(false);
        let mut acquires = 0u32;
        let mut releases = 0u32;
        let o1 = guard_put_lock(
            128,
            Duration::from_millis(50),
            || 16,
            || {
                locked.set(true);
                acquires += 1;
            },
            || {
                locked.set(false);
                releases += 1;
            },
        );
        assert_eq!(o1, WaitOutcome::Immediate);
        assert!(locked.get() && acquires == 1 && releases == 0);

        // 2. Post-lock race: peeks 127, acquires, sees 128, releases, waits, re-acquires at 126.
        let mut reads = 0u32;
        locked.set(false);
        acquires = 0;
        releases = 0;
        let o2 = guard_put_lock(
            128,
            Duration::from_millis(200),
            || {
                reads += 1;
                match reads {
                    1 => 127,
                    2 | 3 => 128,
                    _ => 126,
                }
            },
            || {
                locked.set(true);
                acquires += 1;
            },
            || {
                locked.set(false);
                releases += 1;
            },
        );
        assert!(matches!(o2, WaitOutcome::Waited { .. }));
        assert!(locked.get() && acquires == 2 && releases == 1);

        // 3. Timeout: stays full past cap, still returns locked so title epilogue stays balanced.
        locked.set(false);
        let o3 = guard_put_lock(
            128,
            Duration::from_millis(10),
            || 128,
            || locked.set(true),
            || locked.set(false),
        );
        assert!(matches!(o3, WaitOutcome::TimedOut { .. }));
        assert!(locked.get());

        let after = snapshot();
        assert!(after.record_queue_puts_guarded >= before.record_queue_puts_guarded + 3);
        assert!(after.record_queue_waits >= before.record_queue_waits + 2);
        assert!(after.record_queue_timeouts >= before.record_queue_timeouts + 1);
    }
}
