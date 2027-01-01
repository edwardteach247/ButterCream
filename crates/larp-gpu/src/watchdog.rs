//! Zero-overhead lock-free Render-Pipeline Watchdog (ported from EdwardTeach247).
//!
//! Tracks atomic phase IDs and timestamps for `submit`, `relay`, and `present`
//! with a single `Relaxed` atomic store per transition. If a running session stops
//! presenting for `>= 12 s` (outside startup pipeline warmup), emits a lock-free
//! state report so any render stall is diagnosed immediately.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant};

pub(crate) const SUBMIT: usize = 0;
pub(crate) const RELAY: usize = 1;
pub(crate) const PRESENT: usize = 2;

pub(crate) const IDLE: u16 = 0;
pub(crate) const SUBMIT_PREP: u16 = 1;
pub(crate) const SUBMIT_EXEC: u16 = 2;
pub(crate) const RELAY_LAND: u16 = 3;
pub(crate) const PRESENT_EXEC: u16 = 4;

static SLOTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static LAST_PRESENT_MS: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME: AtomicU64 = AtomicU64::new(0);
static DUMPED_ONCE: AtomicBool = AtomicBool::new(false);
static TITLE_WINDOW_HELD: AtomicBool = AtomicBool::new(false);
static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Marks whether the title's window thread is currently inside a modal drag/size
/// or menu loop (`WM_ENTERSIZEMOVE`/`WM_ENTERMENULOOP`, `B-09`) so the render
/// watchdog suppresses false stall warnings while Windows pauses the loop.
#[inline]
pub fn set_title_window_held(held: bool) {
    TITLE_WINDOW_HELD.store(held, Ordering::Release);
}

/// True while Windows owns a modal move/size or menu loop on the title window.
#[inline]
pub fn title_window_held() -> bool {
    TITLE_WINDOW_HELD.load(Ordering::Acquire)
}

// Lock-free DirectStorage I/O stall attribution counters (BNT-210 / re-opened BNT-198).
static IO_INFLIGHT: AtomicU64 = AtomicU64::new(0);
static IO_SLOW_TOTAL: AtomicU64 = AtomicU64::new(0);
static IO_LAST_SLOW_MS: AtomicU64 = AtomicU64::new(0);
static IO_LAST_SLOW_AT_MS: AtomicU64 = AtomicU64::new(0);

/// RAII guard marking a blocking `dstorage` OS/IoRing read in flight (zero locks).
pub struct IoGuard;

impl IoGuard {
    #[inline]
    pub fn enter() -> Self {
        IO_INFLIGHT.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for IoGuard {
    #[inline]
    fn drop(&mut self) {
        IO_INFLIGHT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Records a completed slow `dstorage` request (`>= 100 ms`) for watchdog attribution.
#[inline]
pub fn io_slow(elapsed_ms: u64) {
    IO_SLOW_TOTAL.fetch_add(1, Ordering::Relaxed);
    IO_LAST_SLOW_MS.store(elapsed_ms, Ordering::Relaxed);
    IO_LAST_SLOW_AT_MS.store(now_ms().max(1), Ordering::Relaxed);
}

/// Returns `(inflight, slow_total, last_slow_ms, last_slow_age_ms, suspected_storage_stall)`.
#[inline]
pub(crate) fn io_stall_snapshot() -> (u64, u64, u64, u64, bool) {
    let now = now_ms();
    let inflight = IO_INFLIGHT.load(Ordering::Relaxed);
    let slow_total = IO_SLOW_TOTAL.load(Ordering::Relaxed);
    let last_slow_ms = IO_LAST_SLOW_MS.load(Ordering::Relaxed);
    let last_at = IO_LAST_SLOW_AT_MS.load(Ordering::Relaxed);
    let age_ms = if last_at == 0 { 0 } else { now.saturating_sub(last_at) };
    let suspected = inflight > 0 || (last_slow_ms >= 1_000 && last_at != 0 && age_ms <= 60_000);
    (inflight, slow_total, last_slow_ms, age_ms, suspected)
}

const STALL_WARN_MS: u64 = 12_000;
const STALL_REPEAT_MS: u64 = 15_000;

#[inline]
fn now_ms() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

#[inline]
fn pack(phase: u16, ms: u64) -> u64 {
    (u64::from(phase) << 48) | (ms & ((1u64 << 48) - 1))
}

#[inline]
fn unpack(raw: u64) -> (u16, u64) {
    ((raw >> 48) as u16, raw & ((1u64 << 48) - 1))
}

#[cold]
#[inline(never)]
fn phase_name(phase: u16) -> &'static str {
    match phase {
        IDLE => "idle",
        SUBMIT_PREP => "submit:prep",
        SUBMIT_EXEC => "submit:exec",
        RELAY_LAND => "relay:land",
        PRESENT_EXEC => "present:exec",
        _ => "unknown",
    }
}

#[inline]
pub(crate) fn mark(slot: usize, phase: u16) {
    SLOTS[slot].store(pack(phase, now_ms()), Ordering::Relaxed);
}

#[inline]
pub(crate) fn presented(frame: u64) {
    let now = now_ms().max(1);
    LAST_PRESENT_MS.store(now, Ordering::Relaxed);
    LAST_FRAME.store(frame, Ordering::Relaxed);
    DUMPED_ONCE.store(false, Ordering::Relaxed);
    start();
}

#[cold]
#[inline(never)]
fn spawn_monitor() {
    let _ = std::thread::Builder::new()
        .name("buttercream-watchdog".into())
        .spawn(monitor);
}

fn start() {
    static STARTED: Once = Once::new();
    STARTED.call_once(spawn_monitor);
}

#[cold]
#[inline(never)]
fn slot_desc(slot: usize, now: u64) -> String {
    let (phase, at) = unpack(SLOTS[slot].load(Ordering::Relaxed));
    let age = if at == 0 { 0 } else { now.saturating_sub(at) };
    format!("{} ({age}ms)", phase_name(phase))
}

#[cold]
#[inline(never)]
fn monitor() {
    let mut last_warn_ms = 0u64;
    loop {
        std::thread::sleep(Duration::from_secs(2));
        let last = LAST_PRESENT_MS.load(Ordering::Relaxed);
        if last == 0 || crate::pipeline::holding_input() || title_window_held() {
            continue;
        }
        let now = now_ms();
        let age = now.saturating_sub(last);
        if age < STALL_WARN_MS {
            last_warn_ms = 0;
            continue;
        }
        if last_warn_ms != 0 && now.saturating_sub(last_warn_ms) < STALL_REPEAT_MS {
            continue;
        }
        last_warn_ms = now;
        let frame = LAST_FRAME.load(Ordering::Relaxed);
        let pipelines_making = crate::pipeline::making();
        let (io_inflight, io_slow_total, io_last_slow_ms, io_last_slow_age_ms, suspected_storage_stall) =
            io_stall_snapshot();
        tracing::warn!(
            target: "larp_gpu::watchdog",
            stall_ms = age,
            frame,
            pipelines_making,
            submit = %slot_desc(SUBMIT, now),
            relay = %slot_desc(RELAY, now),
            present = %slot_desc(PRESENT, now),
            io_inflight,
            io_slow_total,
            io_last_slow_ms,
            io_last_slow_age_ms,
            suspected_storage_stall,
            "render pipeline watchdog: no frame presented for {age} ms{}",
            if suspected_storage_stall {
                " [suspected storage/NVMe stall — check System Event Log iaStorVD/stornvme 129/153]"
            } else {
                ""
            }
        );
        if age >= STALL_REPEAT_MS && !DUMPED_ONCE.swap(true, Ordering::AcqRel) {
            tracing::warn!(
                target: "larp_gpu::watchdog",
                "render pipeline watchdog: prolonged stall ({age} ms); check submit/present phases above"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn io_guard_and_slow_report_storage_stall_snapshot() {
        IO_INFLIGHT.store(0, Ordering::Relaxed);
        IO_SLOW_TOTAL.store(0, Ordering::Relaxed);
        IO_LAST_SLOW_MS.store(0, Ordering::Relaxed);
        IO_LAST_SLOW_AT_MS.store(0, Ordering::Relaxed);

        let (inf, tot, last, _, suspected) = io_stall_snapshot();
        assert_eq!((inf, tot, last, suspected), (0, 0, 0, false));

        {
            let _g = IoGuard::enter();
            let (inf, _, _, _, suspected) = io_stall_snapshot();
            assert_eq!(inf, 1);
            assert!(suspected);
        }
        let (inf, _, _, _, suspected) = io_stall_snapshot();
        assert_eq!((inf, suspected), (0, false));

        io_slow(5_200);
        let (inf, tot, last, age, suspected) = io_stall_snapshot();
        assert_eq!((inf, tot, last, suspected), (0, 1, 5_200, true));
        assert!(age < 5_000);
    }
}
