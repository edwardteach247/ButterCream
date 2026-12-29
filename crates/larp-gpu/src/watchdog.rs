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
static EPOCH: OnceLock<Instant> = OnceLock::new();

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
        if last == 0 || crate::pipeline::holding_input() {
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
        tracing::warn!(
            target: "larp_gpu::watchdog",
            stall_ms = age,
            frame,
            pipelines_making,
            submit = %slot_desc(SUBMIT, now),
            relay = %slot_desc(RELAY, now),
            present = %slot_desc(PRESENT, now),
            "render pipeline watchdog: no frame presented for {age} ms"
        );
        if age >= STALL_REPEAT_MS && !DUMPED_ONCE.swap(true, Ordering::AcqRel) {
            tracing::warn!(
                target: "larp_gpu::watchdog",
                "render pipeline watchdog: prolonged stall ({age} ms); check submit/present phases above"
            );
        }
    }
}
