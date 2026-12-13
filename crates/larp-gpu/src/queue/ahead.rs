//! `LARP_FRAME_AHEAD=1|verify|0` (default ON = `1`; `0`/`off` disables): lets
//! the title's render thread advance up to 1 frame ahead of GPU completion once
//! frame N-1's present fence signal is in the late-submission line with zero
//! flights ahead of it that still have unsettled raw write-backs into title
//! memory ("strict" release point; under `17E-2` `LARP_AHEAD_UNBLOCK_READBACKS=1`,
//! host-only `texture_backs` and on-demand-settled `readback_backs` are excluded
//! from `flight_effects()`, while raw readbacks remain guarded by `ahead_strict`
//! and [`landing`]).
//!
//! GPU-side `ID3D12CommandQueue::Wait` barriers guard the first copy-queue send
//! and first cross-queue send after a release so frame N+1 never overwrites GPU
//! buffers frame N-1 is still reading (while `17E-1` `LARP_AHEAD_SELECTIVE_REBAR=1`
//! keeps verified 3-buffered Frame Heaps 1–3 on direct ReBAR when disjoint from
//! the previous 2 frames), while the CPU render thread does not stall.
//! Any of the 5 must-be-zero hazard checks automatically falls back to the title's
//! normal fence wait for the rest of the run.
//!
//! When disabled (`LARP_FRAME_AHEAD=0|off`), no title hook is placed and every
//! check is a single relaxed read.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::object::This;

pub const OFF: u8 = 0;
pub const VERIFY: u8 = 1;
pub const ONE: u8 = 2;

static SWITCH: AtomicU8 = AtomicU8::new(0);

/// `LARP_FRAME_AHEAD`: [`OFF`], [`VERIFY`], or [`ONE`]; read once.
pub fn mode() -> u8 {
    match SWITCH.load(Relaxed) {
        0 => {
            let m = match std::env::var("LARP_FRAME_AHEAD").as_deref().map(str::trim) {
                Ok("0" | "off" | "false") => OFF,
                Ok("verify") => VERIFY,
                Err(_) | Ok("" | "1" | "on" | "true") => ONE,
                Ok(other) => {
                    tracing::warn!("frame ahead (LARP_FRAME_AHEAD): `{other}` is not 0, verify, or 1; defaulting to 1");
                    ONE
                }
            };
            SWITCH.store(m + 1, Relaxed);
            if m != OFF {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        mode = if m == ONE { "1" } else { "verify" },
                        "frame ahead (LARP_FRAME_AHEAD): {}",
                        if m == ONE {
                            "frame-end wait returns at strict release point (max depth 1)"
                        } else {
                            "verify mode (decisions & hazard checks only; wait unchanged)"
                        }
                    );
                });
            }
            m
        }
        v => v - 1,
    }
}

#[inline]
pub fn on() -> bool {
    mode() != OFF
}

static FALLBACK: AtomicBool = AtomicBool::new(false);

#[inline]
fn live() -> bool {
    mode() == ONE && !FALLBACK.load(Relaxed)
}

/// 56-bit wrapping fence comparison matching the title's `Gfx_Fence*` helpers.
pub(crate) fn reached(value: u64, target: u64) -> bool {
    value.wrapping_sub(target) & (1u64 << 55) == 0
}

// Title RVAs (verified against exact instruction bytes before hooking in `apps/larp/src/hooks.rs`).
const RING: usize = 0x075d_db60;
const RING_TAIL: usize = 0x075d_db74;
const RING_HEAD: usize = 0x075d_db78;
const PRESENT_FENCE_GLOBAL: usize = 0x075e_0ea8;

static IMAGE: AtomicUsize = AtomicUsize::new(0);
static PRESENT: AtomicUsize = AtomicUsize::new(0);
static FRAME_END_HOOKED: AtomicBool = AtomicBool::new(false);

pub fn image(base: usize) {
    IMAGE.store(base, Relaxed);
}

pub fn frame_end_hooked(placed: bool) {
    FRAME_END_HOOKED.store(placed, Relaxed);
    if !placed && mode() == ONE {
        tracing::warn!("frame ahead (LARP_FRAME_AHEAD=1): frame-end wait not hooked; nothing released");
    }
}

fn present() -> usize {
    PRESENT.load(Relaxed)
}

/// Returns `true` when `addr` is the title's registered frame-present fence,
/// so cross-signal submit coalescing never merges Frame `N+1` ahead of Frame `N`'s
/// present fence (`Phase 17C-2` Guard #2).
pub(crate) fn is_present_fence(addr: usize) -> bool {
    addr != 0 && addr == present()
}

fn present_value() -> Option<u64> {
    match present() {
        0 => None,
        p => Some(crate::fence::value(p as This)),
    }
}

/// Computes the tagged values `Frame_WaitPrevFrameFence(param)` will wait for.
fn ring_waits(head: u32, tail: u32, slots: [u64; 2], param: u64) -> [u64; 2] {
    let mut out = [u64::MAX; 2];
    if head.wrapping_add(1).wrapping_sub(tail) < 2 {
        return out;
    }
    let (mut n, mut i) = (0, tail);
    while i != head && n < 2 {
        let value = if i & 1 == head & 1 { param } else { slots[(i & 1) as usize] };
        if value != u64::MAX {
            out[n] = value;
            n += 1;
        }
        i = i.wrapping_add(1);
    }
    out
}

// Must-be-zero hazard counters.
const Z_COPY: usize = 0;
const Z_LANDING: usize = 1;
const Z_MARKER: usize = 2;
const Z_DEPTH: usize = 3;
const Z_FENCE: usize = 4;
static HAZARDS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
#[cfg(feature = "diagnostics")]
static DIAG_EARLY_RELEASES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static DIAG_BLOCKED_EFFECTS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static DIAG_BLOCKED_DEPTH: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static DIAG_FRAMES: AtomicU64 = AtomicU64::new(0);

fn hazard(i: usize, what: std::fmt::Arguments) {
    let count = HAZARDS[i].fetch_add(1, Relaxed);
    if mode() == ONE {
        if !FALLBACK.swap(true, Relaxed) {
            tracing::error!(
                "frame ahead (LARP_FRAME_AHEAD=1): HAZARD: {what}; falling back to normal frame-end wait"
            );
        }
    } else if count < 8 {
        tracing::warn!("frame ahead (LARP_FRAME_AHEAD=verify): must-be-zero: {what}");
    }
}

#[derive(Default, Clone, Copy)]
struct Rec {
    value: u64,
    pushed: bool,
    targets: [u64; 2],
    armed: bool,
    returned: bool,
    released: bool,
}

#[derive(Default)]
struct State {
    recs: VecDeque<Rec>,
}

impl State {
    fn rec(&mut self, value: u64) -> &mut Rec {
        let at = match self.recs.iter().position(|r| r.value == value) {
            Some(at) => at,
            None => {
                self.recs.push_back(Rec { value, ..Rec::default() });
                while self.recs.len() > 64 {
                    self.recs.pop_front();
                }
                self.recs.len() - 1
            }
        };
        &mut self.recs[at]
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(s.get_or_insert_with(State::default))
}

static RELEASED: AtomicU64 = AtomicU64::new(0);
static RELEASED_TARGETS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Per-copy-queue frame-ahead barrier stamps (`[0]` = `copy_queue`, `[1]` = `stream_copy_queue`)
/// so `stream_copy_queue` never consumes `copy_queue`'s frame-ahead barrier (and vice versa).
static COPY_BARRIER_FOR: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static QUEUE_BARRIER_FOR: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PRESENTS_SINCE: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_NUMBER: AtomicU64 = AtomicU64::new(0);
static LANDED: AtomicU64 = AtomicU64::new(0);
static LANDED_KNOWN: AtomicBool = AtomicBool::new(false);
/// Latched once actual 3D world rendering has started (`draws >= 256` and
/// startup pipeline prewarm drained). Keeps `LARP_FRAME_AHEAD=1` off during
/// `Game Init` / 144 FPS menu prewarm where frame-ahead gives 0 FPS benefit
/// and can race title global descriptor table setup (`0x31f50`).
static WORLD_READY: AtomicBool = AtomicBool::new(false);

/// Called once per presented frame with that frame's draw count.
#[inline]
pub(crate) fn note_frame_draws(draws: u64) {
    if draws >= 256
        && !WORLD_READY.load(Relaxed)
        && crate::pipeline::making() == 0
    {
        WORLD_READY.store(true, Release);
    }
    #[cfg(feature = "diagnostics")]
    if on() {
        let f = DIAG_FRAMES.fetch_add(1, Relaxed) + 1;
        if f % 120 == 0 {
            let early = DIAG_EARLY_RELEASES.load(Relaxed);
            let blk_eff = DIAG_BLOCKED_EFFECTS.load(Relaxed);
            let blk_dep = DIAG_BLOCKED_DEPTH.load(Relaxed);
            let h = HAZARDS.each_ref().map(|a| a.load(Relaxed));
            tracing::debug!(
                frames = f,
                world_ready = WORLD_READY.load(Relaxed),
                early_releases = early,
                blocked_effects = blk_eff,
                blocked_depth = blk_dep,
                hazards = ?h,
                "frame ahead (LARP_FRAME_AHEAD) diag summary"
            );
        }
    }
}

#[inline(always)]
fn outstanding() -> Option<(u64, [u64; 2])> {
    let v = RELEASED.load(Acquire);
    if v == 0 {
        return None;
    }
    outstanding_slow(v)
}

#[cold]
#[inline(never)]
fn outstanding_slow(v: u64) -> Option<(u64, [u64; 2])> {
    match present_value() {
        Some(now) if reached(now, v) => {
            let _ = RELEASED.compare_exchange(v, 0, Release, Relaxed);
            None
        }
        _ => Some((v, RELEASED_TARGETS.each_ref().map(|t| t.load(Relaxed)))),
    }
}

static WAKE: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());

fn wake() {
    if mode() != ONE {
        return;
    }
    *WAKE.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    WAKE.1.notify_all();
}

thread_local! {
    static ARMED: Cell<[u64; 2]> = const { Cell::new([u64::MAX; 2]) };
    static IN_OURS: Cell<bool> = const { Cell::new(false) };
}

/// Called right before `Frame_RenderEndOfFrame` calls `Frame_WaitPrevFrameFence(param)`.
pub fn armed(param: u64) {
    if !on() {
        return;
    }
    let base = IMAGE.load(Relaxed);
    if base == 0 {
        return;
    }
    // SAFETY: verified RVAs in the mapped title image, read on the title's render thread.
    let (head, tail, slots, fence) = unsafe {
        (
            ((base + RING_HEAD) as *const u32).read_volatile(),
            ((base + RING_TAIL) as *const u32).read_volatile(),
            [((base + RING) as *const u64).read_volatile(), ((base + RING + 8) as *const u64).read_volatile()],
            ((base + PRESENT_FENCE_GLOBAL) as *const usize).read_volatile(),
        )
    };
    if fence != 0 && PRESENT.swap(fence, Relaxed) != fence && !LANDED_KNOWN.swap(true, Relaxed) {
        LANDED.store(crate::fence::value(fence as This), Relaxed);
    }
    let waits = ring_waits(head, tail, slots, param).map(|w| if w >> 56 == 0 { w } else { u64::MAX });
    ARMED.set(waits);
    with(|s| {
        for &w in waits.iter().filter(|&&w| w != u64::MAX) {
            s.rec(w).armed = true;
        }
    });
    evaluate();
}

/// Called in place of `Gfx_FenceWaitTagged(value, 1)` inside `Frame_WaitPrevFrameFence`.
/// Returns `true` when released early (caller skips the title's spin-wait).
pub fn frame_end(value: u64) -> bool {
    if !on() {
        return false;
    }
    let waits = ARMED.get();
    if value == u64::MAX || !waits.contains(&value) {
        return false;
    }
    check_fence();
    if !live() || !FRAME_END_HOOKED.load(Relaxed) {
        return false;
    }
    let began = Instant::now();
    loop {
        let generation = *WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        match present_value() {
            Some(now) if reached(now, value) => return false,
            None => return false,
            _ => {}
        }
        if try_release(value, true) {
            return true;
        }
        if began.elapsed() >= Duration::from_secs(2) {
            return false;
        }
        let lock = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        if *lock == generation {
            let _ = WAKE.1.wait_timeout(lock, Duration::from_millis(1));
        }
    }
}

pub fn our_wait(inside: bool) {
    IN_OURS.set(inside);
}

pub fn frame_end_returned(value: u64, _early: bool) {
    if !on() {
        return;
    }
    let waits = ARMED.get();
    if !waits.contains(&value) {
        return;
    }
    ARMED.set(waits.map(|w| if w == value { u64::MAX } else { w }));
    with(|s| {
        let r = s.rec(value);
        if r.armed {
            r.returned = true;
        }
    });
}

/// Checks other title waits/polls of fence id 0 (`Gfx_FenceWaitTagged` / `Gfx_FenceIsComplete`).
pub fn other_read(_which: usize, tagged: u64) {
    if !on() || IN_OURS.get() || tagged >> 56 != 0 || tagged == u64::MAX {
        return;
    }
    check_fence();
}

pub(crate) fn pushed(fence: usize, value: u64, targets: [u64; 2]) {
    if fence != present() || fence == 0 {
        return;
    }
    with(|s| {
        let r = s.rec(value);
        r.pushed = true;
        r.targets = targets;
    });
    evaluate();
    wake();
}

pub(crate) fn fence_set(fence: usize, value: u64) {
    if fence == 0 || fence != present() {
        return;
    }
    let _ = LANDED.try_update(Relaxed, Relaxed, |landed| (!reached(landed, value)).then_some(value));
    LANDED_KNOWN.store(true, Relaxed);
}

pub(crate) fn relay_landed() {
    evaluate();
    wake();
}

fn check_fence() {
    if !LANDED_KNOWN.load(Relaxed) {
        return;
    }
    let (Some(now), landed) = (present_value(), LANDED.load(Relaxed)) else { return };
    if now != landed && !reached(landed, now) {
        let landed = LANDED.load(Relaxed);
        if now != landed && !reached(landed, now) {
            hazard(Z_FENCE, format_args!("present fence {now:#x} moved ahead of landed {landed:#x}"));
            LANDED.store(now, Relaxed);
        }
    }
}

fn evaluate() {
    if mode() != VERIFY {
        return;
    }
    let pending = with(|s| s.recs.iter().rev().find(|r| r.armed && !r.returned && !r.released).map(|r| r.value));
    if let Some(value) = pending {
        try_release(value, false);
    }
}

fn try_release(value: u64, take: bool) -> bool {
    if !WORLD_READY.load(Acquire) || crate::pipeline::making() > 0 {
        return false;
    }
    let fence = present();
    if fence == 0 || crate::host::ahead_strict(fence, value) != Some(true) {
        #[cfg(feature = "diagnostics")]
        if fence != 0 {
            DIAG_BLOCKED_EFFECTS.fetch_add(1, Relaxed);
        }
        return false;
    }
    if let Some((other, _)) = outstanding()
        && other != value
    {
        #[cfg(feature = "diagnostics")]
        DIAG_BLOCKED_DEPTH.fetch_add(1, Relaxed);
        return false;
    }
    let targets = with(|s| {
        let r = s.rec(value);
        if r.released || !r.armed || r.returned || !r.pushed {
            return None;
        }
        r.released = true;
        Some(r.targets)
    });
    let Some(targets) = targets else { return false };
    if let Some((other, _)) = outstanding()
        && other != value
    {
        hazard(Z_DEPTH, format_args!("released {value:#x} while {other:#x} is still unlanded"));
    }
    for (t, v) in RELEASED_TARGETS.iter().zip(targets) {
        t.store(v, Relaxed);
    }
    RELEASED.store(value, Release);
    PRESENTS_SINCE.store(0, Relaxed);
    #[cfg(feature = "diagnostics")]
    DIAG_EARLY_RELEASES.fetch_add(1, Relaxed);
    take
}

/// True while a frame-ahead early release is currently in flight (GPU has not
/// yet completed the released frame). Matches the exact guard used by
/// [`copy_barrier`].
#[inline(always)]
pub(crate) fn is_outstanding() -> bool {
    let v = RELEASED.load(Acquire);
    if v == 0 {
        return false;
    }
    outstanding_slow(v).is_some()
}

pub(crate) fn copy_barrier(queue_idx: usize, completed: [u64; 2]) -> (Option<u64>, Option<[u64; 2]>) {
    let Some((value, targets)) = outstanding() else {
        return (None, None);
    };
    let slot = &COPY_BARRIER_FOR[queue_idx.min(1)];
    if slot.load(Acquire) == value {
        return (Some(value), None);
    }
    slot.store(value, Release);
    if !completed.iter().zip(targets).any(|(&c, t)| c < t) {
        return (Some(value), None);
    }
    (Some(value), (mode() == ONE).then_some(targets))
}

pub(crate) fn copy_sent(queue_idx: usize, completed: [u64; 2], seen: Option<u64>) {
    let Some(seen_value) = seen else { return };
    let Some((value, targets)) = outstanding() else { return };
    if value == seen_value
        && COPY_BARRIER_FOR[queue_idx.min(1)].load(Acquire) != value
        && completed.iter().zip(targets).any(|(&c, t)| c < t)
    {
        hazard(Z_COPY, format_args!("copy-queue send after release of {value:#x} without GPU barrier"));
    }
}

pub(crate) fn queue_barrier(queue: usize, completed: [u64; 2]) -> Option<u64> {
    let (value, targets) = outstanding()?;
    let slot = QUEUE_BARRIER_FOR.get(queue)?;
    if slot.load(Relaxed) == value {
        return None;
    }
    slot.store(value, Relaxed);
    let other = crate::queues::other(queue);
    if completed[other] >= targets[other] {
        return None;
    }
    (mode() == ONE).then_some(targets[other])
}

/// Verifies under `LINE.lock()` that no flight with `flight.effects == true`
/// (matching the exact `flight_effects()` predicate checked by `ahead_strict`:
/// raw title-memory write-backs; excluding host-only `texture_backs` and, when
/// `LARP_AHEAD_UNBLOCK_READBACKS=1`, on-demand-settled `readback_backs`) is
/// landing ahead of an already-released present fence `value`.
pub(crate) fn landing(effects_before: impl FnOnce(usize, u64) -> bool) {
    let Some((value, _)) = outstanding() else { return };
    let fence = present();
    if fence != 0 && effects_before(fence, value) {
        hazard(Z_LANDING, format_args!("flight ahead of released {value:#x} landed into title memory"));
    }
}

pub(crate) fn present_number(number: u64) {
    let since = PRESENTS_SINCE.load(Relaxed);
    if since != u64::MAX {
        PRESENTS_SINCE.store(since.saturating_add(1), Relaxed);
    }
    if number == 0 {
        return;
    }
    let last = LAST_NUMBER.swap(number, Relaxed);
    if last != 0 && number <= last && (outstanding().is_some() || since < 3) {
        hazard(Z_MARKER, format_args!("present frame number {number} <= {last} while frame ahead"));
    }
}

#[cfg(test)]
mod tests {
    use super::{reached, ring_waits};

    #[test]
    fn frame_end_ring_waits_for_previous_value() {
        assert_eq!(ring_waits(7, 6, [60, 50], 70), [60, u64::MAX]);
        assert_eq!(ring_waits(0, 0, [u64::MAX; 2], 1), [u64::MAX; 2]);
        assert_eq!(ring_waits(7, 6, [u64::MAX, 50], 70), [u64::MAX; 2]);
    }

    #[test]
    fn wrapping_56bit_fence_comparison() {
        assert!(reached(5, 5));
        assert!(reached(6, 5));
        assert!(!reached(4, 5));
        let wrap_hi = (1u64 << 56) - 1;
        assert!(reached(0, wrap_hi));
        assert!(!reached(wrap_hi, 0));
    }
}
