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
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst}};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::object::This;

pub const OFF: u8 = 0;
pub const VERIFY: u8 = 1;
pub const ONE: u8 = 2;
pub const TWO: u8 = 3;

static SWITCH: AtomicU8 = AtomicU8::new(0);

/// `LARP_FRAME_AHEAD`: [`OFF`], [`VERIFY`], [`ONE`] (default), or [`TWO`]; read once.
pub fn mode() -> u8 {
    match SWITCH.load(Relaxed) {
        0 => {
            let m = match std::env::var("LARP_FRAME_AHEAD").as_deref().map(str::trim) {
                Ok("0" | "off" | "false") => OFF,
                Ok("verify") => VERIFY,
                Ok("2") => TWO,
                Err(_) | Ok("" | "auto" | "1" | "on" | "true") => ONE,
                Ok(other) => {
                    tracing::warn!("frame ahead (LARP_FRAME_AHEAD): `{other}` is not 0, verify, 1, or 2; defaulting to 1");
                    ONE
                }
            };
            SWITCH.store(m + 1, Relaxed);
            if m != OFF {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        mode = match m {
                            TWO => "2",
                            ONE => "1",
                            _ => "verify",
                        },
                        "frame ahead (LARP_FRAME_AHEAD): {}",
                        match m {
                            TWO => "frame-end wait returns at strict release point (max depth 2)",
                            ONE => "frame-end wait returns at strict release point (max depth 1)",
                            _ => "verify mode (decisions & hazard checks only; wait unchanged)",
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

#[inline]
fn max_depth() -> usize {
    if mode() == TWO { 2 } else { 1 }
}

static FALLBACK: AtomicBool = AtomicBool::new(false);

#[inline]
fn live() -> bool {
    matches!(mode(), ONE | TWO) && !FALLBACK.load(Relaxed)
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
    if matches!(mode(), ONE | TWO) {
        if !FALLBACK.swap(true, Relaxed) {
            tracing::error!(
                "frame ahead (LARP_FRAME_AHEAD): HAZARD: {what}; falling back to normal frame-end wait"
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
    copy_targets: [u64; 2],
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

static RELEASED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static RELEASED_TARGETS: [[AtomicU64; 2]; 2] = [
    [const { AtomicU64::new(0) }; 2],
    [const { AtomicU64::new(0) }; 2],
];
/// Per-slot host fence targets `[GRAPHICS, COMPUTE]` for `copy_barrier` and
/// `copy_sent`, excluding `Host::execute_present_copy` (`V4-B4b`) since the
/// present copy reads only textures/swapchain/internal buffers and never reads
/// title `obj`/`taken`/`heap`/`pieces` shadow buffers. `RELEASED_TARGETS` keeps
/// the full `signalled` values so cross-queue `queue_barrier` remains exact.
static RELEASED_COPY_TARGETS: [[AtomicU64; 2]; 2] = [
    [const { AtomicU64::new(0) }; 2],
    [const { AtomicU64::new(0) }; 2],
];
/// Per-copy-queue frame-ahead barrier stamps (`[0]` = `copy_queue`, `[1]` = `stream_copy_queue`)
/// so `stream_copy_queue` never consumes `copy_queue`'s frame-ahead barrier (and vice versa).
static COPY_BARRIER_FOR: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Per-copy-queue highest host fence targets `[GRAPHICS, COMPUTE]` already waited on
/// (Wave D.1 per-domain generation tracking: avoids duplicate GPU Waits across depth-2 frames).
static COPY_BARRIER_TARGETS: [[AtomicU64; 2]; 2] = [
    [const { AtomicU64::new(0) }; 2],
    [const { AtomicU64::new(0) }; 2],
];
static QUEUE_BARRIER_FOR: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static QUEUE_BARRIER_TARGET: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PRESENTS_SINCE: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_NUMBER: AtomicU64 = AtomicU64::new(0);
static LANDED: AtomicU64 = AtomicU64::new(0);
static LANDED_KNOWN: AtomicBool = AtomicBool::new(false);
/// Latched once actual 3D world rendering has started (`draws >= 256`).
/// Keeps `LARP_FRAME_AHEAD` off during `Game Init` / menu prewarm where
/// frame-ahead gives 0 FPS benefit and can race title global descriptor table setup (`0x31f50`).
static WORLD_READY: AtomicBool = AtomicBool::new(false);

/// Called once per presented frame with that frame's draw count.
#[inline]
pub(crate) fn note_frame_draws(draws: u64) {
    if draws >= 256 && !WORLD_READY.load(Relaxed) {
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

/// Active unlanded early-released entries: returns `(count, newest_value, max_targets)`.
#[inline(always)]
fn outstanding_slots() -> (usize, u64, [u64; 2]) {
    let v0 = RELEASED[0].load(Acquire);
    let v1 = RELEASED[1].load(Acquire);
    if v0 == 0 && v1 == 0 {
        return (0, 0, [0; 2]);
    }
    outstanding_slots_slow(v0, v1, &RELEASED_TARGETS)
}

#[cold]
#[inline(never)]
fn outstanding_slots_slow(v0: u64, v1: u64, table: &[[AtomicU64; 2]; 2]) -> (usize, u64, [u64; 2]) {
    let now = present_value();
    let mut count = 0usize;
    let mut newest = 0u64;
    let mut max_targets = [0u64; 2];
    for (idx, v) in [(0usize, v0), (1usize, v1)] {
        if v == 0 {
            continue;
        }
        if let Some(n) = now
            && reached(n, v)
        {
            let _ = RELEASED[idx].compare_exchange(v, 0, Release, Relaxed);
            continue;
        }
        count += 1;
        if newest == 0 || reached(v, newest) {
            newest = v;
        }
        for q in 0..2 {
            max_targets[q] = max_targets[q].max(table[idx][q].load(Relaxed));
        }
    }
    (count, newest, max_targets)
}

#[inline(always)]
fn outstanding() -> Option<(u64, [u64; 2])> {
    let (count, newest, targets) = outstanding_slots();
    (count > 0).then_some((newest, targets))
}

#[inline(always)]
fn outstanding_copy() -> Option<(u64, [u64; 2])> {
    let v0 = RELEASED[0].load(Acquire);
    let v1 = RELEASED[1].load(Acquire);
    if v0 == 0 && v1 == 0 {
        return None;
    }
    let (count, newest, targets) = outstanding_slots_slow(v0, v1, &RELEASED_COPY_TARGETS);
    (count > 0).then_some((newest, targets))
}

/// Lock-free wake epoch + waiter counter backed by Windows `WaitOnAddress` /
/// `WakeByAddressAll` (Wave B.2 / Wall V2-13): zero mutex lock/unlock in `pushed()`,
/// `fence_set()`, `relay_landed()`, and `frame_end()`.
static WAKE_EPOCH: AtomicU64 = AtomicU64::new(0);
static WAKE_WAITERS: AtomicU32 = AtomicU32::new(0);

#[inline]
fn wake() {
    if !matches!(mode(), ONE | TWO) {
        return;
    }
    WAKE_EPOCH.fetch_add(1, AcqRel);
    if WAKE_WAITERS.load(SeqCst) != 0 {
        crate::fence::wake_address((&WAKE_EPOCH as *const AtomicU64).cast());
    }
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
    struct WaiterGuard;
    impl Drop for WaiterGuard {
        #[inline]
        fn drop(&mut self) {
            WAKE_WAITERS.fetch_sub(1, SeqCst);
        }
    }
    WAKE_WAITERS.fetch_add(1, SeqCst);
    let _waiter = WaiterGuard;
    loop {
        let generation = WAKE_EPOCH.load(Acquire);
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
        // SAFETY: `WAKE_EPOCH` and `generation` are aligned live 8-byte words;
        // 1 ms timeout keeps fallback safety if an external fence advances silently.
        let waited = unsafe {
            crate::fence::wait_on_address(
                (&WAKE_EPOCH as *const AtomicU64).cast(),
                (&generation as *const u64).cast(),
                8,
                1,
            )
        };
        if !waited {
            std::thread::yield_now();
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

pub(crate) fn pushed(fence: usize, value: u64, targets: [u64; 2], copy_targets: [u64; 2]) {
    if fence != present() || fence == 0 {
        return;
    }
    with(|s| {
        let r = s.rec(value);
        r.pushed = true;
        r.targets = targets;
        r.copy_targets = [copy_targets[0].min(targets[0]), copy_targets[1].min(targets[1])];
    });
    evaluate();
    wake();
}

pub(crate) fn fence_set(fence: usize, value: u64) {
    if fence == 0 || fence != present() {
        return;
    }
    let advanced = LANDED
        .try_update(Release, Relaxed, |landed| (!reached(landed, value)).then_some(value))
        .is_ok();
    LANDED_KNOWN.store(true, Release);
    if advanced {
        wake();
    }
}

pub(crate) fn relay_landed() {
    evaluate();
    wake();
}

fn check_fence() {
    if !LANDED_KNOWN.load(Acquire) {
        return;
    }
    let (Some(now), landed) = (present_value(), LANDED.load(Acquire)) else { return };
    if now != landed && !reached(landed, now) {
        let landed = LANDED.load(Acquire);
        if now != landed && !reached(landed, now) {
            hazard(Z_FENCE, format_args!("present fence {now:#x} moved ahead of landed {landed:#x}"));
            LANDED.store(now, Release);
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
    // Stage 2.3 (Wall 13): background PSO compilation (`pipeline::making()`) is
    // orthogonal to frame-fence ordering — never kill frame-ahead on background compiles!
    if !WORLD_READY.load(Acquire) {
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
    let limit = max_depth();
    let (active_before, _, _) = outstanding_slots();
    if active_before >= limit {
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
        Some((r.targets, r.copy_targets))
    });
    let Some((targets, copy_targets)) = targets else { return false };
    let (active_now, other, _) = outstanding_slots();
    if active_now >= limit && other != value {
        hazard(Z_DEPTH, format_args!("released {value:#x} while {active_now} frame(s) (newest {other:#x}) still unlanded"));
    }
    let slot = if RELEASED[0].load(Acquire) == 0 {
        0
    } else if limit >= 2 && RELEASED[1].load(Acquire) == 0 {
        1
    } else {
        0
    };
    for (t, v) in RELEASED_TARGETS[slot].iter().zip(targets) {
        t.store(v, Relaxed);
    }
    for (t, v) in RELEASED_COPY_TARGETS[slot].iter().zip(copy_targets) {
        t.store(v, Relaxed);
    }
    RELEASED[slot].store(value, Release);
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
    outstanding().is_some()
}

#[inline]
fn filter_copy_targets(targets: [u64; 2], completed: [u64; 2], waited: [u64; 2]) -> Option<[u64; 2]> {
    let mut out = [0u64; 2];
    let mut any = false;
    for q in 0..2 {
        if targets[q] > completed[q] && targets[q] > waited[q] {
            out[q] = targets[q];
            any = true;
        }
    }
    any.then_some(out)
}

/// Highest `[GRAPHICS, COMPUTE]` host fence targets already waited on by copy
/// queue `queue_idx` (`0` = `copy_queue`, `1` = `stream_copy_queue`).
#[inline]
pub(crate) fn copy_waited_targets(queue_idx: usize) -> [u64; 2] {
    let qi = queue_idx.min(1);
    [
        COPY_BARRIER_TARGETS[qi][0].load(Relaxed),
        COPY_BARRIER_TARGETS[qi][1].load(Relaxed),
    ]
}

/// Peeks the outstanding frame-ahead copy-queue barrier without mutating
/// `COPY_BARRIER_FOR` or `COPY_BARRIER_TARGETS` so split-batch copy scheduling
/// (`V4-B4b`) can compare per-buffer reader fences against the full copy
/// barrier before emitting waits in FIFO order.
pub(crate) fn peek_copy_barrier(queue_idx: usize, completed: [u64; 2]) -> (Option<u64>, Option<[u64; 2]>, [u64; 2]) {
    let waited = copy_waited_targets(queue_idx);
    let Some((value, targets)) = outstanding_copy() else {
        return (None, None, waited);
    };
    let filtered = filter_copy_targets(targets, completed, waited);
    if matches!(mode(), ONE | TWO) {
        (Some(value), filtered, waited)
    } else {
        (Some(value), None, waited)
    }
}

/// Commits the highest `[GRAPHICS, COMPUTE]` host fence targets emitted on copy
/// queue `queue_idx` (and marks `COPY_BARRIER_FOR` when `mark_frame` is true,
/// i.e. when the batch covered the full frame-ahead copy barrier rather than
/// only an earlier per-buffer reader fence).
pub(crate) fn commit_copy_barrier(
    queue_idx: usize,
    completed: [u64; 2],
    seen: Option<u64>,
    waited_targets: [u64; 2],
    mark_frame: bool,
) {
    let qi = queue_idx.min(1);
    if matches!(mode(), ONE | TWO) {
        for q in 0..2 {
            if waited_targets[q] > 0 {
                COPY_BARRIER_TARGETS[qi][q].fetch_max(waited_targets[q], Relaxed);
            }
        }
    }
    if mark_frame {
        if let Some(value) = seen {
            COPY_BARRIER_FOR[qi].store(value, Release);
        }
        copy_sent(qi, completed, seen);
    }
}

/// Filters `need` against already-completed GPU fences and previously-waited
/// copy-queue fences (returning `[0, 0]` outside `ONE`/`TWO` modes).
#[inline]
pub(crate) fn filter_copy_waits(need: [u64; 2], completed: [u64; 2], waited: [u64; 2]) -> [u64; 2] {
    if !matches!(mode(), ONE | TWO) {
        return [0; 2];
    }
    filter_copy_targets(need, completed, waited).unwrap_or([0; 2])
}

pub(crate) fn copy_barrier(queue_idx: usize, completed: [u64; 2]) -> (Option<u64>, Option<[u64; 2]>) {
    let Some((value, targets)) = outstanding_copy() else {
        return (None, None);
    };
    let qi = queue_idx.min(1);
    let slot = &COPY_BARRIER_FOR[qi];
    let waited = copy_waited_targets(qi);
    let filtered = filter_copy_targets(targets, completed, waited);
    if slot.load(Acquire) == value && filtered.is_none() {
        return (Some(value), None);
    }
    slot.store(value, Release);
    let Some(needed) = filtered else {
        return (Some(value), None);
    };
    if matches!(mode(), ONE | TWO) {
        for q in 0..2 {
            if needed[q] > 0 {
                COPY_BARRIER_TARGETS[qi][q].fetch_max(needed[q], Relaxed);
            }
        }
        (Some(value), Some(needed))
    } else {
        (Some(value), None)
    }
}

pub(crate) fn copy_sent(queue_idx: usize, completed: [u64; 2], seen: Option<u64>) {
    let Some(seen_value) = seen else { return };
    let Some((value, targets)) = outstanding_copy() else { return };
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
    let other = crate::queues::other(queue);
    let target = targets[other];
    if target <= completed[other] || target <= QUEUE_BARRIER_TARGET[queue].load(Relaxed) {
        slot.store(value, Relaxed);
        return None;
    }
    if slot.load(Relaxed) == value && target <= QUEUE_BARRIER_TARGET[queue].load(Relaxed) {
        return None;
    }
    slot.store(value, Relaxed);
    if matches!(mode(), ONE | TWO) {
        QUEUE_BARRIER_TARGET[queue].fetch_max(target, Relaxed);
        Some(target)
    } else {
        None
    }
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
    use super::{filter_copy_targets, reached, ring_waits};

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

    #[test]
    fn copy_barrier_target_filtering_skips_completed_and_waited() {
        // Both already completed -> None.
        assert_eq!(filter_copy_targets([10, 5], [10, 5], [0, 0]), None);
        // Only graphics uncompleted and unwaited -> wait only graphics.
        assert_eq!(filter_copy_targets([12, 5], [10, 5], [9, 0]), Some([12, 0]));
        // Already waited on target 12 -> None.
        assert_eq!(filter_copy_targets([12, 5], [10, 5], [12, 0]), None);
        // Depth-2 target advances from 12 to 15 -> emit 15 only.
        assert_eq!(filter_copy_targets([15, 5], [10, 5], [12, 0]), Some([15, 0]));
    }

    #[test]
    fn pushed_clamps_copy_targets_independently_of_queue_targets() {
        // Guarded by a synthetic unique fence value using an isolated `State`.
        let mut s = super::State::default();
        let targets = [150u64, 20];
        let copy_targets = [149u64, 20];
        let r = s.rec(0x42);
        r.pushed = true;
        r.targets = targets;
        r.copy_targets = [copy_targets[0].min(targets[0]), copy_targets[1].min(targets[1])];
        assert_eq!(r.targets, [150, 20]);
        assert_eq!(r.copy_targets, [149, 20]);
        // Even while present-copy (150) is still executing, copy barrier clears at 149.
        assert_eq!(filter_copy_targets(r.copy_targets, [149, 20], [0, 0]), None);
        assert_eq!(filter_copy_targets(r.targets, [149, 20], [0, 0]), Some([150, 0]));
    }
}
