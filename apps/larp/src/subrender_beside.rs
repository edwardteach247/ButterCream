// Contains work from CoinTosser / Hustler v2.1 (skodar/CoinTosser), GPL-3.0-or-later.

//! Selective guest async-compute context lending (`LARP_GUEST_ASYNC_BESIDE`)
//! and 256-slot `cmpxchg16b` atomic sender ring (`FN2-GFX.2`).
//!
//! RAGE numbers its graphics and async-compute contexts in a 12-bit pool: with
//! 1 render-thread context and 8 recording-thread contexts, only 3 secondary
//! async contexts remain (`contexts.saturating_sub(1 + threads).min(threads)`).
//! Furthermore, RAGE's async sender ring holds only 64 slots (`number % 64`),
//! which deadlocks under LPT reordering when a frame exceeds 64 jobs.
//!
//! This module:
//! - Widens the async sender ring from 64 to 256 `align(32)` `cmpxchg16b` slots.
//! - Lends spare secondary contexts selectively only to proven net-positive
//!   16-bit dispatch kinds (`0x5C43 = 0x40|0x1800|0x4000|0x2|0x1|0x400`), keeping
//!   lighting (`0x4|0x8|0x8000`) on graphics so it never hoards a context for ~12 ms.
//! - Reserves 1 context in ring order (`free > 1 || is_first_async` and
//!   `passed_active + 1 < contexts`) and parks workers on `WaitOnAddress` when
//!   only async tasks remain and all contexts are lent (zero deadlock / zero spin-burn).
//! - Exposes Stage-0 counters (`beside_ring_widened`, `beside_lent_dispatches`,
//!   `beside_kept_on_gfx`).

use std::arch::x86_64::cmpxchg16b;
use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock, PoisonError};

use larp_game::mips::CallSite;
use larp_game::subrender::{self, Site};

/// Widened async sender ring capacity (more than a frame has jobs).
pub(crate) const COUNT: usize = 256;

/// Retail 1.0.2.1 task array RVA & stride for computing `number` inside `exec_with_lease`.
const TASKS_RVA: usize = 0x09C3_BE60;
const TASK_SIZE: usize = 48;

/// Sentinel value meaning no async queue is assigned yet.
const NONE: u8 = 0xFF;

/// Place state byte (bits 32..40 of `Place::word`).
const TURN: u8 = 1;
const DONE: u8 = 2;
const DONE_EMPTY: u8 = DONE | TURN;

/// One slot in the 256-entry async sender ring, matching RAGE's exact 32-byte layout.
#[repr(C, align(32))]
struct Place {
    /// Low 64 bits: `[number:32 | state:8 | queue:8 | waiter:8 | _pad:8]`.
    /// High 64 bits: head of pending list stack pushed before the job received its turn.
    word: UnsafeCell<u128>,
    /// Fence marks whose first / last work belongs to this job.
    first: UnsafeCell<usize>,
    last: UnsafeCell<usize>,
}

// SAFETY: `word` is accessed solely via 16-byte atomic `cmpxchg16b`; `first`/`last`
// are owned by the recording thread until marked done, then exclusively by the turn holder.
unsafe impl Sync for Place {}

static PLACES: [Place; COUNT] = [const {
    Place {
        word: UnsafeCell::new(0),
        first: UnsafeCell::new(0),
        last: UnsafeCell::new(0),
    }
}; COUNT];

/// RAGE sender helpers kept as original retail functions.
struct Sender {
    pick: extern "system" fn(usize) -> u8,
    send: extern "system" fn(usize, u8, u8, usize, usize),
    unused: extern "system" fn(usize, u8),
}

/// Snapshot of Stage-0 telemetry counters for `LARP_GUEST_ASYNC_BESIDE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BesideStage0Stats {
    pub beside_ring_widened: u32,
    pub beside_lent_dispatches: u64,
    pub beside_kept_on_gfx: u64,
    pub total_contexts: u32,
    pub free_contexts: u32,
}

static BESIDE_RING_WIDENED: AtomicU32 = AtomicU32::new(0);
static BESIDE_LENT_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static BESIDE_KEPT_ON_GFX: AtomicU64 = AtomicU64::new(0);
static STAYED_GENERAL: AtomicU32 = AtomicU32::new(0);
static FRAME_LOG_COUNT: AtomicU64 = AtomicU64::new(0);

/// Returns current Stage-0 counters (`beside_ring_widened`, `beside_lent_dispatches`, `beside_kept_on_gfx`).
pub fn stage0_stats() -> BesideStage0Stats {
    let (total_contexts, free_contexts) = BESIDE
        .get()
        .map_or((0, 0), |b| (b.contexts, b.free_count()));
    BesideStage0Stats {
        beside_ring_widened: BESIDE_RING_WIDENED.load(Relaxed),
        beside_lent_dispatches: BESIDE_LENT_DISPATCHES.load(Relaxed),
        beside_kept_on_gfx: BESIDE_KEPT_ON_GFX.load(Relaxed),
        total_contexts,
        free_contexts,
    }
}

fn log_stage0_summary() {
    let st = stage0_stats();
    tracing::info!(
        beside_ring_widened = st.beside_ring_widened,
        beside_lent_dispatches = st.beside_lent_dispatches,
        beside_kept_on_gfx = st.beside_kept_on_gfx,
        total_contexts = st.total_contexts,
        free_contexts = st.free_contexts,
        "subrender_beside: stage0 beside_ring_widened={} beside_lent_dispatches={} beside_kept_on_gfx={}",
        st.beside_ring_widened,
        st.beside_lent_dispatches,
        st.beside_kept_on_gfx,
    );
}

/// Active guest async-compute lending state.
pub(crate) struct Beside {
    table: &'static subrender::Beside,
    base: usize,
    switch: usize,
    kinds_at: usize,
    sender_at: usize,
    sender: Sender,
    places: &'static [Place],
    contexts: u32,
    asked: AtomicU32,
    free: Mutex<Vec<usize>>,
    free_count: AtomicU32,
    passed_active: AtomicU32,
    return_epoch: AtomicU32,
    waiters: AtomicU32,
    may: Vec<u32>,
    turn: AtomicUsize,
}

/// RAII lease representing one borrowed secondary async context.
/// Dropping returns the context to `pool.free` and wakes parked workers.
pub(crate) struct Lease {
    ctx: usize,
    passed: bool,
    pool: &'static Beside,
}

impl Lease {
    #[inline(always)]
    pub(crate) fn ctx(&self) -> usize {
        self.ctx
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.ctx != 0 {
            self.pool.release_raw(self.ctx, self.passed);
            self.ctx = 0;
        }
    }
}

static BESIDE: OnceLock<Beside> = OnceLock::new();

thread_local! {
    static TLS_LENT_LEASE: Cell<Option<Lease>> = const { Cell::new(None) };
}

/// Fast-path check for whether `subrender_beside` is installed and active.
#[inline(always)]
pub(crate) fn is_active() -> bool {
    BESIDE.get().is_some()
}

/// Parses `LARP_GUEST_ASYNC_BESIDE`:
/// - `""` / `"0"` / `"off"` / `"false"` / `"no"` -> `None` (explicitly disabled)
/// - `"1"` / `"true"` / `"yes"` / `"good"` -> `Some(vec![good_kinds])` (`0x5C43` ONLY)
/// - `"on"` / `"all"` -> `Some(vec![all_kinds])` (`0xDE4F`)
/// - hex mask or `+`-separated stretch schedule (e.g. `"on+00+5c43"`) -> parsed masks `& all_kinds`
pub(crate) fn asked(said: &str, all: u32, good: u32) -> Option<Vec<u32>> {
    let parse_one = |one: &str| match one.trim() {
        "on" | "all" => Some(all),
        "1" | "true" | "yes" | "good" => Some(good & all),
        kinds => u32::from_str_radix(kinds.trim_start_matches("0x").trim_start_matches("0X"), 16)
            .ok()
            .map(|k| k & all),
    };
    match said.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" => None,
        some => some.split('+').map(parse_one).collect(),
    }
}

#[inline]
fn is_env_disabled(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

#[inline]
fn is_env_enabled(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

/// Runtime hardware capability gate decision for `LARP_GUEST_ASYNC_BESIDE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RuntimeAsyncGate {
    /// Modern multi-queue GPU (`!one_queue && mesh && !pre_turing_nv`): activate `may`.
    Enable(u32),
    /// Single-queue / Maxwell / Pascal / `!mesh` GPU: permanently disable guest lending.
    DisablePermanently,
    /// D3D12 `Host` not yet initialized: keep prepared kinds `0` until resolved.
    DeferUntilHostInit,
}

/// Pure runtime gate mapping `host_has_async_compute_queue()` onto the action taken
/// at frame handover (`handed_over`) and context-lending entry points.
#[inline]
pub(crate) const fn resolve_runtime_async_gate(
    hw_has_async_queue: Option<bool>,
    may: u32,
) -> RuntimeAsyncGate {
    match hw_has_async_queue {
        Some(true) => RuntimeAsyncGate::Enable(may),
        Some(false) => RuntimeAsyncGate::DisablePermanently,
        None => RuntimeAsyncGate::DeferUntilHostInit,
    }
}

/// Lock-free cached wrapper around `larp_hle::host_has_async_compute_queue()`
/// (`0` = unresolved, `1` = `Some(false)`, `2` = `Some(true)`).
#[inline(always)]
fn runtime_async_queue_state() -> Option<bool> {
    static CACHED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match CACHED.load(Relaxed) {
        2 => return Some(true),
        1 => return Some(false),
        _ => {}
    }
    let resolved = larp_hle::host_has_async_compute_queue();
    if let Some(has_q) = resolved {
        CACHED.store(if has_q { 2 } else { 1 }, Release);
    }
    resolved
}

/// Pure env parser for `NS3-3.2`:
/// - Default-OFF (`None => None`, Bucket 3 / opt-in `1|good` -> `0x5C43` compute
///   kinds ONLY — keeping lighting `0x4 | 0x8 | 0x8000` strictly on `GRAPHICS`, NEVER
///   `engine/halves.rs`!). Cross-GPU `IndFlip` profiling on RTX 5060 Ti (`c11a/b`) &
///   RTX 3080 Ti (`ngfx`) proved lending all 7 `0x5C43` kinds mid-frame shatters
///   per-submit RenderGraph batches (`rg_schedules 6.8 -> 21.0`, `3.09x`), destroying
///   `-32.9/f` `dag_clears_skipped` and doubling `direct_recorder` closes (`+95%`) +
///   prelude segments (`+165%`) for `+1.57..1.71 ms` pixel-independent GPU cost until
///   cross-submit RenderGraph batching or a non-splitting single-kind whitelist lands.
/// - Runtime hardware gate (`host_has_async_compute_queue()`) still guarantees 100%
///   fail-closed disable on Maxwell / Pascal / `!mesh` / `one_queue` GPUs whenever
///   opted in (preventing the `1d34440a` Pascal white-laser bug).
/// - Disabled cleanly at startup by `LARP_ASYNC_COMPUTE=0`, `LARP_GUEST_ASYNC_BESIDE=0`,
///   `LARP_ONE_QUEUE=1`, or `LARP_COMPUTE_QUEUE=direct|0|off`.
pub(crate) fn requested_kinds_with_queues(
    beside_val: Option<&str>,
    async_compute_val: Option<&str>,
    one_queue_val: Option<&str>,
    compute_queue_val: Option<&str>,
    all: u32,
    good: u32,
) -> Option<Vec<u32>> {
    if is_env_disabled(async_compute_val) || is_env_enabled(one_queue_val) {
        return None;
    }
    if compute_queue_val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "direct" | "0" | "off" | "false" | "no"
        )
    }) {
        return None;
    }
    match beside_val {
        None => None,
        Some(raw) => asked(raw, all, good),
    }
}

/// Pure env parser honoring both `LARP_GUEST_ASYNC_BESIDE` (default OFF; opt-in `1|good`
/// -> `0x5C43`) and the global permanent `LARP_ASYNC_COMPUTE=0` safety kill-switch.
#[cfg(test)]
pub(crate) fn requested_kinds_from(
    beside_val: Option<&str>,
    async_compute_val: Option<&str>,
    all: u32,
    good: u32,
) -> Option<Vec<u32>> {
    requested_kinds_with_queues(beside_val, async_compute_val, None, None, all, good)
}

/// Reads `LARP_GUEST_ASYNC_BESIDE` from the process environment (default OFF; opt-in
/// `1|good` -> `0x5C43` compute kinds ONLY), honoring `LARP_ASYNC_COMPUTE=0`,
/// `LARP_ONE_QUEUE=1`, and `LARP_COMPUTE_QUEUE=direct` safety kill-switches.
pub(crate) fn requested_kinds(all: u32, good: u32) -> Option<Vec<u32>> {
    let beside = std::env::var("LARP_GUEST_ASYNC_BESIDE").ok();
    let global_async = std::env::var("LARP_ASYNC_COMPUTE").ok();
    let one_queue = std::env::var("LARP_ONE_QUEUE").ok();
    let compute_queue = std::env::var("LARP_COMPUTE_QUEUE").ok();
    requested_kinds_with_queues(
        beside.as_deref(),
        global_async.as_deref(),
        one_queue.as_deref(),
        compute_queue.as_deref(),
        all,
        good,
    )
}

/// Number of spare secondary contexts available for lending given `total_contexts`
/// (12 on retail 1.0.2.1) and `threads` recording workers (`5..=8` -> `[5, 5, 4, 3]`).
#[inline]
pub(crate) fn spare_contexts(total_contexts: usize, threads: usize) -> u32 {
    total_contexts.saturating_sub(1 + threads).min(threads) as u32
}

/// Pure admission predicate enforcing the 1-context ring-order reservation rule:
/// - Non-async tasks run unconditionally regardless of `free`.
/// - Lowest-numbered waiting async task (`is_first_async`) may claim the last context (`free >= 1`).
/// - Out-of-order async tasks may run only when `free > 1` AND `passed_active + 1 < total`,
///   guaranteeing the ring head never starves or deadlocks behind heavier out-of-order jobs.
#[inline]
pub(crate) const fn can_run_with_state(
    needs_async: bool,
    is_first_async: bool,
    free: u32,
    total: u32,
    passed_active: u32,
) -> bool {
    if !needs_async {
        return true;
    }
    if free == 0 {
        return false;
    }
    if is_first_async {
        return true;
    }
    free > 1 && passed_active.saturating_add(1) < total
}

/// Helper checking whether a candidate task in `LfTaskRing` / `lpt_worker_lock_and_pick`
/// requires a spare secondary context right now.
#[inline]
pub(crate) fn task_needs_context(task: u64) -> bool {
    let Some(b) = BESIDE.get() else {
        return false;
    };
    if task == 0 || runtime_async_queue_state() != Some(true) || !b.on() {
        return false;
    }
    // SAFETY: `task` is a live ring task pointer whose first word is its phase record.
    let record = unsafe { get_at::<usize>(task as usize) };
    if record == 0 {
        return false;
    }
    // SAFETY: `record` is a valid task record.
    unsafe { b.needs(record) }
}

/// Fast non-blocking check whether a task is currently eligible under `beside` limits.
#[inline]
pub(crate) fn can_try_acquire(needs_async: bool, is_first_async: bool) -> bool {
    let Some(b) = BESIDE.get() else {
        return true;
    };
    can_run_with_state(
        needs_async,
        is_first_async,
        b.free_count(),
        b.contexts,
        b.passed_active.load(Relaxed),
    )
}

/// Attempts to borrow a spare context for an async task before claiming its ring slot.
#[inline]
pub(crate) fn try_acquire(is_first_async: bool) -> Option<Lease> {
    let b = BESIDE.get()?;
    let mut guard = b.free.lock().unwrap_or_else(PoisonError::into_inner);
    let free = guard.len() as u32;
    let passed = b.passed_active.load(Relaxed);
    if !can_run_with_state(true, is_first_async, free, b.contexts, passed) {
        return None;
    }
    let ctx = guard.pop()?;
    b.free_count.store(guard.len() as u32, Release);
    let mark_passed = !is_first_async;
    if mark_passed {
        b.passed_active.fetch_add(1, Relaxed);
    }
    Some(Lease {
        ctx,
        passed: mark_passed,
        pool: b,
    })
}

/// Stashes a pre-acquired lease on the calling worker thread right after winning a ring claim.
#[inline]
pub(crate) fn stash_lease(lease: Lease) {
    let prev = TLS_LENT_LEASE.with(|c| c.replace(Some(lease)));
    debug_assert!(prev.is_none(), "subrender_beside: overwritten unconsumed TLS lease");
}

/// Parks briefly until a spare context is returned to the pool (zero spin-burn when
/// only async tasks remain in the ring and all spare contexts are currently lent).
#[inline]
pub(crate) fn wait_for_context(timeout_ms: u32) {
    let Some(b) = BESIDE.get() else {
        return;
    };
    if b.free_count() > 0 {
        return;
    }
    let epoch = b.return_epoch.load(Acquire);
    b.waiters.fetch_add(1, SeqCst);
    if b.free_count() == 0 {
        // SAFETY: `return_epoch` is a live aligned 4-byte atomic integer.
        unsafe {
            let _ = windows_sys::Win32::System::Threading::WaitOnAddress(
                (&raw const b.return_epoch).cast::<core::ffi::c_void>(),
                (&raw const epoch).cast::<core::ffi::c_void>(),
                size_of::<u32>(),
                timeout_ms,
            );
        }
    }
    b.waiters.fetch_sub(1, Relaxed);
}

/// Executes `orig(task, gctx, effective_async_ctx)`, wiring any stashed `Lease`
/// (or acquiring defensively if a pop path bypassed pre-acquire), updating
/// `beside_lent_dispatches` / `beside_kept_on_gfx`, and signaling `nothing(number)`
/// when no secondary context was attached so the 256-slot sender ring never stalls.
#[inline]
pub(crate) unsafe fn exec_with_lease<F>(
    base: usize,
    task: u64,
    gctx: u64,
    async_ctx: u64,
    orig: F,
) -> u64
where
    F: FnOnce(u64, u64, u64) -> u64,
{
    let Some(b) = BESIDE.get() else {
        return orig(task, gctx, async_ctx);
    };
    let mut lease = TLS_LENT_LEASE.with(|c| c.take());
    if lease.is_none() && task != 0 && b.on() && task_needs_context(task) {
        // Defensive fallback for pop paths that bypassed pre-acquire (e.g. legacy
        // `LARP_LF_RING=0` + `LARP_LPT_DYNAMIC_POP=0`): wait safely until a context returns.
        loop {
            if let Some(l) = try_acquire(true) {
                lease = Some(l);
                break;
            }
            wait_for_context(5);
        }
    }
    if let Some(l) = lease {
        BESIDE_LENT_DISPATCHES.fetch_add(1, Relaxed);
        let second = l.ctx();
        let first = gctx as usize;
        let t = b.table;
        // SAFETY: `first` is this worker's primary context and `second` is exclusively leased.
        unsafe {
            if first != 0 {
                put_at(first + t.pair, second);
                put_at(second + t.pair, first);
                put_at(second + t.mark, get_at::<u32>(first + t.mark));
            }
        }
        let ret = orig(task, gctx, second as u64);
        // SAFETY: task completed; unpair before dropping `l` returns `second` to the pool.
        unsafe {
            if first != 0 {
                put_at(first + t.pair, 0usize);
            }
            put_at(second + t.pair, 0usize);
        }
        drop(l);
        ret
    } else {
        BESIDE_KEPT_ON_GFX.fetch_add(1, Relaxed);
        let ret = orig(task, gctx, 0);
        if task != 0 {
            let number = (task as usize).wrapping_sub(base + TASKS_RVA) / TASK_SIZE;
            // SAFETY: this thread just finished recording `task` without a secondary context.
            unsafe { b.nothing(number as u32) };
        }
        ret
    }
}

/// Resolves the target address of a 5-byte relative `call rel32`.
fn goes_to(base: usize, call: &CallSite) -> usize {
    let to = i32::from_le_bytes(call.bytes[1..].try_into().expect("four bytes"));
    (base + call.rva + 5).wrapping_add_signed(to as isize)
}

unsafe fn get_at<T: Copy>(at: usize) -> T {
    // SAFETY: caller guarantees valid readable memory.
    unsafe { (at as *const T).read_volatile() }
}

unsafe fn put_at<T>(at: usize, value: T) {
    // SAFETY: caller guarantees valid writable memory.
    unsafe { (at as *mut T).write_volatile(value) }
}

impl Beside {
    #[inline(always)]
    pub(crate) fn free_count(&self) -> u32 {
        self.free_count.load(Acquire)
    }

    #[inline]
    fn release_raw(&self, ctx: usize, was_passed: bool) {
        if was_passed {
            self.passed_active.fetch_sub(1, Relaxed);
        }
        {
            let mut guard = self.free.lock().unwrap_or_else(PoisonError::into_inner);
            guard.push(ctx);
            self.free_count.store(guard.len() as u32, Release);
        }
        self.return_epoch.fetch_add(1, Release);
        if self.waiters.load(SeqCst) != 0 {
            // SAFETY: `return_epoch` is a live aligned 4-byte atomic integer.
            unsafe {
                windows_sys::Win32::System::Threading::WakeByAddressAll(
                    (&raw const self.return_epoch).cast::<core::ffi::c_void>(),
                );
            }
        }
    }

    /// Guest `g_rdev_async_compute_enabled_q` flag.
    #[inline]
    pub(crate) fn on(&self) -> bool {
        // SAFETY: retail byte flag inside mapped image.
        unsafe { get_at::<u8>(self.switch) & 1 != 0 }
    }

    /// Dispatch kinds enabled for the next handed-over frame.
    #[inline]
    pub(crate) fn may(&self) -> u32 {
        self.may[self.turn.load(Relaxed) % self.may.len()]
    }

    /// Advances A/B stretch schedule for `on+00+5c43` experiments.
    #[allow(dead_code)]
    pub(crate) fn stretch_ends(&self) {
        self.turn.fetch_add(1, Relaxed);
        log_stage0_summary();
    }

    /// Returns how often uncategorized general work stayed on graphics since last call.
    #[allow(dead_code)]
    pub(crate) fn stayed(&self) -> u32 {
        STAYED_GENERAL.swap(0, Relaxed)
    }

    /// RVA of the recording function for `record`.
    #[inline]
    pub(crate) unsafe fn function(&self, record: usize) -> usize {
        // SAFETY: caller guarantees valid task record.
        unsafe { get_at::<usize>(record + self.table.record) }.wrapping_sub(self.base)
    }

    /// Active kind mask across both the prepared and recorded frames.
    #[inline]
    fn in_use(&self) -> u32 {
        // SAFETY: two retail u32 words written only at frame handover.
        unsafe { get_at::<u32>(self.kinds_at) | get_at::<u32>(self.kinds_at + 4) }
    }

    /// Whether `record` needs a secondary async-compute context for the active frame kinds.
    /// Unknown functions conservatively return `true` unless listed in `table.drawing`.
    #[inline]
    pub(crate) unsafe fn needs(&self, record: usize) -> bool {
        // SAFETY: caller guarantees valid task record.
        let job = unsafe { self.function(record) };
        let uses = self.table.uses;
        match uses.binary_search_by_key(&job, |u| u.0) {
            Ok(k) => uses[k].1 & self.in_use() != 0,
            Err(_) => self.table.drawing.binary_search(&job).is_err(),
        }
    }

    /// Marks job `number` complete with no secondary lists emitted so the 256-slot
    /// sender ring advances immediately past draw-only jobs.
    pub(crate) unsafe fn nothing(&self, number: u32) {
        // SAFETY: caller finished job `number` without a secondary context.
        unsafe {
            let sender = get_at::<usize>(self.sender_at);
            if self.on() && sender != 0 && has_turn(find(self.places, number)) {
                pass_on(&self.sender, self.places, sender, number, NONE);
            }
        }
    }
}

#[target_feature(enable = "cmpxchg16b")]
unsafe fn load(word: *mut u128) -> u128 {
    // SAFETY: caller guarantees 16-byte aligned readable/writable `Place::word`.
    unsafe { cmpxchg16b(word, 0, 0, SeqCst, SeqCst) }
}

#[inline]
const fn free_word(number: u32, state: u8) -> u128 {
    (number as u128) | ((state as u128) << 32) | ((NONE as u128) << 40)
}

fn free_all(places: &[Place]) {
    for (number, place) in (0u32..).zip(places) {
        // SAFETY: called at frame start before any worker accesses sender places.
        unsafe {
            place.word.get().write(free_word(number, if number == 0 { TURN } else { 0 }));
            place.first.get().write(0);
            place.last.get().write(0);
        }
    }
}

#[target_feature(enable = "cmpxchg16b")]
unsafe fn find(places: &[Place], number: u32) -> &Place {
    let place = &places[number as usize % places.len()];
    // SAFETY: `place.word` is valid aligned storage.
    while unsafe { load(place.word.get()) } as u32 != number {
        std::thread::yield_now();
    }
    place
}

#[target_feature(enable = "cmpxchg16b")]
unsafe fn pass_on(engine: &Sender, places: &[Place], sender: usize, mut number: u32, mut queue: u8) {
    // SAFETY: matches RAGE's exact sender layout and `cmpxchg16b` protocol.
    unsafe {
        let first_queue = ((sender + 0x8) as *const u8).read();
        let queues = ((sender + 0xC) as *const u32).read();
        let marks = ((sender + 0x10) as *const *mut u32).read();
        loop {
            let place = &places[number as usize % places.len()];
            let word = place.word.get();
            let mut seen = load(word);
            let mut sent = 0usize;
            loop {
                let state = (seen >> 32) as u8;
                let list = (seen >> 64) as usize;
                if state != 0 {
                    break;
                }
                if list != sent {
                    if queue == NONE {
                        queue = (engine.pick)(sender);
                    }
                    (engine.send)(sender, queue, 1, list, sent);
                    sent = list;
                }
                let turn = (seen & 0x00FF_0000_FFFF_FFFF) | (u128::from(queue) << 40) | (u128::from(TURN) << 32);
                let found = cmpxchg16b(word, seen, turn, SeqCst, SeqCst);
                if found == seen {
                    return;
                }
                seen = found;
            }
            let (state, list) = ((seen >> 32) as u8, (seen >> 64) as usize);
            let mut to = if queue == NONE { (seen >> 40) as u8 } else { queue };
            if list != sent {
                if to == NONE {
                    to = (engine.pick)(sender);
                }
                (engine.send)(sender, to, u8::from(state == DONE), list, sent);
            }
            if to != NONE {
                let on_it = marks.add(usize::from(to.wrapping_sub(first_queue)));
                let mut mark = place.first.get().read();
                while mark != 0 {
                    let queue_of = (mark + 0x30) as *mut u8;
                    if queue_of.read() == NONE {
                        queue_of.write(to);
                        on_it.write(on_it.read().wrapping_add(1));
                    }
                    mark = ((mark + 0x38) as *const usize).read();
                }
                if on_it.read() == 0 {
                    (engine.unused)(sender, to);
                }
            }
            place.first.get().write(0);
            let mut mark = place.last.get().read();
            while mark != 0 {
                let queue_of = (mark + 0x30) as *mut u8;
                let was = queue_of.read();
                let k = u32::from(was).wrapping_sub(u32::from(first_queue));
                if k < queues {
                    let on_it = marks.add(k as usize);
                    on_it.write(on_it.read().wrapping_sub(1));
                    if on_it.read() == 0 {
                        (engine.unused)(sender, was);
                    }
                }
                let next = ((mark + 0x40) as *const usize).read();
                queue_of.write(NONE);
                ((mark + 0x38) as *mut [usize; 2]).write([0; 2]);
                mark = next;
            }
            place.last.get().write(0);
            let free = free_word(number.wrapping_add(places.len() as u32), 0);
            loop {
                let found = cmpxchg16b(word, seen, free, SeqCst, SeqCst);
                if found == seen {
                    break;
                }
                seen = found;
            }
            number = number.wrapping_add(1);
            queue = NONE;
        }
    }
}

#[target_feature(enable = "cmpxchg16b")]
unsafe fn has_turn(place: &Place) -> bool {
    let word = place.word.get();
    // SAFETY: `place.word` is valid aligned storage.
    let mut seen = unsafe { load(word) };
    loop {
        if (seen >> 32) as u8 != 0 {
            return true;
        }
        let found = unsafe { cmpxchg16b(word, seen, seen | (u128::from(DONE_EMPTY) << 32), SeqCst, SeqCst) };
        if found == seen {
            return false;
        }
        seen = found;
    }
}

extern "system" fn place_of(_sender: usize, number: u32) -> usize {
    // SAFETY: CPU feature checked at install time.
    unsafe { find(&PLACES, number) }.word.get() as usize
}

extern "system" fn turn_passed(sender: usize, number: u32, queue: u8) {
    let b = BESIDE.get().expect("beside installed before call");
    // SAFETY: caller holds the turn for `number`.
    unsafe { pass_on(&b.sender, &PLACES, sender, number, queue) };
}

extern "system" fn frame_begins(_sender: usize) {
    free_all(&PLACES);
    let n = FRAME_LOG_COUNT.fetch_add(1, Relaxed) + 1;
    if n == 60 || n % 300 == 0 {
        log_stage0_summary();
    }
}

fn apply_runtime_gate(b: &Beside, hw_has_async_queue: Option<bool>) -> RuntimeAsyncGate {
    let gate = resolve_runtime_async_gate(hw_has_async_queue, b.may());
    match gate {
        RuntimeAsyncGate::DisablePermanently => {
            static SAID_DISABLED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !SAID_DISABLED.swap(true, Relaxed) {
                tracing::warn!(
                    "subrender_beside: disabling guest async compute lending on single-queue/pre-Turing/legacy GPU"
                );
            }
            // SAFETY: clears prepared-frame dispatch kinds and guest switch between frames.
            unsafe {
                put_at(b.kinds_at, 0u32);
                put_at(b.switch, 0u8);
            }
        }
        RuntimeAsyncGate::DeferUntilHostInit => {
            // SAFETY: fail-closed until D3D12 Host initializes; preserves guest switch so
            // modern multi-queue GPUs activate on the first post-init handover.
            unsafe {
                put_at(b.kinds_at, 0u32);
            }
        }
        RuntimeAsyncGate::Enable(kinds) => {
            // SAFETY: updates prepared-frame dispatch kinds only between frames.
            unsafe {
                put_at(b.kinds_at, kinds);
            }
        }
    }
    gate
}

fn handed_over(_: usize, _: usize) {
    if let Some(b) = BESIDE.get() {
        // Runtime hardware safety gate: `subrender::install` runs before D3D12 device
        // init resolves `queues::one_queue()` (auto-ON on Maxwell/Pascal/`!mesh`).
        // Activate `0x5C43` ONLY when `host_has_async_compute_queue() == Some(true)`
        // and permanently disable on `Some(false)` even if `LARP_GUEST_ASYNC_BESIDE=1`.
        let _ = apply_runtime_gate(b, runtime_async_queue_state());
    }
}

extern "system" fn structures_beside() -> u8 {
    let b = BESIDE.get().expect("beside installed before call");
    if runtime_async_queue_state() != Some(true) {
        return 0;
    }
    // SAFETY: both targets are zero-arg retail queries returning `bool` (`u8`).
    let [structures, rays] = [goes_to(b.base, &b.table.structures), b.base + b.table.rays]
        .map(|at| unsafe { std::mem::transmute::<usize, extern "system" fn() -> u8>(at) }());
    structures & rays
}

unsafe fn has_none(table: &subrender::Beside, block: usize) -> bool {
    // SAFETY: caller guarantees valid title TLS block.
    unsafe { get_at::<u8>(block + table.thread_flags) & table.records != 0 && get_at::<usize>(block + table.second) == 0 }
}

extern "system" fn general_beside() -> u8 {
    let b = BESIDE.get().expect("beside installed before call");
    if runtime_async_queue_state() != Some(true) {
        STAYED_GENERAL.fetch_add(1, Relaxed);
        BESIDE_KEPT_ON_GFX.fetch_add(1, Relaxed);
        return 0;
    }
    // SAFETY: target is zero-arg retail query `0x522_DD70`.
    let goes = unsafe { std::mem::transmute::<usize, extern "system" fn() -> u8>(goes_to(b.base, &b.table.general[0])) }();
    // SAFETY: reads TEB-hosted title TLS block pointer directly.
    let block = unsafe { larp_loader::current_title_tls_block() };
    if goes != 0 && block != 0 && unsafe { has_none(b.table, block) } {
        STAYED_GENERAL.fetch_add(1, Relaxed);
        BESIDE_KEPT_ON_GFX.fetch_add(1, Relaxed);
        return 0;
    }
    goes
}

extern "system" fn make(descriptor: usize) -> usize {
    let Some(b) = BESIDE.get() else {
        return 0;
    };
    if runtime_async_queue_state() == Some(false) {
        let _ = apply_runtime_gate(b, Some(false));
        return 0;
    }
    if b.asked.fetch_add(1, Relaxed) >= b.contexts {
        return 0;
    }
    // SAFETY: invokes retail context maker `0x591_89E0` before worker threads start.
    unsafe {
        let engines: extern "system" fn(usize) -> usize = std::mem::transmute(goes_to(b.base, &b.table.make));
        let second = engines(descriptor);
        if second == 0 {
            tracing::warn!("subrender_beside: secondary async context allocation failed; disabling guest async compute");
            put_at(b.switch, 0u8);
            return 0;
        }
        let first = get_at::<usize>(second + b.table.pair);
        if first != 0 {
            put_at(first + b.table.pair, 0usize);
        }
        put_at(second + b.table.pair, 0usize);
        let mut guard = b.free.lock().unwrap_or_else(PoisonError::into_inner);
        guard.push(second);
        b.free_count.store(guard.len() as u32, Release);
    }
    0
}

/// Installs the 256-slot `cmpxchg16b` sender ring and selective spare-context lending
/// hooks for `threads` recording workers.
///
/// # Safety
/// `base` is the mapped retail 1.0.2.1 image and no title worker threads run yet.
pub(crate) unsafe fn install(
    table: &'static subrender::Beside,
    base: usize,
    threads: usize,
    may: Vec<u32>,
) -> Result<u32, String> {
    let contexts = spare_contexts(table.contexts, threads);
    if contexts == 0 {
        return Err("no spare contexts remain for lending".into());
    }
    if may.is_empty() {
        return Err("empty dispatch kind schedule".into());
    }
    if !std::is_x86_feature_detected!("cmpxchg16b") {
        return Err("CPU lacks cmpxchg16b".into());
    }
    // SAFETY: retail sender helper RVAs verified against 1.0.2.1.
    let sender = unsafe {
        Sender {
            pick: std::mem::transmute::<usize, extern "system" fn(usize) -> u8>(base + table.pick),
            send: std::mem::transmute::<usize, extern "system" fn(usize, u8, u8, usize, usize)>(base + table.send),
            unused: std::mem::transmute::<usize, extern "system" fn(usize, u8)>(base + table.unused),
        }
    };
    let patch = |site: &Site, new: &[u8]| {
        // SAFETY: compares original retail bytes before patching.
        unsafe { larp_loader::patch(base + site.rva, site.old, new) }
            .map_err(|e| format!("at +{:#x}: {e}", site.rva))
    };
    let replace = |site: &Site, ours: usize| {
        let mut jump = vec![0xFF, 0x25, 0, 0, 0, 0];
        jump.extend((ours as u64).to_le_bytes());
        patch(site, &jump)
    };
    replace(&table.place, place_of as *const () as usize)?;
    replace(&table.pass_on, turn_passed as *const () as usize)?;
    replace(&table.frame_begins, frame_begins as *const () as usize)?;
    let general = table
        .general
        .iter()
        .map(|site| (site, general_beside as *const () as usize));
    for (site, ours) in [
        (&table.make, make as *const () as usize),
        (&table.structures, structures_beside as *const () as usize),
    ]
    .into_iter()
    .chain(general)
    {
        // SAFETY: verified 5-byte `call rel32` sites on retail 1.0.2.1.
        unsafe { larp_loader::call_site(base + site.rva, &site.bytes, ours) }
            .map_err(|e| format!("at +{:#x}: {e}", site.rva))?;
    }
    // SAFETY: verified 5-byte `call rel32` handover site on retail 1.0.2.1.
    unsafe { larp_loader::call_after(base + table.handed.rva, &table.handed.bytes, handed_over, 0) }
        .map_err(|e| format!("at +{:#x}: {e}", table.handed.rva))?;
    // `nop word [rax + rax]`: a recording thread without a permanent second context keeps going.
    patch(&table.without, &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00])?;

    let initial_may = may[0];
    let _ = BESIDE.set(Beside {
        table,
        base,
        switch: base + table.switch,
        kinds_at: base + table.kinds,
        sender_at: base + table.sender,
        sender,
        places: &PLACES,
        contexts,
        asked: AtomicU32::new(0),
        free: Mutex::default(),
        free_count: AtomicU32::new(0),
        passed_active: AtomicU32::new(0),
        return_epoch: AtomicU32::new(0),
        waiters: AtomicU32::new(0),
        may,
        turn: AtomicUsize::new(0),
    });
    BESIDE_RING_WIDENED.store(COUNT as u32, Release);
    tracing::info!(
        beside_ring_widened = COUNT,
        contexts,
        threads,
        kinds = format_args!("{initial_may:#x}"),
        "subrender_beside: installed 256-slot cmpxchg16b sender ring + {contexts}-context selective async lending (LARP_GUEST_ASYNC_BESIDE)"
    );
    Ok(contexts)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use super::*;

    thread_local! {
        static DID: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    fn did(what: String) {
        DID.with_borrow_mut(|d| d.push(what));
    }

    extern "system" fn pick(_: usize) -> u8 {
        did("pick".into());
        7
    }

    extern "system" fn send(_: usize, queue: u8, all: u8, list: usize, until: usize) {
        did(format!("send {list:#x}..{until:#x} on {queue}, all {all}"));
    }

    extern "system" fn unused(_: usize, queue: u8) {
        did(format!("unused {queue}"));
    }

    const FAKE: Sender = Sender { pick, send, unused };

    #[repr(C)]
    struct Fields {
        used: usize,
        first: u8,
        queues: u32,
        marks: *mut u32,
    }

    #[repr(C, align(16))]
    struct Mark {
        pad: [u8; 0x30],
        queue: u8,
        next_first: usize,
        next_last: usize,
    }

    fn places<const N: usize>() -> [Place; N] {
        let p = [const {
            Place {
                word: UnsafeCell::new(0),
                first: UnsafeCell::new(0),
                last: UnsafeCell::new(0),
            }
        }; N];
        free_all(&p);
        p
    }

    fn word(place: &Place) -> u128 {
        // SAFETY: test-owned `Place`.
        unsafe { place.word.get().read() }
    }

    fn retail_table() -> &'static subrender::Beside {
        // Retail 1.0.2.1 `SUBRENDER.beside` table (`crates/larp-game/src/hooks.rs`).
        &larp_game::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
            .unwrap()
            .subrender
            .unwrap()
            .beside
    }

    fn fake_beside(base: usize, contexts: Vec<usize>) -> &'static Beside {
        let table = retail_table();
        fn stays<T>(v: T) -> usize {
            std::ptr::from_ref(Box::leak(Box::new(v))) as usize
        }
        let sender = stays(Fields {
            used: 0,
            first: 6,
            queues: 4,
            marks: Box::leak(Box::new([0u32; 4])).as_mut_ptr(),
        });
        let n = contexts.len() as u32;
        Box::leak(Box::new(Beside {
            table,
            base,
            switch: stays(1u8),
            kinds_at: stays([table.good_kinds; 2]),
            sender_at: stays(sender),
            sender: FAKE,
            places: Box::leak(Box::new(places::<COUNT>())),
            contexts: n,
            asked: AtomicU32::new(0),
            free: Mutex::new(contexts),
            free_count: AtomicU32::new(n),
            passed_active: AtomicU32::new(0),
            return_epoch: AtomicU32::new(0),
            waiters: AtomicU32::new(0),
            may: vec![table.good_kinds, table.all_kinds],
            turn: AtomicUsize::new(0),
        }))
    }

    #[test]
    fn good_kinds_excludes_lighting_and_parses_env_syntax() {
        const ALL: u32 = 0xDE4F;
        const GOOD: u32 = 0x5C43;
        assert_eq!(GOOD, 0x40 | 0x1800 | 0x4000 | 0x2 | 0x1 | 0x400);
        assert_eq!(GOOD & (0x4 | 0x8 | 0x8000), 0);
        assert_eq!(asked("", ALL, GOOD), None);
        assert_eq!(asked("0", ALL, GOOD), None);
        assert_eq!(asked("off", ALL, GOOD), None);
        assert_eq!(asked("1", ALL, GOOD), Some(vec![GOOD]));
        assert_eq!(asked("on", ALL, GOOD), Some(vec![ALL]));
        assert_eq!(asked("0x40", ALL, GOOD), Some(vec![0x40]));
        assert_eq!(asked("on+00+5c43", ALL, GOOD), Some(vec![ALL, 0, GOOD]));
        assert_eq!(asked("4+xyz", ALL, GOOD), None);
        // Default zero-ExtraEnv run keeps `BESIDE` opt-in (`None`) so per-submit
        // RenderGraph batching (`rg_schedules ~6.8`, `dag_clears_skipped ~137/f`) is
        // never shattered across async compute handoffs.
        assert_eq!(requested_kinds_from(None, None, ALL, GOOD), None);
        // Explicit `1`/`good` activates `0x5C43` compute kinds ONLY (never lighting!),
        // still protected by the runtime `host_has_async_compute_queue()` guard.
        assert_eq!(requested_kinds_from(Some("1"), None, ALL, GOOD), Some(vec![GOOD]));
        assert_eq!(
            requested_kinds_from(Some("1"), None, ALL, GOOD).unwrap()[0] & (0x4 | 0x8 | 0x8000),
            0,
            "0x5C43 mask must exclude lighting kinds 0x4|0x8|0x8000"
        );
        // Global `LARP_ASYNC_COMPUTE=0`, `LARP_GUEST_ASYNC_BESIDE=0`, `LARP_ONE_QUEUE=1`,
        // and `LARP_COMPUTE_QUEUE=direct` safety kill-switches all disable lending cleanly.
        assert_eq!(requested_kinds_from(None, Some("0"), ALL, GOOD), None);
        assert_eq!(requested_kinds_from(Some("0"), None, ALL, GOOD), None);
        assert_eq!(requested_kinds_from(Some("off"), None, ALL, GOOD), None);
        assert_eq!(requested_kinds_from(Some("1"), Some("0"), ALL, GOOD), None);
        assert_eq!(requested_kinds_from(Some("1"), Some("off"), ALL, GOOD), None);
        assert_eq!(requested_kinds_with_queues(None, None, Some("1"), None, ALL, GOOD), None);
        assert_eq!(requested_kinds_with_queues(None, None, None, Some("direct"), ALL, GOOD), None);
        assert_eq!(requested_kinds_with_queues(Some("1"), None, Some("1"), None, ALL, GOOD), None);
        assert_eq!(requested_kinds_with_queues(Some("1"), None, None, Some("direct"), ALL, GOOD), None);
        assert_eq!(requested_kinds_with_queues(None, None, Some("0"), Some("compute"), ALL, GOOD), None);
        assert_eq!(requested_kinds_with_queues(Some("1"), None, Some("0"), Some("compute"), ALL, GOOD), Some(vec![GOOD]));
        assert_eq!(requested_kinds_from(Some("1"), Some("1"), ALL, GOOD), Some(vec![GOOD]));
        assert_eq!(requested_kinds_from(Some("good"), None, ALL, GOOD), Some(vec![GOOD]));
        assert_eq!(
            requested_kinds_from(Some("good"), None, ALL, GOOD)
                .unwrap()[0]
                & (0x4 | 0x8 | 0x8000),
            0,
            "lighting kinds 0x4|0x8|0x8000 must stay strictly on GRAPHICS"
        );
    }

    #[test]
    fn runtime_async_gate_enables_modern_multiqueue_and_disables_one_queue_or_legacy() {
        const GOOD: u32 = 0x5C43;
        assert_eq!(resolve_runtime_async_gate(Some(true), GOOD), RuntimeAsyncGate::Enable(GOOD));
        assert_eq!(
            resolve_runtime_async_gate(Some(false), GOOD),
            RuntimeAsyncGate::DisablePermanently
        );
        assert_eq!(
            resolve_runtime_async_gate(None, GOOD),
            RuntimeAsyncGate::DeferUntilHostInit
        );

        // Pre-init (`None`) fails closed on prepared kinds without permanently killing `switch`,
        // then modern multi-queue (`Some(true)`) activates `0x5C43` cleanly.
        let b_modern = fake_beside(0x1_4000_0000, vec![0x1001]);
        assert_eq!(apply_runtime_gate(b_modern, None), RuntimeAsyncGate::DeferUntilHostInit);
        assert_eq!(unsafe { get_at::<u32>(b_modern.kinds_at) }, 0);
        assert!(b_modern.on(), "pre-init defer must keep guest switch intact until Host init");
        assert_eq!(
            apply_runtime_gate(b_modern, Some(true)),
            RuntimeAsyncGate::Enable(GOOD)
        );
        assert_eq!(unsafe { get_at::<u32>(b_modern.kinds_at) }, GOOD);
        assert!(b_modern.on());

        // Single-queue / Maxwell / Pascal / `!mesh` (`Some(false)`) zeroes BOTH `kinds_at`
        // AND guest `switch` permanently (preventing `1d34440a` Pascal white lasers).
        let b_legacy = fake_beside(0x1_4000_0000, vec![0x1001]);
        assert_eq!(
            apply_runtime_gate(b_legacy, Some(false)),
            RuntimeAsyncGate::DisablePermanently
        );
        assert_eq!(unsafe { get_at::<u32>(b_legacy.kinds_at) }, 0);
        assert_eq!(unsafe { get_at::<u8>(b_legacy.switch) }, 0);
        assert!(!b_legacy.on());
    }

    #[test]
    fn spare_contexts_and_ring_order_reservation_prevent_starvation() {
        assert_eq!((5..=8).map(|t| spare_contexts(12, t)).collect::<Vec<_>>(), [5, 5, 4, 3]);
        assert_eq!(spare_contexts(12, 11), 0);

        // Non-async always runs even with 0 free contexts.
        assert!(can_run_with_state(false, false, 0, 3, 2));
        // Async blocked when 0 free.
        assert!(!can_run_with_state(true, true, 0, 3, 0));
        assert!(!can_run_with_state(true, false, 0, 3, 0));
        // Lowest-numbered async task may claim the last reserved context (`free == 1`).
        assert!(can_run_with_state(true, true, 1, 3, 2));
        // Out-of-order async task MUST NOT steal the last reserved context (`free == 1`).
        assert!(!can_run_with_state(true, false, 1, 3, 0));
        // Out-of-order async task allowed only when `free > 1` AND `passed + 1 < total`.
        assert!(can_run_with_state(true, false, 2, 3, 1));
        assert!(!can_run_with_state(true, false, 2, 3, 2));
    }

    #[test]
    fn layout_matches_engine_and_general_targets_are_consistent() {
        let t = retail_table();
        assert_eq!(std::mem::size_of::<Place>(), 32);
        assert_eq!((std::mem::offset_of!(Place, first), std::mem::offset_of!(Place, last)), (0x10, 0x18));
        assert_eq!(
            (std::mem::offset_of!(Fields, first), std::mem::offset_of!(Fields, queues), std::mem::offset_of!(Fields, marks)),
            (8, 12, 16)
        );
        assert_eq!(
            (std::mem::offset_of!(Mark, queue), std::mem::offset_of!(Mark, next_first), std::mem::offset_of!(Mark, next_last)),
            (0x30, 0x38, 0x40)
        );
        assert!(t.drawing.is_sorted() && t.uses.is_sorted_by_key(|u| u.0));
        assert!(t.uses.iter().all(|u| u.1 != 0 && t.drawing.binary_search(&u.0).is_err()));
        let unique_general: std::collections::BTreeSet<_> =
            t.general.iter().map(|site| goes_to(0x1000, site)).collect();
        assert_eq!(unique_general, [0x1000 + 0x522_DD70].into());
        assert_eq!(t.general.len(), 14);
        assert_eq!(t.drawing.len(), 59);
        assert_eq!(t.uses.len(), 12);
    }

    #[test]
    fn sender_ring_orders_out_of_order_jobs_and_tracks_marks() {
        DID.with_borrow_mut(Vec::clear);
        let p = places::<8>();
        let mut marks = [0u32; 4];
        let sender = Fields {
            used: 0,
            first: 6,
            queues: 4,
            marks: marks.as_mut_ptr(),
        };
        let at = std::ptr::from_ref(&sender) as usize;
        unsafe {
            p[2].word.get().write(word(&p[2]) | (u128::from(DONE) << 32) | (0xAAA0 << 64));
            assert!(!has_turn(&p[1]));
            assert_eq!((word(&p[1]) >> 32) as u8, DONE_EMPTY);
            p[3].word.get().write(word(&p[3]) | (0xBBB0 << 64));
            assert!(has_turn(&p[0]) && DID.with_borrow(Vec::is_empty));
            pass_on(&FAKE, &p, at, 0, NONE);
        }
        assert_eq!(
            DID.take(),
            [
                "pick",
                "send 0xaaa0..0x0 on 7, all 1",
                "unused 7",
                "pick",
                "send 0xbbb0..0x0 on 7, all 1",
            ]
        );
        for (k, number) in [(0, 8), (1, 9), (2, 10)] {
            assert_eq!(word(&p[k]), free_word(number, 0));
        }
        unsafe { pass_on(&FAKE, &p, at, 3, 7) };
        assert_eq!(DID.take(), ["unused 7"]);
        assert_eq!((word(&p[3]), (word(&p[4]) >> 32) as u8), (free_word(11, 0), TURN));

        // Marks spanning jobs stay on one queue until last job finishes.
        let mut m_second = Mark { pad: [0; 0x30], queue: NONE, next_first: 0, next_last: 0 };
        let mut m_first = Mark {
            pad: [0; 0x30],
            queue: NONE,
            next_first: std::ptr::from_mut(&mut m_second) as usize,
            next_last: 0,
        };
        let (a, b_ptr) = (std::ptr::from_mut(&mut m_first) as usize, std::ptr::from_mut(&mut m_second) as usize);
        unsafe {
            let p2 = places::<8>();
            p2[0].first.get().write(a);
            put_at(b_ptr + 0x40, a);
            pass_on(&FAKE, &p2, at, 0, 8);
            assert_eq!(sender.marks.cast::<[u32; 4]>().read(), [0, 0, 2, 0]);
            p2[1].last.get().write(b_ptr);
            pass_on(&FAKE, &p2, at, 1, NONE);
            assert_eq!(sender.marks.cast::<[u32; 4]>().read(), [0; 4]);
            assert_eq!([a, b_ptr].map(|m| get_at::<u8>(m + 0x30)), [NONE; 2]);
            assert_eq!(DID.take(), ["unused 8"]);
        }
    }

    #[test]
    fn needs_keeps_lighting_on_gfx_and_routes_proven_kinds_beside() {
        let b = fake_beside(0x1_4000_0000, vec![]);
        let needs = |job: usize| unsafe { b.needs([0usize, 0x1_4000_0000 + job].as_ptr() as usize) };
        // `0x4A_DB60` (drawing), `0x15B_4AA0` (lighting 0x820C — kept on gfx under 0x5C43!),
        // `0x93_CD10` (0x40 RT/BVH), `0x125_8AD0` (0x4600 water wind), `0x47_DF60` (0x2),
        // `0x130_4DD0` (0x400 ocean), unknown -> conservative true.
        assert_eq!(
            [0x4A_DB60, 0x15B_4AA0, 0x93_CD10, 0x125_8AD0, 0x47_DF60, 0x130_4DD0, 0x1234]
                .map(needs),
            [false, false, true, true, true, true, true]
        );
    }

    #[test]
    fn eight_workers_three_contexts_async_only_queue_completes_deadlock_free() {
        // Simulates 8 workers contending for 3 spare contexts over 60 async-only jobs.
        let b = fake_beside(0, vec![0x1001, 0x1002, 0x1003]);
        let completed = Arc::new(AtomicU32::new(0));
        let inflight = Arc::new(AtomicU32::new(0));
        let peak_inflight = Arc::new(AtomicU32::new(0));
        let next_job = Arc::new(AtomicU32::new(0));
        let done_flag = Arc::new(AtomicBool::new(false));
        let total_jobs = 60u32;

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&completed);
            let inf = Arc::clone(&inflight);
            let peak = Arc::clone(&peak_inflight);
            let nj = Arc::clone(&next_job);
            let df = Arc::clone(&done_flag);
            handles.push(std::thread::spawn(move || {
                loop {
                    let id = nj.load(Relaxed);
                    if id >= total_jobs {
                        df.store(true, Release);
                        break;
                    }
                    let lease = loop {
                        let cur = nj.load(Relaxed);
                        if cur >= total_jobs {
                            break None;
                        }
                        if let Some(l) = {
                            let mut guard = b.free.lock().unwrap_or_else(PoisonError::into_inner);
                            let free = guard.len() as u32;
                            let passed = b.passed_active.load(Relaxed);
                            let is_first = cur == id;
                            if can_run_with_state(true, is_first, free, b.contexts, passed) {
                                guard.pop().map(|ctx| {
                                    b.free_count.store(guard.len() as u32, Release);
                                    let mark_passed = !is_first;
                                    if mark_passed {
                                        b.passed_active.fetch_add(1, Relaxed);
                                    }
                                    Lease { ctx, passed: mark_passed, pool: b }
                                })
                            } else {
                                None
                            }
                        } {
                            break Some(l);
                        }
                        if b.free_count() == 0 {
                            let ep = b.return_epoch.load(Acquire);
                            b.waiters.fetch_add(1, SeqCst);
                            if b.free_count() == 0 {
                                unsafe {
                                    let _ = windows_sys::Win32::System::Threading::WaitOnAddress(
                                        (&raw const b.return_epoch).cast::<core::ffi::c_void>(),
                                        (&raw const ep).cast::<core::ffi::c_void>(),
                                        size_of::<u32>(),
                                        5,
                                    );
                                }
                            }
                            b.waiters.fetch_sub(1, Relaxed);
                        } else {
                            std::thread::yield_now();
                        }
                    };
                    let Some(l) = lease else { break };
                    if nj.fetch_add(1, AcqRel) >= total_jobs {
                        drop(l);
                        break;
                    }
                    let cur_inf = inf.fetch_add(1, AcqRel) + 1;
                    peak.fetch_max(cur_inf, Relaxed);
                    std::thread::sleep(Duration::from_micros(200));
                    inf.fetch_sub(1, AcqRel);
                    c.fetch_add(1, Relaxed);
                    drop(l);
                }
            }));
        }
        for h in handles {
            h.join().expect("worker exited cleanly without deadlock");
        }
        assert_eq!(completed.load(Relaxed), total_jobs);
        assert!(peak_inflight.load(Relaxed) <= 3, "must never lend more than 3 contexts");
        assert_eq!(b.free_count(), 3);
        assert_eq!(b.passed_active.load(Relaxed), 0);
    }
}
