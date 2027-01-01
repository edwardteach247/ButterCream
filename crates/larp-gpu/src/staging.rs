//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). An arena made by a thread that another
//! thread's arena overtook meanwhile is a spare. Idle spares go back
//! after the load ([`Staging::trim`]).
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::commit_pressure::CommitPressure;
use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;
/// Cache-line / Write-Combining-line alignment for fresh cuts of `>= 64 B`.
const CUT_ALIGN_WIDE: u64 = 64;
/// Compact alignment preserved for tiny fresh cuts (`< 64 B`).
const CUT_ALIGN_SMALL: u64 = 16;

const _: () = assert!(
    ARENA.is_multiple_of(CUT_ALIGN_WIDE)
        && ARENA_PIECE_MOST.is_multiple_of(CUT_ALIGN_WIDE)
        && ARENA_PIECE_MOST <= ARENA
        && CUT_ALIGN_WIDE.is_multiple_of(CUT_ALIGN_SMALL)
);

/// Alignment for a fresh arena cut of `len` bytes: `64 B` for `len >= 64` so
/// earlier tiny cuts cannot shift subsequent 64 B-aligned guest copies onto
/// `dst & 63 == 16/48` (which splits 50% of 32 B AVX2 loads in `safecopy`),
/// keeping `16 B` for `< 64` so small cuts pack without wasting WC space.
#[inline(always)]
const fn cut_align(len: u64) -> u64 {
    if len >= CUT_ALIGN_WIDE { CUT_ALIGN_WIDE } else { CUT_ALIGN_SMALL }
}

/// Computes `(offset, new_used)` for a fresh cut of `len` bytes inside an
/// arena at `used`, returning `None` if it does not fit within [`ARENA`].
/// When `round_end_16` is true (`cut` / `cut_with`), reserves
/// `len.max(1).next_multiple_of(16)` bytes so trailing tiny `< 64 B` cuts can
/// still pack into leftover bytes of a 64 B line; when false (`cut_ref_from`),
/// leaves `new_used == offset + len` so contiguous writes coalesce via
/// [`Staging::try_extend`].
#[inline(always)]
const fn arena_cut_span(used: u64, len: u64, round_end_16: bool) -> Option<(u64, u64)> {
    let mask = cut_align(len) - 1;
    let Some(bumped) = used.checked_add(mask) else {
        return None;
    };
    let at = bumped & !mask;
    let advance = if round_end_16 {
        let small_mask = CUT_ALIGN_SMALL - 1;
        let min_len = if len == 0 { 1 } else { len };
        let Some(p) = min_len.checked_add(small_mask) else {
            return None;
        };
        p & !small_mask
    } else {
        len
    };
    let Some(end) = at.checked_add(advance) else {
        return None;
    };
    if end <= ARENA { Some((at, end)) } else { None }
}
/// Baseline maximum number of idle spare arenas retained per [`Staging`] between
/// sweeps (`3 × 16 MiB = 48 MiB`). Under ample RAM/VRAM headroom, the recent
/// two-window high watermark ([`Most`], after `PengVIn` `7ae3cb1`, GPL-3.0-or-later)
/// may retain up to [`MAX_WATERMARK_IDLE_ARENAS`] spares (`128 MiB` per staging)
/// to absorb rapid burst/camera transitions without reallocating upload heaps,
/// dropping straight back to [`MAX_IDLE_ARENAS`] and [`IDLE_MS`] under pressure.
const MAX_IDLE_ARENAS: usize = 3;
const MAX_WATERMARK_IDLE_ARENAS: usize = 8;
/// Baseline / under-pressure idle retention (`15 s`).
const IDLE_MS: u64 = 15_000;
/// Adaptive retention tiers when system RAM, commit, and VRAM headroom are ample.
const KEEP_LOW_AMPLE_MS: u64 = 60_000;
const KEEP_MID_AMPLE_MS: u64 = 180_000;
const KEEP_HIGH_AMPLE_MS: u64 = 300_000;
const MAX_OVERRIDE_KEEP_S: u64 = 3_600;
/// Soft-LRU VM budgeter (`crate::memman`) retention windows and per-pool warm
/// idle headroom floor (`2 × 16 MiB = 32 MiB` idle spares per `Staging`, i.e.
/// `64 MiB` across `shadow` + `heapfeed`, plus `16 MiB` active `current` each)
/// so soft trims never cause immediate `create_heap` spikes on teleport.
const SOFT_BUDGET_KEEP_MS: u64 = 10_000;
const IDLE_EXCESS_KEEP_MS: u64 = 15_000;
const WARM_MIN_IDLE_ARENAS: usize = 2;

/// Lock-free cross-pool staging byte counters read by `crate::memman::budget_tick`.
static LIVE_ARENA_BYTES: AtomicU64 = AtomicU64::new(0);
static IDLE_ARENA_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_PINNED_BYTES: AtomicU64 = AtomicU64::new(0);
static BUDGET_RELEASED_BYTES: AtomicU64 = AtomicU64::new(0);

// Clean-room bounded in-flight staging backpressure guard (`WL2-C3` / `FN2-IO.2`).
// Tracks unique submitted upload buffers (`bp_id`) so multiple cuts inside one
// 16 MiB arena count as 1 buffer / 16 MiB, and always runs non-blocking
// `reap_completed` before waiting (outside any user lock) to prevent 16 GB host
// RAM commit spikes during high-speed `HighwayGlide` bursts.
const DEFAULT_BP_MAX_BUFFERS_LOW_RAM: usize = 64;
const DEFAULT_BP_MAX_BYTES_LOW_RAM: u64 = 128 << 20;
const BP_WAIT_MAX_MS: u64 = 250;

static NEXT_BP_ID: AtomicU64 = AtomicU64::new(1);
static STAGING_REAPED: AtomicU64 = AtomicU64::new(0);
static STAGING_BACKPRESSURE_WAITS: AtomicU64 = AtomicU64::new(0);
static BP_LAST_LOG: AtomicU64 = AtomicU64::new(0);
static BACKPRESSURE: std::sync::Mutex<BackpressureQueue> =
    std::sync::Mutex::new(BackpressureQueue::new());

/// Limits enforced by the clean-room staging backpressure guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BackpressureLimits {
    pub(crate) enabled: bool,
    pub(crate) max_buffers: usize,
    pub(crate) max_bytes: u64,
}

impl BackpressureLimits {
    const DISABLED: Self = Self {
        enabled: false,
        max_buffers: usize::MAX,
        max_bytes: u64::MAX,
    };
}

/// Computes RAM-tier-scaled backpressure caps (`<= 16 GiB` defaults to `64` buffers / `128 MiB`,
/// scaling smoothly for `>= 32 GiB` hosts; honors `LARP_STAGING_BACKPRESSURE=0` and `LARP_STAGING_MAX_MB`).
fn ram_tier_limits(
    total_ram_bytes: Option<u64>,
    max_mb_override: Option<u64>,
    enabled: bool,
) -> BackpressureLimits {
    if !enabled {
        return BackpressureLimits::DISABLED;
    }
    const GIB: u64 = 1 << 30;
    let (mut max_buffers, mut max_bytes) = match total_ram_bytes {
        Some(r) if r >= 32 * GIB => (192usize, 512u64 << 20),
        Some(r) if r >= 25 * GIB => (128, 384 << 20),
        Some(r) if r >= 17 * GIB => (96, 256 << 20),
        // `<= 16 GiB` or unknown host RAM: conservative low-RAM protection tier.
        _ => (DEFAULT_BP_MAX_BUFFERS_LOW_RAM, DEFAULT_BP_MAX_BYTES_LOW_RAM),
    };
    if let Some(mb) = max_mb_override {
        let clamped_mb = mb.clamp(16, 4096);
        max_bytes = clamped_mb << 20;
        // Scale buffer count proportionally (128 MiB -> 64 buffers).
        max_buffers = ((clamped_mb / 2) as usize).clamp(16, 512);
    }
    BackpressureLimits { enabled: true, max_buffers, max_bytes }
}

fn parse_bp_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn parse_bp_max_mb(raw: Option<&str>) -> Option<u64> {
    let text = raw.map(str::trim).filter(|s| !s.is_empty())?;
    match text.parse::<u64>() {
        Ok(mb) => Some(mb),
        Err(_) => {
            tracing::warn!(value = text, "LARP_STAGING_MAX_MB: expected integer MiB; using RAM-tier default");
            None
        }
    }
}

fn current_bp_limits() -> BackpressureLimits {
    static LIMITS: OnceLock<BackpressureLimits> = OnceLock::new();
    *LIMITS.get_or_init(|| {
        let enabled = parse_bp_enabled(std::env::var("LARP_STAGING_BACKPRESSURE").ok().as_deref());
        let max_mb = parse_bp_max_mb(std::env::var("LARP_STAGING_MAX_MB").ok().as_deref());
        let total_ram = crate::host::total_physical_ram();
        let limits = ram_tier_limits(total_ram, max_mb, enabled);
        tracing::info!(
            enabled = limits.enabled,
            max_buffers = limits.max_buffers,
            max_bytes_mib = if limits.enabled { limits.max_bytes >> 20 } else { 0 },
            total_ram_gib = total_ram.map_or(0, |b| b >> 30),
            "staging: clean-room backpressure limits (LARP_STAGING_BACKPRESSURE=0 disables, LARP_STAGING_MAX_MB overrides)"
        );
        limits
    })
}

#[derive(Clone, Copy, Debug)]
struct InFlightStaging {
    id: u64,
    bytes: u64,
    submission: u64,
}

/// Clean-room bounded queue tracking unique GPU-submitted staging buffers by fence value.
struct BackpressureQueue {
    entries: std::collections::VecDeque<InFlightStaging>,
    inflight_bytes: u64,
}

impl BackpressureQueue {
    const fn new() -> Self {
        Self { entries: std::collections::VecDeque::new(), inflight_bytes: 0 }
    }

    /// Non-blocking reap of all staging entries whose `submission <= finished`.
    fn reap_completed(&mut self, finished: u64) -> usize {
        let mut reaped = 0usize;
        while let Some(front) = self.entries.front() {
            if front.submission > finished {
                break;
            }
            let done = self.entries.pop_front().unwrap();
            self.inflight_bytes = self.inflight_bytes.saturating_sub(done.bytes);
            reaped += 1;
        }
        if reaped > 0 {
            STAGING_REAPED.fetch_add(reaped as u64, Relaxed);
        }
        reaped
    }

    /// Tracks or advances the GPU completion fence for unique buffer `id`.
    /// Entries remain ordered ascending by `submission` for `O(1)` head reaping.
    fn note_submitted(&mut self, id: u64, bytes: u64, submission: u64) {
        if let Some(pos) = self.entries.iter().position(|e| e.id == id) {
            let mut item = self.entries[pos];
            if submission <= item.submission {
                return;
            }
            self.entries.remove(pos);
            self.inflight_bytes = self.inflight_bytes.saturating_sub(item.bytes);
            item.bytes = bytes;
            item.submission = submission;
            self.insert_sorted(item);
            return;
        }
        self.insert_sorted(InFlightStaging { id, bytes, submission });
    }

    fn insert_sorted(&mut self, item: InFlightStaging) {
        let idx = self
            .entries
            .iter()
            .position(|e| e.submission > item.submission)
            .unwrap_or(self.entries.len());
        self.entries.insert(idx, item);
        self.inflight_bytes = self.inflight_bytes.saturating_add(item.bytes);
    }

    fn remove_id(&mut self, id: u64) {
        if let Some(pos) = self.entries.iter().position(|e| e.id == id) {
            let gone = self.entries.remove(pos).unwrap();
            self.inflight_bytes = self.inflight_bytes.saturating_sub(gone.bytes);
        }
    }

    /// Checks cap after always performing a non-blocking `reap_completed`.
    /// Returns `Ok(())` when allocation fits (or queue is empty so huge single
    /// uploads never livelock), else `Err(oldest_submission)` to wait on.
    fn try_reserve(&mut self, bytes: u64, finished: u64, limits: BackpressureLimits) -> Result<(), u64> {
        self.reap_completed(finished);
        if !limits.enabled || self.entries.is_empty() {
            return Ok(());
        }
        let next_bufs = self.entries.len() + 1;
        let next_bytes = self.inflight_bytes.saturating_add(bytes);
        if next_bufs <= limits.max_buffers && next_bytes <= limits.max_bytes {
            return Ok(());
        }
        Err(self.entries.front().map_or(finished, |e| e.submission))
    }
}

/// Enforces the clean-room staging cap OUTSIDE any user lock (`Want::make`).
/// Always attempts non-blocking `reap_completed` before yielding/waiting up to
/// [`BP_WAIT_MAX_MS`] so TDRs or unsent producers can never deadlock.
fn wait_for_backpressure_slot(bytes: u64) {
    let limits = current_bp_limits();
    if !limits.enabled {
        return;
    }
    let finished = crate::host::finished();
    let target = {
        let mut q = BACKPRESSURE.lock().unwrap_or_else(|e| e.into_inner());
        match q.try_reserve(bytes, finished, limits) {
            Ok(()) => {
                let reaped = STAGING_REAPED.load(Relaxed);
                let last = BP_LAST_LOG.load(Relaxed);
                if reaped > 0 && (last == 0 || reaped.saturating_sub(last) >= 64) {
                    if BP_LAST_LOG.compare_exchange(last, reaped, Relaxed, Relaxed).is_ok() {
                        tracing::info!(
                            staging_reaped = reaped,
                            staging_backpressure_waits = STAGING_BACKPRESSURE_WAITS.load(Relaxed),
                            inflight_buffers = q.entries.len(),
                            inflight_bytes_mib = q.inflight_bytes >> 20,
                            max_buffers = limits.max_buffers,
                            max_bytes_mib = limits.max_bytes >> 20,
                            "staging: backpressure reap progress"
                        );
                    }
                }
                return;
            }
            Err(oldest) => oldest,
        }
    };
    STAGING_BACKPRESSURE_WAITS.fetch_add(1, Relaxed);
    let start = std::time::Instant::now();
    loop {
        std::thread::yield_now();
        let now_fin = crate::host::finished();
        let mut q = BACKPRESSURE.lock().unwrap_or_else(|e| e.into_inner());
        if q.try_reserve(bytes, now_fin, limits).is_ok() {
            return;
        }
        if start.elapsed().as_millis() as u64 >= BP_WAIT_MAX_MS {
            tracing::warn!(
                target,
                finished = now_fin,
                inflight_buffers = q.entries.len(),
                inflight_bytes_mib = q.inflight_bytes >> 20,
                staging_reaped = STAGING_REAPED.load(Relaxed),
                staging_backpressure_waits = STAGING_BACKPRESSURE_WAITS.load(Relaxed),
                "staging: backpressure grace window elapsed; failing open to avoid stall"
            );
            return;
        }
        drop(q);
        std::thread::sleep(std::time::Duration::from_micros(250));
    }
}

/// Returns `(total_live_bytes, idle_reusable_arena_bytes)` across all active
/// [`Staging`] and [`PinnedStaging`] instances (lock-free relaxed snapshot).
#[inline]
pub(crate) fn pool_bytes() -> (u64, u64) {
    let live = LIVE_ARENA_BYTES.load(Relaxed).saturating_add(LIVE_PINNED_BYTES.load(Relaxed));
    (live, IDLE_ARENA_BYTES.load(Relaxed))
}

/// Takes cumulative arena bytes released under an active `memman` soft-LRU budget
/// hint since the previous call (used for per-pool `tracing::info!` reporting).
#[inline]
pub(crate) fn take_budget_released_bytes() -> u64 {
    BUDGET_RELEASED_BYTES.swap(0, Relaxed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrimPolicy {
    keep_ms: u64,
    allow_watermark: bool,
    /// Minimum number of newest reusable idle spares preserved even past `keep_ms`
    /// (`0` under OS/VRAM OOM pressure and ample tiers; `WARM_MIN_IDLE_ARENAS` under
    /// soft VM budget pressure to avoid post-trim `create_heap` spikes).
    min_idle: usize,
}

impl TrimPolicy {
    const PRESSURE: Self = Self { keep_ms: IDLE_MS, allow_watermark: false, min_idle: 0 };
}

/// Tightens an ample `TrimPolicy` when `crate::memman`'s soft-LRU VM budgeter
/// signals `IdleExcess` (`1`) or `Soft` (`2`), while preserving a warm headroom
/// floor and never overriding explicit `LARP_STAGING_KEEP_S` or OS/VRAM `PRESSURE`.
fn apply_budget_hint(base: TrimPolicy, hint: u8, has_override: bool) -> TrimPolicy {
    if has_override || base == TrimPolicy::PRESSURE {
        return base;
    }
    match hint {
        crate::memman::BUDGET_SOFT => TrimPolicy {
            keep_ms: base.keep_ms.min(SOFT_BUDGET_KEEP_MS),
            allow_watermark: false,
            min_idle: WARM_MIN_IDLE_ARENAS,
        },
        crate::memman::BUDGET_IDLE_EXCESS => TrimPolicy {
            keep_ms: base.keep_ms.min(IDLE_EXCESS_KEEP_MS),
            allow_watermark: false,
            min_idle: WARM_MIN_IDLE_ARENAS,
        },
        _ => base,
    }
}

fn parse_keep_override_s(raw: Option<&str>) -> Option<u64> {
    let text = raw.map(str::trim).filter(|s| !s.is_empty())?;
    match text.parse::<u64>() {
        Ok(secs) => Some(secs.min(MAX_OVERRIDE_KEEP_S)),
        Err(_) => {
            tracing::warn!(value = text, "LARP_STAGING_KEEP_S: expected seconds; using adaptive retention");
            None
        }
    }
}

/// Optional `LARP_STAGING_KEEP_S` override (seconds, clamped `0..=3600`) for ABBA profiling.
fn keep_override_s() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| parse_keep_override_s(std::env::var("LARP_STAGING_KEEP_S").ok().as_deref()))
}

/// Computes idle staging retention from an optional `LARP_STAGING_KEEP_S` override
/// and lock-free/cached system-RAM, commit, and `cardmem` VRAM headroom readings.
/// Returns `60–300 s` when headroom is ample, dropping back to `15 s` under pressure
/// or when physical RAM cannot be queried.
fn retention_policy_for(
    override_s: Option<u64>,
    avail_ram: Option<u64>,
    commit_pressure: CommitPressure,
    commit_headroom: Option<u64>,
    vram_figures: Option<(u64, u64, u64)>,
    non_local_tight: bool,
) -> TrimPolicy {
    if let Some(secs) = override_s {
        let keep_ms = secs.saturating_mul(1_000);
        return TrimPolicy {
            keep_ms,
            allow_watermark: keep_ms > IDLE_MS && commit_pressure != CommitPressure::Critical,
            min_idle: 0,
        };
    }
    const GIB: u64 = 1 << 30;
    let vram_pressure = vram_figures
        .is_some_and(|(used, target, reserve)| used.saturating_add(reserve.saturating_mul(2)) > target);
    let Some(ram) = avail_ram else {
        return TrimPolicy::PRESSURE;
    };
    if commit_pressure != CommitPressure::Normal || non_local_tight || vram_pressure || ram < 4 * GIB {
        return TrimPolicy::PRESSURE;
    }
    let vram_roomy = vram_figures
        .is_none_or(|(used, target, reserve)| used.saturating_add(reserve.saturating_mul(4)) <= target);
    let keep_ms = if ram >= 12 * GIB
        && vram_roomy
        && commit_headroom.is_none_or(|h| h >= 10 * GIB)
    {
        KEEP_HIGH_AMPLE_MS
    } else if ram >= 8 * GIB && commit_headroom.is_none_or(|h| h >= 6 * GIB) {
        KEEP_MID_AMPLE_MS
    } else {
        KEEP_LOW_AMPLE_MS
    };
    TrimPolicy { keep_ms, allow_watermark: true, min_idle: 0 }
}

fn current_trim_policy() -> (TrimPolicy, bool) {
    let commit_pressure = crate::commit_pressure::current();
    let override_s = keep_override_s();
    if override_s.is_some() {
        return (retention_policy_for(override_s, None, commit_pressure, None, None, false), false);
    }
    let commit_headroom = crate::commit_pressure::last_headroom_bytes();
    let avail_ram = crate::host::available_physical_ram();
    let vram = crate::cardmem::cached_figures()
        .filter(|f| f.budget != 0)
        .map(|f| (f.used, f.target(), f.reserve()));
    let non_local_tight = crate::cardmem::non_local_tight();
    let mut base = retention_policy_for(None, avail_ram, commit_pressure, commit_headroom, vram, non_local_tight);
    if crate::cardmem::low_vram() {
        // Keep `< 10 GiB` cards at `MAX_IDLE_ARENAS` (`3 × 16 MiB = 48 MiB` per
        // `Staging`) instead of expanding to `MAX_WATERMARK_IDLE_ARENAS` (`128 MiB`).
        base.allow_watermark = false;
    }
    let hint = crate::memman::budget_hint();
    let effective = apply_budget_hint(base, hint, false);
    let budget_guided = hint != crate::memman::BUDGET_CALM && effective != base;
    (effective, budget_guided)
}

/// Two-window sliding high-watermark of concurrently busy arenas (concept from
/// `PengVIn` `7ae3cb1`, GPL-3.0-or-later). `pending` captures bursts observed on
/// arena rollover between periodic `trim` calls without reading a clock on cuts.
#[derive(Default)]
struct Most {
    now: usize,
    before: usize,
    pending: usize,
    since: Option<u64>,
}

impl Most {
    const fn new() -> Self {
        Self { now: 0, before: 0, pending: 0, since: None }
    }

    #[inline]
    fn observe_busy(&mut self, busy: usize) {
        self.pending = self.pending.max(busy);
    }

    fn note(&mut self, busy: usize, at: u64, hold_ms: u64) {
        let peak = busy.max(std::mem::take(&mut self.pending));
        if hold_ms == 0 {
            self.now = 0;
            self.before = 0;
            self.since = Some(at);
            return;
        }
        let since = *self.since.get_or_insert(at);
        let passed = at.saturating_sub(since);
        if passed >= hold_ms {
            self.before = if passed >= hold_ms.saturating_mul(2) { 0 } else { self.now };
            self.now = 0;
            self.since = Some(at);
        }
        self.now = self.now.max(peak);
    }

    #[inline]
    fn held(&self) -> usize {
        self.now.max(self.before)
    }
}

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena<B = ID3D12Resource> {
    buffer: B,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    usage: Usage,
    /// Unique identifier for clean-room staging backpressure deduplication.
    bp_id: u64,
}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished
    }

    #[cfg(test)]
    fn expired(&mut self, finished: u64, now: u64, keep_ms: u64) -> bool {
        self.reusable(finished) && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= keep_ms
    }
}

/// A user's arenas.
pub(crate) struct Staging {
    // Keep indices stable while queued pieces still refer to them.
    arenas: Vec<Option<Arena>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// Recent peak concurrent busy arenas for adaptive retention (`Most`).
    most: Most,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
    /// Per-instance arena counts mirrored into `LIVE_ARENA_BYTES` / `IDLE_ARENA_BYTES`.
    tracked_live: u32,
    tracked_idle: u32,
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Drop for Staging {
    fn drop(&mut self) {
        self.sync_tracked(0, 0);
    }
}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, most: Most::new(), name, made, tracked_live: 0, tracked_idle: 0 }
    }

    #[inline]
    fn sync_tracked(&mut self, live: u32, idle: u32) {
        if live > self.tracked_live {
            LIVE_ARENA_BYTES.fetch_add(u64::from(live - self.tracked_live) * ARENA, Relaxed);
        } else if live < self.tracked_live {
            LIVE_ARENA_BYTES.fetch_sub(u64::from(self.tracked_live - live) * ARENA, Relaxed);
        }
        if idle > self.tracked_idle {
            IDLE_ARENA_BYTES.fetch_add(u64::from(idle - self.tracked_idle) * ARENA, Relaxed);
        } else if idle < self.tracked_idle {
            IDLE_ARENA_BYTES.fetch_sub(u64::from(self.tracked_idle - idle) * ARENA, Relaxed);
        }
        self.tracked_live = live;
        self.tracked_idle = idle;
    }

    #[inline]
    fn note_arena_added(&mut self) {
        self.tracked_live += 1;
        LIVE_ARENA_BYTES.fetch_add(ARENA, Relaxed);
    }

    #[inline]
    fn note_idle_reused(&mut self, was_idle: bool) {
        if was_idle && self.tracked_idle > 0 {
            self.tracked_idle -= 1;
            IDLE_ARENA_BYTES.fetch_sub(ARENA, Relaxed);
        }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let mut switched_finished = None;
        if !self.has_room(len) {
            let finished = crate::host::finished();
            // W15C-1 (`94-vi-engine 765e310`): prefer a best-fit unfinished arena
            // tail (writes stay strictly in `[used..ARENA)` never read by prior GPU
            // commands) before claiming a reusable arena or allocating a new 16 MiB slab.
            let tail_fit = self
                .arenas
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| {
                    let a = slot.as_ref()?;
                    if a.usage.reusable(finished) {
                        return None;
                    }
                    let (_, end) = arena_cut_span(a.used, len, true)?;
                    Some((ARENA - end, i))
                })
                .min_by_key(|&(rem, i)| (rem, i))
                .map(|(_, i)| i);
            let free = tail_fit.or_else(|| {
                self.arenas
                    .iter()
                    .position(|a| a.as_ref().is_some_and(|a| a.usage.reusable(finished)))
            });
            let Some(i) = free else {
                return Err(want(false));
            };
            let a = self.arenas[i].as_mut().unwrap();
            if tail_fit.is_none() {
                let was_idle = a.usage.idle_since.is_some();
                a.used = 0;
                self.note_idle_reused(was_idle);
            }
            self.current = Some(i);
            switched_finished = Some(finished);
        }
        let out = self.cut_current(len);
        if let Some(finished) = switched_finished {
            self.most.observe_busy(count_busy(&self.arenas, self.current, finished));
        }
        Ok(out)
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        let arena = Some(Arena {
            buffer: made.buffer,
            data: made.data,
            used: 0,
            usage: Usage::default(),
            bp_id: NEXT_BP_ID.fetch_add(1, Relaxed),
        });
        let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
        if i == self.arenas.len() {
            self.arenas.push(arena);
        } else {
            self.arenas[i] = arena;
        }
        self.note_arena_added();
        if !self.has_room(len) {
            self.current = Some(i);
        }
        let out = self.cut_current(len);
        self.most.observe_busy(count_busy(&self.arenas, self.current, crate::host::finished()));
        Ok(out)
    }

    /// Checks [`Staging::cut`] first under the lock; only consumes `made` via
    /// [`Staging::cut_with`] if no existing arena has room. Any unused `made`
    /// remains in `*made` so the caller drops it after releasing the lock.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        let want = match self.cut(len) {
            Ok(piece) => return Ok(piece),
            Err(want) => want,
        };
        let Some(m) = made.take() else {
            return Err(want);
        };
        match self.cut_with(len, m) {
            Ok(piece) => Ok(piece),
            Err(m) => {
                *made = Some(m);
                Err(want)
            }
        }
    }

    /// Records an additional queued send sharing the same cut piece of `arena`,
    /// keeping `usage.waiting` balanced when [`Staging::taken`] runs once per send.
    pub(crate) fn shared(&mut self, arena: Option<usize>) {
        if let Some(i) = arena {
            self.arenas[i].as_mut().unwrap().usage.waiting += 1;
        }
    }

    /// Returns the underlying upload buffer of `arena` without cloning COM refcounts.
    #[inline]
    pub(crate) fn arena_buffer(&self, arena: usize) -> Option<&ID3D12Resource> {
        self.arenas.get(arena)?.as_ref().map(|a| &a.buffer)
    }

    /// Returns a writable pointer to `offset` inside `arena`'s persistent mapping.
    #[inline]
    pub(crate) fn arena_data(&self, arena: usize, offset: u64) -> Option<*mut u8> {
        let a = self.arenas.get(arena)?.as_ref()?;
        // SAFETY: caller ensures `offset` lies within this arena's `ARENA` mapping.
        Some(unsafe { a.data.add(offset as usize) })
    }

    /// Extends the tail piece of the current arena contiguously in place when
    /// `a.used == expected_end` and `extra` fits, avoiding a new `Queued` entry,
    /// `waiting` count increment, COM clone, and separate `CopyBufferRegion`.
    #[inline]
    pub(crate) fn try_extend(&mut self, arena: usize, expected_end: u64, extra: u64) -> Option<*mut u8> {
        if self.current != Some(arena) {
            return None;
        }
        let a = self.arenas.get_mut(arena)?.as_mut()?;
        if a.used != expected_end || a.used.checked_add(extra).is_none_or(|end| end > ARENA) {
            return None;
        }
        a.used += extra;
        a.usage.idle_since = None;
        // SAFETY: `expected_end + extra <= ARENA`.
        Some(unsafe { a.data.add(expected_end as usize) })
    }

    /// Like [`Staging::cut_from`], but avoids cloning `ID3D12Resource` on arena
    /// cuts (returns `own_buffer: None` for arena slices; `Some(buffer)` only
    /// for rare `> ARENA_PIECE_MOST` dedicated buffers) and leaves `a.used` at
    /// `offset + len` (starting each fresh cut 64-byte aligned for `len >= 64`
    /// and 16-byte aligned for `len < 64`) so contiguous follow-up writes can
    /// coalesce via [`Staging::try_extend`].
    pub(crate) fn cut_ref_from(
        &mut self,
        len: u64,
        made: &mut Option<Made>,
    ) -> Result<(Option<ID3D12Resource>, u64, *mut u8, Option<usize>), Want> {
        let (name, made_cb) = (self.name, self.made);
        let want = |own| Want { len, own, name, made: made_cb };
        if len > ARENA_PIECE_MOST {
            return match made.take() {
                Some(m) if m.own && m.len >= len => Ok((Some(m.buffer), 0, m.data, None)),
                Some(m) => {
                    *made = Some(m);
                    Err(want(true))
                }
                None => Err(want(true)),
            };
        }
        let has_room_aligned = |s: &Self| {
            s.current.is_some_and(|i| arena_cut_span(s.arenas[i].as_ref().unwrap().used, len, false).is_some())
        };
        let mut switched_finished = None;
        if !has_room_aligned(self) {
            let finished = crate::host::finished();
            let tail_fit = self
                .arenas
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| {
                    let a = slot.as_ref()?;
                    if a.usage.reusable(finished) {
                        return None;
                    }
                    let (_, end) = arena_cut_span(a.used, len, false)?;
                    Some((ARENA - end, i))
                })
                .min_by_key(|&(rem, i)| (rem, i))
                .map(|(_, i)| i);
            let free = tail_fit.or_else(|| {
                self.arenas
                    .iter()
                    .position(|a| a.as_ref().is_some_and(|a| a.usage.reusable(finished)))
            });
            if let Some(i) = free {
                let a = self.arenas[i].as_mut().unwrap();
                if tail_fit.is_none() {
                    let was_idle = a.usage.idle_since.is_some();
                    a.used = 0;
                    self.note_idle_reused(was_idle);
                }
                self.current = Some(i);
            } else {
                let Some(m) = made.take() else {
                    return Err(want(false));
                };
                if m.own {
                    *made = Some(m);
                    return Err(want(false));
                }
                let arena = Some(Arena {
                    buffer: m.buffer,
                    data: m.data,
                    used: 0,
                    usage: Usage::default(),
                    bp_id: NEXT_BP_ID.fetch_add(1, Relaxed),
                });
                let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
                if i == self.arenas.len() {
                    self.arenas.push(arena);
                } else {
                    self.arenas[i] = arena;
                }
                self.note_arena_added();
                self.current = Some(i);
            }
            switched_finished = Some(finished);
        }
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let (at, end) = arena_cut_span(a.used, len, false).expect("current arena has room for cut");
        a.used = end;
        a.usage.waiting += 1;
        a.usage.idle_since = None;
        // SAFETY: `at + len <= ARENA`.
        let ptr = unsafe { a.data.add(at as usize) };
        if let Some(finished) = switched_finished {
            self.most.observe_busy(count_busy(&self.arenas, self.current, finished));
        }
        Ok((None, at, ptr, Some(i)))
    }

    fn has_room(&self, len: u64) -> bool {
        self.current.is_some_and(|i| arena_cut_span(self.arenas[i].as_ref().unwrap().used, len, true).is_some())
    }

    /// A piece of `len` bytes (64-byte aligned for `len >= 64`, 16-byte aligned
    /// for `< 64`) from the current arena, which has room for it.
    fn cut_current(&mut self, len: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let (at, end) = arena_cut_span(a.used, len, true).expect("current arena has room for cut");
        a.used = end;
        a.usage.waiting += 1;
        a.usage.idle_since = None;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        self.taken_many(arena, number, 1);
    }

    /// Records `pieces` cuts from `arena` in submission `number` with one
    /// backpressure-queue update (`W37-B03`, `02-larpcity c4860202a` `#1670`).
    /// Passing `pieces == 0` leaves the arena untouched.
    pub(crate) fn taken_many(&mut self, arena: Option<usize>, number: u64, pieces: u32) {
        if let Some((bp_id, sent_in)) = apply_taken_many(&mut self.arenas, arena, number, pieces)
            && bp_id != 0
        {
            let mut q = BACKPRESSURE.lock().unwrap_or_else(|e| e.into_inner());
            q.reap_completed(crate::host::finished());
            q.note_submitted(bp_id, ARENA, sent_in);
        }
    }

    /// Takes spare arenas beyond the pressure-adjusted retention cap or unused
    /// for the active retention window (`60–300 s` when headroom is ample, `15 s`
    /// under pressure, or `LARP_STAGING_KEEP_S` override). Keeps the current arena
    /// ready for the next cut and leaves all hot-path `cut()` calls free of
    /// deallocation. The caller drops the returned buffers outside its lock.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let (policy, budget_guided) = current_trim_policy();
        let (released, live, idle) =
            trim_idle_arenas_with_policy_counted(&mut self.arenas, self.current, finished, now, &mut self.most, policy);
        self.sync_tracked(live as u32, idle as u32);
        if budget_guided && !released.is_empty() {
            BUDGET_RELEASED_BYTES.fetch_add((released.len() as u64) * ARENA, Relaxed);
        }
        released
    }

    #[cfg(test)]
    fn trim_with_policy(&mut self, finished: u64, now: u64, policy: TrimPolicy) -> Vec<ID3D12Resource> {
        trim_idle_arenas_with_policy(&mut self.arenas, self.current, finished, now, &mut self.most, policy)
    }
}

fn count_busy<B>(arenas: &[Option<Arena<B>>], current: Option<usize>, finished: u64) -> usize {
    arenas
        .iter()
        .enumerate()
        .filter(|(i, slot)| {
            slot.as_ref().is_some_and(|a| Some(*i) == current || !a.usage.reusable(finished))
        })
        .count()
}

#[cfg(test)]
fn trim_idle_arenas<B>(
    arenas: &mut Vec<Option<Arena<B>>>,
    current: Option<usize>,
    finished: u64,
    now: u64,
) -> Vec<B> {
    let mut most = Most::new();
    trim_idle_arenas_with_policy(arenas, current, finished, now, &mut most, TrimPolicy::PRESSURE)
}

#[cfg(test)]
fn trim_idle_arenas_with_policy<B>(
    arenas: &mut Vec<Option<Arena<B>>>,
    current: Option<usize>,
    finished: u64,
    now: u64,
    most: &mut Most,
    policy: TrimPolicy,
) -> Vec<B> {
    trim_idle_arenas_with_policy_counted(arenas, current, finished, now, most, policy).0
}

fn trim_idle_arenas_with_policy_counted<B>(
    arenas: &mut Vec<Option<Arena<B>>>,
    current: Option<usize>,
    finished: u64,
    now: u64,
    most: &mut Most,
    policy: TrimPolicy,
) -> (Vec<B>, usize, usize) {
    let busy = count_busy(arenas, current, finished);
    most.note(busy, now, policy.keep_ms);
    let max_idle = if policy.allow_watermark {
        most.held()
            .saturating_sub(busy)
            .max(MAX_IDLE_ARENAS)
            .min(MAX_WATERMARK_IDLE_ARENAS)
    } else {
        MAX_IDLE_ARENAS
    }
    .max(policy.min_idle);
    // Collect reusable non-current arenas and sort oldest-idle-first (soft-LRU)
    // using a stack buffer on the common `<= 32` arena path (zero heap allocs).
    const INLINE_CAP: usize = 32;
    let mut inline = [(0u64, 0u64, 0usize); INLINE_CAP];
    let mut inline_len = 0usize;
    let mut overflow: Vec<(u64, u64, usize)> = Vec::new();
    let mut live_total = 0usize;
    for (i, slot) in arenas.iter_mut().enumerate() {
        let Some(arena) = slot.as_mut() else {
            continue;
        };
        live_total += 1;
        if Some(i) == current || !arena.usage.reusable(finished) {
            continue;
        }
        let idle_since = *arena.usage.idle_since.get_or_insert(now);
        let entry = (idle_since, arena.usage.sent_in, i);
        if overflow.is_empty() && inline_len < INLINE_CAP {
            inline[inline_len] = entry;
            inline_len += 1;
        } else {
            if overflow.is_empty() {
                overflow.reserve(inline_len + 8);
                overflow.extend_from_slice(&inline[..inline_len]);
            }
            overflow.push(entry);
        }
    }
    let cands: &mut [(u64, u64, usize)] = if overflow.is_empty() {
        &mut inline[..inline_len]
    } else {
        &mut overflow
    };
    if cands.len() > 1 {
        cands.sort_unstable();
    }
    let mut remaining_idle = cands.len();
    let mut released = Vec::new();
    for &(idle_since, _, i) in cands.iter() {
        if remaining_idle <= policy.min_idle {
            break;
        }
        let expired = now.saturating_sub(idle_since) >= policy.keep_ms;
        if expired || remaining_idle > max_idle {
            let evicted = arenas[i].take().unwrap();
            if evicted.bp_id != 0 {
                BACKPRESSURE.lock().unwrap_or_else(|e| e.into_inner()).remove_id(evicted.bp_id);
            }
            released.push(evicted.buffer);
            remaining_idle -= 1;
            live_total -= 1;
        } else {
            // Candidates are sorted ascending by `idle_since`: once one is fresh
            // and we are at/below `max_idle`, every remaining candidate is newer.
            break;
        }
    }
    while arenas.last().is_some_and(Option::is_none) {
        arenas.pop();
    }
    if arenas.is_empty() && arenas.capacity() > MAX_IDLE_ARENAS {
        arenas.shrink_to_fit();
    }
    (released, live_total, remaining_idle)
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

/// While set, the host has no upload memory for new upload buffers.
/// (Set only in an isolated test.)
#[cfg(test)]
pub(crate) static NONE_LEFT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        #[cfg(test)]
        if NONE_LEFT.load(Relaxed) {
            return None;
        }
        let host = host()?;
        let bytes = if self.own { self.len } else { ARENA };
        // Clean-room bounded backpressure check executed OUTSIDE any user lock.
        wait_for_backpressure_slot(bytes);
        let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bytes)?;
        debug_assert!(
            data.is_null() || (data as usize).is_multiple_of(CUT_ALIGN_WIDE as usize),
            "D3D12 upload buffer base {data:p} must be at least 64-byte aligned"
        );
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        } else {
            // Track dedicated `own` buffers until the next GPU submission completes.
            let id = NEXT_BP_ID.fetch_add(1, Relaxed);
            let target = crate::host::finished().saturating_add(1);
            BACKPRESSURE.lock().unwrap_or_else(|e| e.into_inner()).note_submitted(id, bytes, target);
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}

/// Pure fence-tracked circular ring core for persistent pinned upload arenas
/// (`02-larpcity #6796`). Tracks per-cut tickets in allocation order so out-of-order
/// multi-threaded producers can never mark a still-writing cut as retired early,
/// while retired prefixes recycle continuously without waiting for the entire arena.
pub(crate) struct RingCore {
    cap: u64,
    /// Next write byte offset (`0..cap`).
    write: u64,
    /// Oldest live byte offset still readable by in-flight GPU work (`0..cap`).
    read: u64,
    /// Number of bytes currently pinned (either unsent or in-flight on GPU).
    used: u64,
    /// Next monotonic cut ticket.
    next_ticket: u64,
    /// `(ticket, pinned_bytes, sent_submission)` in strict allocation order;
    /// `sent_submission == u64::MAX` while the cut is still being filled or queued.
    in_flight: std::collections::VecDeque<(u64, u64, u64)>,
}

impl RingCore {
    pub(crate) const fn new(cap: u64) -> Self {
        Self {
            cap,
            write: 0,
            read: 0,
            used: 0,
            next_ticket: 1,
            in_flight: std::collections::VecDeque::new(),
        }
    }

    /// Reclaims every front cut whose `sent_submission <= finished`.
    pub(crate) fn reclaim(&mut self, finished: u64) {
        while let Some(&(_, bytes, sub)) = self.in_flight.front() {
            if sub > finished {
                break;
            }
            self.in_flight.pop_front();
            self.read = (self.read + bytes) % self.cap;
            self.used = self.used.saturating_sub(bytes);
        }
        if self.used == 0 {
            self.read = 0;
            self.write = 0;
        }
    }

    /// Allocates a contiguous `len`-byte slice aligned to `align` (power of two).
    /// Returns `Some((offset, ticket))` inside `[0, cap)`, or `None` if full.
    pub(crate) fn alloc(&mut self, len: u64, align: u64) -> Option<(u64, u64)> {
        let len = len.max(1);
        let align = align.max(1);
        debug_assert!(align.is_power_of_two());
        let mask = align - 1;
        let aligned = (self.write + mask) & !mask;
        let pad_before = aligned - self.write;
        if aligned.saturating_add(len) <= self.cap {
            let need = pad_before + len;
            if self.used.saturating_add(need) <= self.cap {
                self.write = aligned + len;
                if self.write == self.cap {
                    self.write = 0;
                }
                self.used += need;
                let ticket = self.next_ticket;
                self.next_ticket = self.next_ticket.wrapping_add(1).max(1);
                self.in_flight.push_back((ticket, need, u64::MAX));
                return Some((aligned, ticket));
            }
            return None;
        }
        // Wrap to offset 0, accounting for the skipped tail bytes as padding.
        let tail_pad = self.cap - self.write;
        let need = tail_pad.saturating_add(len);
        if len <= self.cap && self.used.saturating_add(need) <= self.cap {
            self.write = if len == self.cap { 0 } else { len };
            self.used += need;
            let ticket = self.next_ticket;
            self.next_ticket = self.next_ticket.wrapping_add(1).max(1);
            self.in_flight.push_back((ticket, need, u64::MAX));
            return Some((0, ticket));
        }
        None
    }

    /// Marks `ticket` as sent in `submission` (`0` = cancelled/immediately reclaimable).
    pub(crate) fn mark_ticket(&mut self, ticket: u64, submission: u64) {
        if let Ok(idx) = self.in_flight.binary_search_by_key(&ticket, |&(t, ..)| t) {
            self.in_flight[idx].2 = submission;
        }
    }
}

/// Persistent fence-tracked upload ring buffer (`02-larpcity #6796`).
pub(crate) struct PinnedStaging {
    buffer: Option<(ID3D12Resource, *mut u8)>,
    ring: RingCore,
    name: &'static str,
    tracked_bytes: u64,
    idle_since: Option<u64>,
}

// SAFETY: guarded by caller's mutex; D3D12 upload resource is free-threaded.
unsafe impl Send for PinnedStaging {}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        if self.tracked_bytes != 0 {
            LIVE_PINNED_BYTES.fetch_sub(self.tracked_bytes, Relaxed);
            self.tracked_bytes = 0;
        }
    }
}

impl PinnedStaging {
    pub(crate) const fn new(cap: u64, name: &'static str) -> Self {
        Self { buffer: None, ring: RingCore::new(cap), name, tracked_bytes: 0, idle_since: None }
    }

    /// Attempts to cut `len` bytes (at least `align`-aligned, and 64-byte aligned
    /// for `len >= 64` to match [`Staging`]) from the persistent ring,
    /// lazily creating the backing upload buffer once. Returns `None` if `len`
    /// exceeds half the ring capacity or the ring is momentarily full.
    ///
    /// Tickets returned by `try_cut_raii` are NEVER reclaimed on graphics
    /// `host::finished()` — they remain pinned until explicitly released via
    /// [`Self::release_ticket`] / [`Self::release_range`] (typically from an RAII
    /// guard dropped strictly after the owning copy queue's fence completes!).
    pub(crate) fn try_cut_raii(&mut self, len: u64, align: u64) -> Option<(ID3D12Resource, u64, *mut u8, u64)> {
        if len > self.ring.cap / 2 {
            return None;
        }
        if self.buffer.is_none() {
            #[cfg(test)]
            if NONE_LEFT.load(Relaxed) {
                return None;
            }
            let host = host()?;
            let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, self.ring.cap)?;
            let label = self.name;
            crate::host::name(&buffer, || label.into());
            self.buffer = Some((buffer, data));
            self.tracked_bytes = self.ring.cap;
            LIVE_PINNED_BYTES.fetch_add(self.ring.cap, Relaxed);
        }
        self.idle_since = None;
        self.ring.reclaim(0);
        let eff_align = align.max(cut_align(len));
        let (off, ticket) = self.ring.alloc(len, eff_align)?;
        let (buf, base) = self.buffer.as_ref()?;
        // SAFETY: `off + len <= self.ring.cap`.
        Some((buf.clone(), off, unsafe { base.add(off as usize) }, ticket))
    }

    /// Marks `ticket` as released (`0`) and reclaims any completed head slices.
    pub(crate) fn release_ticket(&mut self, ticket: u64) {
        self.ring.mark_ticket(ticket, 0);
        self.ring.reclaim(0);
    }

    /// Marks inclusive range `[first, last]` of tickets as released (`0`) and reclaims head slices.
    pub(crate) fn release_range(&mut self, first: u64, last: u64) {
        for t in first..=last {
            self.ring.mark_ticket(t, 0);
        }
        self.ring.reclaim(0);
    }

    /// Batch-marks a slice of tickets as released (`0`) and reclaims head slices.
    pub(crate) fn release_tickets(&mut self, tickets: &[u64]) {
        for &t in tickets {
            self.ring.mark_ticket(t, 0);
        }
        self.ring.reclaim(0);
    }

    /// Releases the lazily created backing ring buffer when every slice has been
    /// retired (`ring.used == 0`) for at least `keep_ms`. Caller drops the returned
    /// resource outside its lock.
    #[allow(dead_code)]
    pub(crate) fn trim_if_idle(&mut self, now_ms: u64, keep_ms: u64) -> Option<ID3D12Resource> {
        if self.buffer.is_none() || self.ring.used != 0 {
            self.idle_since = None;
            return None;
        }
        let since = *self.idle_since.get_or_insert(now_ms);
        if now_ms.saturating_sub(since) < keep_ms {
            return None;
        }
        self.idle_since = None;
        if self.tracked_bytes != 0 {
            LIVE_PINNED_BYTES.fetch_sub(self.tracked_bytes, Relaxed);
            self.tracked_bytes = 0;
        }
        self.buffer.take().map(|(buf, _)| buf)
    }
}

/// Pure accounting step shared by [`Staging::taken_many`] and unit tests.
fn apply_taken_many<B>(
    arenas: &mut [Option<Arena<B>>],
    arena: Option<usize>,
    number: u64,
    pieces: u32,
) -> Option<(u64, u64)> {
    if pieces == 0 {
        return None;
    }
    let i = arena?;
    let a = arenas.get_mut(i)?.as_mut()?;
    a.usage.waiting = a.usage.waiting.saturating_sub(pieces);
    a.usage.sent_in = a.usage.sent_in.max(number);
    Some((a.bp_id, a.usage.sent_in))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_core_wraps_and_reclaims_by_fence() {
        let mut r = RingCore::new(1024);
        let (off1, t1) = r.alloc(400, 16).unwrap();
        assert_eq!(off1, 0);
        let (off2, t2) = r.alloc(400, 16).unwrap();
        assert_eq!(off2, 400);
        // Mark t2 sent before t1 (out-of-order producers): t1 still pins head!
        r.mark_ticket(t2, 1);
        r.reclaim(1);
        assert_eq!(r.alloc(400, 16), None);
        // Once t1 is sent in submission 1 and reclaimed, both reclaim and wrap to 0.
        r.mark_ticket(t1, 1);
        r.reclaim(1);
        let (off3, t3) = r.alloc(400, 16).unwrap();
        assert_eq!(off3, 0);
        r.mark_ticket(t3, 3);
        r.reclaim(3);
        assert_eq!(r.used, 0);
        assert_eq!(r.write, 0);
        assert_eq!(r.read, 0);
    }

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut usage = Usage { waiting: 1, sent_in: 12, idle_since: None };
        assert!(!usage.expired(12, 0, IDLE_MS));
        assert!(!usage.expired(12, IDLE_MS, IDLE_MS));
        usage.waiting = 0;
        usage.sent_in = 14;
        assert!(!usage.expired(13, 2 * IDLE_MS, IDLE_MS));
        let idle_since = 3 * IDLE_MS;
        assert!(!usage.expired(14, idle_since, IDLE_MS));
        assert!(!usage.expired(14, idle_since + IDLE_MS - 1, IDLE_MS));
        assert!(usage.expired(14, idle_since + IDLE_MS, IDLE_MS));
    }

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut staging = Staging::new("test upload", |_, _| {});
        let make = || Want { len: ARENA_PIECE_MOST, own: false, name: "test upload", made: |_, _| {} }.make().unwrap();
        let first = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        for _ in 1..ARENA / ARENA_PIECE_MOST {
            let piece = staging.cut(ARENA_PIECE_MOST).ok().unwrap();
            staging.taken(piece.arena, 7);
        }
        let active = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(first.arena, Some(0));
        assert_eq!(active.arena, Some(1));

        assert!(staging.trim_with_policy(7, IDLE_MS, TrimPolicy::PRESSURE).is_empty());
        staging.taken(first.arena, 8);
        assert!(staging.trim_with_policy(7, IDLE_MS * 2, TrimPolicy::PRESSURE).is_empty());
        assert!(staging.trim_with_policy(8, IDLE_MS * 3, TrimPolicy::PRESSURE).is_empty());
        let released = staging.trim_with_policy(8, IDLE_MS * 4, TrimPolicy::PRESSURE);
        assert_eq!(released.as_slice(), &[first.buffer]);
        assert!(staging.arenas[0].is_none());
        staging.taken(active.arena, 9);
        let _ = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(staging.arenas.len(), 2);
        assert_eq!(staging.arenas[1].as_ref().unwrap().usage.sent_in, 9);
    }

    #[test]
    fn trim_evicts_excess_idle_arenas_and_drops_outside_staging_lock() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        struct TrackedBuffer {
            lock_held: Arc<AtomicBool>,
            drops: Arc<AtomicUsize>,
            observed_lock_held_on_drop: Arc<AtomicBool>,
        }

        impl Drop for TrackedBuffer {
            fn drop(&mut self) {
                if self.lock_held.load(Ordering::Acquire) {
                    self.observed_lock_held_on_drop.store(true, Ordering::Release);
                }
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }

        let lock_held = Arc::new(AtomicBool::new(false));
        let drops = Arc::new(AtomicUsize::new(0));
        let observed_lock_held_on_drop = Arc::new(AtomicBool::new(false));

        let make_arena = |used: u64, sent_in: u64| {
            Some(Arena {
                buffer: TrackedBuffer {
                    lock_held: lock_held.clone(),
                    drops: drops.clone(),
                    observed_lock_held_on_drop: observed_lock_held_on_drop.clone(),
                },
                data: std::ptr::null_mut(),
                used,
                usage: Usage { waiting: 0, sent_in, idle_since: None },
                bp_id: 0,
            })
        };

        let mut initial = Vec::new();
        for _ in 0..=MAX_IDLE_ARENAS + 2 {
            initial.push(make_arena(ARENA, 5));
        }
        let state = Mutex::new(initial);
        let current = Some(MAX_IDLE_ARENAS + 2);

        let evicted = {
            let mut guard = state.lock().unwrap();
            lock_held.store(true, Ordering::Release);
            let released = trim_idle_arenas(&mut guard, current, 5, 0);
            // Evicted buffers must still be alive until after the outer lock is released.
            assert_eq!(drops.load(Ordering::Relaxed), 0);
            assert_eq!(released.len(), 2);
            lock_held.store(false, Ordering::Release);
            released
        };

        drop(evicted);
        assert_eq!(drops.load(Ordering::Relaxed), 2);
        assert!(!observed_lock_held_on_drop.load(Ordering::Acquire));
    }

    #[test]
    fn adaptive_retention_policy_scales_with_headroom_and_honors_override() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let roomy_vram = Some((6_000 * MIB, 16_000 * MIB, 1_000 * MIB));
        let mod_vram = Some((12_500 * MIB, 16_000 * MIB, 1_000 * MIB));
        let tight_vram = Some((14_500 * MIB, 16_000 * MIB, 1_000 * MIB));

        assert_eq!(parse_keep_override_s(None), None);
        assert_eq!(parse_keep_override_s(Some("")), None);
        assert_eq!(parse_keep_override_s(Some("bad")), None);
        assert_eq!(parse_keep_override_s(Some("0")), Some(0));
        assert_eq!(parse_keep_override_s(Some(" 120 ")), Some(120));
        assert_eq!(parse_keep_override_s(Some("99999")), Some(MAX_OVERRIDE_KEEP_S));

        // Ample tiers: 60 s / 180 s / 300 s.
        assert_eq!(
            retention_policy_for(None, Some(16 * GIB), CommitPressure::Normal, Some(12 * GIB), roomy_vram, false),
            TrimPolicy { keep_ms: 300_000, allow_watermark: true, min_idle: 0 }
        );
        assert_eq!(
            retention_policy_for(None, Some(16 * GIB), CommitPressure::Normal, Some(12 * GIB), mod_vram, false),
            TrimPolicy { keep_ms: 180_000, allow_watermark: true, min_idle: 0 }
        );
        assert_eq!(
            retention_policy_for(None, Some(10 * GIB), CommitPressure::Normal, Some(8 * GIB), roomy_vram, false),
            TrimPolicy { keep_ms: 180_000, allow_watermark: true, min_idle: 0 }
        );
        assert_eq!(
            retention_policy_for(None, Some(5 * GIB), CommitPressure::Normal, Some(8 * GIB), roomy_vram, false),
            TrimPolicy { keep_ms: 60_000, allow_watermark: true, min_idle: 0 }
        );

        // Any pressure signal (or unknown RAM) drops straight back to 15 s without watermark expansion.
        assert_eq!(
            retention_policy_for(None, None, CommitPressure::Normal, Some(12 * GIB), roomy_vram, false),
            TrimPolicy::PRESSURE
        );
        assert_eq!(
            retention_policy_for(None, Some(3 * GIB), CommitPressure::Normal, Some(12 * GIB), roomy_vram, false),
            TrimPolicy::PRESSURE
        );
        assert_eq!(
            retention_policy_for(None, Some(16 * GIB), CommitPressure::Tight, Some(2 * GIB), roomy_vram, false),
            TrimPolicy::PRESSURE
        );
        assert_eq!(
            retention_policy_for(None, Some(16 * GIB), CommitPressure::Normal, Some(12 * GIB), tight_vram, false),
            TrimPolicy::PRESSURE
        );
        assert_eq!(
            retention_policy_for(None, Some(16 * GIB), CommitPressure::Normal, Some(12 * GIB), roomy_vram, true),
            TrimPolicy::PRESSURE
        );

        // Explicit `LARP_STAGING_KEEP_S` overrides adaptive window; watermark disabled at Critical commit.
        assert_eq!(
            retention_policy_for(Some(300), Some(2 * GIB), CommitPressure::Normal, None, tight_vram, true),
            TrimPolicy { keep_ms: 300_000, allow_watermark: true, min_idle: 0 }
        );
        assert_eq!(
            retention_policy_for(Some(300), Some(2 * GIB), CommitPressure::Critical, None, tight_vram, true),
            TrimPolicy { keep_ms: 300_000, allow_watermark: false, min_idle: 0 }
        );
        assert_eq!(
            retention_policy_for(Some(15), Some(32 * GIB), CommitPressure::Normal, None, roomy_vram, false),
            TrimPolicy { keep_ms: 15_000, allow_watermark: false, min_idle: 0 }
        );
        assert_eq!(
            retention_policy_for(Some(0), Some(32 * GIB), CommitPressure::Normal, None, roomy_vram, false),
            TrimPolicy { keep_ms: 0, allow_watermark: false, min_idle: 0 }
        );
    }

    #[test]
    fn high_watermark_retains_burst_spares_until_expiry_or_pressure() {
        let make_arena = |id: usize, sent_in: u64| {
            Some(Arena {
                buffer: id,
                data: std::ptr::null_mut(),
                used: ARENA,
                usage: Usage { waiting: 0, sent_in, idle_since: None },
                bp_id: 0,
            })
        };
        let ample = TrimPolicy { keep_ms: 60_000, allow_watermark: true, min_idle: 0 };
        let mut most = Most::new();
        // 6 busy arenas (current = 0 + 5 in-flight at sent_in = 10).
        let mut arenas: Vec<_> = (0..6).map(|id| make_arena(id, 10)).collect();
        let current = Some(0);
        assert!(trim_idle_arenas_with_policy(&mut arenas, current, 9, 0, &mut most, ample).is_empty());
        assert_eq!(most.held(), 6);

        // Submission 10 finishes: 5 idle spares stay retained under the 60 s high watermark (above MAX_IDLE_ARENAS = 3).
        assert!(trim_idle_arenas_with_policy(&mut arenas, current, 10, 1_000, &mut most, ample).is_empty());
        assert_eq!(arenas.iter().flatten().count(), 6);
        assert!(trim_idle_arenas_with_policy(&mut arenas, current, 10, 20_000, &mut most, ample).is_empty());

        // Pressure hits at t = 21 s (spares idle for 20 s >= 15 s): all 5 spares released immediately.
        let freed = trim_idle_arenas_with_policy(&mut arenas, current, 10, 21_000, &mut most, TrimPolicy::PRESSURE);
        assert_eq!(freed, vec![1, 2, 3, 4, 5]);
        assert_eq!(arenas.len(), 1);

        // A pending burst observed between trims survives a `>= 2 * hold_ms` gap and caps at MAX_WATERMARK_IDLE_ARENAS.
        let mut arenas: Vec<_> = (0..=MAX_WATERMARK_IDLE_ARENAS + 3).map(|id| make_arena(id, 1)).collect();
        most.observe_busy(MAX_WATERMARK_IDLE_ARENAS + 4);
        let freed = trim_idle_arenas_with_policy(&mut arenas, Some(0), 1, 500_000, &mut most, ample);
        assert_eq!(freed.len(), 3);
        assert_eq!(arenas.iter().flatten().count(), MAX_WATERMARK_IDLE_ARENAS + 1);
    }

    #[test]
    fn soft_lru_evicts_oldest_idle_first_and_preserves_warm_headroom_floor() {
        let make = |id: usize, idle_since: u64, sent_in: u64| {
            Some(Arena {
                buffer: id,
                data: std::ptr::null_mut(),
                used: ARENA,
                usage: Usage { waiting: 0, sent_in, idle_since: Some(idle_since) },
                bp_id: 0,
            })
        };
        let ample = TrimPolicy { keep_ms: 300_000, allow_watermark: true, min_idle: 0 };
        let soft = apply_budget_hint(ample, crate::memman::BUDGET_SOFT, false);
        assert_eq!(soft.keep_ms, SOFT_BUDGET_KEEP_MS);
        assert!(!soft.allow_watermark);
        assert_eq!(soft.min_idle, WARM_MIN_IDLE_ARENAS);
        // OS/VRAM PRESSURE and explicit overrides are never loosened by budget hints.
        assert_eq!(apply_budget_hint(TrimPolicy::PRESSURE, crate::memman::BUDGET_SOFT, false), TrimPolicy::PRESSURE);
        assert_eq!(apply_budget_hint(ample, crate::memman::BUDGET_SOFT, true), ample);

        // 5 idle arenas with mixed idle timestamps (all expired at now = 30_000):
        // current = 0; oldest-idle order is id 3 (1s), id 1 (2s), id 4 (5s), id 2 (10s), id 5 (12s).
        let mut arenas = vec![
            make(0, 29_000, 10),
            make(1, 2_000, 10),
            make(2, 10_000, 10),
            make(3, 1_000, 10),
            make(4, 5_000, 10),
            make(5, 12_000, 10),
        ];
        let mut most = Most::new();
        let (freed, live, idle) =
            trim_idle_arenas_with_policy_counted(&mut arenas, Some(0), 10, 30_000, &mut most, soft);
        // Evicts 3 oldest (3, 1, 4), retaining the 2 newest warm spares (2, 5) + current (0)!
        assert_eq!(freed, vec![3, 1, 4]);
        assert_eq!(idle, WARM_MIN_IDLE_ARENAS);
        assert_eq!(live, WARM_MIN_IDLE_ARENAS + 1);
    }

    #[test]
    fn arena_cuts_align_64b_for_wide_and_bound_padding_overhead() {
        const BASE: usize = 0x1000_0000; // 4 KiB / 64 KiB aligned D3D12 mapping base.
        for round_end_16 in [true, false] {
            let mut used = 0u64;
            let mut total_payload = 0u64;
            let mut total_pad_before = 0u64;
            let mut wide_cuts = 0u64;
            let seq = [
                1u64, 3, 7, 15, 16, 17, 31, 32, 48, 63, 64, 16, 65, 1, 128, 16, 256, 48, 512, 3, 70, 16, 70, 16, 1024,
                0, 64, 16, 4096, 13, 64,
            ];
            for &len in &seq {
                let (at, end) = arena_cut_span(used, len, round_end_16).expect("fits in 16 MiB arena");
                let dst = BASE + at as usize;
                assert!(at >= used);
                if len >= 64 {
                    assert_eq!(dst % 64, 0, "round_end_16={round_end_16} len={len} at={at}");
                    let max_pad = if round_end_16 { 48 } else { 63 };
                    assert!(
                        at - used <= max_pad,
                        "padding before >=64 B cut exceeds {max_pad} B: {used} -> {at}"
                    );
                    wide_cuts += 1;
                } else {
                    assert_eq!(dst % 16, 0, "round_end_16={round_end_16} len={len} at={at}");
                    let max_pad = if round_end_16 { 0 } else { 15 };
                    assert!(
                        at - used <= max_pad,
                        "padding before <64 B cut exceeds {max_pad} B: {used} -> {at}"
                    );
                }
                let expected_end = if round_end_16 { at + len.max(1).next_multiple_of(16) } else { at + len };
                assert_eq!(end, expected_end);
                total_pad_before += at - used;
                total_payload += len;
                used = end;
            }
            // Extra alignment overhead beyond `16 B` is strictly <= 48 B per `>= 64 B` cut.
            let small_pad_max = if round_end_16 { 0 } else { 15 };
            assert!(total_pad_before <= wide_cuts * 48 + (seq.len() as u64) * small_pad_max);
            assert!(used >= total_payload);
        }

        // `cut_ref_from` keeps `used == at + len` so `try_extend` stays contiguous,
        // and the next `>= 64 B` cut realigns cleanly to 64 B.
        let (at1, used1) = arena_cut_span(0, 12, false).unwrap();
        assert_eq!((at1, used1), (0, 12));
        let extended = used1 + 5; // simulated `try_extend(0, 12, 5)`
        let (at2, used2) = arena_cut_span(extended, 64, false).unwrap();
        assert_eq!((at2, used2), (64, 128));

        // Pure `< 64 B` streams pay zero extra overhead over 16 B alignment.
        let mut used = 0u64;
        for _ in 0..256 {
            let (at, end) = arena_cut_span(used, 16, true).unwrap();
            assert_eq!(at, used);
            used = end;
        }
        assert_eq!(used, 256 * 16);

        // Pure 64 B-multiple streams pay zero extra overhead.
        used = 0;
        for _ in 0..256 {
            let (at, end) = arena_cut_span(used, 256, true).unwrap();
            assert_eq!(at, used);
            used = end;
        }
        assert_eq!(used, 256 * 256);

        // Trailing tiny 16 B cuts pack inside the leftover tail of a non-multiple `>= 64 B` cut.
        let (a0, u0) = arena_cut_span(0, 70, true).unwrap();
        let (a1, u1) = arena_cut_span(u0, 16, true).unwrap();
        let (a2, u2) = arena_cut_span(u1, 64, true).unwrap();
        assert_eq!((a0, u0, a1, u1, a2, u2), (0, 80, 80, 96, 128, 192));

        // Arena rollover when 64 B alignment pushes past `ARENA`.
        assert_eq!(arena_cut_span(ARENA - 80, 64, false), Some((ARENA - 64, ARENA)));
        assert_eq!(arena_cut_span(ARENA - 80, 64, true), Some((ARENA - 64, ARENA)));
        assert_eq!(arena_cut_span(ARENA - 64, 64, true), Some((ARENA - 64, ARENA)));
        assert_eq!(arena_cut_span(ARENA - 63, 64, false), None);
        assert_eq!(arena_cut_span(ARENA - 48, 64, true), None);
        assert_eq!(arena_cut_span(ARENA - 48, 48, true), Some((ARENA - 48, ARENA)));
        assert_eq!(arena_cut_span(u64::MAX, 16, true), None);
        assert_eq!(arena_cut_span(0, ARENA_PIECE_MOST, true), Some((0, ARENA_PIECE_MOST)));

        // Ring core honors `align.max(cut_align(len))` across odd cuts, wrap, and reclaim.
        let mut ring = RingCore::new(1024);
        let mut tickets = Vec::new();
        for &len in &[16u64, 64, 24, 128, 16, 256, 48, 300] {
            let eff = 16u64.max(cut_align(len));
            assert!(eff.is_power_of_two());
            let (off, t) = ring.alloc(len, eff).expect("fits before wrap");
            assert_eq!(off % eff, 0);
            tickets.push(t);
        }
        // Tail wrap leaves `used` accurately accounted so reclaiming restores `(0, 0, 0)`.
        for t in tickets {
            ring.mark_ticket(t, 1);
        }
        ring.reclaim(1);
        assert_eq!((ring.used, ring.read, ring.write), (0, 0, 0));
    }

    #[test]
    fn backpressure_ram_tier_scaling_and_overrides() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        // <= 16 GiB (and unknown RAM) default strictly to 64 buffers / 128 MiB.
        assert_eq!(
            ram_tier_limits(Some(16 * GIB), None, true),
            BackpressureLimits { enabled: true, max_buffers: 64, max_bytes: 128 * MIB }
        );
        assert_eq!(
            ram_tier_limits(Some(12 * GIB), None, true),
            BackpressureLimits { enabled: true, max_buffers: 64, max_bytes: 128 * MIB }
        );
        assert_eq!(
            ram_tier_limits(None, None, true),
            BackpressureLimits { enabled: true, max_buffers: 64, max_bytes: 128 * MIB }
        );
        // >= 32 GiB scales cleanly upward.
        assert_eq!(
            ram_tier_limits(Some(32 * GIB), None, true),
            BackpressureLimits { enabled: true, max_buffers: 192, max_bytes: 512 * MIB }
        );
        assert_eq!(
            ram_tier_limits(Some(64 * GIB), None, true),
            BackpressureLimits { enabled: true, max_buffers: 192, max_bytes: 512 * MIB }
        );
        assert_eq!(
            ram_tier_limits(Some(24 * GIB), None, true),
            BackpressureLimits { enabled: true, max_buffers: 96, max_bytes: 256 * MIB }
        );
        // Explicit env overrides (`LARP_STAGING_MAX_MB`, `LARP_STAGING_BACKPRESSURE=0`).
        assert_eq!(
            ram_tier_limits(Some(32 * GIB), Some(256), true),
            BackpressureLimits { enabled: true, max_buffers: 128, max_bytes: 256 * MIB }
        );
        assert_eq!(
            ram_tier_limits(Some(16 * GIB), Some(1), true),
            BackpressureLimits { enabled: true, max_buffers: 16, max_bytes: 16 * MIB }
        );
        assert_eq!(ram_tier_limits(Some(16 * GIB), Some(128), false), BackpressureLimits::DISABLED);
        assert!(parse_bp_enabled(None));
        assert!(parse_bp_enabled(Some("1")));
        assert!(!parse_bp_enabled(Some("0")));
        assert!(!parse_bp_enabled(Some("off")));
        assert_eq!(parse_bp_max_mb(Some(" 192 ")), Some(192));
        assert_eq!(parse_bp_max_mb(Some("bogus")), None);
    }

    #[test]
    fn backpressure_reaps_nonblocking_dedups_arenas_and_caps_inflight() {
        const MIB: u64 = 1 << 20;
        let limits = BackpressureLimits { enabled: true, max_buffers: 4, max_bytes: 32 * MIB };
        let mut q = BackpressureQueue::new();

        // Single huge upload when queue is empty never livelocks.
        assert_eq!(q.try_reserve(64 * MIB, 0, limits), Ok(()));

        // Multiple cuts into the SAME arena id deduplicate to 1 buffer / 16 MiB.
        q.note_submitted(100, 16 * MIB, 5);
        q.note_submitted(100, 16 * MIB, 7);
        assert_eq!(q.entries.len(), 1);
        assert_eq!(q.inflight_bytes, 16 * MIB);

        // Second 16 MiB arena hits exact 32 MiB cap.
        q.note_submitted(101, 16 * MIB, 9);
        assert_eq!(q.entries.len(), 2);
        assert_eq!(q.inflight_bytes, 32 * MIB);
        // Third arena must wait on oldest unfinished submission (7), NOT 9.
        assert_eq!(q.try_reserve(16 * MIB, 6, limits), Err(7));

        // Non-blocking reap when finished advances to 7 clears arena 100 and unblocks!
        assert_eq!(q.reap_completed(7), 1);
        assert_eq!(q.entries.len(), 1);
        assert_eq!(q.inflight_bytes, 16 * MIB);
        assert_eq!(q.try_reserve(16 * MIB, 7, limits), Ok(()));

        // Reaping 9 drains the rest cleanly.
        assert_eq!(q.reap_completed(9), 1);
        assert_eq!(q.entries.len(), 0);
        assert_eq!(q.inflight_bytes, 0);

        // Buffer-count cap (even for tiny buffers) triggers backpressure cleanly.
        let count_limits = BackpressureLimits { enabled: true, max_buffers: 2, max_bytes: 128 * MIB };
        q.note_submitted(200, 1 * MIB, 10);
        q.note_submitted(201, 1 * MIB, 11);
        assert_eq!(q.try_reserve(1 * MIB, 9, count_limits), Err(10));
        assert_eq!(q.try_reserve(1 * MIB, 10, count_limits), Ok(()));
    }

    #[test]
    fn taken_many_batches_waiting_decrements_and_advances_fence_once() {
        let mut arenas = vec![Some(Arena {
            buffer: 0usize,
            data: std::ptr::null_mut(),
            used: 0,
            usage: Usage { waiting: 5, sent_in: 0, idle_since: None },
            bp_id: 77,
        })];
        assert_eq!(apply_taken_many(&mut arenas, Some(0), 9, 0), None);
        assert_eq!(arenas[0].as_ref().unwrap().usage.waiting, 5);
        assert_eq!(arenas[0].as_ref().unwrap().usage.sent_in, 0);

        assert_eq!(apply_taken_many(&mut arenas, Some(0), 9, 3), Some((77, 9)));
        assert_eq!(arenas[0].as_ref().unwrap().usage.waiting, 2);
        assert_eq!(arenas[0].as_ref().unwrap().usage.sent_in, 9);

        // Saturates cleanly at zero and keeps max submission number.
        assert_eq!(apply_taken_many(&mut arenas, Some(0), 4, 5), Some((77, 9)));
        assert_eq!(arenas[0].as_ref().unwrap().usage.waiting, 0);
        assert_eq!(arenas[0].as_ref().unwrap().usage.sent_in, 9);
    }
}
