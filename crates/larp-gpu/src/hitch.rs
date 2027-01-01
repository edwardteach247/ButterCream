//! Release-safe single-frame hitch attributor, slow-call detector, mid-hitch
//! stall observer, and exact per-frame interval telemetry.
//!
//! Environment variables:
//! - `LARP_HITCH_MS=<ms>`: log a `WARN larp_gpu::hitch` breakdown whenever a
//!   presented frame interval is `>= <ms>` (0 or unset disables per-frame hitch
//!   tracking with a single relaxed atomic check).
//! - `LARP_SLOW_CALL_MS=<ms>`: log an immediate `WARN larp_gpu::hitch` line
//!   whenever any instrumented call/stage/wait on any thread takes `>= <ms>`
//!   (defaults to `(LARP_HITCH_MS / 2).max(15)` when `LARP_HITCH_MS > 0`).
//! - `LARP_MID_HITCH_MS=<ms>`: background watcher threshold to snapshot active
//!   waiters mid-stall if no frame completes for `<ms>` (defaults to `250` when
//!   `LARP_HITCH_MS > 0`; `0` disables).
//! - `LARP_FRAME_TIMES_FILE=<path>`: append exact `elapsed_ms,dt_us,draws` CSV
//!   rows on a dedicated background writer thread every 5 s report window.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{self, Sender};
use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant};

use crate::submitzones::Place;

/// Number of `submitzones::Place` variants.
pub(crate) const PLACE_COUNT: usize = 26;

/// Short labels matching `submitzones::Place` discriminants `0..PLACE_COUNT`.
const PLACE_NAMES: [&str; PLACE_COUNT] = [
    "Lock",
    "Plan",
    "Blocked",
    "Sweep",
    "Begin",
    "AskOnce",
    "Steps",
    "Preludes",
    "Flush",
    "Snapshots",
    "PiecesSend",
    "TextureSend",
    "SmallSend",
    "CardBefore",
    "Execute",
    "After",
    "Sync",
    "Queue",
    "Join",
    "Most",
    "Land",
    "Release",
    "Present",
    "Signal",
    "Wait",
    "FrameWait",
];

/// Number of `stall::Doing` variants (`0..12`).
pub(crate) const DOING_COUNT: usize = 12;

const DOING_NAMES: [&str; DOING_COUNT] = [
    "Nothing",
    "Idle",
    "GuardsLock",
    "JournalLock",
    "ReadingWait",
    "ChangeWait",
    "Handler",
    "CardWait",
    "LineWait",
    "WideWait",
    "PipelineWait",
    "PipelineMake",
];

/// Extra non-stage microsecond buckets accumulated per frame.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Extra {
    SubmitTotal = 0,
    PresentTotal = 1,
    PresentCopy = 2,
    PresentCall = 3,
    SettleUs = 4,
    FrameWait = 5,
    ReflexSleep = 6,
    HeapPass = 7,
    SparseSend = 8,
    CreateTex = 9,
    CreateHeap = 10,
    VmMap = 11,
    VmUnmap = 12,
    VmSplit = 13,
    DstorageWait = 14,
    PrepSend = 15,
    FgLock = 16,
}
const EXTRA_COUNT: usize = 17;

const EXTRA_NAMES: [&str; EXTRA_COUNT] = [
    "submit_total",
    "present_total",
    "present_copy",
    "present_call",
    "settle",
    "frame_wait",
    "reflex_sleep",
    "heap_pass",
    "sparse_send",
    "create_tex",
    "create_heap",
    "vm_map",
    "vm_unmap",
    "vm_split",
    "dstorage_wait",
    "prep_send",
    "fg_lock",
];

struct Config {
    hitch_us: u64,
    slow_call_us: u64,
    slow_submit_us: u64,
    mid_hitch_ms: u64,
}

static CFG: OnceLock<Config> = OnceLock::new();
static ENABLED_CACHE: AtomicU64 = AtomicU64::new(u64::MAX);

#[cold]
#[inline(never)]
fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok())
}

#[cold]
#[inline(never)]
fn init_config() -> Config {
    let hitch_ms = env_u64("LARP_HITCH_MS").unwrap_or(0);
    let slow_ms = env_u64("LARP_SLOW_CALL_MS").unwrap_or_else(|| {
        if hitch_ms > 0 { (hitch_ms / 2).max(15) } else { 0 }
    });
    let slow_submit_ms = env_u64("LARP_SLOW_SUBMIT_MS").unwrap_or_else(|| {
        if hitch_ms > 0 { 15 } else { 0 }
    });
    let mid_ms = env_u64("LARP_MID_HITCH_MS").unwrap_or_else(|| {
        if hitch_ms > 0 { 250 } else { 0 }
    });
    let on = u64::from(hitch_ms > 0 || slow_ms > 0 || slow_submit_ms > 0 || mid_ms > 0);
    ENABLED_CACHE.store(on, Relaxed);
    if on != 0 {
        tracing::info!(
            hitch_ms,
            slow_call_ms = slow_ms,
            slow_submit_ms,
            mid_hitch_ms = mid_ms,
            "hitch diagnostics active (LARP_HITCH_MS / LARP_SLOW_SUBMIT_MS)"
        );
    }
    Config {
        hitch_us: hitch_ms.saturating_mul(1000),
        slow_call_us: slow_ms.saturating_mul(1000),
        slow_submit_us: slow_submit_ms.saturating_mul(1000),
        mid_hitch_ms: mid_ms,
    }
}

fn config() -> &'static Config {
    CFG.get_or_init(init_config)
}

#[cold]
#[inline(never)]
fn enabled_cold() -> bool {
    let c = config();
    c.hitch_us > 0 || c.slow_call_us > 0 || c.slow_submit_us > 0 || c.mid_hitch_ms > 0
}

/// Fast-path check: zero env reads after first call.
#[inline]
pub fn enabled() -> bool {
    let cached = ENABLED_CACHE.load(Relaxed);
    if cached != u64::MAX {
        return cached != 0;
    }
    enabled_cold()
}

static START: OnceLock<(Instant, u64)> = OnceLock::new();
fn clock_origin() -> &'static (Instant, u64) {
    START.get_or_init(|| {
        let now = Instant::now();
        let unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        (now, unix_ms)
    })
}
fn elapsed_ms() -> u64 {
    let (origin, _) = clock_origin();
    origin.elapsed().as_millis() as u64
}
fn mono_unix_ms() -> u64 {
    let (origin, unix0) = clock_origin();
    unix0.saturating_add(origin.elapsed().as_millis() as u64)
}

// Per-frame atomic counters (swapped to 0 on every present).
static PLACE_US: [AtomicU64; PLACE_COUNT] = [const { AtomicU64::new(0) }; PLACE_COUNT];
static DOING_US: [AtomicU64; DOING_COUNT] = [const { AtomicU64::new(0) }; DOING_COUNT];
static EXTRA_US: [AtomicU64; EXTRA_COUNT] = [const { AtomicU64::new(0) }; EXTRA_COUNT];
static SUBMIT_COUNT: AtomicU64 = AtomicU64::new(0);
static SETTLE_COUNT: AtomicU64 = AtomicU64::new(0);
static SETTLE_WHY_MASK: AtomicU64 = AtomicU64::new(0);

// Present state for mid-hitch observer and draw deltas.
static PRESENT_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_PRESENT_MS: AtomicU64 = AtomicU64::new(0);
static LAST_DRAWN: AtomicU64 = AtomicU64::new(0);
static WORLD_FRAMES: AtomicU64 = AtomicU64::new(0);
static MID_HITCH_FIRED_AT: AtomicU64 = AtomicU64::new(0);

#[inline]
fn world_rendering_started(world_frames: u64) -> bool {
    world_frames > 0
}

/// Number of presented frames that drew >= 100 3D draw calls (always updated).
pub(crate) fn world_frames_drawn() -> u64 {
    WORLD_FRAMES.load(Relaxed)
}

// Rate-limit slow_call log spam during storms (at most 128 slow_call lines/sec).
static SLOW_LOG_SEC: AtomicU64 = AtomicU64::new(0);
static SLOW_LOG_COUNT: AtomicU64 = AtomicU64::new(0);

#[cold]
#[inline(never)]
fn allow_slow_log() -> bool {
    let sec = elapsed_ms() / 1000;
    let prev = SLOW_LOG_SEC.load(Relaxed);
    if sec != prev && SLOW_LOG_SEC.compare_exchange(prev, sec, Relaxed, Relaxed).is_ok() {
        SLOW_LOG_COUNT.store(0, Relaxed);
    }
    SLOW_LOG_COUNT.fetch_add(1, Relaxed) < 128
}

#[cfg(windows)]
fn current_tid() -> u32 {
    // SAFETY: plain OS query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

#[cfg(not(windows))]
fn current_tid() -> u32 {
    0
}

/// Logs an immediate slow-call warning when `us >= LARP_SLOW_CALL_MS`.
#[cold]
#[inline(never)]
pub fn slow_event(what: &str, us: u64, arg: u64) {
    if !enabled() {
        return;
    }
    // Suppress splash/loading/black-screen boot spam until the 3D world has
    // rendered at least one frame (draws_delta >= 100). `LAST_DRAWN` is a
    // cumulative lifetime draw counter and trips after ~100 1-draw blits.
    if !world_rendering_started(WORLD_FRAMES.load(Relaxed)) {
        return;
    }
    let limit = config().slow_call_us;
    if limit == 0 || us < limit {
        return;
    }
    if !allow_slow_log() {
        return;
    }
    let ms = us as f64 / 1000.0;
    let frame = crate::frame::current();
    let tid = current_tid();
    if arg != 0 {
        tracing::warn!(
            target: "larp_gpu::hitch",
            "slow_call what={what} ms={ms:.1} frame={frame} tid={tid} arg={arg:#x}"
        );
    } else {
        tracing::warn!(
            target: "larp_gpu::hitch",
            "slow_call what={what} ms={ms:.1} frame={frame} tid={tid}"
        );
    }
}

/// Records elapsed microseconds for a `submitzones::Place` stage.
#[inline]
pub(crate) fn record_place(place: Place, us: u64) {
    if !enabled() {
        return;
    }
    let idx = place as usize;
    if idx < PLACE_COUNT {
        PLACE_US[idx].fetch_add(us, Relaxed);
        if !matches!(place, Place::Present) && config().slow_call_us > 0 && us >= config().slow_call_us {
            slow_event(PLACE_NAMES[idx], us, 0);
        }
    }
}

#[cold]
#[inline(never)]
fn log_slow_submit(us: u64, stages: &[u64; PLACE_COUNT]) {
    let mut ranked: Vec<(usize, u64)> = stages
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, v)| v >= 100)
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    let summary = ranked
        .iter()
        .take(8)
        .map(|&(idx, v)| format!("{}={:.1}ms", PLACE_NAMES[idx], v as f64 / 1000.0))
        .collect::<Vec<_>>()
        .join(",");
    tracing::warn!(
        target: "larp_gpu::hitch",
        "slow_submit ms={:.1} frame={} tid={} stages=[{}]",
        us as f64 / 1000.0,
        crate::frame::current(),
        current_tid(),
        summary,
    );
}

/// Records one `Host::submit` call duration and logs a per-stage breakdown
/// when `us >= LARP_SLOW_SUBMIT_MS` (Wave A.3 / OBS #3).
#[inline]
pub(crate) fn record_submit(us: u64, stages: Option<&[u64; PLACE_COUNT]>) {
    if !enabled() {
        return;
    }
    SUBMIT_COUNT.fetch_add(1, Relaxed);
    EXTRA_US[Extra::SubmitTotal as usize].fetch_add(us, Relaxed);
    let cfg = config();
    if cfg.slow_call_us > 0 && us >= cfg.slow_call_us {
        slow_event("Host::submit", us, 0);
    }
    if cfg.slow_submit_us > 0
        && us >= cfg.slow_submit_us
        && world_rendering_started(WORLD_FRAMES.load(Relaxed))
        && allow_slow_log()
        && let Some(stages) = stages
    {
        log_slow_submit(us, stages);
    }
}

/// Records a `stall::Doing` wait duration on any thread.
#[inline]
pub(crate) fn record_doing(what_idx: usize, us: u64, arg: u64) {
    if !enabled() {
        return;
    }
    if what_idx < DOING_COUNT && what_idx >= 2 {
        DOING_US[what_idx].fetch_add(us, Relaxed);
        if config().slow_call_us > 0 && us >= config().slow_call_us {
            slow_event(DOING_NAMES[what_idx], us, arg);
        }
    }
}

/// Records a `relay_wait` settle duration and reason code (`WHY_*`).
#[inline]
pub(crate) fn record_settle(why: usize, us: u64) {
    if !enabled() {
        return;
    }
    SETTLE_COUNT.fetch_add(1, Relaxed);
    EXTRA_US[Extra::SettleUs as usize].fetch_add(us, Relaxed);
    if why < 64 {
        SETTLE_WHY_MASK.fetch_or(1u64 << why, Relaxed);
    }
    if config().slow_call_us > 0 && us >= config().slow_call_us {
        slow_event(settle_why_name(why), us, why as u64);
    }
}

/// Whether an `Extra` timing bucket should emit an immediate `WARN slow_call`
/// when it meets `LARP_SLOW_CALL_MS`.
/// `PresentTotal` / `SubmitTotal` are aggregate wrappers already logged as
/// `hitch frame=` / `slow_submit`, and `ReflexSleep` is normal GPU-bound pacing
/// wait (emitting it caused thousands of false `slow_call` sync flushes per
/// session); all buckets still accumulate in `EXTRA_US` for `hitch frame=`.
#[inline]
fn extra_triggers_slow_call(kind: Extra) -> bool {
    !matches!(kind, Extra::PresentTotal | Extra::SubmitTotal | Extra::ReflexSleep)
}

/// Records an `Extra` timing bucket (and logs `slow_call` if over threshold).
#[inline]
pub(crate) fn record_extra(kind: Extra, us: u64, arg: u64) {
    if !enabled() {
        return;
    }
    let idx = kind as usize;
    EXTRA_US[idx].fetch_add(us, Relaxed);
    if extra_triggers_slow_call(kind) && config().slow_call_us > 0 && us >= config().slow_call_us {
        slow_event(EXTRA_NAMES[idx], us, arg);
    }
}

// DStorage sub-phase hitch breakdown (`WL-E7`, strictly gated on `enabled()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DstoragePhase {
    Read,
    Decode,
    Write,
    MipsLanded,
}

static DSTORAGE_PHASE_US: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static DSTORAGE_MAX_WAIT_US: AtomicU64 = AtomicU64::new(0);
static DSTORAGE_MAX_READ_US: AtomicU64 = AtomicU64::new(0);
static DSTORAGE_REFUSALS: AtomicU64 = AtomicU64::new(0);
static DSTORAGE_DEPTH: AtomicU64 = AtomicU64::new(0);
static DSTORAGE_PEAK_DEPTH: AtomicU64 = AtomicU64::new(0);

// Lock-free per-frame work counters (`W14E-4`, `81-bandaid` `c42c70b` schema):
// `rt_built`, `rt_decoded`, `tex_made`, `rt_cpu_us`.
static WORK_RT_BUILT: AtomicU64 = AtomicU64::new(0);
static WORK_RT_DECODED: AtomicU64 = AtomicU64::new(0);
static WORK_TEX_MADE: AtomicU64 = AtomicU64::new(0);
static WORK_RT_CPU_US: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME_WORK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Records elapsed microseconds for a DirectStorage sub-phase (`WL-E7`).
#[inline]
pub fn record_dstorage_phase(phase: DstoragePhase, us: u64) {
    if !enabled() || us == 0 {
        return;
    }
    DSTORAGE_PHASE_US[phase as usize].fetch_add(us, Relaxed);
    if matches!(phase, DstoragePhase::Read) {
        DSTORAGE_MAX_READ_US.fetch_max(us, Relaxed);
    }
}

/// Records current DirectStorage queue depth and updates per-frame peak depth (`WL-E7`).
#[inline]
pub fn record_dstorage_depth(depth: u64) {
    if !enabled() {
        return;
    }
    DSTORAGE_DEPTH.store(depth, Relaxed);
    DSTORAGE_PEAK_DEPTH.fetch_max(depth, Relaxed);
}

/// Increments the DirectStorage refusal counter for the current frame (`WL-E7`).
#[inline]
pub fn record_dstorage_refusal() {
    if !enabled() {
        return;
    }
    DSTORAGE_REFUSALS.fetch_add(1, Relaxed);
}

/// Records a DirectStorage wait duration and updates per-frame max wait (`WL-E7`).
#[inline]
pub fn record_dstorage_wait_max(us: u64) {
    if !enabled() || us == 0 {
        return;
    }
    DSTORAGE_MAX_WAIT_US.fetch_max(us, Relaxed);
}

/// Public helper for external crates (e.g. `larp-hle` DirectStorage / xmem).
pub fn record_dstorage_wait(us: u64, arg: u64) {
    record_extra(Extra::DstorageWait, us, arg);
    record_dstorage_wait_max(us);
}

/// Records CPU preparation time spent staging a submission before `ExecuteCommandLists`
/// (`prep_send` hitch breakdown, `NS3-6.1` / `L14-leotux aad12d20`).
#[inline]
pub fn record_prep_send(us: u64, arg: u64) {
    record_extra(Extra::PrepSend, us, arg);
}

/// Records time spent blocked on a frame-generation lock (`fg_lock_ms` hitch split, `NS3-6.1`).
#[inline]
pub fn record_fg_lock(us: u64, arg: u64) {
    record_extra(Extra::FgLock, us, arg);
}

#[cold]
#[inline(never)]
fn format_split_note(prep_send_us: u64, fg_lock_us: u64) -> String {
    if prep_send_us == 0 && fg_lock_us == 0 {
        return String::new();
    }
    format!(
        " prep_send_ms={:.2} fg_lock_ms={:.2}",
        prep_send_us as f64 / 1000.0,
        fg_lock_us as f64 / 1000.0
    )
}

/// Increments per-frame ray-tracing structure build/rehydrate count (`W14E-4`).
#[inline]
pub fn add_rt_built(n: u64) {
    if n != 0 {
        WORK_RT_BUILT.fetch_add(n, Relaxed);
    }
}

/// Increments per-frame ray-tracing index buffer decode count (`W14E-4`).
#[inline]
pub fn add_rt_decoded(n: u64) {
    if n != 0 {
        WORK_RT_DECODED.fetch_add(n, Relaxed);
    }
}

/// Increments per-frame texture creation count (`W14E-4`).
#[inline]
pub fn add_tex_made(n: u64) {
    if n != 0 {
        WORK_TEX_MADE.fetch_add(n, Relaxed);
    }
}

/// Adds ray-tracing builder CPU microseconds for the current frame (`W14E-4`).
#[inline]
pub fn add_rt_cpu_us(us: u64) {
    if us != 0 {
        WORK_RT_CPU_US.fetch_add(us, Relaxed);
    }
}

/// Atomically drains `(rt_built, rt_decoded, tex_made, rt_cpu_us)` for the active frame
/// (intended for forwarding to `larp_core::flight::set_frame_work` / flight-recorder dumps).
#[inline]
pub fn take_frame_work() -> (u64, u64, u64, u64) {
    (
        WORK_RT_BUILT.swap(0, Relaxed),
        WORK_RT_DECODED.swap(0, Relaxed),
        WORK_TEX_MADE.swap(0, Relaxed),
        WORK_RT_CPU_US.swap(0, Relaxed),
    )
}

/// Returns the most recently drained `(rt_built, rt_decoded, tex_made, rt_cpu_us)` tuple.
#[inline]
pub fn last_frame_work() -> (u64, u64, u64, u64) {
    (
        LAST_FRAME_WORK[0].load(Relaxed),
        LAST_FRAME_WORK[1].load(Relaxed),
        LAST_FRAME_WORK[2].load(Relaxed),
        LAST_FRAME_WORK[3].load(Relaxed),
    )
}

#[cold]
#[inline(never)]
fn format_dstorage_breakdown(
    phases: [u64; 4],
    max_read_us: u64,
    max_wait_us: u64,
    peak_depth: u64,
    refusals: u64,
) -> Option<String> {
    if phases == [0; 4]
        && max_read_us == 0
        && max_wait_us == 0
        && peak_depth == 0
        && refusals == 0
    {
        return None;
    }
    Some(format!(
        " ds=[read={:.1}ms,max_r={:.1}ms,decode={:.1}ms,write={:.1}ms,mips={:.1}ms,max_w={:.1}ms,depth={peak_depth},refuse={refusals}]",
        phases[DstoragePhase::Read as usize] as f64 / 1000.0,
        max_read_us as f64 / 1000.0,
        phases[DstoragePhase::Decode as usize] as f64 / 1000.0,
        phases[DstoragePhase::Write as usize] as f64 / 1000.0,
        phases[DstoragePhase::MipsLanded as usize] as f64 / 1000.0,
        max_wait_us as f64 / 1000.0,
    ))
}

#[cold]
#[inline(never)]
fn format_frame_work(work: (u64, u64, u64, u64)) -> Option<String> {
    if work == (0, 0, 0, 0) {
        return None;
    }
    Some(format!(
        " work=[rt_built={},rt_decoded={},tex_made={},rt_cpu={:.2}ms]",
        work.0,
        work.1,
        work.2,
        work.3 as f64 / 1000.0,
    ))
}

#[cold]
#[inline(never)]
fn settle_why_name(why: usize) -> &'static str {
    match why {
        2 => "settle:sync",
        4 => "settle:value",
        5 => "settle:stale",
        6 => "settle:read",
        7 => "settle:run",
        8 => "settle:most",
        10 => "settle:fence",
        _ => "settle:other",
    }
}

#[cold]
#[inline(never)]
fn format_why_mask(mask: u64) -> String {
    if mask == 0 {
        return "-".into();
    }
    let names = [
        (2, "sync"),
        (4, "value"),
        (5, "stale"),
        (6, "read"),
        (7, "run"),
        (8, "most"),
        (10, "fence"),
    ];
    let mut parts = Vec::new();
    for (bit, name) in names {
        if mask & (1u64 << bit) != 0 {
            parts.push(name);
        }
    }
    if parts.is_empty() {
        format!("{mask:#x}")
    } else {
        parts.join("+")
    }
}

#[cold]
#[inline(never)]
fn start_mid_hitch_watcher() {
    static ONCE: Once = Once::new();
    let mid_ms = config().mid_hitch_ms;
    if mid_ms == 0 {
        return;
    }
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("larp-hitch-watch".into()).spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(50));
                let presents = PRESENT_COUNT.load(Relaxed);
                if presents < 30 {
                    continue;
                }
                let last = LAST_PRESENT_MS.load(Relaxed);
                if last == 0 {
                    continue;
                }
                let now = elapsed_ms();
                let stalled = now.saturating_sub(last);
                if stalled < mid_ms {
                    continue;
                }
                if MID_HITCH_FIRED_AT.swap(last, Relaxed) == last {
                    continue;
                }
                let frame = crate::frame::current();
                let [_, _, making, waiting] = crate::pipeline::host_counts();
                let sub = crate::host::submitting_now();
                let active = crate::stall::brief_snapshot();
                tracing::warn!(
                    target: "larp_gpu::hitch",
                    "mid_hitch stalled_ms={stalled} frame={frame} presents={presents} pso={making}/{waiting} submitting=\"{sub}\" active=\"{active}\""
                );
            }
        });
    });
}

/// Optional background CSV writer for `LARP_FRAME_TIMES_FILE`.
static CSV_TX: OnceLock<Option<Sender<Vec<(u64, u32, u64)>>>> = OnceLock::new();
static CSV_BUF_STARTED: AtomicBool = AtomicBool::new(false);

#[cold]
#[inline(never)]
fn csv_sender() -> Option<&'static Sender<Vec<(u64, u32, u64)>>> {
    CSV_TX
        .get_or_init(|| {
            let path = std::env::var_os("LARP_FRAME_TIMES_FILE").filter(|v| !v.is_empty())?;
            let mut file = match std::fs::File::create(&path) {
                Ok(f) => std::io::BufWriter::new(f),
                Err(e) => {
                    tracing::warn!(error = %e, file = %std::path::Path::new(&path).display(), "LARP_FRAME_TIMES_FILE: failed to create");
                    return None;
                }
            };
            let _ = writeln!(file, "unix_ms,dt_us,draws");
            let _ = file.flush();
            let (tx, rx) = mpsc::channel::<Vec<(u64, u32, u64)>>();
            let _ = std::thread::Builder::new().name("larp-frametimes-csv".into()).spawn(move || {
                while let Ok(batch) = rx.recv() {
                    for (t_ms, dt_us, draws) in batch {
                        let _ = writeln!(file, "{t_ms},{dt_us},{draws}");
                    }
                    let _ = file.flush();
                }
            });
            CSV_BUF_STARTED.store(true, Relaxed);
            tracing::info!(
                file = %std::path::Path::new(&path).display(),
                "exact per-frame intervals writing to CSV (LARP_FRAME_TIMES_FILE)"
            );
            Some(tx)
        })
        .as_ref()
}

/// Records one presented frame's interval (`dt_us`) and returns `(elapsed_ms, draws_delta)`.
/// When `dt_us >= LARP_HITCH_MS`, emits a single-frame `WARN larp_gpu::hitch` breakdown.
pub(crate) fn frame_end(dt_us: u32) -> (u64, u64) {
    let now_ms = elapsed_ms();
    let now_unix_ms = mono_unix_ms();
    let drawn = crate::draw::drawn();
    let prev_drawn = LAST_DRAWN.swap(drawn, Relaxed);
    let draws_delta = if prev_drawn == 0 { 0 } else { drawn.saturating_sub(prev_drawn) };
    let world_frames = if draws_delta >= 100 {
        WORLD_FRAMES.fetch_add(1, Relaxed) + 1
    } else {
        WORLD_FRAMES.load(Relaxed)
    };

    PRESENT_COUNT.fetch_add(1, Relaxed);
    LAST_PRESENT_MS.store(now_ms, Relaxed);
    crate::pipeline::on_frame_presented(dt_us);
    crate::bench_ipc::on_frame_end(now_unix_ms, world_frames);

    let work = take_frame_work();
    LAST_FRAME_WORK[0].store(work.0, Relaxed);
    LAST_FRAME_WORK[1].store(work.1, Relaxed);
    LAST_FRAME_WORK[2].store(work.2, Relaxed);
    LAST_FRAME_WORK[3].store(work.3, Relaxed);

    if !enabled() {
        return (now_unix_ms, draws_delta);
    }
    frame_end_diag(dt_us, now_unix_ms, draws_delta, work)
}

#[cold]
#[inline(never)]
fn frame_end_diag(
    dt_us: u32,
    now_unix_ms: u64,
    draws_delta: u64,
    work: (u64, u64, u64, u64),
) -> (u64, u64) {
    start_mid_hitch_watcher();

    // Always drain per-frame counters so the next frame starts clean.
    let submits = SUBMIT_COUNT.swap(0, Relaxed);
    let settles = SETTLE_COUNT.swap(0, Relaxed);
    let why_mask = SETTLE_WHY_MASK.swap(0, Relaxed);
    let mut extras = [0u64; EXTRA_COUNT];
    for (i, a) in EXTRA_US.iter().enumerate() {
        extras[i] = a.swap(0, Relaxed);
    }
    let mut places = [0u64; PLACE_COUNT];
    for (i, a) in PLACE_US.iter().enumerate() {
        places[i] = a.swap(0, Relaxed);
    }
    let mut doings = [0u64; DOING_COUNT];
    for (i, a) in DOING_US.iter().enumerate() {
        doings[i] = a.swap(0, Relaxed);
    }
    let ds_phases = [
        DSTORAGE_PHASE_US[0].swap(0, Relaxed),
        DSTORAGE_PHASE_US[1].swap(0, Relaxed),
        DSTORAGE_PHASE_US[2].swap(0, Relaxed),
        DSTORAGE_PHASE_US[3].swap(0, Relaxed),
    ];
    let ds_max_read = DSTORAGE_MAX_READ_US.swap(0, Relaxed);
    let ds_max_wait = DSTORAGE_MAX_WAIT_US.swap(0, Relaxed);
    let ds_refusals = DSTORAGE_REFUSALS.swap(0, Relaxed);
    let ds_peak_depth = DSTORAGE_PEAK_DEPTH.swap(DSTORAGE_DEPTH.load(Relaxed), Relaxed);

    let dt_u64 = u64::from(dt_us);
    let submit_us = extras[Extra::SubmitTotal as usize];
    let sleep_us = extras[Extra::ReflexSleep as usize];
    let frame_wait_us = extras[Extra::FrameWait as usize];
    let attr_line = {
        let mut st = HITCH_ATTR_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let usual = st.median_us();
        let line = format_hitch_attribution(
            crate::frame::current(),
            dt_u64,
            usual,
            submit_us,
            sleep_us,
            frame_wait_us,
        )
        .filter(|_| st.allow_log(now_unix_ms.saturating_mul(1000)));
        st.push(dt_u64);
        line
    };
    if let Some(line) = attr_line {
        let emitted = HITCH_ATTR_EMITTED.fetch_add(1, Relaxed) + 1;
        tracing::warn!(target: "larp_gpu::hitch", "{line} emitted={emitted}");
    }

    let hitch_us = config().hitch_us;
    if hitch_us == 0 || dt_u64 < hitch_us {
        return (now_unix_ms, draws_delta);
    }

    let dt_ms = f64::from(dt_us) / 1000.0;
    let present_us = extras[Extra::PresentTotal as usize];
    let present_copy_us = extras[Extra::PresentCopy as usize];
    let present_call_us = extras[Extra::PresentCall as usize];
    let settle_us = extras[Extra::SettleUs as usize];
    let gap_us = u64::from(dt_us).saturating_sub(submit_us.saturating_add(present_us));

    // Gather top non-trivial (>= 0.5 ms) stages, waits, and extras.
    let mut stage_items: Vec<(&'static str, u64)> = places
        .iter()
        .enumerate()
        .filter(|&(_, &us)| us >= 500)
        .map(|(i, &us)| (PLACE_NAMES[i], us))
        .collect();
    stage_items.sort_by_key(|&(_, us)| std::cmp::Reverse(us));
    let stages_str = if stage_items.is_empty() {
        "-".to_owned()
    } else {
        stage_items
            .iter()
            .take(6)
            .map(|(n, us)| format!("{n}={:.1}ms", *us as f64 / 1000.0))
            .collect::<Vec<_>>()
            .join(",")
    };

    let mut wait_items: Vec<(&'static str, u64)> = doings
        .iter()
        .enumerate()
        .filter(|&(i, &us)| i >= 2 && us >= 500)
        .map(|(i, &us)| (DOING_NAMES[i], us))
        .collect();
    wait_items.sort_by_key(|&(_, us)| std::cmp::Reverse(us));
    let waits_str = if wait_items.is_empty() {
        "-".to_owned()
    } else {
        wait_items
            .iter()
            .take(5)
            .map(|(n, us)| format!("{n}={:.1}ms", *us as f64 / 1000.0))
            .collect::<Vec<_>>()
            .join(",")
    };

    let mut other_items: Vec<(&'static str, u64)> = extras
        .iter()
        .enumerate()
        .filter(|&(i, &us)| i >= 5 && us >= 500)
        .map(|(i, &us)| (EXTRA_NAMES[i], us))
        .collect();
    other_items.sort_by_key(|&(_, us)| std::cmp::Reverse(us));
    let other_str = if other_items.is_empty() {
        "-".to_owned()
    } else {
        other_items
            .iter()
            .take(5)
            .map(|(n, us)| format!("{n}={:.1}ms", *us as f64 / 1000.0))
            .collect::<Vec<_>>()
            .join(",")
    };

    let ds_note =
        format_dstorage_breakdown(ds_phases, ds_max_read, ds_max_wait, ds_peak_depth, ds_refusals)
            .unwrap_or_default();
    let split_note = format_split_note(
        extras[Extra::PrepSend as usize],
        extras[Extra::FgLock as usize],
    );
    let work_note = format_frame_work(work).unwrap_or_default();
    let [_, _, making, waiting] = crate::pipeline::host_counts();
    let frame = crate::frame::current();
    tracing::warn!(
        target: "larp_gpu::hitch",
        "hitch frame={frame} t_ms={now_unix_ms} dt_ms={dt_ms:.1} draws={draws_delta} submits={submits} \
         submit_ms={:.1} present_ms={:.1} (copy={:.1} call={:.1}) gap_ms={:.1}{split_note} \
         settle={settles}/{:.1}ms({}) pso={making}/{waiting} \
         stages=[{stages_str}] waits=[{waits_str}] other=[{other_str}]{ds_note}{work_note}",
        submit_us as f64 / 1000.0,
        present_us as f64 / 1000.0,
        present_copy_us as f64 / 1000.0,
        present_call_us as f64 / 1000.0,
        gap_us as f64 / 1000.0,
        settle_us as f64 / 1000.0,
        format_why_mask(why_mask),
    );

    (now_unix_ms, draws_delta)
}

/// Logs a machine-parseable 5-second true frame-time percentile line (always on)
/// and forwards exact frame samples to `LARP_FRAME_TIMES_FILE` if configured.
#[cold]
#[inline(never)]
pub(crate) fn report_intervals(samples: &[(u64, u32, u64)]) {
    if samples.len() >= 2 {
        let mut us: Vec<u32> = samples.iter().map(|s| s.1).collect();
        let sum_us: u64 = us.iter().map(|&v| u64::from(v)).sum();
        let over33 = us.iter().filter(|&&v| v >= 33_000).count();
        let over100 = us.iter().filter(|&&v| v >= 100_000).count();
        let over250 = us.iter().filter(|&&v| v >= 250_000).count();
        us.sort_unstable();
        let n = us.len();
        let at = |share: f64| f64::from(us[((n - 1) as f64 * share).round() as usize]) / 1000.0;
        let avg_fps = if sum_us > 0 { n as f64 * 1_000_000.0 / sum_us as f64 } else { 0.0 };
        let mean_slowest = |share: f64| {
            let k = ((n as f64 * share).ceil() as usize).max(1).min(n);
            let sum: u64 = us[n - k..].iter().map(|&v| u64::from(v)).sum();
            sum as f64 / k as f64 / 1000.0
        };
        let low1_ms = mean_slowest(0.01);
        let low01_ms = mean_slowest(0.001);
        let low1_fps = if low1_ms > 0.0 { 1000.0 / low1_ms } else { 0.0 };
        let low01_fps = if low01_ms > 0.0 { 1000.0 / low01_ms } else { 0.0 };
        tracing::info!(
            target: "larp_gpu::frame_times",
            "frames={n} avg_fps={avg_fps:.1} med_ms={:.1} p95_ms={:.1} p99_ms={:.1} \
             low1_fps={low1_fps:.1} low01_fps={low01_fps:.1} worst_ms={:.1} \
             over33={over33} over100={over100} over250={over250}",
            at(0.5),
            at(0.95),
            at(0.99),
            at(1.0),
        );
    }
    if !samples.is_empty()
        && let Some(tx) = csv_sender()
    {
        let _ = tx.send(samples.to_vec());
    }
}

/// Compact 1-line `>50 ms` hitch attribution formatter (adapted from `20-tequila 63255c78`,
/// strictly attribution-only — zero sleep lending). Rate-limited to one line per `500 ms`.
const HITCH_ATTR_MIN_DT_US: u64 = 50_000;
const HITCH_ATTR_MIN_OVER_USUAL_US: u64 = 15_000;
const HITCH_ATTR_RATE_LIMIT_US: u64 = 500_000;
const HITCH_ATTR_PERIODS: usize = 32;

static HITCH_ATTR_EMITTED: AtomicU64 = AtomicU64::new(0);
static HITCH_ATTR_STATE: std::sync::Mutex<HitchAttrState> =
    std::sync::Mutex::new(HitchAttrState::new());

struct HitchAttrState {
    periods: [u64; HITCH_ATTR_PERIODS],
    len: usize,
    next: usize,
    last_log_us: Option<u64>,
}

impl HitchAttrState {
    const fn new() -> Self {
        Self {
            periods: [0; HITCH_ATTR_PERIODS],
            len: 0,
            next: 0,
            last_log_us: None,
        }
    }

    fn median_us(&self) -> u64 {
        if self.len == 0 {
            return 0;
        }
        let mut buf = [0u64; HITCH_ATTR_PERIODS];
        buf[..self.len].copy_from_slice(&self.periods[..self.len]);
        let slice = &mut buf[..self.len];
        slice.sort_unstable();
        slice[self.len / 2]
    }

    fn push(&mut self, dt_us: u64) {
        if dt_us == 0 {
            return;
        }
        self.periods[self.next] = dt_us;
        self.next = (self.next + 1) % HITCH_ATTR_PERIODS;
        if self.len < HITCH_ATTR_PERIODS {
            self.len += 1;
        }
    }

    fn allow_log(&mut self, at_us: u64) -> bool {
        let ok = self
            .last_log_us
            .is_none_or(|prev| at_us.saturating_sub(prev) >= HITCH_ATTR_RATE_LIMIT_US);
        if ok {
            self.last_log_us = Some(at_us);
        }
        ok
    }
}

#[cold]
#[inline(never)]
fn format_hitch_attribution(
    frame: u64,
    dt_us: u64,
    usual_us: u64,
    submit_us: u64,
    sleep_us: u64,
    wait_us: u64,
) -> Option<String> {
    if dt_us < HITCH_ATTR_MIN_DT_US
        || usual_us == 0
        || dt_us <= usual_us.saturating_mul(3) / 2
        || dt_us < usual_us.saturating_add(HITCH_ATTR_MIN_OVER_USUAL_US)
    {
        return None;
    }
    let dry_us = sleep_us.saturating_add(wait_us).min(dt_us);
    let gpu_worked_us = dt_us.saturating_sub(dry_us);
    let ms = |us: u64| us as f64 / 1000.0;
    Some(format!(
        "hitch_attr frame={frame} dt_ms={:.1} usual_ms={:.1} gpu_worked_ms={:.1} dry_idle_ms={:.1} engine_tick_ms={:.1} driver_sleep_ms={:.1} render_wait_ms={:.1}",
        ms(dt_us),
        ms(usual_us),
        ms(gpu_worked_us),
        ms(dry_us),
        ms(submit_us),
        ms(sleep_us),
        ms(wait_us),
    ))
}

/// Stage 0 counter: total 1-line `hitch_attr` warnings emitted in this process.
#[allow(dead_code)]
pub(crate) fn hitch_attr_emitted() -> u64 {
    HITCH_ATTR_EMITTED.load(Relaxed)
}

/// Triggers an immediate empty flush batch on the frame-time CSV writer thread
/// (used right before clean auto-exit on benchmark tour completion).
#[cold]
#[inline(never)]
pub(crate) fn flush_csv_now() {
    if let Some(tx) = CSV_TX.get().and_then(Option::as_ref) {
        let _ = tx.send(Vec::new());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dstorage_breakdown_formats_non_zero_metrics_only() {
        assert_eq!(format_dstorage_breakdown([0; 4], 0, 0, 0, 0), None);
        let s = format_dstorage_breakdown([1500, 2500, 500, 3000], 1200, 4000, 7, 2)
            .expect("non-empty breakdown");
        assert!(s.contains("read=1.5ms"));
        assert!(s.contains("max_r=1.2ms"));
        assert!(s.contains("decode=2.5ms"));
        assert!(s.contains("write=0.5ms"));
        assert!(s.contains("mips=3.0ms"));
        assert!(s.contains("max_w=4.0ms"));
        assert!(s.contains("depth=7"));
        assert!(s.contains("refuse=2"));
    }

    #[test]
    fn frame_work_counters_accumulate_drain_and_format() {
        let _ = take_frame_work();
        add_rt_built(3);
        add_rt_decoded(11);
        add_tex_made(5);
        add_rt_cpu_us(1250);
        let snap = take_frame_work();
        assert_eq!(snap, (3, 11, 5, 1250));
        assert_eq!(take_frame_work(), (0, 0, 0, 0));
        assert_eq!(format_frame_work((0, 0, 0, 0)), None);
        assert_eq!(
            format_frame_work(snap).as_deref(),
            Some(" work=[rt_built=3,rt_decoded=11,tex_made=5,rt_cpu=1.25ms]")
        );
    }

    #[test]
    fn slow_call_boot_gate_waits_for_world_frame() {
        assert!(!world_rendering_started(0));
        assert!(world_rendering_started(1));
        assert!(world_rendering_started(42));
    }

    #[test]
    fn extra_reflex_sleep_does_not_emit_slow_call() {
        assert!(!extra_triggers_slow_call(Extra::ReflexSleep));
        assert!(!extra_triggers_slow_call(Extra::PresentTotal));
        assert!(!extra_triggers_slow_call(Extra::SubmitTotal));
        assert!(extra_triggers_slow_call(Extra::DstorageWait));
        assert!(extra_triggers_slow_call(Extra::CreateHeap));
        assert!(extra_triggers_slow_call(Extra::FrameWait));
        assert!(extra_triggers_slow_call(Extra::PrepSend));
        assert!(extra_triggers_slow_call(Extra::FgLock));
    }

    #[test]
    fn prep_send_and_fg_lock_split_formats_only_when_nonzero() {
        assert_eq!(format_split_note(0, 0), "");
        assert_eq!(
            format_split_note(2350, 750),
            " prep_send_ms=2.35 fg_lock_ms=0.75"
        );
    }

    #[test]
    fn hitch_attribution_formats_compact_line_and_rate_limits_500ms() {
        assert_eq!(format_hitch_attribution(8, 49_999, 16_667, 5_000, 1_000, 500), None);
        assert_eq!(format_hitch_attribution(8, 55_000, 45_000, 5_000, 1_000, 500), None);
        let line = format_hitch_attribution(42, 90_000, 20_000, 14_500, 20_000, 10_000).unwrap();
        assert_eq!(
            line,
            "hitch_attr frame=42 dt_ms=90.0 usual_ms=20.0 gpu_worked_ms=60.0 dry_idle_ms=30.0 engine_tick_ms=14.5 driver_sleep_ms=20.0 render_wait_ms=10.0"
        );
        let mut st = HitchAttrState::new();
        assert_eq!(st.median_us(), 0);
        st.push(16_000);
        st.push(17_000);
        st.push(16_500);
        assert_eq!(st.median_us(), 16_500);
        assert!(st.allow_log(1_000));
        assert!(!st.allow_log(400_000));
        assert!(st.allow_log(501_000));
    }
}
