//! Intel `libxess_fg.dll` multi-frame pacing.
//!
//! Above 2x the provider's own present loop hands every generated frame to
//! the swap chain back to back and only schedules the burst's last frame, so
//! the extra pictures arrive as one clump followed by a gap. This ports the
//! pacing engine from `60-vodka-rdna` `a757f2b` / OptiScaler / AMD-NR's
//! `XeFGPacing.h` (Coldwood1026, GPL-3.0-or-later): the 16-byte present,
//! scheduler and deadline thunks of the known 1.3.1.78 build are redirected so
//! each generated frame is scheduled (or, when the provider's scheduler is
//! dormant, wall-clock paced) on its own time slot. 2x never enters the pacing
//! paths and is left untouched. `LARP_XESS_UNLOCK` stays opt-in OFF.

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::ptr::{self, null_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const PRESENT_THUNK_RVA: u32 = 0x25C0;
const NATIVE_PRESENT_RVA: u32 = 0x21F730;
const PACED_CALLER_RVA: u32 = 0x2202ED;
const LAST_FRAME_CALLER_RVA: u32 = 0x220467;
const LIMITER_ENABLED_OFFSET: usize = 0x340;
const BURST_LIMITER_FIELD: usize = 0x28;
const SCHED_THUNK_RVA: u32 = 0x3100;
const SCHED_FN_RVA: u32 = 0x21EE30;
const BURST_GATE_OFFSET: usize = 0xC0;
const SCHED_LIMITER_OFFSET: usize = 0x340;
const SCHED_ENABLE_OFFSET: usize = 0x341;
const RING_SNAPSHOT_FN_RVA: u32 = 0x224CF0;
const RING_OFFSET: usize = 0x168;
const TIMESTAMP_THUNK_RVA: u32 = 0x3430;
const TIMESTAMP_FN_RVA: u32 = 0x224B30;
const RING_MEASURED_OFFSET: usize = 0x1B8;

const THUNK_SIZE: usize = 16;

const TIMESTAMP_THUNK_EXPECTED: [u8; THUNK_SIZE] = [
    0xE9, 0xFB, 0x16, 0x22, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
];
const SCHED_THUNK_EXPECTED: [u8; THUNK_SIZE] = [
    0xE9, 0x2B, 0xBD, 0x21, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
];
const PRESENT_THUNK_EXPECTED: [u8; THUNK_SIZE] = [
    0xE9, 0x6B, 0xD1, 0x21, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
];

const SAMPLE_COUNT: usize = 15;
const SCHED_LOG_LIMIT: i32 = 12;
const STATS_WINDOW_NS: i64 = 5_000_000_000;
/// A gap between two burst starts longer than this (under 4 real frames a
/// second) is a stall (loading, alt-tab, a hitch), not a frame: it is not
/// taken as a sample, so the pacing does not stretch the next bursts by it
/// (`60-vodka-rdna 88afe4a`).
const MAX_PERIOD_NS: i64 = 250_000_000;

type PresentFn = unsafe extern "system" fn(*mut c_void, u32, u32, u64, *mut c_void, *mut c_void, u64) -> i64;
type SchedFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u8, *mut c_void, u32) -> u8;
type RingSnapshotFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void;
type TimestampFn = unsafe extern "system" fn(*mut c_void, *mut i64, *mut c_void, *mut c_void, u32, u32) -> *mut c_void;

/// Cross-thread values: the render thread reads the render estimate and logs
/// what it fed the provider while the present thread updates the estimate.
static RENDER_TIME_NS: AtomicI64 = AtomicI64::new(0);
static FED_FRAME_TIME_BITS: AtomicU64 = AtomicU64::new(0);

struct State {
    base: usize,
    native_present: Option<PresentFn>,
    enabled: bool,
    freq: i64,
    last_burst_qpc: i64,
    period_ns: i64,
    interval_qpc: i64,
    target_qpc: i64,
    samples: [i64; SAMPLE_COUNT],
    sample_count: i32,
    sample_pos: i32,
    paced_frames: i64,
    paced_bursts: i64,
    logged_first_burst: bool,
    sched_native: Option<SchedFn>,
    ring_snapshot: Option<RingSnapshotFn>,
    sched_logged: i32,
    sched_last_index: u64,
    sched_calls: i64,
    sched_refused: i64,
    sched_wait_qpc: i64,
    last_multiplier: i64,
    burst_block_qpc: i64,
    ts_native: Option<TimestampFn>,
    ring: *mut u8,
    next_deadline_ns: i64,
    burst_step_ns: i64,
    last_ts_index: u32,
    last_ts_count_plus1: u32,
    ts_calls: i64,
    ts_rebased: i64,
    ts_clamped: i64,
    last_paced_qpc: i64,
    gap_sum_qpc: i64,
    gap_min_qpc: i64,
    gap_max_qpc: i64,
    gap_count: i32,
    stats_deadline: i64,
}

impl State {
    const fn new() -> State {
        State {
            base: 0,
            native_present: None,
            enabled: false,
            freq: 0,
            last_burst_qpc: 0,
            period_ns: 0,
            interval_qpc: 0,
            target_qpc: 0,
            samples: [0; SAMPLE_COUNT],
            sample_count: 0,
            sample_pos: 0,
            paced_frames: 0,
            paced_bursts: 0,
            logged_first_burst: false,
            sched_native: None,
            ring_snapshot: None,
            sched_logged: 0,
            sched_last_index: u64::MAX,
            sched_calls: 0,
            sched_refused: 0,
            sched_wait_qpc: 0,
            last_multiplier: 0,
            burst_block_qpc: 0,
            ts_native: None,
            ring: null_mut(),
            next_deadline_ns: 0,
            burst_step_ns: 0,
            last_ts_index: 0,
            last_ts_count_plus1: 0,
            ts_calls: 0,
            ts_rebased: 0,
            ts_clamped: 0,
            last_paced_qpc: 0,
            gap_sum_qpc: 0,
            gap_min_qpc: 0,
            gap_max_qpc: 0,
            gap_count: 0,
            stats_deadline: 0,
        }
    }
}

struct SyncCell(UnsafeCell<State>);

// SAFETY: the provider's present thread owns the pacing loop; the render
// thread only touches the atomics above.
unsafe impl Sync for SyncCell {}

static STATE: SyncCell = SyncCell(UnsafeCell::new(State::new()));

fn state_ptr() -> *mut State {
    STATE.0.get()
}

fn enabled_for(raw: Option<&str>) -> bool {
    !matches!(
        raw.unwrap_or_default().trim().to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "no"
    )
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("LARP_XESS_FG_PACING").ok().as_deref()))
}

/// What the frames actually did, as opposed to what the pacing asked them to
/// do. Shared by both pacing paths so the numbers stay comparable.
unsafe fn record_gap(s: &mut State, end_qpc: i64) {
    if s.last_paced_qpc != 0 {
        let gap = end_qpc - s.last_paced_qpc;
        s.gap_sum_qpc += gap;
        if s.gap_count == 0 || gap < s.gap_min_qpc {
            s.gap_min_qpc = gap;
        }
        if gap > s.gap_max_qpc {
            s.gap_max_qpc = gap;
        }
        s.gap_count += 1;
    }
    s.last_paced_qpc = end_qpc;

    if s.stats_deadline == 0 {
        reset_stats(s, end_qpc);
    } else if end_qpc >= s.stats_deadline {
        report_stats(s);
        reset_stats(s, end_qpc);
    }
}

fn reset_stats(s: &mut State, now_qpc: i64) {
    s.gap_sum_qpc = 0;
    s.gap_min_qpc = 0;
    s.gap_max_qpc = 0;
    s.gap_count = 0;
    s.stats_deadline = now_qpc + qpc_from_ns(s.freq, STATS_WINDOW_NS);
}

fn report_stats(s: &State) {
    if s.gap_count <= 0 {
        return;
    }
    let fed = f64::from_bits(FED_FRAME_TIME_BITS.load(Relaxed));
    let period_ns = s.period_ns;
    tracing::info!(
        "XeFG pacing: {}X, real frame {:.2} ms ({:.1} fps), target {:.2} ms/frame; gap {:.2} avg / {:.2} min / {:.2} max ms over {} frames; scheduler {} calls, {} refused, {:.2} ms avg inside; deadlines {} calls, {} rebased, {} clamped; render-est {:.2} ms, fed {:.2} ms",
        s.last_multiplier,
        period_ns as f64 / 1_000_000.0,
        if period_ns > 0 { 1e9 / period_ns as f64 } else { 0.0 },
        ms_from_qpc(s.freq, s.interval_qpc),
        ms_from_qpc(s.freq, s.gap_sum_qpc / i64::from(s.gap_count)),
        ms_from_qpc(s.freq, s.gap_min_qpc),
        ms_from_qpc(s.freq, s.gap_max_qpc),
        s.gap_count,
        s.sched_calls,
        s.sched_refused,
        if s.sched_calls > 0 { ms_from_qpc(s.freq, s.sched_wait_qpc / s.sched_calls) } else { 0.0 },
        s.ts_calls,
        s.ts_rebased,
        s.ts_clamped,
        RENDER_TIME_NS.load(Relaxed) as f64 / 1_000_000.0,
        fed,
    );
}

fn push_period(s: &mut State, ns: i64) {
    if ns <= 0 || ns > MAX_PERIOD_NS {
        return;
    }
    s.samples[s.sample_pos as usize] = ns;
    s.sample_pos = (s.sample_pos + 1) % SAMPLE_COUNT as i32;
    if s.sample_count < SAMPLE_COUNT as i32 {
        s.sample_count += 1;
    }
    let count = s.sample_count as usize;
    let mut sorted = [0i64; SAMPLE_COUNT];
    sorted[..count].copy_from_slice(&s.samples[..count]);
    for i in 1..count {
        let key = sorted[i];
        let mut j = i as isize - 1;
        while j >= 0 && sorted[j as usize] > key {
            sorted[(j + 1) as usize] = sorted[j as usize];
            j -= 1;
        }
        sorted[(j + 1) as usize] = key;
    }
    s.period_ns = sorted[count / 2];
}

/// Burst bookkeeping, shared by both pacing paths: the gap between two burst
/// starts is one real frame, and the median of recent ones divided by the
/// multiplier is the interval they are both aiming at.
unsafe fn note_frame(s: &mut State, index: u64, count: u64, now_qpc: i64) {
    if index > 1 {
        return;
    }
    if s.last_burst_qpc != 0 {
        let period = ns_from_qpc(s.freq, now_qpc - s.last_burst_qpc);
        push_period(s, period);
    }
    if s.period_ns > 0 {
        let block_ns = ns_from_qpc(s.freq, s.burst_block_qpc);
        let render_ns = if s.period_ns > block_ns { s.period_ns - block_ns } else { 0 };
        RENDER_TIME_NS.store(render_ns, Relaxed);
    }
    s.burst_block_qpc = 0;
    s.last_burst_qpc = now_qpc;
    s.paced_bursts += 1;
    if s.period_ns > 0 && s.freq > 0 {
        s.interval_qpc = qpc_from_ns(s.freq, s.period_ns / (count as i64 + 1));
    }
}

fn wait_until(freq: i64, target_qpc: i64) {
    let mut now = now_qpc();
    let yield_below = qpc_from_ns(freq, 200_000);
    while now < target_qpc {
        if target_qpc - now > yield_below {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
        now = now_qpc();
    }
}

/// When generated frame `index` (1..=`count`) of the burst that started at
/// `burst_qpc` should go out (`60-vodka-rdna 88afe4a`). On time it is its own
/// slot, `index` intervals after the burst start. Late (the provider's work
/// ran past the slot), the frames left are spread evenly up to the last frame's
/// slot instead of bursting back-to-back.
fn slot_target(
    freq: i64,
    burst_qpc: i64,
    now_qpc: i64,
    period_ns: i64,
    index: u64,
    count: u64,
) -> i64 {
    let mult = count as i64 + 1;
    let interval_qpc = qpc_from_ns(freq, period_ns / mult);
    let ideal = burst_qpc.saturating_add(interval_qpc.saturating_mul(index as i64));
    if ideal >= now_qpc {
        return ideal;
    }
    let last_slot = burst_qpc.saturating_add(qpc_from_ns(freq, period_ns));
    if last_slot <= now_qpc {
        return now_qpc;
    }
    let remaining_frames = mult - index as i64;
    if remaining_frames <= 1 {
        return last_slot;
    }
    let spread = (last_slot - now_qpc) / remaining_frames;
    now_qpc.saturating_add(spread).min(last_slot)
}

/// Wall-clock pacing fallback, used when the provider's scheduler is dormant.
/// `index` is the frame's position in the burst (0 is the real frame, the loop
/// presents 1..count-1) and `count` is the number of generated frames.
unsafe fn pace_frame(index: u64, count: u64) {
    let multiplier = count as i64 + 1;
    // 2x is what the provider already schedules correctly, and it is the only
    // setting where this block is bypassed anyway.
    if multiplier <= 2 {
        return;
    }

    let now = now_qpc();
    let s = unsafe { &mut *state_ptr() };
    unsafe { note_frame(s, index, count, now) };

    if index <= 1 {
        // Nothing to pace against until a whole real frame has been seen.
        if s.period_ns <= 0 || s.interval_qpc <= 0 {
            return;
        }
        s.target_qpc = slot_target(s.freq, s.last_burst_qpc, now, s.period_ns, index, count);
        if !s.logged_first_burst {
            s.logged_first_burst = true;
            tracing::info!(
                "XeFG pacing: {}X, real frame {:.3} ms -> {:.3} ms per generated frame",
                multiplier,
                s.period_ns as f64 / 1_000_000.0,
                (s.period_ns / multiplier) as f64 / 1_000_000.0,
            );
        }
    } else {
        if s.period_ns <= 0 || s.interval_qpc <= 0 {
            return;
        }
        s.target_qpc = slot_target(s.freq, s.last_burst_qpc, now, s.period_ns, index, count);
    }

    // If a hitch has already put us a whole frame behind, give up on this
    // burst rather than stalling the present thread trying to catch up.
    let latest = now.saturating_add(qpc_from_ns(s.freq, s.period_ns));
    if s.target_qpc > latest {
        s.target_qpc = latest;
    }

    wait_until(s.freq, s.target_qpc);
    s.paced_frames += 1;

    let end = now_qpc();
    unsafe { record_gap(s, end) };
}

/// Hands one generated frame to the provider's own scheduler.
unsafe fn schedule_frame(ctx: *mut c_void, burst: *const u8, index: u64) {
    let (ring, snapshot, sched, freq) = unsafe {
        let s = &mut *state_ptr();
        s.ring = (ctx as *mut u8).add(RING_OFFSET);
        (s.ring, s.ring_snapshot, s.sched_native, s.freq)
    };
    let (Some(snapshot), Some(sched)) = (snapshot, sched) else {
        return;
    };

    let mut timing = [0u8; 0x20];
    unsafe { snapshot(ring.cast(), timing.as_mut_ptr().cast()) };

    let gate = unsafe { *burst.add(BURST_GATE_OFFSET) & 1 };
    let count = unsafe { read_unaligned(burst.add(8).cast::<u64>()) };
    let before = now_qpc();
    {
        let s = unsafe { &mut *state_ptr() };
        unsafe { note_frame(s, index, count, before) };
    }

    let scheduled = unsafe { sched(ctx, burst.cast_mut().cast(), gate, timing.as_mut_ptr().cast(), index as u32) };
    let after = now_qpc();

    let s = unsafe { &mut *state_ptr() };
    s.sched_calls += 1;
    if scheduled == 0 {
        s.sched_refused += 1;
    }
    s.sched_wait_qpc += after - before;
    s.burst_block_qpc += after - before;

    if s.sched_logged < SCHED_LOG_LIMIT && index != s.sched_last_index {
        s.sched_last_index = index;
        s.sched_logged += 1;
        let ctx_bytes = ctx as *const u8;
        let limiter = unsafe { *ctx_bytes.add(SCHED_LIMITER_OFFSET) };
        let enable = unsafe { *ctx_bytes.add(SCHED_ENABLE_OFFSET) };
        let samples = unsafe { read_unaligned(timing.as_ptr().cast::<u64>()) };
        let median = unsafe { read_unaligned(timing.as_ptr().add(8).cast::<i64>()) };
        tracing::info!(
            "XeFG pacing: frame {}/{} -> {} in {:.3} ms (ctx+0x340 {} ctx+0x341 {}, ring {} samples, median {})",
            index,
            count + 1,
            if scheduled != 0 { "scheduled" } else { "REFUSED" },
            ms_from_qpc(freq, after - before),
            limiter,
            enable,
            samples,
            median,
        );
    }
    unsafe { record_gap(s, after) };
}

/// The provider's limiter already holds the burst's last frame back under
/// these conditions, so we must not hold it back a second time.
fn provider_paces_last_frame(ctx: *mut c_void, burst: *const u8, count: u64) -> bool {
    if count <= 2 {
        return false;
    }
    let ctx_bytes = ctx as *const u8;
    // SAFETY: both pointers are inside the provider's live context/burst.
    unsafe {
        *ctx_bytes.add(LIMITER_ENABLED_OFFSET) != 0
            && read_unaligned(burst.add(BURST_LIMITER_FIELD).cast::<u32>()) == 0
    }
}

fn scheduler_usable(ctx: *mut c_void) -> bool {
    let ctx_bytes = ctx as *const u8;
    // SAFETY: the provider's context is alive during its own present.
    unsafe {
        *ctx_bytes.add(SCHED_LIMITER_OFFSET) == 0 && *ctx_bytes.add(SCHED_ENABLE_OFFSET) != 0
    }
}

/// Called from the present thunk: paces the burst loop's generated frames and
/// the post-loop last frame, leaving every other caller untouched.
unsafe fn try_pace(ctx: *mut c_void, arg5: *mut c_void, arg6: *mut c_void, arg7: u64, is_last: bool) {
    if arg5.is_null() {
        return;
    }

    // arg7 is 1 for the loop's presents and 0 for the last one; anything else
    // is not a call this hook should be touching. Only the low byte is written.
    let flag = arg7 as u8;
    if (flag == 1) == is_last {
        return;
    }

    let burst = unsafe { (arg5 as *const u8).offset(-0x38) };
    let count = unsafe { read_unaligned(burst.add(8).cast::<u64>()) };
    if !(1..=5).contains(&count) {
        return;
    }

    let mut index = count;
    if !is_last {
        let frames = unsafe { read_unaligned(burst.cast::<*const u8>()) };
        if frames.is_null() || (arg6 as usize) < (frames as usize) {
            return;
        }
        let offset = arg6 as usize - frames as usize;
        if offset % 8 != 0 {
            return;
        }
        index = (offset / 8) as u64;
        // The loop presents frames 1..count-1.
        if index < 1 || index >= count {
            return;
        }
    }

    {
        let s = unsafe { &mut *state_ptr() };
        s.last_multiplier = count as i64 + 1;
    }

    let scheduler_live = unsafe { (*state_ptr()).sched_native.is_some() } && scheduler_usable(ctx);
    if scheduler_live {
        // The provider's own call keeps the last frame; only the loop's
        // frames need the missing schedule call.
        if !is_last {
            unsafe { schedule_frame(ctx, burst, index) };
        }
        return;
    }

    if is_last && provider_paces_last_frame(ctx, burst, count) {
        return;
    }
    unsafe { pace_frame(index, count) };
}

/// Provider's deadline arithmetic (`0x3430 -> 0x224B30`). The provider only
/// anchors `index == 1` and clamps the step; this rewrites the out pointer so
/// every frame of a burst steps by `median / (count + 1)`.
unsafe extern "system" fn ts_detour(
    a1: *mut c_void,
    out: *mut i64,
    lookup: *mut c_void,
    timing: *mut c_void,
    index: u32,
    count_plus1: u32,
) -> *mut c_void {
    let native = unsafe { (*state_ptr()).ts_native };
    let result = match native {
        Some(f) => unsafe { f(a1, out, lookup, timing, index, count_plus1) },
        None => return out.cast(),
    };

    if out.is_null() || timing.is_null() || index == 0 || index > 5 || count_plus1 < 2 {
        return result;
    }

    let median = unsafe { read_unaligned((timing as *const u8).add(8).cast::<i64>()) };
    let unit = median / i64::from(count_plus1);
    if unit <= 0 {
        return result;
    }

    let s = unsafe { &mut *state_ptr() };
    s.ts_calls += 1;

    let fresh = index == 1 || index <= s.last_ts_index || count_plus1 != s.last_ts_count_plus1;
    if fresh {
        let mut native_unit = unit;
        if !s.ring.is_null() {
            let mut f = unsafe { read_unaligned(s.ring.add(RING_MEASURED_OFFSET).cast::<f32>()) };
            if !(f >= 0.125f32) || f > 500.0f32 {
                f = 500.0f32;
            }
            let f_ns = (f * 1_000_000.0f32) as i64;
            let clamped_unit = f_ns / i64::from(count_plus1);
            if clamped_unit < native_unit {
                native_unit = clamped_unit;
                s.ts_clamped += 1;
            }
        }
        let native_out = unsafe { *out };
        s.next_deadline_ns = native_out + i64::from(index) * (unit - native_unit);
        s.burst_step_ns = unit;
        s.ts_rebased += 1;
    } else {
        s.next_deadline_ns += s.burst_step_ns;
    }

    s.last_ts_index = index;
    s.last_ts_count_plus1 = count_plus1;
    unsafe { *out = s.next_deadline_ns };
    result
}

// `.pdata`-registered x64 entry thunk (replacing the unwind-less naked
// wrapper): captures the caller return address at `[rsp]` before any prologue
// mutates it, allocates a 0x48-byte Win64 call frame with exact SEH unwind
// metadata (`.seh_stackalloc 0x48`, keeping `rsp % 16 == 0` across the call
// so Windows SEH, ETW stackwalks, and crash dumps unwind cleanly), and
// forwards `caller` plus all 7 present arguments to `present_detour_impl`.
// The thunk is a plain `call`, so `[rsp]` at entry is the call site
// (`0x2202ED`, `0x220467`, or one of the two other callers).
core::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl larp_xepacing_present_detour",
    ".def larp_xepacing_present_detour; .scl 2; .type 32; .endef",
    ".seh_proc larp_xepacing_present_detour",
    "larp_xepacing_present_detour:",
    "sub rsp, 0x48",
    ".seh_stackalloc 0x48",
    ".seh_endprologue",
    "mov r10, r9",
    "mov r11, r8",
    "mov rax, rdx",
    "mov rdx, rcx",
    "mov rcx, [rsp+0x48]",
    "mov r8, rax",
    "mov r9, r11",
    "mov [rsp+0x20], r10",
    "mov rax, [rsp+0x70]",
    "mov [rsp+0x28], rax",
    "mov rax, [rsp+0x78]",
    "mov [rsp+0x30], rax",
    "mov rax, [rsp+0x80]",
    "mov [rsp+0x38], rax",
    "call {helper}",
    "add rsp, 0x48",
    "ret",
    ".seh_endproc",
    helper = sym present_detour_impl,
);

unsafe extern "system" {
    fn larp_xepacing_present_detour(
        ctx: *mut c_void,
        a2: u32,
        a3: u32,
        a4: u64,
        arg5: *mut c_void,
        arg6: *mut c_void,
        arg7: u64,
    ) -> i64;
}

unsafe extern "system" fn present_detour_impl(
    caller: usize,
    ctx: *mut c_void,
    a2: u32,
    a3: u32,
    a4: u64,
    arg5: *mut c_void,
    arg6: *mut c_void,
    arg7: u64,
) -> i64 {
    let (enabled, base, native) = unsafe {
        let s = &mut *state_ptr();
        (s.enabled, s.base, s.native_present)
    };
    if enabled {
        if caller == base.wrapping_add(PACED_CALLER_RVA as usize) {
            unsafe { try_pace(ctx, arg5, arg6, arg7, false) };
        } else if caller == base.wrapping_add(LAST_FRAME_CALLER_RVA as usize) {
            unsafe { try_pace(ctx, arg5, arg6, arg7, true) };
        }
    }
    match native {
        Some(f) => unsafe { f(ctx, a2, a3, a4, arg5, arg6, arg7) },
        None => 0,
    }
}

fn write_verified(dst: *mut u8, bytes: &[u8]) -> bool {
    let mut old = 0u32;
    // SAFETY: the caller verified `dst..dst+len` is inside the loaded module.
    unsafe {
        if VirtualProtect(dst.cast(), bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        FlushInstructionCache(GetCurrentProcess(), dst.cast(), bytes.len());
        let mut ignored = 0u32;
        VirtualProtect(dst.cast(), bytes.len(), old, &mut ignored);
        std::slice::from_raw_parts(dst, bytes.len()) == bytes
    }
}

/// Redirects one 16 byte thunk slot to `detour`. Every entry of the table has
/// the same shape (a 5 byte E9 rel32 and 11 bytes of int3), so a 14 byte
/// `jmp qword ptr [rip+0]` fits exactly. The slot is checked before writing.
unsafe fn hook_thunk(
    base: *mut u8,
    rva: u32,
    target_rva: u32,
    expected: &[u8; THUNK_SIZE],
    detour: *const c_void,
) -> bool {
    let thunk = unsafe { base.add(rva as usize) };
    let got = unsafe { std::slice::from_raw_parts(thunk, THUNK_SIZE) };
    if got != expected {
        tracing::warn!("XeFG pacing: thunk at {:#x} has unexpected bytes, not hooking", rva);
        return false;
    }
    let mut replacement = [0xCCu8; THUNK_SIZE];
    replacement[0] = 0xFF;
    replacement[1] = 0x25;
    replacement[2..6].fill(0);
    let target = detour as usize as u64;
    replacement[6..14].copy_from_slice(&target.to_le_bytes());
    if !write_verified(thunk, &replacement) {
        tracing::warn!("XeFG pacing: failed to write the thunk at {:#x}", rva);
        return false;
    }
    let _ = target_rva;
    true
}

fn now_qpc() -> i64 {
    let mut v = 0i64;
    // SAFETY: a valid out pointer; KUSER_SHARED_DATA read on Windows.
    unsafe { QueryPerformanceCounter(&mut v) };
    v
}

fn ns_from_qpc(freq: i64, delta: i64) -> i64 {
    if freq > 0 {
        ((i128::from(delta) * 1_000_000_000i128) / i128::from(freq))
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    } else {
        0
    }
}

fn qpc_from_ns(freq: i64, ns: i64) -> i64 {
    if freq > 0 {
        ((i128::from(ns) * i128::from(freq)) / 1_000_000_000i128)
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    } else {
        0
    }
}

fn ms_from_qpc(freq: i64, qpc: i64) -> f64 {
    if freq > 0 { (qpc as f64 * 1000.0) / freq as f64 } else { 0.0 }
}

unsafe fn read_unaligned<T: Copy>(p: *const T) -> T {
    unsafe { ptr::read_unaligned(p) }
}

/// Redirects the provider's present, scheduler and deadline thunks. Safe to
/// call more than once; a mismatch leaves the provider presenting as it did.
pub(crate) fn install(module: *mut c_void) -> bool {
    if !enabled() {
        tracing::info!("XeFG pacing: disabled by LARP_XESS_FG_PACING");
        return false;
    }
    if module.is_null() {
        return false;
    }
    let base = module.cast::<u8>();
    // SAFETY: called once on the startup thread before the provider's context
    // is made or any present runs.
    unsafe {
        let s = &mut *state_ptr();
        if s.enabled {
            return true;
        }
        *s = State::new();
        let mut freq = 0i64;
        if QueryPerformanceFrequency(&mut freq) == 0 || freq <= 0 {
            tracing::warn!("XeFG pacing: no performance counter, not hooking");
            return false;
        }
        s.freq = freq;
        s.base = base as usize;

        s.native_present = Some(std::mem::transmute::<*const c_void, PresentFn>(
            base.add(NATIVE_PRESENT_RVA as usize).cast(),
        ));
        if !hook_thunk(
            base,
            PRESENT_THUNK_RVA,
            NATIVE_PRESENT_RVA,
            &PRESENT_THUNK_EXPECTED,
            larp_xepacing_present_detour as *const () as *const c_void,
        ) {
            s.native_present = None;
            return false;
        }
        tracing::info!(
            "XeFG pacing: generated frames are paced above 2X (thunk {:#x} -> {:#x})",
            PRESENT_THUNK_RVA,
            larp_xepacing_present_detour as *const () as usize,
        );

        // The scheduler is reached directly at 0x21EE30; verify its thunk is
        // the build we expect before trusting the burst layout, otherwise the
        // wall clock fallback paces the frames instead.
        let sched_ok = std::slice::from_raw_parts(base.add(SCHED_THUNK_RVA as usize), THUNK_SIZE)
            == SCHED_THUNK_EXPECTED.as_slice();
        if sched_ok {
            s.sched_native = Some(std::mem::transmute::<*const c_void, SchedFn>(
                base.add(SCHED_FN_RVA as usize).cast(),
            ));
            s.ring_snapshot = Some(std::mem::transmute::<*const c_void, RingSnapshotFn>(
                base.add(RING_SNAPSHOT_FN_RVA as usize).cast(),
            ));
            tracing::info!(
                "XeFG pacing: scheduling every generated frame through the provider's own scheduler (thunk {:#x})",
                SCHED_THUNK_RVA,
            );

            s.ts_native = Some(std::mem::transmute::<*const c_void, TimestampFn>(
                base.add(TIMESTAMP_FN_RVA as usize).cast(),
            ));
            if hook_thunk(
                base,
                TIMESTAMP_THUNK_RVA,
                TIMESTAMP_FN_RVA,
                &TIMESTAMP_THUNK_EXPECTED,
                ts_detour as *const () as *const c_void,
            ) {
                tracing::info!(
                    "XeFG pacing: deadlines come from the burst's own frame interval (thunk {:#x})",
                    TIMESTAMP_THUNK_RVA,
                );
            } else {
                s.ts_native = None;
            }
        } else {
            tracing::warn!(
                "XeFG pacing: scheduler thunk at {:#x} has unexpected bytes; falling back to the wall clock",
                SCHED_THUNK_RVA,
            );
        }

        s.enabled = true;
        true
    }
}

/// Milliseconds of frame the game actually got to render, i.e. the measured
/// real-frame period with this burst's pacing block taken back out. Zero until
/// a burst has been measured, which the caller uses as its fallback signal.
pub(crate) fn render_time_ms() -> f64 {
    let ns = RENDER_TIME_NS.load(Relaxed);
    if ns > 0 { ns as f64 / 1_000_000.0 } else { 0.0 }
}

/// Records the `frameRenderTime` handed to the provider, for the pacing report.
pub(crate) fn note_fed_frame_time(ms: f64) {
    FED_FRAME_TIME_BITS.store(ms.to_bits(), Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    static SAW_CTX: AtomicUsize = AtomicUsize::new(0);
    static SAW_A2: AtomicU64 = AtomicU64::new(0);
    static SAW_A3: AtomicU64 = AtomicU64::new(0);
    static SAW_A4: AtomicU64 = AtomicU64::new(0);
    static SAW_ARG5: AtomicUsize = AtomicUsize::new(0);
    static SAW_ARG6: AtomicUsize = AtomicUsize::new(0);
    static SAW_ARG7: AtomicU64 = AtomicU64::new(0);

    unsafe extern "system" fn mock_present(
        ctx: *mut c_void,
        a2: u32,
        a3: u32,
        a4: u64,
        arg5: *mut c_void,
        arg6: *mut c_void,
        arg7: u64,
    ) -> i64 {
        SAW_CTX.store(ctx as usize, Relaxed);
        SAW_A2.store(a2 as u64, Relaxed);
        SAW_A3.store(a3 as u64, Relaxed);
        SAW_A4.store(a4, Relaxed);
        SAW_ARG5.store(arg5 as usize, Relaxed);
        SAW_ARG6.store(arg6 as usize, Relaxed);
        SAW_ARG7.store(arg7, Relaxed);
        0x1234
    }

    #[test]
    fn pdata_present_detour_forwards_every_argument_and_unwinds() {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;

        // SAFETY: the test drives the global state alone and restores it, and
        // queries the PE image's own `.pdata` table for the thunk symbol.
        unsafe {
            let fn_addr = larp_xepacing_present_detour as *const () as u64;
            let mut image_base = 0u64;
            let entry = RtlLookupFunctionEntry(fn_addr, &mut image_base, null_mut());
            assert!(!entry.is_null(), "larp_xepacing_present_detour must have a registered .pdata entry");
            let rf = *entry;
            let begin = image_base.wrapping_add(u64::from(rf.BeginAddress));
            let end = image_base.wrapping_add(u64::from(rf.EndAddress));
            assert!(fn_addr >= begin && fn_addr < end, "unexpected .pdata range [{begin:#x}, {end:#x}) for {fn_addr:#x}");

            *state_ptr() = State::new();
            (*state_ptr()).native_present = Some(mock_present);
            let ret = larp_xepacing_present_detour(
                0x10 as *mut c_void,
                0x1111,
                0x2222,
                0x3333_4444_5555_6666,
                0x20 as *mut c_void,
                0x30 as *mut c_void,
                0x7777_8888_9999_aaaa,
            );
            *state_ptr() = State::new();
            assert_eq!(ret, 0x1234);
            assert_eq!(SAW_CTX.load(Relaxed), 0x10);
            assert_eq!(SAW_A2.load(Relaxed), 0x1111);
            assert_eq!(SAW_A3.load(Relaxed), 0x2222);
            assert_eq!(SAW_A4.load(Relaxed), 0x3333_4444_5555_6666);
            assert_eq!(SAW_ARG5.load(Relaxed), 0x20);
            assert_eq!(SAW_ARG6.load(Relaxed), 0x30);
            assert_eq!(SAW_ARG7.load(Relaxed), 0x7777_8888_9999_aaaa);
        }
    }

    #[test]
    fn thunk_replacements_are_expected_shape() {
        // The 14 byte absolute jmp fits the 16 byte thunk slots used above 2X.
        let mut replacement = [0xCCu8; THUNK_SIZE];
        replacement[0] = 0xFF;
        replacement[1] = 0x25;
        replacement[2..6].fill(0);
        replacement[6..14].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&replacement[..6], &[0xFF, 0x25, 0, 0, 0, 0]);
        assert_eq!(replacement[14], 0xCC);
    }

    #[test]
    fn qpc_conversions_round_trip() {
        let freq = 10_000_000i64;
        assert_eq!(ns_from_qpc(freq, 100), 10_000);
        assert_eq!(qpc_from_ns(freq, 10_000), 100);
        assert_eq!(ns_from_qpc(0, 100), 0);
        assert_eq!(qpc_from_ns(0, 10_000), 0);
    }

    #[test]
    fn pacing_env_defaults_on_and_honors_disable_values() {
        assert!(enabled_for(None));
        assert!(enabled_for(Some("")));
        assert!(enabled_for(Some("1")));
        assert!(!enabled_for(Some("0")));
        assert!(!enabled_for(Some(" OFF ")));
        assert!(!enabled_for(Some("false")));
        assert!(!enabled_for(Some("no")));
    }

    #[test]
    fn push_period_computes_median_and_ignores_non_positive() {
        let mut s = State::new();
        push_period(&mut s, 0);
        push_period(&mut s, -100);
        push_period(&mut s, MAX_PERIOD_NS + 1);
        assert_eq!(s.sample_count, 0);
        for v in [16_000_000, 100_000_000, 17_000_000] {
            push_period(&mut s, v);
        }
        assert_eq!(s.period_ns, 17_000_000);
    }

    #[test]
    fn qpc_i128_avoids_long_gap_overflow_and_slot_target_spreads_late_frames() {
        let freq = 10_000_000i64;
        // 15 hours in QPC ticks overflows i64 * 1e9 without i128.
        let long_delta = 15 * 3600 * freq;
        assert_eq!(ns_from_qpc(freq, long_delta), 15 * 3600 * 1_000_000_000i64);
        assert_eq!(qpc_from_ns(freq, 15 * 3600 * 1_000_000_000i64), long_delta);

        // On time: 4x burst over 40 ms -> frame 1 at +10 ms, frame 2 at +20 ms.
        let period_ns = 40_000_000i64;
        let t1 = slot_target(freq, 0, qpc_from_ns(freq, 2_000_000), period_ns, 1, 3);
        assert_eq!(ns_from_qpc(freq, t1), 10_000_000);
        // Late: already at 16 ms past burst start, remaining 3 frames spread over 24 ms -> +8 ms.
        let t_late = slot_target(freq, 0, qpc_from_ns(freq, 16_000_000), period_ns, 1, 3);
        assert_eq!(ns_from_qpc(freq, t_late), 24_000_000);
    }
}
