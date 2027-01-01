//! `LARP_PRESENT_QUEUE` (default `auto`: live when Frame Generation is active
//! on a non-hybrid/non-Optimus GPU, else off; set `1`/`verify`/`0` to override):
//! dedicated direct queue for swap-chain `Present` (first-fill texture uploads
//! run on hardware `COPY` DMA instead of a 3rd `DIRECT` queue).
//!
//! Hybrid/Optimus guard (`09-darner eb2c5177` `0x887A002B` device removal):
//! `auto` stays `Off` when multiple hardware DXGI adapters are present and
//! either a laptop/mobile/Max-Q adapter name is detected or a non-primary
//! hardware adapter owns a display output. Explicit `LARP_PRESENT_QUEUE=1`
//! still overrides with a warning.
//!
//! Why: on D3D12, Streamline DLSS Frame Generation blocks the presenting queue
//! until FG execution finishes. Moving the swap chain onto its own direct queue
//! lets the main graphics queue immediately start frame N+1 while the present
//! queue runs FG and presents frame N, synchronized by `hand` (graphics ->
//! present) and `done` (present -> graphics before touching the next back buffer
//! or FG inputs) fences.
//!
//! When unset/0, every hook is a single cached check with zero overhead.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_REMOTE, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
};
use windows::core::Interface;

use larp_rendergraph::overlap::{
    CrossFrameSplitter, EndLedger, ExposureCopyPlan, ExposureWritePlan, ListSide,
    OverlapCounters, OverlapDecision, RR_STEADY_WARMUP_FRAMES, RetiredTwin, SplitBatchPartition,
    SplitSubmitPlan, StaleTwinRestore, SubmitListDesc, TailFinalizeResult, Touch, TwinEntry,
    TwinPlan, TwinRejectReason, TwinSpec,
};

use crate::copyback::exposure::{DeferredExposure, ExposureFlushJob};

use super::Host;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Verify,
    Live,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AdapterInfo {
    luid: (u32, i32),
    dedicated_bytes: u64,
    has_output: bool,
    laptop_name: bool,
    is_software_or_remote: bool,
}

fn is_laptop_adapter_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("laptop")
        || lower.contains("max-q")
        || lower.contains("maxq")
        || lower.contains("mobile")
}

fn is_hybrid_present_risk(adapters: &[AdapterInfo], chosen_luid: Option<(u32, i32)>) -> bool {
    let mut hw_count = 0usize;
    let mut has_laptop_name = false;
    for a in adapters {
        if a.is_software_or_remote {
            continue;
        }
        hw_count += 1;
        if a.laptop_name {
            has_laptop_name = true;
        }
    }
    if hw_count < 2 {
        return false;
    }
    if has_laptop_name {
        return true;
    }
    let primary_luid = chosen_luid.or_else(|| {
        adapters
            .iter()
            .filter(|a| !a.is_software_or_remote)
            .max_by_key(|a| a.dedicated_bytes)
            .map(|a| a.luid)
    });
    primary_luid.is_some_and(|primary| {
        adapters
            .iter()
            .any(|a| !a.is_software_or_remote && a.luid != primary && a.has_output)
    })
}

fn detect_hybrid_gpu() -> bool {
    let chosen_luid = super::chosen_adapter().map(|(_, l)| (l.LowPart, l.HighPart));
    // SAFETY: plain DXGI factory, adapter, and output enumeration.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return false;
    };
    let skip_flags = (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32;
    let mut adapters = Vec::new();
    for index in 0..16u32 {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        let name = String::from_utf16_lossy(&desc.Description);
        let name = name.trim_end_matches('\0');
        let has_output = unsafe { adapter.EnumOutputs(0) }.is_ok();
        adapters.push(AdapterInfo {
            luid: (desc.AdapterLuid.LowPart, desc.AdapterLuid.HighPart),
            dedicated_bytes: desc.DedicatedVideoMemory as u64,
            has_output,
            laptop_name: is_laptop_adapter_name(name),
            is_software_or_remote: desc.Flags & skip_flags != 0,
        });
    }
    is_hybrid_present_risk(&adapters, chosen_luid)
}

fn is_auto(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "" | "auto")
}

fn is_explicit_live(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "live" | "true")
}

fn parse_mode(v: &str, fg_active: bool, hybrid_gpu: bool) -> Option<Mode> {
    match v.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Some(if fg_active && !hybrid_gpu { Mode::Live } else { Mode::Off }),
        "0" | "off" | "false" => Some(Mode::Off),
        "verify" => Some(Mode::Verify),
        "1" | "on" | "live" | "true" => Some(Mode::Live),
        _ => None,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("LARP_PRESENT_QUEUE").unwrap_or_default();
        let fg_active = crate::slfg::ready() || crate::dlssfg::skodar_asked();
        let hybrid_gpu = if (is_auto(&v) && fg_active) || is_explicit_live(&v) {
            detect_hybrid_gpu()
        } else {
            false
        };
        let m = match parse_mode(&v, fg_active, hybrid_gpu) {
            Some(m) => m,
            None => {
                tracing::warn!(value = %v, "LARP_PRESENT_QUEUE: auto, 0, verify, or 1; anything else is off");
                Mode::Off
            }
        };
        if is_auto(&v) && fg_active && hybrid_gpu {
            tracing::info!(
                "present queue (LARP_PRESENT_QUEUE=auto): disabled on hybrid/Optimus GPU to avoid 0x887A002B device removal; set LARP_PRESENT_QUEUE=1 to force"
            );
        } else if m == Mode::Live && hybrid_gpu {
            tracing::warn!(
                "present queue (LARP_PRESENT_QUEUE=1): forced live on hybrid/Optimus GPU (risk of 0x887A002B device removal)"
            );
        }
        if m != Mode::Off {
            tracing::info!(
                mode = ?m,
                "present queue (LARP_PRESENT_QUEUE): {}",
                if m == Mode::Live { "live" } else { "verify (bookkeeping only)" }
            );
        }
        m
    })
}

/// True when `LARP_PRESENT_QUEUE=1` is live.
#[inline]
pub(crate) fn present_live() -> bool {
    mode() == Mode::Live
}

#[inline]
fn present_on() -> bool {
    mode() != Mode::Off
}

// Must-be-zero safety counters.
const Z_PRESENT_EARLY: usize = 0;
const Z_NOT_COMMON: usize = 1;
const Z_CYCLE: usize = 4;
const Z_WRITE_UNWAITED: usize = 5;
static MBZ: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn broke(at: usize, what: std::fmt::Arguments) {
    MBZ[at].fetch_add(1, Relaxed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::error!("present queue (LARP_PRESENT_QUEUE): must-be-zero violated: {what}");
    }
}

struct Side {
    /// Dedicated present queue (native queue for `Wait`/`Signal`), when live + `present`.
    present_queue: Option<ID3D12CommandQueue>,
    /// Queue handed to `CreateSwapChainForHwnd` (Streamline proxy if Streamline is active,
    /// otherwise a clone of `present_queue`).
    swap_chain_queue: Option<ID3D12CommandQueue>,
    /// Signalled on main graphics queue behind the frame's copy; present queue waits before `Present`.
    hand: ID3D12Fence,
    hand_sent: Mutex<u64>,
    /// Signalled on present queue behind each back-buffer copy list (before `Present`);
    /// graphics queue waits on this so `shown`/`over` cannot be overwritten mid-copy,
    /// while `Present` and DLSS-FG run in parallel on `present_queue`.
    copy_done: ID3D12Fence,
    copy_done_sent: AtomicU64,
    /// Signalled on present queue behind each `Present`; main graphics queue waits before touching
    /// FG inputs on the next frame.
    done: ID3D12Fence,
    done_sent: AtomicU64,
    main_waited: AtomicU64,
    /// Guard flag: swap-chain buffer acquired and list not yet sent.
    writing: AtomicBool,
}

// SAFETY: D3D12 queues, fences, allocators, and lists are free-threaded; tiny list reuse is mutex-guarded.
unsafe impl Send for Side {}
unsafe impl Sync for Side {}

fn side(host: &Host) -> Option<&'static Side> {
    if mode() == Mode::Off {
        return None;
    }
    static SIDE: OnceLock<Option<Side>> = OnceLock::new();
    SIDE.get_or_init(|| match make(host) {
        Ok(s) => Some(s),
        Err(e) => {
            tracing::error!(error = %e, "present queue (LARP_PRESENT_QUEUE): init failed; disabled");
            None
        }
    })
    .as_ref()
}

fn make(host: &Host) -> windows::core::Result<Side> {
    let device = &host.device;
    let live = mode() == Mode::Live;
    // SAFETY: plain D3D12 queue & fence creation.
    unsafe {
        let (present_queue, swap_chain_queue) = if live {
            if let Some((proxy, native)) = crate::slfg::create_present_queue() {
                tracing::info!("present queue (LARP_PRESENT_QUEUE=1): created Streamline-proxied present queue");
                (Some(native), Some(proxy))
            } else {
                // Request high priority on the non-SLFG present queue, falling back
                // to normal priority if refused (`09-darner a23088e2`, GPL-3.0-or-later).
                let high = D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                    ..Default::default()
                };
                let (q, priority) = match device.CreateCommandQueue::<ID3D12CommandQueue>(&high) {
                    Ok(q) => (q, "high"),
                    Err(e) => {
                        tracing::debug!(
                            error = %e,
                            "present queue (LARP_PRESENT_QUEUE=1): high-priority queue refused; falling back to normal"
                        );
                        let normal = D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                            ..Default::default()
                        };
                        (device.CreateCommandQueue::<ID3D12CommandQueue>(&normal)?, "normal")
                    }
                };
                tracing::info!(
                    priority,
                    "present queue (LARP_PRESENT_QUEUE=1): created dedicated present queue"
                );
                (Some(q.clone()), Some(q))
            }
        } else {
            (None, None)
        };
        let fence = || device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE);
        tracing::info!(
            present_queue = present_queue.is_some(),
            "present queue (LARP_PRESENT_QUEUE): queues and fences created"
        );
        Ok(Side {
            present_queue,
            swap_chain_queue,
            hand: fence()?,
            hand_sent: Mutex::new(0),
            copy_done: fence()?,
            copy_done_sent: AtomicU64::new(0),
            done: fence()?,
            done_sent: AtomicU64::new(0),
            main_waited: AtomicU64::new(0),
            writing: AtomicBool::new(false),
        })
    }
}

fn wait(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64, issued: u64, what: &str) -> bool {
    if value > issued {
        broke(Z_CYCLE, format_args!("{what}: wait for {value} > signalled {issued}; skipped"));
        return false;
    }
    if super::fence_completed_value(fence) >= value {
        return true;
    }
    // SAFETY: live queue and already-signalled fence value.
    if let Err(e) = unsafe { super::queue_wait(queue, fence, value) } {
        super::fail(format_args!("present queue: {what}: queue.Wait failed ({e})"));
    }
    true
}

#[inline]
fn live_present(s: &Side) -> bool {
    mode() == Mode::Live && s.present_queue.is_some()
}

impl Host {
    /// Queue on which the swap chain should be created when `LARP_PRESENT_QUEUE=1`
    /// (part `present`), returning `None` when disabled so callers use their normal queue.
    pub(crate) fn present_swap_chain_queue(&self) -> Option<ID3D12CommandQueue> {
        if !present_live() {
            return None;
        }
        let q = side(self).and_then(|s| s.swap_chain_queue.clone())?;
        tracing::info!("present queue (LARP_PRESENT_QUEUE=1): swap chain bound to dedicated present queue");
        Some(q)
    }
}

/// Before a list on the graphics queue writes a swap-chain buffer or FG inputs:
/// order the graphics queue behind the previous `Present` on the present queue.
pub(crate) fn behind(host: &Host) {
    if !present_on() {
        return;
    }
    let Some(s) = side(host) else { return };
    let done = s.done_sent.load(Relaxed);
    if s.main_waited.load(Relaxed) >= done {
        return;
    }
    if live_present(s) {
        let main = &host.queues[crate::queues::GRAPHICS];
        wait(main, &s.done, done, s.done_sent.load(Relaxed), "graphics queue behind previous present");
    }
    s.main_waited.fetch_max(done, Relaxed);
}

/// Guard check when a swap-chain back buffer is acquired for writing on the graphics queue.
pub(crate) fn back_buffer_written(host: &Host) {
    if !present_on() {
        return;
    }
    let Some(s) = side(host) else { return };
    if s.main_waited.load(Relaxed) < s.done_sent.load(Relaxed) {
        broke(Z_WRITE_UNWAITED, format_args!("back buffer written before graphics queue waited on previous present"));
    }
    s.writing.store(true, Relaxed);
}

/// Verifies a resource handed across queues rests in `COMMON` (`PRESENT`).
pub(crate) fn handed(state: D3D12_RESOURCE_STATES) {
    if mode() != Mode::Off && state != D3D12_RESOURCE_STATE_COMMON {
        broke(Z_NOT_COMMON, format_args!("handed over in state {:#x}, expected COMMON", state.0));
    }
}

/// Marks the copy list into the back buffer as submitted.
pub(crate) fn back_buffer_sent(host: &Host) {
    if mode() == Mode::Off {
        return;
    }
    if let Some(s) = side(host) {
        s.writing.store(false, Relaxed);
    }
}

/// Completed value of `copy_done` on the dedicated present queue (used to recycle
/// `p.ahead` present copy command lists safely without waiting on `GRAPHICS`).
pub(crate) fn completed_copy(host: &Host) -> u64 {
    let Some(s) = side(host) else { return 0 };
    super::fence_completed_value(&s.copy_done)
}

/// Fence domain backing the currently active overlapped tail (`BNT-103`).
/// Prevents `host.rs` from routing `wait_tail_fence` or `finalize_split_tail`
/// through `Host::order` (`host.fences[other(queue)]`) or already-completed `FINISHED`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum TailFenceDomain {
    None = 0,
    /// `presentq::Side::copy_done` (when `present_live()`) or `TailQueue::done`
    /// (desktop non-FG fallback when `!present_live() && !hybrid_risk`).
    PresentCopyDone = 1,
    /// `host.fences[crate::queues::COMPUTE]`.
    ComputeFence = 2,
}

impl TailFenceDomain {
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::PresentCopyDone,
            2 => Self::ComputeFence,
            _ => Self::None,
        }
    }
}

/// Dedicated non-swap-chain `DIRECT` tail queue used on non-hybrid desktops when
/// `present_live()` is `false` (e.g. `LARP_UPSCALER=dlss-rr` without FG).
/// Never created on Optimus/hybrid GPUs and never touches swap-chain back buffers.
struct TailQueue {
    queue: ID3D12CommandQueue,
    hand: ID3D12Fence,
    hand_sent: Mutex<u64>,
    done: ID3D12Fence,
    done_sent: AtomicU64,
}

// SAFETY: D3D12 queues and fences are free-threaded; `hand_sent` is mutex-guarded.
unsafe impl Send for TailQueue {}
unsafe impl Sync for TailQueue {}

impl TailQueue {
    fn create(device: &ID3D12Device) -> windows::core::Result<Self> {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            ..Default::default()
        };
        // SAFETY: plain D3D12 direct queue and fence creation on live device.
        unsafe {
            let queue = device.CreateCommandQueue::<ID3D12CommandQueue>(&desc)?;
            let hand = device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)?;
            let done = device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)?;
            tracing::info!("tail_overlap: created dedicated DIRECT tail queue (FG off, non-hybrid)");
            Ok(Self {
                queue,
                hand,
                hand_sent: Mutex::new(0),
                done,
                done_sent: AtomicU64::new(0),
            })
        }
    }
}

fn active_tail_queue(host: &Host) -> Option<(&ID3D12CommandQueue, &ID3D12Fence, &Mutex<u64>, &ID3D12Fence, &AtomicU64)> {
    if present_live() {
        let s = side(host)?;
        let pq = s.present_queue.as_ref()?;
        return Some((pq, &s.hand, &s.hand_sent, &s.copy_done, &s.copy_done_sent));
    }
    let to = tail_overlap();
    if to.hybrid_risk || !tail_overlap_kill_switch_on() {
        return None;
    }
    let tq = to
        .tail_queue
        .get_or_init(|| match TailQueue::create(&host.device) {
            Ok(tq) => Some(tq),
            Err(e) => {
                tracing::warn!(error = %e, "tail_overlap: dedicated DIRECT tail queue creation failed; staying serial");
                None
            }
        })
        .as_ref()?;
    Some((&tq.queue, &tq.hand, &tq.hand_sent, &tq.done, &tq.done_sent))
}

/// Latest submitted value on the active tail queue's completion fence
/// (`Side::copy_done` when `present_live()`, else `TailQueue::done`).
pub(crate) fn copy_done_sent(host: &Host) -> u64 {
    if present_live() {
        return side(host).map_or(0, |s| s.copy_done_sent.load(std::sync::atomic::Ordering::Acquire));
    }
    tail_overlap()
        .tail_queue
        .get()
        .and_then(Option::as_ref)
        .map_or(0, |tq| tq.done_sent.load(std::sync::atomic::Ordering::Acquire))
}

/// Completed value on the active tail queue's completion fence (0 on device loss).
pub(crate) fn completed_tail_copy(host: &Host) -> u64 {
    if present_live() {
        return completed_copy(host);
    }
    tail_overlap()
        .tail_queue
        .get()
        .and_then(Option::as_ref)
        .map_or(0, |tq| super::fence_completed_value(&tq.done))
}

/// Non-blocking snapshot of the active tail queue fences for `Host::hang_summary` (`NS3-9.2`).
pub(crate) fn hang_summary(host: &Host) -> String {
    let to = tail_overlap();
    let dom = match to.tail_fence_domain() {
        TailFenceDomain::None => "none",
        TailFenceDomain::PresentCopyDone => "tail",
        TailFenceDomain::ComputeFence => "cmp",
    };
    let fmt_hand = |hand: &ID3D12Fence, sent: &Mutex<u64>| -> String {
        let h_done = super::fence_completed_value(hand);
        let h_sent = sent.try_lock().ok().map_or_else(|| "busy".to_owned(), |g| g.to_string());
        format!("{h_done}/{h_sent}")
    };
    if present_live() {
        if let Some(s) = side(host) {
            let d_done = super::fence_completed_value(&s.copy_done);
            let d_sent = s.copy_done_sent.load(std::sync::atomic::Ordering::Acquire);
            let hand = fmt_hand(&s.hand, &s.hand_sent);
            return format!(
                " present({d_done}/{d_sent}, hand={hand}, dom={dom}, tf={}, cf={})",
                to.last_tail_copy_fence(),
                to.last_rr_compute_fence()
            );
        }
        return String::new();
    }
    let Some(tq) = to.tail_queue.get().and_then(Option::as_ref) else {
        return String::new();
    };
    let d_done = super::fence_completed_value(&tq.done);
    let d_sent = tq.done_sent.load(std::sync::atomic::Ordering::Acquire);
    let hand = fmt_hand(&tq.hand, &tq.hand_sent);
    format!(
        " tail({d_done}/{d_sent}, hand={hand}, dom={dom}, tf={}, cf={})",
        to.last_tail_copy_fence(),
        to.last_rr_compute_fence()
    )
}

/// Orders `host.queues[queue]` behind the active tail queue's completion fence
/// (`Side::copy_done` or `TailQueue::done`) reaching `value`. NEVER calls
/// `Host::order` (which always waits on `host.fences[other(queue)]`).
pub(crate) fn wait_queue_on_copy_done(host: &Host, queue: usize, value: u64) -> bool {
    if value == 0 {
        return false;
    }
    let Some((_, _, _, done, done_sent)) = active_tail_queue(host) else {
        return false;
    };
    let issued = done_sent.load(std::sync::atomic::Ordering::Acquire);
    if value > issued {
        broke(Z_CYCLE, format_args!("tail copy_done wait for {value} > signalled {issued}; skipped"));
        return false;
    }
    if super::fence_completed_value(done) >= value {
        return false;
    }
    let target_q = queue.min(1);
    let _gfx_lock = if target_q == crate::queues::GRAPHICS {
        super::lock_graphics_queue()
    } else {
        None
    };
    host.queue_op(target_q);
    // SAFETY: live host queue and live tail fence with already-signalled `value`.
    if let Err(e) = unsafe { super::queue_wait(&host.queues[target_q], done, value) } {
        super::fail(format_args!("tail_overlap: queue_wait on copy_done failed ({e})"));
    }
    true
}

/// Lock-free completion poll for `HostList::tail_copy_done` (BNT-219): lets
/// `list::recycle_batch` recycle all non-waiting lists immediately before
/// blocking on any in-flight `TailQueue::done` fence.
#[inline]
pub(crate) fn copy_done_completed(host: &Host, value: u64) -> bool {
    if value == 0 {
        return true;
    }
    let done = if present_live() {
        side(host).map(|s| &s.copy_done)
    } else {
        tail_overlap().tail_queue.get().and_then(Option::as_ref).map(|tq| &tq.done)
    };
    let Some(done) = done else {
        return true;
    };
    super::fence_completed_value(done) >= value
}

/// Bounded CPU wait on the active tail queue's completion fence before recycling
/// a `HostList` allocator (`clear_into` / `Drop`) that executed on `TailGraphics`.
pub(crate) fn wait_copy_done_cpu(host: &Host, value: u64, timeout: std::time::Duration) -> bool {
    if value == 0 {
        return true;
    }
    let done = if present_live() {
        side(host).map(|s| &s.copy_done)
    } else {
        tail_overlap().tail_queue.get().and_then(Option::as_ref).map(|tq| &tq.done)
    };
    let Some(done) = done else {
        return true;
    };
    let until = std::time::Instant::now() + timeout;
    while super::fence_completed_value(done) < value {
        if std::time::Instant::now() >= until {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_micros(50));
    }
    true
}

/// Executes closed **non-back-buffer `DIRECT`** tail command lists on the active
/// tail queue (`present_queue` when `present_live()`, else lazy non-hybrid `TailQueue`)
/// WITHOUT stalling `GRAPHICS` behind `copy_done` so Frame N+1 overlaps concurrently.
/// Rejects any non-`DIRECT` command list before touching any queue (`0` `WRONG_TYPE`).
pub(crate) fn execute_tail_list(
    host: &Host,
    lists: &[Option<ID3D12CommandList>],
    wait_rr_fence: Option<u64>,
) -> windows::core::Result<u64> {
    if lists.is_empty() {
        return Err(windows::core::Error::empty());
    }
    let mut verified = false;
    for entry in lists {
        let Some(cl) = entry else { continue };
        // SAFETY: plain `GetType()` query on a closed command list.
        if unsafe { cl.GetType() } != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return Err(windows::core::Error::empty());
        }
        verified = true;
    }
    if !verified {
        return Err(windows::core::Error::empty());
    }
    let Some((tq, hand, hand_sent, done, done_sent)) = active_tail_queue(host) else {
        return Err(windows::core::Error::empty());
    };
    let main = &host.queues[crate::queues::GRAPHICS];
    let hand_val = {
        let mut sent = hand_sent.lock().unwrap_or_else(|e| e.into_inner());
        let next = *sent + 1;
        let _gfx_lock = super::lock_graphics_queue();
        // SAFETY: main graphics queue and live `hand` fence; only bump `*sent` on Ok.
        unsafe { super::queue_signal(main, hand, next)? };
        *sent = next;
        next
    };
    wait(tq, hand, hand_val, hand_val, "tail queue behind graphics frame");
    if let Some(rr_val) = wait_rr_fence
        && rr_val > 0
        && host.signalled[crate::queues::COMPUTE].load(std::sync::atomic::Ordering::Acquire) >= rr_val
    {
        let cmp_fence = &host.fences[crate::queues::COMPUTE];
        if super::fence_completed_value(cmp_fence) < rr_val {
            // SAFETY: live tail queue and already-signalled `COMPUTE` fence.
            unsafe { super::queue_wait(tq, cmp_fence, rr_val)? };
        }
    }
    let tail_val = done_sent.load(std::sync::atomic::Ordering::Acquire) + 1;
    // SAFETY: every `Some` list verified `DIRECT`; `done` is our live tail fence.
    // Caller holds `QUEUE_ORDER`; bump `done_sent` only after `queue_signal` succeeds
    // so a signal error never desyncs `done_sent` ahead of the GPU fence (`NS3-9.2`).
    unsafe {
        super::queue_execute(tq, lists);
        super::queue_signal(tq, done, tail_val)?;
    }
    done_sent.store(tail_val, std::sync::atomic::Ordering::Release);
    Ok(tail_val)
}

/// Executes a closed command list that writes to a swap-chain back buffer on the
/// swap chain's owning `present_queue` (required by D3D12: Error 907 forbids writing
/// to a swap-chain buffer from any other queue).
///
/// Ordering:
/// 1. `GRAPHICS` signals `hand` -> `present_queue` waits on `hand` (so `shown`,
///    `over`, and FG inputs are fully rendered).
/// 2. `present_queue` executes `list` and signals `copy_done` (and optional `extra_fence`).
/// 3. `GRAPHICS` waits on `copy_done` so it cannot overwrite `shown`/`over` mid-copy,
///    while remaining completely free to overlap frame N+1 with `Present` / DLSS-FG.
/// 4. If `sync_wait` is true (e.g. frame readback capture), blocks CPU until `copy_done`.
pub(crate) fn execute_present_list(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    extra_fence: Option<(&ID3D12Fence, u64)>,
    sync_wait: bool,
) -> windows::core::Result<u64> {
    let Some(s) = side(host) else {
        return Err(windows::core::Error::empty());
    };
    let Some(pq) = &s.present_queue else {
        return Err(windows::core::Error::empty());
    };
    let main = &host.queues[crate::queues::GRAPHICS];
    let hand_val = {
        let mut sent = s.hand_sent.lock().unwrap_or_else(|e| e.into_inner());
        *sent += 1;
        // SAFETY: our graphics queue and hand fence.
        unsafe { super::queue_signal(main, &s.hand, *sent)? };
        *sent
    };
    wait(pq, &s.hand, hand_val, hand_val, "present queue behind graphics frame");
    let copy_val = s.copy_done_sent.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
    // SAFETY: closed list, present queue owns the swap chain back buffer, our fences.
    unsafe {
        super::queue_execute(pq, &[Some(list.cast()?)]);
        super::queue_signal(pq, &s.copy_done, copy_val)?;
        if let Some((f, v)) = extra_fence {
            super::queue_signal(pq, f, v)?;
        }
    }
    // Keep GRAPHICS from reusing `shown`/`over` until `copy` finishes reading them,
    // without blocking GRAPHICS behind `Present` or DLSS-FG.
    wait(main, &s.copy_done, copy_val, copy_val, "graphics queue behind present copy");
    if sync_wait {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while super::fence_completed_value(&s.copy_done) < copy_val && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }
    Ok(copy_val)
}

/// Orders the active present queue (or main graphics queue when `!present_live()`)
/// behind `fence` reaching `value` (`GELLHORN_FG_BESIDE`).
pub(crate) fn wait_present_fence(host: &Host, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
    if present_live()
        && let Some(s) = side(host)
        && let Some(pq) = &s.present_queue
    {
        // SAFETY: live present queue and caller's fence.
        return unsafe { super::queue_wait(pq, fence, value) };
    }
    host.wait_graphics_fence(fence, value)
}

/// Immediately before `IDXGISwapChain::Present`: verify the back-buffer copy list was
/// submitted (when `present_live()`, `execute_present_list` already ordered `present_queue`
/// behind `GRAPHICS` and ran the back-buffer copy directly on `present_queue`).
pub(crate) fn before_present(host: &Host) {
    if !present_on() {
        return;
    }
    let Some(s) = side(host) else { return };
    if s.writing.load(Relaxed) {
        broke(Z_PRESENT_EARLY, format_args!("Present called before back-buffer copy list was submitted"));
    }
}

/// Immediately after `IDXGISwapChain::Present`: signal `done` on the present queue.
pub(crate) fn after_present(host: &Host) {
    if !present_on() {
        return;
    }
    let Some(s) = side(host) else { return };
    if live_present(s) {
        if let Some(pq) = &s.present_queue {
            let value = s.done_sent.load(Relaxed) + 1;
            // SAFETY: our present queue and done fence.
            if let Err(e) = unsafe { super::queue_signal(pq, &s.done, value) } {
                super::fail(format_args!("present queue: done fence signal failed ({e})"));
            }
            s.done_sent.store(value, Relaxed);
        }
    } else if mode() == Mode::Verify {
        s.done_sent.fetch_add(1, Relaxed);
    }
}

/// Waits (bounded to 2 s) for the present queue to drain before `ResizeBuffers` or recreation.
pub(crate) fn idle(host: &Host) {
    if mode() != Mode::Live {
        return;
    }
    let Some(s) = side(host) else { return };
    if !live_present(s) {
        return;
    }
    let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let want_done = s.done_sent.load(Relaxed);
    let want_copy = s.copy_done_sent.load(Relaxed);
    while (super::fence_completed_value(&s.done) < want_done
        || super::fence_completed_value(&s.copy_done) < want_copy)
        && std::time::Instant::now() < until
    {
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
}

/// No-op after Wave D.1 moved first-fill texture uploads off the legacy `own` queue
/// onto hardware `COPY` DMA.
#[inline(always)]
pub(crate) fn title_send(_host: &Host, _queue: usize) {}

// ---------------------------------------------------------------------------
// NS3-9.2: Optimus-safe cross-frame tail overlap eligibility & runtime
// ---------------------------------------------------------------------------

/// Parses existing `LARP_ASYNC_COMPUTE` safety switch (default ON unless `0`/`off`/`false`/`no`).
pub(crate) fn parse_async_compute_switch(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Global kill-switch check tied to existing `LARP_ASYNC_COMPUTE=0` (no unregistered env flags).
pub(crate) fn async_compute_kill_switch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_async_compute_switch(std::env::var("LARP_ASYNC_COMPUTE").ok().as_deref()))
}

/// Parses `LARP_TAIL_OVERLAP` opt-in switch (default OFF until `NS3-9.2` fixes
/// `TailQueue` cross-queue `GRAPHICS`/NGX fence safety for `BNT-185`).
pub(crate) fn parse_tail_overlap_switch(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Opt-in gate for `NS3-9.2` cross-frame tail overlap (`LARP_TAIL_OVERLAP=1` enables).
/// Default OFF (`BNT-185`): routing `dlss-rr` post-RR lists onto `TailQueue` while
/// `host.rs` signals `GRAPHICS` ahead of `tq.done` hangs `0x887A0006` on Turing & Blackwell.
pub(crate) fn tail_overlap_kill_switch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_tail_overlap_switch(std::env::var("LARP_TAIL_OVERLAP").ok().as_deref()))
}

static RESIZING_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

pub(crate) fn resizing_in_flight() -> bool {
    RESIZING_IN_FLIGHT.load(std::sync::atomic::Ordering::Acquire)
}

/// RAII scope marking swap-chain resize or recreation in flight (clears on early return).
pub(crate) struct ResizeInFlightGuard;

impl ResizeInFlightGuard {
    pub(crate) fn enter() -> Self {
        RESIZING_IN_FLIGHT.store(true, std::sync::atomic::Ordering::Release);
        Self
    }
}

impl Drop for ResizeInFlightGuard {
    fn drop(&mut self) {
        RESIZING_IN_FLIGHT.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Cached Optimus / hybrid-GPU risk flag reusing [`is_hybrid_present_risk`].
pub(crate) fn cached_hybrid_present_risk() -> bool {
    static HYBRID: OnceLock<bool> = OnceLock::new();
    *HYBRID.get_or_init(detect_hybrid_gpu)
}

/// Snapshot of runtime signals governing whether cross-frame tail overlap may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TailOverlapInputs {
    pub(crate) async_compute_enabled: bool,
    pub(crate) is_hybrid_present_risk: bool,
    pub(crate) streamline_window: bool,
    pub(crate) intel_xess_fg: bool,
    pub(crate) non_dlss_fg: bool,
    pub(crate) rr_active: bool,
    pub(crate) rr_steady_frames: u32,
    pub(crate) camera_cut: bool,
    pub(crate) resizing: bool,
}

impl TailOverlapInputs {
    /// Captures live host flags for `host.rs` / `queues.rs` submit hooks.
    pub(crate) fn from_live_state(
        rr_steady_frames: u32,
        camera_cut: bool,
        resizing: bool,
        streamline_window: bool,
        non_dlss_fg: bool,
    ) -> Self {
        Self {
            async_compute_enabled: tail_overlap_kill_switch_on(),
            is_hybrid_present_risk: cached_hybrid_present_risk(),
            streamline_window,
            intel_xess_fg: crate::xefg::on() || crate::xefg::wanted_now(),
            non_dlss_fg,
            rr_active: crate::rr::ready() || crate::dlss::ray_reconstruction_active(),
            rr_steady_frames,
            camera_cut,
            resizing,
        }
    }
}

/// Fail-closed reason cross-frame tail overlap is disallowed for the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TailOverlapBlockReason {
    AsyncComputeDisabled,
    HybridOptimusRisk,
    StreamlineWindow,
    IntelXessFg,
    NonDlssFg,
    Resizing,
    CameraCut,
    RrInactive,
    RrWarmup,
}

impl TailOverlapBlockReason {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::AsyncComputeDisabled => "async_compute_off",
            Self::HybridOptimusRisk => "hybrid_optimus",
            Self::StreamlineWindow => "streamline_window",
            Self::IntelXessFg => "intel_xess_fg",
            Self::NonDlssFg => "non_dlss_fg",
            Self::Resizing => "resizing",
            Self::CameraCut => "camera_cut",
            Self::RrInactive => "rr_inactive",
            Self::RrWarmup => "rr_warmup",
        }
    }
}

/// Result of evaluating Optimus-safe cross-frame tail overlap eligibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TailOverlapEligibility {
    pub(crate) eligible: bool,
    pub(crate) blocked_by: Option<TailOverlapBlockReason>,
}

impl TailOverlapEligibility {
    /// Strict fail-closed policy: permits overlap ONLY when `!is_hybrid_present_risk`,
    /// `!streamline_window`, `!intel_xess_fg`, `!non_dlss_fg`, `rr_active`,
    /// `rr_steady_frames >= 8`, `!camera_cut`, `!resizing`, and `LARP_ASYNC_COMPUTE != 0`.
    pub(crate) const fn evaluate(inputs: TailOverlapInputs) -> Self {
        let blocked_by = if !inputs.async_compute_enabled {
            Some(TailOverlapBlockReason::AsyncComputeDisabled)
        } else if inputs.is_hybrid_present_risk {
            Some(TailOverlapBlockReason::HybridOptimusRisk)
        } else if inputs.streamline_window {
            Some(TailOverlapBlockReason::StreamlineWindow)
        } else if inputs.intel_xess_fg {
            Some(TailOverlapBlockReason::IntelXessFg)
        } else if inputs.non_dlss_fg {
            Some(TailOverlapBlockReason::NonDlssFg)
        } else if inputs.resizing {
            Some(TailOverlapBlockReason::Resizing)
        } else if inputs.camera_cut {
            Some(TailOverlapBlockReason::CameraCut)
        } else if !inputs.rr_active {
            Some(TailOverlapBlockReason::RrInactive)
        } else if inputs.rr_steady_frames < RR_STEADY_WARMUP_FRAMES {
            Some(TailOverlapBlockReason::RrWarmup)
        } else {
            None
        };
        Self {
            eligible: blocked_by.is_none(),
            blocked_by,
        }
    }
}

/// Stateful per-frame gate tracking RR steady warmup streak, resize/cut drain hooks,
/// and the fail-closed hybrid/Optimus flag.
#[derive(Clone, Debug)]
pub(crate) struct TailOverlapGate {
    hybrid_risk: bool,
    rr_steady_frames: u32,
    pending_serial_reason: Option<TailOverlapBlockReason>,
    last_eligibility: TailOverlapEligibility,
}

impl TailOverlapGate {
    pub(crate) const fn new(hybrid_risk: bool) -> Self {
        Self {
            hybrid_risk,
            rr_steady_frames: 0,
            pending_serial_reason: None,
            last_eligibility: TailOverlapEligibility {
                eligible: false,
                blocked_by: Some(TailOverlapBlockReason::RrWarmup),
            },
        }
    }

    pub(crate) const fn steady_frames(&self) -> u32 {
        self.rr_steady_frames
    }

    pub(crate) const fn last_eligibility(&self) -> TailOverlapEligibility {
        self.last_eligibility
    }

    /// Resets steady warmup streak to 0 and forces serial execution on the next frame.
    pub(crate) fn on_resize_or_format_change(&mut self) {
        self.rr_steady_frames = 0;
        self.pending_serial_reason = Some(TailOverlapBlockReason::Resizing);
        self.last_eligibility = TailOverlapEligibility {
            eligible: false,
            blocked_by: Some(TailOverlapBlockReason::Resizing),
        };
    }

    /// Resets steady warmup streak to 0 and forces serial execution on the next frame.
    pub(crate) fn on_camera_cut(&mut self) {
        self.rr_steady_frames = 0;
        self.pending_serial_reason = Some(TailOverlapBlockReason::CameraCut);
        self.last_eligibility = TailOverlapEligibility {
            eligible: false,
            blocked_by: Some(TailOverlapBlockReason::CameraCut),
        };
    }

    /// Evaluates one frame, advancing or resetting the internal RR steady streak.
    pub(crate) fn tick_frame(&mut self, mut inputs: TailOverlapInputs) -> TailOverlapEligibility {
        inputs.is_hybrid_present_risk |= self.hybrid_risk;
        if let Some(reason) = self.pending_serial_reason.take() {
            self.rr_steady_frames = 0;
            inputs.rr_steady_frames = 0;
            match reason {
                TailOverlapBlockReason::Resizing => inputs.resizing = true,
                TailOverlapBlockReason::CameraCut => inputs.camera_cut = true,
                _ => {}
            }
        } else if !inputs.rr_active
            || inputs.camera_cut
            || inputs.resizing
            || !inputs.async_compute_enabled
            || inputs.is_hybrid_present_risk
            || inputs.streamline_window
            || inputs.intel_xess_fg
            || inputs.non_dlss_fg
        {
            self.rr_steady_frames = 0;
            inputs.rr_steady_frames = 0;
        } else {
            self.rr_steady_frames = self.rr_steady_frames.saturating_add(1);
            inputs.rr_steady_frames = self.rr_steady_frames;
        }
        let res = TailOverlapEligibility::evaluate(inputs);
        self.last_eligibility = res;
        res
    }
}

struct RetiredTwinItem<T> {
    item: T,
    slot: u32,
    tex_id: u64,
    retired_at_fence: u64,
}

/// Off-lock deferred retirement queue holding twin resources until `completed_fence`
/// reaches `retired_at_fence`. Extracted items are always dropped *after* releasing
/// the internal mutex so COM `Release()` never runs under a lock.
pub(crate) struct TwinRetirementQueue<T = ID3D12Resource> {
    entries: Mutex<Vec<RetiredTwinItem<T>>>,
}

impl<T> Default for TwinRetirementQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> TwinRetirementQueue<T> {
    pub(crate) const fn new() -> Self {
        Self { entries: Mutex::new(Vec::new()) }
    }

    pub(crate) fn retire_after_fence(&self, slot: u32, tex_id: u64, retired_at_fence: u64, item: T) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.push(RetiredTwinItem { item, slot, tex_id, retired_at_fence });
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Removes and returns all items ready for release, dropping the mutex guard first.
    pub(crate) fn drain_completed_items(&self, completed_fence: u64) -> Vec<(u32, u64, T)> {
        let extracted = {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let mut ready = Vec::new();
            let mut i = 0usize;
            while i < entries.len() {
                if entries[i].retired_at_fence <= completed_fence {
                    let r = entries.swap_remove(i);
                    ready.push((r.slot, r.tex_id, r.item));
                } else {
                    i += 1;
                }
            }
            ready
        };
        extracted
    }

    /// Drops all completed twin items strictly outside the queue lock.
    pub(crate) fn drain_completed(&self, completed_fence: u64) -> usize {
        let ready = self.drain_completed_items(completed_fence);
        let count = ready.len();
        drop(ready);
        count
    }

    /// Drops all queued items strictly outside the lock after a full GPU idle drain.
    pub(crate) fn drain_all_after_idle(&self) -> usize {
        let extracted = {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *entries)
        };
        let count = extracted.len();
        drop(extracted);
        count
    }
}

/// Formats the Stage 0 telemetry line for cross-frame tail overlap.
pub(crate) fn format_tail_overlap_line(
    counters: &OverlapCounters,
    blocked_by: Option<TailOverlapBlockReason>,
) -> String {
    let gate = blocked_by.map_or("open", TailOverlapBlockReason::label);
    format!("tail_overlap: gate={gate} {}", counters.format_summary())
}

/// Single-lock bundle of pure-Rust cross-frame overlap planning state so
/// `CrossFrameSplitter`, `EndLedger`, `TwinPlan`, `DeferredExposure`, and
/// `OverlapCounters` stay strictly consistent with zero nested mutexes.
struct OverlapPlanner {
    splitter: CrossFrameSplitter,
    ledger: EndLedger,
    twins: TwinPlan,
    exposure: DeferredExposure,
    counters: OverlapCounters,
}

impl OverlapPlanner {
    fn new() -> Self {
        Self {
            splitter: CrossFrameSplitter::new(),
            ledger: EndLedger::new(),
            twins: TwinPlan::new(),
            exposure: DeferredExposure::new(),
            counters: OverlapCounters::default(),
        }
    }
}

/// Ergonomic runtime facade combining [`TailOverlapGate`], [`CrossFrameSplitter`],
/// [`EndLedger`], [`TwinPlan`], [`DeferredExposure`], [`TwinRetirementQueue`],
/// and [`OverlapCounters`] for `host.rs` / `draw.rs` integration.
/// Every mutex is non-nested and GPU resources / `PublishedTwin` payloads drop off-lock.
pub(crate) struct TailOverlapRuntime {
    hybrid_risk: bool,
    gate: Mutex<TailOverlapGate>,
    planner: Mutex<OverlapPlanner>,
    published_twins: Mutex<Vec<crate::descriptor::stage::PublishedTwin>>,
    twin_slot_pairs: Mutex<Vec<(u64, u32, u32)>>,
    pending_exposure_copy: Mutex<Option<ExposureFlushJob>>,
    has_pending_exposure: AtomicBool,
    owned_exposure: OnceLock<Option<ID3D12Resource>>,
    tail_queue: OnceLock<Option<TailQueue>>,
    eligible_cached: AtomicBool,
    end_active: AtomicBool,
    remaps_applied: AtomicBool,
    last_tail_domain: std::sync::atomic::AtomicU8,
    /// Per-domain tail fences tracked independently so `RrCompute` never clobbers
    /// an in-flight `PresentCopyDone` fence (`NS3-9.2`).
    last_tail_copy_fence: AtomicU64,
    last_rr_compute_fence: AtomicU64,
    tail_submitted_this_frame: AtomicBool,
    next_tail_epoch: AtomicU64,
    retired_twins: TwinRetirementQueue<ID3D12Resource>,
}

impl TailOverlapRuntime {
    pub(crate) fn new(hybrid_risk: bool) -> Self {
        Self {
            hybrid_risk,
            gate: Mutex::new(TailOverlapGate::new(hybrid_risk)),
            planner: Mutex::new(OverlapPlanner::new()),
            published_twins: Mutex::new(Vec::new()),
            twin_slot_pairs: Mutex::new(Vec::new()),
            pending_exposure_copy: Mutex::new(None),
            has_pending_exposure: AtomicBool::new(false),
            owned_exposure: OnceLock::new(),
            tail_queue: OnceLock::new(),
            eligible_cached: AtomicBool::new(false),
            end_active: AtomicBool::new(false),
            remaps_applied: AtomicBool::new(false),
            last_tail_domain: std::sync::atomic::AtomicU8::new(TailFenceDomain::None as u8),
            last_tail_copy_fence: AtomicU64::new(0),
            last_rr_compute_fence: AtomicU64::new(0),
            tail_submitted_this_frame: AtomicBool::new(false),
            next_tail_epoch: AtomicU64::new(1),
            retired_twins: TwinRetirementQueue::new(),
        }
    }

    /// Records the real fence domain and value of a submitted overlapped tail
    /// without clobbering the other domain's fence (`NS3-9.2`).
    #[inline]
    pub(crate) fn record_tail_submitted(&self, domain: TailFenceDomain, fence: u64) {
        if fence > 0 {
            match domain {
                TailFenceDomain::PresentCopyDone => {
                    self.last_tail_copy_fence
                        .fetch_max(fence, std::sync::atomic::Ordering::AcqRel);
                }
                TailFenceDomain::ComputeFence => {
                    self.last_rr_compute_fence
                        .fetch_max(fence, std::sync::atomic::Ordering::AcqRel);
                }
                TailFenceDomain::None => {}
            }
            self.last_tail_domain
                .store(domain as u8, std::sync::atomic::Ordering::Release);
            self.tail_submitted_this_frame.store(true, std::sync::atomic::Ordering::Release);
            self.planner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .splitter
                .set_tail_routed_any(true);
        }
    }

    /// True iff a real overlapped tail list executed during the current frame (`NS3-9.2`).
    /// Prevents `Present` from finalizing against a stale Frame N-1 fence.
    #[inline]
    pub(crate) fn has_tail_submitted_this_frame(&self) -> bool {
        self.tail_submitted_this_frame.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Keeps the active tail open after an inline `DIRECT` DLSS-RR submission executes
    /// on `GRAPHICS` (required to keep opaque NGX eval/scratch off `TailGraphics`) so
    /// subsequent pure Phase 2 post-FX/UI lists can still route to `TailGraphics`
    /// behind `execute_tail_list`'s `GRAPHICS -> hand` fence (`NS3-9.2`).
    ///
    /// Clears `p.ledger` via `begin()` so the inline `GRAPHICS` DLSS-RR submission's
    /// reads/writes (already finished on `GRAPHICS` ahead of `TailGraphics`) do NOT
    /// poison `EndLedger` and serialize every subsequent frame (`BNT-230`).
    pub(crate) fn defer_tail_open_on_graphics(&self) {
        self.tail_submitted_this_frame.store(false, std::sync::atomic::Ordering::Release);
        {
            let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            p.splitter.set_tail_routed_any(false);
            p.ledger.begin();
        }
        self.end_active.store(true, Relaxed);
    }

    /// Latest submitted `PresentCopyDone` / `TailQueue::done` fence value.
    #[inline]
    pub(crate) fn last_tail_copy_fence(&self) -> u64 {
        self.last_tail_copy_fence.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Latest submitted `RrCompute` fence value.
    #[inline]
    pub(crate) fn last_rr_compute_fence(&self) -> u64 {
        self.last_rr_compute_fence.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Returns the fence domain of the most recently submitted overlapped tail.
    #[inline]
    pub(crate) fn tail_fence_domain(&self) -> TailFenceDomain {
        TailFenceDomain::from_u8(self.last_tail_domain.load(std::sync::atomic::Ordering::Acquire))
    }

    #[inline]
    pub(crate) fn steady_frames(&self) -> u32 {
        self.gate.lock().unwrap_or_else(|e| e.into_inner()).steady_frames()
    }

    #[inline]
    pub(crate) fn is_eligible(&self) -> bool {
        self.eligible_cached.load(Relaxed)
    }

    #[inline]
    pub(crate) fn has_active_end(&self) -> bool {
        self.end_active.load(Relaxed)
    }

    #[inline]
    pub(crate) fn has_pending_exposure_copy(&self) -> bool {
        self.has_pending_exposure.load(std::sync::atomic::Ordering::Acquire)
    }

    fn stash_pending_exposure(&self, job: Option<ExposureFlushJob>) {
        if let Some(job) = job {
            *self.pending_exposure_copy.lock().unwrap_or_else(|e| e.into_inner()) = Some(job);
            self.has_pending_exposure.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    pub(crate) fn evaluate_frame(&self, inputs: TailOverlapInputs) -> TailOverlapEligibility {
        let res = self.gate.lock().unwrap_or_else(|e| e.into_inner()).tick_frame(inputs);
        self.eligible_cached.store(res.eligible, Relaxed);
        if let Some(reason) = res.blocked_by {
            let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            p.counters.ends_serialized = p.counters.ends_serialized.saturating_add(1);
            if matches!(
                reason,
                TailOverlapBlockReason::CameraCut
                    | TailOverlapBlockReason::Resizing
                    | TailOverlapBlockReason::RrWarmup
            ) {
                p.counters.record_conflict(larp_rendergraph::overlap::ConflictReason::WarmupOrCutOrResize);
            }
        }
        res
    }

    /// Partitions a mixed submission batch `(is_compute_list, is_rr_compute)` into
    /// pre-RR graphics, RR compute, and post-RR tail graphics slices.
    pub(crate) fn partition_submit_batch(list_kinds: &[(bool, bool)]) -> SplitBatchPartition {
        SplitBatchPartition::plan(list_kinds)
    }

    /// Plans live RR-compute / tail-graphics splitting, fence waits, twin snapshots,
    /// stale twin restores, and 1-frame deferred exposure routing for one submission.
    /// Applies/clears `descriptor::stage` slot remaps strictly outside `self.planner`.
    pub(crate) fn plan_submit(
        &self,
        is_compute_queue: bool,
        completed_tail_fence: u64,
        desc: &mut SubmitListDesc,
    ) -> SplitSubmitPlan {
        let eligible = self.is_eligible();
        let can_split_tail = !self.hybrid_risk;
        let steady = self.steady_frames();
        let camera_cut = crate::rr::camera_cut_pending();
        let (plan, flush_job, in_tail, clear_remaps) = {
            let mut guard = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            let p = &mut *guard;
            let was_tail_in_flight = p.splitter.tail_in_flight();
            let plan = p.splitter.plan_submit(
                eligible,
                can_split_tail,
                is_compute_queue,
                steady,
                camera_cut,
                completed_tail_fence,
                desc,
                &mut p.ledger,
                &mut p.twins,
                p.exposure.defer_mut(),
                &mut p.counters,
            );
            match plan.decision {
                Some(larp_rendergraph::overlap::OverlapDecision::WaitForEnd(
                    larp_rendergraph::overlap::ConflictReason::TextureWriteRead,
                )) => {
                    static WR_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = WR_N.fetch_add(1, Relaxed) + 1;
                    if n <= 16 || n.is_multiple_of(200) {
                        let raw = p.ledger.collect_conflicts(&desc.touch);
                        let wr_n = raw
                            .iter()
                            .filter(|c| {
                                c.reason == larp_rendergraph::overlap::ConflictReason::TextureWriteRead
                            })
                            .count();
                        let waw_n = raw
                            .iter()
                            .filter(|c| {
                                c.reason == larp_rendergraph::overlap::ConflictReason::TextureWriteRead
                                    && matches!(c.reader, larp_rendergraph::overlap::ReadKind::Ours)
                            })
                            .count();
                        let rw_n = raw
                            .iter()
                            .filter(|c| {
                                c.reason == larp_rendergraph::overlap::ConflictReason::TextureReadWrite
                            })
                            .count();
                        let sample = raw
                            .iter()
                            .find(|c| {
                                c.reason == larp_rendergraph::overlap::ConflictReason::TextureWriteRead
                            })
                            .map(|c| (c.tex_id, c.reader));
                        let origin = sample
                            .map(|(tex_id, reader)| {
                                if matches!(reader, larp_rendergraph::overlap::ReadKind::Ours) {
                                    p.ledger.write_origin_of(tex_id)
                                } else {
                                    p.ledger.read_origin_of(tex_id)
                                }
                            })
                            .unwrap_or("none");
                        tracing::info!(
                            n,
                            total = raw.len(),
                            wr_n,
                            waw_n,
                            rw_n,
                            tail_lists_n = p.ledger.tail_lists_n(),
                            ledger_r = p.ledger.reads_len(),
                            ledger_w = p.ledger.writes_len(),
                            learned = plan.learned_conflicts,
                            ?sample,
                            origin,
                            "tail_overlap: WaitForEnd(TextureWriteRead) breakdown"
                        );
                    }
                }
                Some(larp_rendergraph::overlap::OverlapDecision::WaitForEnd(
                    larp_rendergraph::overlap::ConflictReason::TextureReadWrite,
                )) => {
                    static RW_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = RW_N.fetch_add(1, Relaxed) + 1;
                    if n <= 16 || n.is_multiple_of(200) {
                        let raw = p.ledger.collect_conflicts(&desc.touch);
                        let wr_n = raw
                            .iter()
                            .filter(|c| {
                                c.reason == larp_rendergraph::overlap::ConflictReason::TextureWriteRead
                            })
                            .count();
                        let waw_n = raw
                            .iter()
                            .filter(|c| {
                                c.reason == larp_rendergraph::overlap::ConflictReason::TextureWriteRead
                                    && matches!(c.reader, larp_rendergraph::overlap::ReadKind::Ours)
                            })
                            .count();
                        let rw_n = raw
                            .iter()
                            .filter(|c| {
                                c.reason == larp_rendergraph::overlap::ConflictReason::TextureReadWrite
                            })
                            .count();
                        let sample = raw
                            .iter()
                            .find(|c| {
                                c.reason == larp_rendergraph::overlap::ConflictReason::TextureReadWrite
                            })
                            .map(|c| (c.tex_id, c.reader));
                        let origin = sample
                            .map(|(tex_id, _)| p.ledger.write_origin_of(tex_id))
                            .unwrap_or("none");
                        tracing::info!(
                            n,
                            total = raw.len(),
                            wr_n,
                            waw_n,
                            rw_n,
                            tail_lists_n = p.ledger.tail_lists_n(),
                            ledger_r = p.ledger.reads_len(),
                            ledger_w = p.ledger.writes_len(),
                            learned = plan.learned_conflicts,
                            ?sample,
                            origin,
                            "tail_overlap: WaitForEnd(TextureReadWrite) breakdown"
                        );
                    }
                }
                Some(larp_rendergraph::overlap::OverlapDecision::WaitForEnd(
                    larp_rendergraph::overlap::ConflictReason::VaOverlap,
                )) => {
                    static VA_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = VA_N.fetch_add(1, Relaxed) + 1;
                    if n <= 16 || n.is_multiple_of(200) {
                        if let Some(d) = p.ledger.va_overlap_diag(&desc.touch) {
                            tracing::info!(
                                n,
                                kind = d.kind,
                                ov_start = %format_args!("{:#x}", d.ov_start),
                                ov_end = %format_args!("{:#x}", d.ov_end),
                                ov_len = d.ov_len,
                                self_r_src = %format_args!("{:#04x}", d.self_r_src),
                                self_w_src = %format_args!("{:#04x}", d.self_w_src),
                                next_r_src = %format_args!("{:#04x}", d.next_r_src),
                                next_w_src = %format_args!("{:#04x}", d.next_w_src),
                                self_r_cnt = d.self_r_cnt,
                                self_w_cnt = d.self_w_cnt,
                                next_r_cnt = d.next_r_cnt,
                                next_w_cnt = d.next_w_cnt,
                                tail_lists_n = p.ledger.tail_lists_n(),
                                "tail_overlap: WaitForEnd(VaOverlap) breakdown"
                            );
                        } else {
                            tracing::info!(
                                n,
                                tail_lists_n = p.ledger.tail_lists_n(),
                                "tail_overlap: WaitForEnd(VaOverlap) breakdown (no active overlap)"
                            );
                        }
                    }
                }
                _ => {}
            }
            let flush_job = p
                .exposure
                .sync_after_split_plan(plan.exposure_copy_before_tail, plan.exposure_write_plan);
            let in_tail = p.splitter.in_tail();
            let clear_remaps = (plan.wait_tail_fence.is_some()
                || (was_tail_in_flight && !p.splitter.tail_in_flight() && !in_tail))
                && plan.active_twin_bindings.is_empty();
            (plan, flush_job, in_tail, clear_remaps)
        };
        self.end_active.store(in_tail, Relaxed);
        self.stash_pending_exposure(flush_job);
        if !plan.stale_twin_restores.is_empty() && self.remaps_applied.load(std::sync::atomic::Ordering::Acquire) {
            for r in &plan.stale_twin_restores {
                crate::descriptor::stage::clear_twin_slot_remaps_matching(r.twin_slot);
            }
        }
        if clear_remaps {
            if self.remaps_applied.swap(false, std::sync::atomic::Ordering::AcqRel) {
                crate::descriptor::stage::clear_all_twin_slot_remaps();
            }
        } else if !plan.active_twin_bindings.is_empty() && self.is_eligible() {
            let remaps = self.collect_twin_remaps(&plan.active_twin_bindings);
            if !remaps.is_empty() {
                crate::descriptor::stage::apply_twin_slot_remaps(&remaps);
                self.remaps_applied.store(true, std::sync::atomic::Ordering::Release);
            }
        }
        plan
    }

    /// Records the `COMPUTE` fence signalled behind Frame N's routed RR compute pass.
    pub(crate) fn record_rr_compute_fence(&self, rr_fence: u64) {
        self.planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .splitter
            .record_rr_fence(rr_fence);
    }

    /// Seals Frame N's overlapped tail at `Present`, publishing `tail_fence` and
    /// incrementing `ends_ov` only when cross-queue tail work was actually routed.
    pub(crate) fn finalize_split_tail(
        &self,
        tail_fence: u64,
        present_reads: &[u64],
    ) -> TailFinalizeResult {
        self.end_active.store(false, Relaxed);
        self.tail_submitted_this_frame.store(false, std::sync::atomic::Ordering::Release);
        let mut guard = self.planner.lock().unwrap_or_else(|e| e.into_inner());
        let p = &mut *guard;
        p.splitter
            .finalize_tail(tail_fence, present_reads, &mut p.ledger, &mut p.counters)
    }

    /// Registers a `TwinPlan`-bounded texture twin (`16` / `128 MiB` / `16 MiB`,
    /// `RAYS`-exclusive depth plane0, `late=true` `1x1x1x1` mip1) in both the overlap
    /// planner and `descriptor::stage`'s off-lock `PublishedTwin` registry.
    pub(crate) fn register_twin_for_overlap(
        &self,
        spec: TwinSpec,
        src_slots: &[u32],
        twin_heap_slot: u32,
        resource: ID3D12Resource,
    ) -> Result<TwinEntry, TwinRejectReason> {
        let planned = {
            let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            p.twins.register(spec)
        };
        let planned_entry = planned?;
        match crate::descriptor::stage::register_twin_remap_with_payload(
            spec,
            src_slots,
            twin_heap_slot,
            resource,
        ) {
            Ok((stage_entry, published)) => {
                {
                    let mut pairs = self.twin_slot_pairs.lock().unwrap_or_else(|e| e.into_inner());
                    for &s in src_slots {
                        let pair = (spec.tex_id, s, twin_heap_slot);
                        if !pairs.contains(&pair) {
                            pairs.push(pair);
                        }
                    }
                }
                self.published_twins
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(published);
                if !src_slots.is_empty() {
                    self.remaps_applied.store(true, std::sync::atomic::Ordering::Release);
                }
                debug_assert_eq!(planned_entry.tex_id, stage_entry.tex_id);
                Ok(planned_entry)
            }
            Err(reason) => {
                let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
                let _ = p.twins.retire_after_fence(spec.tex_id, 0);
                let _ = p.twins.drain_completed(0);
                Err(reason)
            }
        }
    }

    /// Immediately unpublishes `tex_id`'s slot remaps and parks its `Twin` resource
    /// behind `retire_fence` (dropping strictly outside all locks on drain).
    pub(crate) fn retire_twin_by_tex(&self, tex_id: u64, retire_fence: u64) -> Option<RetiredTwin> {
        let retired = {
            let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            p.twins.retire_after_fence(tex_id, retire_fence)
        };
        let _ = crate::descriptor::stage::retire_twin_remap_after_fence(tex_id, retire_fence);
        self.twin_slot_pairs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&(id, _, _)| id != tex_id);
        retired
    }

    fn collect_twin_remaps(
        &self,
        bindings: &[larp_rendergraph::overlap::TwinBinding],
    ) -> Vec<(u32, u32)> {
        let pairs = self.twin_slot_pairs.lock().unwrap_or_else(|e| e.into_inner());
        let mut remaps = Vec::new();
        for b in bindings {
            for &(tex_id, src_slot, twin_heap_slot) in pairs.iter() {
                if tex_id == b.tex_id {
                    remaps.push((src_slot, twin_heap_slot));
                }
            }
        }
        remaps
    }

    /// Arms deferred exposure for the end of an eligible frame, stashing any prior copy.
    pub(crate) fn arm_exposure_for_end(&self) -> bool {
        let steady = self.steady_frames();
        let (job, ready) = {
            let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            let job = p.exposure.before_end_synced(true, false, steady);
            (job, p.exposure.is_ready_for_end())
        };
        self.stash_pending_exposure(job);
        ready
    }

    /// Flushes any pending deferred exposure copy when overlap becomes ineligible.
    pub(crate) fn settle_exposure_if_pending(&self) {
        let job = {
            let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            if p.exposure.is_pending() {
                p.exposure.settle_synced()
            } else {
                None
            }
        };
        self.stash_pending_exposure(job);
    }

    /// Plans where an `EXPOSURE_MEASURE_SHADER_HASH` UAV write should land.
    ///
    /// Permanently keeps exposure writes `WriteDirect` (`BNT-195`): deferring
    /// Frame N's 16 B exposure write into `owned_exposure` until Frame N+1 left
    /// Frame N reading stale exposure, causing whole-frame bright/dark oscillation
    /// (`vg_northbeach_coastal_low` `ftf=8.24 / pulse=27.04`, `vg_gh69_lobby_light_boil`
    /// `ftf=4.30 / pulse=8.70`). Verified on `pc-5060ti` (`20270101-020836`):
    /// `PASS` across the full tour (`max ftf=0.99, ABAB=0.81, pulse=0.15`) AND
    /// nearly tripled overlap (`ends_ov 874->2433`, `lists_conc 807->2293`, `free 27->67`).
    /// Hazard ordering is preserved via `written_vas` keeping `exposure_write_va`.
    pub(crate) fn plan_exposure_write(&self, slot_va: u64) -> ExposureWritePlan {
        let steady = self.steady_frames();
        let camera_cut = crate::rr::camera_cut_pending();
        self.planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exposure
            .plan_write(slot_va, false, camera_cut, steady)
    }

    /// Lazily allocates the 256-byte default-heap UAV staging buffer for deferred exposure.
    pub(crate) fn get_or_create_owned_exposure_buffer(
        &self,
        device: &ID3D12Device,
    ) -> Option<&ID3D12Resource> {
        self.owned_exposure
            .get_or_init(|| match crate::copyback::exposure::create_owned_exposure_buffer(device) {
                Ok(buf) => Some(buf),
                Err(e) => {
                    tracing::warn!(error = %e, "tail_overlap: owned 256 B exposure buffer allocation failed");
                    None
                }
            })
            .as_ref()
    }

    /// Returns `(can_flush, waited_cross_queue)` for a pending deferred exposure flush.
    /// Same-queue flushes proceed immediately in submission order + Enhanced Barriers.
    /// Cross-queue flushes with `prod_val == 0` (recorded without a submitted fence yet)
    /// defer conservatively because `card_reached(prod_q, 0)` would falsely report ready.
    #[inline]
    fn cross_queue_producer_ready(
        producer_fence: Option<(usize, u64)>,
        target_q: usize,
        card_reached: impl FnOnce(usize, u64) -> bool,
    ) -> (bool, bool) {
        if let Some((prod_q, prod_val)) = producer_fence
            && prod_q <= 1
            && prod_q != target_q
        {
            if prod_val == 0 {
                return (false, false);
            }
            if !card_reached(prod_q, prod_val) {
                return (false, false);
            }
            return (true, true);
        }
        (true, false)
    }

    /// Records any pending 16-byte `owned -> title slot` exposure copy onto `list`,
    /// preserving `owned_offset` and verifying cross-queue `producer_fence` completion
    /// without emitting un-submitted `queue_wait`s from recording threads.
    pub(crate) fn flush_pending_exposure_copy(&self, list: &super::HostList) -> bool {
        if !self.has_pending_exposure_copy() {
            return false;
        }
        let job = {
            let mut slot = self.pending_exposure_copy.lock().unwrap_or_else(|e| e.into_inner());
            let job = slot.take();
            self.has_pending_exposure.store(false, std::sync::atomic::Ordering::Release);
            job
        };
        let Some(job) = job else {
            return false;
        };
        let target_q = if list.is_compute_list() {
            crate::queues::COMPUTE
        } else {
            crate::queues::GRAPHICS
        };
        let (can_flush, waited_cross_queue) =
            Self::cross_queue_producer_ready(job.producer_fence, target_q, |prod_q, prod_val| {
                super::host()
                    .is_some_and(|h| h.card_reached(prod_q, prod_val, std::time::Duration::ZERO))
            });
        if !can_flush {
            self.stash_pending_exposure(Some(job));
            return false;
        }
        let Some(owned) = self.owned_exposure.get().and_then(Option::as_ref) else {
            return false;
        };
        let Some(shadow) = crate::shadow::find(job.plan.dest_va, job.plan.bytes) else {
            return false;
        };
        if shadow.left(job.plan.dest_va) < job.plan.bytes {
            return false;
        }
        let dst_offset = shadow.offset(job.plan.dest_va);
        crate::copyback::exposure::record_deferred_exposure_copy_at(
            &list.list,
            owned,
            job.owned_offset,
            &shadow.buffer,
            dst_offset,
            job.plan.bytes,
            list.is_compute_list(),
        );
        shadow.gpu_writes_held(list, job.plan.dest_va, job.plan.bytes);
        if shadow.writes_stay() || shadow.owned() {
            list.note_gpu_write(&shadow, job.plan.dest_va, job.plan.bytes);
        }
        self.planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exposure
            .note_flush_submitted(target_q, 0, waited_cross_queue);
        true
    }

    /// Records the `(queue, fence)` on which a redirected exposure write was
    /// recorded/submitted so cross-queue flushes wait strictly behind it.
    /// Passing `fence == 0` marks an un-submitted recording queue tag: same-queue
    /// flushes proceed in submission order while cross-queue flushes defer.
    /// Passing `fence > 0` also upgrades any already-stashed pending copy whose
    /// `producer_fence` is still `(queue, 0)` (zero nested locks).
    pub(crate) fn note_redirect_submitted(&self, queue: usize, fence: u64) {
        self.planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exposure
            .note_redirect_submitted(queue, fence);
        if fence > 0 && self.has_pending_exposure_copy() {
            let mut slot = self.pending_exposure_copy.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = slot.as_mut()
                && job.producer_fence == Some((queue, 0))
            {
                job.producer_fence = Some((queue, fence));
            }
        }
    }

    /// Tags `list` with the redirected exposure guest VA and registers a post-signal
    /// callback upgrading `producer_fence` from `(prod_q, 0)` to the real submitted
    /// `(qf.queue, qf.value)` (`NS3-9.2` Phase B). Keeps `fence == 0` while recording
    /// so cross-queue flushes defer conservatively until the producer list submits.
    pub(crate) fn record_exposure_redirect(&self, list: &super::HostList, prod_q: usize, slot_va: u64) {
        self.note_redirect_submitted(prod_q, 0);
        list.note_exposure_write_va(slot_va);
        list.after_signal(move |qf| {
            tail_overlap().note_redirect_submitted(qf.queue, qf.value);
        });
    }

    /// Reverts a planned deferred exposure redirect when allocation/binding fails
    /// before writing the owned UAV (prevents phantom 256 B overwrite).
    pub(crate) fn revert_exposure_redirect(&self, slot_va: u64) {
        self.planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exposure
            .revert_failed_redirect(slot_va);
    }

    /// Drains the present queue and optional dedicated tail queue, resets RR steady
    /// streak to 0, clears exposure deferral, clears logical twin slot remaps, and
    /// retires all active twins behind `retire_fence` (dropping payloads off-lock).
    pub(crate) fn on_resize_or_format_change(&self, host: &Host, retire_fence: u64) -> usize {
        idle(host);
        if let Some(tq) = self.tail_queue.get().and_then(Option::as_ref) {
            let want = tq.done_sent.load(std::sync::atomic::Ordering::Acquire);
            let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while super::fence_completed_value(&tq.done) < want
                && std::time::Instant::now() < until
            {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
        self.last_tail_domain
            .store(TailFenceDomain::None as u8, std::sync::atomic::Ordering::Release);
        self.last_tail_copy_fence
            .store(0, std::sync::atomic::Ordering::Release);
        self.last_rr_compute_fence
            .store(0, std::sync::atomic::Ordering::Release);
        self.eligible_cached.store(false, Relaxed);
        self.end_active.store(false, Relaxed);
        self.tail_submitted_this_frame.store(false, std::sync::atomic::Ordering::Release);
        self.gate.lock().unwrap_or_else(|e| e.into_inner()).on_resize_or_format_change();
        let (pending_job, retired) = {
            let mut guard = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            let p = &mut *guard;
            let (_, exp_plan) = p.splitter.on_cut_or_resize(&mut p.ledger, p.exposure.defer_mut());
            let pending_job = p.exposure.sync_after_split_plan(exp_plan, None);
            p.twins.clear_blacklist();
            let retired = p.twins.retire_all_after_fence(retire_fence);
            p.counters.ends_serialized = p.counters.ends_serialized.saturating_add(1);
            p.counters.record_conflict(larp_rendergraph::overlap::ConflictReason::WarmupOrCutOrResize);
            p.counters.twins_active = 0;
            p.counters.twins_bytes = 0;
            (pending_job, retired)
        };
        self.remaps_applied.store(false, std::sync::atomic::Ordering::Release);
        self.stash_pending_exposure(pending_job);
        let _ = crate::descriptor::stage::retire_all_twin_remaps_after_fence(retire_fence);
        self.twin_slot_pairs.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let dropped_handles = std::mem::take(
            &mut *self.published_twins.lock().unwrap_or_else(|e| e.into_inner()),
        );
        drop(dropped_handles);
        retired
    }

    /// Resets RR steady streak to 0, bypasses exposure deferral, clears remaps, and forces serial sync.
    pub(crate) fn on_camera_cut(&self) -> Option<ExposureCopyPlan> {
        self.last_tail_domain
            .store(TailFenceDomain::None as u8, std::sync::atomic::Ordering::Release);
        self.last_tail_copy_fence
            .store(0, std::sync::atomic::Ordering::Release);
        self.last_rr_compute_fence
            .store(0, std::sync::atomic::Ordering::Release);
        self.eligible_cached.store(false, Relaxed);
        self.end_active.store(false, Relaxed);
        self.tail_submitted_this_frame.store(false, std::sync::atomic::Ordering::Release);
        if self.remaps_applied.swap(false, std::sync::atomic::Ordering::AcqRel) {
            crate::descriptor::stage::clear_all_twin_slot_remaps();
        }
        self.gate.lock().unwrap_or_else(|e| e.into_inner()).on_camera_cut();
        let job = {
            let mut guard = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            let p = &mut *guard;
            let (_, exp_plan) = p.splitter.on_cut_or_resize(&mut p.ledger, p.exposure.defer_mut());
            let job = p.exposure.sync_after_split_plan(exp_plan, None);
            p.counters.exposure_cut_bypasses = p.counters.exposure_cut_bypasses.saturating_add(1);
            p.counters.record_conflict(larp_rendergraph::overlap::ConflictReason::WarmupOrCutOrResize);
            job
        };
        let copy = job.map(|j| j.plan);
        self.stash_pending_exposure(job);
        copy
    }

    pub(crate) fn begin_end(&self, copied_twin_slots: &[u32]) {
        let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
        p.ledger.begin();
        p.ledger.record_copied_twins(copied_twin_slots);
        self.end_active.store(true, Relaxed);
    }

    pub(crate) fn cancel_active_end(&self) {
        self.end_active.store(false, Relaxed);
        self.tail_submitted_this_frame.store(false, std::sync::atomic::Ordering::Release);
        let job = {
            let mut guard = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            let p = &mut *guard;
            let (_, exp_plan) =
                p.splitter
                    .cancel_or_rejoin(&mut p.ledger, p.exposure.defer_mut(), &mut p.counters);
            p.exposure.sync_after_split_plan(exp_plan, None)
        };
        self.stash_pending_exposure(job);
    }

    pub(crate) fn add_tail_list(&self, touch: &Touch) {
        self.planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ledger
            .add_tail_list(touch);
    }

    pub(crate) fn finalize_end(&self, present_reads: &[u64]) -> bool {
        let in_split = self
            .planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .splitter
            .in_tail();
        if in_split {
            let epoch = self.next_tail_epoch.fetch_add(1, Relaxed).max(1);
            return self.finalize_split_tail(epoch, present_reads).is_apart;
        }
        self.end_active.store(false, Relaxed);
        let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
        p.ledger.finalize_end(present_reads);
        p.counters.ends_overlapped = p.counters.ends_overlapped.saturating_add(1);
        p.ledger.is_apart()
    }

    pub(crate) fn check_next_list(&self, next: &Touch) -> OverlapDecision {
        let decision = {
            let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            let decision = p.ledger.check_next_frame_list(next, &p.twins);
            p.counters.record_decision(&decision);
            decision
        };
        if let OverlapDecision::UseTwin(ref bindings) = decision
            && self.is_eligible()
        {
            let remaps = self.collect_twin_remaps(bindings);
            if !remaps.is_empty() {
                crate::descriptor::stage::apply_twin_slot_remaps(&remaps);
                self.remaps_applied.store(true, std::sync::atomic::Ordering::Release);
            }
        }
        decision
    }

    pub(crate) fn sorts_out_list(&self, touch: &mut Touch, side: ListSide) -> Vec<StaleTwinRestore> {
        let restored = {
            let mut p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
            let restored = p.ledger.sorts_out(touch, &p.twins, side);
            if !restored.is_empty() {
                p.counters.twin_restores =
                    p.counters.twin_restores.saturating_add(restored.len() as u64);
            }
            restored
        };
        for r in &restored {
            crate::descriptor::stage::clear_twin_slot_remaps_matching(r.twin_slot);
        }
        restored
    }

    pub(crate) fn drain_retired_twins(&self, completed_fence: u64) -> usize {
        let _ = self
            .planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .twins
            .drain_completed(completed_fence);
        let stage_dropped = crate::descriptor::stage::drain_retired_twin_remaps(completed_fence);
        stage_dropped.saturating_add(self.retired_twins.drain_completed(completed_fence))
    }

    pub(crate) fn drain_retired_after_idle(&self) -> usize {
        let _ = self
            .planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .twins
            .drain_completed(u64::MAX);
        let stage_dropped = crate::descriptor::stage::drain_all_retired_twin_remaps_after_idle();
        stage_dropped.saturating_add(self.retired_twins.drain_all_after_idle())
    }

    pub(crate) fn snapshot_counters(&self) -> OverlapCounters {
        let p = self.planner.lock().unwrap_or_else(|e| e.into_inner());
        let exp_stats = p.exposure.sync_stats();
        let mut snap = p.counters.clone();
        snap.exposure_deferred = exp_stats.deferred_writes;
        snap.sync_twins(&p.twins);
        snap
    }

    pub(crate) fn format_telemetry_line(&self) -> String {
        let blocked_by = self.gate.lock().unwrap_or_else(|e| e.into_inner()).last_eligibility().blocked_by;
        let exp_stats = self
            .planner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exposure
            .sync_stats();
        let counters = self.snapshot_counters();
        format!(
            "{} exp_dir={} exp_pend={} exp_flush={} exp_xwait={} exp_rev={}",
            format_tail_overlap_line(&counters, blocked_by),
            exp_stats.direct_writes,
            exp_stats.pending_copies,
            exp_stats.flushes_executed,
            exp_stats.cross_queue_waits,
            exp_stats.reverted_redirects,
        )
    }
}

/// Process-wide Optimus-safe cross-frame tail overlap runtime singleton (`NS3-9.2`).
pub(crate) fn tail_overlap() -> &'static TailOverlapRuntime {
    static RT: OnceLock<TailOverlapRuntime> = OnceLock::new();
    RT.get_or_init(|| TailOverlapRuntime::new(cached_hybrid_present_risk()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mode_values() {
        assert_eq!(parse_mode("", false, false), Some(Mode::Off));
        assert_eq!(parse_mode("", true, false), Some(Mode::Live));
        assert_eq!(parse_mode("auto", true, false), Some(Mode::Live));
        assert_eq!(parse_mode("", true, true), Some(Mode::Off));
        assert_eq!(parse_mode("auto", true, true), Some(Mode::Off));
        assert_eq!(parse_mode("0", true, false), Some(Mode::Off));
        assert_eq!(parse_mode("off", true, true), Some(Mode::Off));
        assert_eq!(parse_mode("verify", false, true), Some(Mode::Verify));
        assert_eq!(parse_mode("1", false, false), Some(Mode::Live));
        assert_eq!(parse_mode("1", true, true), Some(Mode::Live));
        assert_eq!(parse_mode("bogus", false, false), None);
    }

    #[test]
    fn hybrid_present_risk_blocks_optimus_and_preserves_desktop_dgpu() {
        let desktop_only = [AdapterInfo {
            luid: (1, 0),
            dedicated_bytes: 12 << 30,
            has_output: true,
            laptop_name: false,
            is_software_or_remote: false,
        }];
        assert!(!is_hybrid_present_risk(&desktop_only, Some((1, 0))));

        // Desktop AM5 (idle iGPU enabled in BIOS, monitor attached only to RTX dGPU).
        let desktop_am5 = [
            AdapterInfo {
                luid: (1, 0),
                dedicated_bytes: 12 << 30,
                has_output: true,
                laptop_name: false,
                is_software_or_remote: false,
            },
            AdapterInfo {
                luid: (2, 0),
                dedicated_bytes: 512 << 20,
                has_output: false,
                laptop_name: false,
                is_software_or_remote: false,
            },
            AdapterInfo {
                luid: (3, 0),
                dedicated_bytes: 0,
                has_output: false,
                laptop_name: false,
                is_software_or_remote: true,
            },
        ];
        assert!(!is_hybrid_present_risk(&desktop_am5, Some((1, 0))));

        // Optimus laptop: internal panel wired to iGPU, dGPU named "Laptop GPU".
        let optimus_named = [
            AdapterInfo {
                luid: (10, 0),
                dedicated_bytes: 8 << 30,
                has_output: false,
                laptop_name: true,
                is_software_or_remote: false,
            },
            AdapterInfo {
                luid: (11, 0),
                dedicated_bytes: 128 << 20,
                has_output: true,
                laptop_name: false,
                is_software_or_remote: false,
            },
        ];
        assert!(is_hybrid_present_risk(&optimus_named, Some((10, 0))));

        // Optimus laptop with external monitor on dGPU (iGPU idle) — laptop name still guards.
        let optimus_ext = [
            AdapterInfo { has_output: true, ..optimus_named[0] },
            AdapterInfo { has_output: false, ..optimus_named[1] },
        ];
        assert!(is_hybrid_present_risk(&optimus_ext, Some((10, 0))));

        // MSHybrid laptop without "Laptop" suffix — secondary adapter owns internal panel.
        let mshybrid_unnamed = [
            AdapterInfo { laptop_name: false, ..optimus_named[0] },
            optimus_named[1],
        ];
        assert!(is_hybrid_present_risk(&mshybrid_unnamed, Some((10, 0))));
        assert!(is_hybrid_present_risk(&mshybrid_unnamed, None));

        // Software adapter with an output flag never triggers hybrid guard alone.
        let single_plus_sw = [desktop_only[0], AdapterInfo {
            luid: (9, 0),
            dedicated_bytes: 0,
            has_output: true,
            laptop_name: true,
            is_software_or_remote: true,
        }];
        assert!(!is_hybrid_present_risk(&single_plus_sw, Some((1, 0))));
        assert!(is_laptop_adapter_name("NVIDIA GeForce RTX 4060 Laptop GPU"));
        assert!(is_laptop_adapter_name("NVIDIA GeForce RTX 2080 with Max-Q Design"));
        assert!(!is_laptop_adapter_name("NVIDIA GeForce RTX 3080 Ti"));
    }

    fn clean_overlap_inputs() -> TailOverlapInputs {
        TailOverlapInputs {
            async_compute_enabled: true,
            is_hybrid_present_risk: false,
            streamline_window: false,
            intel_xess_fg: false,
            non_dlss_fg: false,
            rr_active: true,
            rr_steady_frames: RR_STEADY_WARMUP_FRAMES,
            camera_cut: false,
            resizing: false,
        }
    }

    #[test]
    fn tail_overlap_blocks_optimus_streamline_xess_fg_non_dlss_fg_and_rr_warmup() {
        assert!(TailOverlapEligibility::evaluate(clean_overlap_inputs()).eligible);

        let cases = [
            (TailOverlapInputs { async_compute_enabled: false, ..clean_overlap_inputs() }, TailOverlapBlockReason::AsyncComputeDisabled),
            (TailOverlapInputs { is_hybrid_present_risk: true, ..clean_overlap_inputs() }, TailOverlapBlockReason::HybridOptimusRisk),
            (TailOverlapInputs { streamline_window: true, ..clean_overlap_inputs() }, TailOverlapBlockReason::StreamlineWindow),
            (TailOverlapInputs { intel_xess_fg: true, ..clean_overlap_inputs() }, TailOverlapBlockReason::IntelXessFg),
            (TailOverlapInputs { non_dlss_fg: true, ..clean_overlap_inputs() }, TailOverlapBlockReason::NonDlssFg),
            (TailOverlapInputs { resizing: true, ..clean_overlap_inputs() }, TailOverlapBlockReason::Resizing),
            (TailOverlapInputs { camera_cut: true, ..clean_overlap_inputs() }, TailOverlapBlockReason::CameraCut),
            (TailOverlapInputs { rr_active: false, ..clean_overlap_inputs() }, TailOverlapBlockReason::RrInactive),
            (TailOverlapInputs { rr_steady_frames: RR_STEADY_WARMUP_FRAMES - 1, ..clean_overlap_inputs() }, TailOverlapBlockReason::RrWarmup),
        ];
        for (inputs, expected) in cases {
            let res = TailOverlapEligibility::evaluate(inputs);
            assert!(!res.eligible);
            assert_eq!(res.blocked_by, Some(expected));
        }
        assert!(parse_async_compute_switch(None));
        assert!(parse_async_compute_switch(Some("1")));
        assert!(!parse_async_compute_switch(Some("0")));
        assert!(!parse_async_compute_switch(Some("off")));
        assert!(!parse_tail_overlap_switch(None));
        assert!(!parse_tail_overlap_switch(Some("0")));
        assert!(!parse_tail_overlap_switch(Some("off")));
        assert!(parse_tail_overlap_switch(Some("1")));
        assert!(parse_tail_overlap_switch(Some("true")));
        assert!(parse_tail_overlap_switch(Some("on")));
    }

    #[test]
    fn tail_overlap_gate_resets_streak_on_cut_or_resize_and_keeps_optimus_blocked() {
        let mut gate = TailOverlapGate::new(false);
        for frame in 1..RR_STEADY_WARMUP_FRAMES {
            let res = gate.tick_frame(clean_overlap_inputs());
            assert!(!res.eligible, "frame {frame} should remain in warmup");
            assert_eq!(res.blocked_by, Some(TailOverlapBlockReason::RrWarmup));
        }
        assert!(gate.tick_frame(clean_overlap_inputs()).eligible);

        gate.on_camera_cut();
        assert_eq!(gate.tick_frame(clean_overlap_inputs()).blocked_by, Some(TailOverlapBlockReason::CameraCut));
        for _ in 1..RR_STEADY_WARMUP_FRAMES {
            assert_eq!(gate.tick_frame(clean_overlap_inputs()).blocked_by, Some(TailOverlapBlockReason::RrWarmup));
        }
        assert!(gate.tick_frame(clean_overlap_inputs()).eligible);

        gate.on_resize_or_format_change();
        assert_eq!(gate.tick_frame(clean_overlap_inputs()).blocked_by, Some(TailOverlapBlockReason::Resizing));

        let mut hybrid = TailOverlapGate::new(true);
        for _ in 0..16 {
            assert_eq!(hybrid.tick_frame(clean_overlap_inputs()).blocked_by, Some(TailOverlapBlockReason::HybridOptimusRisk));
        }
    }

    #[test]
    fn twin_retirement_queue_respects_fence_order_and_drops_outside_lock() {
        use std::sync::Arc;

        struct DropProbe {
            dropped: Arc<AtomicBool>,
            saw_lock_free: Arc<AtomicBool>,
            q: Arc<TwinRetirementQueue<DropProbe>>,
        }
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.saw_lock_free.store(self.q.entries.try_lock().is_ok(), Relaxed);
                self.dropped.store(true, Relaxed);
            }
        }

        let q = Arc::new(TwinRetirementQueue::new());
        let d1 = Arc::new(AtomicBool::new(false));
        let f1 = Arc::new(AtomicBool::new(false));
        let d2 = Arc::new(AtomicBool::new(false));
        let f2 = Arc::new(AtomicBool::new(false));

        q.retire_after_fence(1, 100, 10, DropProbe { dropped: d1.clone(), saw_lock_free: f1.clone(), q: q.clone() });
        q.retire_after_fence(2, 200, 20, DropProbe { dropped: d2.clone(), saw_lock_free: f2.clone(), q: q.clone() });

        assert_eq!(q.drain_completed(9), 0);
        assert!(!d1.load(Relaxed) && !d2.load(Relaxed));

        assert_eq!(q.drain_completed(10), 1);
        assert!(d1.load(Relaxed) && f1.load(Relaxed), "item 1 must drop strictly outside mutex");
        assert!(!d2.load(Relaxed));

        assert_eq!(q.drain_completed(25), 1);
        assert!(d2.load(Relaxed) && f2.load(Relaxed), "item 2 must drop strictly outside mutex");
        assert_eq!(q.len(), 0);

        let line = format_tail_overlap_line(&OverlapCounters::default(), Some(TailOverlapBlockReason::HybridOptimusRisk));
        assert!(line.starts_with("tail_overlap: gate=hybrid_optimus "));
    }

    #[test]
    fn tail_overlap_runtime_records_ends_ov_and_resets_on_camera_cut() {
        let rt = TailOverlapRuntime::new(false);
        for _ in 1..RR_STEADY_WARMUP_FRAMES {
            let elig = rt.evaluate_frame(clean_overlap_inputs());
            assert!(!elig.eligible);
            assert!(!rt.is_eligible());
        }
        assert!(rt.evaluate_frame(clean_overlap_inputs()).eligible);
        assert!(rt.is_eligible());

        // BNT-195 regression guard: runtime `plan_exposure_write` must stay `WriteDirect`
        // (no stale deferred redirect). Exercise `ExposureSync` state machine directly below.
        assert!(matches!(
            rt.plan_exposure_write(0x1000),
            ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup: false, .. }
        ));
        assert!(matches!(
            rt.plan_exposure_write(0x2000),
            ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup: false, .. }
        ));
        assert!(rt.arm_exposure_for_end());
        assert!(matches!(
            rt.plan_exposure_write(0x1000),
            ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup: false, .. }
        ));
        assert!(rt.arm_exposure_for_end());
        assert!(matches!(
            rt.planner.lock().unwrap().exposure.plan_write(0x2000, true, false, rt.steady_frames()),
            ExposureWritePlan::RedirectToOwned { target_slot: 0, dest_va: 0x2000, .. }
        ));

        let mut tail = Touch::default();
        tail.record_read_tex(101, larp_rendergraph::overlap::ReadKind::View(1));
        rt.begin_end(&[]);
        assert!(rt.has_active_end());
        rt.add_tail_list(&tail);
        assert!(rt.finalize_end(&[202]));
        assert!(!rt.has_active_end());

        let mut next = Touch::default();
        next.record_read_tex(303, larp_rendergraph::overlap::ReadKind::View(2));
        assert_eq!(rt.check_next_list(&next), OverlapDecision::RunConcurrent);

        let snap = rt.snapshot_counters();
        assert_eq!(snap.ends_overlapped, 1);
        assert_eq!(snap.lists_concurrent, 1);
        assert_eq!(snap.exposure_deferred, 1);

        let cut_plan = rt.on_camera_cut();
        assert_eq!(
            cut_plan,
            Some(ExposureCopyPlan { dest_slot: 0, dest_va: 0x2000, bytes: 16 })
        );
        assert!(rt.has_pending_exposure_copy());
        assert!(!rt.is_eligible());
        assert_eq!(rt.steady_frames(), 0);
        assert!(rt.format_telemetry_line().contains("ends_ov=1"));
        assert!(rt.format_telemetry_line().contains("exp_dir=3"));
    }

    #[test]
    fn resize_in_flight_guard_clears_on_drop() {
        assert!(!resizing_in_flight());
        {
            let _g = ResizeInFlightGuard::enter();
            assert!(resizing_in_flight());
        }
        assert!(!resizing_in_flight());
    }

    #[test]
    fn tail_overlap_runtime_split_yields_ends_ov_and_blocks_hybrid() {
        use larp_rendergraph::overlap::SplitQueueRoute;
        // Hybrid/Optimus runtime stays fail-closed even after warmup.
        let hybrid_rt = TailOverlapRuntime::new(true);
        for _ in 0..RR_STEADY_WARMUP_FRAMES {
            let _ = hybrid_rt.evaluate_frame(clean_overlap_inputs());
        }
        let mut hybrid_rr = SubmitListDesc {
            is_compute: true,
            is_rr_compute: true,
            ..Default::default()
        };
        let hp = hybrid_rt.plan_submit(true, 0, &mut hybrid_rr);
        assert_eq!(hp.route, SplitQueueRoute::EngineGraphics);
        assert!(!hp.fork_gfx_to_rr);
        assert_eq!(hybrid_rt.snapshot_counters().ends_overlapped, 0);

        // Desktop non-hybrid runtime splits RR compute + post-FX tail and emits ends_ov > 0.
        let rt = TailOverlapRuntime::new(false);
        for _ in 0..RR_STEADY_WARMUP_FRAMES {
            let _ = rt.evaluate_frame(clean_overlap_inputs());
        }
        assert!(rt.is_eligible());

        let part = TailOverlapRuntime::partition_submit_batch(&[(false, false), (true, true), (false, false)]);
        assert_eq!(part.prefix_gfx, vec![0]);
        assert_eq!(part.rr_compute, vec![1]);
        assert_eq!(part.tail_gfx, vec![2]);

        let mut rr_touch = Touch {
            program: larp_rendergraph::overlap::RAYS_READER_ID,
            ..Default::default()
        };
        rr_touch.record_read_tex(10, larp_rendergraph::overlap::ReadKind::View(larp_rendergraph::overlap::RAYS_READER_ID));
        rr_touch.record_write_tex(20);
        let mut rr_desc = SubmitListDesc {
            is_compute: true,
            is_rr_compute: true,
            touch: rr_touch,
            ..Default::default()
        };
        let rr_plan = rt.plan_submit(true, 0, &mut rr_desc);
        assert_eq!(rr_plan.route, SplitQueueRoute::RrCompute);
        assert!(rr_plan.fork_gfx_to_rr);
        rt.record_rr_compute_fence(12);

        let mut tail_desc = SubmitListDesc {
            is_postfx_or_ui_tail: true,
            ..Default::default()
        };
        let tail_plan = rt.plan_submit(false, 0, &mut tail_desc);
        assert_eq!(tail_plan.route, SplitQueueRoute::TailGraphics);
        assert_eq!(tail_plan.wait_rr_done_fence, Some(12));

        let fin = rt.finalize_split_tail(55, &[30]);
        assert!(fin.overlapped);
        assert_eq!(fin.tail_fence, 55);
        assert_eq!(rt.snapshot_counters().ends_overlapped, 1);

        // Disjoint Frame N+1 geometry runs concurrently; conflicting write waits on fence 55.
        let mut geo_ok = SubmitListDesc::default();
        geo_ok.touch.record_write_tex(777);
        let ok_plan = rt.plan_submit(false, 54, &mut geo_ok);
        assert_eq!(ok_plan.wait_tail_fence, None);
        assert_eq!(ok_plan.decision, Some(OverlapDecision::RunConcurrent));

        let mut geo_hit = SubmitListDesc::default();
        geo_hit.touch.record_write_tex(10);
        let hit_plan = rt.plan_submit(false, 54, &mut geo_hit);
        assert_eq!(hit_plan.wait_tail_fence, Some(55));
        assert_eq!(
            hit_plan.decision,
            Some(OverlapDecision::WaitForEnd(larp_rendergraph::overlap::ConflictReason::TextureWriteRead))
        );
        assert!(rt.format_telemetry_line().contains("ends_ov=1"));
        assert!(rt.format_telemetry_line().contains("exp_flush="));
    }

    #[test]
    fn tail_overlap_runtime_direct_rr_tail_and_fence_domain_round_trip() {
        use larp_rendergraph::overlap::SplitQueueRoute;
        let rt = TailOverlapRuntime::new(false);
        assert_eq!(rt.tail_fence_domain(), TailFenceDomain::None);
        for _ in 0..RR_STEADY_WARMUP_FRAMES {
            let _ = rt.evaluate_frame(clean_overlap_inputs());
        }
        let mut rr_direct = SubmitListDesc {
            is_compute: false,
            is_rr_compute: false,
            is_rr_tail_direct: true,
            ..Default::default()
        };
        rr_direct.touch.record_write_tex(99);
        let plan = rt.plan_submit(false, 0, &mut rr_direct);
        assert_eq!(plan.route, SplitQueueRoute::TailGraphics);
        assert!(!plan.fork_gfx_to_rr);
        rt.record_tail_submitted(TailFenceDomain::PresentCopyDone, 77);
        assert_eq!(rt.tail_fence_domain(), TailFenceDomain::PresentCopyDone);
        assert_eq!(rt.last_tail_copy_fence(), 77);
        // Recording RrCompute must NOT clobber the still-tracked PresentCopyDone fence (NS3-9.2).
        rt.record_tail_submitted(TailFenceDomain::ComputeFence, 88);
        assert_eq!(rt.tail_fence_domain(), TailFenceDomain::ComputeFence);
        assert_eq!(rt.last_tail_copy_fence(), 77);
        assert_eq!(rt.last_rr_compute_fence(), 88);

        let fin = rt.finalize_split_tail(77, &[99]);
        assert!(fin.overlapped);
        assert_eq!(fin.tail_fence, 77);
        assert_eq!(rt.snapshot_counters().ends_overlapped, 1);

        let _ = rt.on_camera_cut();
        assert_eq!(rt.tail_fence_domain(), TailFenceDomain::None);
        assert_eq!(rt.last_tail_copy_fence(), 0);
        assert_eq!(rt.last_rr_compute_fence(), 0);
        assert!(!rt.has_tail_submitted_this_frame());
    }

    #[test]
    fn ns3_92_direct_rr_deferred_open_does_not_self_cancel_or_use_stale_fence() {
        use larp_rendergraph::overlap::SplitQueueRoute;
        let rt = TailOverlapRuntime::new(false);
        for _ in 0..RR_STEADY_WARMUP_FRAMES {
            let _ = rt.evaluate_frame(clean_overlap_inputs());
        }
        // Seed a stale Frame N-1 PresentCopyDone fence.
        rt.record_tail_submitted(TailFenceDomain::PresentCopyDone, 77);
        assert!(rt.has_tail_submitted_this_frame());

        // Frame N opens with inline DIRECT DLSS-RR kept on GRAPHICS (defer_tail_open_on_graphics).
        let mut rr_direct = SubmitListDesc {
            is_compute: false,
            is_rr_compute: false,
            is_rr_tail_direct: true,
            ..Default::default()
        };
        rr_direct.touch.record_write_tex(99);
        let p0 = rt.plan_submit(false, 77, &mut rr_direct);
        assert_eq!(p0.route, SplitQueueRoute::TailGraphics);
        rt.defer_tail_open_on_graphics();
        assert!(rt.has_active_end());
        assert!(!rt.has_tail_submitted_this_frame());

        // Finalizing before any Phase 2 TailGraphics list ran must NOT bump ends_ov.
        let fin_none = rt.finalize_split_tail(77, &[99]);
        assert!(!fin_none.overlapped);
        assert_eq!(rt.snapshot_counters().ends_overlapped, 0);

        // Re-open Frame N, defer on GRAPHICS, then route a real Phase 2 post-FX list.
        // `rr_direct2` writes textures 99 and 100; `postfx` only reads 99 (`BNT-230`).
        let mut rr_direct2 = SubmitListDesc {
            is_compute: false,
            is_rr_compute: false,
            is_rr_tail_direct: true,
            ..Default::default()
        };
        rr_direct2.touch.record_write_tex(99);
        rr_direct2.touch.record_write_tex(100);
        let _ = rt.plan_submit(false, 77, &mut rr_direct2);
        rt.defer_tail_open_on_graphics();

        // After deferral, `EndLedger` must NOT retain `rr_direct2`'s writes.
        {
            let p = rt.planner.lock().unwrap();
            assert_eq!(p.ledger.writes_len(), 0);
            assert_eq!(p.ledger.reads_len(), 0);
            assert_eq!(p.ledger.tail_lists_n(), 0);
        }

        let mut postfx = SubmitListDesc {
            is_compute: false,
            is_postfx_or_ui_tail: true,
            ..Default::default()
        };
        postfx.touch.record_read_tex(99, larp_rendergraph::overlap::ReadKind::View(0));
        let p1 = rt.plan_submit(false, 77, &mut postfx);
        assert_eq!(p1.route, SplitQueueRoute::TailGraphics);
        rt.record_tail_submitted(TailFenceDomain::PresentCopyDone, 78);
        assert!(rt.has_tail_submitted_this_frame());

        let fin_ok = rt.finalize_split_tail(78, &[99]);
        assert!(fin_ok.overlapped);
        assert_eq!(fin_ok.tail_fence, 78);
        assert_eq!(rt.snapshot_counters().ends_overlapped, 1);
        assert!(!rt.has_tail_submitted_this_frame());

        // `rr_direct2`'s write textures (99, 100) must NOT cause WaitForEnd, while
        // `postfx`'s read texture (99) MUST still block a conflicting Frame N+1 write.
        let mut next_write_rr_only = Touch::default();
        next_write_rr_only.record_write_tex(100);
        assert_eq!(rt.check_next_list(&next_write_rr_only), OverlapDecision::RunConcurrent);

        let mut next_read_99 = Touch::default();
        next_read_99.record_read_tex(99, larp_rendergraph::overlap::ReadKind::View(0));
        assert_eq!(rt.check_next_list(&next_read_99), OverlapDecision::RunConcurrent);

        let mut next_write_99 = Touch::default();
        next_write_99.record_write_tex(99);
        assert_eq!(
            rt.check_next_list(&next_write_99),
            OverlapDecision::WaitForEnd(larp_rendergraph::overlap::ConflictReason::TextureWriteRead)
        );
        {
            let p = rt.planner.lock().unwrap();
            assert_eq!(p.ledger.writes_len(), 0);
            assert_eq!(p.ledger.read_origin_of(99), "postfx");
        }
    }

    #[test]
    fn bnt121_exposure_learning_arms_ready_increments_counters_and_reverts_on_failure() {
        let rt = TailOverlapRuntime::new(false);
        for _ in 0..RR_STEADY_WARMUP_FRAMES {
            let _ = rt.evaluate_frame(clean_overlap_inputs());
        }
        assert!(rt.is_eligible());

        // Learn two distinct slot VAs -> increments exp_dir and arms is_ready_for_end().
        assert!(matches!(
            rt.plan_exposure_write(0x1000),
            ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup: false, .. }
        ));
        assert!(matches!(
            rt.plan_exposure_write(0x2000),
            ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup: false, .. }
        ));
        assert!(rt.arm_exposure_for_end());
        assert!(rt.format_telemetry_line().contains("exp_dir=2"));

        // Redirect succeeds -> note_redirect_submitted tags producer queue/fence, then
        // simulate allocation failure via revert_exposure_redirect -> zero pending copy.
        assert!(matches!(
            rt.planner.lock().unwrap().exposure.plan_write(0x1000, true, false, rt.steady_frames()),
            ExposureWritePlan::RedirectToOwned { target_slot: 1, dest_va: 0x1000, .. }
        ));
        rt.note_redirect_submitted(crate::queues::GRAPHICS, 0);
        rt.revert_exposure_redirect(0x1000);
        assert!(!rt.has_pending_exposure_copy());
        assert_eq!(rt.on_camera_cut(), None);
        assert!(!rt.has_pending_exposure_copy());
        assert!(rt.format_telemetry_line().contains("exp_rev=1"));
        assert!(rt.format_telemetry_line().contains("exp_pend=0"));

        // Re-learn eligibility after cut (1st frame consumes pending CameraCut),
        // redirect again, verify note_redirect_submitted carries producer_fence
        // and overlap records lists_conc == 1.
        for _ in 0..=RR_STEADY_WARMUP_FRAMES {
            let _ = rt.evaluate_frame(clean_overlap_inputs());
        }
        assert!(rt.arm_exposure_for_end());
        assert!(matches!(
            rt.planner.lock().unwrap().exposure.plan_write(0x2000, true, false, rt.steady_frames()),
            ExposureWritePlan::RedirectToOwned { target_slot: 0, dest_va: 0x2000, .. }
        ));
        rt.note_redirect_submitted(crate::queues::COMPUTE, 0);
        let mut tail = Touch::default();
        tail.record_read_tex(10, larp_rendergraph::overlap::ReadKind::View(1));
        rt.begin_end(&[]);
        rt.add_tail_list(&tail);
        assert!(rt.finalize_end(&[20]));
        let mut next = Touch::default();
        next.record_read_tex(30, larp_rendergraph::overlap::ReadKind::View(2));
        assert_eq!(rt.check_next_list(&next), OverlapDecision::RunConcurrent);
        assert_eq!(rt.snapshot_counters().lists_concurrent, 1);
        assert!(rt.arm_exposure_for_end());
        assert!(rt.has_pending_exposure_copy());
        let stashed = rt.pending_exposure_copy.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            stashed.as_ref().and_then(|j| j.producer_fence),
            Some((crate::queues::COMPUTE, 0))
        );
    }

    #[test]
    fn bnt121_cross_queue_producer_ready_defers_unsubmitted_fence_zero() {
        let mut called = false;
        assert_eq!(
            TailOverlapRuntime::cross_queue_producer_ready(
                Some((crate::queues::COMPUTE, 0)),
                crate::queues::GRAPHICS,
                |_, _| {
                    called = true;
                    true
                }
            ),
            (false, false)
        );
        assert!(!called, "fence == 0 cross-queue must defer without querying card_reached");
        assert_eq!(
            TailOverlapRuntime::cross_queue_producer_ready(
                Some((crate::queues::COMPUTE, 0)),
                crate::queues::COMPUTE,
                |_, _| true
            ),
            (true, false)
        );
        assert_eq!(
            TailOverlapRuntime::cross_queue_producer_ready(
                Some((crate::queues::COMPUTE, 42)),
                crate::queues::GRAPHICS,
                |q, v| {
                    assert_eq!((q, v), (crate::queues::COMPUTE, 42));
                    false
                }
            ),
            (false, false)
        );
        assert_eq!(
            TailOverlapRuntime::cross_queue_producer_ready(
                Some((crate::queues::COMPUTE, 42)),
                crate::queues::GRAPHICS,
                |_, _| true
            ),
            (true, true)
        );
        assert_eq!(
            TailOverlapRuntime::cross_queue_producer_ready(
                None,
                crate::queues::GRAPHICS,
                |_, _| unreachable!()
            ),
            (true, false)
        );
    }

    #[test]
    fn exposure_redirect_fence_upgrades_and_unsubmitted_reverts_cleanly() {
        let rt = TailOverlapRuntime::new(false);
        for _ in 0..RR_STEADY_WARMUP_FRAMES {
            let _ = rt.evaluate_frame(clean_overlap_inputs());
        }
        assert!(rt.is_eligible());
        const VA: u64 = 0x1_0000_2000;
        const VA_B: u64 = 0x1_0000_3000;
        assert!(matches!(
            rt.plan_exposure_write(VA),
            ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup: false, .. }
        ));
        assert!(matches!(
            rt.plan_exposure_write(VA_B),
            ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup: false, .. }
        ));
        assert!(rt.arm_exposure_for_end());
        assert!(matches!(
            rt.planner.lock().unwrap().exposure.plan_write(VA, true, false, rt.steady_frames()),
            ExposureWritePlan::RedirectToOwned { dest_va: VA, .. }
        ));
        // Recording phase tags `(COMPUTE, 0)` -> cross-queue flush defers safely.
        rt.note_redirect_submitted(crate::queues::COMPUTE, 0);
        assert_eq!(
            rt.planner.lock().unwrap().exposure.pending_producer_fence(),
            Some((crate::queues::COMPUTE, 0))
        );
        // Simulate a concurrent stash before `after_signal` runs, then upgrade fence -> 77.
        let stashed = rt.planner.lock().unwrap().exposure.settle_synced();
        assert!(stashed.is_some());
        rt.stash_pending_exposure(stashed);
        rt.note_redirect_submitted(crate::queues::COMPUTE, 77);
        let upgraded = rt.pending_exposure_copy.lock().unwrap().as_ref().unwrap().producer_fence;
        assert_eq!(upgraded, Some((crate::queues::COMPUTE, 77)));
        // Unsubmitted-list revert clears a pending fence==0 redirect without leaving stale state.
        let _ = rt.pending_exposure_copy.lock().unwrap().take();
        rt.has_pending_exposure.store(false, Relaxed);
        assert!(rt.arm_exposure_for_end());
        assert!(matches!(
            rt.planner.lock().unwrap().exposure.plan_write(VA_B, true, false, rt.steady_frames()),
            ExposureWritePlan::RedirectToOwned { dest_va: VA_B, .. }
        ));
        rt.note_redirect_submitted(crate::queues::GRAPHICS, 0);
        rt.revert_exposure_redirect(VA_B);
        let stats = rt.planner.lock().unwrap().exposure.sync_stats();
        assert_eq!(stats.reverted_redirects, 1);
        assert!(!rt.planner.lock().unwrap().exposure.defer_mut().is_pending());
        // Stripping redirected exposure VA removes it from Touch without double-planning.
        let mut touch = larp_rendergraph::overlap::Touch::default();
        touch.record_va(VA, larp_rendergraph::overlap::EXPOSURE_MEASURE_BYTES, true, None);
        touch.clear_deferred_exposure_va(VA);
        assert!(!touch.written_vas.overlaps(VA, VA + 16));
    }
}
