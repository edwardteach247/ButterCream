//! `LARP_PRESENT_QUEUE` (default `auto`: live when Frame Generation is active
//! on a non-hybrid/non-Optimus GPU, else off; set `1`/`verify`/`0` to override):
//! dedicated direct queue for swap-chain `Present` (part `present`) and
//! optionally a third direct queue for first-fill texture event uploads (part `own`).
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
//! `LARP_PRESENT_QUEUE_PARTS`: `present`, `own`, or `present,own` (default both).
//! When unset/0, every hook is a single cached check with zero overhead.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_REMOTE, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
};
use windows::core::Interface;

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
            let (present, own) = parts();
            tracing::info!(
                mode = ?m,
                present,
                own,
                "present queue (LARP_PRESENT_QUEUE): {}",
                if m == Mode::Live { "live" } else { "verify (bookkeeping only)" }
            );
        }
        m
    })
}

/// `LARP_PRESENT_QUEUE_PARTS`: `(present, own)`; unset defaults to `(true, false)`
/// (Wave D.1 routes first-fill texture uploads onto hardware `COPY` DMA instead of
/// a 3rd `DIRECT` queue).
pub(crate) fn parts() -> (bool, bool) {
    static PARTS: OnceLock<(bool, bool)> = OnceLock::new();
    *PARTS.get_or_init(|| {
        let v = std::env::var("LARP_PRESENT_QUEUE_PARTS").unwrap_or_default();
        if v.trim().is_empty() {
            return (true, false);
        }
        let mut p = (false, false);
        for part in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match part {
                "present" => p.0 = true,
                "own" => p.1 = true,
                other => tracing::warn!(part = other, "LARP_PRESENT_QUEUE_PARTS: present or own; ignored"),
            }
        }
        p
    })
}

/// True when `LARP_PRESENT_QUEUE=1` is live with part `present` enabled.
#[inline]
pub(crate) fn present_live() -> bool {
    mode() == Mode::Live && parts().0
}

#[inline]
fn present_on() -> bool {
    mode() != Mode::Off && parts().0
}

// Must-be-zero safety counters.
const Z_PRESENT_EARLY: usize = 0;
const Z_NOT_COMMON: usize = 1;
const Z_TITLE_BEFORE_LAYER: usize = 2;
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
    /// Legacy `own` queue counters retained for `title_send` guard check.
    own_sent: Mutex<u64>,
    own_waited: AtomicU64,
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
    let (want_present, _want_own) = parts();
    // SAFETY: plain D3D12 queue & fence creation.
    unsafe {
        let (present_queue, swap_chain_queue) = if live && want_present {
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
            own_sent: Mutex::new(0),
            own_waited: AtomicU64::new(0),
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
    let copy_val = s.copy_done_sent.fetch_add(1, Relaxed) + 1;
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

/// Guard check before title lists execute on the graphics queue: all `own_queue` work waited.
pub(crate) fn title_send(host: &Host, queue: usize) {
    if mode() != Mode::Live || queue != crate::queues::GRAPHICS || !parts().1 {
        return;
    }
    let Some(s) = side(host) else { return };
    let sent = *s.own_sent.lock().unwrap_or_else(|e| e.into_inner());
    if s.own_waited.load(Relaxed) < sent {
        broke(Z_TITLE_BEFORE_LAYER, format_args!("title lists sent before graphics queue waited on own queue"));
    }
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
}
