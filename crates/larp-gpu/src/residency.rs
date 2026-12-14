//! Video memory residency priorities (`ID3D12Device1::SetResidencyPriority`,
//! JAXE `64eb9a0` / upstream #1450).
//!
//! Every heap and committed resource starts at `D3D12_RESIDENCY_PRIORITY_NORMAL`.
//! On 8–12 GB cards under WDDM pressure, setting explicit tiers ensures WDDM
//! evicts cold streamed textures (`NORMAL`) and system upload/readback buffers
//! (`LOW`) before paging out hot render targets, depth-stencils, frame-gen
//! surfaces, or card heaps (`HIGH` / `Elevated`).
//!
//! On by default; `LARP_RESIDENCY_PRIORITY=0` (or off/false/no) disables it.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Foundation::{CloseHandle, E_NOINTERFACE, E_NOTIMPL, HANDLE};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT,
    D3D12_RESIDENCY_FLAG_NONE, D3D12_RESIDENCY_PRIORITY, D3D12_RESIDENCY_PRIORITY_HIGH,
    D3D12_RESIDENCY_PRIORITY_LOW, D3D12_RESIDENCY_PRIORITY_MINIMUM, ID3D12Device, ID3D12Device1,
    ID3D12Device3, ID3D12Fence, ID3D12Heap, ID3D12Pageable, ID3D12Resource,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

/// Halfway between `D3D12_RESIDENCY_PRIORITY_NORMAL` (`0x7800_0000`) and
/// `D3D12_RESIDENCY_PRIORITY_HIGH` (`0xA001_0000`).
const PRIORITY_ELEVATED: D3D12_RESIDENCY_PRIORITY =
    D3D12_RESIDENCY_PRIORITY(0x9000_0000_u32 as i32);

/// A residency tier for a committed resource or heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Priority {
    Critical,
    Elevated,
    Low,
    Minimum,
}

impl Priority {
    const fn raw(self) -> D3D12_RESIDENCY_PRIORITY {
        match self {
            Self::Critical => D3D12_RESIDENCY_PRIORITY_HIGH,
            Self::Elevated => PRIORITY_ELEVATED,
            Self::Low => D3D12_RESIDENCY_PRIORITY_LOW,
            Self::Minimum => D3D12_RESIDENCY_PRIORITY_MINIMUM,
        }
    }
}

/// Cleared once the runtime says it lacks `ID3D12Device1` or `SetResidencyPriority`.
static SUPPORTED: AtomicBool = AtomicBool::new(true);
/// Cleared once the runtime says it lacks `ID3D12Device3` or `EnqueueMakeResident`.
static ENQUEUE_SUPPORTED: AtomicBool = AtomicBool::new(true);

/// Default ON (`LARP_ENQUEUE_RESIDENT=0` disables): background heap warmers
/// (`larp-texheap-warm`, `larp-heap-warm`) create heaps with
/// `D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT` and page them into VRAM off-thread via
/// `ID3D12Device3::EnqueueMakeResident`, keeping residency refcount == 1 while
/// preventing 50–90 ms WDDM lazy-paging stalls in `ExecuteCommandLists`.
pub(crate) fn enqueue_resident_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = flag_on(std::env::var("LARP_ENQUEUE_RESIDENT").ok().as_deref());
        tracing::info!(on, "residency: off-thread EnqueueMakeResident heap pre-warming (LARP_ENQUEUE_RESIDENT)");
        on
    })
}

struct ResidencyFence {
    fence: ID3D12Fence,
    next: std::sync::atomic::AtomicU64,
}
// SAFETY: `ID3D12Fence` is free-threaded.
unsafe impl Send for ResidencyFence {}
unsafe impl Sync for ResidencyFence {}

fn residency_fence(device: &ID3D12Device) -> Option<&'static ResidencyFence> {
    static FENCE: OnceLock<Option<ResidencyFence>> = OnceLock::new();
    FENCE
        .get_or_init(|| {
            // SAFETY: plain fence creation on live device.
            let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
            Some(ResidencyFence {
                fence,
                next: std::sync::atomic::AtomicU64::new(0),
            })
        })
        .as_ref()
}

struct ThreadEvent(HANDLE);
impl Drop for ThreadEvent {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: owned Win32 event handle.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

thread_local! {
    static RESIDENT_EVENT: Option<ThreadEvent> = unsafe { CreateEventW(None, false, false, None) }.ok().map(ThreadEvent);
}

/// Creates a heap off the critical path and pages it into VRAM via
/// `ID3D12Device3::EnqueueMakeResident` before returning (so foreground
/// `ExecuteCommandLists` never hits a 50–90 ms WDDM residency stall and the
/// heap's residency refcount stays at exactly 1). Falls back transparently to
/// synchronous `CreateHeap` if `LARP_ENQUEUE_RESIDENT=0` or `ID3D12Device3` is
/// unavailable.
pub(crate) fn create_resident_heap(
    device: &ID3D12Device,
    desc: &D3D12_HEAP_DESC,
    priority: Option<Priority>,
) -> windows::core::Result<ID3D12Heap> {
    if enqueue_resident_enabled()
        && ENQUEUE_SUPPORTED.load(Ordering::Relaxed)
        && let Ok(device3) = device.cast::<ID3D12Device3>()
        && let Some(rf) = residency_fence(device)
    {
        let mut nr_desc = *desc;
        nr_desc.Flags |= D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT;
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: valid heap desc on live device.
        let made = unsafe { device.CreateHeap(&nr_desc, &mut heap) };
        if let Ok(()) = made
            && let Some(h) = heap
        {
            if let Some(p) = priority {
                set_heap(device, &h, p);
            }
            if let Ok(pageable) = h.cast::<ID3D12Pageable>() {
                let target = rf.next.fetch_add(1, Ordering::AcqRel) + 1;
                let objs = [Some(pageable)];
                // SAFETY: live device3, pageable, and fence.
                match unsafe {
                    device3.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, &objs, &rf.fence, target)
                } {
                    Ok(()) => {
                        // Wait on this background warmer thread so the heap is
                        // 100% resident in VRAM before any foreground list uses it.
                        // SAFETY: plain fence query / event wait on our fence.
                        if unsafe { rf.fence.GetCompletedValue() } < target {
                            RESIDENT_EVENT.with(|ev| {
                                if let Some(ev) = ev
                                    && unsafe { rf.fence.SetEventOnCompletion(target, ev.0) }.is_ok()
                                {
                                    unsafe { WaitForSingleObject(ev.0, 10_000) };
                                } else {
                                    let t0 = std::time::Instant::now();
                                    while unsafe { rf.fence.GetCompletedValue() } < target
                                        && t0.elapsed().as_secs() < 10
                                    {
                                        std::thread::yield_now();
                                    }
                                }
                            });
                        }
                        return Ok(h);
                    }
                    Err(e) if e.code() == E_NOTIMPL || e.code() == E_NOINTERFACE => {
                        if ENQUEUE_SUPPORTED.swap(false, Ordering::Relaxed) {
                            tracing::info!(error = %e, "residency: EnqueueMakeResident unsupported; falling back to CreateHeap");
                        }
                        // Drop the non-resident heap and fall through to standard CreateHeap.
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain D3D12 CreateHeap on live device.
    unsafe { device.CreateHeap(desc, &mut heap)? };
    let h = heap.ok_or_else(windows::core::Error::empty)?;
    if let Some(p) = priority {
        set_heap(device, &h, p);
    }
    Ok(h)
}

fn flag_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| {
        v != "0"
            && !v.eq_ignore_ascii_case("off")
            && !v.eq_ignore_ascii_case("false")
            && !v.eq_ignore_ascii_case("no")
    })
}

/// Dedicated VRAM threshold (12.5 GiB): cards at or below this default
/// `LARP_RESIDENCY_PRIORITY` off because raising RT/depth/UAV residency
/// priority under tight VRAM pressure can evict streamed textures and slow
/// frames (`05-larp-dilih`). Explicit `LARP_RESIDENCY_PRIORITY=1` overrides.
const SMALL_CARD_MB: u32 = 12_800;

fn on_by_card(asked: Option<&str>, own_mb: u32) -> bool {
    match asked.map(str::trim) {
        Some("") | None => own_mb == 0 || own_mb > SMALL_CARD_MB,
        Some(v) => flag_on(Some(v)),
    }
}

/// Whether residency priorities are enabled (`LARP_RESIDENCY_PRIORITY`:
/// default on above 12.5 GiB VRAM, default off at or below 12.5 GiB).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_RESIDENCY_PRIORITY").ok();
        let own_mb = crate::vendor::own_mb();
        let on = on_by_card(asked.as_deref(), own_mb);
        tracing::info!(
            on,
            own_mb,
            threshold_mb = SMALL_CARD_MB,
            "residency: card memory priorities by kind (LARP_RESIDENCY_PRIORITY)"
        );
        on
    })
}

/// The tier of a committed texture by its `D3D12_RESOURCE_FLAGS`, or `None` to
/// leave read-only / streamed textures at default `NORMAL`.
pub(crate) fn for_texture_flags(flags: u32) -> Option<Priority> {
    const ALLOW_RENDER_TARGET: u32 = 0x1;
    const ALLOW_DEPTH_STENCIL: u32 = 0x2;
    const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
    if flags & (ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL) != 0 {
        Some(Priority::Critical)
    } else if flags & ALLOW_UNORDERED_ACCESS != 0 {
        Some(Priority::Elevated)
    } else {
        None
    }
}

/// Sets the priority of a committed resource (never a placed one: set its heap's).
pub(crate) fn set_resource(device: &ID3D12Device, resource: &ID3D12Resource, priority: Priority) {
    if !enabled() || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(pageable) = resource.cast::<ID3D12Pageable>() {
        set_pageable(device, &pageable, priority);
    }
}

/// Sets the priority of a heap, covering all resources placed in it.
pub(crate) fn set_heap(device: &ID3D12Device, heap: &ID3D12Heap, priority: Priority) {
    if !enabled() || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(pageable) = heap.cast::<ID3D12Pageable>() {
        set_pageable(device, &pageable, priority);
    }
}

fn set_pageable(device: &ID3D12Device, pageable: &ID3D12Pageable, priority: Priority) {
    let Ok(device1) = device.cast::<ID3D12Device1>() else {
        if SUPPORTED.swap(false, Ordering::Relaxed) {
            tracing::info!("residency: no ID3D12Device1; default priorities stay");
        }
        return;
    };
    let objects = [Some(pageable.clone())];
    let priorities = [priority.raw()];
    // SAFETY: one live object and one priority matching count 1.
    match unsafe { device1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) } {
        Ok(()) => {}
        Err(e) if e.code() == E_NOTIMPL || e.code() == E_NOINTERFACE => {
            if SUPPORTED.swap(false, Ordering::Relaxed) {
                tracing::info!(
                    error = %e,
                    "residency: SetResidencyPriority not supported; default priorities stay"
                );
            }
        }
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::debug!(
                    error = %e,
                    ?priority,
                    "residency: SetResidencyPriority failed (said once)"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Priority, flag_on, for_texture_flags};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESIDENCY_PRIORITY_MAXIMUM, D3D12_RESIDENCY_PRIORITY_MINIMUM,
        D3D12_RESIDENCY_PRIORITY_NORMAL,
    };

    #[test]
    fn on_unless_turned_off() {
        assert!(flag_on(None));
        assert!(flag_on(Some("1")));
        assert!(flag_on(Some("")));
        for off in ["0", "off", "OFF", "false", "no", " 0 ", "off\r\n"] {
            assert!(!flag_on(Some(off)), "{off:?}");
        }
        assert!(super::on_by_card(None, 0));
        assert!(super::on_by_card(None, 16_384));
        assert!(!super::on_by_card(None, 12_288));
        assert!(!super::on_by_card(None, 8_192));
        assert!(super::on_by_card(Some("1"), 8_192));
        assert!(!super::on_by_card(Some("0"), 24_576));
    }

    #[test]
    fn tiers_in_order_within_guaranteed_range() {
        let [min, low, normal, elevated, critical, max] = [
            D3D12_RESIDENCY_PRIORITY_MINIMUM,
            Priority::Low.raw(),
            D3D12_RESIDENCY_PRIORITY_NORMAL,
            Priority::Elevated.raw(),
            Priority::Critical.raw(),
            D3D12_RESIDENCY_PRIORITY_MAXIMUM,
        ]
        .map(|p| p.0 as u32);
        assert!(min < low && low < normal && normal < elevated && elevated < critical && critical < max);
    }

    #[test]
    fn texture_tiers() {
        assert_eq!(for_texture_flags(0), None);
        assert_eq!(for_texture_flags(0x8), None);
        assert_eq!(for_texture_flags(0x1), Some(Priority::Critical));
        assert_eq!(for_texture_flags(0x2 | 0x4), Some(Priority::Critical));
        assert_eq!(for_texture_flags(0x4), Some(Priority::Elevated));
    }
}
