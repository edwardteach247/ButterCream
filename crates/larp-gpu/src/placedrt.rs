//! Render targets placed in a heap of their own instead of committed: an
//! opt-in test, `LARP_COMMITTED_RT_PLACED_TEST`, off by default (`02-larpcity` #3285/#4573).
//!
//! On NVIDIA drivers measured in #3285, a committed render target described by
//! [`eligible`] can take 3× its `GetResourceAllocationInfo` size of VRAM, whereas
//! placing it at offset 0 of a dedicated heap of that exact size takes only 1×.
//! With `LARP_COMMITTED_RT_PLACED_TEST=1`, `crate::resource::host_texture` routes
//! eligible committed-fallback render targets through [`make`], which places the
//! texture at offset 0 of its own heap, binds the heap lifetime to the texture via
//! `SetPrivateDataInterface`, and discards+clears every subresource to 0 on a
//! dedicated init queue before returning. Any refusal warns once and falls back
//! cleanly to `CreateCommittedResource3`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::core::Interface;

/// Whether `LARP_COMMITTED_RT_PLACED_TEST` is on (Wave B.5 / D-OFF #3:
/// auto-enabled on `low_vram()` NVIDIA GPUs `<= 10 GiB` where committed RTs
/// can cost 3x VRAM, auto-disabled on `>= 12 GiB` where `texheap` headroom
/// avoids extra init-queue clears; explicit `=1`/`=0` overrides).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("LARP_COMMITTED_RT_PLACED_TEST")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("1" | "on" | "true" | "yes") => true,
            Some("0" | "off" | "false" | "no") => false,
            _ => crate::cardmem::low_vram() && crate::vendor::vendor() == crate::vendor::NVIDIA,
        };
        if on {
            tracing::info!(
                "committed render targets (2D, one sample, R8G8B8A8_UNORM, _SRGB, B8G8R8A8_UNORM, \
                 R10G10B10A2_UNORM) placed in a heap of their own instead \
                 (LARP_COMMITTED_RT_PLACED_TEST, #3285)"
            );
        }
        on
    })
}

/// The formats measured in #3285.
const FORMATS: [DXGI_FORMAT; 4] = [
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_R10G10B10A2_UNORM,
];

/// Whether a texture of host description `d` is placed ([`make`]) instead
/// of committed: 2D, one sample, a render target, in one of [`FORMATS`].
pub(crate) fn eligible(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.SampleDesc.Count == 1
        && d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0
        && FORMATS.contains(&d.Format)
}

/// The size and alignment of the heap of a texture of allocation size and
/// alignment `plain` and, where known, those made castable: the larger of
/// each, the alignment at least a heap's 64 KiB, the size a multiple of it.
fn heap_size(plain: (u64, u64), castable: Option<(u64, u64)>) -> (u64, u64) {
    let (size, alignment) = castable.map_or(plain, |c| (plain.0.max(c.0), plain.1.max(c.1)));
    let alignment = alignment.max(64 << 10);
    (size.next_multiple_of(alignment), alignment)
}

/// Whether a direct queue may take a texture to `layout`: the common and
/// generic layouts (0 to 11) and the direct queue's own (18 to 23).
fn direct_layout(layout: u32) -> bool {
    matches!(layout, 0..=11 | 18..=23)
}

/// The mip levels of a texture of `d` (0 in the description: all).
fn mips(d: &D3D12_RESOURCE_DESC) -> u32 {
    match d.MipLevels {
        0 => 64 - d.Width.max(u64::from(d.Height)).max(1).leading_zeros(),
        n => u32::from(n),
    }
}

/// Textures placed, their heaps' bytes and those made committed after a
/// refusal, since the start; the initialisations' microseconds, in all and
/// the longest.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const PLACED: usize = 0;
const BYTES: usize = 1;
const REFUSED: usize = 2;
const INIT_US: usize = 3;
const INIT_US_MAX: usize = 4;

/// A texture [`make`] placed, and its heap, which the texture holds: the
/// caller counts the heap and sets its residency priority.
pub(crate) struct Placed {
    pub(crate) texture: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
}

/// The texture of host description `plain` ([`eligible`]; `desc1`: the
/// same) in host layout `layout`, with clear value `clear` and castable to
/// `casts`, as `host_texture` would make it committed, placed at offset 0 of a heap of
/// its own and initialised. `None`: a step was refused (warned once,
/// counted) and nothing is left made.
pub(crate) fn make(
    host: &crate::host::Host,
    device: &ID3D12Device10,
    plain: &D3D12_RESOURCE_DESC,
    desc1: &D3D12_RESOURCE_DESC1,
    layout: u32,
    clear: Option<*const D3D12_CLEAR_VALUE>,
    casts: &[u32],
) -> Option<Placed> {
    let made = if ready(&host.device) {
        let castable = crate::poolheap::castable_info(host, plain, casts);
        place(device, plain, desc1, layout, clear, casts, castable)
            .and_then(|p| init(host, &p.texture, layout).map(|()| p))
    } else {
        Err(("Init", E_FAIL.into()))
    };
    match made {
        Ok(p) => {
            COUNTS[PLACED].fetch_add(1, Relaxed);
            // SAFETY: a plain query of a live heap.
            COUNTS[BYTES].fetch_add(unsafe { p.heap.GetDesc() }.SizeInBytes, Relaxed);
            crate::host::name(&p.heap, || {
                let (w, h, f) = (plain.Width, plain.Height, plain.Format.0);
                format!("heap of texture {w}x{h} f{f} flags {:#x}", plain.Flags.0)
            });
            Some(p)
        }
        Err((step, error)) => {
            COUNTS[REFUSED].fetch_add(1, Relaxed);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    step, %error, desc = ?plain, layout,
                    "a render target could not be placed in a heap of its own: committed \
                     instead (LARP_COMMITTED_RT_PLACED_TEST; said once, counted)"
                );
            });
            None
        }
    }
}

type Refused = (&'static str, windows::core::Error);

/// [`make`]'s texture and heap, not initialised; `castable`: the size and
/// alignment of the texture made castable, where known.
fn place(
    device: &ID3D12Device10,
    plain: &D3D12_RESOURCE_DESC,
    desc1: &D3D12_RESOURCE_DESC1,
    layout: u32,
    clear: Option<*const D3D12_CLEAR_VALUE>,
    casts: &[u32],
    castable: Option<(u64, u64)>,
) -> Result<Placed, Refused> {
    let refused = |step| move |e| (step, e);
    if !direct_layout(layout) {
        return Err(("layout", E_INVALIDARG.into()));
    }
    // SAFETY: a plain query on a live device.
    let info = unsafe { device.GetResourceAllocationInfo(0, &[*plain]) };
    if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
        return Err(("GetResourceAllocationInfo", E_INVALIDARG.into()));
    }
    let (size, alignment) = heap_size((info.SizeInBytes, info.Alignment), castable);
    // DEFAULT, not CREATE_NOT_ZEROED: as a committed resource's heap.
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: alignment,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateHeap(&heap_desc, &mut heap) }.map_err(refused("CreateHeap"))?;
    let heap = heap.ok_or(("CreateHeap", E_FAIL.into()))?;
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: a live heap of the size the device gives the description (and
    // its castable list) at offset 0; the description, clear value and
    // formats as the committed creation is given them.
    unsafe {
        device.CreatePlacedResource2(
            &heap,
            0,
            desc1,
            D3D12_BARRIER_LAYOUT(layout as i32),
            clear,
            (!formats.is_empty()).then_some(formats.as_slice()),
            &mut texture,
        )
    }
    .map_err(refused("CreatePlacedResource2"))?;
    let texture = texture.ok_or(("CreatePlacedResource2", E_FAIL.into()))?;
    // {81569552-310B-41D2-8548-0CD5B6218052}
    const HOLD: windows::core::GUID =
        windows::core::GUID::from_u128(0x8156_9552_310b_41d2_8548_0cd5_b621_8052);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the texture.
    unsafe { texture.SetPrivateDataInterface(&HOLD, &heap) }
        .map_err(refused("SetPrivateDataInterface"))?;
    Ok(Placed { texture, heap })
}

/// The RTV slots per async ring entry: one per mip level (15 at most).
const RTV_SLOTS: u32 = 16;
/// Async ring depth for placed-RT initializations so CPU threads never stall
/// on `SetEventOnCompletion` (Stage 2.2 Wall 16).
const RING_SLOTS: usize = 4;

struct InitSlot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList7,
    fence_value: u64,
    /// Keeps the initialized texture alive until this ring slot completes on the GPU.
    retained: Option<ID3D12Resource>,
}

/// What initialises placed textures: a direct queue, 4-deep async allocator/list
/// ring, fence, and a CPU heap of render target views. Used under [`INIT`]'s lock.
struct Init {
    queue: ID3D12CommandQueue,
    slots: Vec<InitSlot>,
    next_slot: usize,
    fence: ID3D12Fence,
    value: u64,
    rtv: ID3D12DescriptorHeap,
    step: usize,
    broken: bool,
    in_flight: bool,
}

// SAFETY: D3D12 objects are free-threaded; the lists and allocators are
// used by one thread at a time ([`INIT`]'s lock).
unsafe impl Send for Init {}

impl Init {
    fn new(device: &ID3D12Device) -> windows::core::Result<Init> {
        let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let rtv = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        // SAFETY: plain creations on a live device.
        let mut init = unsafe {
            let queue_desc = D3D12_COMMAND_QUEUE_DESC {
                Type: direct,
                ..Default::default()
            };
            let mut slots = Vec::with_capacity(RING_SLOTS);
            for _ in 0..RING_SLOTS {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(direct)?;
                let list: ID3D12GraphicsCommandList7 =
                    device.CreateCommandList(0, direct, &allocator, None::<&ID3D12PipelineState>)?;
                list.Close()?;
                slots.push(InitSlot {
                    allocator,
                    list,
                    fence_value: 0,
                    retained: None,
                });
            }
            let rtv_desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: rtv,
                NumDescriptors: RTV_SLOTS * RING_SLOTS as u32,
                ..Default::default()
            };
            Init {
                queue: device.CreateCommandQueue(&queue_desc)?,
                slots,
                next_slot: 0,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                value: 0,
                rtv: device.CreateDescriptorHeap(&rtv_desc)?,
                step: device.GetDescriptorHandleIncrementSize(rtv) as usize,
                broken: false,
                in_flight: false,
            }
        };
        if let Err(e) = init.probe_queue() {
            if init.in_flight {
                std::mem::forget(init);
            }
            return Err(e);
        }
        Ok(init)
    }

    fn probe_queue(&mut self) -> windows::core::Result<()> {
        self.submit_async(None, None, |_, _| ())?;
        // Verify fence progression once at init.
        // SAFETY: our live fence and value.
        unsafe {
            self.fence.SetEventOnCompletion(self.value, HANDLE::default())?;
        }
        self.finished(self.value)
    }

    fn wait_slot(&mut self, slot_idx: usize) -> windows::core::Result<()> {
        let need = self.slots[slot_idx].fence_value;
        if need == 0 {
            return Ok(());
        }
        // SAFETY: plain fence query.
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            self.broken = true;
            return Err(DXGI_ERROR_DEVICE_REMOVED.into());
        }
        if done < need {
            // Only blocks if all 4 async ring slots are simultaneously in flight.
            // SAFETY: our live fence and value.
            unsafe {
                self.fence.SetEventOnCompletion(need, HANDLE::default())?;
            }
            self.finished(need)?;
        }
        self.slots[slot_idx].retained = None;
        Ok(())
    }

    fn submit_async(
        &mut self,
        host: Option<&crate::host::Host>,
        retain: Option<ID3D12Resource>,
        record: impl FnOnce(&ID3D12GraphicsCommandList7, usize),
    ) -> windows::core::Result<()> {
        if self.broken {
            return Err(E_FAIL.into());
        }
        let slot_idx = self.next_slot;
        if let Err(e) = self.wait_slot(slot_idx) {
            self.broken = true;
            self.in_flight = true;
            return Err(e);
        }
        // SAFETY: `wait_slot` ensured `slots[slot_idx]`'s allocator is idle.
        unsafe {
            let slot = &mut self.slots[slot_idx];
            let recorded = (|| -> windows::core::Result<ID3D12CommandList> {
                slot.allocator.Reset()?;
                slot.list.Reset(&slot.allocator, None::<&ID3D12PipelineState>)?;
                record(&slot.list, slot_idx);
                slot.list.Close()?;
                slot.list.cast()
            })();
            let list = match recorded {
                Ok(list) => list,
                Err(e) => {
                    self.broken = true;
                    return Err(e);
                }
            };
            crate::host::queue_execute(&self.queue, &[Some(list)]);
            self.value += 1;
            let signal_val = self.value;
            if let Err(e) = crate::host::queue_signal(&self.queue, &self.fence, signal_val) {
                self.broken = true;
                self.in_flight = true;
                return Err(e);
            }
            // GPU-only queue ordering: graphics & compute queues wait for this
            // clear on the GPU timeline with ZERO CPU `SetEventOnCompletion` stall!
            if let Some(host) = host
                && let Err(e) = host.wait_all_queues_fence(&self.fence, signal_val)
            {
                self.broken = true;
                self.in_flight = true;
                return Err(e);
            }
            self.slots[slot_idx].fence_value = signal_val;
            self.slots[slot_idx].retained = retain;
            self.next_slot = (slot_idx + 1) % RING_SLOTS;
            Ok(())
        }
    }

    fn finished(&self, target: u64) -> windows::core::Result<()> {
        // SAFETY: a plain query of our fence.
        match unsafe { self.fence.GetCompletedValue() } {
            u64::MAX => Err(DXGI_ERROR_DEVICE_REMOVED.into()),
            v if v < target => Err(E_FAIL.into()),
            _ => Ok(()),
        }
    }

    fn run(
        &mut self,
        host: &crate::host::Host,
        texture: &ID3D12Resource,
        layout: u32,
    ) -> windows::core::Result<()> {
        if self.broken {
            return Err(E_FAIL.into());
        }
        // SAFETY: a live texture.
        let d = unsafe { texture.GetDesc() };
        let mips = mips(&d);
        if mips > RTV_SLOTS {
            return Err(E_INVALIDARG.into());
        }
        let slot_idx = self.next_slot;
        self.wait_slot(slot_idx)?;
        // SAFETY: a plain query of our heap.
        let start = unsafe { self.rtv.GetCPUDescriptorHandleForHeapStart() }.ptr
            + slot_idx * (RTV_SLOTS as usize) * self.step;
        let step = self.step;
        let slot = |m: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + m as usize * step,
        };
        for m in 0..mips {
            let view = D3D12_RENDER_TARGET_VIEW_DESC {
                Format: d.Format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
                        MipSlice: m,
                        ArraySize: u32::from(d.DepthOrArraySize),
                        ..Default::default()
                    },
                },
            };
            // SAFETY: a view of one mip level (all slices) of a live texture
            // in its own format, in a slot of our heap.
            unsafe { host.device.CreateRenderTargetView(texture, Some(&view), slot(m)) };
        }
        let target = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
        let (none, rt) = (
            (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS),
            (
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
            ),
        );
        let barrier = |before: (_, _, _), after: (_, _, _), flags| D3D12_TEXTURE_BARRIER {
            SyncBefore: before.0,
            SyncAfter: after.0,
            AccessBefore: before.1,
            AccessAfter: after.1,
            LayoutBefore: before.2,
            LayoutAfter: after.2,
            // SAFETY: borrowed, no reference taken: `retained` keeps `texture`
            // alive in the ring slot until GPU completion.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: u32::MAX,
                ..Default::default()
            },
            Flags: flags,
        };
        let barriers = [
            barrier(
                (none.0, none.1, D3D12_BARRIER_LAYOUT_UNDEFINED),
                (rt.0, rt.1, target),
                D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            ),
            barrier(
                (rt.0, rt.1, target),
                (none.0, none.1, D3D12_BARRIER_LAYOUT(layout as i32)),
                Default::default(),
            ),
        ];
        let group = |b: &D3D12_TEXTURE_BARRIER| D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: b,
            },
        };
        let done = self.submit_async(Some(host), Some(texture.clone()), |list, _| {
            // SAFETY: barriers of a live texture, views in our heap.
            unsafe {
                list.Barrier(&[group(&barriers[0])]);
                for m in 0..mips {
                    list.ClearRenderTargetView(slot(m), &[0.0; 4], None);
                }
                if layout != target.0 as u32 {
                    list.Barrier(&[group(&barriers[1])]);
                }
            }
        });
        if done.is_err() && self.in_flight {
            std::mem::forget(texture.clone());
        }
        done
    }
}

static INIT: Mutex<Option<Result<Init, ()>>> = Mutex::new(None);

fn ready(device: &ID3D12Device) -> bool {
    let mut g = INIT.lock().unwrap_or_else(|e| e.into_inner());
    let init = g.get_or_insert_with(|| {
        Init::new(device)
            .map_err(|e| tracing::warn!(error = %e, "no queue to initialise placed render targets"))
    });
    init.as_ref().is_ok_and(|i| !i.broken)
}

fn init(host: &crate::host::Host, texture: &ID3D12Resource, layout: u32) -> Result<(), Refused> {
    let began = Instant::now();
    let mut g = INIT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Ok(init)) = g.as_mut() else {
        return Err(("Init", E_FAIL.into()));
    };
    let done = init
        .run(host, texture, layout)
        .map_err(|e| ("initialisation", e));
    drop(g);
    let us = began.elapsed().as_micros() as u64;
    COUNTS[INIT_US].fetch_add(us, Relaxed);
    COUNTS[INIT_US_MAX].fetch_max(us, Relaxed);
    done
}

/// Once a second: with the switch on, what was placed, when it changed, at
/// most once a minute.
pub(crate) fn second() {
    static SAID: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    if !enabled() {
        return;
    }
    let [placed, bytes, refused, us, us_max] = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let seen = placed + refused;
    if seen == 0 || said.is_some_and(|(at, n)| n == seen || at.elapsed().as_secs() < 60) {
        return;
    }
    *said = Some((Instant::now(), seen));
    tracing::info!(
        "render targets placed in a heap of their own since the start \
         (LARP_COMMITTED_RT_PLACED_TEST): {placed}, {} MB; made committed after a refusal: \
         {refused}; their initialisation {} ms in all, the longest {} ms",
        bytes >> 20,
        us / 1000,
        us_max / 1000,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_SAMPLE_DESC,
    };

    fn target(
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        w: u64,
        h: u32,
    ) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: flags,
            ..Default::default()
        }
    }

    #[test]
    fn only_single_sample_2d_targets_of_the_four_formats_are_eligible() {
        let rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        for format in FORMATS {
            assert!(eligible(&target(format, rt, 3840, 2160)), "{format:?}");
            assert!(
                eligible(&target(format, rt | uav, 3840, 2160)),
                "{format:?} with UAV"
            );
            assert!(
                !eligible(&target(format, uav, 3840, 2160)),
                "{format:?} not a target"
            );
            let mut d = target(format, rt, 3840, 2160);
            d.SampleDesc.Count = 4;
            assert!(!eligible(&d), "{format:?} with 4 samples");
            d = target(format, rt, 3840, 2160);
            d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
            assert!(!eligible(&d), "{format:?} 3D");
        }
        for format in [
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
        ] {
            assert!(!eligible(&target(format, rt, 3840, 2160)), "{format:?}");
        }
        let depth = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        assert!(!eligible(&target(DXGI_FORMAT_D32_FLOAT, depth, 3840, 2160)));
    }

    #[test]
    fn heap_size_is_the_larger_size_on_the_larger_alignment_at_least_64_kib() {
        let k64 = 64 << 10;
        assert_eq!(heap_size((33_423_360, k64), None), (33_423_360, k64));
        assert_eq!(
            heap_size((33_423_360, k64), Some((33_488_896, k64))),
            (33_488_896, k64)
        );
        assert_eq!(
            heap_size((33_423_360, k64), Some((k64, k64))),
            (33_423_360, k64)
        );
        assert_eq!(heap_size((100_000, 4096), None), (131_072, k64));
        assert_eq!(
            heap_size((131_072, k64), Some((131_072, 4 << 20))),
            (4 << 20, 4 << 20)
        );
    }

    #[test]
    fn direct_layouts_and_mip_counts() {
        assert!((0..=11).chain(18..=23).all(direct_layout));
        assert!(
            !(12..=17)
                .chain([24, 30, 31, D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32])
                .any(direct_layout)
        );
        let mut d = target(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            3840,
            2160,
        );
        assert_eq!(mips(&d), 1);
        d.MipLevels = 0;
        assert_eq!(mips(&d), 12);
        (d.Width, d.Height) = (1, 1);
        assert_eq!(mips(&d), 1);
    }
}
